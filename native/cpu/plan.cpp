#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "alkalichi/backend.h"
#include "export.h"

namespace {

constexpr double ID_RTOL = 1e-12; // relative; ID residual measured 8.3e-15 (cpu.md Note 5)
constexpr int8_t EVEN = 0;        // parity sector of an even state
constexpr int8_t ODD = 1;         // parity sector of an odd state

// Dense blocks of one reduced system. A_p blocks and P, Q factors are column-major (P
// [n_even][rank_eo], Q [rank_eo][n_odd], ...); the ABI order of P and Q is row-major and is
// converted when the plan is filled.
struct Plan {
    int64_t n_even = 0, n_odd = 0, rank_eo = 0, rank_oe = 0;
    std::vector<double> dense_ee[AK_TERMS]; // A_p[even][even]; p != AK_RABI_TERM
    std::vector<double> dense_oo[AK_TERMS]; // A_p[odd][odd]; p != AK_RABI_TERM
    std::vector<double> rhs_even[AK_TERMS]; // rhs_p[even]
    std::vector<double> readout_odd;        // [n_odd][2]
    std::vector<double> p_e, q_e, p_o, q_o;
};

// Sector of every state and its index inside that sector.
struct Layout {
    int64_t n = 0, n_even = 0, n_odd = 0;
    std::vector<int8_t> sector;
    std::vector<int64_t> pos;
};

std::mutex g_mutex;
std::vector<std::unique_ptr<Plan>> g_plans;

// Column-major index of (row i, column j) in a block with `rows` rows.
std::size_t col_major(int64_t i, int64_t j, int64_t rows) {
    return static_cast<std::size_t>(i + j * rows);
}

bool sorted_in_range(const int32_t* v, int64_t count, int64_t n) {
    for (int64_t i = 0; i < count; ++i) {
        if (v[i] < 0 || v[i] >= n || (i > 0 && v[i] <= v[i - 1])) {
            return false;
        }
    }
    return true;
}

bool is_permutation(const int32_t* v, int64_t n) {
    std::vector<bool> seen(static_cast<std::size_t>(n), false);
    for (int64_t i = 0; i < n; ++i) {
        if (v[i] < 0 || v[i] >= n || seen[static_cast<std::size_t>(v[i])]) {
            return false;
        }
        seen[static_cast<std::size_t>(v[i])] = true;
    }
    return true;
}

bool all_finite(const double* v, int64_t count) {
    for (int64_t i = 0; i < count; ++i) {
        if (!std::isfinite(v[i])) {
            return false;
        }
    }
    return true;
}

bool basic_ok(const ak_system& s) {
    const int64_t n = s.n;
    const bool sizes =
        n >= 1 && s.nnz >= n && s.n_even >= 0 && s.n_odd >= 0 && s.n_even + s.n_odd == n;
    const int64_t rank_max = std::min<int64_t>(s.n_even, s.n_odd);
    const bool ranks =
        s.rank_eo >= 0 && s.rank_oe >= 0 && s.rank_eo <= rank_max && s.rank_oe <= rank_max;
    const bool pointers =
        s.row && s.col && s.values && s.rhs && s.readout && s.order && s.even && s.odd;
    const bool factors =
        (s.rank_eo == 0 || (s.p_e && s.q_e)) && (s.rank_oe == 0 || (s.p_o && s.q_o));
    return sizes && ranks && pointers && factors;
}

bool values_finite(const ak_system& s) {
    const int64_t n = s.n;
    const bool matrices = all_finite(s.values, static_cast<int64_t>(AK_TERMS) * s.nnz);
    const bool sources =
        all_finite(s.rhs, static_cast<int64_t>(AK_TERMS) * n) && all_finite(s.readout, 2 * n);
    const bool eo =
        s.rank_eo == 0 || (all_finite(s.p_e, static_cast<int64_t>(s.n_even) * s.rank_eo) &&
                           all_finite(s.q_e, static_cast<int64_t>(s.rank_eo) * s.n_odd));
    const bool oe =
        s.rank_oe == 0 || (all_finite(s.p_o, static_cast<int64_t>(s.n_odd) * s.rank_oe) &&
                           all_finite(s.q_o, static_cast<int64_t>(s.rank_oe) * s.n_even));
    return matrices && sources && eo && oe;
}

bool pattern_ok(const ak_system& s) {
    for (int64_t k = 0; k < s.nnz; ++k) {
        if (s.row[k] < 0 || s.row[k] >= s.n || s.col[k] < 0 || s.col[k] >= s.n) {
            return false;
        }
        const bool ordered = k == 0 || s.row[k - 1] < s.row[k] ||
                             (s.row[k - 1] == s.row[k] && s.col[k - 1] < s.col[k]);
        if (!ordered) {
            return false;
        }
    }
    return true;
}

bool assign_sector(const int32_t* list, int64_t count, int8_t sector, Layout& lay) {
    if (!sorted_in_range(list, count, lay.n)) {
        return false;
    }
    for (int64_t i = 0; i < count; ++i) {
        const auto state = static_cast<std::size_t>(list[i]);
        if (lay.sector[state] != -1) {
            return false; // state listed in both sectors
        }
        lay.sector[state] = sector;
        lay.pos[state] = i;
    }
    return true;
}

bool partition_ok(const ak_system& s, Layout& lay) {
    lay.n = s.n;
    lay.n_even = s.n_even;
    lay.n_odd = s.n_odd;
    lay.sector.assign(static_cast<std::size_t>(s.n), static_cast<int8_t>(-1));
    lay.pos.assign(static_cast<std::size_t>(s.n), 0);
    return assign_sector(s.even, s.n_even, EVEN, lay) && assign_sector(s.odd, s.n_odd, ODD, lay);
}

// Terms other than the Rabi term stay inside a sector; the Rabi term crosses; rhs lives in even,
// readout in odd.
bool parity_ok(const ak_system& s, const Layout& lay) {
    for (int64_t p = 0; p < AK_TERMS; ++p) {
        for (int64_t k = 0; k < s.nnz; ++k) {
            if (s.values[p * s.nnz + k] == 0.0) {
                continue;
            }
            const bool same = lay.sector[static_cast<std::size_t>(s.row[k])] ==
                              lay.sector[static_cast<std::size_t>(s.col[k])];
            if (same == (p == AK_RABI_TERM)) {
                return false;
            }
        }
        for (int64_t i = 0; i < s.n; ++i) {
            if (s.rhs[p * s.n + i] != 0.0 && lay.sector[static_cast<std::size_t>(i)] != EVEN) {
                return false;
            }
        }
    }
    for (int64_t i = 0; i < s.n; ++i) {
        const bool nonzero = s.readout[2 * i] != 0.0 || s.readout[2 * i + 1] != 0.0;
        if (nonzero && lay.sector[static_cast<std::size_t>(i)] != ODD) {
            return false;
        }
    }
    return true;
}

// Dense rows x cols block (column-major) of one term restricted to row_sector x col_sector.
std::vector<double> dense_block(const ak_system& s, int64_t term, const Layout& lay,
                                int8_t row_sector, int8_t col_sector, int64_t rows, int64_t cols) {
    std::vector<double> block(static_cast<std::size_t>(rows * cols), 0.0);
    for (int64_t k = 0; k < s.nnz; ++k) {
        const auto r = static_cast<std::size_t>(s.row[k]);
        const auto c = static_cast<std::size_t>(s.col[k]);
        if (lay.sector[r] == row_sector && lay.sector[c] == col_sector) {
            block[col_major(lay.pos[r], lay.pos[c], rows)] = s.values[term * s.nnz + k];
        }
    }
    return block;
}

// Checks block ~= p q with p row-major [rows][rank] and q row-major [rank][cols]; block is
// column-major.
bool id_ok(const std::vector<double>& block, const double* p, const double* q, int64_t rows,
           int64_t rank, int64_t cols) {
    double scale = 0.0;
    double residual = 0.0;
    for (int64_t j = 0; j < cols; ++j) {
        for (int64_t i = 0; i < rows; ++i) {
            double approx = 0.0;
            for (int64_t r = 0; r < rank; ++r) {
                approx += p[i * rank + r] * q[r * cols + j];
            }
            const double b = block[col_major(i, j, rows)];
            scale = std::max(scale, std::fabs(b));
            residual = std::max(residual, std::fabs(approx - b));
        }
    }
    return residual <= ID_RTOL * scale;
}

bool id_ok_all(const ak_system& s, const Layout& lay) {
    const auto block_eo = dense_block(s, AK_RABI_TERM, lay, EVEN, ODD, s.n_even, s.n_odd);
    const auto block_oe = dense_block(s, AK_RABI_TERM, lay, ODD, EVEN, s.n_odd, s.n_even);
    return id_ok(block_eo, s.p_e, s.q_e, s.n_even, s.rank_eo, s.n_odd) &&
           id_ok(block_oe, s.p_o, s.q_o, s.n_odd, s.rank_oe, s.n_even);
}

bool structure_ok(const ak_system& s, Layout& lay) {
    return basic_ok(s) && values_finite(s) && pattern_ok(s) && is_permutation(s.order, s.n) &&
           partition_ok(s, lay) && parity_ok(s, lay) && id_ok_all(s, lay);
}

// Row-major [rows][cols] to column-major.
std::vector<double> to_column_major(const double* src, int64_t rows, int64_t cols) {
    std::vector<double> out(static_cast<std::size_t>(rows * cols));
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; ++j) {
            out[col_major(i, j, rows)] = src[i * cols + j];
        }
    }
    return out;
}

// Values of the states in `sector`, ordered by their index inside that sector.
std::vector<double> gather_sector(const double* v, const Layout& lay, int8_t sector,
                                  int64_t count) {
    std::vector<double> out(static_cast<std::size_t>(count));
    for (int64_t i = 0; i < lay.n; ++i) {
        const auto state = static_cast<std::size_t>(i);
        if (lay.sector[state] == sector) {
            out[static_cast<std::size_t>(lay.pos[state])] = v[i];
        }
    }
    return out;
}

void fill_terms(const ak_system& s, const Layout& lay, Plan& plan) {
    for (int64_t p = 0; p < AK_TERMS; ++p) {
        if (p != AK_RABI_TERM) {
            plan.dense_ee[p] = dense_block(s, p, lay, EVEN, EVEN, lay.n_even, lay.n_even);
            plan.dense_oo[p] = dense_block(s, p, lay, ODD, ODD, lay.n_odd, lay.n_odd);
        }
        plan.rhs_even[p] = gather_sector(s.rhs + p * s.n, lay, EVEN, lay.n_even);
    }
}

void fill_readout(const ak_system& s, const Layout& lay, Plan& plan) {
    plan.readout_odd.assign(static_cast<std::size_t>(2 * lay.n_odd), 0.0);
    for (int64_t i = 0; i < lay.n; ++i) {
        const auto state = static_cast<std::size_t>(i);
        if (lay.sector[state] == ODD) {
            const auto slot = static_cast<std::size_t>(2 * lay.pos[state]);
            plan.readout_odd[slot] = s.readout[2 * i];
            plan.readout_odd[slot + 1] = s.readout[2 * i + 1];
        }
    }
}

void fill_plan(const ak_system& s, const Layout& lay, Plan& plan) {
    plan.n_even = lay.n_even;
    plan.n_odd = lay.n_odd;
    plan.rank_eo = s.rank_eo;
    plan.rank_oe = s.rank_oe;
    fill_terms(s, lay, plan);
    fill_readout(s, lay, plan);
    plan.p_e = to_column_major(s.p_e, s.n_even, s.rank_eo);
    plan.q_e = to_column_major(s.q_e, s.rank_eo, s.n_odd);
    plan.p_o = to_column_major(s.p_o, s.n_odd, s.rank_oe);
    plan.q_o = to_column_major(s.q_o, s.rank_oe, s.n_even);
}

ak_status build_plan(const ak_system& s, std::unique_ptr<Plan>& out) {
    Layout lay;
    if (!structure_ok(s, lay)) {
        return AK_E_SHAPE;
    }
    auto plan = std::make_unique<Plan>();
    fill_plan(s, lay, *plan);
    out = std::move(plan);
    return AK_OK;
}

} // namespace

extern "C" AK_EXPORT ak_status ak_plan_create(const ak_system* sys, ak_plan* out) {
    if (sys == nullptr || out == nullptr) {
        return AK_E_SHAPE;
    }
    try {
        std::unique_ptr<Plan> plan;
        const ak_status status = build_plan(*sys, plan);
        if (status != AK_OK) {
            return status;
        }
        std::lock_guard<std::mutex> lock(g_mutex);
        g_plans.push_back(std::move(plan));
        *out = static_cast<ak_plan>(g_plans.size() - 1);
        return AK_OK;
    } catch (...) {
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT ak_status ak_plan_destroy(ak_plan plan) {
    try {
        std::lock_guard<std::mutex> lock(g_mutex);
        const bool known = plan >= 0 && static_cast<std::size_t>(plan) < g_plans.size() &&
                           g_plans[static_cast<std::size_t>(plan)] != nullptr;
        if (!known) {
            return AK_E_PLAN;
        }
        g_plans[static_cast<std::size_t>(plan)].reset();
        return AK_OK;
    } catch (...) {
        return AK_E_MEMORY;
    }
}
