// The tables of a trapped slab contracted with the rate functions at the nodes the pixels read:
// ak_contract_rates, the sums of alkalichi/native.py contract_rates.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <vector>

#include "alkalichi/backend.h"
#include "checks.h"
#include "export.h"
#include "pool.h"

namespace {

constexpr int64_t FUSED = 4; // rows summed per pass over a chunk of the sums
// Entries of the rows summed at once, 16 KB: the FUSED table rows that every row of a stored node
// reads stay in the L1 cache. One beam's five sums at the working point take 0.96 ms, two beams'
// 510 items 2.5 ms with 5 classes and 55 ms with 116 (512: 0.92, 3.5 and 68 ms; M3 Max,
// 2026-12-28).
constexpr int64_t PANEL = 2048;

bool all_aligned(std::initializer_list<const void*> arrays) {
    return std::all_of(arrays.begin(), arrays.end(), [](const void* a) { return aligned(a); });
}

bool any_null(std::initializer_list<const void*> arrays) {
    return std::any_of(arrays.begin(), arrays.end(), [](const void* a) { return a == nullptr; });
}

bool known_precision(int32_t precision) { return precision == AK_F64 || precision == AK_F32; }

// out[0 .. n) += sum_k w[k] rows[k][0 .. n) over count <= FUSED rows, in float64.
template <class T>
void add_rows(const T* const* rows, const double* w, int64_t count, int64_t n,
              double* __restrict out) {
    if (std::all_of(w, w + count, [](double v) { return v == 0.0; })) {
        return; // a line without light, a term of no weight
    } else if (count == FUSED) {
        const T *r0 = rows[0], *r1 = rows[1], *r2 = rows[2], *r3 = rows[3];
        const double w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
        for (int64_t x = 0; x < n; ++x) {
            out[x] += w0 * static_cast<double>(r0[x]) + w1 * static_cast<double>(r1[x]) +
                      w2 * static_cast<double>(r2[x]) + w3 * static_cast<double>(r3[x]);
        }
    } else {
        for (int64_t k = 0; k < count; ++k) {
            for (int64_t x = 0; x < n; ++x) {
                out[x] += w[k] * static_cast<double>(rows[k][x]);
            }
        }
    }
}

// Entries [begin, begin + n) of the rows l of stored node i into rows [n_rows][n]: the node's table
// is read once for all its columns.
template <class T>
void contract_node(const ak_rate_contraction& c, int64_t i, int64_t begin, int64_t n,
                   double* rows) {
    const T* table = static_cast<const T*>(c.table) + i * c.n_functions * c.width + begin;
    std::fill(rows + c.starts[i] * n, rows + c.starts[i + 1] * n, 0.0);
    for (int64_t m = 0; m < c.n_functions; m += FUSED) {
        const int64_t count = std::min(FUSED, c.n_functions - m);
        const T* fused[FUSED];
        for (int64_t k = 0; k < count; ++k) {
            fused[k] = table + (m + k) * c.width;
        }
        for (int64_t l = c.starts[i]; l < c.starts[i + 1]; ++l) {
            add_rows(fused, c.functions + c.columns[l] * c.n_functions + m, count, n, rows + l * n);
        }
    }
}

// Entries [begin, begin + n) of item p of the output, from the rows of contract_node.
template <class Out>
void write_item(const ak_rate_contraction& c, const double* rows, int64_t p, int64_t begin,
                int64_t n, Out* out) {
    double sum[PANEL];
    if (c.base == nullptr) {
        std::fill(sum, sum + n, 0.0);
    } else {
        std::copy_n(c.base + c.base_row[p] * c.width + begin, n, sum);
    }
    for (int64_t t = 0; t < c.n_terms; t += FUSED) {
        const int64_t count = std::min(FUSED, c.n_terms - t);
        const double* fused[FUSED];
        for (int64_t k = 0; k < count; ++k) {
            fused[k] = rows + c.rows[p * c.n_terms + t + k] * n;
        }
        add_rows(fused, c.weights + p * c.n_terms + t, count, n, sum);
    }
    Out* item = out + c.out_row[p] * c.width + begin;
    for (int64_t x = 0; x < n; ++x) {
        item[x] = static_cast<Out>(sum[x]);
    }
}

// starts runs from 0 upward without decreasing and every column is one of functions'.
bool rows_fit(const ak_rate_contraction& c) {
    if (c.starts[0] != 0 || !std::is_sorted(c.starts, c.starts + c.n_stored + 1)) {
        return false;
    }
    return std::all_of(c.columns, c.columns + c.starts[c.n_stored],
                       [&c](int64_t k) { return k >= 0 && k < c.n_columns; });
}

// Every item reads rows, and a base row, that exist and writes a row of out. After rows_fit.
bool items_fit(const ak_rate_contraction& c) {
    const int64_t n_rows = c.starts[c.n_stored];
    if (!std::all_of(c.rows, c.rows + c.count * c.n_terms,
                     [n_rows](int64_t l) { return l >= 0 && l < n_rows; })) {
        return false;
    }
    for (int64_t p = 0; p < c.count; ++p) {
        if ((c.base != nullptr && (c.base_row[p] < 0 || c.base_row[p] >= c.n_base)) ||
            c.out_row[p] < 0 || c.out_row[p] >= c.n_out) {
            return false;
        }
    }
    return true;
}

ak_status check_contraction(const ak_rate_contraction* c, const void* out) {
    if (c == nullptr ||
        any_null({out, c->table, c->functions, c->starts, c->columns, c->rows, c->weights,
                  c->out_row}) ||
        (c->base != nullptr && c->base_row == nullptr)) {
        return AK_E_ARG;
    } else if (!all_aligned({out, c->table, c->functions, c->starts, c->columns, c->rows,
                             c->weights, c->base, c->base_row, c->out_row})) {
        return AK_E_ALIGN;
    } else if (!known_precision(c->table_precision) || !known_precision(c->out_precision) ||
               c->n_stored < 1 || c->n_functions < 1 || c->n_columns < 1 || c->width < 1 ||
               c->n_terms < 1 || c->n_out < 1 || c->count < 0 ||
               (c->base != nullptr && c->n_base < 0) || !rows_fit(*c) || !items_fit(*c)) {
        return AK_E_SHAPE;
    } else {
        return AK_OK;
    }
}

template <class T, class Out> void contract(const ak_rate_contraction& c, Out* out) {
    const int32_t threads = std::clamp<int32_t>(c.n_threads, 1, Pool::physical_cores());
    std::vector<int64_t> read; // the stored nodes with a row
    for (int64_t i = 0; i < c.n_stored; ++i) {
        if (c.starts[i] < c.starts[i + 1]) {
            read.push_back(i);
        }
    }
    // not zeroed: contract_node fills it on the threads that sum it
    const std::unique_ptr<double[]> rows(
        new double[c.starts[c.n_stored] * std::min(c.width, PANEL)]);
    for (int64_t begin = 0; begin < c.width; begin += PANEL) {
        const int64_t n = std::min(PANEL, c.width - begin);
        parallel_for(std::ssize(read), threads, 1, [&](int64_t i, int32_t) {
            contract_node<T>(c, read[i], begin, n, rows.get());
        });
        // a task of items moves about one panel
        parallel_for(c.count, threads, PANEL / n,
                     [&](int64_t p, int32_t) { write_item(c, rows.get(), p, begin, n, out); });
    }
}

template <class T> void contract_into(const ak_rate_contraction& c, void* out) {
    if (c.out_precision == AK_F64) {
        contract<T>(c, static_cast<double*>(out));
    } else {
        contract<T>(c, static_cast<float*>(out));
    }
}

} // namespace

extern "C" AK_EXPORT ak_status ak_contract_rates(const ak_rate_contraction* contraction,
                                                 void* out) {
    const ak_status checked = check_contraction(contraction, out);
    if (checked != AK_OK) {
        return checked;
    }
    try {
        if (contraction->table_precision == AK_F64) {
            contract_into<double>(*contraction, out);
        } else {
            contract_into<float>(*contraction, out);
        }
        return AK_OK;
    } catch (...) { // std::bad_alloc, or a pool thread that cannot start
        return AK_E_MEMORY;
    }
}
