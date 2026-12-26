// The tables of a trapped slab contracted with the rate pairs at the nodes the pixels read:
// ak_contract_rates, the sums of alkalichi/pumping.py _contracted.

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

constexpr int64_t FUSED = 4;          // rate pairs summed per pass over a chunk of the sums
constexpr int64_t WIDTH_CHUNK = 2048; // doubles of a table row per pool task: 16 KB per column

bool all_aligned(std::initializer_list<const void*> arrays) {
    return std::all_of(arrays.begin(), arrays.end(), [](const void* a) { return aligned(a); });
}

bool any_null(std::initializer_list<const void*> arrays) {
    return std::any_of(arrays.begin(), arrays.end(), [](const void* a) { return a == nullptr; });
}

// out[0 .. n) += sum_m w[m] table[m stride .. + n) over `pairs` <= FUSED rate pairs.
void add_pairs(const double* __restrict table, int64_t stride, const double* w, int64_t pairs,
               int64_t n, double* __restrict out) {
    if (pairs == FUSED) {
        const double *t1 = table + stride, *t2 = t1 + stride, *t3 = t2 + stride;
        for (int64_t x = 0; x < n; ++x) {
            out[x] += w[0] * table[x] + w[1] * t1[x] + w[2] * t2[x] + w[3] * t3[x];
        }
    } else {
        for (int64_t m = 0; m < pairs; ++m) {
            for (int64_t x = 0; x < n; ++x) {
                out[x] += w[m] * table[m * stride + x];
            }
        }
    }
}

// Entries [begin, end) of the rows of coarse node i: the node's table is read once for all its
// columns.
void contract_chunk(const ak_rate_contraction& c, int64_t i, int64_t begin, int64_t end,
                    double* rows) {
    const double* table = c.table + i * c.n_pairs * c.width + begin;
    for (int64_t l = c.starts[i]; l < c.starts[i + 1]; ++l) {
        std::fill(rows + l * c.width + begin, rows + l * c.width + end, 0.0);
    }
    for (int64_t m = 0; m < c.n_pairs; m += FUSED) {
        for (int64_t l = c.starts[i]; l < c.starts[i + 1]; ++l) {
            add_pairs(table + m * c.width, c.width, c.pairs + c.columns[l] * c.n_pairs + m,
                      std::min(FUSED, c.n_pairs - m), end - begin, rows + l * c.width + begin);
        }
    }
}

// Node p of the output: its base row plus the interpolation of its two coarse rows.
void write_node(const ak_rate_contraction& c, const double* rows, int64_t p, double* out) {
    const double s = c.weight[p];
    const double* low = rows + c.low[p] * c.width;
    const double* high = rows + c.high[p] * c.width;
    const double* base = c.base == nullptr ? nullptr : c.base + c.base_row[p] * c.width;
    double* row = out + c.out_row[p] * c.width;
    if (base == nullptr) {
        for (int64_t x = 0; x < c.width; ++x) {
            row[x] = (1.0 - s) * low[x] + s * high[x];
        }
    } else {
        for (int64_t x = 0; x < c.width; ++x) {
            row[x] = base[x] + ((1.0 - s) * low[x] + s * high[x]);
        }
    }
}

// starts runs from 0 upward without decreasing and every column is one of pairs'.
bool rows_fit(const ak_rate_contraction& c) {
    if (c.starts[0] != 0 || !std::is_sorted(c.starts, c.starts + c.n_coarse + 1)) {
        return false;
    }
    return std::all_of(c.columns, c.columns + c.starts[c.n_coarse],
                       [&c](int64_t k) { return k >= 0 && k < c.n_columns; });
}

// Every node reads rows, and a base row, that exist and writes a row of out. After rows_fit.
bool nodes_fit(const ak_rate_contraction& c) {
    const int64_t n_rows = c.starts[c.n_coarse];
    for (int64_t p = 0; p < c.count; ++p) {
        if (c.low[p] < 0 || c.low[p] >= n_rows || c.high[p] < 0 || c.high[p] >= n_rows ||
            (c.base != nullptr && (c.base_row[p] < 0 || c.base_row[p] >= c.n_base)) ||
            c.out_row[p] < 0 || c.out_row[p] >= c.n_out) {
            return false;
        }
    }
    return true;
}

ak_status check_contraction(const ak_rate_contraction* c, const double* out) {
    if (c == nullptr ||
        any_null({out, c->table, c->pairs, c->starts, c->columns, c->low, c->high, c->weight,
                  c->out_row}) ||
        (c->base != nullptr && c->base_row == nullptr)) {
        return AK_E_ARG;
    } else if (!all_aligned({out, c->table, c->pairs, c->starts, c->columns, c->low, c->high,
                             c->weight, c->base, c->base_row, c->out_row})) {
        return AK_E_ALIGN;
    } else if (c->n_coarse < 1 || c->n_pairs < 1 || c->n_columns < 1 || c->width < 1 ||
               c->n_out < 1 || c->count < 0 || (c->base != nullptr && c->n_base < 0) ||
               !rows_fit(*c) || !nodes_fit(*c)) {
        return AK_E_SHAPE;
    } else {
        return AK_OK;
    }
}

void contract(const ak_rate_contraction& c, double* out) {
    const int32_t threads = std::min(c.n_threads, Pool::physical_cores());
    // not zeroed: contract_chunk fills it on the threads that sum it
    const std::unique_ptr<double[]> rows(new double[c.starts[c.n_coarse] * c.width]);
    std::vector<int64_t> read; // the coarse nodes with a row
    for (int64_t i = 0; i < c.n_coarse; ++i) {
        if (c.starts[i] < c.starts[i + 1]) {
            read.push_back(i);
        }
    }
    const int64_t chunks = (c.width + WIDTH_CHUNK - 1) / WIDTH_CHUNK;
    parallel_for(std::ssize(read) * chunks, threads, 1, [&](int64_t t, int32_t) {
        const int64_t begin = t % chunks * WIDTH_CHUNK;
        contract_chunk(c, read[t / chunks], begin, std::min(c.width, begin + WIDTH_CHUNK),
                       rows.get());
    });
    // a task of output nodes moves about one chunk
    parallel_for(c.count, threads, std::max<int64_t>(1, WIDTH_CHUNK / c.width),
                 [&](int64_t p, int32_t) { write_node(c, rows.get(), p, out); });
}

} // namespace

extern "C" AK_EXPORT ak_status ak_contract_rates(const ak_rate_contraction* contraction,
                                                 double* out) {
    const ak_status checked = check_contraction(contraction, out);
    if (checked != AK_OK) {
        return checked;
    }
    try {
        contract(*contraction, out);
        return AK_OK;
    } catch (...) { // std::bad_alloc, or a pool thread that cannot start
        return AK_E_MEMORY;
    }
}
