// The tables of a trapped slab: the nodes that the pixels read (ak_used_nodes) and their rows
// contracted with the rate functions there (ak_contract_rates, the sums of alkalichi/native.py
// contract_rates).

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <vector>

#include "alkalichi/backend.h"
#include "checks.h"
#include "export.h"
#include "pool.h"
#include "slab_pixel.h"

namespace {

constexpr int64_t FUSED = 4; // rows summed per pass over a chunk of the sums
// Entries of the rows summed at once, 16 KB: the FUSED table rows that every row of a stored node
// reads stay in the L1 cache. One beam's five sums at the working point take 0.96 ms, two beams'
// 510 items 2.5 ms with 5 classes and 55 ms with 116 (512: 0.92, 3.5 and 68 ms; M3 Max,
// 2026-12-28).
constexpr int64_t PANEL = 2048;
constexpr int64_t LOOKUP_CHUNK = 4096; // pixels per pool task of ak_used_nodes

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

using Marks = std::vector<std::atomic<uint8_t>>; // of each node, by several threads at once

void mark(Marks& used, int64_t node) {
    std::atomic<uint8_t>& one = used[static_cast<std::size_t>(node)];
    if (one.load(std::memory_order_relaxed) == 0) { // no store: it would take the line from others
        one.store(1, std::memory_order_relaxed);
    }
}

// Pixels [begin, end) of one set on two axes: marks the four corners of each one's cell.
void mark_cells(const ak_pixel_lookup& s, const double* const* values, int64_t begin, int64_t end,
                Marks& used) {
    for (int64_t w = begin; w < end; ++w) {
        int32_t row = 0, column = 0;
        double t = 0.0;
        node_lookup(s.nodes[0], s.n_nodes[0], values[0][w], row, t);
        node_lookup(s.nodes[1], s.n_nodes[1], values[1][w], column, t);
        const int64_t lower = row * s.n_nodes[1] + column;
        for (const int64_t node :
             {lower, lower + 1, lower + s.n_nodes[1], lower + s.n_nodes[1] + 1}) {
            mark(used, node);
        }
    }
}

// Pixels [begin, end) of one set on three axes: the row-major node numbers of the four corners of
// each pixel's simplex, marked in used, and their weights into listed [8][pixels].
void list_simplex(const ak_pixel_lookup& s, const double* const* values, int64_t pixels,
                  int64_t begin, int64_t end, Marks& used, double* listed) {
    const int64_t strides[AK_SIMPLEX_AXES] = {s.n_nodes[1] * s.n_nodes[2], s.n_nodes[2], 1};
    for (int64_t w = begin; w < end; ++w) {
        double share[AK_SIMPLEX_AXES];
        int64_t step[AK_SIMPLEX_AXES], corner = 0;
        for (int a = 0; a < AK_SIMPLEX_AXES; ++a) {
            int32_t index = 0;
            double t = 0.0;
            node_lookup(s.nodes[a], s.n_nodes[a], values[a][w], index, t);
            corner += index * strides[a];
            int k = a; // insertion, stable: after every share that is not smaller
            for (; k > 0 && share[k - 1] < t; --k) {
                share[k] = share[k - 1];
                step[k] = step[k - 1];
            }
            share[k] = t;
            step[k] = strides[a];
        }
        double above = 1.0;
        for (int j = 0; j < CORNERS; ++j) {
            const double below = j < AK_SIMPLEX_AXES ? share[j] : 0.0;
            mark(used, corner);
            listed[j * pixels + w] = static_cast<double>(corner);
            listed[(CORNERS + j) * pixels + w] = above - below;
            above = below;
            corner += j < AK_SIMPLEX_AXES ? step[j] : 0;
        }
    }
}

ak_status check_lookup(const ak_pixel_lookup* s, const uint8_t* used, const double* const* listed) {
    if (s == nullptr || any_null({used, s->pixels, s->values})) {
        return AK_E_ARG;
    } else if (s->n_axes < 2 || s->n_axes > AK_SIMPLEX_AXES || s->n_sets < 1) {
        return AK_E_SHAPE;
    } else if ((s->n_axes == AK_SIMPLEX_AXES) != (listed != nullptr)) {
        return AK_E_ARG;
    }
    for (int32_t a = 0; a < s->n_axes; ++a) {
        if (s->nodes[a] == nullptr) {
            return AK_E_ARG;
        } else if (!aligned(s->nodes[a])) {
            return AK_E_ALIGN;
        } else if (s->n_nodes[a] < 2) {
            return AK_E_SHAPE;
        }
    }
    for (int32_t set = 0; set < s->n_sets; ++set) {
        if (s->pixels[set] < 0) {
            return AK_E_SHAPE;
        } else if (listed != nullptr && listed[set] == nullptr) {
            return AK_E_ARG;
        } else if (listed != nullptr && !aligned(listed[set])) {
            return AK_E_ALIGN;
        }
        for (int32_t a = 0; a < s->n_axes; ++a) {
            const double* values = s->values[set * s->n_axes + a];
            if (values == nullptr) {
                return AK_E_ARG;
            } else if (!aligned(values)) {
                return AK_E_ALIGN;
            }
        }
    }
    return AK_OK;
}

// listed's node numbers in the table counted among the used ones.
void number_nodes(const std::vector<double>& number, int64_t begin, int64_t end, double* listed) {
    for (int64_t e = begin; e < end; ++e) {
        listed[e] = number[static_cast<std::size_t>(listed[e])];
    }
}

void used_nodes(const ak_pixel_lookup& s, uint8_t* used, double* const* listed) {
    const int32_t threads = std::clamp<int32_t>(s.n_threads, 1, Pool::physical_cores());
    const int64_t n =
        std::accumulate(s.n_nodes, s.n_nodes + s.n_axes, int64_t{1}, std::multiplies<>());
    Marks marks(static_cast<std::size_t>(n));
    for (int32_t set = 0; set < s.n_sets; ++set) {
        const int64_t pixels = s.pixels[set];
        const double* const* values = s.values + s.n_axes * set;
        parallel_for((pixels + LOOKUP_CHUNK - 1) / LOOKUP_CHUNK, threads, 1,
                     [&](int64_t c, int32_t) {
                         const int64_t begin = c * LOOKUP_CHUNK;
                         const int64_t end = std::min(pixels, begin + LOOKUP_CHUNK);
                         if (listed == nullptr) {
                             mark_cells(s, values, begin, end, marks);
                         } else {
                             list_simplex(s, values, pixels, begin, end, marks, listed[set]);
                         }
                     });
    }
    for (int64_t k = 0; k < n; ++k) {
        used[k] = marks[static_cast<std::size_t>(k)].load(std::memory_order_relaxed);
    }
    if (listed == nullptr) {
        return;
    }
    std::vector<double> number(static_cast<std::size_t>(n));
    std::exclusive_scan(used, used + n, number.begin(), 0.0);
    for (int32_t set = 0; set < s.n_sets; ++set) {
        const int64_t entries = CORNERS * s.pixels[set];
        parallel_for((entries + LOOKUP_CHUNK - 1) / LOOKUP_CHUNK, threads, 1,
                     [&](int64_t c, int32_t) {
                         number_nodes(number, c * LOOKUP_CHUNK,
                                      std::min(entries, (c + 1) * LOOKUP_CHUNK), listed[set]);
                     });
    }
}

} // namespace

extern "C" AK_EXPORT ak_status ak_used_nodes(const ak_pixel_lookup* lookup, uint8_t* used,
                                             double* const* listed) {
    const ak_status checked = check_lookup(lookup, used, listed);
    if (checked != AK_OK) {
        return checked;
    }
    try {
        used_nodes(*lookup, used, listed);
        return AK_OK;
    } catch (...) { // std::bad_alloc, or a pool thread that cannot start
        return AK_E_MEMORY;
    }
}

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
