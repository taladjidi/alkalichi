// The HODLR convolution of a radial slab (hierarchical.h): the product of
// alkalichi/hierarchical.py product, on the pixel-major blocks of slab.cpp's matrix pass.
#include "hierarchical.h"

#include <algorithm>

namespace {

constexpr int64_t PRODUCT_ROWS = 4;       // output rows per step of rows_times, in registers
constexpr int64_t MAX_PRODUCT_WIDTH = 12; // widest rows_times kernel; wider fields go by pairs
constexpr int64_t SEND_ROWS = 8;     // rank rows per send task: 30 tasks at n = 2048, ranks ~33
constexpr int64_t RECEIVE_ROWS = 32; // output rows per receive task: 58 tasks at P = 1858

// out[i][c] (+)= sum_j a[i a_stride + j] in[j width + c] for i < rows, j < inner and the K
// columns c: PRODUCT_ROWS rows at a time, j ascending for each.
template <int K, bool ADD>
void rows_times(const double* a, int64_t a_stride, int64_t inner, const double* in, int64_t width,
                double* out, int64_t rows) {
    int64_t i = 0;
    for (; i + PRODUCT_ROWS <= rows; i += PRODUCT_ROWS) {
        double acc[PRODUCT_ROWS][K] = {};
        for (int64_t j = 0; j < inner; ++j) {
            const double* f = in + j * width;
            for (int64_t r = 0; r < PRODUCT_ROWS; ++r) {
                const double x = a[(i + r) * a_stride + j];
                for (int c = 0; c < K; ++c) {
                    acc[r][c] += x * f[c];
                }
            }
        }
        for (int64_t r = 0; r < PRODUCT_ROWS; ++r) {
            for (int c = 0; c < K; ++c) {
                out[(i + r) * width + c] = ADD ? out[(i + r) * width + c] + acc[r][c] : acc[r][c];
            }
        }
    }
    for (; i < rows; ++i) {
        double acc[K] = {};
        for (int64_t j = 0; j < inner; ++j) {
            for (int c = 0; c < K; ++c) {
                acc[c] += a[i * a_stride + j] * in[j * width + c];
            }
        }
        for (int c = 0; c < K; ++c) {
            out[i * width + c] = ADD ? out[i * width + c] + acc[c] : acc[c];
        }
    }
}

// rows_times of the first `columns` (even) columns: one kernel up to MAX_PRODUCT_WIDTH, else
// column pairs.
template <bool ADD>
void times(int64_t columns, const double* a, int64_t a_stride, int64_t inner, const double* in,
           int64_t width, double* out, int64_t rows) {
    switch (columns) {
    case 2:
        return rows_times<2, ADD>(a, a_stride, inner, in, width, out, rows);
    case 4:
        return rows_times<4, ADD>(a, a_stride, inner, in, width, out, rows);
    case 6:
        return rows_times<6, ADD>(a, a_stride, inner, in, width, out, rows);
    case 8:
        return rows_times<8, ADD>(a, a_stride, inner, in, width, out, rows);
    case 10:
        return rows_times<10, ADD>(a, a_stride, inner, in, width, out, rows);
    case MAX_PRODUCT_WIDTH:
        return rows_times<MAX_PRODUCT_WIDTH, ADD>(a, a_stride, inner, in, width, out, rows);
    default:
        for (int64_t c = 0; c < columns; c += 2) {
            rows_times<2, ADD>(a, a_stride, inner, in + c, width, out + c, rows);
        }
    }
}

// Rows of one half of level l.
int64_t half_rows(const Hierarchical& h, int64_t level) { return h.leaf << (h.levels - level - 1); }

} // namespace

ak_status copy_hierarchical(const ak_slab_medium& m, int64_t rows, Hierarchical& h) {
    if (m.levels < 0 || m.levels > AK_SLAB_MAX_LEVELS || m.leaf < 1) {
        return AK_E_SHAPE;
    }
    h.levels = m.levels;
    h.leaf = m.leaf;
    h.rows = rows;
    if (rows > h.leaf << h.levels) {
        return AK_E_SHAPE; // a mask pixel past the matrix
    }
    const int64_t size = h.leaf << h.levels;
    int64_t entries = size * h.leaf; // the diagonal blocks
    int64_t sent_rows = 0;
    for (int64_t l = 0; l < h.levels; ++l) {
        const int64_t k = m.ranks[l];
        if (k < 0 || k > half_rows(h, l)) {
            return AK_E_SHAPE;
        }
        h.ranks.push_back(k);
        h.left_at.push_back(entries);
        h.right_at.push_back(entries + size * k); // left_l holds 2^(l+1) h k = size k
        h.sent_at.push_back(sent_rows);
        entries += 2 * size * k;
        for (int64_t half = 0; half < int64_t{2} << l; ++half) {
            for (int64_t first = 0; first < k; first += SEND_ROWS) {
                h.sends.push_back({l, half, first, std::min(k, first + SEND_ROWS)});
            }
        }
        sent_rows += (int64_t{2} << l) * k;
    }
    h.sent_at.push_back(sent_rows); // the total, for sent_size
    h.factors.assign(m.convolution, m.convolution + entries);
    return AK_OK;
}

int64_t sent_size(const Hierarchical& h, int64_t width) { return h.sent_at.back() * width; }

int64_t receive_tasks(const Hierarchical& h) { return (h.rows + RECEIVE_ROWS - 1) / RECEIVE_ROWS; }

void send(const Hierarchical& h, const double* in, int64_t width, int64_t columns, double* sent,
          int64_t task) {
    const SendTask& t = h.sends[static_cast<std::size_t>(task)];
    const auto l = static_cast<std::size_t>(t.level);
    const int64_t n = half_rows(h, t.level), k = h.ranks[l], start = t.half * n;
    const int64_t inner = std::clamp<int64_t>(h.rows - start, 0, n); // columns past rows are 0
    const double* right = h.factors.data() + h.right_at[l] + (t.half * k + t.first) * n;
    double* out = sent + (h.sent_at[l] + t.half * k + t.first) * width;
    times<false>(columns, right, n, inner, in + start * width, width, out, t.last - t.first);
}

void receive(const Hierarchical& h, const double* in, const double* sent, int64_t width,
             int64_t columns, double* out, int64_t task) {
    const int64_t last = std::min(h.rows, (task + 1) * RECEIVE_ROWS);
    for (int64_t a = task * RECEIVE_ROWS; a < last;) { // by leaf: one half of each level
        const int64_t q = a / h.leaf, start = q * h.leaf, b = std::min(last, start + h.leaf);
        const double* diagonal = h.factors.data() + (q * h.leaf + a - start) * h.leaf;
        times<false>(columns, diagonal, h.leaf, std::min(h.leaf, h.rows - start),
                     in + start * width, width, out + a * width, b - a);
        for (int64_t l = 0; l < h.levels; ++l) {
            const auto level = static_cast<std::size_t>(l);
            const int64_t n = half_rows(h, l), k = h.ranks[level], half = a / n;
            const double* left = h.factors.data() + h.left_at[level] + a * k; // [half][n][k]
            const double* partner = sent + (h.sent_at[level] + (half ^ 1) * k) * width;
            times<true>(columns, left, k, k, partner, width, out + a * width, b - a);
        }
        a = b;
    }
}
