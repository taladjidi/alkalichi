#ifndef ALKALICHI_CPU_BLOCKED_H
#define ALKALICHI_CPU_BLOCKED_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>

// Blocked dense kernels for the pumping items (pumping.cpp, n = 24 to 96): one register-tiled
// product (subtract_product) does the sums over lines, the products and every update of a blocked,
// row-pivoted LU. Column-major, sizes int as in LAPACK. small.h holds the unblocked kernels of the
// blocks up to n = 29 of the pole setup, which also run on the GPU.

// Four doubles: one AVX2 register, two NEON or SSE2 ones.
typedef double Lanes4 __attribute__((vector_size(4 * sizeof(double))));
typedef double Lanes2 __attribute__((vector_size(2 * sizeof(double))));

// Columns of a register tile. With 8 rows it holds 48 values: 24 of the 32 NEON registers, 12 of
// the 16 AVX2 ones, the rest for one column of A and the broadcasts of B.
constexpr int TILE_COLUMNS = 6;
// Columns of an LU panel. 8 measured fastest among 4, 6, 8, 12 and 16 at n = 96
// (benchmarks/profiles/2026-12-22-pumping-kernel.md).
constexpr int PANEL = 8;

template <class V> inline V load(const double* p) {
    V v;
    std::memcpy(&v, p, sizeof(V));
    return v;
}

// One tile of subtract_product: R vectors V of rows by N columns, held in registers over the k
// terms of the product.
template <class V, int R, int N>
inline void tile(int k, const double* a, int64_t lda, const double* b, int64_t ldb,
                 const double* in, int64_t ldin, double* out, int64_t ldout) {
    constexpr int W = sizeof(V) / sizeof(double);
    V c[N][R];
    for (int j = 0; j < N; ++j) {
        for (int r = 0; r < R; ++r) {
            c[j][r] = in == nullptr ? V{} : load<V>(in + j * ldin + r * W);
        }
    }
    for (int l = 0; l < k; ++l) {
        V x[R];
        for (int r = 0; r < R; ++r) {
            x[r] = load<V>(a + l * lda + r * W);
        }
        for (int j = 0; j < N; ++j) {
            const double y = b[l + j * ldb];
            for (int r = 0; r < R; ++r) {
                c[j][r] -= x[r] * y;
            }
        }
    }
    for (int j = 0; j < N; ++j) {
        for (int r = 0; r < R; ++r) {
            std::memcpy(out + j * ldout + r * W, &c[j][r], sizeof(V));
        }
    }
}

// The tiles of N columns over rows [i, m) in steps of R vectors V; returns the first row left.
template <class V, int R, int N>
inline int tile_rows(int i, int m, int k, const double* a, int64_t lda, const double* b,
                     int64_t ldb, const double* in, int64_t ldin, double* out, int64_t ldout) {
    constexpr int STEP = R * int(sizeof(V) / sizeof(double));
    for (; i + STEP <= m; i += STEP) {
        tile<V, R, N>(k, a + i, lda, b, ldb, in == nullptr ? in : in + i, ldin, out + i, ldout);
    }
    return i;
}

// subtract_product on N columns.
template <int N>
inline void tile_columns(int m, int k, const double* a, int64_t lda, const double* b, int64_t ldb,
                         const double* in, int64_t ldin, double* out, int64_t ldout) {
    int i = 0;
    if constexpr (N == 1) {
        i = tile_rows<Lanes4, 4, N>(i, m, k, a, lda, b, ldb, in, ldin, out, ldout);
    }
    i = tile_rows<Lanes4, 2, N>(i, m, k, a, lda, b, ldb, in, ldin, out, ldout);
    i = tile_rows<Lanes4, 1, N>(i, m, k, a, lda, b, ldb, in, ldin, out, ldout);
    i = tile_rows<Lanes2, 1, N>(i, m, k, a, lda, b, ldb, in, ldin, out, ldout);
    tile_rows<double, 1, N>(i, m, k, a, lda, b, ldb, in, ldin, out, ldout);
}

// The last n < N columns of subtract_product.
template <int N>
inline void last_columns(int n, int m, int k, const double* a, int64_t lda, const double* b,
                         int64_t ldb, const double* in, int64_t ldin, double* out, int64_t ldout) {
    if constexpr (N > 1) {
        if (n == N - 1) {
            tile_columns<N - 1>(m, k, a, lda, b, ldb, in, ldin, out, ldout);
        } else {
            last_columns<N - 1>(n, m, k, a, lda, b, ldb, in, ldin, out, ldout);
        }
    }
}

// out = in - A B with A m x k, B k x n, in and out m x n; in may be out, or nullptr for 0.
inline void subtract_product(int m, int n, int k, const double* a, int64_t lda, const double* b,
                             int64_t ldb, const double* in, int64_t ldin, double* out,
                             int64_t ldout) {
    int j = 0;
    for (; j + TILE_COLUMNS <= n; j += TILE_COLUMNS) {
        tile_columns<TILE_COLUMNS>(m, k, a, lda, b + j * ldb, ldb,
                                   in == nullptr ? in : in + j * ldin, ldin, out + j * ldout,
                                   ldout);
    }
    last_columns<TILE_COLUMNS>(n - j, m, k, a, lda, b + j * ldb, ldb,
                               in == nullptr ? in : in + j * ldin, ldin, out + j * ldout, ldout);
}

// Row in [0, n) of the entry of largest modulus of x. NaN never compares: it is taken only when all
// other entries are 0, so that a NaN item is not reported as a zero pivot.
inline int largest_entry(int n, const double* x) {
    Lanes4 top{};
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const Lanes4 v = load<Lanes4>(x + i);
        const Lanes4 size = v < 0.0 ? -v : v;
        top = size > top ? size : top;
    }
    double best = std::max(std::max(top[0], top[1]), std::max(top[2], top[3]));
    for (; i < n; ++i) {
        best = std::abs(x[i]) > best ? std::abs(x[i]) : best;
    }
    const double* hit = std::find_if(
        x, x + n, [best](double v) { return best > 0.0 ? std::abs(v) == best : v != 0.0; });
    return hit == x + n ? 0 : int(hit - x);
}

// LU of the m x n panel a (n <= PANEL), pivots among its first m_pivot rows, column by column
// (left-looking). piv[j] is the row swapped with row j. False on an exactly zero pivot.
inline bool factor_panel(int m, int m_pivot, int n, double* a, int64_t lda, int* piv) {
    for (int j = 0; j < n; ++j) {
        double* aj = a + j * lda;
        for (int l = 0; l < j; ++l) {
            for (int i = l + 1; i < j; ++i) {
                aj[i] -= a[i + l * lda] * aj[l];
            }
        }
        subtract_product(m - j, 1, j, a + j, lda, aj, lda, aj + j, lda, aj + j, lda);
        const int p = j + largest_entry(m_pivot - j, aj + j);
        piv[j] = p;
        if (aj[p] == 0.0) {
            return false;
        } else if (p != j) {
            for (int c = 0; c < n; ++c) {
                std::swap(a[j + c * lda], a[p + c * lda]);
            }
        }
        const double r = 1.0 / aj[j];
        for (int i = j + 1; i < m; ++i) {
            aj[i] *= r;
        }
    }
    return true;
}

// Minus the inverses of the unit lower and of the upper triangle of the n x n block a, each
// PANEL x PANEL with zeros outside its triangle: subtract_product with one is a triangular solve.
inline void invert_triangles(int n, const double* a, int64_t lda, double* lower, double* upper) {
    std::fill(lower, lower + PANEL * PANEL, 0.0);
    std::fill(upper, upper + PANEL * PANEL, 0.0);
    for (int l = 0; l < n; ++l) {
        const double* al = a + l * lda;
        double below[PANEL] = {}; // column l of L and of U outside the diagonal, padded with zeros
        double above[PANEL] = {};
        std::copy(al + l + 1, al + n, below + l + 1);
        std::copy(al, al + l, above);
        double column[PANEL] = {};
        lower[l + l * PANEL] = -1.0;
        for (int j = 0; j <= l; ++j) {
            const double x = lower[l + j * PANEL];
            for (int i = 0; i < PANEL; ++i) {
                lower[i + j * PANEL] -= below[i] * x;
                column[i] += upper[i + j * PANEL] * above[j];
            }
        }
        column[l] = 1.0;
        for (int i = 0; i < PANEL; ++i) {
            upper[i + l * PANEL] = -column[i] / al[l];
        }
    }
}

// b = -inverse b on the n x n_rhs block b (n <= PANEL), inverse from invert_triangles.
inline void apply_inverse(int n, int n_rhs, const double* inverse, double* b, int64_t ldb) {
    double copy[PANEL * TILE_COLUMNS];
    for (int j = 0; j < n_rhs; j += TILE_COLUMNS) {
        const int width = std::min(TILE_COLUMNS, n_rhs - j);
        double* block = b + j * ldb;
        for (int c = 0; c < width; ++c) {
            std::copy(block + c * ldb, block + c * ldb + n, copy + c * PANEL);
        }
        subtract_product(n, width, n, inverse, PANEL, copy, PANEL, nullptr, 0, block, ldb);
    }
}

// LU factors of the leading n x n block of a, with row interchanges inside it. The rows of L keep
// the order they had when their panel was factored: the solves interchange panel by panel.
struct BlockedLu {
    int n;
    const double* a;
    int64_t lda;
    int* piv;        // n; relative to the first row of the panel
    double* inverse; // blocked_lu_inverse_size(n)
};

// Doubles of BlockedLu::inverse: two PANEL x PANEL inverses per panel.
constexpr int64_t blocked_lu_inverse_size(int n) {
    return int64_t{2} * PANEL * PANEL * ((n + PANEL - 1) / PANEL);
}

// The elimination of the panel at row and column j on the m x n_rhs columns b, from row j on.
inline void eliminate_panel(const BlockedLu& lu, int j, int m, int n_rhs, double* b, int64_t ldb) {
    const int width = std::min(PANEL, lu.n - j);
    const double* lower = lu.inverse + int64_t{2} * PANEL * j;
    for (int c = 0; c < n_rhs; ++c) {
        double* x = b + j + c * ldb;
        for (int i = 0; i < width; ++i) {
            std::swap(x[i], x[lu.piv[j + i]]);
        }
    }
    apply_inverse(width, n_rhs, lower, b + j, ldb);
    const int below = j + width;
    subtract_product(m - below, n_rhs, width, lu.a + below + j * lu.lda, lu.lda, b + j, ldb,
                     b + below, ldb, b + below, ldb);
}

// Factors in place the leading n x n block of the m x n_columns matrix a (m, n_columns >= n). The
// rows and columns past n are eliminated with it: a = [[S, C], [B, A]] leaves B U^-1, L^-1 P C and
// A - B S^-1 C there. False on an exactly zero pivot.
inline bool blocked_factor(const BlockedLu& lu, int m, int n_columns, double* a) {
    const int n = lu.n;
    for (int j = 0; j < n; j += PANEL) {
        const int width = std::min(PANEL, n - j);
        double* block = a + j + j * lu.lda;
        if (!factor_panel(m - j, n - j, width, block, lu.lda, lu.piv + j)) {
            return false;
        }
        double* inverse = lu.inverse + int64_t{2} * PANEL * j;
        invert_triangles(width, block, lu.lda, inverse, inverse + PANEL * PANEL);
        const int right = j + width;
        eliminate_panel(lu, j, m, n_columns - right, a + right * lu.lda, lu.lda);
    }
    return true;
}

// b = L^-1 P b on n x n_rhs columns.
inline void blocked_forward(const BlockedLu& lu, int n_rhs, double* b, int64_t ldb) {
    for (int j = 0; j < lu.n; j += PANEL) {
        eliminate_panel(lu, j, lu.n, n_rhs, b, ldb);
    }
}

// b = U^-1 b on n x n_rhs columns.
inline void blocked_backward(const BlockedLu& lu, int n_rhs, double* b, int64_t ldb) {
    for (int j = (lu.n - 1) / PANEL * PANEL; j >= 0; j -= PANEL) {
        const double* upper = lu.inverse + int64_t{2} * PANEL * j + PANEL * PANEL;
        const int width = std::min(PANEL, lu.n - j);
        apply_inverse(width, n_rhs, upper, b + j, ldb);
        subtract_product(j, n_rhs, width, lu.a + j * lu.lda, lu.lda, b + j, ldb, b, ldb, b, ldb);
    }
}

#endif // ALKALICHI_CPU_BLOCKED_H
