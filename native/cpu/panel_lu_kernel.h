#ifndef ALKALICHI_CPU_PANEL_LU_KERNEL_H
#define ALKALICHI_CPU_PANEL_LU_KERNEL_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

// Target attribute of the kernels: panel_lu_avx2.cpp defines it before including this header.
#ifndef PANEL_TARGET
#define PANEL_TARGET
#endif

// Entry points per instruction set: panel_lu.cpp (baseline ISA), panel_lu_avx2.cpp (x86_64 only).
namespace ak_base {
int factor_matrix(int n, double* a, int* piv);
} // namespace ak_base

namespace ak_avx2 {
PANEL_TARGET int factor_matrix(int n, double* a, int* piv);
} // namespace ak_avx2

namespace {

// Columns factored before the trailing ones are updated. n = 75 / 150 / 240 / 300, one thread:
// 20 / 113 / 343 / 659 us with AVX2 on a Ryzen 3 4100, 25 / 130 / 502 / 929 us on an M3 Max; panels
// of 8 are slower on both (2026-12-26).
constexpr int64_t PANEL = 4;

// Columns [begin, end) of a eliminated one by one, their row swaps applied to every column.
// Returns 0, or k + 1 when the pivot of column k is exactly zero.
PANEL_TARGET int factor_panel(int64_t n, int64_t begin, int64_t end, double* a, int* piv) {
    for (int64_t k = begin; k < end; ++k) {
        double* ak = a + k * n;
        int64_t p = k;
        for (int64_t i = k + 1; i < n; ++i) {
            if (std::abs(ak[i]) > std::abs(ak[p])) {
                p = i;
            }
        }
        piv[k] = static_cast<int>(p);
        if (ak[p] == 0.0) {
            return static_cast<int>(k + 1);
        }
        if (p != k) {
            for (int64_t j = 0; j < n; ++j) {
                std::swap(a[k + j * n], a[p + j * n]);
            }
        }
        const double r = 1.0 / ak[k];
        for (int64_t i = k + 1; i < n; ++i) {
            ak[i] *= r;
        }
        for (int64_t j = k + 1; j < end; ++j) {
            double* __restrict aj = a + j * n;
            const double x = aj[k];
            for (int64_t i = k + 1; i < n; ++i) {
                aj[i] -= ak[i] * x;
            }
        }
    }
    return 0;
}

// A trailing column aj after the panel at rows and columns begin .. begin + PANEL, l its columns
// [PANEL][n]: the rows of U in the panel, then the rows below less the product of the two.
PANEL_TARGET void update_column(int64_t n, int64_t begin, const double* l, double* __restrict aj) {
    double u[PANEL];
    for (int64_t k = 0; k < PANEL; ++k) {
        u[k] = aj[begin + k];
        for (int64_t m = 0; m < k; ++m) {
            u[k] -= l[begin + k + m * n] * u[m];
        }
        aj[begin + k] = u[k];
    }
    for (int64_t i = begin + PANEL; i < n; ++i) {
        double sum = 0.0;
        for (int64_t k = 0; k < PANEL; ++k) {
            sum += l[i + k * n] * u[k];
        }
        aj[i] -= sum;
    }
}

PANEL_TARGET int factor_panels(int n, double* a, int* piv) {
    for (int64_t begin = 0; begin < n; begin += PANEL) {
        const int64_t end = std::min<int64_t>(n, begin + PANEL);
        const int info = factor_panel(n, begin, end, a, piv);
        if (info != 0) {
            return info;
        }
        for (int64_t j = end; j < n; ++j) { // none after a last panel short of PANEL columns
            update_column(n, begin, a + begin * n, a + j * n);
        }
    }
    return 0;
}

} // namespace

#endif // ALKALICHI_CPU_PANEL_LU_KERNEL_H
