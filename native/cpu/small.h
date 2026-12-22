#ifndef ALKALICHI_CPU_SMALL_H
#define ALKALICHI_CPU_SMALL_H

#include <cmath>
#include <utility>

#include "host_device.h"

// Own column-major kernels for the small dense blocks of the pole setup (N3). Accelerate's
// dgetrf, dgetrs and dgemm do not scale over threads at n <= 29 (rev4 notes), so each thread runs
// these. Sizes are int, as in LAPACK. small_getrf and small_getrs also solve each pixel's warm
// start (slab_pixel.h unprecondition): in double on the CPU, in double or float on the GPU
// (native/cuda).

// LU factorisation with partial pivoting, as LAPACK dgetrf: piv[k] is the row swapped with row k.
// Returns 0, or k + 1 when the pivot of column k is exactly zero (the factorisation stops there).
template <class T> AK_HOST_DEVICE inline int small_getrf(int n, T* a, int* piv) {
    for (int k = 0; k < n; ++k) {
        int p = k;
        for (int i = k + 1; i < n; ++i) {
            if (std::abs(a[i + k * n]) > std::abs(a[p + k * n])) {
                p = i;
            }
        }
        piv[k] = p;
        if (a[p + k * n] == T(0)) {
            return k + 1;
        }
        if (p != k) {
            for (int j = 0; j < n; ++j) {
                std::swap(a[k + j * n], a[p + j * n]);
            }
        }
        const T r = T(1) / a[k + k * n];
        for (int i = k + 1; i < n; ++i) {
            a[i + k * n] *= r;
        }
        for (int j = k + 1; j < n; ++j) {
            const T x = a[k + j * n];
            for (int i = k + 1; i < n; ++i) {
                a[i + j * n] -= a[i + k * n] * x;
            }
        }
    }
    return 0;
}

// Solves A X = B with the factors of small_getrf; B is n x nrhs, overwritten by X. The columns
// are interleaved inside each elimination step (independent chains); each column sees the same
// operations in the same order as a column-at-a-time solve.
template <class T>
AK_HOST_DEVICE inline void small_getrs(int n, int nrhs, const T* a, const int* piv, T* b) {
    for (int k = 0; k < n; ++k) {
        if (piv[k] != k) {
            for (int c = 0; c < nrhs; ++c) {
                std::swap(b[k + c * n], b[piv[k] + c * n]);
            }
        }
    }
    for (int j = 0; j < n; ++j) {
        const T* aj = a + j * n;
        for (int c = 0; c < nrhs; ++c) {
            T* col = b + c * n;
            const T x = col[j];
            for (int i = j + 1; i < n; ++i) {
                col[i] -= aj[i] * x;
            }
        }
    }
    for (int j = n - 1; j >= 0; --j) {
        const T* aj = a + j * n;
        for (int c = 0; c < nrhs; ++c) {
            T* col = b + c * n;
            col[j] /= aj[j];
            const T x = col[j];
            for (int i = 0; i < j; ++i) {
                col[i] -= aj[i] * x;
            }
        }
    }
}

// C = A B with A m x k, B k x n, C m x n (column-major, leading dimensions m, k, m).
inline void small_gemm(int m, int n, int k, const double* a, const double* b, double* c) {
    for (int j = 0; j < n; ++j) {
        double* cj = c + j * m;
        for (int i = 0; i < m; ++i) {
            cj[i] = 0.0;
        }
        for (int l = 0; l < k; ++l) {
            const double blj = b[l + j * k];
            const double* al = a + l * m;
            for (int i = 0; i < m; ++i) {
                cj[i] += al[i] * blj;
            }
        }
    }
}

#endif // ALKALICHI_CPU_SMALL_H
