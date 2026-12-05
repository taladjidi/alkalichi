#ifndef ALKALICHI_CPU_SMALL_H
#define ALKALICHI_CPU_SMALL_H

#include <cmath>
#include <utility>

#include "host_device.h"

// Own column-major kernels for the small dense blocks of the pole setup (N3). Accelerate's
// dgetrf, dgetrs and dgemm do not scale over threads at n <= 29 (rev4 notes), so each thread runs
// these. Sizes are int, as in LAPACK. small_getrf and small_getrs also run on the GPU (the
// warm start of native/cuda/solve.cu).

// LU factorisation with partial pivoting, as LAPACK dgetrf: piv[k] is the row swapped with row k.
// Returns 0, or k + 1 when the pivot of column k is exactly zero (the factorisation stops there).
AK_HOST_DEVICE inline int small_getrf(int n, double* a, int* piv) {
    for (int k = 0; k < n; ++k) {
        int p = k;
        for (int i = k + 1; i < n; ++i) {
            if (std::abs(a[i + k * n]) > std::abs(a[p + k * n])) {
                p = i;
            }
        }
        piv[k] = p;
        if (a[p + k * n] == 0.0) {
            return k + 1;
        }
        if (p != k) {
            for (int j = 0; j < n; ++j) {
                std::swap(a[k + j * n], a[p + j * n]);
            }
        }
        const double r = 1.0 / a[k + k * n];
        for (int i = k + 1; i < n; ++i) {
            a[i + k * n] *= r;
        }
        for (int j = k + 1; j < n; ++j) {
            const double x = a[k + j * n];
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
AK_HOST_DEVICE inline void small_getrs(int n, int nrhs, const double* a, const int* piv,
                                       double* b) {
    for (int k = 0; k < n; ++k) {
        if (piv[k] != k) {
            for (int c = 0; c < nrhs; ++c) {
                std::swap(b[k + c * n], b[piv[k] + c * n]);
            }
        }
    }
    for (int j = 0; j < n; ++j) {
        const double* aj = a + j * n;
        for (int c = 0; c < nrhs; ++c) {
            double* col = b + c * n;
            const double x = col[j];
            for (int i = j + 1; i < n; ++i) {
                col[i] -= aj[i] * x;
            }
        }
    }
    for (int j = n - 1; j >= 0; --j) {
        const double* aj = a + j * n;
        for (int c = 0; c < nrhs; ++c) {
            double* col = b + c * n;
            col[j] /= aj[j];
            const double x = col[j];
            for (int i = 0; i < j; ++i) {
                col[i] -= aj[i] * x;
            }
        }
    }
}

// Solves A^T X = B with the factors of small_getrf (LAPACK dgetrs 'T'): U^T, then the unit L^T,
// then the row interchanges in reverse order. B is n x nrhs stored by rows, B(i, c) at
// b[c + i * nrhs] (the column-major B^T), overwritten by X: the right-hand sides of a row are
// contiguous, so each elimination step is an axpy over them.
inline void small_getrs_t(int n, int nrhs, const double* a, const int* piv, double* b) {
    for (int j = 0; j < n; ++j) {
        const double* aj = a + j * n;
        double* bj = b + j * nrhs;
        for (int i = 0; i < j; ++i) {
            const double u = aj[i];
            const double* bi = b + i * nrhs;
            for (int c = 0; c < nrhs; ++c) {
                bj[c] -= u * bi[c];
            }
        }
        for (int c = 0; c < nrhs; ++c) {
            bj[c] /= aj[j];
        }
    }
    for (int j = n - 1; j >= 0; --j) {
        const double* aj = a + j * n;
        double* bj = b + j * nrhs;
        for (int i = j + 1; i < n; ++i) {
            const double l = aj[i];
            const double* bi = b + i * nrhs;
            for (int c = 0; c < nrhs; ++c) {
                bj[c] -= l * bi[c];
            }
        }
    }
    for (int k = n - 1; k >= 0; --k) {
        if (piv[k] != k) {
            for (int c = 0; c < nrhs; ++c) {
                std::swap(b[c + k * nrhs], b[c + piv[k] * nrhs]);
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
