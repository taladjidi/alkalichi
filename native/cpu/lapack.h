#ifndef ALKALICHI_CPU_LAPACK_H
#define ALKALICHI_CPU_LAPACK_H

#include <complex>
#include <cstdint>

#include "alkalichi/backend.h"
#include "export.h"

// Signatures of the scipy.linalg.cython_lapack routines (Fortran calling convention, no hidden
// lengths). dgeev: LAPACK dgeev, eigen-decomposition of a real general matrix.
using dgeev_t = void(const char* jobvl, const char* jobvr, const int* n, double* a, const int* lda,
                     double* wr, double* wi, double* vl, const int* ldvl, double* vr,
                     const int* ldvr, double* work, const int* lwork, int* info);
// zgetrf: LAPACK zgetrf, complex LU factorisation with partial pivoting.
using zgetrf_t = void(const int* m, const int* n, std::complex<double>* a, const int* lda,
                      int* ipiv, int* info);
// zgetrs: LAPACK zgetrs, solve with the factors from zgetrf.
using zgetrs_t = void(const char* trans, const int* n, const int* nrhs, std::complex<double>* a,
                      const int* lda, const int* ipiv, std::complex<double>* b, const int* ldb,
                      int* info);
// zgecon: LAPACK zgecon, reciprocal condition number of a factored matrix.
using zgecon_t = void(const char* norm, const int* n, std::complex<double>* a, const int* lda,
                      const double* anorm, double* rcond, std::complex<double>* work, double* rwork,
                      int* info);

// dgetrf: LAPACK dgetrf, real LU factorisation with partial pivoting.
using dgetrf_t = void(const int* m, const int* n, double* a, const int* lda, int* ipiv, int* info);

constexpr int LAPACK_WORK_PER_RANK = 64; // lwork = 64 k: dgeev (>= 4 k); >= 2 k for schur.h
constexpr int FORTRAN_ONE =
    1; // 1-based index of the first row; LDVL, LDVR of a vector not computed

struct ak_lapack {
    dgeev_t* dgeev;
    zgetrf_t* zgetrf;
    zgetrs_t* zgetrs;
    zgecon_t* zgecon;
    dgetrf_t* dgetrf;
};

extern "C" AK_EXPORT ak_status ak_cpu_set_lapack(const ak_lapack* routines);

// The routines bound by ak_cpu_set_lapack (all of them), or nullptr if none were bound yet.
const ak_lapack* lapack_routines();

#endif // ALKALICHI_CPU_LAPACK_H
