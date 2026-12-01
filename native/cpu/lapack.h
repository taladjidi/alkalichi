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
// dgehrd: LAPACK dgehrd, Hessenberg reduction.
using dgehrd_t = void(const int* n, const int* ilo, const int* ihi, double* a, const int* lda,
                      double* tau, double* work, const int* lwork, int* info);
// dormhr: LAPACK dormhr, apply the Hessenberg reflectors from dgehrd.
using dormhr_t = void(const char* side, const char* trans, const int* m, const int* n,
                      const int* ilo, const int* ihi, double* a, const int* lda, double* tau,
                      double* c, const int* ldc, double* work, const int* lwork, int* info);
// dlahqr: LAPACK dlahqr, double-shift QR on a Hessenberg matrix (logicals passed as int).
using dlahqr_t = void(const int* wantt, const int* wantz, const int* n, const int* ilo,
                      const int* ihi, double* h, const int* ldh, double* wr, double* wi,
                      const int* iloz, const int* ihiz, double* z, const int* ldz, int* info);

struct ak_lapack {
    dgeev_t* dgeev;
    zgetrf_t* zgetrf;
    zgetrs_t* zgetrs;
    zgecon_t* zgecon;
    dgehrd_t* dgehrd;
    dormhr_t* dormhr;
    dlahqr_t* dlahqr;
};

extern "C" AK_EXPORT ak_status ak_cpu_set_lapack(const ak_lapack* routines);

// The routines bound by ak_cpu_set_lapack, or nullptr if none were bound yet.
const ak_lapack* lapack_routines();

#endif // ALKALICHI_CPU_LAPACK_H
