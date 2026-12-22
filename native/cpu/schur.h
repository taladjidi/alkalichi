#ifndef ALKALICHI_CPU_SCHUR_H
#define ALKALICHI_CPU_SCHUR_H

// Real Schur form of the reduced k x k matrix of the pole setup (N3, poles.cpp schur_form), and
// the eigenvalues of the k x k pumping generators (pumping.cpp growth_rate), on the calling thread.
// Ports of LAPACK 3.12.1 dgehd2 (with dlarfg) and dlahqr (with dlanv2), for wantt = wantz = true
// and the whole matrix (ilo = 1, ihi = n), carrying an nz x n block of rows instead of a full Z. In
// the library, so that no reflector of these 17 x 17 problems goes through a call to the BLAS and
// LAPACK of SciPy (Accelerate or OpenBLAS). Matrices are column-major.

#include <limits>

// LAPACK dlamch of IEEE f64, shared by the Schur step and the residues of poles.cpp.
constexpr double SAFE_MIN = std::numeric_limits<double>::min(); // dlamch('S'): 2^-1022
constexpr double ULP = std::numeric_limits<double>::epsilon();  // dlamch('P') = eps base: 2^-52
constexpr int SCRATCH_PER_ORDER = 2; // hessenberg_reduce scratch: 2 n entries

// Upper Hessenberg form Q^T a Q of the n x n a (leading dimension n), in place, zero below the
// subdiagonal (dgehd2 followed by dormhr). The nz x n block r (leading dimension nz) becomes r Q.
// scratch holds 2 n entries.
void hessenberg_reduce(int n, double* a, int nz, double* r, double* scratch);

// Real Schur form Z^T h Z of the upper Hessenberg n x n h (leading dimension n), in place, by the
// double-shift QR of dlahqr: quasi-triangular, each 2 x 2 block of a complex pair in the standard
// form of dlanv2 (equal diagonal, off-diagonal entries of opposite signs). Eigenvalues in wr, wi,
// a complex pair with wi > 0 first; the nz x n block r (leading dimension nz) becomes r Z.
// Returns 0, or dlahqr's info: the 1-based index i such that rows i + 1..n converged and the
// active block ending at row i did not within 30 max(10, n) iterations.
int schur_reduce(int n, double* h, double* wr, double* wi, int nz, double* r);

#endif // ALKALICHI_CPU_SCHUR_H
