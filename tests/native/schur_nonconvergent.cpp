// Test double of native/cpu/schur.h whose QR iteration never converges, linked into pole_check in
// place of schur.cpp (tests/test_schur.py). On a diagonal matrix every later quantity of the pole
// setup stays finite and cond = 1, so only the info > 0 check of poles.cpp schur_poles can send the
// class to AK_CLASS_FALLBACK.
#include "schur.h"

// The matrix and the rows are left as they are (a diagonal matrix is already Hessenberg).
void hessenberg_reduce(int, double*, int, double*, double*) {}

// wr = diag(h), wi = 0, h and r unchanged, as if converged; returns dlahqr's info = n (row n, the
// first one dlahqr tries to deflate, did not converge).
int schur_reduce(int n, double* h, double* wr, double* wi, int, double*) {
    for (int i = 0; i < n; ++i) {
        wr[i] = h[i + i * n];
        wi[i] = 0.0;
    }
    return n;
}
