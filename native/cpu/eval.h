#ifndef ALKALICHI_CPU_EVAL_H
#define ALKALICHI_CPU_EVAL_H

#include <algorithm>
#include <complex>
#include <cstdint>

#include "alkalichi/backend.h"

// Inputs of the Omega evaluation of ak_table (N4), or of one tangent direction (N5, wf set).
// Layouts row-major.
struct EvalInput {
    int64_t n_velocity = 0;
    int64_t rank = 0;                             // rank_oe
    int64_t n_rabi = 0;                           // number of Omega nodes N
    const std::complex<double>* mu = nullptr;     // [V][rank] pole positions
    const std::complex<double>* wgamma = nullptr; // [V][rank] weight_v * gamma_vj, or w_v e_vj
    const int32_t* status = nullptr;              // [V] N3 status
    const std::complex<double>* fallback =
        nullptr;                  // [V][N] weight_v * (d)readout / Omega (status 1 only)
    const double* rabi = nullptr; // [N] Omega_k
    const std::complex<double>* wf = nullptr; // [V][rank] w_v f_vj (tangent pass), nullptr: values
};

// chi[k] = sum_v s_v(Omega_k) with, for status 0, s_v = sum_j wgamma_vj d_vj (values) or
// sum_j wgamma_vj d_vj + Omega_k^2 wf_vj d_vj^2 (tangent), d_vj = 1 / (1 - Omega_k^2 mu_vj); the
// LU value for status 1 and NaN for status 2. Class sums are reduced by recursive halving.
ak_status evaluate_table(const EvalInput& in, ak_precision precision, int32_t n_threads,
                         std::complex<double>* chi);

// Recursive halving (N4): sum(lo, hi) = sum(lo, mid) + sum(mid, hi), mid = lo + (hi - lo) / 2.
// x holds W values per element; out receives the W sums over elements [lo, hi), hi - lo >= 1.
template <class T, int W> void pairwise_sum(const T* x, int64_t lo, int64_t hi, T* out) {
    if (hi - lo == 1) {
        std::copy(x + lo * W, x + (lo + 1) * W, out);
        return;
    }
    const int64_t mid = lo + (hi - lo) / 2;
    T left[W];
    T right[W];
    pairwise_sum<T, W>(x, lo, mid, left);
    pairwise_sum<T, W>(x, mid, hi, right);
    for (int i = 0; i < W; ++i) {
        out[i] = left[i] + right[i];
    }
}

#endif // ALKALICHI_CPU_EVAL_H
