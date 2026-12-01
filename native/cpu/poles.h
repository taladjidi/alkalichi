#ifndef ALKALICHI_CPU_POLES_H
#define ALKALICHI_CPU_POLES_H

#include <complex>
#include <cstdint>
#include <vector>

#include "alkalichi/backend.h"
#include "lapack.h"
#include "plan.h"

using cd = std::complex<double>;

// Per-thread scratch, allocated once per ak_poles call from the plan sizes. Matrices column-major.
struct Work {
    int ne = 0, no = 0, ke = 0, k = 0; // n_even, n_odd, rank_eo, rank_oe
    std::vector<double> ae, ao, xe, xo, b, c, h, hw, z, vz, tau, wr, wi, work, q;
    std::vector<int> pe, po;
    std::vector<cd> t, mu, gam, tc, qc, y, x;

    explicit Work(const Plan& p);
};

// Output arrays of ak_poles with n_dir = 0. The ABI doubles are read as complex.
struct PoleOut {
    cd* mu;          // [V][rank_oe]
    cd* gamma;       // [V][rank_oe]
    cd* slope;       // [V]
    cd* cubic;       // [V]
    int32_t* status; // [V]
};

// Setup of one velocity class (N3): reduce, closed forms, then the Schur residues.
ak_status setup_velocity(const Plan& p, const ak_lapack& lap, const double* theta, double cond_max,
                         int64_t v, Work& w, const PoleOut& out);

// Threaded over velocities, chunk 1. Sets failed when a LAPACK routine reports an argument error.
ak_status run_poles(const Plan& p, const ak_lapack& lap, const ak_context& ctx, int64_t n_velocity,
                    const double* theta, const PoleOut& out);

#endif // ALKALICHI_CPU_POLES_H
