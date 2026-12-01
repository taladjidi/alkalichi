#ifndef ALKALICHI_CPU_POLES_H
#define ALKALICHI_CPU_POLES_H

#include <complex>
#include <cstdint>
#include <vector>

#include "alkalichi/backend.h"
#include "lapack.h"
#include "plan.h"

// status[v] of the ABI (N3): status 0 poles, 1 fallback to the N2 LU, 2 singular sector block.
constexpr int32_t STATUS_POLES = 0;    // status[v]: poles of this class are valid
constexpr int32_t STATUS_FALLBACK = 1; // status[v]: no reliable poles, class takes the LU path
constexpr int32_t STATUS_SINGULAR = 2; // status[v]: exact zero pivot in a sector block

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

// Argument checks shared by ak_poles and ak_table (poles.cpp); AK_E_SHAPE / AK_E_ALIGN /
// AK_E_DEVICE.
ak_status check_context(const ak_context* ctx);
ak_status check_shapes(int64_t n_velocity, int32_t n_dir, const double* theta);
ak_status check_outputs(const void* const* outputs, int count);
ak_status check_rank(const Plan& p);
bool lapack_bound(const ak_lapack* lap);

// Threaded over velocities, chunk 1. Sets failed when a LAPACK routine reports an argument error.
ak_status run_poles(const Plan& p, const ak_lapack& lap, const ak_context& ctx, int64_t n_velocity,
                    const double* theta, const PoleOut& out);

#endif // ALKALICHI_CPU_POLES_H
