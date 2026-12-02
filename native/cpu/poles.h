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
// The second group serves the geev path and the tangents (n_dir > 0, N5).
struct Work {
    int ne = 0, no = 0, ke = 0, k = 0; // n_even, n_odd, rank_eo, rank_oe
    std::vector<double> ae, ao, xe, xo, b, c, h, hw, z, vz, tau, wr, wi, work, q;
    std::vector<int> pe, po;
    std::vector<cd> t, mu, gam, tc, qc, y, x;

    std::vector<double> vr, rwork;        // dgeev right vectors; zgecon real workspace
    std::vector<int> py;                  // zgetrf pivots of Y
    std::vector<cd> ym, yf, zwork, u, qt; // Y, its LU factors, zgecon workspace, t Y, Y^-1 q
    std::vector<double> dae, dao, dbe;    // dA_ee, dA_oo, db_e
    std::vector<double> dxe, dxo;         // [dX_e | dc_e], dX_o
    std::vector<double> ge, go, dh, tmp;  // Q_o dX_e, Q_e dX_o, dH, C Q_e dX_o
    std::vector<double> dq, hq, dhq;      // dq, H q, dH q + H dq
    std::vector<cd> dt, dtt, rhs;         // dt, dt Y, [dH Y | dq] then [Y^-1 dH Y | Y^-1 dq]

    explicit Work(const Plan& p);
};

// Tangent directions of an ak_poles or ak_table call (N5). n_dir == 0 selects the Schur path
// (values only); n_dir > 0 the geev path (values and tangents).
struct Directions {
    int32_t n_dir = 0;
    int64_t n_velocity = 0;         // V; direction d starts at dtheta + d V AK_TERMS
    const double* dtheta = nullptr; // [n_dir][V][AK_TERMS]
};

// Output arrays of ak_poles. The ABI doubles are read as complex. The tangent arrays are read only
// when n_dir > 0.
struct PoleOut {
    cd* mu;               // [V][rank_oe]
    cd* gamma;            // [V][rank_oe]
    cd* slope;            // [V]
    cd* cubic;            // [V]
    int32_t* status;      // [V]
    cd* e = nullptr;      // [n_dir][V][rank_oe]: coefficient of d = 1 / (1 - Omega^2 mu)
    cd* f = nullptr;      // [n_dir][V][rank_oe]: coefficient of Omega^2 d^2
    cd* dslope = nullptr; // [n_dir][V]
    cd* dcubic = nullptr; // [n_dir][V]
};

// Setup of one velocity class: reduce, closed forms, then the Schur residues (n_dir == 0, N3) or
// the geev residues and the tangents (n_dir > 0, N5).
ak_status setup_velocity(const Plan& p, const ak_lapack& lap, const double* theta,
                         const Directions& dirs, double cond_max, int64_t v, Work& w,
                         const PoleOut& out);

// Argument checks shared by ak_poles, ak_table and ak_direct (poles.cpp); AK_E_SHAPE /
// AK_E_ALIGN / AK_E_DEVICE.
ak_status check_context(const ak_context* ctx);
ak_status check_shapes(int64_t n_velocity, int32_t n_dir, const double* theta);
ak_status check_outputs(const void* const* outputs, int count);
ak_status check_rank(const Plan& p);
// The Rabi frequency comes from theta[2] or rabi only: dtheta[d][i][2] != 0 is AK_E_SHAPE.
ak_status check_rabi_tangent(int64_t count, int32_t n_dir, const double* dtheta);
// n_dir == 0: OK whatever the tangent pointers. n_dir > 0: dtheta and every output non-NULL and
// aligned, and no Rabi tangent.
ak_status check_directions(int64_t n_velocity, int32_t n_dir, const double* dtheta,
                           const void* const* outputs, int count);
bool lapack_bound(const ak_lapack* lap);

// Threaded over velocities, chunk 1. AK_E_LAPACK when a LAPACK routine reports an argument error.
ak_status run_poles(const Plan& p, const ak_lapack& lap, const ak_context& ctx, int64_t n_velocity,
                    const double* theta, const Directions& dirs, const PoleOut& out);

#endif // ALKALICHI_CPU_POLES_H
