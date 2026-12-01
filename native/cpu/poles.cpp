#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <vector>

#include "alkalichi/backend.h"
#include "export.h"
#include "lapack.h"
#include "plan.h"
#include "pool.h"
#include "small.h"

namespace {

using cd = std::complex<double>;

constexpr double EPS = 2.220446049250313e-16;    // f64 unit roundoff x 2 (LAPACK dlamch('P'))
constexpr double TINY = 2.2250738585072014e-308; // smallest normal f64 (LAPACK dlamch('S'))
constexpr double COND_MAX_DEFAULT = 1e8;         // ak_context.cond_max == 0 means this (backend.h)
constexpr uintptr_t ALIGNMENT = 8;               // bytes; I/O alignment of the ABI (backend.h)
constexpr int LAPACK_WORK_PER_RANK = 64;         // dgehrd/dormhr workspace: lwork = 64 k
constexpr int MIN_RANK = 3;            // dormhr and dlahqr act on the rows [q, Re t, Im t]
constexpr int32_t STATUS_POLES = 0;    // status[v] of the ABI: poles
constexpr int32_t STATUS_FALLBACK = 1; // status[v]: no reliable poles for this class
constexpr int32_t STATUS_SINGULAR = 2; // status[v]: exact zero pivot in a sector block
constexpr int FORTRAN_ONE = 1;         // 1-based index of the first row
constexpr int FORTRAN_THREE = 3;       // rows [q, Re t, Im t] carried through dormhr/dlahqr

// Per-thread scratch, allocated once per ak_poles call from the plan sizes. Matrices column-major.
struct Work {
    int ne = 0, no = 0, ke = 0, k = 0; // n_even, n_odd, rank_eo, rank_oe
    std::vector<double> ae, ao, xe, xo, b, c, h, hw, z, vz, tau, wr, wi, work, q;
    std::vector<int> pe, po;
    std::vector<cd> t, mu, gam, tc, qc, y, x;

    explicit Work(const Plan& p)
        : ne(static_cast<int>(p.n_even)), no(static_cast<int>(p.n_odd)),
          ke(static_cast<int>(p.rank_eo)), k(static_cast<int>(p.rank_oe)) {
        ae.resize(ne * ne);
        ao.resize(no * no);
        xe.resize(ne * (ke + 1));
        xo.resize(no * k);
        b.resize(ke * k);
        c.resize(k * ke);
        h.resize(k * k);
        hw.resize(k * k);
        z.resize(k * k);
        vz.resize(k * k);
        tau.resize(k);
        wr.resize(k);
        wi.resize(k);
        work.resize(std::max(1, LAPACK_WORK_PER_RANK * k));
        q.resize(k);
        pe.resize(ne);
        po.resize(no);
        t.resize(k);
        mu.resize(k);
        gam.resize(k);
        tc.resize(k * k);
        qc.resize(k);
        y.resize(k);
        x.resize(k);
    }
};

// Output arrays of ak_poles with n_dir = 0. The ABI doubles are read as complex.
struct PoleOut {
    cd* mu;          // [V][rank_oe]
    cd* gamma;       // [V][rank_oe]
    cd* slope;       // [V]
    cd* cubic;       // [V]
    int32_t* status; // [V]
};

// sum_{p != RABI} theta_p blocks[p] over count entries. theta[RABI] is ignored (ABI).
void combine_terms(const std::vector<double>* blocks, const double* theta, double* out, int count) {
    std::fill(out, out + count, 0.0);
    for (int term = 0; term < AK_TERMS; ++term) {
        if (term == AK_RABI_TERM) {
            continue;
        }
        for (int i = 0; i < count; ++i) {
            out[i] += theta[term] * blocks[term][i];
        }
    }
}

// A_ee, A_oo of this class; Xe = [P_e | b_e(theta)], Xo = P_o (right-hand sides of the sector
// solves).
void assemble(const Plan& p, const double* theta, Work& w) {
    combine_terms(p.dense_ee, theta, w.ae.data(), w.ne * w.ne);
    combine_terms(p.dense_oo, theta, w.ao.data(), w.no * w.no);
    std::copy(p.p_e.begin(), p.p_e.end(), w.xe.begin());
    combine_terms(p.rhs_even, theta, w.xe.data() + w.ne * w.ke, w.ne);
    std::copy(p.p_o.begin(), p.p_o.end(), w.xo.begin());
}

// LU of both sector blocks, X_e = A_ee^-1 [P_e | b_e], X_o = A_oo^-1 P_o. False on an exact zero
// pivot (ABI status 2).
bool solve_sectors(Work& w) {
    if (small_getrf(w.ne, w.ae.data(), w.pe.data()) != 0) {
        return false;
    }
    if (small_getrf(w.no, w.ao.data(), w.po.data()) != 0) {
        return false;
    }
    small_getrs(w.ne, w.ke + 1, w.ae.data(), w.pe.data(), w.xe.data());
    small_getrs(w.no, w.k, w.ao.data(), w.po.data(), w.xo.data());
    return true;
}

// B = Q_e X_o, C = Q_o X_e, H = C B, q = Q_o c_e, t = -r_o X_o (Note 5, reduce).
void build_reduced(const Plan& p, Work& w) {
    small_gemm(w.ke, w.k, w.no, p.q_e.data(), w.xo.data(), w.b.data());
    small_gemm(w.k, w.ke, w.ne, p.q_o.data(), w.xe.data(), w.c.data());
    small_gemm(w.k, w.k, w.ke, w.c.data(), w.b.data(), w.h.data());
    const double* ce = w.xe.data() + w.ne * w.ke;
    for (int i = 0; i < w.k; ++i) {
        double s = 0.0;
        for (int j = 0; j < w.ne; ++j) {
            s += p.q_o[i + j * w.k] * ce[j];
        }
        w.q[i] = s;
    }
    for (int j = 0; j < w.k; ++j) {
        cd s = 0.0;
        for (int i = 0; i < w.no; ++i) {
            const cd readout(p.readout_odd[2 * i], p.readout_odd[2 * i + 1]);
            s -= readout * w.xo[i + j * w.no];
        }
        w.t[j] = s;
    }
}

// Closed forms (no eigenvectors): slope = t . q, cubic = t . (H q). Written before the Schur step.
void write_closed_forms(const Work& w, int64_t v, const PoleOut& out) {
    cd slope = 0.0;
    cd cubic = 0.0;
    for (int i = 0; i < w.k; ++i) {
        slope += w.t[i] * w.q[i];
        double hq = 0.0;
        for (int j = 0; j < w.k; ++j) {
            hq += w.h[i + j * w.k] * w.q[j];
        }
        cubic += w.t[i] * hq;
    }
    out.slope[v] = slope;
    out.cubic[v] = cubic;
}

// Fills z = W = [q, Re t, Im t] (k x 3, column-major).
void load_vectors(Work& w) {
    for (int i = 0; i < w.k; ++i) {
        w.z[i] = w.q[i];
        w.z[i + w.k] = w.t[i].real();
        w.z[i + 2 * w.k] = w.t[i].imag();
    }
}

// Zeroes the Householder reflectors left below the subdiagonal of hw by dgehrd.
void clear_below_subdiagonal(Work& w) {
    for (int j = 0; j < w.k; ++j) {
        for (int i = j + 2; i < w.k; ++i) {
            w.hw[i + j * w.k] = 0.0;
        }
    }
}

// Rows 1..3 of the dlahqr matrix Z (ldz = k) are the rows of W.
void load_schur_rows(Work& w) {
    for (int r = 0; r < FORTRAN_THREE; ++r) {
        for (int j = 0; j < w.k; ++j) {
            w.vz[r + j * w.k] = w.z[j + r * w.k];
        }
    }
}

// Hessenberg reduction of hw, dormhr on W, dlahqr on hw with Z rows 1..3 (eig_schur, no balance).
// Sets dlahqr_info; AK_E_LAPACK on an illegal argument (a programming error).
ak_status schur_form(const ak_lapack& lap, Work& w, int* dlahqr_info) {
    const int k = w.k;
    const int lwork = static_cast<int>(w.work.size());
    const int wantt = 1;
    const int wantz = 1;
    int info = 0;
    std::copy(w.h.begin(), w.h.end(), w.hw.begin());
    load_vectors(w);
    lap.dgehrd(&k, &FORTRAN_ONE, &k, w.hw.data(), &k, w.tau.data(), w.work.data(), &lwork, &info);
    if (info < 0) {
        return AK_E_LAPACK;
    }
    lap.dormhr("L", "T", &k, &FORTRAN_THREE, &FORTRAN_ONE, &k, w.hw.data(), &k, w.tau.data(),
               w.z.data(), &k, w.work.data(), &lwork, &info);
    if (info < 0) {
        return AK_E_LAPACK;
    }
    clear_below_subdiagonal(w);
    load_schur_rows(w);
    lap.dlahqr(&wantt, &wantz, &k, &FORTRAN_ONE, &k, w.hw.data(), &k, w.wr.data(), w.wi.data(),
               &FORTRAN_ONE, &FORTRAN_THREE, w.vz.data(), &k, &info);
    if (info < 0) {
        return AK_E_LAPACK;
    }
    *dlahqr_info = info;
    return AK_OK;
}

// Residue inputs of the triangular form: q <- row 1 of Z, t <- rows 2 and 3 (complex).
void load_residue_inputs(Work& w) {
    for (int j = 0; j < w.k; ++j) {
        w.q[j] = w.vz[j * w.k];
        w.t[j] = cd(w.vz[1 + j * w.k], w.vz[2 + j * w.k]);
    }
}

// Denominator lam - T_ii, clamped to smin in modulus as dtrevc does.
cd clamped(cd den, double smin) { return std::abs(den) < smin ? cd(smin) : den; }

// Right eigenvector y of the triangular Tc for pivot j (y_j = 1, back substitution); returns
// ||y||^2.
double right_vector(Work& w, int j, cd lam, double smin) {
    const int k = w.k;
    w.y[j] = 1.0;
    double ny = 1.0;
    for (int i = j - 1; i >= 0; --i) {
        cd s = 0.0;
        for (int l = i + 1; l <= j; ++l) {
            s += w.tc[i + l * k] * w.y[l];
        }
        w.y[i] = s / clamped(lam - w.tc[i + i * k], smin);
        ny += std::norm(w.y[i]);
    }
    return ny;
}

// Left eigenvector x of the triangular Tc for pivot j (x_j = 1, forward substitution); returns
// ||x||^2.
double left_vector(Work& w, int j, cd lam, double smin) {
    const int k = w.k;
    w.x[j] = 1.0;
    double nx = 1.0;
    for (int i = j + 1; i < k; ++i) {
        cd s = 0.0;
        for (int l = j; l < i; ++l) {
            s += w.x[l] * w.tc[l + i * k];
        }
        w.x[i] = s / clamped(lam - w.tc[i + i * k], smin);
        nx += std::norm(w.x[i]);
    }
    return nx;
}

// Pivot j: mu_j = Tc_jj, gamma_j = (t . y)(x . q); returns ||x_j|| ||y_j||.
double eigen_residue(Work& w, int j) {
    const int k = w.k;
    const cd lam = w.tc[j + j * k];
    const double smin = std::max(EPS * std::abs(lam), TINY);
    w.mu[j] = lam;
    const double ny = right_vector(w, j, lam, smin);
    const double nx = left_vector(w, j, lam, smin);
    cd ty = 0.0;
    cd xq = 0.0;
    for (int i = 0; i <= j; ++i) {
        ty += w.t[i] * w.y[i];
    }
    for (int i = j; i < k; ++i) {
        xq += w.x[i] * w.qc[i];
    }
    w.gam[j] = ty * xq;
    return std::sqrt(nx * ny);
}

// Makes the 2x2 block at j (rows and columns j, j+1 of Tc) complex upper triangular with the
// unitary G = [v, v_perp], v = (b, i w) / |.|, w = sqrt(-bc); q and t are rotated alongside.
void rotate_pair(Work& w, int j) {
    const int k = w.k;
    const double b = w.hw[j + (j + 1) * k];
    const double om = w.wi[j];
    const double nv = std::sqrt(b * b + om * om);
    const cd g11 = b / nv;
    const cd g21(0.0, om / nv);
    const cd g12 = -std::conj(g21);
    const cd g22 = std::conj(g11);
    for (int c = 0; c < k; ++c) {
        const cd r1 = w.tc[j + c * k];
        const cd r2 = w.tc[j + 1 + c * k];
        w.tc[j + c * k] = std::conj(g11) * r1 + std::conj(g21) * r2;
        w.tc[j + 1 + c * k] = std::conj(g12) * r1 + std::conj(g22) * r2;
    }
    for (int r = 0; r < k; ++r) {
        const cd c1 = w.tc[r + j * k];
        const cd c2 = w.tc[r + (j + 1) * k];
        w.tc[r + j * k] = c1 * g11 + c2 * g21;
        w.tc[r + (j + 1) * k] = c1 * g12 + c2 * g22;
    }
    w.tc[j + 1 + j * k] = 0.0;
    const cd q1 = w.qc[j];
    const cd q2 = w.qc[j + 1];
    w.qc[j] = std::conj(g11) * q1 + std::conj(g21) * q2;
    w.qc[j + 1] = std::conj(g12) * q1 + std::conj(g22) * q2;
    const cd t1 = w.t[j];
    const cd t2 = w.t[j + 1];
    w.t[j] = t1 * g11 + t2 * g21;
    w.t[j + 1] = t1 * g12 + t2 * g22;
}

// Residues of f(s) = t (I - sT)^-1 q for the quasi-triangular hw. Writes mu and gamma; returns
// cond = max_j ||x_j|| ||y_j|| (eigenvalue condition number).
double triangular_residues(Work& w) {
    const int k = w.k;
    for (int i = 0; i < k * k; ++i) {
        w.tc[i] = w.hw[i];
    }
    for (int j = 0; j < k; ++j) {
        w.qc[j] = w.q[j];
    }
    for (int j = 0; j + 1 < k; ++j) {
        if (w.wi[j] > 0.0) { // a pair starts with wi > 0 (dlanv2 order)
            rotate_pair(w, j);
            ++j;
        }
    }
    double cond = 0.0;
    for (int j = 0; j < k; ++j) {
        const double residue = eigen_residue(w, j);
        cond = std::isnan(residue) ? residue : std::max(cond, residue); // keep NaN: max drops it
    }
    return cond;
}

void write_poles(const Work& w, int64_t v, const PoleOut& out) {
    const auto offset = static_cast<std::size_t>(v * w.k);
    std::copy(w.mu.begin(), w.mu.end(), out.mu + offset);
    std::copy(w.gam.begin(), w.gam.end(), out.gamma + offset);
    out.status[v] = STATUS_POLES;
}

// Status 1: mu and gamma of the class are zero; slope and cubic were already written.
void write_fallback(const Work& w, int64_t v, const PoleOut& out) {
    const auto offset = static_cast<std::size_t>(v * w.k);
    std::fill(out.mu + offset, out.mu + offset + w.k, cd(0.0));
    std::fill(out.gamma + offset, out.gamma + offset + w.k, cd(0.0));
    out.status[v] = STATUS_FALLBACK;
}

// Status 2: every output of the class is NaN.
void write_singular(const Work& w, int64_t v, const PoleOut& out) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto offset = static_cast<std::size_t>(v * w.k);
    std::fill(out.mu + offset, out.mu + offset + w.k, cd(nan, nan));
    std::fill(out.gamma + offset, out.gamma + offset + w.k, cd(nan, nan));
    out.slope[v] = cd(nan, nan);
    out.cubic[v] = cd(nan, nan);
    out.status[v] = STATUS_SINGULAR;
}

// Schur path for one class: residues from the triangular form, status 1 when dlahqr does not
// converge or cond > cond_max.
ak_status schur_poles(const ak_lapack& lap, double cond_max, int64_t v, Work& w,
                      const PoleOut& out) {
    int dlahqr_info = 0;
    const ak_status s = schur_form(lap, w, &dlahqr_info);
    if (s != AK_OK) {
        return s;
    }
    if (dlahqr_info > 0) {
        write_fallback(w, v, out);
        return AK_OK;
    }
    load_residue_inputs(w);
    const double cond = triangular_residues(w);
    if (!(cond <= cond_max)) { // a NaN cond fails too
        write_fallback(w, v, out);
        return AK_OK;
    }
    write_poles(w, v, out);
    return AK_OK;
}

// Setup of one velocity class (N3): reduce, closed forms, then the Schur residues.
ak_status setup_velocity(const Plan& p, const ak_lapack& lap, const double* theta, double cond_max,
                         int64_t v, Work& w, const PoleOut& out) {
    assemble(p, theta, w);
    if (!solve_sectors(w)) {
        write_singular(w, v, out);
        return AK_OK;
    }
    build_reduced(p, w);
    write_closed_forms(w, v, out);
    return schur_poles(lap, cond_max, v, w, out);
}

// Threaded over velocities, chunk 1. Sets failed when a LAPACK routine reports an argument error.
struct PoleJob {
    const Plan* plan;
    const ak_lapack* lapack;
    const double* theta; // [V][AK_TERMS]
    double cond_max;
    PoleOut out;
    std::vector<Work>* works; // one per thread
    std::atomic<bool>* failed;

    void operator()(int64_t v, int32_t thread) const {
        const ak_status s = setup_velocity(*plan, *lapack, theta + v * AK_TERMS, cond_max, v,
                                           (*works)[thread], out);
        if (s != AK_OK) {
            failed->store(true);
        } else {
            // per-class status is already in out; nothing else to do
        }
    }
};

ak_status run_poles(const Plan& p, const ak_lapack& lap, const ak_context& ctx, int64_t n_velocity,
                    const double* theta, const PoleOut& out) {
    const double cond_max = ctx.cond_max == 0.0 ? COND_MAX_DEFAULT : ctx.cond_max;
    const auto threads =
        static_cast<int32_t>(std::max<int64_t>(1, std::min<int64_t>(ctx.n_threads, n_velocity)));
    std::vector<Work> works(threads, Work(p));
    std::atomic<bool> failed{false};
    PoleJob job{&p, &lap, theta, cond_max, out, &works, &failed};
    parallel_for(n_velocity, ctx.n_threads, 1, job);
    return failed.load() ? AK_E_LAPACK : AK_OK;
}

bool aligned(const void* p) { return reinterpret_cast<uintptr_t>(p) % ALIGNMENT == 0; }

ak_status check_context(const ak_context* ctx) {
    if (ctx == nullptr) {
        return AK_E_SHAPE;
    }
    if (ctx->memory != AK_HOST) {
        return AK_E_DEVICE;
    }
    return AK_OK;
}

// n_dir > 0 is the tangent path (N5); until then it is a shape error.
ak_status check_shapes(int64_t n_velocity, int32_t n_dir, const double* theta) {
    if (n_velocity < 1 || n_dir != 0 || theta == nullptr) {
        return AK_E_SHAPE;
    }
    if (!aligned(theta)) {
        return AK_E_ALIGN;
    }
    return AK_OK;
}

ak_status check_outputs(const void* const* outputs, int count) {
    for (int i = 0; i < count; ++i) {
        if (outputs[i] == nullptr) {
            return AK_E_SHAPE;
        }
        if (!aligned(outputs[i])) {
            return AK_E_ALIGN;
        }
    }
    return AK_OK;
}

// The guard: a Schur system of rank below 3 has no rows [q, Re t, Im t] for dormhr and dlahqr.
ak_status check_rank(const Plan& p) { return p.rank_oe < MIN_RANK ? AK_E_SHAPE : AK_OK; }

bool lapack_bound(const ak_lapack* lap) {
    return lap != nullptr && lap->dgehrd != nullptr && lap->dormhr != nullptr &&
           lap->dlahqr != nullptr;
}

} // namespace

extern "C" AK_EXPORT ak_status ak_poles(ak_plan plan, const ak_context* ctx, int64_t n_velocity,
                                        const double* theta, int32_t n_dir,
                                        const double* /*dtheta*/, double* mu, double* gamma,
                                        double* /*e*/, double* /*f*/, double* slope, double* cubic,
                                        double* /*dslope*/, double* /*dcubic*/, int32_t* status) {
    try {
        const Plan* found = find_plan(plan);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        const ak_status context = check_context(ctx);
        if (context != AK_OK) {
            return context;
        }
        const ak_status shapes = check_shapes(n_velocity, n_dir, theta);
        if (shapes != AK_OK) {
            return shapes;
        }
        const void* const outputs[] = {mu, gamma, slope, cubic, status};
        const ak_status pointers = check_outputs(outputs, 5);
        if (pointers != AK_OK) {
            return pointers;
        }
        const ak_status rank = check_rank(*found);
        if (rank != AK_OK) {
            return rank;
        }
        const ak_lapack* lapack = lapack_routines();
        if (!lapack_bound(lapack)) {
            return AK_E_LAPACK;
        }
        const PoleOut out{reinterpret_cast<cd*>(mu), reinterpret_cast<cd*>(gamma),
                          reinterpret_cast<cd*>(slope), reinterpret_cast<cd*>(cubic), status};
        return run_poles(*found, *lapack, *ctx, n_velocity, theta, out);
    } catch (...) {
        return AK_E_MEMORY;
    }
}
