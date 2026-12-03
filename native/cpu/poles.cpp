#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "alkalichi/backend.h"
#include "checks.h"
#include "export.h"
#include "lapack.h"
#include "plan.h"
#include "poles.h"
#include "pool.h"
#include "schur.h"
#include "small.h"

namespace {

constexpr double COND_MAX_DEFAULT = 1e8; // ak_context.cond_max == 0 means this (backend.h)
constexpr int LAPACK_WORK_PER_RANK = 64; // lwork = 64 k: dgeev (>= 4 k); >= 2 k for schur.h
constexpr int ZGECON_WORK_PER_RANK = 2;  // zgecon WORK: 2 k complex, RWORK: 2 k real (LAPACK)
constexpr int FORTRAN_ONE = 1;           // 1-based index of the first row
constexpr int SCHUR_ROWS = 3;            // rows [q, Re t, Im t] carried through schur.h
constexpr double CLUSTER_RTOL = 1e-8;    // relative to max|mu|: closer poles share f (N5 spec)
constexpr int N_POLE_OUTPUTS = 5;        // mu, gamma, slope, cubic, status (ak_poles)
constexpr int N_POLE_TANGENTS = 4;       // e, f, dslope, dcubic (ak_poles, n_dir > 0)
// Index of the imaginary part in the AK_COMPLEX_PARTS doubles of a std::complex<double>, the real
// part at 0 (https://eel.is/c++draft/complex.numbers.general#4).
constexpr int IMAG_PART = 1;

} // namespace

Work::Work(const Plan& p)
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
    z.resize(SCHUR_ROWS * k);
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
    inv.resize(k);
    vr.resize(k * k);
    rwork.resize(ZGECON_WORK_PER_RANK * k);
    py.resize(k);
    ym.resize(k * k);
    yf.resize(k * k);
    zwork.resize(ZGECON_WORK_PER_RANK * k);
    u.resize(k);
    qt.resize(k);
    dae.resize(ne * ne);
    dao.resize(no * no);
    dbe.resize(ne);
    dxe.resize(ne * (ke + 1));
    dxo.resize(no * k);
    ge.resize(k * ke);
    go.resize(ke * k);
    dh.resize(k * k);
    tmp.resize(k * k);
    dq.resize(k);
    hq.resize(k);
    dhq.resize(k);
    dt.resize(k);
    dtt.resize(k);
    rhs.resize(k * (k + 1));
}

bool Work::fits(const Plan& p) const {
    return ne == p.n_even && no == p.n_odd && ke == p.rank_eo && k == p.rank_oe;
}

namespace {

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

// out = Q_o ce (rank_oe entries) for a vector ce of the even sector.
void project_even(const Plan& p, const Work& w, const double* ce, double* out) {
    for (int i = 0; i < w.k; ++i) {
        double s = 0.0;
        for (int j = 0; j < w.ne; ++j) {
            s += p.q_o[i + j * w.k] * ce[j];
        }
        out[i] = s;
    }
}

// out_j = -r_o . xo[:, j] for the n_odd x rank_oe matrix xo (complex readout).
void readout_row(const Plan& p, const Work& w, const double* xo, cd* out) {
    for (int j = 0; j < w.k; ++j) {
        cd s = 0.0;
        for (int i = 0; i < w.no; ++i) {
            const cd readout(p.readout_odd[2 * i], p.readout_odd[2 * i + 1]);
            s -= readout * xo[i + j * w.no];
        }
        out[j] = s;
    }
}

// B = Q_e X_o, C = Q_o X_e, H = C B, q = Q_o c_e, t = -r_o X_o (Note 5, reduce).
void build_reduced(const Plan& p, Work& w) {
    small_gemm(w.ke, w.k, w.no, p.q_e.data(), w.xo.data(), w.b.data());
    small_gemm(w.k, w.ke, w.ne, p.q_o.data(), w.xe.data(), w.c.data());
    small_gemm(w.k, w.k, w.ke, w.c.data(), w.b.data(), w.h.data());
    project_even(p, w, w.xe.data() + w.ne * w.ke, w.q.data());
    readout_row(p, w, w.xo.data(), w.t.data());
}

// out = a x for the k x k column-major a.
void square_matvec(int k, const double* a, const double* x, double* out) {
    for (int i = 0; i < k; ++i) {
        double s = 0.0;
        for (int j = 0; j < k; ++j) {
            s += a[i + j * k] * x[j];
        }
        out[i] = s;
    }
}

// sum_i a_i b_i over n entries.
cd dot(const cd* a, const double* b, int n) {
    cd s = 0.0;
    for (int i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

// Closed forms (no eigenvectors): slope = t . q, cubic = t . (H q), with H q kept in w.hq for the
// tangents. Written before the eigen step.
void write_closed_forms(Work& w, int64_t v, const PoleOut& out) {
    square_matvec(w.k, w.h.data(), w.q.data(), w.hq.data());
    out.slope[v] = dot(w.t.data(), w.q.data(), w.k);
    out.cubic[v] = dot(w.t.data(), w.hq.data(), w.k);
}

// True when every entry of count values is finite (neither NaN nor inf).
bool all_finite(const double* x, int count) {
    for (int i = 0; i < count; ++i) {
        if (!std::isfinite(x[i])) {
            return false;
        }
    }
    return true;
}

// H, q and t, the only inputs of the eigen step of a class, are finite. LAPACK (geev path)
// rejects NaN and inf with an argument error (xerbla, info < 0), so they must not reach it.
bool reduced_finite(const Work& w) {
    return all_finite(w.h.data(), w.k * w.k) && all_finite(w.q.data(), w.k) &&
           all_finite(reinterpret_cast<const double*>(w.t.data()), AK_COMPLEX_PARTS * w.k);
}

// Fills the rows of z (SCHUR_ROWS x k, column-major) with q, Re t and Im t.
void load_vectors(Work& w) {
    for (int j = 0; j < w.k; ++j) {
        w.z[SCHUR_ROWS * j] = w.q[j];
        w.z[1 + SCHUR_ROWS * j] = w.t[j].real();
        w.z[2 + SCHUR_ROWS * j] = w.t[j].imag();
    }
}

// Real Schur form Z^T H Z in hw (eig_schur, no balance), the rows of z multiplied by Z. Returns 0,
// or dlahqr's info > 0 when the QR iteration does not converge (schur.h).
int schur_form(Work& w) {
    std::copy(w.h.begin(), w.h.end(), w.hw.begin());
    load_vectors(w);
    hessenberg_reduce(w.k, w.hw.data(), SCHUR_ROWS, w.z.data(), w.work.data());
    return schur_reduce(w.k, w.hw.data(), w.wr.data(), w.wi.data(), SCHUR_ROWS, w.z.data());
}

// Residue inputs of the triangular form: q <- row 0 of z Z, t <- rows 1 and 2 (complex).
void load_residue_inputs(Work& w) {
    for (int j = 0; j < w.k; ++j) {
        w.q[j] = w.z[SCHUR_ROWS * j];
        w.t[j] = cd(w.z[1 + SCHUR_ROWS * j], w.z[2 + SCHUR_ROWS * j]);
    }
}

// 1 / d for d = lam - T_ii, by the scaled conjugate (no overflow or underflow of |d|^2); d becomes
// smin when |d| < smin. ztrevc3 perturbs T_ii - lam the same way (LAPACK 3.12.1, SRC/ztrevc3.f
// lines 426-430 and 541-545, https://github.com/Reference-LAPACK/lapack/blob/
// 6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/ztrevc3.f#L426-L430), but with cabs1 = |Re| + |Im|
// instead of the modulus, SMLNUM = SAFE_MIN n / ULP instead of SAFE_MIN (eigen_residue), and the
// opposite sign (T_ii - lam = +SMIN there, lam - T_ii = +smin here). Real arithmetic:
// std::complex division calls __divdc3.
cd inverse_clamped(cd d, double smin) {
    const double m = std::max(std::abs(d.real()), std::abs(d.imag()));
    if (m < smin && std::abs(d) < smin) { // m >= smin implies |d| >= smin: hypot only near smin
        return {1.0 / smin, 0.0};
    } else {
        const double s = 1.0 / m;
        const double re = d.real() * s;
        const double im = d.imag() * s;
        const double r = s / (re * re + im * im);
        return {re * r, -im * r};
    }
}

// inv_i = 1 / clamped(lam - Tc_ii) for every i != j.
void load_inverses(Work& w, int j, cd lam, double smin) {
    for (int i = 0; i < w.k; ++i) {
        w.inv[i] = i == j ? cd(1.0) : inverse_clamped(lam - w.tc[i + i * w.k], smin);
    }
}

// y += a col over n entries, complex, in real arithmetic (std::complex products check for NaN).
void complex_axpy(int n, cd a, const cd* col, cd* y) {
    const double* c = reinterpret_cast<const double*>(col);
    double* out = reinterpret_cast<double*>(y);
    for (int l = 0; l < n; ++l) {
        const int re = AK_COMPLEX_PARTS * l;
        const int im = re + IMAG_PART;
        const double cr = c[re];
        const double ci = c[im];
        out[re] += cr * a.real() - ci * a.imag();
        out[im] += cr * a.imag() + ci * a.real();
    }
}

// sum_l a_l b_l over n complex entries, in real arithmetic.
cd complex_dot(int n, const cd* a, const cd* b) {
    const double* x = reinterpret_cast<const double*>(a);
    const double* y = reinterpret_cast<const double*>(b);
    double sum_re = 0.0;
    double sum_im = 0.0;
    for (int l = 0; l < n; ++l) {
        const int re = AK_COMPLEX_PARTS * l;
        const int im = re + IMAG_PART;
        sum_re += x[re] * y[re] - x[im] * y[im];
        sum_im += x[re] * y[im] + x[im] * y[re];
    }
    return {sum_re, sum_im};
}

// x y for complex x and y, in real arithmetic.
cd times(cd x, cd y) {
    return {x.real() * y.real() - x.imag() * y.imag(), x.real() * y.imag() + x.imag() * y.real()};
}

// Right eigenvector y of the triangular Tc for pivot j (y_j = 1); returns ||y||^2. Column-oriented
// back substitution, as the real dtrevc3 updates its right-hand side by columns (DAXPY, LAPACK
// 3.12.1 SRC/dtrevc3.f line 516); ztrevc3 calls ZLATRS instead, which also rescales against
// overflow: here an overflow gives inf or NaN, and the class falls back through its cond.
double right_vector(Work& w, int j) {
    const int k = w.k;
    std::copy(w.tc.begin() + j * k, w.tc.begin() + j * k + j, w.y.begin()); // T_ij y_j
    w.y[j] = 1.0;
    double ny = 1.0;
    for (int i = j - 1; i >= 0; --i) {
        const cd yi = times(w.y[i], w.inv[i]);
        w.y[i] = yi;
        ny += std::norm(yi);
        complex_axpy(i, yi, w.tc.data() + i * k, w.y.data());
    }
    return ny;
}

// Left eigenvector x of the triangular Tc for pivot j (x_j = 1, forward substitution); returns
// ||x||^2.
double left_vector(Work& w, int j) {
    const int k = w.k;
    w.x[j] = 1.0;
    double nx = 1.0;
    for (int i = j + 1; i < k; ++i) {
        const cd s = complex_dot(i - j, w.x.data() + j, w.tc.data() + j + i * k);
        w.x[i] = times(s, w.inv[i]);
        nx += std::norm(w.x[i]);
    }
    return nx;
}

// Pivot j: mu_j = Tc_jj, gamma_j = (t . y)(x . q); returns ||x_j|| ||y_j||.
double eigen_residue(Work& w, int j) {
    const int k = w.k;
    const cd lam = w.tc[j + j * k];
    w.mu[j] = lam;
    load_inverses(w, j, lam, std::max(ULP * std::abs(lam), SAFE_MIN));
    const double ny = right_vector(w, j);
    const double nx = left_vector(w, j);
    const cd ty = complex_dot(j + 1, w.t.data(), w.y.data());
    const cd xq = complex_dot(k - j, w.x.data() + j, w.qc.data() + j);
    w.gam[j] = times(ty, xq);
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
    out.status[v] = AK_CLASS_POLES;
}

// Status 1: mu and gamma of the class are zero; slope and cubic were already written.
void write_fallback(const Work& w, int64_t v, const PoleOut& out) {
    const auto offset = static_cast<std::size_t>(v * w.k);
    std::fill(out.mu + offset, out.mu + offset + w.k, cd(0.0));
    std::fill(out.gamma + offset, out.gamma + offset + w.k, cd(0.0));
    out.status[v] = AK_CLASS_FALLBACK;
}

// Status 2: every output of the class is NaN, tangents included.
void write_singular(const Work& w, const Directions& dirs, int64_t v, const PoleOut& out) {
    const cd nan(std::numeric_limits<double>::quiet_NaN(),
                 std::numeric_limits<double>::quiet_NaN());
    const auto offset = static_cast<std::size_t>(v * w.k);
    std::fill(out.mu + offset, out.mu + offset + w.k, nan);
    std::fill(out.gamma + offset, out.gamma + offset + w.k, nan);
    out.slope[v] = nan;
    out.cubic[v] = nan;
    for (int32_t d = 0; d < dirs.n_dir; ++d) {
        const int64_t row = d * dirs.n_velocity + v;
        std::fill(out.e + row * w.k, out.e + (row + 1) * w.k, nan);
        std::fill(out.f + row * w.k, out.f + (row + 1) * w.k, nan);
        out.dslope[row] = nan;
        out.dcubic[row] = nan;
    }
    out.status[v] = AK_CLASS_SINGULAR;
}

// Schur path for one class: residues from the triangular form, status 1 when dlahqr does not
// converge or cond > cond_max.
void schur_poles(double cond_max, int64_t v, Work& w, const PoleOut& out) {
    if (schur_form(w) != 0) {
        write_fallback(w, v, out);
        return;
    }
    load_residue_inputs(w);
    const double cond = triangular_residues(w);
    if (!(cond <= cond_max)) { // a NaN cond fails too
        write_fallback(w, v, out);
    } else {
        write_poles(w, v, out);
    }
}

// dgeev('N', 'V') on a copy of H (N3 eig_geev): eigenvalues in wr/wi, right vectors in vr. Sets
// dgeev_info; AK_E_LAPACK on an illegal argument (a programming error).
ak_status eigen_decomposition(const ak_lapack& lap, Work& w, int* dgeev_info) {
    const int k = w.k;
    const int lwork = static_cast<int>(w.work.size());
    int info = 0;
    std::copy(w.h.begin(), w.h.end(), w.hw.begin());
    lap.dgeev("N", "V", &k, w.hw.data(), &k, w.wr.data(), w.wi.data(), nullptr, &FORTRAN_ONE,
              w.vr.data(), &k, w.work.data(), &lwork, &info);
    if (info < 0) {
        return AK_E_LAPACK;
    }
    *dgeev_info = info;
    return AK_OK;
}

// mu and the complex right eigenvectors Y (columns, dgeev scaling) from wr, wi and vr: a pair
// j, j + 1 stores Re and Im of the vector of mu_j in columns j and j + 1, mu_j+1 = conj(mu_j).
void unpack_vectors(Work& w) {
    const int k = w.k;
    for (int j = 0; j < k; ++j) {
        w.mu[j] = cd(w.wr[j], w.wi[j]);
        if (w.wi[j] > 0.0 && j + 1 < k) { // dgeev: a pair starts with wi > 0
            w.mu[j + 1] = cd(w.wr[j + 1], w.wi[j + 1]);
            for (int i = 0; i < k; ++i) {
                w.ym[i + j * k] = cd(w.vr[i + j * k], w.vr[i + (j + 1) * k]);
                w.ym[i + (j + 1) * k] = std::conj(w.ym[i + j * k]);
            }
            ++j;
        } else {
            for (int i = 0; i < k; ++i) {
                w.ym[i + j * k] = w.vr[i + j * k];
            }
        }
    }
}

// out_j = sum_i row_i Y_ij (the row vector row times Y).
void times_vectors(const Work& w, const cd* row, cd* out) {
    for (int j = 0; j < w.k; ++j) {
        cd s = 0.0;
        for (int i = 0; i < w.k; ++i) {
            s += row[i] * w.ym[i + j * w.k];
        }
        out[j] = s;
    }
}

// 1-norm (largest column sum of moduli) of Y.
double vectors_one_norm(const Work& w) {
    double norm = 0.0;
    for (int j = 0; j < w.k; ++j) {
        double s = 0.0;
        for (int i = 0; i < w.k; ++i) {
            s += std::abs(w.ym[i + j * w.k]);
        }
        norm = std::max(norm, s);
    }
    return norm;
}

// u = t Y, LU of Y (zgetrf) into yf, cond = cond1(Y) = 1 / rcond (zgecon with the 1-norm of Y
// before the factorisation), qt = Y^-1 q (zgetrs), gamma = u o qt. cond is infinite when Y is
// exactly singular (zgetrf info > 0). AK_E_LAPACK on an illegal argument.
ak_status vector_residues(const ak_lapack& lap, Work& w, double* cond) {
    const int k = w.k;
    int info = 0;
    times_vectors(w, w.t.data(), w.u.data());
    const double anorm = vectors_one_norm(w);
    std::copy(w.ym.begin(), w.ym.end(), w.yf.begin());
    lap.zgetrf(&k, &k, w.yf.data(), &k, w.py.data(), &info);
    if (info < 0) {
        return AK_E_LAPACK;
    }
    if (info > 0) {
        *cond = std::numeric_limits<double>::infinity();
        return AK_OK;
    }
    double rcond = 0.0;
    lap.zgecon("1", &k, w.yf.data(), &k, &anorm, &rcond, w.zwork.data(), w.rwork.data(), &info);
    if (info < 0) {
        return AK_E_LAPACK;
    }
    std::copy(w.q.begin(), w.q.end(), w.qt.begin());
    lap.zgetrs("N", &k, &FORTRAN_ONE, w.yf.data(), &k, w.py.data(), w.qt.data(), &k, &info);
    if (info < 0) {
        return AK_E_LAPACK;
    }
    for (int j = 0; j < k; ++j) {
        w.gam[j] = w.u[j] * w.qt[j];
    }
    *cond = 1.0 / rcond;
    return AK_OK;
}

// x <- -x over count entries.
void negate(double* x, int count) {
    for (int i = 0; i < count; ++i) {
        x[i] = -x[i];
    }
}

// Sector tangents with the N3 factors: [dX_e | dc_e] = A_ee^-1 ([0 | db_e] - dA_ee [X_e | c_e]),
// dX_o = -A_oo^-1 dA_oo X_o; dA_p and db from dtheta (p != 2).
void sector_tangents(const Plan& p, const double* dtheta, Work& w) {
    combine_terms(p.dense_ee, dtheta, w.dae.data(), w.ne * w.ne);
    combine_terms(p.dense_oo, dtheta, w.dao.data(), w.no * w.no);
    combine_terms(p.rhs_even, dtheta, w.dbe.data(), w.ne);
    small_gemm(w.ne, w.ke + 1, w.ne, w.dae.data(), w.xe.data(), w.dxe.data());
    negate(w.dxe.data(), w.ne * (w.ke + 1));
    double* dce = w.dxe.data() + w.ne * w.ke;
    for (int i = 0; i < w.ne; ++i) {
        dce[i] += w.dbe[i];
    }
    small_getrs(w.ne, w.ke + 1, w.ae.data(), w.pe.data(), w.dxe.data());
    small_gemm(w.no, w.k, w.no, w.dao.data(), w.xo.data(), w.dxo.data());
    negate(w.dxo.data(), w.no * w.k);
    small_getrs(w.no, w.k, w.ao.data(), w.po.data(), w.dxo.data());
}

// dH = Q_o dX_e B + C Q_e dX_o, dq = Q_o dc_e, dt = -r_o dX_o.
void reduced_tangents(const Plan& p, Work& w) {
    small_gemm(w.k, w.ke, w.ne, p.q_o.data(), w.dxe.data(), w.ge.data());
    small_gemm(w.k, w.k, w.ke, w.ge.data(), w.b.data(), w.dh.data());
    small_gemm(w.ke, w.k, w.no, p.q_e.data(), w.dxo.data(), w.go.data());
    small_gemm(w.k, w.k, w.ke, w.c.data(), w.go.data(), w.tmp.data());
    for (int i = 0; i < w.k * w.k; ++i) {
        w.dh[i] += w.tmp[i];
    }
    project_even(p, w, w.dxe.data() + w.ne * w.ke, w.dq.data());
    readout_row(p, w, w.dxo.data(), w.dt.data());
}

// dslope = dt . q + t . dq; dcubic = dt . (H q) + t . (dH q + H dq).
void closed_form_tangents(Work& w, cd* dslope, cd* dcubic) {
    const int k = w.k;
    for (int i = 0; i < k; ++i) {
        double s = 0.0;
        for (int j = 0; j < k; ++j) {
            s += w.dh[i + j * k] * w.q[j] + w.h[i + j * k] * w.dq[j];
        }
        w.dhq[i] = s;
    }
    *dslope = dot(w.dt.data(), w.q.data(), k) + dot(w.t.data(), w.dq.data(), k);
    *dcubic = dot(w.dt.data(), w.hq.data(), k) + dot(w.t.data(), w.dhq.data(), k);
}

// rhs = [dH Y | dq] (k x (k + 1), column-major).
void load_tangent_rhs(Work& w) {
    const int k = w.k;
    for (int j = 0; j < k; ++j) {
        for (int i = 0; i < k; ++i) {
            cd s = 0.0;
            for (int l = 0; l < k; ++l) {
                s += w.dh[i + l * k] * w.ym[l + j * k];
            }
            w.rhs[i + j * k] = s;
        }
    }
    for (int i = 0; i < k; ++i) {
        w.rhs[i + k * k] = w.dq[i];
    }
}

double max_modulus(const std::vector<cd>& x) {
    double m = 0.0;
    for (const cd& z : x) {
        m = std::max(m, std::abs(z));
    }
    return m;
}

// N5 coefficients from rhs = [dHt | dqt] and dtt, with P_jm = u_j dHt_jm qt_m:
// e_m = dtt_m qt_m + u_m dqt_m + sum_{j far} (P_mj + P_jm) / (mu_m - mu_j),
// f_m = P_mm + sum_{j close} P_jm; close: j != m and |mu_j - mu_m| <= CLUSTER_RTOL max|mu|.
void pole_coefficients(const Work& w, cd* e, cd* f) {
    const int k = w.k;
    const double cluster = CLUSTER_RTOL * max_modulus(w.mu);
    const cd* dht = w.rhs.data();
    const cd* dqt = w.rhs.data() + k * k;
    for (int m = 0; m < k; ++m) {
        cd em = w.dtt[m] * w.qt[m] + w.u[m] * dqt[m];
        cd fm = w.u[m] * dht[m + m * k] * w.qt[m];
        for (int j = 0; j < k; ++j) {
            if (j == m) {
                continue;
            }
            const cd pjm = w.u[j] * dht[j + m * k] * w.qt[m];
            if (std::abs(w.mu[m] - w.mu[j]) <= cluster) {
                fm += pjm;
            } else {
                em += (w.u[m] * dht[m + j * k] * w.qt[j] + pjm) / (w.mu[m] - w.mu[j]);
            }
        }
        e[m] = em;
        f[m] = fm;
    }
}

// e and f of one direction from Y: [dHt | dqt] = Y^-1 [dH Y | dq] (one zgetrs with k + 1
// columns), dtt = dt Y. AK_E_LAPACK on an illegal argument.
ak_status eigen_tangents(const ak_lapack& lap, Work& w, cd* e, cd* f) {
    const int k = w.k;
    const int nrhs = k + 1;
    int info = 0;
    load_tangent_rhs(w);
    lap.zgetrs("N", &k, &nrhs, w.yf.data(), &k, w.py.data(), w.rhs.data(), &k, &info);
    if (info < 0) {
        return AK_E_LAPACK;
    }
    times_vectors(w, w.dt.data(), w.dtt.data());
    pole_coefficients(w, e, f);
    return AK_OK;
}

// Tangents of class v along every direction: closed forms always; e and f from the eigenvectors
// when the class keeps its poles, else zero (status 1: the LU supplies the tangent of the sum).
ak_status class_tangents(const Plan& p, const ak_lapack& lap, const Directions& dirs, bool poles,
                         int64_t v, Work& w, const PoleOut& out) {
    for (int32_t d = 0; d < dirs.n_dir; ++d) {
        const int64_t row = d * dirs.n_velocity + v;
        sector_tangents(p, dirs.dtheta + row * AK_TERMS, w);
        reduced_tangents(p, w);
        closed_form_tangents(w, out.dslope + row, out.dcubic + row);
        cd* e = out.e + row * w.k;
        cd* f = out.f + row * w.k;
        if (poles) {
            const ak_status s = eigen_tangents(lap, w, e, f);
            if (s != AK_OK) {
                return s;
            }
        } else {
            std::fill(e, e + w.k, cd(0.0));
            std::fill(f, f + w.k, cd(0.0));
        }
    }
    return AK_OK;
}

// Geev path for one class (N3 eig_geev, N5): status 1 when dgeev does not converge, Y is singular
// or cond1(Y) > cond_max; then the tangents of every direction.
ak_status geev_poles(const Plan& p, const ak_lapack& lap, const Directions& dirs, double cond_max,
                     int64_t v, Work& w, const PoleOut& out) {
    int dgeev_info = 0;
    const ak_status eig = eigen_decomposition(lap, w, &dgeev_info);
    if (eig != AK_OK) {
        return eig;
    }
    if (dgeev_info != 0) {
        write_fallback(w, v, out);
        return class_tangents(p, lap, dirs, false, v, w, out);
    }
    unpack_vectors(w);
    double cond = 0.0;
    const ak_status residues = vector_residues(lap, w, &cond);
    if (residues != AK_OK) {
        return residues;
    }
    const bool poles = cond <= cond_max; // a NaN cond fails too
    if (poles) {
        write_poles(w, v, out);
    } else {
        write_fallback(w, v, out);
    }
    return class_tangents(p, lap, dirs, poles, v, w, out);
}

} // namespace

// Setup of one velocity class: reduce, closed forms, then the Schur residues (n_dir == 0, N3) or
// the geev residues and the tangents (n_dir > 0, N5).
ak_status setup_velocity(const Plan& p, const ak_lapack& lap, const double* theta,
                         const Directions& dirs, double cond_max, int64_t v, Work& w,
                         const PoleOut& out) {
    assemble(p, theta, w);
    if (!solve_sectors(w)) {
        write_singular(w, dirs, v, out);
        return AK_OK;
    }
    build_reduced(p, w);
    write_closed_forms(w, v, out);
    if (!reduced_finite(w)) { // NaN or inf in theta[v], or an overflow: the LU propagates it (N4)
        write_fallback(w, v, out);
        return class_tangents(p, lap, dirs, false, v, w, out);
    }
    if (dirs.n_dir == 0) {
        schur_poles(cond_max, v, w, out);
        return AK_OK;
    }
    return geev_poles(p, lap, dirs, cond_max, v, w, out);
}

namespace {

// The scratch of the calling thread, kept across calls and rebuilt when the plan sizes change. The
// pool's workers persist, so a warm call allocates nothing. Building one Work per thread on the
// caller at every call made ak_poles 205 us instead of 157 us (best of 3000, hyperfine, V = 41,
// 16 threads, M3 Max). Every entry a class reads is written by that class first. It is freed when
// its thread exits: the pool's workers exit with the process, so each holds one Work (95 kB for
// the Rb87 Zeeman D2 plan) until then. A child forked after the pool started keeps the copies of
// the parent's workers, whose threads do not exist there: kept, since freeing them would need a
// registry walked in the child, where POSIX allows a multithreaded parent's child only
// async-signal-safe operations until exec (free is not one;
// https://pubs.opengroup.org/onlinepubs/9799919799/functions/fork.html). A failed allocation
// throws; parallel_for rethrows it on the caller and ak_poles and ak_table return AK_E_MEMORY
// (tests/test_schur.py, memory mode of pole_check).
Work& thread_work(const Plan& p) {
    thread_local std::optional<Work> work;
    if (!work || !work->fits(p)) {
        work.emplace(p);
    } else {
        // sized for this plan by an earlier class or call
    }
    return *work;
}

// Threaded over velocities, chunk 1. Sets failed when a LAPACK routine reports an argument error.
struct PoleJob {
    const Plan* plan;
    const ak_lapack* lapack;
    const double* theta; // [V][AK_TERMS]
    Directions dirs;
    double cond_max;
    PoleOut out;
    std::atomic<bool>* failed;

    void operator()(int64_t v, int32_t /*thread*/) const {
        const ak_status s = setup_velocity(*plan, *lapack, theta + v * AK_TERMS, dirs, cond_max, v,
                                           thread_work(*plan), out);
        if (s != AK_OK) {
            failed->store(true);
        } else {
            // per-class status is already in out; nothing else to do
        }
    }
};

} // namespace

ak_status run_poles(const Plan& p, const ak_lapack& lap, const ak_context& ctx, int64_t n_velocity,
                    const double* theta, const Directions& dirs, const PoleOut& out) {
    const double cond_max = ctx.cond_max == 0.0 ? COND_MAX_DEFAULT : ctx.cond_max;
    std::atomic<bool> failed{false};
    PoleJob job{&p, &lap, theta, dirs, cond_max, out, &failed};
    parallel_for(n_velocity, ctx.n_threads, 1, job);
    return failed.load() ? AK_E_LAPACK : AK_OK;
}

extern "C" AK_EXPORT ak_status ak_poles(ak_plan plan, const ak_context* ctx, int64_t n_velocity,
                                        const double* theta, int32_t n_dir, const double* dtheta,
                                        double* mu, double* gamma, double* e, double* f,
                                        double* slope, double* cubic, double* dslope,
                                        double* dcubic, int32_t* status) {
    try {
        const Plan* found = find_plan(plan);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        const ak_status context = check_context(ctx);
        if (context != AK_OK) {
            return context;
        }
        const ak_status cond = check_cond_max(*ctx);
        if (cond != AK_OK) {
            return cond;
        }
        const ak_status shapes = check_shapes(n_velocity, n_dir, theta);
        if (shapes != AK_OK) {
            return shapes;
        }
        const void* const outputs[N_POLE_OUTPUTS] = {mu, gamma, slope, cubic, status};
        const ak_status pointers = check_outputs(outputs, N_POLE_OUTPUTS);
        if (pointers != AK_OK) {
            return pointers;
        }
        const void* const tangents[N_POLE_TANGENTS] = {e, f, dslope, dcubic};
        const ak_status directions =
            check_directions(n_velocity, n_dir, dtheta, tangents, N_POLE_TANGENTS);
        if (directions != AK_OK) {
            return directions;
        }
        const ak_status rank = check_rank(*found);
        if (rank != AK_OK) {
            return rank;
        }
        const ak_lapack* lapack = lapack_routines();
        if (!lapack_bound(lapack)) {
            return AK_E_LAPACK;
        }
        const PoleOut out{reinterpret_cast<cd*>(mu),
                          reinterpret_cast<cd*>(gamma),
                          reinterpret_cast<cd*>(slope),
                          reinterpret_cast<cd*>(cubic),
                          status,
                          reinterpret_cast<cd*>(e),
                          reinterpret_cast<cd*>(f),
                          reinterpret_cast<cd*>(dslope),
                          reinterpret_cast<cd*>(dcubic)};
        const Directions dirs{n_dir, n_velocity, dtheta};
        return run_poles(*found, *lapack, *ctx, n_velocity, theta, dirs, out);
    } catch (...) {
        return AK_E_MEMORY;
    }
}
