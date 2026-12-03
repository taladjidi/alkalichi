#include "schur.h"

#include <algorithm>
#include <cmath>

namespace {

// dlarfg SAFMIN = dlamch('S') / dlamch('E') = 2^-1022 / 2^-53: a smaller |beta| is rescaled.
constexpr double REFLECTOR_SAFE_MIN = 0x1p-969;
constexpr int RESCALE_MAX = 20; // dlarfg KNT, dlanv2 COUNT: at most 20 rescalings
// dnrm2 (LAPACK 3.10+, Blue's thresholds tsml = 2^-511, tbig = 2^486): with every |entry| in
// [tsml, tbig] the plain sum of squares of 17 entries neither overflows nor loses its largest term.
constexpr double NORM_SMALL = 0x1p-511;
constexpr double NORM_BIG = 0x1p+486;
constexpr double SHIFT_DIAGONAL = 0.75;       // dlahqr DAT1: exceptional shift, diagonal factor
constexpr double SHIFT_OFFDIAGONAL = -0.4375; // dlahqr DAT2: exceptional shift, off-diagonal
constexpr int EXCEPTIONAL_PERIOD = 10;        // dlahqr KEXSH: exceptional shifts every 10 sweeps
// dlahqr MOD(KDEFL, 2 KEXSH): every second exceptional shift is taken at the bottom of the block.
constexpr int BOTTOM_SHIFT_PERIOD = 2 * EXCEPTIONAL_PERIOD;
constexpr int ITERATIONS_PER_ROW = 30;  // dlahqr ITMAX = 30 max(10, n)
constexpr int ITERATIONS_MIN_ROWS = 10; // dlahqr ITMAX = 30 max(10, n)
constexpr int BULGE_ROWS = 3;           // dlahqr: reflectors of 3 rows (2 at the bottom)
constexpr double SPLIT_MARGIN = 4.0;    // dlanv2 MULTPL: real eigenvalues once z >= 4 eps
// dlanv2 SAFMN2 = 2^int(log2(dlamch('S') / dlamch('P')) / 2) = 2^int(-970 / 2), and 1 / SAFMN2.
constexpr double PAIR_SAFE_MIN = 0x1p-485;
constexpr double PAIR_SAFE_MAX = 0x1p+485;
constexpr double HALF = 0.5;

// Entry (i, j) of the column-major matrix a with leading dimension ld.
inline double& at(double* a, int ld, int i, int j) { return a[i + j * ld]; }
inline double at(const double* a, int ld, int i, int j) { return a[i + j * ld]; }

// sqrt(alpha^2 + x . x) over n entries of x, as dlapy2(alpha, dnrm2(x)) without overflow or
// harmful underflow.
double extended_norm(double alpha, int n, const double* x) {
    double big = std::abs(alpha);
    for (int i = 0; i < n; ++i) {
        big = std::max(big, std::abs(x[i]));
    }
    if (big >= NORM_SMALL && big <= NORM_BIG) {
        double sum = alpha * alpha;
        for (int i = 0; i < n; ++i) {
            sum += x[i] * x[i];
        }
        return std::sqrt(sum);
    }
    if (big == 0.0) {
        return 0.0;
    } else {
        // outside Blue's range: scale by the largest entry (division keeps subnormals finite)
    }
    double sum = (alpha / big) * (alpha / big);
    for (int i = 0; i < n; ++i) {
        sum += (x[i] / big) * (x[i] / big);
    }
    return big * std::sqrt(sum);
}

// True when every one of the n entries of x is zero.
bool all_zero(int n, const double* x) {
    for (int i = 0; i < n; ++i) {
        if (x[i] != 0.0) {
            return false;
        }
    }
    return true;
}

void scale(int n, double factor, double* x) {
    for (int i = 0; i < n; ++i) {
        x[i] *= factor;
    }
}

// dlarfg's rescaling of a tiny beta: scales alpha and x up by 1 / REFLECTOR_SAFE_MIN until
// |beta| >= REFLECTOR_SAFE_MIN (at most RESCALE_MAX times); returns the count.
int rescale_tiny(int n, double& alpha, double* x, double& beta) {
    int count = 0;
    do {
        ++count;
        scale(n, 1.0 / REFLECTOR_SAFE_MIN, x);
        beta /= REFLECTOR_SAFE_MIN;
        alpha /= REFLECTOR_SAFE_MIN;
    } while (std::abs(beta) < REFLECTOR_SAFE_MIN && count < RESCALE_MAX);
    beta = -std::copysign(extended_norm(alpha, n, x), alpha);
    return count;
}

// dlarfg: the reflector I - tau (1; v)(1; v)^T that maps (alpha; x) (n entries) to (beta; 0).
// alpha becomes beta and x becomes v; returns tau (0 when x is zero).
double reflector(int n, double& alpha, double* x) {
    if (n <= 1 || all_zero(n - 1, x)) {
        return 0.0;
    }
    double beta = -std::copysign(extended_norm(alpha, n - 1, x), alpha);
    int count = 0;
    if (std::abs(beta) < REFLECTOR_SAFE_MIN) {
        count = rescale_tiny(n - 1, alpha, x, beta);
    } else {
        // beta in range: no rescaling
    }
    const double tau = (beta - alpha) / beta;
    scale(n - 1, 1.0 / (alpha - beta), x);
    for (int j = 0; j < count; ++j) {
        beta *= REFLECTOR_SAFE_MIN;
    }
    alpha = beta;
    return tau;
}

// a <- a (I - tau v v^T) on the rows x m block a (leading dimension ld); w holds rows entries.
void reflect_right(int ld, int rows, int m, const double* v, double tau, double* a, double* w) {
    std::fill(w, w + rows, 0.0);
    for (int l = 0; l < m; ++l) {
        const double* col = a + l * ld;
        for (int i = 0; i < rows; ++i) {
            w[i] += col[i] * v[l];
        }
    }
    for (int l = 0; l < m; ++l) {
        double* col = a + l * ld;
        const double f = tau * v[l];
        for (int i = 0; i < rows; ++i) {
            col[i] -= w[i] * f;
        }
    }
}

// a <- (I - tau v v^T) a on the m x cols block a (leading dimension ld).
void reflect_left(int ld, int cols, int m, const double* v, double tau, double* a) {
    for (int j = 0; j < cols; ++j) {
        double* col = a + j * ld;
        double s = 0.0;
        for (int l = 0; l < m; ++l) {
            s += v[l] * col[l];
        }
        s *= tau;
        for (int l = 0; l < m; ++l) {
            col[l] -= s * v[l];
        }
    }
}

// dlahqr's shifts: two real or a complex pair, the eigenvalues of a 2 x 2 block.
struct Shifts {
    double r1, i1, r2, i2;
};

// Eigenvalues of [h11 h12; h21 h22] as dlahqr takes them for shifts: a complex pair, or the real
// eigenvalue closer to h22 twice.
Shifts block_shifts(double h11, double h12, double h21, double h22) {
    const double s = std::abs(h11) + std::abs(h12) + std::abs(h21) + std::abs(h22);
    if (s == 0.0) {
        return {0.0, 0.0, 0.0, 0.0};
    }
    h11 /= s;
    h21 /= s;
    h12 /= s;
    h22 /= s;
    const double tr = (h11 + h22) * HALF;
    const double det = (h11 - tr) * (h22 - tr) - h12 * h21;
    const double rtdisc = std::sqrt(std::abs(det));
    if (det >= 0.0) {
        return {tr * s, rtdisc * s, tr * s, -rtdisc * s};
    }
    const double rt1 = tr + rtdisc;
    const double rt2 = tr - rtdisc;
    const double rt = std::abs(rt1 - h22) <= std::abs(rt2 - h22) ? rt1 * s : rt2 * s;
    return {rt, 0.0, rt, 0.0};
}

// Shifts of sweep kdefl on the active block l..i (i >= l + 2): exceptional every
// EXCEPTIONAL_PERIOD sweeps without deflation, else the trailing 2 x 2 block (dlahqr).
Shifts sweep_shifts(int n, const double* h, int l, int i, int kdefl) {
    if (kdefl % BOTTOM_SHIFT_PERIOD == 0) {
        const double s = std::abs(at(h, n, i, i - 1)) + std::abs(at(h, n, i - 1, i - 2));
        const double h11 = SHIFT_DIAGONAL * s + at(h, n, i, i);
        return block_shifts(h11, SHIFT_OFFDIAGONAL * s, s, h11);
    }
    if (kdefl % EXCEPTIONAL_PERIOD == 0) {
        const double s = std::abs(at(h, n, l + 1, l)) + std::abs(at(h, n, l + 2, l + 1));
        const double h11 = SHIFT_DIAGONAL * s + at(h, n, l, l);
        return block_shifts(h11, SHIFT_OFFDIAGONAL * s, s, h11);
    }
    return block_shifts(at(h, n, i - 1, i - 1), at(h, n, i - 1, i), at(h, n, i, i - 1),
                        at(h, n, i, i));
}

// |h(k - 1, k - 2)| + |h(k + 1, k)|, the entries next to a zero diagonal pair (dlahqr).
double neighbours(int n, const double* h, int k) {
    double tst = 0.0;
    if (k >= 2) {
        tst += std::abs(at(h, n, k - 1, k - 2));
    }
    if (k + 1 < n) {
        tst += std::abs(at(h, n, k + 1, k));
    }
    return tst;
}

// True when the subdiagonal entry (k, k - 1) is negligible (dlahqr: the test of Ahues and Kressner,
// 2004).
bool negligible(int n, const double* h, int k, double smlnum) {
    const double sub = std::abs(at(h, n, k, k - 1));
    if (sub <= smlnum) {
        return true;
    }
    double tst = std::abs(at(h, n, k - 1, k - 1)) + std::abs(at(h, n, k, k));
    if (tst == 0.0) {
        tst = neighbours(n, h, k);
    } else {
        // the diagonal sets the scale
    }
    if (sub > ULP * tst) {
        return false;
    }
    const double sup = std::abs(at(h, n, k - 1, k));
    const double ab = std::max(sub, sup);
    const double ba = std::min(sub, sup);
    const double hkk = std::abs(at(h, n, k, k));
    const double diff = std::abs(at(h, n, k - 1, k - 1) - at(h, n, k, k));
    const double aa = std::max(hkk, diff);
    const double bb = std::min(hkk, diff);
    const double s = aa + ab;
    return ba * (ab / s) <= std::max(smlnum, ULP * (bb * (aa / s)));
}

// First row of the active block l..i: the largest k in (l, i] with a negligible subdiagonal
// entry (k, k - 1), else l.
int split_row(int n, const double* h, int l, int i, double smlnum) {
    for (int k = i; k > l; --k) {
        if (negligible(n, h, k, smlnum)) {
            return k;
        }
    }
    return l;
}

// v = first column of (H - s1)(H - s2) at row m, scaled to unit 1-norm (dlahqr loop 50).
void bulge_vector(int n, const double* h, int m, const Shifts& s, double* v) {
    const double hmm = at(h, n, m, m);
    const double scale_m = std::abs(hmm - s.r2) + std::abs(s.i2) + std::abs(at(h, n, m + 1, m));
    const double h21s = at(h, n, m + 1, m) / scale_m;
    v[0] = h21s * at(h, n, m, m + 1) + (hmm - s.r1) * ((hmm - s.r2) / scale_m) -
           s.i1 * (s.i2 / scale_m);
    v[1] = h21s * (hmm + at(h, n, m + 1, m + 1) - s.r1 - s.r2);
    v[2] = h21s * at(h, n, m + 2, m + 1);
    const double norm = std::abs(v[0]) + std::abs(v[1]) + std::abs(v[2]);
    v[0] /= norm;
    v[1] /= norm;
    v[2] /= norm;
}

// Row m where the sweep starts on the active block l..i: the largest m in [l, i - 2] whose
// bulge does not disturb the negligible entry (m, m - 1), else l. Leaves its bulge vector in v.
int sweep_row(int n, const double* h, int l, int i, const Shifts& s, double* v) {
    for (int m = i - 2; m > l; --m) {
        bulge_vector(n, h, m, s, v);
        const double off = std::abs(at(h, n, m, m - 1)) * (std::abs(v[1]) + std::abs(v[2]));
        const double diag = std::abs(at(h, n, m - 1, m - 1)) + std::abs(at(h, n, m, m)) +
                            std::abs(at(h, n, m + 1, m + 1));
        if (off <= ULP * std::abs(v[0]) * diag) {
            return m;
        }
    }
    bulge_vector(n, h, l, s, v);
    return l;
}

// Reflector I - t1 (1, v2, v3)(1, v2, v3)^T on rows and columns k..k + 2: rows over columns
// k..n - 1, columns over rows 0..min(k + 3, i), and the columns of the nz x n block r.
void reflect3(int n, double* h, int nz, double* r, int k, int i, double v2, double v3, double t1) {
    const double t2 = t1 * v2;
    const double t3 = t1 * v3;
    for (int j = k; j < n; ++j) {
        double* c = h + k + j * n;
        const double sum = c[0] + v2 * c[1] + v3 * c[2];
        c[0] -= sum * t1;
        c[1] -= sum * t2;
        c[2] -= sum * t3;
    }
    double* __restrict c0 = h + k * n;
    double* __restrict c1 = h + (k + 1) * n;
    double* __restrict c2 = h + (k + 2) * n;
    const int last = std::min(k + BULGE_ROWS, i);
    for (int j = 0; j <= last; ++j) {
        const double sum = c0[j] + v2 * c1[j] + v3 * c2[j];
        c0[j] -= sum * t1;
        c1[j] -= sum * t2;
        c2[j] -= sum * t3;
    }
    double* __restrict z0 = r + k * nz;
    double* __restrict z1 = r + (k + 1) * nz;
    double* __restrict z2 = r + (k + 2) * nz;
    for (int j = 0; j < nz; ++j) {
        const double sum = z0[j] + v2 * z1[j] + v3 * z2[j];
        z0[j] -= sum * t1;
        z1[j] -= sum * t2;
        z2[j] -= sum * t3;
    }
}

// The 2-row reflector at the bottom of a sweep (k = i - 1): rows over columns k..n - 1, columns
// over rows 0..i, and the columns of r.
void reflect2(int n, double* h, int nz, double* r, int k, int i, double v2, double t1) {
    const double t2 = t1 * v2;
    for (int j = k; j < n; ++j) {
        double* c = h + k + j * n;
        const double sum = c[0] + v2 * c[1];
        c[0] -= sum * t1;
        c[1] -= sum * t2;
    }
    double* __restrict c0 = h + k * n;
    double* __restrict c1 = h + (k + 1) * n;
    for (int j = 0; j <= i; ++j) {
        const double sum = c0[j] + v2 * c1[j];
        c0[j] -= sum * t1;
        c1[j] -= sum * t2;
    }
    double* __restrict z0 = r + k * nz;
    double* __restrict z1 = r + (k + 1) * nz;
    for (int j = 0; j < nz; ++j) {
        const double sum = z0[j] + v2 * z1[j];
        z0[j] -= sum * t1;
        z1[j] -= sum * t2;
    }
}

// One implicit double-shift QR sweep on the active block l..i from row m, bulge vector v
// (dlahqr loop 130).
void qr_sweep(int n, double* h, int nz, double* r, int l, int m, int i, double* v) {
    for (int k = m; k < i; ++k) {
        const int nr = std::min(BULGE_ROWS, i - k + 1);
        if (k > m) {
            std::copy(h + k + (k - 1) * n, h + k + nr + (k - 1) * n, v);
        } else {
            // the first reflector takes the bulge vector of sweep_row
        }
        const double t1 = reflector(nr, v[0], v + 1);
        if (k > m) {
            at(h, n, k, k - 1) = v[0];
            at(h, n, k + 1, k - 1) = 0.0;
            if (k < i - 1) {
                at(h, n, k + 2, k - 1) = 0.0;
            } else {
                // a 2-row reflector: no third row to clear
            }
        } else if (m > l) {
            at(h, n, k, k - 1) *= 1.0 - t1; // dlahqr: not -h(k, k - 1), for underflowing v2, v3
        } else {
            // the sweep starts at the top of the block: no entry left of it
        }
        if (nr == BULGE_ROWS) {
            reflect3(n, h, nz, r, k, i, v[1], v[2], t1);
        } else {
            reflect2(n, h, nz, r, k, i, v[1], t1);
        }
    }
}

// Sweeps on the active block ending at row i until a 1 x 1 or 2 x 2 block splits off at its
// bottom; returns that block's first row, or -1 when itmax + 1 sweeps did not (dlahqr loop 140).
int converge_block(int n, double* h, int nz, double* r, int i, double smlnum, int itmax) {
    double v[BULGE_ROWS];
    int l = 0;
    int kdefl = 0;
    for (int its = 0; its <= itmax; ++its) {
        l = split_row(n, h, l, i, smlnum);
        if (l > 0) {
            at(h, n, l, l - 1) = 0.0;
        } else {
            // the block reaches row 0
        }
        if (l >= i - 1) {
            return l;
        }
        ++kdefl;
        const Shifts s = sweep_shifts(n, h, l, i, kdefl);
        const int m = sweep_row(n, h, l, i, s, v);
        qr_sweep(n, h, nz, r, l, m, i, v);
    }
    return -1;
}

// Plane rotation of the n entries x (stride incx) and y (stride incy), as drot.
void rotate(int n, double* x, int incx, double* y, int incy, double cs, double sn) {
    for (int j = 0; j < n; ++j) {
        const double xj = x[j * incx];
        const double yj = y[j * incy];
        x[j * incx] = cs * xj + sn * yj;
        y[j * incy] = cs * yj - sn * xj;
    }
}

struct Rotation {
    double cs, sn;
};

// dlanv2 when z < 4 eps: scales temp = a - d and sigma = b + c into (PAIR_SAFE_MIN,
// PAIR_SAFE_MAX), at most RESCALE_MAX + 1 times.
void rescale_pair(double& temp, double& sigma) {
    for (int count = 1;; ++count) {
        const double big = std::max(std::abs(temp), std::abs(sigma));
        if (big >= PAIR_SAFE_MAX) {
            sigma *= PAIR_SAFE_MIN;
            temp *= PAIR_SAFE_MIN;
        } else if (big <= PAIR_SAFE_MIN) {
            sigma *= PAIR_SAFE_MAX;
            temp *= PAIR_SAFE_MAX;
        } else {
            return;
        }
        if (count > RESCALE_MAX) {
            return;
        } else {
            // dlanv2 tests again
        }
    }
}

// dlanv2 when z < 4 eps: the rotation that equalises the diagonal, then splits the block when
// b and c end with the same sign (real eigenvalues).
Rotation equalize_block(double& a, double& b, double& c, double& d) {
    double temp = a - d;
    double sigma = b + c;
    rescale_pair(temp, sigma);
    const double p = HALF * temp;
    const double tau = std::hypot(sigma, temp);
    double cs = std::sqrt(HALF * (1.0 + std::abs(sigma) / tau));
    double sn = -(p / (tau * cs)) * std::copysign(1.0, sigma);
    const double aa = a * cs + b * sn;
    const double bb = -a * sn + b * cs;
    const double cc = c * cs + d * sn;
    const double dd = -c * sn + d * cs;
    b = bb * cs + dd * sn;
    c = -aa * sn + cc * cs;
    const double mid = HALF * ((aa * cs + cc * sn) + (-bb * sn + dd * cs));
    a = mid;
    d = mid;
    if (c == 0.0) {
        return {cs, sn};
    }
    if (b == 0.0) {
        b = -c;
        c = 0.0;
        return {-sn, cs};
    }
    if (std::copysign(1.0, b) != std::copysign(1.0, c)) {
        return {cs, sn}; // complex pair in standard form
    }
    const double sab = std::sqrt(std::abs(b));
    const double sac = std::sqrt(std::abs(c));
    const double root = std::copysign(sab * sac, c);
    const double scale_bc = 1.0 / std::sqrt(std::abs(b + c));
    a = mid + root;
    d = mid - root;
    b -= c;
    c = 0.0;
    const double cs1 = sab * scale_bc;
    const double sn1 = sac * scale_bc;
    return {cs * cs1 - sn * sn1, cs * sn1 + sn * cs1};
}

// dlanv2: the Schur factorisation of the real 2 x 2 [a b; c d] in place, in standard form, and
// its rotation; eigenvalues in wr[0..1], wi[0..1] (a complex pair with wi[0] > 0).
Rotation standardize(double& a, double& b, double& c, double& d, double* wr, double* wi) {
    Rotation g{1.0, 0.0};
    if (c == 0.0) {
        // already upper triangular
    } else if (b == 0.0) {
        g = {0.0, 1.0};
        std::swap(a, d);
        b = -c;
        c = 0.0;
    } else if (a - d == 0.0 && std::copysign(1.0, b) != std::copysign(1.0, c)) {
        // already in standard form
    } else {
        const double temp = a - d;
        const double p = HALF * temp;
        const double bcmax = std::max(std::abs(b), std::abs(c));
        const double bcmis =
            std::min(std::abs(b), std::abs(c)) * std::copysign(1.0, b) * std::copysign(1.0, c);
        const double big = std::max(std::abs(p), bcmax);
        const double z = (p / big) * p + (bcmax / big) * bcmis;
        if (z >= SPLIT_MARGIN * ULP) {
            const double zr = p + std::copysign(std::sqrt(big) * std::sqrt(z), p);
            a = d + zr;
            d -= (bcmax / zr) * bcmis;
            const double tau = std::hypot(c, zr);
            g = {zr / tau, c / tau};
            b -= c;
            c = 0.0;
        } else {
            g = equalize_block(a, b, c, d);
        }
    }
    wr[0] = a;
    wr[1] = d;
    if (c == 0.0) { // two real eigenvalues: both wi are +0, as dlanv2 stores RT1I and RT2I
        wi[0] = 0.0;
        wi[1] = 0.0;
    } else {
        wi[0] = std::sqrt(std::abs(b)) * std::sqrt(std::abs(c));
        wi[1] = -wi[0];
    }
    return g;
}

// Eigenvalues of the converged block l..i (1 x 1, or 2 x 2 standardized by dlanv2 with its
// rotation applied to the rest of h and to r).
void store_eigenvalues(int n, double* h, int nz, double* r, int l, int i, double* wr, double* wi) {
    if (l == i) {
        wr[i] = at(h, n, i, i);
        wi[i] = 0.0;
        return;
    }
    const Rotation g = standardize(at(h, n, i - 1, i - 1), at(h, n, i - 1, i), at(h, n, i, i - 1),
                                   at(h, n, i, i), wr + i - 1, wi + i - 1);
    rotate(n - 1 - i, h + (i - 1) + (i + 1) * n, n, h + i + (i + 1) * n, n, g.cs, g.sn);
    rotate(i - 1, h + (i - 1) * n, 1, h + i * n, 1, g.cs, g.sn);
    rotate(nz, r + (i - 1) * nz, 1, r + i * nz, 1, g.cs, g.sn);
}

// dlahqr zeroes the entries below the first subdiagonal that the bulge chasing reads: the two
// under the subdiagonal that a 3-row bulge fills (dlahqr loop 10 and the H(IHI, IHI - 2) after it).
void clear_below_bulge(int n, double* h) {
    for (int j = 0; j + BULGE_ROWS < n; ++j) {
        at(h, n, j + BULGE_ROWS - 1, j) = 0.0;
        at(h, n, j + BULGE_ROWS, j) = 0.0;
    }
    if (n >= BULGE_ROWS) {
        at(h, n, n - 1, n - BULGE_ROWS) = 0.0;
    } else {
        // no entry two rows below the diagonal
    }
}

} // namespace

void hessenberg_reduce(int n, double* a, int nz, double* r, double* scratch) {
    double* v = scratch;
    double* w = scratch + n;
    for (int i = 0; i + 2 < n; ++i) {
        const int m = n - i - 1; // the reflector acts on rows and columns i + 1..n - 1
        double* col = a + i * n;
        const double tau = reflector(m, col[i + 1], col + i + 2);
        v[0] = 1.0;
        for (int l = 1; l < m; ++l) {
            v[l] = col[i + 1 + l];
            col[i + 1 + l] = 0.0;
        }
        reflect_right(n, n, m, v, tau, a + (i + 1) * n, w);
        reflect_left(n, m, m, v, tau, a + (i + 1) + (i + 1) * n);
        reflect_right(nz, nz, m, v, tau, r + (i + 1) * nz, w);
    }
}

int schur_reduce(int n, double* h, double* wr, double* wi, int nz, double* r) {
    if (n == 1) {
        wr[0] = h[0];
        wi[0] = 0.0;
        return 0;
    } else {
        // n == 0 runs no sweep; n >= 2 iterates
    }
    clear_below_bulge(n, h);
    const double smlnum = SAFE_MIN * (static_cast<double>(n) / ULP);
    const int itmax = ITERATIONS_PER_ROW * std::max(ITERATIONS_MIN_ROWS, n);
    for (int i = n - 1; i >= 0;) {
        const int l = converge_block(n, h, nz, r, i, smlnum, itmax);
        if (l < 0) {
            return i + 1;
        }
        store_eigenvalues(n, h, nz, r, l, i, wr, wi);
        i = l - 1;
    }
    return 0;
}
