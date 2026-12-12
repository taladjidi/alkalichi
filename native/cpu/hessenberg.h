#ifndef ALKALICHI_CPU_HESSENBERG_H
#define ALKALICHI_CPU_HESSENBERG_H

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

// The small problem of one Arnoldi cycle of the tier-2 GMRES, on the host for both libraries
// (native/cpu/slab_solve.cpp, native/cuda/solve.cu): jax.scipy.sparse.linalg.gmres's Givens
// rotations, breakdown threshold and back substitution, and the coefficients of the cycle's
// residual in its basis.

// jax gmres breakdown threshold: no new direction once |w after| <= BREAKDOWN |w before|.
constexpr double BREAKDOWN = std::numeric_limits<double>::epsilon();

// The larger residual, NaN if either is (std::max(0.0, NaN) is 0.0).
inline double worst(double a, double b) { return std::isnan(a) || a > b ? a : b; }

// jax gmres _givens_rotation (real): the rotation that zeroes b against a.
inline void givens(double a, double b, double& cs, double& sn) {
    if (b == 0.0) {
        cs = 1.0;
        sn = 0.0;
    } else if (std::abs(a) < std::abs(b)) {
        const double t = -a / b, r = 1.0 / std::sqrt(1.0 + t * t);
        cs = r * t;
        sn = r;
    } else {
        const double t = -b / a, r = 1.0 / std::sqrt(1.0 + t * t);
        cs = r;
        sn = r * t;
    }
}

inline void rotate(double* h, int64_t i, double cs, double sn) {
    const double x = h[i], y = h[i + 1];
    h[i] = cs * x - sn * y;
    h[i + 1] = sn * x + cs * y;
}

// The small problem of one Arnoldi cycle: R column-major [restart][restart + 1], beta, rotations.
struct Hessenberg {
    std::vector<double> r, beta, cs, sn;
    explicit Hessenberg(int32_t restart)
        : r(static_cast<std::size_t>(restart) * (restart + 1)),
          beta(static_cast<std::size_t>(restart) + 1), cs(static_cast<std::size_t>(restart)),
          sn(static_cast<std::size_t>(restart)) {}
};

// Rotates column h (k + 2 entries) by the previous rotations and a new one; updates beta.
inline void triangularise(Hessenberg& hs, int64_t k, double* h) {
    for (int64_t i = 0; i < k; ++i) {
        rotate(h, i, hs.cs[static_cast<std::size_t>(i)], hs.sn[static_cast<std::size_t>(i)]);
    }
    double cs = 0.0, sn = 0.0;
    givens(h[k], h[k + 1], cs, sn);
    hs.cs[static_cast<std::size_t>(k)] = cs;
    hs.sn[static_cast<std::size_t>(k)] = sn;
    rotate(h, k, cs, sn);
    rotate(hs.beta.data(), k, cs, sn);
}

// z = R^-1 beta over the first `count` rows (back substitution).
inline void back_substitute(const Hessenberg& hs, int64_t count, int32_t restart, double* z) {
    const int64_t ld = restart + 1;
    for (int64_t i = count - 1; i >= 0; --i) {
        double sum = hs.beta[static_cast<std::size_t>(i)];
        for (int64_t j = i + 1; j < count; ++j) {
            sum -= hs.r[static_cast<std::size_t>(j * ld + i)] * z[j];
        }
        z[i] = sum / hs.r[static_cast<std::size_t>(i * ld + i)];
    }
}

// How an Arnoldi cycle ended: the basis vectors it built past V_0, and whether it broke down.
struct Cycle {
    int64_t used;
    bool breakdown;
};

// True iff the cycle's residual can be formed from its basis and the Givens estimate |beta_used|
// meets atol: false after a breakdown (the dropped direction breaks A M V = V H) or a NaN.
inline bool estimate_met(const Hessenberg& hs, const Cycle& cycle, double atol) {
    return !cycle.breakdown && std::abs(hs.beta[static_cast<std::size_t>(cycle.used)]) <= atol;
}

// a[0..count] with r = sum_i a_i V_i the residual after the cycle's update y += V z, z = R^-1 g:
// A M V_count = V_(count+1) Hbar and r_old = beta_0 V_0 give r = V_(count+1) (beta_0 e_0 - Hbar z),
// and with Q = G_(count-1) ... G_0 (Q Hbar = [R; 0], Q beta_0 e_0 = g) that is
// Q^T (g - [R z; 0]) = g_count Q^T e_count: e_count rotated by G_(count-1)^T, ..., G_0^T.
inline void residual_coefficients(const Hessenberg& hs, int64_t count, double* a) {
    for (int64_t i = 0; i < count; ++i) {
        a[i] = 0.0;
    }
    a[count] = hs.beta[static_cast<std::size_t>(count)];
    for (int64_t i = count - 1; i >= 0; --i) { // G_i^T: the rotation by (cs_i, -sn_i)
        rotate(a, i, hs.cs[static_cast<std::size_t>(i)], -hs.sn[static_cast<std::size_t>(i)]);
    }
}

// Pipelined Arnoldi step k (Ghysels et al. 2013, p(1)-GMRES; native/metal/solve.cpp) of the
// unnormalised basis V_i = scale_i U_i, from the dots p_j = U_j . A M U_k (j <= k): column k of the
// relation A M U_i = sum_(j <= i + 1) relation[i ld + j] U_j (a_j = scale_j^2 p_j, then
// 1 / scale_k) and g_j = sum_(i < k) a_i relation[i ld + j] (j <= k), so that
// U_(k+1) = scale_k (A M U_k - sum_j a_j U_j) and, by linearity,
// A M U_(k+1) = scale_k (A M A M U_k - a_k A M U_k - sum_j g_j U_j).
inline void pipelined_step(int64_t k, const double* scale, const double* p, int64_t ld,
                           double* relation, double* g) {
    double* a = relation + k * ld;
    for (int64_t j = 0; j <= k; ++j) {
        a[j] = scale[j] * scale[j] * p[j];
    }
    a[k + 1] = 1.0 / scale[k];
    for (int64_t j = 0; j <= k; ++j) {
        g[j] = 0.0;
        for (int64_t i = j > 0 ? j - 1 : 0; i < k; ++i) { // column i holds j <= i + 1
            g[j] += a[i] * relation[i * ld + j];
        }
    }
}

#endif // ALKALICHI_CPU_HESSENBERG_H
