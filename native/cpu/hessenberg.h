#ifndef ALKALICHI_CPU_HESSENBERG_H
#define ALKALICHI_CPU_HESSENBERG_H

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

// The small problem of one Arnoldi cycle of the tier-2 GMRES, on the host for both libraries
// (native/cpu/slab_solve.cpp, native/cuda/solve.cu): jax.scipy.sparse.linalg.gmres's Givens
// rotations, breakdown threshold and back substitution.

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

#endif // ALKALICHI_CPU_HESSENBERG_H
