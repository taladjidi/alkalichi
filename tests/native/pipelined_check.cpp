// Check of pipelined_step (native/cpu/hessenberg.h), built and run by tests/test_hessenberg.py:
// pipelined Arnoldi cycles (native/metal/solve.cpp DeviceClass::step) in float64 on random
// operators A = I + E against their definition: the A V_(k+1) each step forms by linearity
// against A applied to V_(k+1), and its Hessenberg columns against classical Gram-Schmidt's (the
// gmres_control.h step contract). The pipelined relation's error grows by about sum_i |h_ik| /
// h_(k+1)k a step (about 3.5 here): each error is divided by the bound d_k of that recursion,
// d_0 = EPS |A V_0|, d_(k+1) = (EPS (|A V_k| + sum_i |h_ik|) + sum_i |h_ik| d_i) / h_(k+1)k.
// Prints the largest ratio.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include "hessenberg.h"

namespace {

constexpr int64_t N = 64;       // operator size
constexpr int64_t RESTART = 15; // steps a cycle, as TWO_BEAM_KRYLOV_DIMENSION (nonlocal_chi.py)
constexpr int64_t LD = RESTART + 1;
constexpr double SPREAD = 0.3; // E entries N(0, SPREAD^2 / N): A = I + E, as u + m G * (lambda u)
constexpr double SIGN = -1.0;  // scale_0 = SIGN / |U_0|, as a warm start
constexpr uint64_t SEED = 20261212;                            // random operators and starts
constexpr int TRIALS = 50;                                     // random cycles
constexpr double EPS = std::numeric_limits<double>::epsilon(); // the bound's unit rounding

using Vec = std::vector<double>;

double dot(const Vec& x, const Vec& y) {
    double sum = 0.0;
    for (std::size_t e = 0; e < x.size(); ++e) {
        sum += x[e] * y[e];
    }
    return sum;
}

// a (row-major N x N) times x.
Vec multiply(const Vec& a, const Vec& x) {
    Vec out(static_cast<std::size_t>(N), 0.0);
    for (int64_t r = 0; r < N; ++r) {
        for (int64_t c = 0; c < N; ++c) {
            out[static_cast<std::size_t>(r)] +=
                a[static_cast<std::size_t>(r * N + c)] * x[static_cast<std::size_t>(c)];
        }
    }
    return out;
}

Vec random_vector(std::mt19937_64& rng, std::size_t size, double sigma) {
    std::normal_distribution<double> normal(0.0, sigma);
    Vec v(size);
    for (double& x : v) {
        x = normal(rng);
    }
    return v;
}

// The columns h (k + 2 entries, column-major [RESTART][LD + 1]) of gmres_control.h step by
// classical Gram-Schmidt: w = A scale_k U_k, h_i = scale_i U_i . w, U_(k+1) = w - sum h_i scale_i
// U_i.
Vec cgs_columns(const Vec& a, const Vec& u0) {
    Vec h(static_cast<std::size_t>(RESTART * (LD + 1)), 0.0), scale{SIGN / std::sqrt(dot(u0, u0))};
    std::vector<Vec> u{u0};
    for (int64_t k = 0; k < RESTART; ++k) {
        Vec w = multiply(a, u[static_cast<std::size_t>(k)]);
        for (double& x : w) {
            x *= scale[static_cast<std::size_t>(k)];
        }
        double* column = h.data() + k * (LD + 1);
        for (int64_t i = 0; i <= k; ++i) {
            column[i] = scale[static_cast<std::size_t>(i)] * dot(u[static_cast<std::size_t>(i)], w);
        }
        for (int64_t i = 0; i <= k; ++i) {
            for (int64_t e = 0; e < N; ++e) {
                w[static_cast<std::size_t>(e)] -=
                    column[i] * scale[static_cast<std::size_t>(i)] *
                    u[static_cast<std::size_t>(i)][static_cast<std::size_t>(e)];
            }
        }
        column[k + 1] = std::sqrt(dot(w, w));
        scale.push_back(1.0 / column[k + 1]);
        u.push_back(w);
    }
    return h;
}

// |x - y|.
double distance(const Vec& x, const Vec& y) {
    double sum = 0.0;
    for (std::size_t e = 0; e < x.size(); ++e) {
        sum += (x[e] - y[e]) * (x[e] - y[e]);
    }
    return std::sqrt(sum);
}

// One pipelined cycle: the largest error over its bound (header).
double trial(std::mt19937_64& rng) {
    Vec a = random_vector(rng, static_cast<std::size_t>(N * N), SPREAD / std::sqrt(double(N)));
    for (int64_t d = 0; d < N; ++d) {
        a[static_cast<std::size_t>(d * N + d)] += 1.0;
    }
    const Vec u0 = random_vector(rng, static_cast<std::size_t>(N), 1.0);
    const Vec reference = cgs_columns(a, u0);
    std::vector<Vec> u{u0};
    Vec scale{SIGN / std::sqrt(dot(u0, u0))}, ahead = multiply(a, u0);
    Vec relation(static_cast<std::size_t>(RESTART * LD)), p(LD), g(LD), h(LD + 1);
    Vec bound{EPS * std::abs(scale[0]) * std::sqrt(dot(ahead, ahead))};
    double worst = 0.0;
    for (int64_t k = 0; k < RESTART; ++k) {
        const auto uk = static_cast<std::size_t>(k);
        for (std::size_t i = 0; i <= uk; ++i) {
            p[i] = dot(u[i], ahead);
        }
        pipelined_step(k, scale.data(), p.data(), LD, relation.data(), g.data());
        const double s = scale[uk], before = std::abs(s) * std::sqrt(dot(ahead, ahead));
        const double* coef = relation.data() + k * LD;
        const Vec z = multiply(a, ahead);
        Vec next(static_cast<std::size_t>(N)), w(static_cast<std::size_t>(N));
        for (std::size_t e = 0; e < next.size(); ++e) {
            next[e] = s * ahead[e];
            w[e] = s * z[e] - s * coef[k] * ahead[e];
            for (std::size_t j = 0; j <= uk; ++j) {
                next[e] -= s * coef[j] * u[j][e];
                w[e] -= s * g[j] * u[j][e];
            }
        }
        const double after = std::sqrt(dot(next, next));
        double column_sum = 0.0, column_error = 0.0, reference_sum = 0.0, carried = 0.0;
        for (std::size_t i = 0; i <= uk + 1; ++i) {
            h[i] = i <= uk ? scale[i] * s * p[i] : after;
            const double expected = reference[uk * (LD + 1) + i];
            column_error = std::max(column_error, std::abs(h[i] - expected));
            reference_sum += std::abs(expected);
            if (i <= uk) {
                column_sum += std::abs(h[i]);
                carried += std::abs(h[i]) * bound[i];
            }
        }
        bound.push_back((EPS * (before + column_sum) + carried) / after);
        // w / after = A V_(k+1) formed by linearity, against A applied to V_(k+1) = next / after
        worst = std::max(worst, distance(w, multiply(a, next)) / after / bound[uk + 1]);
        worst = std::max(worst, column_error / (bound[uk] + EPS * reference_sum));
        scale.push_back(1.0 / after);
        u.push_back(next);
        ahead = w;
    }
    return worst;
}

} // namespace

int main() {
    std::mt19937_64 rng(SEED);
    double worst = 0.0;
    for (int t = 0; t < TRIALS; ++t) {
        worst = std::max(worst, trial(rng));
    }
    std::printf("%.17e\n", worst);
    return std::isfinite(worst) ? 0 : 1;
}
