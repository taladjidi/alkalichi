// Check of residual_coefficients (native/cpu/hessenberg.h), built and run by
// tests/test_hessenberg.py: on random cycles of the small problem, the coefficients a of
// the residual in the basis against beta_0 e_0 - Hbar z formed directly. Prints the largest
// |a - (beta_0 e_0 - Hbar z)| over beta_0 + |Hbar| |z| (max norms).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "hessenberg.h"

namespace {

constexpr int32_t RESTART = 30;                 // Krylov dimension, as KRYLOV_DIMENSION (slab.py)
constexpr uint64_t SEED = 20261203;             // random Hessenberg matrices
constexpr int TRIALS = 200;                     // random cycles per length
constexpr int64_t LENGTHS[] = {1, 2, 3, 5, 30}; // cycle lengths `used` checked
constexpr double BETA_0 = 1.0;                  // |r_old|: a scale, the bound is relative

// Hbar column-major [used][used + 2] (the column h of arnoldi_cycle), entries N(0, 1), the
// subdiagonal |N(0, 1)| as the Gram-Schmidt norm.
std::vector<double> random_hessenberg(std::mt19937_64& rng, int64_t used) {
    std::normal_distribution<double> normal;
    const int64_t ld = used + 2;
    std::vector<double> h(static_cast<std::size_t>(used * ld), 0.0);
    for (int64_t k = 0; k < used; ++k) {
        for (int64_t i = 0; i <= k; ++i) {
            h[static_cast<std::size_t>(k * ld + i)] = normal(rng);
        }
        h[static_cast<std::size_t>(k * ld + k + 1)] = std::abs(normal(rng));
    }
    return h;
}

// max |a - (beta_0 e_0 - Hbar z)| / (beta_0 + |Hbar| |z|) of one random cycle.
double relative_error(std::mt19937_64& rng, int64_t used) {
    const int64_t ld = used + 2;
    const std::vector<double> hbar = random_hessenberg(rng, used);
    Hessenberg hs(RESTART);
    hs.beta[0] = BETA_0;
    std::vector<double> h(static_cast<std::size_t>(ld));
    for (int64_t k = 0; k < used; ++k) { // as arnoldi_cycle
        std::copy(hbar.begin() + k * ld, hbar.begin() + (k + 1) * ld, h.begin());
        triangularise(hs, k, h.data());
        std::copy(h.begin(), h.begin() + k + 1, hs.r.begin() + k * (RESTART + 1));
    }
    std::vector<double> z(static_cast<std::size_t>(used)), a(static_cast<std::size_t>(used) + 1);
    back_substitute(hs, used, RESTART, z.data());
    residual_coefficients(hs, used, a.data());
    double error = 0.0, h_norm = 0.0, z_norm = 0.0;
    for (int64_t i = 0; i <= used; ++i) {
        double direct = i == 0 ? BETA_0 : 0.0, row = 0.0;
        for (int64_t k = 0; k < used; ++k) {
            const double entry = hbar[static_cast<std::size_t>(k * ld + i)];
            direct -= entry * z[static_cast<std::size_t>(k)];
            row += std::abs(entry);
        }
        error = std::max(error, std::abs(a[static_cast<std::size_t>(i)] - direct));
        h_norm = std::max(h_norm, row);
    }
    for (double zk : z) {
        z_norm = std::max(z_norm, std::abs(zk));
    }
    return error / (BETA_0 + h_norm * z_norm);
}

} // namespace

int main() {
    std::mt19937_64 rng(SEED);
    double worst_error = 0.0;
    for (int64_t used : LENGTHS) {
        for (int trial = 0; trial < TRIALS; ++trial) {
            worst_error = std::max(worst_error, relative_error(rng, used));
        }
    }
    std::printf("%.17e\n", worst_error);
    return std::isfinite(worst_error) ? 0 : 1;
}
