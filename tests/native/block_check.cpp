// Check of Relation, single_column and block_column (native/cpu/hessenberg.h), built and run by
// tests/test_hessenberg.py: Arnoldi cycles of single steps, then two-step blocks
// (native/cpu/slab_solve.cpp single_step, block_step), in float64 with the basis rounded to float32
// on random operators A = I + E. The roundings e_j are known here, so each column's defect
// A V_k - sum_j h_jk V_j must be the combination of e_j and A e_j the relation keeps, and the
// defects summed with random weights must stay under defect_bound. Prints the largest distance of a
// defect from its combination, in units of the float32 rounding, and the largest sum over its
// bound, and defect_bound of a small relation filled in by hand.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "hessenberg.h"

namespace {

constexpr int64_t N = 64;       // operator size
constexpr int32_t RESTART = 30; // steps a cycle, as KRYLOV_DIMENSION (alkalichi/slab.py)
constexpr int64_t SINGLES = 4;  // steps before the first block, as BLOCK_FROM (slab_solve.cpp)
constexpr double SPREAD = 0.3;  // E entries N(0, SPREAD^2 / N): A = I + E, as u + m G * (lambda u)
constexpr double ROUNDING = 0x1p-24; // unit roundoff of float32
constexpr uint64_t SEED = 20261223;  // random operators and starts
constexpr int TRIALS = 50;           // random cycles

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
    for (std::size_t e = 0; e < a.size(); ++e) {
        out[e / static_cast<std::size_t>(N)] += a[e] * x[e % static_cast<std::size_t>(N)];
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

// w -= factor v.
void subtract(Vec& w, double factor, const Vec& v) {
    for (std::size_t e = 0; e < w.size(); ++e) {
        w[e] -= factor * v[e];
    }
}

double norm(const Vec& x) { return std::sqrt(dot(x, x)); }

// The stored vectors V_j and their roundings e_j = V_j - (unrounded V_j).
struct Basis {
    std::vector<Vec> v, e;
};

// Adds w / length, rounded to float32.
void store(Basis& basis, const Vec& w, double length) {
    Vec v(w.size()), e(w.size());
    for (std::size_t i = 0; i < w.size(); ++i) {
        v[i] = static_cast<float>(w[i] / length);
        e[i] = v[i] - w[i] / length;
    }
    basis.v.push_back(v);
    basis.e.push_back(e);
}

// w less its projections on the basis (one classical Gram-Schmidt pass), which go to h.
void project(const std::vector<Vec>& v, Vec& w, Vec& h) {
    for (std::size_t i = 0; i < v.size(); ++i) {
        h[i] = dot(v[i], w);
    }
    for (std::size_t i = 0; i < v.size(); ++i) {
        subtract(w, h[i], v[i]);
    }
}

// Step k, or steps k and k + 1 as a block: the basis and the relation's columns.
void step(const Vec& a, Basis& basis, Relation& rel, bool block) {
    const std::size_t k = basis.v.size() - 1;
    Vec w = multiply(a, basis.v[k]), ahead = multiply(a, w), h(k + 2), p(k + 3);
    project(basis.v, w, h);
    project(basis.v, ahead, p);
    h[k + 1] = norm(w);
    single_column(rel, static_cast<int64_t>(k), h.data());
    store(basis, w, h[k + 1]);
    if (block) {
        p[k + 1] = dot(w, ahead) / h[k + 1];
        subtract(ahead, p[k + 1] / h[k + 1], w);
        p[k + 2] = norm(ahead);
        block_column(rel, static_cast<int64_t>(k), p.data());
        store(basis, ahead, p[k + 2]);
    }
}

// Column k's defect, A applied to the stored V_k.
Vec defect(const Vec& a, const Basis& basis, const Relation& rel, std::size_t k) {
    Vec d = multiply(a, basis.v[k]);
    for (std::size_t j = 0; j <= k + 1; ++j) {
        subtract(d, rel.h[k * static_cast<std::size_t>(rel.ld) + j], basis.v[j]);
    }
    return d;
}

// |d - sum_j (direct_j e_j + through_j A e_j)| of column k, in units of the rounding.
double mismatch(const Vec& a, const Basis& basis, const Relation& rel, std::size_t k, Vec d) {
    for (std::size_t j = 0; j <= k + 1; ++j) {
        const std::size_t at = k * static_cast<std::size_t>(rel.ld) + j;
        subtract(d, rel.direct[at], basis.e[j]);
        subtract(d, rel.through[at], multiply(a, basis.e[j]));
    }
    return norm(d) / ROUNDING;
}

struct Ratios {
    double identity, bound;
};

// One cycle: the largest mismatch of a column, and |sum_k z_k d_k| over its bound at the largest,
// for z a unit vector (one column) and a random one.
Ratios trial(std::mt19937_64& rng) {
    Vec a = random_vector(rng, static_cast<std::size_t>(N * N), SPREAD / std::sqrt(double(N)));
    for (std::size_t d = 0; d < a.size(); d += static_cast<std::size_t>(N + 1)) {
        a[d] += 1.0;
    }
    const Vec r = random_vector(rng, static_cast<std::size_t>(N), 1.0);
    const Vec z = random_vector(rng, static_cast<std::size_t>(RESTART), 1.0);
    Basis basis;
    store(basis, r, norm(r));
    Relation rel(RESTART, ROUNDING);
    while (std::ssize(basis.v) <= RESTART) {
        step(a, basis, rel, std::ssize(basis.v) > SINGLES);
    }
    Ratios largest{0.0, 0.0};
    Vec sum(static_cast<std::size_t>(N), 0.0);
    for (std::size_t k = 0; k < static_cast<std::size_t>(RESTART); ++k) {
        const Vec d = defect(a, basis, rel, k);
        largest.identity = worst(largest.identity, mismatch(a, basis, rel, k, d));
        Vec unit(static_cast<std::size_t>(RESTART), 0.0);
        unit[k] = 1.0;
        largest.bound = worst(largest.bound, norm(d) / defect_bound(rel, RESTART, unit.data()));
        subtract(sum, -z[k], d);
    }
    largest.bound = worst(largest.bound, norm(sum) / defect_bound(rel, RESTART, z.data()));
    return largest;
}

// defect_bound of two columns by hand, every coefficient in use: direct z = (7, -8, 8) and through
// z = (4, 5, -4) for z = (1, 2), |A| = the longest column of h = |(3, 4)| = 5, so the bound is
// 0.5 (23 + 5 * 13) = 44, exact in float64.
double hand_bound() {
    Relation rel(2, 0.5);
    rel.h = {3.0, 4.0, 0.0, 1.0, 2.0, 2.0};
    rel.direct = {1.0, 2.0, 0.0, 3.0, -5.0, 4.0};
    rel.through = {2.0, -1.0, 0.0, 1.0, 3.0, -2.0};
    const double z[2] = {1.0, 2.0};
    return defect_bound(rel, 2, z);
}

} // namespace

int main() {
    std::mt19937_64 rng(SEED);
    Ratios largest{0.0, 0.0};
    for (int t = 0; t < TRIALS; ++t) {
        const Ratios one = trial(rng);
        largest = {worst(largest.identity, one.identity), worst(largest.bound, one.bound)};
    }
    std::printf("%.17e %.17e %.17e\n", largest.identity, largest.bound, hand_bound());
    return std::isfinite(largest.identity) && std::isfinite(largest.bound) ? 0 : 1;
}
