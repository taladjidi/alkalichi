// Random operators A = I + E and their vectors, included by block_check.cpp and
// pipelined_check.cpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace {

constexpr int64_t N = 64;      // operator size
constexpr double SPREAD = 0.3; // E entries N(0, SPREAD^2 / N): A = I + E, as u + m G * (lambda u)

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

} // namespace
