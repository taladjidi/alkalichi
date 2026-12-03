// Driver of native/cpu/schur.h for tests/test_schur.py, built with schur.cpp alone: reads the
// count of matrices, then for each its order n, the row count nz, n * n entries of A and nz * n
// entries of the rows r (both column-major) from stdin, and prints, per matrix, schur_reduce's
// info, T, wr, wi and r Z (column-major) of the real Schur form Z^T A Z = T that schur_form
// (poles.cpp) computes. r = I (nz = n) prints Z; poles.cpp carries nz = 3 rows.
#include <cstdio>
#include <vector>

#include "schur.h"

namespace {

constexpr int SCRATCH_PER_ORDER = 2; // hessenberg_reduce scratch: 2 n entries (schur.h)

void print_values(const std::vector<double>& values) {
    for (const double value : values) {
        std::printf("%.17g\n", value);
    }
}

// Reads count entries into values; false when stdin ends early.
bool read_values(std::vector<double>& values) {
    for (double& entry : values) {
        if (std::scanf("%lf", &entry) != 1) {
            return false;
        }
    }
    return true;
}

// Reads A (n x n) and r (nz x n) of one matrix, prints its Schur form; false when stdin ends early.
bool reduce_matrix(int n, int nz) {
    std::vector<double> a(static_cast<std::size_t>(n) * n);
    std::vector<double> z(static_cast<std::size_t>(nz) * n);
    if (!read_values(a) || !read_values(z)) {
        return false;
    }
    std::vector<double> scratch(static_cast<std::size_t>(SCRATCH_PER_ORDER) * n);
    std::vector<double> wr(static_cast<std::size_t>(n)), wi(static_cast<std::size_t>(n));
    hessenberg_reduce(n, a.data(), nz, z.data(), scratch.data());
    const int info = schur_reduce(n, a.data(), wr.data(), wi.data(), nz, z.data());
    std::printf("%d\n", info);
    print_values(a);
    print_values(wr);
    print_values(wi);
    print_values(z);
    return true;
}

// Reads the order and row count of one matrix and reduces it; false on a bad size or an early end.
bool reduce_one() {
    int n = 0;
    int nz = 0;
    if (std::scanf("%d %d", &n, &nz) != 2 || n < 1 || nz < 1) {
        return false;
    } else {
        return reduce_matrix(n, nz);
    }
}

} // namespace

int main() {
    int count = 0;
    if (std::scanf("%d", &count) != 1) {
        return 1;
    } else {
        for (int m = 0; m < count; ++m) {
            if (!reduce_one()) {
                return 1;
            }
        }
        return 0;
    }
}
