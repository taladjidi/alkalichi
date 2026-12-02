#ifndef ALKALICHI_CPU_SLAB_H
#define ALKALICHI_CPU_SLAB_H

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "alkalichi/backend.h"
#include "fft.h"

// State of one tier-2 plane slab operator (ak_slab_* in backend.h). Matrices are stored
// column-major per g x g block, class-major: [V][n_nodes][g][g], so that a class's table is
// contiguous and A y is a sum of contiguous columns.

constexpr int32_t MAX_GROUND = 32; // ground states per class at most: the pixel kernels' stack

// Mask segment [start, end) of one box row and the packed index of its first pixel.
struct RowSpan {
    int64_t start = 0, end = 0, packed = 0;
};

// One thread's scratch: g real rows of By and one band of BAND_WIDTH x Bx complex.
struct ThreadScratch {
    RealBuffer rows;
    ComplexBuffer band;
};

struct Slab {
    // fixed by ak_slab_create
    int64_t box_x = 0, box_y = 0, half = 0; // half = box_y / 2 + 1
    int64_t window_x = 0, window_y = 0, offset_x = 0, offset_y = 0;
    int64_t n_velocity = 0, n_ground = 0, n_nodes = 0, pixels = 0; // pixels = P
    double rate = 0.0;
    std::vector<RowSpan> rows;      // [Bx]
    std::vector<double> multiplier; // [Bx][half], times 1 / (Bx By)
    std::vector<double> generator;  // [V][n_nodes][g][g] S, column-major blocks
    std::vector<double> outside;    // [V][g][g] S0, column-major blocks
    ComplexBuffer spectrum;         // [g][Bx][half] of the class being applied
    std::vector<ThreadScratch> scratch;
    std::unique_ptr<BoxTransforms> transforms;
    // set by ak_slab_prepare
    bool prepared = false;
    std::vector<int32_t> node_index;     // [Wx][Wy]
    std::vector<double> node_weight;     // [Wx][Wy]
    std::vector<double> inverse;         // [V][n_nodes][g][g] (1 - tau S_k)^-1, column-major blocks
    std::vector<double> inverse_outside; // [V][g][g] (1 - tau S0)^-1
    std::mutex busy;                     // serialises prepare and apply on this slab
};

#endif // ALKALICHI_CPU_SLAB_H
