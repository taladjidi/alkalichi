#ifndef ALKALICHI_CUDA_WALL_H
#define ALKALICHI_CUDA_WALL_H

#include <cstdint>

#include "device.h"
#include "lit_fft.h"
#include "slab_tables.h"

// The wall's part of R_l on the GPU (ak_slab_reduction in backend.h; the CPU's is
// native/cpu/slab.cpp project_row, wall_component and expand_row): the products of the fields' rows
// with the modes along y, then per component the modes along x, the core C_l and the modes along x
// back. The kernels that read the convolution add the modes along y (wall_at).

// What wall_at reads, by value: no modes without a reduction.
template <class T> struct WallField {
    int64_t modes = 0, box_x = 0, box_y = 0;
    const T* modes_y = nullptr; // [By][q]
    const T* rows = nullptr;    // [g][Bx][q]
};

// The wall's part of component c at box pixel (x, y), 0 without modes.
template <class T>
__device__ __forceinline__ T wall_at(const WallField<T>& wall, int64_t c, int64_t x, int64_t y) {
    const T* row = wall.rows + (c * wall.box_x + x) * wall.modes;
    const T* mode = wall.modes_y + y * wall.modes;
    T sum = T(0);
    for (int64_t b = 0; b < wall.modes; ++b) {
        sum += row[b] * mode[b];
    }
    return sum;
}

// The wall's modes and cores on the device in T, and the rows of one operator call.
template <class T> struct Wall {
    int64_t modes = 0, components = 0; // q (0: no reduction) and g
    int64_t box_x = 0, box_y = 0;
    int first = 0, rows = 0;    // the box rows from the first to the last with a mask
    Device<LitSpan> spans;      // [rows] the mask segment [x, y) of each
    Device<int32_t> level;      // [g]
    Device<T> modes_x, modes_y; // [Bx][q], [By][q]
    Device<T> core;             // [L][q^2][q^2]
    Device<T> row_modes;        // [g][Bx][q] WallField.rows
    WallField<T> field() const { return {modes, box_x, box_y, modes_y.get(), row_modes.get()}; }
};

// Slab s's wall; without modes when it has no reduction.
template <class T> Wall<T> make_wall(const SlabTables& s);
// wall.row_modes from the fields in the box (before the convolution overwrites them), on a slab
// with a reduction. Asynchronous on `stream`.
template <class T>
void project_wall(const Wall<T>& wall, cudaStream_t stream, const Complex<T>* box);

#endif // ALKALICHI_CUDA_WALL_H
