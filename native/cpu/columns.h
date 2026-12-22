#ifndef ALKALICHI_CPU_COLUMNS_H
#define ALKALICHI_CPU_COLUMNS_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include "fft.h"

// The columns' pass of the plane slab's box convolution: each column's forward transform, the real
// multiplier and the transform back, in one go over a band of BAND_WIDTH neighbouring columns.
// Decimation in frequency forward and in time back leave the frequencies in digit-reversed order,
// the order of the multiplier (band_weight), so nothing is reordered; the rows off the mask are
// neither read nor written.

// Columns per band, two AVX2 or four NEON vectors; 4 and 16 measured within noise or slower.
constexpr int BAND_WIDTH = 8;

constexpr int64_t POINT = 2 * BAND_WIDTH; // doubles of one point of a band: real parts, imaginary

// One stage: butterflies of `radix` points, `apart` points from one input to the next.
struct ColumnStage {
    int radix = 0;
    int64_t apart = 0;
    // [apart][radix - 1][2] twiddles exp(-2 pi i p k / (apart radix)), p from 1; none in the last
    std::vector<double> roots;
};

// The transforms along a column of n points of which only the first `lit` hold inputs and outputs.
struct ColumnPlan {
    int64_t n = 0, lit = 0;
    std::vector<ColumnStage> stages; // at least two, first stage forward first
    bool all_inputs = false; // the first stage's butterflies have lit inputs past their first half
    FftPlan rest_forward, rest_back; // of the last stage when its radix has no butterfly, else null
    bool ok = true;                  // false if FFTW could not plan them
};

// The kernels of one radix on one instruction set, on a band [n][POINT] (columns_kernels.h).
struct RadixKernels {
    // First stage from and to the lit rows of field, [n][stride] interleaved complex:
    // [ColumnPlan all_inputs].
    void (*enter[2])(const ColumnPlan&, const double* field, int64_t stride, double* band);
    void (*leave[2])(const ColumnPlan&, const double* band, double* field, int64_t stride);
    // A stage between the first and the last, on one block of radix * apart points.
    void (*forward)(const ColumnStage&, double* block);
    void (*back)(const ColumnStage&, double* block);
    // The last stage of `count` consecutive blocks, the multiplier and the first stage back.
    void (*middle)(int64_t count, double* band, const double* weight);
};
using ColumnKernels = const RadixKernels& (*)(int radix);

// Defined in columns.cpp (baseline ISA) and columns_avx2.cpp (x86_64 only, avx2 and fma).
namespace ak_base {
const RadixKernels& column_kernels(int radix);
} // namespace ak_base
namespace ak_avx2 {
const RadixKernels& column_kernels(int radix);
} // namespace ak_avx2

// AVX2 when avx2_selected() (isa.h), else the baseline.
ColumnKernels select_column_kernels();

// Any n >= 1: the radices of lit_plan.h, then FFTW for the factor they do not reach (the primes
// above 5: a wall-less box is its window, of any size). Throws std::bad_alloc.
ColumnPlan plan_columns(int64_t n, int64_t lit);
// Complex numbers of one thread's scratch.
std::size_t column_scratch(const ColumnPlan& plan);
// Columns with padding: half rounded up to whole bands.
inline int64_t padded_columns(int64_t half) {
    return (half + BAND_WIDTH - 1) / BAND_WIDTH * BAND_WIDTH;
}
// The multiplier [n][half] as convolve_band reads it: bands [n][BAND_WIDTH], rows digit-reversed, 0
// in the padding.
std::vector<double> band_weight(const ColumnPlan& plan, const std::vector<double>& multiplier,
                                int64_t half);
// Convolves in place the BAND_WIDTH columns of the lit rows at field, rows `stride` apart. The
// convolution is periodic, so row 0 may be any row of the box. weight: the band's part of
// band_weight; scratch: column_scratch.
void convolve_band(const ColumnPlan& plan, ColumnKernels kernels, const double* weight,
                   fftw_complex* field, int64_t stride, fftw_complex* scratch);

#endif // ALKALICHI_CPU_COLUMNS_H
