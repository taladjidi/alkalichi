#ifndef ALKALICHI_CUDA_LIT_FFT_H
#define ALKALICHI_CUDA_LIT_FFT_H

#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

#include "device.h"
#include "lit_plan.h"

// Convolution of a plane slab's zero-padded box, in place, in three passes that touch the mask's
// pixels and rows only: rows forward, columns forward x multiplier x back, rows back (lit_fft.cu).
// cuFFT's two transforms and the multiplier move the whole box about five times.

// The complex type of a box in real type T: double2 (cufftDoubleComplex) or float2 (cufftComplex).
template <class T> using Complex = std::conditional_t<std::is_same_v<T, float>, float2, double2>;

// The fused transforms of a box [Bx][By] in T, and what they read on the device.
template <class T> struct LitTransform {
    LitAxis row, column;             // along y, along x
    int first = 0, rows = 0;         // the box rows from the first to the last with a mask
    Device<LitSpan> spans;           // [rows] the mask segment [x, y) of each
    Device<Complex<T>> row_roots;    // [By] exp(-2 pi i k / By)
    Device<Complex<T>> column_roots; // [Bx]
    Device<T> weight; // the multiplier, blocks of columns [Bx][1 << column.shift], digit-reversed
};

// The transforms of slab s's box with the multiplier full [Bx][By]; none when a side is not a
// product of at most LIT_STAGES radices or a line exceeds the shared memory of a block.
template <class T>
std::optional<LitTransform<T>> make_lit(const SlabTables& s, const std::vector<double>& full);
// box = m G * box on the mask, for the first `fields` fields: reads the mask's pixels only, and
// leaves the others undefined. Asynchronous on `stream`.
template <class T>
void convolve_lit(const LitTransform<T>& lit, cudaStream_t stream, int64_t fields, Complex<T>* box);

#endif // ALKALICHI_CUDA_LIT_FFT_H
