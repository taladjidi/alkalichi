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

// a z's real part + i b z's imaginary part, the two real components packed in z, at frequency k,
// for real and even multipliers a and b: from z(k) and w = conj z(-k), which takes the same at -k.
template <class C>
__device__ __forceinline__ void mix(C& z, C& w, decltype(C::x) a, decltype(C::x) b) {
    const decltype(C::x) same = (a + b) / 2, other = (a - b) / 2;
    const C u = z;
    z = {same * u.x + other * w.x, same * u.y + other * w.y};
    w = {same * w.x + other * u.x, same * w.y + other * u.y};
}

// What the columns' pass reads on a slab whose components have a multiplier each (backend.h
// ak_slab_reduction): it transforms the columns of ky and -ky together (mix).
template <class T> struct LitLevels {
    int pairs = 0;        // By / 2 + 1
    Device<int2> columns; // [pairs] the box columns of ky and of -ky
    Device<T> weight;     // [L][pairs][Bx] the multiplier of each level, digit-reversed along x
};

// The fused transforms of a box [Bx][By] in T, and what they read on the device.
template <class T> struct LitTransform {
    LitAxis row, column;             // along y, along x
    int first = 0, rows = 0;         // the box rows from the first to the last with a mask
    Device<LitSpan> spans;           // [rows] the mask segment [x, y) of each
    Device<Complex<T>> row_roots;    // [By] exp(-2 pi i k / By)
    Device<Complex<T>> column_roots; // [Bx]
    Device<T> weight; // the multiplier, blocks of columns [Bx][1 << column.shift], digit-reversed
    LitLevels<T> levels; // on a reduced slab
};

// The transforms of slab s's box with the multiplier full [Bx][By] (empty: convolve_levels only);
// none when a side is not a product of at most LIT_STAGES radices or a line (a pair of columns on a
// reduced slab) exceeds the shared memory of a block.
template <class T>
std::optional<LitTransform<T>> make_lit(const SlabTables& s, const std::vector<double>& full);
// box = m G * box on the mask, for the first `fields` fields: reads the mask's pixels only, and
// leaves the others undefined. Asynchronous on `stream`.
template <class T>
void convolve_lit(const LitTransform<T>& lit, cudaStream_t stream, int64_t fields, Complex<T>* box);
// convolve_lit on a reduced slab, field f's real and imaginary parts with the multipliers of levels
// packed[f] (device).
template <class T>
void convolve_levels(const LitTransform<T>& lit, cudaStream_t stream, int64_t fields,
                     const int2* packed, Complex<T>* box);

#endif // ALKALICHI_CUDA_LIT_FFT_H
