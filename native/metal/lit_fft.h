#ifndef ALKALICHI_METAL_LIT_FFT_H
#define ALKALICHI_METAL_LIT_FFT_H

#include <cstdint>
#include <memory>

#include "lit_plan.h"
#include "slab.h"

// The convolution of a plane slab's box by the pruned transforms of lit_fft.metal, for the boxes
// whose sides native/cpu/lit_plan.h plan_axis takes.

// lit_fft.metal compiled for one box size.
struct LitKernels {
    Owned<MTL::ComputePipelineState> rows_forward, columns, rows_back;
};

// The box rows from the first to the last with a mask (lit_fft.metal Lit), through setBytes.
struct LitRange {
    int32_t first, rows;
};

struct LitConvolution {
    LitAxis row, column; // the transforms along a box row (By points) and a column (Bx)
    LitRange range;
    std::shared_ptr<const LitKernels> kernels;
    Buffer spans;                   // [rows] LitSpan
    Buffer row_roots, column_roots; // [By], [Bx] float2 exp(-2 pi i k / n)
};

// The slab's pruned convolution, null where plan_axis refuses a side. Throws Failure (AK_E_PLAN,
// AK_E_MEMORY).
std::unique_ptr<LitConvolution> make_lit_convolution(const MetalSlab& s);
// The lane's box convolved with s.multiplier32, read and written on the mask alone.
void encode_lit_convolution(Batch& batch, const MetalSlab& s, int32_t lane);

#endif // ALKALICHI_METAL_LIT_FFT_H
