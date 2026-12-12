#ifndef ALKALICHI_CPU_RADIAL_HOST_H
#define ALKALICHI_CPU_RADIAL_HOST_H

#include <cstdint>
#include <vector>

#include "hierarchical.h"
#include "slab_tables.h"

// The host side the GPU radial solves share (native/metal/radial.cpp, native/cuda/radial.cu):
// where each packed pixel sits on the HODLR rows and on the window, the float64 HODLR product on
// the pool, and the dwell time.

// Appends rows[p] = the box pixel (HODLR row) and windows[p] = the window pixel of each packed
// pixel p; false for a mask pixel off the window (the caller's AK_E_SHAPE).
bool pixel_maps(const SlabTables& s, std::vector<int32_t>& rows, std::vector<int32_t>& windows);
// out = G * in on [h.rows][width] fields (width even) by the CPU library's HODLR product, on
// `threads`: each task one send or receive task of one block of MAX_PRODUCT_WIDTH columns.
void hodlr_product(const Hierarchical& h, const double* in, int64_t width, double* out,
                   int32_t threads);
// tau = sum a I G * I / sum a I^2 over the packed pixels (a = weight at the box pixel, 1 for an
// empty weight), 0 for I = 0; intensity [Wx][Wy] on the host.
double hodlr_dwell_time(const Hierarchical& h, const std::vector<int32_t>& rows,
                        const std::vector<int32_t>& windows, const std::vector<double>& weight,
                        const double* intensity, int32_t threads);

#endif // ALKALICHI_CPU_RADIAL_HOST_H
