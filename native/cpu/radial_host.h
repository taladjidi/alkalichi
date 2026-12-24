#ifndef ALKALICHI_CPU_RADIAL_HOST_H
#define ALKALICHI_CPU_RADIAL_HOST_H

#include <algorithm>
#include <cstdint>
#include <vector>

#include "hierarchical.h"
#include "slab_tables.h"

// The host side the GPU radial solves share (native/metal/radial.cpp, native/cuda/radial.cu):
// the device factors' layout and its shape check, the driven classes, where each packed pixel sits
// on the HODLR rows and on the window, the float64 HODLR product on the pool, and the dwell time.

// a rounded up to a multiple of b.
inline int64_t round_up(int64_t a, int64_t b) { return (a + b - 1) / b * b; }

// The device factors' layout (native/cuda/radial.cu pad_factors, native/metal/radial.cpp
// float_factors): each level's rank padded to k' = round_up(max(rank, 1), GEMM_ROWS), left_l
// [size][k'] and right_l [2^(l+1)][k'][half] after the diagonal [size][leaf], offsets in entries
// from the start of the factors; sent_at the offset of each level's block of the sent products
// [2^(l+1)][k'][ncol] and `sent` their total entries.
struct FactorLayout {
    std::vector<int64_t> ranks, left_at, right_at, sent_at;
    int64_t entries = 0, sent = 0;
};
FactorLayout layout_factors(const Hierarchical& h, int64_t size, int64_t ncol);

// The diagonal, left and right factors of h at layout's offsets in `out`, the padding left as it
// is.
template <class T>
void copy_factors(const Hierarchical& h, const FactorLayout& layout, int64_t size, T* out) {
    std::copy(h.factors.begin(), h.factors.begin() + size * h.leaf, out);
    for (int64_t l = 0; l < h.levels; ++l) {
        const auto level = static_cast<std::size_t>(l);
        const int64_t k = h.ranks[level], kp = layout.ranks[level];
        const int64_t half = h.leaf << (h.levels - l - 1);
        const double* left = h.factors.data() + h.left_at[level];
        const double* right = h.factors.data() + h.right_at[level];
        for (int64_t a = 0; a < size; ++a) {
            std::copy(left + a * k, left + (a + 1) * k, out + layout.left_at[level] + a * kp);
        }
        for (int64_t b = 0; b < (int64_t{2} << l); ++b) {
            for (int64_t i = 0; i < k; ++i) {
                const double* row = right + (b * k + i) * half;
                std::copy(row, row + half, out + layout.right_at[level] + (b * kp + i) * half);
            }
        }
    }
}

// The host members of a GPU radial solve (both `Radial`).
struct RadialHost {
    Hierarchical h;               // float64, for tau
    std::vector<double> weight;   // [Bx][By] tau's area weight; empty: 1
    std::vector<int32_t> rows;    // [P] box pixel (HODLR row) of each packed pixel
    std::vector<int32_t> windows; // [P] window pixel of each packed pixel
    int64_t block = 0, size = 0, ncol = 0;
};

// Sets r from the medium: the pixel maps, the float64 HODLR matrix, the shape check and the
// field's size. AK_E_SHAPE, or copy_hierarchical's status.
ak_status read_radial(const SlabTables& s, const ak_slab_medium& m, RadialHost& r);

// Whether the hierarchical matrix and the mask fit the device: leaf a multiple of GEMM_ROWS, the
// coarse block in 0 .. pixels and g block <= RADIAL_BLOCK, and its last pixel's row inside the
// leaf (the caller's AK_E_SHAPE).
bool radial_shape_ok(const Hierarchical& h, const std::vector<int32_t>& rows, int64_t block,
                     int64_t pixels, int64_t n_ground);

// The classes with a drive (reference not 0), in order; a NaN reference counts, so that its class's
// residual is NaN and the solve is refused; I is the device's class index type.
template <class I> std::vector<I> driven_classes(const std::vector<double>& reference) {
    std::vector<I> classes;
    for (std::size_t v = 0; v < reference.size(); ++v) {
        if (reference[v] != 0.0) {
            classes.push_back(static_cast<I>(v));
        }
    }
    return classes;
}

// The classes at the indices `failed` of `classes`, in order.
template <class I>
std::vector<I> classes_at(const std::vector<I>& classes, const std::vector<int64_t>& failed) {
    std::vector<I> next;
    for (const int64_t k : failed) {
        next.push_back(classes[static_cast<std::size_t>(k)]);
    }
    return next;
}

// Sets rows[p] = the box pixel (HODLR row, box_indices) and appends windows[p] = the window pixel
// of each packed pixel p; false for a mask pixel off the window (the caller's AK_E_SHAPE).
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
