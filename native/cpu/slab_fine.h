#ifndef ALKALICHI_CPU_SLAB_FINE_H
#define ALKALICHI_CPU_SLAB_FINE_H

#include <complex>
#include <cstdint>
#include <vector>

#include "host_device.h"
#include "slab_tables.h"

// The per-pixel geometry of the fine readout (ak_slab_fine_chi in backend.h), shared by the CPU
// pass (slab_fine.cpp) and a CUDA kernel: fine pixel u of an axis lies at coarse window coordinate
// u / factor, between coarse pixels floor(u / factor) and the next; its deviation is the Lagrange
// interpolation of the coarse box points floor(u / factor) - 2 .. + 3 (wrapped modulo the box) that
// lie on the cell mask: quintic through 6, down to constant through 1, so that a pixel next to the
// wall extrapolates the cell's deviation instead of reading 0 off it.
// The two axes are separable: along x for each box column (the taps on the mask in that column),
// then along y over the columns that had a tap. A CUDA kernel takes one fine pixel per thread:
// fine_stencil on both axes, the x pass for its FINE_TAPS columns (fine_tap, lagrange_weights on
// the valid taps), the y pass, then chi_pixel (slab_pixel.h) at stride 1.

// Points of the Lagrange stencil along one axis, and the first one's offset from floor(u / factor):
// quintic, 2.3 times smaller than cubic in max error on the 12 cm vortex plane at f = 2 and level
// with a prefiltered cubic B-spline elsewhere (docs/how-to/nonlocal-slab.md, "Read chi out on a
// finer grid").
constexpr int FINE_TAPS = 6;
constexpr int FINE_FIRST = -2;
// Readout tables of one GPU pass on two intensity axes (Metal fine_chi_grid, CUDA
// chi32_grid_kernel), each a sum held per pixel: the two beams' lines.
constexpr int FINE_READOUTS = 2;
// Floats per class row (re, im, den, 0) of the GPU readout tables.
constexpr int64_t CLASS = 4;

// Box indices of the stencil of one fine pixel along one axis and its fraction t in [0, 1).
struct FineStencil {
    int64_t box[FINE_TAPS];
    double t;
};

// Weights at t of the Lagrange polynomial through the stencil points k + FINE_FIRST whose bit k is
// set in valid, 0 at the others: w_k = prod over valid r != k of (t - r - FINE_FIRST) / (k - r).
// At t = 0 with bit -FINE_FIRST set, 1 there and 0 elsewhere exactly; with valid = 0 all are 0.
AK_HOST_DEVICE inline void lagrange_weights(double t, unsigned valid, double* weight) {
    for (int k = 0; k < FINE_TAPS; ++k) {
        double w = 0.0;
        if ((valid >> k & 1U) != 0U) {
            w = 1.0;
            for (int r = 0; r < FINE_TAPS; ++r) {
                if (r != k && (valid >> r & 1U) != 0U) {
                    w *= (t - static_cast<double>(r + FINE_FIRST)) / static_cast<double>(k - r);
                }
            }
        }
        weight[k] = w;
    }
}

// i modulo n, in [0, n).
AK_HOST_DEVICE inline int64_t wrap_index(int64_t i, int64_t n) { return (i % n + n) % n; }

// The stencil of fine pixel `fine` of an axis with `factor` fine pixels per coarse pixel, the
// window at box index `offset` of a box of `box` pixels.
AK_HOST_DEVICE inline FineStencil fine_stencil(int64_t fine, int64_t factor, int64_t offset,
                                               int64_t box) {
    FineStencil s{};
    const int64_t coarse = fine / factor;
    s.t = static_cast<double>(fine % factor) / static_cast<double>(factor);
    for (int k = 0; k < FINE_TAPS; ++k) {
        s.box[k] = wrap_index(offset + coarse + k + FINE_FIRST, box);
    }
    return s;
}

// Packed index of box pixel (row span, column j), or -1 off the mask.
AK_HOST_DEVICE inline int64_t fine_tap(const RowSpan& span, int64_t j) {
    return j >= span.start && j < span.end ? span.packed + j - span.start : -1;
}

// The float64 sums behind the float32 readout tables of the GPU libraries (Metal and CUDA), each
// rounding them into its own layout: N0 = r_i . p_th and D0 = tr_i . p_th of readout table
// `table`, node i and class v at [i n_v + v], and chi_ref(i) = sum_v N0 / D0. Node i runs over
// n_nodes n_defect: node (i, k) of two intensity axes is i n_defect + k.
struct ClassSums {
    std::vector<std::complex<double>> num;       // [n_nodes][V] N0
    std::vector<double> den;                     // [n_nodes][V] D0
    std::vector<std::complex<double>> reference; // [n_nodes] chi_ref
};

inline ClassSums class_sums(const SlabTables& s, const ak_slab_fine& fine, int64_t table) {
    const int64_t g = s.n_ground, n_v = s.n_velocity, n = s.n_nodes * s.n_defect;
    const double* readout = fine.readout + AK_COMPLEX_PARTS * table * n * n_v * g;
    ClassSums sums{std::vector<std::complex<double>>(static_cast<std::size_t>(n * n_v)),
                   std::vector<double>(static_cast<std::size_t>(n * n_v)),
                   std::vector<std::complex<double>>(static_cast<std::size_t>(n))};
    for (int64_t k = 0; k < n * n_v; ++k) {
        std::complex<double> num = 0.0;
        double den = 0.0;
        for (int64_t c = 0; c < g; ++c) {
            const int64_t e = k * g + c;
            num += std::complex<double>(readout[AK_COMPLEX_PARTS * e],
                                        readout[AK_COMPLEX_PARTS * e + 1]) *
                   fine.thermal[c];
            den += fine.trace[e] * fine.thermal[c];
        }
        sums.num[static_cast<std::size_t>(k)] = num;
        sums.den[static_cast<std::size_t>(k)] = den;
        sums.reference[static_cast<std::size_t>(k / n_v)] += num / den;
    }
    return sums;
}

// row = (re, im, den, 0) of class row `to` of sums less row `from`, 0 when not inside the table.
inline void class_step(const ClassSums& sums, int64_t from, int64_t to, bool inside, float* row) {
    const auto f = static_cast<std::size_t>(from), t = static_cast<std::size_t>(to);
    const std::complex<double> step = inside ? sums.num[t] - sums.num[f] : 0.0;
    row[0] = static_cast<float>(step.real());
    row[1] = static_cast<float>(step.imag());
    row[2] = static_cast<float>(inside ? sums.den[t] - sums.den[f] : 0.0);
    row[3] = 0.0f;
}

// One readout table's float32 rows from its class sums, CLASS floats per node i and class v at
// CLASS (i n_v + v): klass (N0, D0), the steps to node i + 1 (step) and, on two axes, to (i, k + 1)
// (across) and (i + 1, k + 1) (diagonal), both null with one axis; offset[i] = chi_ref(i) -
// chi_ref(0) as (re, im).
inline void class_rows(const SlabTables& s, const ClassSums& sums, float* klass, float* step,
                       float* across, float* diagonal, float* offset) {
    const int64_t d = s.n_defect, n = s.n_nodes * d, n_v = s.n_velocity;
    for (int64_t node = 0; node < n; ++node) {
        const bool along = node / d + 1 < s.n_nodes, beside = node % d + 1 < d;
        for (int64_t v = 0; v < n_v; ++v) {
            const int64_t k = node * n_v + v;
            const auto at = static_cast<std::size_t>(k);
            float* row = klass + CLASS * k;
            row[0] = static_cast<float>(sums.num[at].real());
            row[1] = static_cast<float>(sums.num[at].imag());
            row[2] = static_cast<float>(sums.den[at]);
            row[3] = 0.0f;
            class_step(sums, k, k + d * n_v, along, step + CLASS * k);
            if (across != nullptr) {
                class_step(sums, k, k + n_v, beside, across + CLASS * k);
                class_step(sums, k, k + (d + 1) * n_v, along && beside, diagonal + CLASS * k);
            } // else: one axis, no steps across
        }
        const std::complex<double> change =
            sums.reference[static_cast<std::size_t>(node)] - sums.reference[0];
        offset[AK_COMPLEX_PARTS * node] = static_cast<float>(change.real());
        offset[AK_COMPLEX_PARTS * node + 1] = static_cast<float>(change.imag());
    }
}

#endif // ALKALICHI_CPU_SLAB_FINE_H
