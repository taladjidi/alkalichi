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
// then along y over the columns that had a tap. The CUDA kernels run the two passes in bands of
// fine rows (native/cuda/fine.cu).

// Points of the Lagrange stencil along one axis, and the first one's offset from floor(u / factor):
// quintic, 2.3 times smaller than cubic in max error on the 12 cm vortex plane at f = 2 and level
// with a prefiltered cubic B-spline elsewhere (docs/how-to/nonlocal-slab.md, "Read chi out on a
// finer grid").
constexpr int FINE_TAPS = 6;
constexpr int FINE_FIRST = -2;
// Readout tables of one GPU pass (Metal fine_chi, CUDA chi32_kernel), each a sum held per pixel:
// the two beams' lines.
constexpr int FINE_READOUTS = 2;
// Floats per row (re, im, den, 0) of the GPU readout tables (contrast_rows).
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

// The float32 rows of readout table `table` for the GPU libraries (Metal and CUDA), formed in
// float64 and rounded once. With N_kv = r_kv . p_th and D_kv = tr_kv . p_th at node k and class v,
// and q_v = N_0v / D_0v, chi of a pixel of nodes k at weights w_k (sum 1) and deviation delta is
// chi_ref + sum_v [w . (N - q D) + (w . (r - q tr)) . delta] / [w . D + (w . tr) . delta] with
// chi_ref = sum_v q_v, so that float32 rounds the contrast, not chi itself: a pixel at node 0
// with delta = 0 reads chi_ref exactly. entry[k n_t + v n_table + c] = (re, im of r - q tr, tr, 0),
// klass[k V + v] = (re, im of N - q D, D, 0), CLASS floats each. Node k runs over n_nodes n_defect,
// (i, k) of two intensity axes at i n_defect + k; node 0 must hold a table, the others may be 0 if
// no pixel reads them. Returns chi_ref.
inline std::complex<double> contrast_rows(const SlabTables& s, const ak_slab_fine& fine,
                                          int64_t table, float* entry, float* klass) {
    const int64_t g = s.n_table, n_v = s.n_velocity, classes = s.n_nodes * s.n_defect * n_v;
    const auto* readout =
        reinterpret_cast<const std::complex<double>*>(fine.readout) + table * classes * g;
    std::vector<std::complex<double>> q(static_cast<std::size_t>(n_v));
    std::complex<double> reference = 0.0;
    for (int64_t k = 0; k < classes; ++k) {
        std::complex<double> num = 0.0;
        double den = 0.0;
        for (int64_t c = 0; c < g; ++c) {
            num += readout[k * g + c] * fine.thermal[c];
            den += fine.trace[k * g + c] * fine.thermal[c];
        }
        std::complex<double>& ratio = q[static_cast<std::size_t>(k % n_v)];
        if (k < n_v) { // node 0
            ratio = num / den;
            reference += ratio;
        }
        const std::complex<double> contrast = k < n_v ? 0.0 : num - ratio * den;
        klass[CLASS * k] = static_cast<float>(contrast.real());
        klass[CLASS * k + 1] = static_cast<float>(contrast.imag());
        klass[CLASS * k + 2] = static_cast<float>(den);
        klass[CLASS * k + 3] = 0.0F;
        for (int64_t e = k * g; e < (k + 1) * g; ++e) {
            const std::complex<double> row = readout[e] - ratio * fine.trace[e];
            entry[CLASS * e] = static_cast<float>(row.real());
            entry[CLASS * e + 1] = static_cast<float>(row.imag());
            entry[CLASS * e + 2] = static_cast<float>(fine.trace[e]);
            entry[CLASS * e + 3] = 0.0F;
        }
    }
    return reference;
}

#endif // ALKALICHI_CPU_SLAB_FINE_H
