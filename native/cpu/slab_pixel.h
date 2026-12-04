#ifndef ALKALICHI_CPU_SLAB_PIXEL_H
#define ALKALICHI_CPU_SLAB_PIXEL_H

#include <cmath>
#include <cstdint>
#include <type_traits>

#include "host_device.h"
#include "slab_tables.h"
#include "small.h"

// The per-pixel arithmetic of the tier-2 plane slab, shared by the CPU passes (slab_operator.cpp)
// and the CUDA kernels (native/cuda): g x g products with column-major blocks, the drive, the warm
// start, the chi readout and the node lookup. Templated on the number of ground states G so that
// the products unroll at G = 8 and G = 5; G = 0 takes g at run time. The products and the drive
// also take the real type T (double on the CPU; float in the CUDA float32 solve).

// Calls body(std::integral_constant<int, G>) with G = g for the unrolled sizes, else G = 0.
template <class Body> void with_ground(int64_t g, Body&& body) {
    if (g == 8) {
        body(std::integral_constant<int, 8>{});
    } else if (g == 5) {
        body(std::integral_constant<int, 5>{});
    } else {
        body(std::integral_constant<int, 0>{});
    }
}

template <int G> AK_HOST_DEVICE inline int64_t width(int64_t g) { return G > 0 ? G : g; }

// out = A y, A a column-major g x g block.
template <int G, class T>
AK_HOST_DEVICE inline void matvec(int64_t g_, const T* a, const T* y, T* out) {
    const int64_t g = width<G>(g_);
    for (int64_t i = 0; i < g; ++i) {
        out[i] = a[i] * y[0];
    }
    for (int64_t j = 1; j < g; ++j) {
        for (int64_t i = 0; i < g; ++i) {
            out[i] += a[j * g + i] * y[j];
        }
    }
}

// out = ((1 - t) A0 + t A1) y, A0 and A1 consecutive column-major blocks.
template <int G, class T>
AK_HOST_DEVICE inline void matvec_between(int64_t g_, const T* a0, T t, const T* y, T* out) {
    const int64_t g = width<G>(g_);
    const T* a1 = a0 + g * g;
    for (int64_t i = 0; i < g; ++i) {
        out[i] = T(0);
    }
    for (int64_t j = 0; j < g; ++j) {
        const T y0 = (T(1) - t) * y[j], y1 = t * y[j];
        for (int64_t i = 0; i < g; ++i) {
            out[i] += a0[j * g + i] * y0 + a1[j * g + i] * y1;
        }
    }
}

// d = ((1 - t) S_i + t S_(i+1) - S0) p_th, a0 = S_i: exactly 0 where S = S0.
template <class T>
AK_HOST_DEVICE inline void drive(int64_t g, const T* a0, T t, const T* outside, const T* thermal,
                                 T* d) {
    const int64_t gg = g * g;
    const T* a1 = a0 + gg;
    for (int64_t c = 0; c < g; ++c) {
        d[c] = T(0);
    }
    for (int64_t h = 0; h < g; ++h) {
        for (int64_t c = 0; c < g; ++c) {
            const int64_t e = h * g + c;
            d[c] += ((T(1) - t) * a0[e] + t * a1[e] - outside[e]) * thermal[h];
        }
    }
}

// values = M^-1 values with M = (1 - t) M_i + t M_(i+1), a0 = M_i (LU with partial pivoting); a
// singular M gives 0, starting the pixel from y = 0.
template <int G>
AK_HOST_DEVICE inline void unprecondition(int64_t g_, const double* a0, double t, double* values) {
    const int64_t g = width<G>(g_), gg = g * g;
    double a[G > 0 ? G * G : MAX_GROUND * MAX_GROUND]; // G > 0: no 8 KiB frame per GPU thread
    int pivots[G > 0 ? G : MAX_GROUND];
    for (int64_t e = 0; e < gg; ++e) {
        a[e] = (1.0 - t) * a0[e] + t * a0[gg + e];
    }
    if (small_getrf(static_cast<int>(g), a, pivots) != 0) {
        for (int64_t c = 0; c < g; ++c) {
            values[c] = 0.0;
        }
    } else {
        small_getrs(static_cast<int>(g), 1, a, pivots, values);
    }
}

// values = (1 - tau S0) values: M0^-1 off the window.
AK_HOST_DEVICE inline void unprecondition_outside(int64_t g, const double* outside, double tau,
                                                  double* values) {
    double pumped[MAX_GROUND];
    matvec<0>(g, outside, values, pumped);
    for (int64_t c = 0; c < g; ++c) {
        values[c] -= tau * pumped[c];
    }
}

// chi (re, im) of one window pixel: sum_v (readout_v . F_v) / (trace_v . F_v), F = p_th + delta,
// the tables taken at node row i (readout [V][g] complex interleaved, trace [V][g]) and row i + 1,
// interpolated at weight t. deviation points at the pixel's packed index (delta[v][c] at
// (v g + c) pixels), or is null off the mask (delta = 0).
AK_HOST_DEVICE inline void chi_pixel(int64_t g, int64_t n_v, int64_t pixels, const double* thermal,
                                     const double* readout, const double* trace, double t,
                                     const double* deviation, double* chi) {
    const int64_t next = n_v * g;
    double re = 0.0, im = 0.0;
    for (int64_t v = 0; v < n_v; ++v) {
        double num_re = 0.0, num_im = 0.0, den = 0.0;
        for (int64_t c = 0; c < g; ++c) {
            const int64_t e = v * g + c;
            const double f = thermal[c] + (deviation != nullptr ? deviation[e * pixels] : 0.0);
            num_re += ((1.0 - t) * readout[2 * e] + t * readout[2 * (next + e)]) * f;
            num_im += ((1.0 - t) * readout[2 * e + 1] + t * readout[2 * (next + e) + 1]) * f;
            den += ((1.0 - t) * trace[e] + t * trace[next + e]) * f;
        }
        re += num_re / den;
        im += num_im / den;
    }
    chi[0] = re;
    chi[1] = im;
}

// pumping.py interpolation_weights at one intensity (W/m^2) on the nodes 0 = I_0 < ... < I_(n-1):
// c = intensity clamped to [0, I_(n-1)] (NaN stays NaN), index = the number of I_1 .. I_(n-2) at
// most c (n - 2 for NaN), weight = c / I_1 on the first interval, else log(c / I_i) / log(I_(i+1) /
// I_i): equal to the JAX weights to rounding (the logarithms are libm's or CUDA's, not XLA's).
// T: double, or float in the CUDA float32 fine readout (native/cuda/fine.cu).
template <class T>
AK_HOST_DEVICE inline void node_lookup(const T* nodes, int64_t n_nodes, T intensity, int32_t& index,
                                       T& weight) {
    const T positive = intensity < T(0) ? T(0) : intensity;
    const T c = positive > nodes[n_nodes - 1] ? nodes[n_nodes - 1] : positive;
    int64_t low = 1, high = n_nodes - 1; // the first of I_1 .. I_(n-2) above c, else n - 1
    while (low < high) {
        const int64_t middle = (low + high) / 2;
        if (c < nodes[middle]) {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    const int64_t i = low - 1;
    index = static_cast<int32_t>(i);
    weight = i == 0 ? c / nodes[1] : log(c / nodes[i]) / log(nodes[i + 1] / nodes[i]);
}

#endif // ALKALICHI_CPU_SLAB_PIXEL_H
