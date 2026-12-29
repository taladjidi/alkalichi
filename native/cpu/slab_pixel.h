#ifndef ALKALICHI_CPU_SLAB_PIXEL_H
#define ALKALICHI_CPU_SLAB_PIXEL_H

#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "host_device.h"
#include "pool.h"
#include "slab_tables.h"
#include "small.h"

// The per-pixel arithmetic of the tier-2 plane slab, shared by the CPU passes (slab_operator.cpp),
// the CUDA kernels (native/cuda) and the Metal slab (native/metal): g x g products with
// column-major blocks, the drive, the warm start, the chi readout and the node lookup. Templated on
// the number of ground states G so that the products unroll at G = 8 and G = 5; G = 0 takes g at
// run time. The products and the drive also take the real type T (double on the CPU; float in the
// CUDA float32 solve). The overloads on Corners weight the four table nodes of a pixel of a slab of
// two intensity axes or of listed nodes, those on Weighted weight the terms of a slab of
// AK_DEFECT_WEIGHTS (backend.h); the one-axis functions are the one-beam path, kept apart so that
// its products stay bit for bit what they were (floating-point contraction follows the expression's
// form).

// Largest |(1 - tau S) M - 1|_F of an interpolated M at its cell's midpoint (poor_cell). GMRES
// steps with M exact above 0.3 equal those with M exact everywhere within 4 % on seven two-beam
// slabs, 0 to 7 % of the pixels exact; above 0.1, up to 21 % for no fewer steps.
constexpr double POOR_INVERSE = 0.3;
// Readouts one pass over the pixels takes at most on a slab of listed nodes (add_chi_terms): the
// complex readouts of a two-beam solve with its slopes.
constexpr int64_t READOUTS_PER_PASS = 8;

// Calls body(std::integral_constant<int, G>) with G = g for the unrolled sizes, else G = 0.
template <class Body> void with_ground(int64_t g, Body&& body) {
    switch (g) {
    case 4: // one beam on a reduced slab (ak_slab_reduction), Rb D1 and D2
        return body(std::integral_constant<int, 4>{});
    case 5:
        return body(std::integral_constant<int, 5>{});
    case 8:
        return body(std::integral_constant<int, 8>{});
    case 9: // two beams on a reduced slab
        return body(std::integral_constant<int, 9>{});
    default:
        return body(std::integral_constant<int, 0>{});
    }
}

// Calls body(std::integral_constant<int, N>) with N = n for the unrolled readout counts (chi of the
// two beams, with its slopes), else N = 0.
template <class Body> void with_readouts(int64_t n, Body&& body) {
    switch (n) {
    case 2:
        return body(std::integral_constant<int, 2>{});
    case READOUTS_PER_PASS:
        return body(std::integral_constant<int, READOUTS_PER_PASS>{});
    default:
        return body(std::integral_constant<int, 0>{});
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

// The four table nodes one window pixel takes and their weights (g x g blocks, or [V][g] readout or
// trace rows): X = sum_j weight[j] block[j][e]. The corners of its cell on a slab of two intensity
// axes (bilinear), the nodes of its list on a slab of listed nodes (backend.h AK_DEFECT_LISTED).
template <class T> struct Corners {
    const T* block[CORNERS];
    T weight[CORNERS];
};

// Node (i, k) of the grid [n_nodes][n_defect] at low, (i + 1, k) `along` entries on, (i, k + 1)
// `across` on: (1 - u)((1 - t) X[i][k] + t X[i+1][k]) + u((1 - t) X[i][k+1] + t X[i+1][k+1])
// (pumping.py interpolate_grid).
template <class T>
AK_HOST_DEVICE inline Corners<T> bilinear(const T* low, int64_t along, int64_t across, T t, T u) {
    const T t0 = T(1) - t, u0 = T(1) - u;
    return {{low, low + along, low + across, low + across + along},
            {u0 * t0, u0 * t, u * t0, u * t}};
}

// The nodes node[0 .. 4) at weights weight[0 .. 4) of a table of `size` entries per node.
template <class T>
AK_HOST_DEVICE inline Corners<T> listed(const T* table, int64_t size, const int32_t* node,
                                        const T* weight) {
    return {{table + node[0] * size, table + node[1] * size, table + node[2] * size,
             table + node[3] * size},
            {weight[0], weight[1], weight[2], weight[3]}};
}

// The same nodes at equal weights: the midpoint of a bilinear cell.
template <class T> AK_HOST_DEVICE inline Corners<T> midpoint(const Corners<T>& c) {
    constexpr T EQUAL = T(1) / T(CORNERS);
    return {{c.block[0], c.block[1], c.block[2], c.block[3]}, {EQUAL, EQUAL, EQUAL, EQUAL}};
}

// Entry e of the pixel's interpolated table.
template <class T> AK_HOST_DEVICE inline T interpolate(const Corners<T>& c, int64_t e) {
    return c.weight[0] * c.block[0][e] + c.weight[1] * c.block[1][e] + c.weight[2] * c.block[2][e] +
           c.weight[3] * c.block[3][e];
}

// out = A y, A the pixel's interpolated g x g block: the four node blocks weighted per column.
template <int G, class T>
AK_HOST_DEVICE inline void matvec_corners(int64_t g_, const Corners<T>& c, const T* y, T* out) {
    const int64_t g = width<G>(g_);
    const T *a0 = c.block[0], *a1 = c.block[1], *a2 = c.block[2], *a3 = c.block[3];
    const T w0 = c.weight[0], w1 = c.weight[1], w2 = c.weight[2], w3 = c.weight[3];
    for (int64_t i = 0; i < g; ++i) {
        out[i] = T(0);
    }
    for (int64_t j = 0; j < g; ++j) {
        const T y0 = w0 * y[j], y1 = w1 * y[j], y2 = w2 * y[j], y3 = w3 * y[j];
        for (int64_t i = 0; i < g; ++i) {
            const int64_t e = j * g + i;
            out[i] += a0[e] * y0 + a1[e] * y1 + a2[e] * y2 + a3[e] * y3;
        }
    }
}

// Where one window pixel's tables lie on the node grid [n_nodes][K] of a slab of AK_DEFECT_WEIGHTS
// (g x g blocks, or [V][g] readout or trace rows): entry e of term k of node i at low[k across +
// e], of node i + 1 at low[along + k across + e], their weights a_k at weight[2 k stride] and b_k
// at weight[(2 k + 1) stride]. The pixel takes sum_(k < n) a_k X[i][k] + b_k X[i+1][k]: n = K, or
// n_base for M (the bases).
template <class T> struct Weighted {
    const T* low;
    int64_t along, across, n;
    const T* weight;
    int64_t stride;
};
// Entry e of the pixel's weighted table; one term (n = 1) is the one-axis (1 - t) X_i + t X_(i+1)
// at a_0 = 1 - t, b_0 = t, to its rounding.
template <class T> AK_HOST_DEVICE inline T interpolate(const Weighted<T>& c, int64_t e) {
    T sum = T(0);
    for (int64_t k = 0; k < c.n; ++k) {
        const T* x = c.low + k * c.across + e;
        sum += c.weight[2 * k * c.stride] * x[0] + c.weight[(2 * k + 1) * c.stride] * x[c.along];
    }
    return sum;
}
// out = A y, A the pixel's weighted g x g block: per term, matvec_between's products at weights
// (a_k, b_k), so that one term is matvec_between at (1 - t, t).
template <int G, class T>
AK_HOST_DEVICE inline void matvec_terms(int64_t g_, const Weighted<T>& c, const T* y, T* out) {
    const int64_t g = width<G>(g_);
    for (int64_t i = 0; i < g; ++i) {
        out[i] = T(0);
    }
    for (int64_t k = 0; k < c.n; ++k) {
        const T* a0 = c.low + k * c.across;
        const T* a1 = a0 + c.along;
        const T w0 = c.weight[2 * k * c.stride], w1 = c.weight[(2 * k + 1) * c.stride];
        for (int64_t j = 0; j < g; ++j) {
            const T y0 = w0 * y[j], y1 = w1 * y[j];
            for (int64_t i = 0; i < g; ++i) {
                out[i] += a0[j * g + i] * y0 + a1[j * g + i] * y1;
            }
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

// d = (1 - t) D_i + t D_(i+1), d0 = D_i of a class's [n_nodes][g] drive table D_k = (S_k - S0)
// p_th (slab_tables.h drive_table): rounding relative to D, not to S0 p_th, which cancels where
// S ~ S0 (a weak beam); exactly 0 at the dark node.
template <class T> AK_HOST_DEVICE inline void drive(int64_t g, const T* d0, T t, T* d) {
    for (int64_t c = 0; c < g; ++c) {
        d[c] = (T(1) - t) * d0[c] + t * d0[g + c];
    }
}

// drive on two axes or terms: the D_k of the pixel's Corners or Weighted on the drive table (size
// g).
template <class Table, class T>
AK_HOST_DEVICE inline void drive(int64_t g, const Table& table, T* d) {
    for (int64_t c = 0; c < g; ++c) {
        d[c] = interpolate(table, c);
    }
}

// values = M^-1 values with M = (1 - t) M_i + t M_(i+1), a0 = M_i (LU with partial pivoting); a
// singular M gives 0, starting the pixel from y = 0.
template <int G, class T>
AK_HOST_DEVICE inline void unprecondition(int64_t g_, const T* a0, T t, T* values) {
    const int64_t g = width<G>(g_), gg = g * g;
    T a[G > 0 ? G * G : MAX_GROUND * MAX_GROUND]; // G > 0: no frame of MAX_GROUND^2 per GPU thread
    int pivots[G > 0 ? G : MAX_GROUND];
    for (int64_t e = 0; e < gg; ++e) {
        a[e] = (T(1) - t) * a0[e] + t * a0[gg + e];
    }
    if (small_getrf(static_cast<int>(g), a, pivots) != 0) {
        for (int64_t c = 0; c < g; ++c) {
            values[c] = T(0);
        }
    } else {
        small_getrs(static_cast<int>(g), 1, a, pivots, values);
    }
}

// unprecondition on two axes or terms: M the pixel's interpolated node inverses (Corners or
// Weighted).
template <int G, class Table, class T>
AK_HOST_DEVICE inline void unprecondition(int64_t g_, const Table& inverse, T* values) {
    const int64_t g = width<G>(g_), gg = g * g;
    T a[G > 0 ? G * G : MAX_GROUND * MAX_GROUND];
    int pivots[G > 0 ? G : MAX_GROUND];
    for (int64_t e = 0; e < gg; ++e) {
        a[e] = interpolate(inverse, e);
    }
    if (small_getrf(static_cast<int>(g), a, pivots) != 0) {
        for (int64_t c = 0; c < g; ++c) {
            values[c] = T(0);
        }
    } else {
        small_getrs(static_cast<int>(g), 1, a, pivots, values);
    }
}

// Whether |(1 - tau S) M - 1|_F exceeds POOR_INVERSE (or is NaN), with S and M the blocks
// `generator` and `inverse` of a cell's four nodes at equal weights.
template <int G>
AK_HOST_DEVICE inline bool poor_cell(int64_t g_, const Corners<double>& generator,
                                     const Corners<double>& inverse, double tau) {
    const int64_t g = width<G>(g_);
    const Corners<double> rate = midpoint(generator), m = midpoint(inverse);
    double column[G > 0 ? G : MAX_GROUND], pumped[G > 0 ? G : MAX_GROUND];
    double squares = 0.0;
    for (int64_t j = 0; j < g; ++j) {
        for (int64_t i = 0; i < g; ++i) {
            column[i] = interpolate(m, j * g + i);
        }
        matvec_corners<G>(g, rate, column, pumped);
        for (int64_t i = 0; i < g; ++i) {
            const double error = column[i] - tau * pumped[i] - (i == j ? 1.0 : 0.0);
            squares += error * error;
        }
    }
    return !(std::sqrt(squares) <= POOR_INVERSE);
}

// values = (1 - tau S) values, S the pixel's interpolated generator: M^-1 where M is the pixel's
// own inverse (slab_tables.h PixelInverses).
template <int G, class T>
AK_HOST_DEVICE inline void unprecondition_exact(int64_t g_, const Corners<T>& generator, T tau,
                                                T* values) {
    const int64_t g = width<G>(g_);
    T pumped[G > 0 ? G : MAX_GROUND];
    matvec_corners<G>(g, generator, values, pumped);
    for (int64_t c = 0; c < g; ++c) {
        values[c] -= tau * pumped[c];
    }
}

// values = (1 - tau S0) values: M0^-1 off the window.
template <class T>
AK_HOST_DEVICE inline void unprecondition_outside(int64_t g, const T* outside, T tau, T* values) {
    T pumped[MAX_GROUND];
    matvec<0>(g, outside, values, pumped);
    for (int64_t c = 0; c < g; ++c) {
        values[c] -= tau * pumped[c];
    }
}

// One class's term (re, im) of a pixel's chi (chi_pixel): (readout_v . F_v) / (trace_v . F_v).
struct ChiTerm {
    double re, im;
};

// Class v's term of chi_pixel, F_v = p_th + delta_v, the tables taken at node row i (readout [V][g]
// complex interleaved, trace [V][g]) and row i + 1 (n_v g entries on), interpolated at weight t.
// values points at the class's delta_v[0] (delta_v[c] at c pixels), or is null (delta = 0).
AK_HOST_DEVICE inline ChiTerm chi_term(int64_t g, int64_t n_v, int64_t v, int64_t pixels,
                                       const double* thermal, const double* readout,
                                       const double* trace, double t, const double* values) {
    const int64_t next = n_v * g;
    double num_re = 0.0, num_im = 0.0, den = 0.0;
    for (int64_t c = 0; c < g; ++c) {
        const int64_t e = v * g + c;
        const double f = thermal[c] + (values != nullptr ? values[c * pixels] : 0.0);
        num_re += ((1.0 - t) * readout[2 * e] + t * readout[2 * (next + e)]) * f;
        num_im += ((1.0 - t) * readout[2 * e + 1] + t * readout[2 * (next + e) + 1]) * f;
        den += ((1.0 - t) * trace[e] + t * trace[next + e]) * f;
    }
    return {num_re / den, num_im / den};
}

// chi_term on two axes or terms: the readout and trace rows interpolated at the pixel (Corners or
// Weighted of [V][g] rows, readout complex interleaved).
template <class Table>
AK_HOST_DEVICE inline ChiTerm chi_term(int64_t g, int64_t v, int64_t pixels, const double* thermal,
                                       const Table& readout, const Table& trace,
                                       const double* values) {
    double num_re = 0.0, num_im = 0.0, den = 0.0;
    for (int64_t c = 0; c < g; ++c) {
        const int64_t e = v * g + c;
        const double f = thermal[c] + (values != nullptr ? values[c * pixels] : 0.0);
        num_re += interpolate(readout, 2 * e) * f;
        num_im += interpolate(readout, 2 * e + 1) * f;
        den += interpolate(trace, e) * f;
    }
    return {num_re / den, num_im / den};
}

// chi_term of n <= READOUTS_PER_PASS readouts at once, added to sum[2 r], sum[2 r + 1]: F and the
// trace are formed once a pixel. readouts: the [V][g] rows of a pixel's four nodes, the n complex
// readouts of an entry side by side (slab_tables.h side_by_side).
template <int N>
AK_HOST_DEVICE inline void add_chi_terms(int64_t g, int64_t v, int64_t pixels,
                                         const double* thermal, const Corners<double>& readouts,
                                         int64_t n, const Corners<double>& trace,
                                         const double* values, double* sum) {
    const int64_t reals = 2 * width<N>(n);
    const double w0 = readouts.weight[0], w1 = readouts.weight[1];
    const double w2 = readouts.weight[2], w3 = readouts.weight[3];
    double num[N > 0 ? 2 * N : 2 * READOUTS_PER_PASS] = {}, den = 0.0;
    for (int64_t c = 0; c < g; ++c) {
        const int64_t e = v * g + c;
        const double f = thermal[c] + (values != nullptr ? values[c * pixels] : 0.0);
        const double *r0 = readouts.block[0] + e * reals, *r1 = readouts.block[1] + e * reals;
        const double *r2 = readouts.block[2] + e * reals, *r3 = readouts.block[3] + e * reals;
        for (int64_t k = 0; k < reals; ++k) {
            num[k] += (w0 * r0[k] + w1 * r1[k] + w2 * r2[k] + w3 * r3[k]) * f;
        }
        den += interpolate(trace, e) * f;
    }
    for (int64_t k = 0; k < reals; ++k) {
        sum[k] += num[k] / den;
    }
}

// Class v's values for chi_term from a pixel's deviation (delta[v][c] at (v g + c) pixels), or null
// off the mask.
AK_HOST_DEVICE inline const double* class_values(const double* deviation, int64_t g, int64_t v,
                                                 int64_t pixels) {
    return deviation != nullptr ? deviation + v * g * pixels : nullptr;
}

// A pixel's deviation in the columns of the readout tables (SlabTables n_table): `deviation` itself
// (delta[v][c] at (v g + c) stride), or on a reduced slab its copy in `row` ([V][g + 1], stride 1)
// with 0 in the last column. Null stays null.
struct ReadoutRow {
    const double* values;
    int64_t stride;
};

inline ReadoutRow readout_row(const SlabTables& s, const double* deviation, int64_t stride,
                              double* row) {
    if (s.reduced.n_levels == 0 || deviation == nullptr) {
        return {deviation, stride};
    }
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        for (int64_t c = 0; c < s.n_ground; ++c) {
            row[v * s.n_table + c] = deviation[(v * s.n_ground + c) * stride];
        }
        row[v * s.n_table + s.n_ground] = 0.0;
    }
    return {row, 1};
}

// chi (re, im) of one window pixel: sum_v chi_term in class order, from 0. deviation points at the
// pixel's packed index (delta[v][c] at (v g + c) pixels), or is null off the mask (delta = 0).
AK_HOST_DEVICE inline void chi_pixel(int64_t g, int64_t n_v, int64_t pixels, const double* thermal,
                                     const double* readout, const double* trace, double t,
                                     const double* deviation, double* chi) {
    double re = 0.0, im = 0.0;
    for (int64_t v = 0; v < n_v; ++v) {
        const ChiTerm term = chi_term(g, n_v, v, pixels, thermal, readout, trace, t,
                                      class_values(deviation, g, v, pixels));
        re += term.re;
        im += term.im;
    }
    chi[0] = re;
    chi[1] = im;
}

// chi_pixel on two axes or terms (chi_term's Corners or Weighted overload).
template <class Table>
AK_HOST_DEVICE inline void chi_pixel(int64_t g, int64_t n_v, int64_t pixels, const double* thermal,
                                     const Table& readout, const Table& trace,
                                     const double* deviation, double* chi) {
    double re = 0.0, im = 0.0;
    for (int64_t v = 0; v < n_v; ++v) {
        const ChiTerm term =
            chi_term(g, v, pixels, thermal, readout, trace, class_values(deviation, g, v, pixels));
        re += term.re;
        im += term.im;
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

// The four table nodes of pixel w and their weights from its `intensity` axes of `pixels` pixels:
// the corners of its cell on a slab of two intensity axes, in bilinear's order (node (i, k) at
// i n_defect + k), or the nodes of its list (backend.h AK_DEFECT_LISTED), where a node outside
// [0, n_nodes - 1] is read as 0. False if one was.
template <class T>
AK_HOST_DEVICE inline bool corner_nodes(const T* nodes, int64_t n_nodes, const T* defect_nodes,
                                        int64_t n_defect, bool is_listed, const double* intensity,
                                        int64_t pixels, int64_t w, int32_t* node, T* weight) {
    bool inside = true;
    if (is_listed) {
        for (int64_t j = 0; j < CORNERS; ++j) {
            const double k = intensity[j * pixels + w];
            const bool valid = k >= 0.0 && k <= static_cast<double>(n_nodes - 1);
            node[j] = valid ? static_cast<int32_t>(k) : 0;
            weight[j] = static_cast<T>(intensity[(CORNERS + j) * pixels + w]);
            inside = inside && valid;
        }
    } else {
        int32_t i = 0, k = 0;
        T t = T(0), u = T(0);
        node_lookup(nodes, n_nodes, static_cast<T>(intensity[w]), i, t);
        node_lookup(defect_nodes, n_defect, static_cast<T>(intensity[pixels + w]), k, u);
        const auto across = static_cast<int32_t>(n_defect);
        node[0] = i * across + k;
        node[1] = node[0] + across;
        node[2] = node[0] + 1;
        node[3] = node[1] + 1;
        const Corners<T> cell = bilinear(nodes, 0, 0, t, u); // its weights alone
        for (int64_t j = 0; j < CORNERS; ++j) {
            weight[j] = cell.weight[j];
        }
    }
    return inside;
}

// The drive strength sqrt(sum over velocities of sum_c d_c^2) of each window pixel w (rows of
// window_y), [window_x][window_y]; pixel(v, w, d) writes the g drive components d of class v at
// pixel w (native/cpu/slab_operator.cpp and native/metal/solve.cpp drive_strength). The window
// rows go to `threads` in chunks of `chunk`.
template <class DrivePixel>
std::vector<double> drive_strength_map(int64_t window_x, int64_t window_y, int64_t n_velocity,
                                       int64_t g, int32_t threads, int64_t chunk,
                                       DrivePixel&& pixel) {
    std::vector<double> strength(static_cast<std::size_t>(window_x * window_y));
    parallel_for(window_x, threads, chunk, [&](int64_t wx, int32_t) {
        double d[MAX_GROUND];
        for (int64_t w = wx * window_y; w < (wx + 1) * window_y; ++w) {
            double squares = 0.0;
            for (int64_t v = 0; v < n_velocity; ++v) {
                pixel(v, w, d);
                for (int64_t c = 0; c < g; ++c) {
                    squares += d[c] * d[c];
                }
            }
            strength[static_cast<std::size_t>(w)] = std::sqrt(squares);
        }
    });
    return strength;
}

#endif // ALKALICHI_CPU_SLAB_PIXEL_H
