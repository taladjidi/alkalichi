// Pixel kernels of the CUDA tier-2 slab (slab.h): one thread per mask pixel (the operator's passes,
// the true residual, the dwell time, the warm start) or per window pixel (the chi readout), with
// the per-pixel arithmetic shared with the CPU library (native/cpu/slab_pixel.h). The operator's
// kernels are templated on the real type T of their arithmetic: double, or float for the float32
// solve (tables, multiplier and box in float32, no reduced-precision matrix unit: plain FMA).
#include <cmath>
#include <vector>

#include "slab.h"
#include "slab_pixel.h"
#include "slab_tables.h"
#include "sweeps.h"

namespace {

// Packed-vector stack of one thread: G components, or MAX_GROUND for a run-time g.
template <int G> constexpr int stack_size() { return G > 0 ? G : MAX_GROUND; }

__device__ int64_t thread_index() { return int64_t{blockIdx.x} * blockDim.x + threadIdx.x; }

// Window index of box pixel i, -1 off the window.
__device__ int64_t window_of(const Geometry& geo, int64_t i) {
    const auto pixel = static_cast<uint32_t>(i), side = static_cast<uint32_t>(geo.box_y);
    const uint32_t x = pixel / side; // 32-bit: a box pixel index is an int32_t (Geometry.box_of)
    const int64_t wx = x - geo.offset_x, wy = pixel - x * side - geo.offset_y;
    const bool inside = wx >= 0 && wx < geo.window_x && wy >= 0 && wy < geo.window_y;
    return inside ? wx * geo.window_y + wy : -1;
}

// Writes the g values of box pixel i into the fields, in pairs; an odd g pads with 0.
template <class T>
__device__ void store_pairs(const Geometry& geo, const T* values, int64_t i, Complex<T>* box) {
    for (int64_t f = 0; f < geo.fields; ++f) {
        const T im =
            AK_COMPLEX_PARTS * f + 1 < geo.n_ground ? values[AK_COMPLEX_PARTS * f + 1] : T(0);
        box[f * geo.plane + i] = {values[AK_COMPLEX_PARTS * f], im};
    }
}

// Component c of box pixel i: the real or the imaginary part of its field.
template <class T>
__device__ T component(const Geometry& geo, const Complex<T>* box, int64_t c, int64_t i) {
    const Complex<T> z = box[c / AK_COMPLEX_PARTS * geo.plane + i];
    return c % AK_COMPLEX_PARTS == 0 ? z.x : z.y;
}

// Window pixel w's four table nodes on a slab of two axes, each node `size` entries of `table`
// (as native/cpu/slab_operator.cpp corners).
template <class T>
__device__ Corners<T> corners(const Geometry& geo, const T* table, int64_t size, int64_t w) {
    return {table + geo.node_index[w] * size, geo.n_defect * size, size,
            static_cast<T>(geo.node_weight[w]), static_cast<T>(geo.defect_weight[w])};
}

// Window pixel w's first n terms on a slab of AK_DEFECT_WEIGHTS, each node and term `size` entries
// of `table` (as native/cpu/slab_operator.cpp pixel_terms).
template <class T>
__device__ Weighted<T> pixel_terms(const Geometry& geo, const T* table, int64_t size, int64_t n,
                                   int64_t w) {
    return weighted(geo.terms, table + geo.node_index[w] * size, size, n, w);
}

// out = X in at window index w (-1 off the window): X the pixel's interpolation of the g x g blocks
// of `table` (its first n terms with AK_DEFECT_WEIGHTS), or the block `outside`.
template <int G, class T>
__device__ void block_pixel(const Geometry& geo, const T* table, const T* outside, int64_t n,
                            int64_t g, int64_t w, const T* in, T* out) {
    if (w >= 0 && geo.terms.n_base > 0) {
        matvec_terms<G>(g, pixel_terms(geo, table, g * g, n, w), in, out);
    } else if (w >= 0 && geo.n_defect > 1) {
        matvec_bilinear<G>(g, corners(geo, table, g * g, w), in, out);
    } else if (w >= 0) {
        matvec_between<G>(g, table + geo.node_index[w] * g * g, static_cast<T>(geo.node_weight[w]),
                          in, out);
    } else {
        matvec<G>(g, outside, in, out);
    }
}

// xv = M yv at window index w: interpolated M (its bases with term weights), or M0.
template <int G, class T>
__device__ void precondition_pixel(const Geometry& geo, const ClassArrays<T>& k, int64_t g,
                                   int64_t w, const T* yv, T* xv) {
    block_pixel<G>(geo, k.inverse, k.inverse_outside, geo.terms.n_base, g, w, yv, xv);
}

// pv = (gamma_c + S) xv at window index w: interpolated S, or S0.
template <int G, class T>
__device__ void pump_pixel(const Geometry& geo, const ClassArrays<T>& k, int64_t g, int64_t w,
                           const T* xv, T* pv) {
    block_pixel<G>(geo, k.generator, k.outside, geo.n_defect, g, w, xv, pv);
    for (int64_t c = 0; c < g; ++c) {
        pv[c] += static_cast<T>(geo.rate) * xv[c];
    }
}

// Pass 1 of A M (scale y): x = M (scale y) stored, (gamma_c + S) x into the box.
template <int G, class T>
__global__ void pump_kernel(Geometry geo, ClassArrays<T> k, const T* y, T scale, T* stored,
                            Complex<T>* box) {
    const int64_t p = thread_index();
    if (p >= geo.pixels) {
        return;
    }
    const int64_t i = geo.box_of[p], g = width<G>(geo.n_ground), w = window_of(geo, i);
    T yv[stack_size<G>()], xv[stack_size<G>()], pv[stack_size<G>()];
    for (int64_t c = 0; c < g; ++c) {
        yv[c] = scale * y[c * geo.pixels + p];
    }
    precondition_pixel<G>(geo, k, g, w, yv, xv);
    pump_pixel<G>(geo, k, g, w, xv, pv);
    for (int64_t c = 0; c < g; ++c) {
        stored[c * geo.pixels + p] = xv[c];
    }
    store_pairs(geo, pv, i, box);
}

// delta = M y (or delta += M y with accumulate) at each mask pixel, in float64 from y in Y.
template <int G, class Y>
__global__ void precondition_kernel(Geometry geo, ClassArrays<double> k, const Y* y, double scale,
                                    double* delta, bool accumulate) {
    const int64_t p = thread_index();
    if (p >= geo.pixels) {
        return;
    }
    const int64_t g = width<G>(geo.n_ground);
    double yv[stack_size<G>()], xv[stack_size<G>()];
    for (int64_t c = 0; c < g; ++c) {
        yv[c] = y[c * geo.pixels + p];
    }
    precondition_pixel<G>(geo, k, g, window_of(geo, geo.box_of[p]), yv, xv);
    for (int64_t c = 0; c < g; ++c) {
        const int64_t e = c * geo.pixels + p;
        delta[e] = accumulate ? delta[e] + scale * xv[c] : scale * xv[c];
    }
}

// Component c of the convolution at box pixel i, with the wall's part.
template <class T>
__device__ T convolved(const Geometry& geo, const Complex<T>* box, const WallField<T>& wall,
                       int64_t c, int64_t i) {
    const T value = component<T>(geo, box, c, i);
    if (wall.modes == 0) {
        return value;
    }
    const auto pixel = static_cast<uint32_t>(i), side = static_cast<uint32_t>(geo.box_y);
    return value + wall_at(wall, c, pixel / side, pixel % side);
}

// Pass 3: out = stored - conv (A M y).
template <class T>
__global__ void drain_kernel(Geometry geo, const T* stored, const Complex<T>* box,
                             WallField<T> wall, T* out) {
    const int64_t p = thread_index();
    if (p >= geo.pixels) {
        return;
    }
    for (int64_t c = 0; c < geo.n_ground; ++c) {
        const int64_t e = c * geo.pixels + p;
        out[e] = stored[e] - convolved(geo, box, wall, c, geo.box_of[p]);
    }
}

// box *= the multiplier, every field (cuFFT).
template <class T> __global__ void multiply_kernel(Geometry geo, const T* weight, Complex<T>* box) {
    const int64_t i = thread_index();
    if (i >= geo.plane) {
        return;
    }
    const T m = weight[i];
    for (int64_t f = 0; f < geo.fields; ++f) {
        Complex<T> z = box[f * geo.plane + i];
        z.x *= m;
        z.y *= m;
        box[f * geo.plane + i] = z;
    }
}

// multiply_kernel on a reduced slab, field f's real and imaginary parts with the multipliers of
// levels packed[f]: thread i takes frequency k, ky < half, and -k (mix). weight [L][Bx][half].
template <class T>
__global__ void multiply_levels_kernel(Geometry geo, const int2* packed, const T* weight,
                                       Complex<T>* box) {
    const int64_t half = geo.box_y / 2 + 1, box_x = geo.plane / geo.box_y, i = thread_index();
    const int64_t x = i / half, y = i % half;
    const int64_t at = x * geo.box_y + y;
    const int64_t mirror = (box_x - x) % box_x * geo.box_y + (geo.box_y - y) % geo.box_y;
    // ky = -ky: both k and -k are among the threads
    if (x >= box_x || ((geo.box_y - y) % geo.box_y == y && mirror < at)) {
        return;
    }
    for (int64_t f = 0; f < geo.fields; ++f) {
        Complex<T>* field = box + f * geo.plane;
        const int2 level = packed[f];
        Complex<T> z = field[at], w = {field[mirror].x, -field[mirror].y};
        mix(z, w, weight[level.x * box_x * half + i], weight[level.y * box_x * half + i]);
        field[mirror] = {w.x, -w.y};
        field[at] = z;
    }
}

// The drive at window index w, (1 - t) D_i + t D_(i+1) from a class's table D_k = (S_k - S0) p_th
// (drive_table; bilinear in the four nodes with two axes; slab_pixel.h drive); 0 off the window or
// for a null table. Returns |drive|^2 in float64.
template <class T>
__device__ double drive_pixel(const Geometry& geo, const T* table, int64_t g, int64_t w,
                              T* values) {
    if (w >= 0 && table != nullptr && geo.terms.n_base > 0) {
        drive(g, pixel_terms(geo, table, g, geo.n_defect, w), values);
    } else if (w >= 0 && table != nullptr && geo.n_defect > 1) {
        drive(g, corners(geo, table, g, w), values);
    } else if (w >= 0 && table != nullptr) {
        drive(g, table + geo.node_index[w] * g, static_cast<T>(geo.node_weight[w]), values);
    } else {
        for (int64_t c = 0; c < g; ++c) {
            values[c] = T(0);
        }
    }
    double square = 0.0;
    for (int64_t c = 0; c < g; ++c) {
        square += static_cast<double>(values[c]) * values[c];
    }
    return square;
}

// partial[block][v] = the block's |drive|^2 of class v = blockIdx.y (grid (pixel blocks, V)) from
// the float64 drive tables, `rows` entries a class. Every thread reaches block_sums.
template <int G>
__global__ void drive_norms_kernel(Geometry geo, const double* tables, int64_t rows,
                                   double* partial, int64_t slots) {
    const int64_t p = thread_index(), v = blockIdx.y;
    double sums[1] = {0.0};
    if (p < geo.pixels) {
        double values[stack_size<G>()];
        sums[0] = drive_pixel(geo, tables + v * rows, width<G>(geo.n_ground),
                              window_of(geo, geo.box_of[p]), values);
    }
    block_sums(sums);
    if (threadIdx.x == 0) {
        partial[int64_t{blockIdx.x} * slots + v] = sums[0];
    }
}

// Pass 1 of a true residual (native/cpu/slab_operator.h ResidualRows): the drive on the window
// (drive_pixel) plus (gamma_c + S) x into the box, x = M y stored, or x = y with direct, or none
// for a null y; partial[block][RESIDUAL_DRIVE] = the block's |drive|^2 in float64. Every thread
// reaches block_sums.
template <int G, class T>
__global__ void fill_kernel(Geometry geo, ClassArrays<T> k, const T* table, const T* y, bool direct,
                            T* stored, Complex<T>* box, double* partial, int64_t slots) {
    const int64_t p = thread_index();
    double sums[1] = {0.0};
    if (p < geo.pixels) {
        const int64_t i = geo.box_of[p], g = width<G>(geo.n_ground), w = window_of(geo, i);
        T values[stack_size<G>()];
        sums[0] = drive_pixel(geo, table, g, w, values);
        if (y != nullptr) {
            T yv[stack_size<G>()], xv[stack_size<G>()], pv[stack_size<G>()];
            for (int64_t c = 0; c < g; ++c) {
                yv[c] = y[c * geo.pixels + p];
            }
            if (direct) {
                for (int64_t c = 0; c < g; ++c) {
                    xv[c] = yv[c];
                }
            } else {
                precondition_pixel<G>(geo, k, g, w, yv, xv);
                for (int64_t c = 0; c < g; ++c) {
                    stored[c * geo.pixels + p] = xv[c];
                }
            }
            pump_pixel<G>(geo, k, g, w, xv, pv);
            for (int64_t c = 0; c < g; ++c) {
                values[c] += pv[c];
            }
        }
        store_pairs(geo, values, i, box);
    }
    block_sums(sums);
    if (threadIdx.x == 0) {
        partial[int64_t{blockIdx.x} * slots + RESIDUAL_DRIVE] = sums[0];
    }
}

// Pass 3 of a true residual: r = conv - x + rhs (x: stored, or none for a null
// stored; rhs: none for null), computed in T, negated with `negate` (exactly) and written in O;
// partial[block][RESIDUAL_NORM] = the block's |r|^2 in float64 of the values before their rounding
// to O.
template <class T, class O>
__global__ void residual_kernel(Geometry geo, const T* stored, const O* rhs, const Complex<T>* box,
                                WallField<T> wall, bool negate, double unit, O* r, double* partial,
                                int64_t slots) {
    const int64_t p = thread_index();
    double sums[1] = {0.0};
    if (p < geo.pixels) {
        const int64_t i = geo.box_of[p];
        for (int64_t c = 0; c < geo.n_ground; ++c) {
            const int64_t e = c * geo.pixels + p;
            T value = convolved(geo, box, wall, c, i);
            value -= stored != nullptr ? stored[e] : T(0);
            value += rhs != nullptr ? static_cast<T>(rhs[e]) : T(0);
            r[e] = static_cast<O>(static_cast<double>(negate ? -value : value) / unit);
            sums[0] += static_cast<double>(value) * value;
        }
    }
    block_sums(sums);
    if (threadIdx.x == 0) {
        partial[int64_t{blockIdx.x} * slots + RESIDUAL_NORM] = sums[0];
    }
}

// out = in / scale rounded to float32, over count values.
__global__ void narrow_kernel(const double* in, double scale, float* out, int64_t count) {
    const int64_t i = thread_index();
    if (i < count) {
        out[i] = static_cast<float>(in[i] / scale);
    }
}

// Field 0 = I on the window (real part), 0 on the rest of the mask.
__global__ void intensity_kernel(Geometry geo, const double* intensity, double2* box) {
    const int64_t p = thread_index();
    if (p < geo.pixels) {
        const int64_t i = geo.box_of[p], w = window_of(geo, i);
        box[i] = make_double2(w >= 0 ? intensity[w] : 0.0, 0.0);
    }
}

// partial[block][0..1] = sums over the block's pixels of I G * I and I^2 (window and mask).
__global__ void dwell_kernel(Geometry geo, const double* intensity, const double2* box,
                             double* partial) {
    const int64_t p = thread_index();
    double sums[DWELL_SUMS] = {0.0, 0.0};
    const int64_t i = p < geo.pixels ? geo.box_of[p] : 0,
                  w = p < geo.pixels ? window_of(geo, i) : -1;
    if (w >= 0) {
        const double value = intensity[w];
        sums[0] = value * box[i].x;
        sums[1] = value * value;
    }
    block_sums(sums);
    if (threadIdx.x == 0) {
        partial[int64_t{blockIdx.x} * DWELL_SUMS] = sums[0];
        partial[int64_t{blockIdx.x} * DWELL_SUMS + 1] = sums[1];
    }
}

// values = M^-1 values at window index w, as the CPU (slab_pixel.h): the LU of the interpolated M.
template <int G, class T>
__device__ void invert_pixel(const Geometry& geo, const ClassArrays<T>& k, int64_t g, int64_t w,
                             double tau, T* values) {
    if (w >= 0 && geo.terms.n_base > 0) {
        unprecondition<G>(g, pixel_terms(geo, k.inverse, g * g, geo.terms.n_base, w), values);
    } else if (w >= 0 && geo.n_defect > 1) {
        unprecondition<G>(g, corners(geo, k.inverse, g * g, w), values);
    } else if (w >= 0) {
        unprecondition<G>(g, k.inverse + geo.node_index[w] * g * g,
                          static_cast<T>(geo.node_weight[w]), values);
    } else {
        unprecondition_outside(g, k.outside, static_cast<T>(tau), values);
    }
}

// y = M^-1 delta / scale at each mask pixel, in T; scale is a power of two (device_scale).
template <int G, class T, class D>
__device__ void warm_pixel(const Geometry& geo, const ClassArrays<T>& k, double tau, const D* delta,
                           double scale, T* y) {
    const int64_t p = thread_index();
    if (p >= geo.pixels) {
        return;
    }
    const int64_t g = width<G>(geo.n_ground), w = window_of(geo, geo.box_of[p]);
    const double unscale = 1.0 / scale;
    T values[stack_size<G>()];
    for (int64_t c = 0; c < g; ++c) {
        values[c] = static_cast<T>(delta[c * geo.pixels + p] * unscale);
    }
    invert_pixel<G>(geo, k, g, w, tau, values);
    for (int64_t c = 0; c < g; ++c) {
        y[c * geo.pixels + p] = values[c];
    }
}

template <int G, class T>
__global__ void warm_kernel(Geometry geo, ClassArrays<T> k, double tau, const T* delta,
                            double scale, T* y) {
    warm_pixel<G>(geo, k, tau, delta, scale, y);
}

// warm_kernel for every class (grid (pixel blocks, V)): class v's arrays class_block after the one
// before, its delta and y [g][P] after the one before, its scale scales[v].
template <int G, class T>
__global__ void warm_classes_kernel(Geometry geo, ClassArrays<T> first, int64_t class_block,
                                    double tau, const double* delta, const double* scales, T* y) {
    const int64_t v = blockIdx.y, gg = geo.n_ground * geo.n_ground;
    const ClassArrays<T> k{first.generator + v * class_block, first.inverse + v * class_block,
                           first.outside + v * gg, first.inverse_outside + v * gg};
    const int64_t offset = v * geo.n_ground * geo.pixels;
    warm_pixel<G>(geo, k, tau, delta + offset, scales[v], y + offset);
}

// chi of window pixel w.
__global__ void chi_kernel(Geometry geo, ChiTables tables, const double* deviation, double* chi) {
    const int64_t w = thread_index();
    if (w >= geo.window_x * geo.window_y) {
        return;
    }
    const int64_t x = w / geo.window_y + geo.offset_x, j = w % geo.window_y + geo.offset_y;
    const int64_t p = geo.packed_of[x * geo.box_y + j];
    const int64_t row = geo.n_velocity * geo.n_ground; // entries of one node's trace
    if (geo.terms.n_base > 0) {
        chi_pixel(geo.n_ground, geo.n_velocity, geo.pixels, tables.thermal,
                  pixel_terms(geo, tables.readout, AK_COMPLEX_PARTS * row, geo.n_defect, w),
                  pixel_terms(geo, tables.trace, row, geo.n_defect, w),
                  p >= 0 ? deviation + p : nullptr, chi + AK_COMPLEX_PARTS * w);
    } else if (geo.n_defect > 1) {
        chi_pixel(geo.n_ground, geo.n_velocity, geo.pixels, tables.thermal,
                  corners(geo, tables.readout, AK_COMPLEX_PARTS * row, w),
                  corners(geo, tables.trace, row, w), p >= 0 ? deviation + p : nullptr,
                  chi + AK_COMPLEX_PARTS * w);
    } else {
        const int64_t node = geo.node_index[w] * row;
        chi_pixel(geo.n_ground, geo.n_velocity, geo.pixels, tables.thermal,
                  tables.readout + AK_COMPLEX_PARTS * node, tables.trace + node, geo.node_weight[w],
                  p >= 0 ? deviation + p : nullptr, chi + AK_COMPLEX_PARTS * w);
    }
}

// chi_kernel on a reduced slab: the last column of the tables' rows has no deviation (n_table).
template <int G>
__global__ void chi_reduced_kernel(Geometry geo, ChiTables tables, const double* deviation,
                                   double* chi) {
    const int64_t w = thread_index();
    if (w >= geo.window_x * geo.window_y) {
        return;
    }
    const int64_t x = w / geo.window_y + geo.offset_x, j = w % geo.window_y + geo.offset_y;
    const int64_t p = geo.packed_of[x * geo.box_y + j];
    const int64_t n = width<G>(geo.n_ground), g = n + 1, n_v = geo.n_velocity, row = n_v * g;
    const int64_t node = geo.node_index[w] * row;
    double re = 0.0, im = 0.0;
    for (int64_t v = 0; v < n_v; ++v) {
        double values[stack_size<G>() + 1];
        for (int64_t c = 0; c < g; ++c) {
            values[c] = c < n && p >= 0 ? deviation[(v * n + c) * geo.pixels + p] : 0.0;
        }
        const ChiTerm term =
            geo.n_defect > 1
                ? chi_term(g, v, 1, tables.thermal,
                           corners(geo, tables.readout, AK_COMPLEX_PARTS * row, w),
                           corners(geo, tables.trace, row, w), values)
                : chi_term(g, n_v, v, 1, tables.thermal, tables.readout + AK_COMPLEX_PARTS * node,
                           tables.trace + node, geo.node_weight[w], values);
        re += term.re;
        im += term.im;
    }
    chi[AK_COMPLEX_PARTS * w] = re;
    chi[AK_COMPLEX_PARTS * w + 1] = im;
}

// strength[w] = sqrt(sum_v |(S - S0) p_th|^2) of window pixel w, S interpolated on two axes
// (native/cpu/slab_operator.cpp drive_strength) from the float64 drive_table; block = entries of
// one class's table.
__global__ void strength_kernel(Geometry geo, const double* table, int64_t block,
                                double* strength) {
    const int64_t w = thread_index();
    if (w >= geo.window_x * geo.window_y) {
        return;
    }
    const int64_t g = geo.n_ground;
    double d[MAX_GROUND];
    double squares = 0.0;
    for (int64_t v = 0; v < geo.n_velocity; ++v) {
        drive(g, corners(geo, table + v * block, g, w), d);
        for (int64_t c = 0; c < g; ++c) {
            squares += d[c] * d[c];
        }
    }
    strength[w] = sqrt(squares);
}

// node_index and node_weight of window pixel w from the intensity (node_lookup); with two axes
// (n_defect > 1) defect_weight from the second intensity map and the flat node i n_defect + k.
__global__ void lookup_kernel(int64_t count, const double* nodes, int64_t n_nodes,
                              const double* defect_nodes, int64_t n_defect, const double* intensity,
                              int32_t* node_index, double* node_weight, double* defect_weight) {
    const int64_t w = thread_index();
    if (w >= count) {
        return;
    }
    node_lookup(nodes, n_nodes, intensity[w], node_index[w], node_weight[w]);
    if (n_defect > 1) {
        int32_t k = 0;
        node_lookup(defect_nodes, n_defect, intensity[count + w], k, defect_weight[w]);
        node_index[w] = static_cast<int32_t>(node_index[w] * n_defect + k);
    }
}

// node_index i K and node_weight of window pixel w on a slab of AK_DEFECT_WEIGHTS of K terms, and
// its 2K term weights a_k, b_k from intensity [1 + 2K][count] into wide and narrow [2K][count].
__global__ void term_lookup_kernel(int64_t count, const double* nodes, int64_t n_nodes,
                                   int64_t terms, const double* intensity, int32_t* node_index,
                                   double* node_weight, double* wide, float* narrow) {
    const int64_t w = thread_index();
    if (w >= count) {
        return;
    }
    node_lookup(nodes, n_nodes, intensity[w], node_index[w], node_weight[w]);
    node_index[w] = static_cast<int32_t>(node_index[w] * terms);
    for (int64_t l = 0; l < 2 * terms; ++l) {
        const double a = intensity[(1 + l) * count + w];
        wide[l * count + w] = a;
        narrow[l * count + w] = static_cast<float>(a);
    }
}

// One in-place transform of every field of the box (Z2Z for double, C2C for float).
cufftResult transform(cufftHandle plan, double2* box, int direction) {
    return cufftExecZ2Z(plan, box, box, direction);
}

cufftResult transform(cufftHandle plan, float2* box, int direction) {
    return cufftExecC2C(plan, box, box, direction);
}

// Before a pass fills the box's mask pixels: cuFFT reads the others too, which its last inverse
// left non-zero; the fused transforms do not.
template <class T> void clear_box(const CudaSlab& s, cudaStream_t stream) {
    const Arithmetic<T>& a = arithmetic<T>(s);
    if (!a.lit.has_value()) {
        const int64_t values = s.fields * s.box_x * s.box_y;
        check(cudaMemsetAsync(a.box.get(), 0, values * static_cast<int64_t>(sizeof(Complex<T>)),
                              stream));
    }
}

// box = m G * box on the mask in T, in place, for the first `fields` fields at least.
template <class T>
void convolve(const CudaSlab& s, const Geometry& geo, cudaStream_t stream, int64_t fields) {
    const Arithmetic<T>& a = arithmetic<T>(s);
    if (a.lit.has_value()) {
        convolve_lit(*a.lit, stream, fields, a.box.get());
        return;
    }
    check(cufftSetStream(a.plan.handle, stream));
    check(transform(a.plan.handle, a.box.get(), CUFFT_FORWARD));
    multiply_kernel<T>
        <<<blocks(geo.plane), THREADS, 0, stream>>>(geo, a.spectrum_weight.get(), a.box.get());
    check_launch();
    check(transform(a.plan.handle, a.box.get(), CUFFT_INVERSE));
}

// The operator's convolution of every field: `convolve`, or on a reduced slab R_l, whose wall part
// is left in the wall's rows.
template <class T> void respond(const CudaSlab& s, const Geometry& geo, cudaStream_t stream) {
    const Arithmetic<T>& a = arithmetic<T>(s);
    if (s.reduced.n_levels == 0) {
        convolve<T>(s, geo, stream, s.fields);
        return;
    }
    project_wall<T>(a.wall, stream, a.box.get());
    if (a.lit.has_value()) {
        convolve_levels<T>(*a.lit, stream, s.fields, s.packed_levels.get(), a.box.get());
        return;
    }
    check(cufftSetStream(a.plan.handle, stream));
    check(transform(a.plan.handle, a.box.get(), CUFFT_FORWARD));
    multiply_levels_kernel<T><<<blocks(s.box_x * s.half), THREADS, 0, stream>>>(
        geo, s.packed_levels.get(), a.level_weight.get(), a.box.get());
    check_launch();
    check(transform(a.plan.handle, a.box.get(), CUFFT_INVERSE));
}

} // namespace

Geometry geometry(const CudaSlab& s) {
    Geometry geo;
    geo.box_y = s.box_y;
    geo.plane = s.box_x * s.box_y;
    geo.window_x = s.window_x;
    geo.window_y = s.window_y;
    geo.offset_x = s.offset_x;
    geo.offset_y = s.offset_y;
    geo.pixels = s.pixels;
    geo.n_ground = s.n_ground;
    geo.n_velocity = s.n_velocity;
    geo.fields = s.fields;
    geo.n_table = s.n_table;
    geo.n_defect = s.n_defect;
    geo.rate = s.rate;
    geo.packed_of = s.packed_of.get();
    geo.box_of = s.box_of.get();
    geo.node_index = s.device.node_index.get();
    geo.node_weight = s.device.node_weight.get();
    geo.defect_weight = s.device.defect_weight.get();
    geo.terms = term_weights(s);
    return geo;
}

TermWeights term_weights(const CudaSlab& s) {
    return s.weights ? TermWeights{s.device.defect_weight.get(), s.device.narrow_weight.get(),
                                   s.window_x * s.window_y, s.n_defect, s.n_base}
                     : TermWeights{};
}

void lookup_nodes(CudaSlab& s, cudaStream_t stream, const double* intensity) {
    const int64_t count = s.window_x * s.window_y;
    if (s.weights) {
        term_lookup_kernel<<<blocks(count), THREADS, 0, stream>>>(
            count, s.device.nodes.get(), s.n_nodes, s.n_defect, intensity,
            s.device.node_index.get(), s.device.node_weight.get(), s.device.defect_weight.get(),
            s.device.narrow_weight.get());
    } else {
        lookup_kernel<<<blocks(count), THREADS, 0, stream>>>(
            count, s.device.nodes.get(), s.n_nodes, s.device.defect_nodes.get(), s.n_defect,
            intensity, s.device.node_index.get(), s.device.node_weight.get(),
            s.device.defect_weight.get());
    }
    check_launch();
}

void drive_strength(const CudaSlab& s, cudaStream_t stream, const double* table, double* strength) {
    const Geometry geo = geometry(s);
    const int64_t block = s.n_nodes * s.n_defect * s.n_ground;
    strength_kernel<<<blocks(geo.window_x * geo.window_y), THREADS, 0, stream>>>(geo, table, block,
                                                                                 strength);
    check_launch();
}

template <class T> ClassArrays<T> device_class(const CudaSlab& s, int64_t v) {
    const Blocks<T>& b = arithmetic<T>(s).blocks;
    const int64_t gg = s.n_ground * s.n_ground, block = class_block(s);
    return {b.generator.get() + v * block, b.inverse.get() + v * block, b.outside.get() + v * gg,
            b.inverse_outside.get() + v * gg};
}

template <class T>
void apply_operator(const CudaSlab& s, cudaStream_t stream, StageClock& clock, int64_t v,
                    const T* y, double scale, T* stored, T* out) {
    const Geometry geo = geometry(s);
    const ClassArrays<T> k = device_class<T>(s, v);
    Complex<T>* box = arithmetic<T>(s).box.get();
    clock.mark(STAGE_PUMP);
    clear_box<T>(s, stream);
    with_ground(s.n_ground, [&]<int G>(std::integral_constant<int, G>) {
        pump_kernel<G, T><<<blocks(geo.pixels), THREADS, 0, stream>>>(
            geo, k, y, static_cast<T>(scale), stored, box);
    });
    check_launch();
    clock.mark(STAGE_CONVOLVE);
    respond<T>(s, geo, stream);
    clock.mark(STAGE_DRAIN);
    drain_kernel<T><<<blocks(geo.pixels), THREADS, 0, stream>>>(geo, stored, box,
                                                                arithmetic<T>(s).wall.field(), out);
    check_launch();
}

template <class Y>
void apply_preconditioner(const CudaSlab& s, cudaStream_t stream, int64_t v, const Y* y,
                          double scale, double* delta, bool accumulate) {
    const Geometry geo = geometry(s);
    const ClassArrays<double> k = device_class<double>(s, v);
    with_ground(s.n_ground, [&]<int G>(std::integral_constant<int, G>) {
        precondition_kernel<G, Y>
            <<<blocks(geo.pixels), THREADS, 0, stream>>>(geo, k, y, scale, delta, accumulate);
    });
    check_launch();
}

template <class T, class O>
Residual true_residual(const CudaSlab& s, cudaStream_t stream, StageClock& clock, Sweeps& sw,
                       int64_t v, const ResidualTerms<T, O>& terms, const T* y, T* stored, O* r) {
    const Geometry geo = geometry(s);
    const ClassArrays<T> k = device_class<T>(s, v);
    Complex<T>* box = arithmetic<T>(s).box.get();
    clock.mark(terms.call ? STAGE_PUMP : STAGE_SETUP);
    clear_box<T>(s, stream);
    with_ground(s.n_ground, [&]<int G>(std::integral_constant<int, G>) {
        fill_kernel<G, T><<<blocks(geo.pixels), THREADS, 0, stream>>>(
            geo, k, terms.table, y, terms.direct, stored, box, sw.partial.get(), sw.slots);
    });
    check_launch();
    clock.mark(terms.call ? STAGE_CONVOLVE : STAGE_SETUP);
    respond<T>(s, geo, stream);
    clock.mark(terms.call ? STAGE_DRAIN : STAGE_SETUP);
    const T* subtract = y == nullptr ? nullptr : terms.direct ? y : stored;
    residual_kernel<T, O><<<blocks(geo.pixels), THREADS, 0, stream>>>(
        geo, subtract, terms.rhs, box, arithmetic<T>(s).wall.field(), terms.negate, terms.unit, r,
        sw.partial.get(), sw.slots);
    check_launch();
    reduce(sw, stream, blocks(geo.pixels), RESIDUAL_SUMS);
    return {std::sqrt(sw.host[RESIDUAL_NORM]), std::sqrt(sw.host[RESIDUAL_DRIVE])};
}

std::vector<double> drive_norms(const CudaSlab& s, cudaStream_t stream, Sweeps& sw) {
    const Geometry geo = geometry(s);
    const int64_t rows = s.n_nodes * s.n_defect * s.n_ground;
    const dim3 grid(blocks(geo.pixels), static_cast<unsigned>(s.n_velocity));
    with_ground(s.n_ground, [&]<int G>(std::integral_constant<int, G>) {
        drive_norms_kernel<G><<<grid, THREADS, 0, stream>>>(geo, s.wide_drive.get(), rows,
                                                            sw.partial.get(), sw.slots);
    });
    check_launch();
    reduce(sw, stream, blocks(geo.pixels), s.n_velocity);
    std::vector<double> norms(sw.host.get(), sw.host.get() + s.n_velocity);
    for (double& norm : norms) {
        norm = std::sqrt(norm);
    }
    return norms;
}

void narrow_drive(CudaSlab& s, cudaStream_t stream, int64_t v, double scale) {
    const int64_t rows = s.n_nodes * s.n_defect * s.n_ground;
    narrow_kernel<<<blocks(rows), THREADS, 0, stream>>>(s.wide_drive.get() + v * rows, scale,
                                                        s.drive.get() + v * rows, rows);
    check_launch();
}

double dwell_time(const CudaSlab& s, cudaStream_t stream, const double* intensity) {
    const Geometry geo = geometry(s);
    const unsigned count = blocks(geo.pixels);
    double2* box = s.wide.box.get();
    Device<double> partial = device<double>(count * DWELL_SUMS);
    clear_box<double>(s, stream);
    intensity_kernel<<<count, THREADS, 0, stream>>>(geo, intensity, box);
    check_launch();
    convolve<double>(s, geo, stream, 1); // the intensity is field 0
    dwell_kernel<<<count, THREADS, 0, stream>>>(geo, intensity, box, partial.get());
    check_launch();
    std::vector<double> sums(std::size_t{count} * DWELL_SUMS);
    check(cudaMemcpyAsync(sums.data(), partial.get(), sums.size() * sizeof(double),
                          cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    double spread = 0.0, norm = 0.0;
    for (unsigned b = 0; b < count; ++b) { // in block order: the same sum on every run
        spread += sums[std::size_t{b} * DWELL_SUMS];
        norm += sums[std::size_t{b} * DWELL_SUMS + 1];
    }
    return norm > 0.0 ? spread / norm : 0.0;
}

template <class T>
void warm_start(const CudaSlab& s, cudaStream_t stream, int64_t v, double tau, const T* delta,
                double scale, T* y) {
    const Geometry geo = geometry(s);
    const ClassArrays<T> k = device_class<T>(s, v);
    with_ground(s.n_ground, [&]<int G>(std::integral_constant<int, G>) {
        warm_kernel<G, T><<<blocks(geo.pixels), THREADS, 0, stream>>>(geo, k, tau, delta, scale, y);
    });
    check_launch();
}

template <class T>
void warm_starts(const CudaSlab& s, cudaStream_t stream, double tau, const double* delta,
                 const double* scales, T* y) {
    const Geometry geo = geometry(s);
    const ClassArrays<T> first = device_class<T>(s, 0);
    const dim3 grid(blocks(geo.pixels), static_cast<unsigned>(s.n_velocity));
    with_ground(s.n_ground, [&]<int G>(std::integral_constant<int, G>) {
        warm_classes_kernel<G, T>
            <<<grid, THREADS, 0, stream>>>(geo, first, class_block(s), tau, delta, scales, y);
    });
    check_launch();
}

void chi_readout(const CudaSlab& s, cudaStream_t stream, const ChiTables& tables,
                 const double* deviation, double* chi) {
    const Geometry geo = geometry(s);
    const unsigned count = blocks(geo.window_x * geo.window_y);
    if (s.reduced.n_levels > 0) {
        with_ground(s.n_ground, [&]<int G>(std::integral_constant<int, G>) {
            chi_reduced_kernel<G><<<count, THREADS, 0, stream>>>(geo, tables, deviation, chi);
        });
    } else {
        chi_kernel<<<count, THREADS, 0, stream>>>(geo, tables, deviation, chi);
    }
    check_launch();
}

// The instances solve.cu and slab.cu use.
template ClassArrays<double> device_class<double>(const CudaSlab&, int64_t);
template ClassArrays<float> device_class<float>(const CudaSlab&, int64_t);
template void apply_operator<double>(const CudaSlab&, cudaStream_t, StageClock&, int64_t,
                                     const double*, double, double*, double*);
template void apply_operator<float>(const CudaSlab&, cudaStream_t, StageClock&, int64_t,
                                    const float*, double, float*, float*);
template void apply_preconditioner<double>(const CudaSlab&, cudaStream_t, int64_t, const double*,
                                           double, double*, bool);
template void apply_preconditioner<float>(const CudaSlab&, cudaStream_t, int64_t, const float*,
                                          double, double*, bool);
template Residual true_residual<double, double>(const CudaSlab&, cudaStream_t, StageClock&, Sweeps&,
                                                int64_t, const ResidualTerms<double, double>&,
                                                const double*, double*, double*);
template Residual true_residual<float, float>(const CudaSlab&, cudaStream_t, StageClock&, Sweeps&,
                                              int64_t, const ResidualTerms<float, float>&,
                                              const float*, float*, float*);
template Residual true_residual<double, float>(const CudaSlab&, cudaStream_t, StageClock&, Sweeps&,
                                               int64_t, const ResidualTerms<double, float>&,
                                               const double*, double*, float*);
template void warm_start<double>(const CudaSlab&, cudaStream_t, int64_t, double, const double*,
                                 double, double*);
template void warm_start<float>(const CudaSlab&, cudaStream_t, int64_t, double, const float*,
                                double, float*);
template void warm_starts<double>(const CudaSlab&, cudaStream_t, double, const double*,
                                  const double*, double*);
template void warm_starts<float>(const CudaSlab&, cudaStream_t, double, const double*,
                                 const double*, float*);
