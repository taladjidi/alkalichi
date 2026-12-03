// Pixel kernels of the CUDA tier-2 slab (slab.h): one thread per box pixel (the operator's passes,
// the right-hand side, the dwell time, the warm start) or per window pixel (the chi readout), with
// the per-pixel arithmetic shared with the CPU library (native/cpu/slab_pixel.h).
#include <cmath>
#include <vector>

#include "slab.h"
#include "slab_pixel.h"
#include "sweeps.h"

namespace {

constexpr int DWELL_SUMS = 2; // I G * I and I^2 per block

// Packed-vector stack of one thread: G components, or MAX_GROUND for a run-time g.
template <int G> constexpr int stack_size() { return G > 0 ? G : MAX_GROUND; }

__device__ int64_t thread_index() { return int64_t{blockIdx.x} * blockDim.x + threadIdx.x; }

// Window index of box pixel i, -1 off the window.
__device__ int64_t window_of(const Geometry& geo, int64_t i) {
    const int64_t wx = i / geo.box_y - geo.offset_x, wy = i % geo.box_y - geo.offset_y;
    const bool inside = wx >= 0 && wx < geo.window_x && wy >= 0 && wy < geo.window_y;
    return inside ? wx * geo.window_y + wy : -1;
}

// Writes the g values of box pixel i into the fields, in pairs; an odd g pads with 0.
__device__ void store_pairs(const Geometry& geo, const double* values, int64_t i, double2* box) {
    for (int64_t f = 0; f < geo.fields; ++f) {
        const double im = PARTS * f + 1 < geo.n_ground ? values[PARTS * f + 1] : 0.0;
        box[f * geo.plane + i] = make_double2(values[PARTS * f], im);
    }
}

__device__ void store_zero(const Geometry& geo, int64_t i, double2* box) {
    for (int64_t f = 0; f < geo.fields; ++f) {
        box[f * geo.plane + i] = make_double2(0.0, 0.0);
    }
}

// xv = M yv at box pixel i of window index w (-1 off the window): interpolated M, or M0.
template <int G>
__device__ void precondition_pixel(const Geometry& geo, const ClassTables& k, int64_t g, int64_t w,
                                   const double* yv, double* xv) {
    if (w >= 0) {
        matvec_between<G>(g, k.inverse + geo.node_index[w] * g * g, geo.node_weight[w], yv, xv);
    } else {
        matvec<G>(g, k.inverse_outside, yv, xv);
    }
}

// Pass 1 of A M (scale y): x = M (scale y) stored, (gamma_c + S) x into the box; zero off the mask.
template <int G>
__global__ void pump_kernel(Geometry geo, ClassTables k, const double* y, double scale,
                            double* stored, double2* box) {
    const int64_t i = thread_index();
    if (i >= geo.plane) {
        return;
    }
    const int64_t p = geo.packed_of[i];
    if (p < 0) {
        store_zero(geo, i, box);
        return;
    }
    const int64_t g = width<G>(geo.n_ground), w = window_of(geo, i);
    double yv[stack_size<G>()], xv[stack_size<G>()], pv[stack_size<G>()];
    for (int64_t c = 0; c < g; ++c) {
        yv[c] = scale * y[c * geo.pixels + p];
    }
    precondition_pixel<G>(geo, k, g, w, yv, xv);
    if (w >= 0) {
        matvec_between<G>(g, k.generator + geo.node_index[w] * g * g, geo.node_weight[w], xv, pv);
    } else {
        matvec<G>(g, k.outside, xv, pv);
    }
    for (int64_t c = 0; c < g; ++c) {
        stored[c * geo.pixels + p] = xv[c];
        pv[c] += geo.rate * xv[c];
    }
    store_pairs(geo, pv, i, box);
}

// delta = M y at each mask pixel.
template <int G>
__global__ void precondition_kernel(Geometry geo, ClassTables k, const double* y, double* delta) {
    const int64_t i = thread_index();
    if (i >= geo.plane) {
        return;
    }
    const int64_t p = geo.packed_of[i];
    if (p < 0) {
        return;
    }
    const int64_t g = width<G>(geo.n_ground);
    double yv[stack_size<G>()], xv[stack_size<G>()];
    for (int64_t c = 0; c < g; ++c) {
        yv[c] = y[c * geo.pixels + p];
    }
    precondition_pixel<G>(geo, k, g, window_of(geo, i), yv, xv);
    for (int64_t c = 0; c < g; ++c) {
        delta[c * geo.pixels + p] = xv[c];
    }
}

// Pass 3 on the mask: out = stored - conv (A M y).
__global__ void drain_kernel(Geometry geo, const double* stored, const double2* box, double* out) {
    const int64_t i = thread_index();
    if (i >= geo.plane) {
        return;
    }
    const int64_t p = geo.packed_of[i];
    if (p < 0) {
        return;
    }
    for (int64_t c = 0; c < geo.n_ground; ++c) {
        const double2 z = box[c / PARTS * geo.plane + i];
        const int64_t e = c * geo.pixels + p;
        out[e] = stored[e] - (c % PARTS == 0 ? z.x : z.y);
    }
}

// box *= the multiplier, every field.
__global__ void multiply_kernel(Geometry geo, const double* weight, double2* box) {
    const int64_t i = thread_index();
    if (i >= geo.plane) {
        return;
    }
    const double m = weight[i];
    for (int64_t f = 0; f < geo.fields; ++f) {
        double2 z = box[f * geo.plane + i];
        z.x *= m;
        z.y *= m;
        box[f * geo.plane + i] = z;
    }
}

// Pass 1 of a true residual (native/cpu/slab_operator.h ResidualRows): the drive (S - S0) p_th on
// the window and the mask, plus (gamma_c + S) x with x = M y stored unless y is null, into the box;
// partial[block][RESIDUAL_DRIVE] = the block's |drive|^2. Every thread reaches block_sums.
template <int G>
__global__ void fill_kernel(Geometry geo, ClassTables k, const double* thermal, const double* y,
                            double* stored, double2* box, double* partial, int64_t slots) {
    const int64_t i = thread_index();
    double sums[1] = {0.0};
    const int64_t p = i < geo.plane ? geo.packed_of[i] : -1;
    if (p >= 0) {
        const int64_t g = width<G>(geo.n_ground), w = window_of(geo, i);
        double values[stack_size<G>()];
        if (w >= 0) {
            drive(g, k.generator + geo.node_index[w] * g * g, geo.node_weight[w], k.outside,
                  thermal, values);
        } else {
            for (int64_t c = 0; c < g; ++c) {
                values[c] = 0.0;
            }
        }
        for (int64_t c = 0; c < g; ++c) {
            sums[0] += values[c] * values[c];
        }
        if (y != nullptr) {
            double yv[stack_size<G>()], xv[stack_size<G>()], pv[stack_size<G>()];
            for (int64_t c = 0; c < g; ++c) {
                yv[c] = y[c * geo.pixels + p];
            }
            precondition_pixel<G>(geo, k, g, w, yv, xv);
            if (w >= 0) {
                matvec_between<G>(g, k.generator + geo.node_index[w] * g * g, geo.node_weight[w],
                                  xv, pv);
            } else {
                matvec<G>(g, k.outside, xv, pv);
            }
            for (int64_t c = 0; c < g; ++c) {
                stored[c * geo.pixels + p] = xv[c];
                values[c] += pv[c] + geo.rate * xv[c];
            }
        } else {
            // y = 0: the drive alone
        }
        store_pairs(geo, values, i, box);
    } else if (i < geo.plane) {
        store_zero(geo, i, box);
    } else {
        // past the box: only the block sum
    }
    block_sums(sums);
    if (threadIdx.x == 0) {
        partial[int64_t{blockIdx.x} * slots + RESIDUAL_DRIVE] = sums[0];
    }
}

// Pass 3 of a true residual on the mask: r = conv - stored (conv if y was null);
// partial[block][RESIDUAL_NORM] = the block's |r|^2.
__global__ void residual_kernel(Geometry geo, const double* stored, const double2* box, double* r,
                                double* partial, int64_t slots) {
    const int64_t i = thread_index();
    double sums[1] = {0.0};
    const int64_t p = i < geo.plane ? geo.packed_of[i] : -1;
    if (p >= 0) {
        for (int64_t c = 0; c < geo.n_ground; ++c) {
            const double2 z = box[c / PARTS * geo.plane + i];
            const int64_t e = c * geo.pixels + p;
            const double value =
                (c % PARTS == 0 ? z.x : z.y) - (stored != nullptr ? stored[e] : 0.0);
            r[e] = value;
            sums[0] += value * value;
        }
    } else {
        // off the mask or past the box: only the block sum
    }
    block_sums(sums);
    if (threadIdx.x == 0) {
        partial[int64_t{blockIdx.x} * slots + RESIDUAL_NORM] = sums[0];
    }
}

// Field 0 = I on the window and the mask (real part), every other value 0.
__global__ void intensity_kernel(Geometry geo, const double* intensity, double2* box) {
    const int64_t i = thread_index();
    if (i >= geo.plane) {
        return;
    }
    const int64_t w = window_of(geo, i);
    store_zero(geo, i, box);
    if (geo.packed_of[i] >= 0 && w >= 0) {
        box[i] = make_double2(intensity[w], 0.0);
    }
}

// partial[block][0..1] = sums over the block's pixels of I G * I and I^2 (window and mask).
__global__ void dwell_kernel(Geometry geo, const double* intensity, const double2* box,
                             double* partial) {
    const int64_t i = thread_index();
    double sums[DWELL_SUMS] = {0.0, 0.0};
    const int64_t w = i < geo.plane ? window_of(geo, i) : -1;
    if (w >= 0 && geo.packed_of[i] >= 0) {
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

// y = M^-1 delta at each mask pixel.
template <int G>
__global__ void warm_kernel(Geometry geo, ClassTables k, double tau, const double* delta,
                            double* y) {
    const int64_t i = thread_index();
    if (i >= geo.plane) {
        return;
    }
    const int64_t p = geo.packed_of[i];
    if (p < 0) {
        return;
    }
    const int64_t g = width<G>(geo.n_ground), w = window_of(geo, i);
    double values[stack_size<G>()];
    for (int64_t c = 0; c < g; ++c) {
        values[c] = delta[c * geo.pixels + p];
    }
    if (w >= 0) {
        unprecondition<G>(g, k.inverse + geo.node_index[w] * g * g, geo.node_weight[w], values);
    } else {
        unprecondition_outside(g, k.outside, tau, values);
    }
    for (int64_t c = 0; c < g; ++c) {
        y[c * geo.pixels + p] = values[c];
    }
}

// chi of window pixel w.
__global__ void chi_kernel(Geometry geo, ChiTables tables, const double* deviation, double* chi) {
    const int64_t w = thread_index();
    if (w >= geo.window_x * geo.window_y) {
        return;
    }
    const int64_t x = w / geo.window_y + geo.offset_x, j = w % geo.window_y + geo.offset_y;
    const int64_t p = geo.packed_of[x * geo.box_y + j];
    const int64_t node = geo.node_index[w] * geo.n_velocity * geo.n_ground;
    chi_pixel(geo.n_ground, geo.n_velocity, geo.pixels, tables.thermal,
              tables.readout + PARTS * node, tables.trace + node, geo.node_weight[w],
              p >= 0 ? deviation + p : nullptr, chi + PARTS * w);
}

// node_index and node_weight of window pixel w from the intensity (node_lookup).
__global__ void lookup_kernel(int64_t count, const double* nodes, int64_t n_nodes,
                              const double* intensity, int32_t* node_index, double* node_weight) {
    const int64_t w = thread_index();
    if (w >= count) {
        return;
    }
    node_lookup(nodes, n_nodes, intensity[w], node_index[w], node_weight[w]);
}

// box = m G * box: forward transform, multiplier, inverse transform (in place).
void convolve(const CudaSlab& s, const Geometry& geo, cudaStream_t stream) {
    check(cufftSetStream(s.plan.handle, stream));
    check(cufftExecZ2Z(s.plan.handle, s.box.get(), s.box.get(), CUFFT_FORWARD));
    multiply_kernel<<<blocks(geo.plane), THREADS, 0, stream>>>(geo, s.spectrum_weight.get(),
                                                               s.box.get());
    check_launch();
    check(cufftExecZ2Z(s.plan.handle, s.box.get(), s.box.get(), CUFFT_INVERSE));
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
    geo.rate = s.rate;
    geo.packed_of = s.packed_of.get();
    geo.node_index = s.device.node_index.get();
    geo.node_weight = s.device.node_weight.get();
    return geo;
}

void lookup_nodes(const CudaSlab& s, cudaStream_t stream, const double* intensity) {
    const int64_t count = s.window_x * s.window_y;
    lookup_kernel<<<blocks(count), THREADS, 0, stream>>>(count, s.device.nodes.get(), s.n_nodes,
                                                         intensity, s.device.node_index.get(),
                                                         s.device.node_weight.get());
    check_launch();
}

ClassTables device_class(const CudaSlab& s, int64_t v) {
    return class_at(s, v,
                    {s.device.generator.get(), s.device.inverse.get(), s.device.outside.get(),
                     s.device.inverse_outside.get()});
}

void apply_operator(const CudaSlab& s, cudaStream_t stream, StageClock& clock, int64_t v,
                    const double* y, double scale, double* stored, double* out) {
    const Geometry geo = geometry(s);
    const ClassTables k = device_class(s, v);
    clock.mark(STAGE_PUMP);
    with_ground(s.n_ground, [&]<int G>(std::integral_constant<int, G>) {
        pump_kernel<G>
            <<<blocks(geo.plane), THREADS, 0, stream>>>(geo, k, y, scale, stored, s.box.get());
    });
    check_launch();
    clock.mark(STAGE_CONVOLVE);
    convolve(s, geo, stream);
    clock.mark(STAGE_DRAIN);
    drain_kernel<<<blocks(geo.plane), THREADS, 0, stream>>>(geo, stored, s.box.get(), out);
    check_launch();
}

void apply_preconditioner(const CudaSlab& s, cudaStream_t stream, int64_t v, const double* y,
                          double* delta) {
    const Geometry geo = geometry(s);
    const ClassTables k = device_class(s, v);
    with_ground(s.n_ground, [&]<int G>(std::integral_constant<int, G>) {
        precondition_kernel<G><<<blocks(geo.plane), THREADS, 0, stream>>>(geo, k, y, delta);
    });
    check_launch();
}

Residual true_residual(const CudaSlab& s, cudaStream_t stream, StageClock& clock, Sweeps& sw,
                       int64_t v, const double* thermal, const double* y, double* stored,
                       double* r) {
    const Geometry geo = geometry(s);
    const ClassTables k = device_class(s, v);
    const bool call = y != nullptr; // r = b alone is setup
    clock.mark(call ? STAGE_PUMP : STAGE_SETUP);
    with_ground(s.n_ground, [&]<int G>(std::integral_constant<int, G>) {
        fill_kernel<G><<<blocks(geo.plane), THREADS, 0, stream>>>(
            geo, k, thermal, y, stored, s.box.get(), sw.partial.get(), sw.slots);
    });
    check_launch();
    clock.mark(call ? STAGE_CONVOLVE : STAGE_SETUP);
    convolve(s, geo, stream);
    clock.mark(call ? STAGE_DRAIN : STAGE_SETUP);
    residual_kernel<<<blocks(geo.plane), THREADS, 0, stream>>>(
        geo, y != nullptr ? stored : nullptr, s.box.get(), r, sw.partial.get(), sw.slots);
    check_launch();
    reduce(sw, stream, blocks(geo.plane), RESIDUAL_SUMS);
    return {std::sqrt(sw.host[RESIDUAL_NORM]), std::sqrt(sw.host[RESIDUAL_DRIVE])};
}

double dwell_time(const CudaSlab& s, cudaStream_t stream, const double* intensity) {
    const Geometry geo = geometry(s);
    const unsigned count = blocks(geo.plane);
    Device<double> partial = device<double>(count * DWELL_SUMS);
    intensity_kernel<<<count, THREADS, 0, stream>>>(geo, intensity, s.box.get());
    check_launch();
    convolve(s, geo, stream);
    dwell_kernel<<<count, THREADS, 0, stream>>>(geo, intensity, s.box.get(), partial.get());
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

void warm_start(const CudaSlab& s, cudaStream_t stream, int64_t v, double tau, const double* delta,
                double* y) {
    const Geometry geo = geometry(s);
    const ClassTables k = device_class(s, v);
    with_ground(s.n_ground, [&]<int G>(std::integral_constant<int, G>) {
        warm_kernel<G><<<blocks(geo.plane), THREADS, 0, stream>>>(geo, k, tau, delta, y);
    });
    check_launch();
}

void chi_readout(const CudaSlab& s, cudaStream_t stream, const ChiTables& tables,
                 const double* deviation, double* chi) {
    const Geometry geo = geometry(s);
    chi_kernel<<<blocks(geo.window_x * geo.window_y), THREADS, 0, stream>>>(geo, tables, deviation,
                                                                            chi);
    check_launch();
}
