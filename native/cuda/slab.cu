// Tier-2 slab on the GPU (ak_slab_create and _destroy of alkalichi/cuda.h): the registry, the
// device copies of the tables, the box of a plane slab (lit_fft.h) or the HODLR factors of a radial
// one (radial.h), and the prepare of ak_slab_solve.
#include "slab.h"

#include <algorithm>
#include <utility>
#include <vector>

#include "alkalichi/cuda.h"
#include "export.h"
#include "pool.h"
#include "radial.h"
#include "slab_registry.h"

namespace {

constexpr int FFT_RANK = 2;        // the box transforms are 2D
constexpr int64_t PACK_NODES = 64; // g x g inverses per pool chunk of their packing for the upload

SlabRegistry<CudaSlab> g_slabs;

// An in-place plan of `fields` transforms of the box, of cuFFT type `type`.
void make_plan(const CudaSlab& s, cufftType type, FftPlan& plan) {
    int dims[FFT_RANK] = {static_cast<int>(s.box_x), static_cast<int>(s.box_y)};
    check(cufftPlanMany(&plan.handle, FFT_RANK, dims, nullptr, 1, 0, nullptr, 1, 0, type,
                        static_cast<int>(s.fields)));
    plan.made = true;
}

// A float32 copy of double values.
std::vector<float> narrowed(const std::vector<double>& values) {
    return std::vector<float>(values.begin(), values.end());
}

// The box of a plane slab and its convolutions in T: with the multiplier full [Bx][By] unless it is
// empty, and a reduced slab's R_l; cuFFT's transforms of type `type`.
template <class T>
void build_box(const CudaSlab& s, const std::vector<double>& full, cufftType type,
               Arithmetic<T>& a) {
    a.box = device<Complex<T>>(s.fields * s.box_x * s.box_y);
    a.lit = make_lit<T>(s, full);
    if (!a.lit.has_value()) {
        const std::vector<T> weight(full.begin(), full.end());
        a.spectrum_weight = device_copy(weight.data(), std::ssize(weight), nullptr);
        const std::vector<T> levels(s.reduced.multiplier.begin(), s.reduced.multiplier.end());
        a.level_weight = device_copy(levels.data(), std::ssize(levels), nullptr);
        make_plan(s, type, a.plan);
    }
    a.wall = make_wall<T>(s);
}

// The levels of the two components of each field; an odd last one is paired with itself.
Device<int2> packed_levels(const CudaSlab& s) {
    const std::vector<int32_t>& level = s.reduced.level;
    std::vector<int2> packed;
    for (std::size_t c = 0; c < level.size(); c += AK_COMPLEX_PARTS) {
        packed.push_back({level[c], level[std::min(c + 1, level.size() - 1)]});
    }
    return device_copy(packed.data(), std::ssize(packed), nullptr);
}

// inverse[(v nodes + window[i]) gg + e] = packed[(v count + i) gg + e] of the `total` packed
// values, in both precisions.
__global__ void scatter_kernel(int64_t total, int64_t count, int64_t gg, int64_t nodes,
                               const int64_t* window, const double* packed, double* wide,
                               float* narrow) {
    const int64_t t = blockIdx.x * int64_t{blockDim.x} + threadIdx.x;
    if (t < total) {
        const int64_t block = t / gg;
        const int64_t at = (block / count * nodes + window[block % count]) * gg + t % gg;
        wide[at] = packed[t];
        narrow[at] = static_cast<float>(packed[t]);
    }
}

// The window's node inverses of every class (invert_window's), packed on `threads` host threads,
// into the device tables of both precisions.
void scatter_window(CudaSlab& s, const std::vector<int64_t>& window, int32_t threads,
                    cudaStream_t stream) {
    const int64_t gg = s.n_ground * s.n_ground, nodes = s.n_nodes * s.n_defect;
    const int64_t count = std::ssize(window), total = s.n_velocity * count * gg;
    std::vector<double> packed(static_cast<std::size_t>(total));
    const double* inverse = s.inverse.data();
    const int64_t* node = window.data();
    double* out = packed.data();
    parallel_for(s.n_velocity * count, threads, PACK_NODES, [=](int64_t t, int32_t) {
        const double* from = inverse + (t / count * nodes + node[t % count]) * gg;
        std::copy(from, from + gg, out + t * gg);
    });
    const Device<int64_t> on_device = device_copy(node, count, stream);
    const Device<double> values = device_copy(out, total, stream);
    scatter_kernel<<<blocks(total), THREADS, 0, stream>>>(total, count, gg, nodes, on_device.get(),
                                                          values.get(), s.wide.blocks.inverse.get(),
                                                          s.narrow.blocks.inverse.get());
    check_launch();
    check(cudaStreamSynchronize(stream)); // before `values` is freed
}

// Zeroed device memory of `count` T: the node inverses outside every window so far (invert_window).
template <class T> Device<T> zeroed(int64_t count) {
    Device<T> d = device<T>(count);
    check(cudaMemset(d.get(), 0, count * static_cast<int64_t>(sizeof(T))));
    return d;
}

// The device side of a slab whose host tables are built: the tables, and for a plane slab the box.
void build_device(CudaSlab& s, const ak_slab_medium& m) {
    const cudaStream_t stream = nullptr;
    const std::vector<int32_t> packed = packed_indices(s);
    s.packed_of = device_copy(packed.data(), static_cast<int64_t>(packed.size()), stream);
    s.box_of = device_copy(box_indices(s).data(), s.pixels, stream);
    s.device.nodes = device_copy(s.nodes.data(), std::ssize(s.nodes), stream);
    s.device.node_index = device<int32_t>(s.window_x * s.window_y);
    s.device.node_weight = device<double>(s.window_x * s.window_y);
    if (s.weights) {
        s.device.defect_weight = device<double>(2 * s.n_defect * s.window_x * s.window_y);
        s.device.narrow_weight = device<float>(2 * s.n_defect * s.window_x * s.window_y);
    } else if (s.n_defect > 1) {
        s.device.defect_nodes = device_copy(s.defect_nodes.data(), s.n_defect, stream);
        s.device.defect_weight = device<double>(s.window_x * s.window_y);
    }
    s.wide.blocks.generator = device_copy(s.generator.data(), std::ssize(s.generator), stream);
    s.wide.blocks.outside = device_copy(s.outside.data(), std::ssize(s.outside), stream);
    s.narrow.blocks.generator =
        device_copy(narrowed(s.generator).data(), std::ssize(s.generator), stream);
    s.narrow.blocks.outside =
        device_copy(narrowed(s.outside).data(), std::ssize(s.outside), stream);
    s.wide.blocks.inverse = zeroed<double>(std::ssize(s.generator));
    s.narrow.blocks.inverse = zeroed<float>(std::ssize(s.generator));
    s.wide.blocks.inverse_outside = device<double>(std::ssize(s.outside));
    s.narrow.blocks.inverse_outside = device<float>(std::ssize(s.outside));
    if (m.convolution != nullptr) {
        s.radial = make_radial(s, m);
    } else {
        s.fields = (s.n_ground + AK_COMPLEX_PARTS - 1) / AK_COMPLEX_PARTS;
        const std::vector<double> full = full_multiplier(s);
        build_box(s, full, CUFFT_Z2Z, s.wide);
        // on a reduced slab G serves the dwell time alone, in float64
        const bool reduced = s.reduced.n_levels > 0;
        build_box(s, reduced ? std::vector<double>{} : full, CUFFT_C2C, s.narrow);
        s.packed_levels = packed_levels(s);
    }
}

} // namespace

FftPlan::~FftPlan() {
    if (made) {
        cufftDestroy(handle);
    }
}

std::shared_ptr<CudaSlab> find_slab(ak_slab id) { return g_slabs.find(id); }

ak_status check_device_context(const ak_context* ctx, bool solve) {
    if (ctx == nullptr) {
        return AK_E_ARG;
    }
    const bool narrow = ctx->precision == AK_F32 || ctx->precision == AK_MIXED;
    if (ctx->precision != AK_F64 && !(solve && narrow)) {
        return AK_E_SHAPE;
    }
    return ctx->memory == AK_DEVICE ? AK_OK : AK_E_DEVICE;
}

void prepare(CudaSlab& s, const ak_context& ctx, double tau, const double* intensity) {
    lookup_nodes(s, static_cast<cudaStream_t>(ctx.stream), intensity); // asynchronous
    finish_prepare(s, ctx, tau);
}

void finish_prepare(CudaSlab& s, const ak_context& ctx, double tau) {
    const int32_t threads = std::clamp<int32_t>(ctx.n_threads, 1, Pool::max_threads());
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    s.pixel_inverses = {};
    std::vector<int32_t> index(static_cast<std::size_t>(s.window_x * s.window_y));
    upload(index.data(), s.device.node_index.get(), std::ssize(index), stream); // after the lookup
    const std::vector<int64_t> window = window_nodes(s, index);
    invert_window(s, tau, window, threads);
    scatter_window(s, window, threads, stream);
    upload(s.wide.blocks.inverse_outside.get(), s.inverse_outside.data(),
           std::ssize(s.inverse_outside), stream);
    upload(s.narrow.blocks.inverse_outside.get(), narrowed(s.inverse_outside).data(),
           std::ssize(s.inverse_outside), stream);
    if (s.n_defect > 1 && !s.weights) {
        find_poor_cells(s, stream, tau, std::move(index));
    }
}

extern "C" AK_EXPORT ak_status ak_slab_create(const ak_slab_medium* medium, ak_slab* out) {
    if (medium == nullptr || out == nullptr) {
        return AK_E_ARG;
    }
    try {
        auto slab = std::make_shared<CudaSlab>();
        const ak_status status = build_tables(*medium, *slab, medium->convolution != nullptr, true);
        if (status != AK_OK) {
            return status;
        }
        build_device(*slab, *medium);
        *out = g_slabs.add(std::move(slab));
        return AK_OK;
    } catch (const Failure& failure) {
        return failure.status;
    } catch (...) { // std::bad_alloc
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT ak_status ak_slab_destroy(ak_slab slab) {
    try {
        return g_slabs.remove(slab) ? AK_OK : AK_E_PLAN;
    } catch (...) { // std::system_error from the lock
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT ak_status ak_slab_set_tables(ak_slab slab, const double* generator) {
    try {
        const std::shared_ptr<CudaSlab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        std::lock_guard<std::mutex> hold(found->busy);
        CudaSlab& s = *found;
        const ak_status status = set_generator(s, generator);
        if (status == AK_OK) {
            // into the device tables of create: the radial state keeps their addresses
            const cudaStream_t stream = nullptr;
            upload(s.wide.blocks.generator.get(), s.generator.data(), std::ssize(s.generator),
                   stream);
            upload(s.narrow.blocks.generator.get(), narrowed(s.generator).data(),
                   std::ssize(s.generator), stream);
        }
        return status;
    } catch (const Failure& failure) {
        return failure.status;
    } catch (...) { // std::bad_alloc, or std::system_error from the lock
        return AK_E_MEMORY;
    }
}
