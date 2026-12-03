// Tier-2 plane slab operator on the GPU (ak_slab_create, _destroy, _prepare, _apply of
// alkalichi/cuda.h): the registry, the device copies of the tables, the cuFFT plan.
#include "slab.h"

#include <algorithm>
#include <vector>

#include "alkalichi/cuda.h"
#include "checks.h"
#include "export.h"
#include "pool.h"

namespace {

constexpr int FFT_RANK = 2; // the box transforms are 2D

std::mutex g_registry;
std::vector<std::shared_ptr<CudaSlab>> g_slabs;

// packed_of[x][j] = packed index of box pixel (x, j), -1 off the mask segment of row x.
std::vector<int32_t> packed_indices(const SlabTables& s) {
    std::vector<int32_t> packed(static_cast<std::size_t>(s.box_x * s.box_y), -1);
    for (int64_t x = 0; x < s.box_x; ++x) {
        const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
        for (int64_t j = span.start; j < span.end; ++j) {
            packed[static_cast<std::size_t>(x * s.box_y + j)] =
                static_cast<int32_t>(span.packed + j - span.start);
        }
    }
    return packed;
}

// The scaled rfft2 multiplier [Bx][half] on the full grid [Bx][By]: m(x, j) for j < half, else
// the even extension m(-x mod Bx, By - j).
std::vector<double> full_multiplier(const SlabTables& s) {
    std::vector<double> full(static_cast<std::size_t>(s.box_x * s.box_y));
    for (int64_t x = 0; x < s.box_x; ++x) {
        for (int64_t j = 0; j < s.box_y; ++j) {
            const bool stored = j < s.half;
            const int64_t row = stored ? x : (s.box_x - x) % s.box_x;
            const int64_t column = stored ? j : s.box_y - j;
            full[static_cast<std::size_t>(x * s.box_y + j)] =
                s.multiplier[static_cast<std::size_t>(row * s.half + column)];
        }
    }
    return full;
}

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

// The device side of a slab whose host tables are built.
void build_device(CudaSlab& s) {
    const cudaStream_t stream = nullptr;
    s.fields = (s.n_ground + PARTS - 1) / PARTS;
    const std::vector<int32_t> packed = packed_indices(s);
    s.packed_of = device_copy(packed.data(), static_cast<int64_t>(packed.size()), stream);
    s.device.nodes = device_copy(s.nodes.data(), std::ssize(s.nodes), stream);
    s.device.node_index = device<int32_t>(s.window_x * s.window_y);
    s.device.node_weight = device<double>(s.window_x * s.window_y);
    const std::vector<double> full = full_multiplier(s);
    const int64_t plane = s.box_x * s.box_y;
    s.wide.spectrum_weight = device_copy(full.data(), plane, stream);
    s.wide.blocks.generator = device_copy(s.generator.data(), std::ssize(s.generator), stream);
    s.wide.blocks.outside = device_copy(s.outside.data(), std::ssize(s.outside), stream);
    s.wide.box = device<double2>(s.fields * plane);
    make_plan(s, CUFFT_Z2Z, s.wide.plan);
    s.narrow.spectrum_weight = device_copy(narrowed(full).data(), plane, stream);
    s.narrow.blocks.generator =
        device_copy(narrowed(s.generator).data(), std::ssize(s.generator), stream);
    s.narrow.blocks.outside =
        device_copy(narrowed(s.outside).data(), std::ssize(s.outside), stream);
    s.narrow.box = device<float2>(s.fields * plane);
    make_plan(s, CUFFT_C2C, s.narrow.plan);
}

ak_status check_apply(const CudaSlab& s, int32_t velocity, const double* y, const double* out,
                      const double* stage_ms) {
    if (y == nullptr || out == nullptr) {
        return AK_E_ARG;
    }
    if (!aligned(y) || !aligned(out) || !aligned(stage_ms)) {
        return AK_E_ALIGN;
    }
    if (velocity < 0 || velocity >= s.n_velocity) {
        return AK_E_SHAPE;
    }
    return s.prepared ? AK_OK : AK_E_PLAN;
}

// out = A M y on ctx's stream; the pass times into stage_ms unless it is null. A scratch vector
// holds M y between the passes.
void apply(const CudaSlab& s, const ak_context& ctx, int32_t velocity, const double* y, double* out,
           double* stage_ms) {
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    Device<double> stored = device<double>(s.n_ground * s.pixels);
    StageClock clock(stream);
    apply_operator<double>(s, stream, clock, velocity, y, 1.0, stored.get(), out);
    clock.mark(AK_SLAB_STAGES); // closes the last pass; never accumulated
    double ms[AK_SLAB_STAGES] = {};
    clock.add_to(ms);
    if (stage_ms != nullptr) {
        std::copy(ms, ms + AK_SLAB_STAGES, stage_ms);
    } else {
        // the caller does not want the stage times
    }
}

} // namespace

FftPlan::~FftPlan() {
    if (made) {
        cufftDestroy(handle);
    } else {
        // never planned
    }
}

std::shared_ptr<CudaSlab> find_slab(ak_slab id) {
    std::lock_guard<std::mutex> lock(g_registry);
    const bool known = id >= 0 && static_cast<std::size_t>(id) < g_slabs.size();
    return known ? g_slabs[static_cast<std::size_t>(id)] : nullptr;
}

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
    const int32_t threads = std::clamp<int32_t>(ctx.n_threads, 1, Pool::max_threads());
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    s.prepared = false; // until the interpolation and the inverses are on the device
    lookup_nodes(s, stream, intensity); // asynchronous: runs beside the host inverses
    invert_tables(s, tau, threads);
    s.wide.blocks.inverse = device_copy(s.inverse.data(), std::ssize(s.inverse), stream);
    s.wide.blocks.inverse_outside =
        device_copy(s.inverse_outside.data(), std::ssize(s.inverse_outside), stream);
    s.narrow.blocks.inverse =
        device_copy(narrowed(s.inverse).data(), std::ssize(s.inverse), stream);
    s.narrow.blocks.inverse_outside =
        device_copy(narrowed(s.inverse_outside).data(), std::ssize(s.inverse_outside), stream);
    s.prepared = true; // device_copy waited for the stream, the lookup included
}

extern "C" AK_EXPORT ak_status ak_slab_create(const ak_slab_medium* medium, ak_slab* out) {
    if (medium == nullptr || out == nullptr) {
        return AK_E_ARG;
    }
    try {
        auto slab = std::make_shared<CudaSlab>();
        const ak_status status = build_tables(*medium, *slab);
        if (status != AK_OK) {
            return status;
        }
        build_device(*slab);
        std::lock_guard<std::mutex> lock(g_registry);
        g_slabs.push_back(std::move(slab));
        *out = static_cast<ak_slab>(g_slabs.size() - 1);
        return AK_OK;
    } catch (const Failure& failure) {
        return failure.status;
    } catch (...) { // std::bad_alloc
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT ak_status ak_slab_destroy(ak_slab slab) {
    try {
        std::lock_guard<std::mutex> lock(g_registry);
        const bool known = slab >= 0 && static_cast<std::size_t>(slab) < g_slabs.size() &&
                           g_slabs[static_cast<std::size_t>(slab)] != nullptr;
        if (!known) {
            return AK_E_PLAN;
        }
        g_slabs[static_cast<std::size_t>(slab)].reset(); // freed once no call holds it
        return AK_OK;
    } catch (...) { // std::system_error from the lock
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT ak_status ak_slab_prepare(ak_slab slab, const ak_context* ctx, double tau,
                                               const double* intensity) {
    try {
        const std::shared_ptr<CudaSlab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        const ak_status context = check_device_context(ctx, false);
        if (context != AK_OK) {
            return context;
        }
        if (intensity == nullptr) {
            return AK_E_ARG;
        }
        if (!aligned(intensity)) {
            return AK_E_ALIGN;
        }
        std::lock_guard<std::mutex> hold(found->busy);
        const Device<double> on_device = device_copy(intensity, found->window_x * found->window_y,
                                                     static_cast<cudaStream_t>(ctx->stream));
        prepare(*found, *ctx, tau, on_device.get());
        return AK_OK;
    } catch (const Failure& failure) {
        return failure.status;
    } catch (...) { // std::bad_alloc, or a pool thread that cannot start
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT ak_status ak_slab_interpolation(ak_slab slab, int32_t* node_index,
                                                     double* node_weight) {
    try {
        const std::shared_ptr<CudaSlab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        if (node_index == nullptr || node_weight == nullptr) {
            return AK_E_ARG;
        }
        if (!aligned(node_index) || !aligned(node_weight)) {
            return AK_E_ALIGN;
        }
        std::lock_guard<std::mutex> hold(found->busy);
        if (!found->prepared) {
            return AK_E_PLAN;
        }
        const int64_t count = found->window_x * found->window_y;
        check(cudaMemcpy(node_index, found->device.node_index.get(), count * sizeof(int32_t),
                         cudaMemcpyDeviceToHost));
        check(cudaMemcpy(node_weight, found->device.node_weight.get(), count * sizeof(double),
                         cudaMemcpyDeviceToHost));
        return AK_OK;
    } catch (const Failure& failure) {
        return failure.status;
    } catch (...) { // std::system_error from the lock
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT ak_status ak_slab_apply(ak_slab slab, const ak_context* ctx, int32_t velocity,
                                             const double* y, double* out, double* stage_ms) {
    try {
        const std::shared_ptr<CudaSlab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        const ak_status context = check_device_context(ctx, false);
        if (context != AK_OK) {
            return context;
        }
        std::lock_guard<std::mutex> hold(found->busy);
        const ak_status status = check_apply(*found, velocity, y, out, stage_ms);
        if (status != AK_OK) {
            return status;
        }
        apply(*found, *ctx, velocity, y, out, stage_ms);
        return AK_OK;
    } catch (const Failure& failure) {
        return failure.status;
    } catch (...) { // std::bad_alloc
        return AK_E_MEMORY;
    }
}
