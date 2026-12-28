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

constexpr int FFT_RANK = 2;       // the box transforms are 2D
constexpr int64_t PACK_ROWS = 64; // table rows per pool chunk of their packing for the upload

SlabRegistry<CudaSlab> g_slabs;

// Entries of DeviceTables node_index.
int64_t index_entries(const CudaSlab& s) {
    return (s.listed ? CORNERS : 1) * s.window_x * s.window_y;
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

// wide[(q nodes + window[i]) block + e] = packed[(q count + i) block + e] of the `total` packed
// values, and narrow (unless null) the same in float32.
__global__ void scatter_kernel(int64_t total, int64_t count, int64_t block, int64_t nodes,
                               const int64_t* window, const double* packed, double* wide,
                               float* narrow) {
    const int64_t t = blockIdx.x * int64_t{blockDim.x} + threadIdx.x;
    if (t < total) {
        const int64_t row = t / block;
        const int64_t at = (row / count * nodes + window[row % count]) * block + t % block;
        wide[at] = packed[t];
        if (narrow != nullptr) {
            narrow[at] = static_cast<float>(packed[t]);
        }
    }
}

// Zeroed device memory of `count` T: the node inverses outside every window so far (invert_window).
template <class T> Device<T> zeroed(int64_t count) {
    Device<T> d = device<T>(count);
    check(cudaMemset(d.get(), 0, count * static_cast<int64_t>(sizeof(T))));
    return d;
}

// The device's nodes and room for the window's interpolation (DeviceTables).
void allocate_lookup(CudaSlab& s) {
    const int64_t window = s.window_x * s.window_y;
    DeviceTables& d = s.device;
    d.node_index = device<int32_t>(index_entries(s));
    if (s.listed) {
        d.defect_weight = device<double>(CORNERS * window);
        d.narrow_weight = device<float>(CORNERS * window);
    } else {
        d.nodes = device_copy(s.nodes.data(), std::ssize(s.nodes), nullptr);
        d.node_weight = device<double>(window);
    }
    if (s.weights) {
        d.defect_weight = device<double>(2 * s.n_defect * window);
        d.narrow_weight = device<float>(2 * s.n_defect * window);
    } else if (s.n_defect > 1) {
        d.defect_nodes = device_copy(s.defect_nodes.data(), s.n_defect, nullptr);
        d.defect_weight = device<double>(window);
    }
}

// The whole host generator into the device's, whose tables grow with it (their node inverses 0).
void replace_tables(CudaSlab& s) {
    const int64_t values = std::ssize(s.generator);
    Blocks<double>& wide = s.wide.blocks;
    Blocks<float>& narrow = s.narrow.blocks;
    if (values > s.table_capacity) {
        s.table_capacity = 0; // until every table has its new size
        wide.generator = device<double>(values);
        narrow.generator = device<float>(values);
        wide.inverse = zeroed<double>(values);
        narrow.inverse = zeroed<float>(values);
        s.table_capacity = values;
    }
    upload(wide.generator.get(), s.generator.data(), values, nullptr);
    upload(narrow.generator.get(), narrowed(s.generator).data(), values, nullptr);
}

// The device side of a slab whose host tables are built: the tables, and for a plane slab the box.
void build_device(CudaSlab& s, const ak_slab_medium& m) {
    const cudaStream_t stream = nullptr;
    const std::vector<int32_t> packed = packed_indices(s);
    s.packed_of = device_copy(packed.data(), static_cast<int64_t>(packed.size()), stream);
    s.box_of = device_copy(box_indices(s).data(), s.pixels, stream);
    allocate_lookup(s);
    replace_tables(s);
    s.wide.blocks.outside = device_copy(s.outside.data(), std::ssize(s.outside), stream);
    s.narrow.blocks.outside =
        device_copy(narrowed(s.outside).data(), std::ssize(s.outside), stream);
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

// The drive rows (node_drive at p_th thermal) of every class at `nodes`, into s.wide_drive.
void scatter_drives(const CudaSlab& s, const std::vector<double>& thermal,
                    const std::vector<int64_t>& nodes, cudaStream_t stream) {
    const int64_t g = s.n_ground, count = std::ssize(nodes);
    std::vector<double> packed(static_cast<std::size_t>(s.n_velocity * count * g));
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        for (int64_t j = 0; j < count; ++j) {
            node_drive(s, thermal.data(), v, nodes[static_cast<std::size_t>(j)],
                       packed.data() + (v * count + j) * g);
        }
    }
    scatter_rows(s, packed, g, nodes, s.wide_drive.get(), nullptr, stream);
}

// The blocks of `nodes` of the host generator into the device's, and their drive rows where the
// slab keeps drives, formed at p_th `thermal` (empty: none).
void scatter_tables(CudaSlab& s, std::vector<double> thermal, const std::vector<int64_t>& nodes) {
    const cudaStream_t stream = nullptr;
    const int64_t gg = s.n_ground * s.n_ground;
    scatter_rows(s,
                 packed_rows(s, s.generator.data(), s.n_velocity, gg, nodes, Pool::max_threads()),
                 gg, nodes, s.wide.blocks.generator.get(), s.narrow.blocks.generator.get(), stream);
    if (!thermal.empty()) {
        scatter_drives(s, thermal, nodes, stream);
        s.drives_thermal = std::move(thermal);
    }
}

} // namespace

std::vector<double> packed_rows(const CudaSlab& s, const double* first, int64_t tables,
                                int64_t block, const std::vector<int64_t>& nodes, int32_t threads) {
    const int64_t n_k = s.n_nodes * s.n_defect, count = std::ssize(nodes);
    std::vector<double> packed(static_cast<std::size_t>(tables * count * block));
    const int64_t* node = nodes.data();
    double* out = packed.data();
    parallel_for(tables * count, threads, PACK_ROWS, [=](int64_t t, int32_t) {
        const double* from = first + (t / count * n_k + node[t % count]) * block;
        std::copy(from, from + block, out + t * block);
    });
    return packed;
}

void scatter_rows(const CudaSlab& s, const std::vector<double>& packed, int64_t block,
                  const std::vector<int64_t>& nodes, double* wide, float* narrow,
                  cudaStream_t stream) {
    if (nodes.empty()) {
        return;
    }
    const int64_t count = std::ssize(nodes), total = std::ssize(packed);
    const Device<int64_t> at = device_copy(nodes.data(), count, stream);
    const Device<double> values = device_copy(packed.data(), total, stream);
    scatter_kernel<<<blocks(total), THREADS, 0, stream>>>(
        total, count, block, s.n_nodes * s.n_defect, at.get(), values.get(), wide, narrow);
    check_launch();
    check(cudaStreamSynchronize(stream)); // before `values` is freed
}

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
    std::vector<int32_t> index(static_cast<std::size_t>(index_entries(s)));
    upload(index.data(), s.device.node_index.get(), std::ssize(index), stream); // after the lookup
    s.window = window_nodes(s, index);
    invert_window(s, tau, s.window, threads);
    const int64_t gg = s.n_ground * s.n_ground;
    scatter_rows(s, packed_rows(s, s.inverse.data(), s.n_velocity, gg, s.window, threads), gg,
                 s.window, s.wide.blocks.inverse.get(), s.narrow.blocks.inverse.get(), stream);
    upload(s.wide.blocks.inverse_outside.get(), s.inverse_outside.data(),
           std::ssize(s.inverse_outside), stream);
    upload(s.narrow.blocks.inverse_outside.get(), narrowed(s.inverse_outside).data(),
           std::ssize(s.inverse_outside), stream);
    if (four_nodes(s)) {
        number_cells(s, index.data());
        find_poor_cells(s, stream, tau);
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

extern "C" AK_EXPORT ak_status ak_slab_set_tables(ak_slab slab, const double* generator,
                                                  const int64_t* nodes, int64_t count) {
    try {
        const std::shared_ptr<CudaSlab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        std::lock_guard<std::mutex> hold(found->busy);
        CudaSlab& s = *found;
        // set_generator clears it (the host keeps no drives); until it is restored, a throw
        // leaves the next solve to form the drives whole
        std::vector<double> thermal = s.drives_thermal;
        const ak_status status = set_generator(s, generator, nodes, count);
        if (status != AK_OK) {
            return status;
        } else if (nodes == nullptr) {
            replace_tables(s);
        } else {
            scatter_tables(s, std::move(thermal), {nodes, nodes + count});
        }
        return AK_OK;
    } catch (const Failure& failure) {
        return failure.status;
    } catch (...) { // std::bad_alloc, or std::system_error from the lock
        return AK_E_MEMORY;
    }
}
