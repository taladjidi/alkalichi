// Tier-2 plane slab operator out = A M y of one velocity class (ak_slab_* in backend.h), in three
// blocked passes (layout b): rows, column bands, rows. Pass structure adapted from NLSE_tangui
// native/cpu/blocked.cpp at 8d79b46 (GPL-3.0).
#include "slab.h"

#include <algorithm>
#include <chrono>
#include <cstring>

#include "checks.h"
#include "export.h"
#include "pool.h"
#include "slab_operator.h"
#include "slab_pixel.h"

namespace {

constexpr int64_t ROW_ALIGN = 4; // doubles; scratch rows start on 32 B, FFTW's SIMD alignment
constexpr int64_t ROW_CHUNK = 1; // rows per pool task: the work per row varies with the mask
constexpr int64_t LOOKUP_ROWS =
    4;                     // window rows per pool task of the node lookup: 2048 pixels at Wy = 512
constexpr double MS = 1e3; // ms per s

using Clock = std::chrono::steady_clock;

std::mutex g_registry;
std::vector<std::shared_ptr<Slab>> g_slabs;

} // namespace

void lookup_nodes(Slab& s, const double* intensity, int32_t threads) {
    const auto count = static_cast<std::size_t>(s.window_x * s.window_y);
    s.prepared = false; // until the interpolation and the inverses are complete
    s.node_index.resize(count);
    s.node_weight.resize(count);
    s.defect_weight.resize(s.n_defect > 1 ? count : 0);
    const double* nodes = s.nodes.data();
    const double* defect_nodes = s.defect_nodes.data();
    const int64_t n_nodes = s.n_nodes, n_defect = s.n_defect, wy = s.window_y;
    const auto pixels = static_cast<int64_t>(count);
    int32_t* index = s.node_index.data();
    double* weight = s.node_weight.data();
    double* defect_weight = s.defect_weight.data();
    parallel_for(s.window_x, threads, LOOKUP_ROWS, [=](int64_t x, int32_t) {
        for (int64_t w = x * wy; w < (x + 1) * wy; ++w) {
            node_lookup(nodes, n_nodes, intensity[w], index[w], weight[w]);
            if (n_defect > 1) {
                int32_t k = 0;
                node_lookup(defect_nodes, n_defect, intensity[pixels + w], k, defect_weight[w]);
                index[w] = static_cast<int32_t>(index[w] * n_defect + k);
            } else {
                // one intensity axis
            }
        }
    });
}

void finish_prepare(Slab& s, double tau, int32_t threads) {
    invert_tables(s, tau, threads);
    s.prepared = true;
}

std::shared_ptr<Slab> find_slab(ak_slab id) {
    std::lock_guard<std::mutex> lock(g_registry);
    const bool known = id >= 0 && static_cast<std::size_t>(id) < g_slabs.size();
    return known ? g_slabs[static_cast<std::size_t>(id)] : nullptr;
}

int64_t row_stride(const Slab& s) { return (s.box_y + ROW_ALIGN - 1) / ROW_ALIGN * ROW_ALIGN; }

namespace {

fftw_complex* spectrum_row(const Slab& s, int64_t component, int64_t x) {
    return s.spectrum.get() + (component * s.box_x + x) * s.half;
}

// ---- ak_slab_create

// The spectrum and one scratch slot per pool thread: false if memory cannot be had.
bool allocate_buffers(Slab& s) {
    s.spectrum = complex_buffer(static_cast<std::size_t>(s.n_ground * s.box_x * s.half));
    s.scratch.resize(static_cast<std::size_t>(Pool::max_threads()));
    bool ok = s.spectrum != nullptr;
    for (ThreadScratch& slot : s.scratch) {
        slot.rows = real_buffer(static_cast<std::size_t>(s.n_ground * row_stride(s)));
        slot.band = complex_buffer(static_cast<std::size_t>(BAND_WIDTH * s.box_x));
        ok = ok && slot.rows != nullptr && slot.band != nullptr;
    }
    return ok;
}

ak_status build_slab(const ak_slab_medium& m, Slab& s) {
    const ak_status built = build_tables(m, s, true);
    if (built != AK_OK) {
        return built;
    }
    if (!allocate_buffers(s)) {
        return AK_E_MEMORY;
    }
    s.transforms = std::make_unique<BoxTransforms>(
        static_cast<int>(s.box_x), static_cast<int>(s.box_y), s.scratch[0].rows.get(),
        s.spectrum.get(), s.scratch[0].band.get());
    return s.transforms->ok() ? AK_OK : AK_E_PLAN;
}

} // namespace

// check_context (checks.cpp) with the slab statuses: a null context is AK_E_ARG, as every null
// pointer of ak_slab_* (backend.h); check_context keeps AK_E_SHAPE for ak_plan's callers.
ak_status check_context_f64(const ak_context* ctx) {
    if (ctx == nullptr) {
        return AK_E_ARG;
    }
    const ak_status context = check_context(ctx);
    if (context != AK_OK) {
        return context;
    }
    return ctx->precision == AK_F64 ? AK_OK : AK_E_SHAPE; // float64 only
}

int32_t apply_threads(const Slab& s, const ak_context& ctx) {
    return std::clamp<int32_t>(ctx.n_threads, 1, static_cast<int32_t>(s.scratch.size()));
}

void prepare(Slab& s, const ak_context& ctx, double tau, const double* intensity) {
    const int32_t threads = apply_threads(s, ctx);
    lookup_nodes(s, intensity, threads);
    finish_prepare(s, tau, threads);
}

namespace {

// ---- the three passes

// One convolve_box call.
struct Passes {
    const Slab& slab;
    const RowWork& work;
    int64_t components;
};

void forward_row(const Passes& a, int64_t x, int32_t thread) {
    const Slab& s = a.slab;
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    if (span.start == span.end) {
        for (int64_t c = 0; c < a.components; ++c) {
            std::memset(spectrum_row(s, c, x), 0, sizeof(fftw_complex) * s.half);
        }
        return; // off the cell: a zero row
    }
    double* rows = s.scratch[static_cast<std::size_t>(thread)].rows.get();
    a.work.fill(x, rows);
    for (int64_t c = 0; c < a.components; ++c) {
        s.transforms->row_forward(rows + c * row_stride(s), spectrum_row(s, c, x));
    }
}

void gather_band(const Slab& s, const fftw_complex* field, int64_t first, int64_t width,
                 fftw_complex* band) {
    for (int64_t x = 0; x < s.box_x; ++x) {
        std::memcpy(band + x * width, field + x * s.half + first, sizeof(fftw_complex) * width);
    }
}

void multiply_band(const Slab& s, int64_t first, int64_t width, fftw_complex* band) {
    for (int64_t x = 0; x < s.box_x; ++x) {
        const double* m = s.multiplier.data() + x * s.half + first;
        fftw_complex* b = band + x * width;
        for (int64_t j = 0; j < width; ++j) {
            b[j][0] *= m[j];
            b[j][1] *= m[j];
        }
    }
}

void scatter_band(const Slab& s, const fftw_complex* band, int64_t first, int64_t width,
                  fftw_complex* field) {
    for (int64_t x = 0; x < s.box_x; ++x) {
        std::memcpy(field + x * s.half + first, band + x * width, sizeof(fftw_complex) * width);
    }
}

int64_t band_count(const Slab& s) { return (s.half + BAND_WIDTH - 1) / BAND_WIDTH; }

// Pass 2, task = component * band_count + band: columns along x, multiplied, back.
void column_band(const Slab& s, int64_t task, int32_t thread) {
    const int64_t component = task / band_count(s);
    const int64_t first = task % band_count(s) * BAND_WIDTH;
    const int64_t width = std::min<int64_t>(BAND_WIDTH, s.half - first);
    fftw_complex* band = s.scratch[static_cast<std::size_t>(thread)].band.get();
    fftw_complex* field = spectrum_row(s, component, 0);
    gather_band(s, field, first, width, band);
    s.transforms->band_forward(band, static_cast<int>(width));
    multiply_band(s, first, width, band);
    s.transforms->band_inverse(band, static_cast<int>(width));
    scatter_band(s, band, first, width, field);
}

void inverse_row(const Passes& a, int64_t x, int32_t thread) {
    const Slab& s = a.slab;
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    if (span.start == span.end) {
        return; // no output pixel
    }
    double* rows = s.scratch[static_cast<std::size_t>(thread)].rows.get();
    for (int64_t c = 0; c < a.components; ++c) {
        s.transforms->row_inverse(spectrum_row(s, c, x), rows + c * row_stride(s));
    }
    a.work.drain(x, rows);
}

double elapsed_ms(Clock::time_point start) {
    return MS * std::chrono::duration<double>(Clock::now() - start).count();
}

ak_status check_apply(const Slab& s, int32_t velocity, const double* y, const double* out,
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

} // namespace

void convolve_box(const Slab& s, const RowWork& work, int64_t components, int32_t threads,
                  double* stage_ms) {
    const Passes a{s, work, components};
    double ms[AK_SLAB_STAGES];
    Clock::time_point start = Clock::now();
    parallel_for(s.box_x, threads, ROW_CHUNK, [&a](int64_t x, int32_t t) { forward_row(a, x, t); });
    ms[0] = elapsed_ms(start);
    start = Clock::now();
    parallel_for(components * band_count(s), threads, 1,
                 [&s](int64_t k, int32_t t) { column_band(s, k, t); });
    ms[1] = elapsed_ms(start);
    start = Clock::now();
    parallel_for(s.box_x, threads, ROW_CHUNK, [&a](int64_t x, int32_t t) { inverse_row(a, x, t); });
    ms[2] = elapsed_ms(start);
    if (stage_ms != nullptr) {
        for (int i = 0; i < AK_SLAB_STAGES; ++i) {
            stage_ms[i] += ms[i];
        }
    } else {
        // the caller does not want the stage times
    }
}

extern "C" AK_EXPORT ak_status ak_slab_create(const ak_slab_medium* medium, ak_slab* out) {
    if (medium == nullptr || out == nullptr) {
        return AK_E_ARG;
    }
    try {
        auto slab = std::make_shared<Slab>();
        const ak_status status = build_slab(*medium, *slab);
        if (status != AK_OK) {
            return status;
        }
        std::lock_guard<std::mutex> lock(g_registry);
        g_slabs.push_back(std::move(slab));
        *out = static_cast<ak_slab>(g_slabs.size() - 1);
        return AK_OK;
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
        const std::shared_ptr<Slab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        const ak_status context = check_context_f64(ctx);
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
        prepare(*found, *ctx, tau, intensity);
        return AK_OK;
    } catch (...) { // std::bad_alloc, or a pool thread that cannot start
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT ak_status ak_slab_interpolation(ak_slab slab, int32_t* node_index,
                                                     double* node_weight) {
    try {
        const std::shared_ptr<Slab> found = find_slab(slab);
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
        std::copy(found->node_index.begin(), found->node_index.end(), node_index);
        std::copy(found->node_weight.begin(), found->node_weight.end(), node_weight);
        std::copy(found->defect_weight.begin(), found->defect_weight.end(),
                  node_weight + found->node_weight.size());
        return AK_OK;
    } catch (...) { // std::system_error from the lock
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT ak_status ak_slab_apply(ak_slab slab, const ak_context* ctx, int32_t velocity,
                                             const double* y, double* out, double* stage_ms) {
    try {
        const std::shared_ptr<Slab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        const ak_status context = check_context_f64(ctx);
        if (context != AK_OK) {
            return context;
        }
        std::lock_guard<std::mutex> hold(found->busy);
        const ak_status status = check_apply(*found, velocity, y, out, stage_ms);
        if (status != AK_OK) {
            return status;
        }
        const OperatorRows rows(*found, class_tables(*found, velocity), y, out);
        if (stage_ms != nullptr) {
            std::fill(stage_ms, stage_ms + AK_SLAB_STAGES, 0.0);
        } else {
            // the caller does not want the stage times
        }
        convolve_box(*found, rows, found->n_ground, apply_threads(*found, *ctx), stage_ms);
        return AK_OK;
    } catch (...) { // a pool thread that cannot start
        return AK_E_MEMORY;
    }
}
