// Tier-2 plane slab operator out = A M y of one velocity class (ak_slab_* in backend.h), in three
// blocked passes (layout b): rows, column bands, rows. Pass structure adapted from NLSE_tangui
// native/cpu/blocked.cpp at 8d79b46 (GPL-3.0).
#include "slab.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>

#include "checks.h"
#include "export.h"
#include "pool.h"
#include "small.h"

namespace {

constexpr int64_t ROW_ALIGN = 4;   // doubles; scratch rows start on 32 B, FFTW's SIMD alignment
constexpr int64_t ROW_CHUNK = 1;   // rows per pool task: the work per row varies with the mask
constexpr int64_t BLOCK_CHUNK = 8; // g x g inverses per pool task in ak_slab_prepare
constexpr double MS = 1e3;         // ms per s

using Clock = std::chrono::steady_clock;

std::mutex g_registry;
std::vector<std::shared_ptr<Slab>> g_slabs;

std::shared_ptr<Slab> find_slab(ak_slab id) {
    std::lock_guard<std::mutex> lock(g_registry);
    const bool known = id >= 0 && static_cast<std::size_t>(id) < g_slabs.size();
    return known ? g_slabs[static_cast<std::size_t>(id)] : nullptr;
}

// One class's tables, column-major g x g blocks: S and M at the nodes, S0 and M0.
struct ClassTables {
    const double* generator; // [n_nodes][g][g]
    const double* inverse;   // [n_nodes][g][g]
    const double* outside;
    const double* inverse_outside;
};

// One ak_slab_apply call.
struct Apply {
    Slab& slab;
    ClassTables tables;
    const double* y;
    double* out;
    int32_t threads;
};

int64_t row_stride(const Slab& s) { return (s.box_y + ROW_ALIGN - 1) / ROW_ALIGN * ROW_ALIGN; }

fftw_complex* spectrum_row(const Slab& s, int64_t component, int64_t x) {
    return s.spectrum.get() + (component * s.box_x + x) * s.half;
}

// ---- ak_slab_create

ak_status check_medium(const ak_slab_medium& m) {
    if (m.mask == nullptr || m.multiplier == nullptr || m.generator == nullptr ||
        m.outside == nullptr) {
        return AK_E_ARG;
    }
    if (!aligned(m.mask) || !aligned(m.multiplier) || !aligned(m.generator) ||
        !aligned(m.outside)) {
        return AK_E_ALIGN;
    }
    const bool box = m.box_x >= 1 && m.box_y >= 1;
    const bool window = m.window_x >= 1 && m.window_y >= 1 && m.offset_x >= 0 && m.offset_y >= 0 &&
                        int64_t{m.offset_x} + m.window_x <= m.box_x &&
                        int64_t{m.offset_y} + m.window_y <= m.box_y;
    const bool tables =
        m.n_velocity >= 1 && m.n_ground >= 1 && m.n_ground <= MAX_GROUND && m.n_nodes >= 2;
    return box && window && tables ? AK_OK : AK_E_SHAPE;
}

// Mask segment of one row of n values: false if a value is not 0 or 1 or the 1s are not
// contiguous. An empty row has start == end == 0.
bool row_span(const double* row, int64_t n, RowSpan& span) {
    span.start = span.end = 0;
    bool seen = false;
    for (int64_t j = 0; j < n; ++j) {
        if (row[j] != 0.0 && row[j] != 1.0) {
            return false;
        }
        if (row[j] == 0.0) {
            continue;
        }
        if (seen && span.end != j) {
            return false; // a second segment
        }
        span.start = seen ? span.start : j;
        span.end = j + 1;
        seen = true;
    }
    return true;
}

ak_status mask_spans(const double* mask, Slab& s) {
    s.rows.resize(static_cast<std::size_t>(s.box_x));
    int64_t packed = 0;
    for (int64_t x = 0; x < s.box_x; ++x) {
        RowSpan& span = s.rows[static_cast<std::size_t>(x)];
        if (!row_span(mask + x * s.box_y, s.box_y, span)) {
            return AK_E_SHAPE;
        }
        span.packed = packed;
        packed += span.end - span.start;
    }
    s.pixels = packed;
    return AK_OK;
}

// Column-major copy dst of the row-major g x g block src.
void transpose_block(int64_t g, const double* src, double* dst) {
    for (int64_t i = 0; i < g; ++i) {
        for (int64_t j = 0; j < g; ++j) {
            dst[j * g + i] = src[i * g + j];
        }
    }
}

// S nodes [n_nodes][V][g][g] row-major -> [V][n_nodes][g][g] column-major; S0 likewise.
void copy_tables(const ak_slab_medium& m, Slab& s) {
    const int64_t gg = s.n_ground * s.n_ground;
    s.generator.resize(static_cast<std::size_t>(s.n_velocity * s.n_nodes * gg));
    s.outside.resize(static_cast<std::size_t>(s.n_velocity * gg));
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        for (int64_t k = 0; k < s.n_nodes; ++k) {
            transpose_block(s.n_ground, m.generator + (k * s.n_velocity + v) * gg,
                            s.generator.data() + (v * s.n_nodes + k) * gg);
        }
        transpose_block(s.n_ground, m.outside + v * gg, s.outside.data() + v * gg);
    }
}

void copy_multiplier(const double* multiplier, Slab& s) {
    const double scale = 1.0 / (static_cast<double>(s.box_x) * static_cast<double>(s.box_y));
    s.multiplier.resize(static_cast<std::size_t>(s.box_x * s.half));
    for (std::size_t i = 0; i < s.multiplier.size(); ++i) {
        s.multiplier[i] = scale * multiplier[i];
    }
}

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

void set_sizes(const ak_slab_medium& m, Slab& s) {
    s.box_x = m.box_x;
    s.box_y = m.box_y;
    s.half = m.box_y / 2 + 1;
    s.window_x = m.window_x;
    s.window_y = m.window_y;
    s.offset_x = m.offset_x;
    s.offset_y = m.offset_y;
    s.n_velocity = m.n_velocity;
    s.n_ground = m.n_ground;
    s.n_nodes = m.n_nodes;
    s.rate = m.rate;
}

ak_status build_slab(const ak_slab_medium& m, Slab& s) {
    const ak_status checked = check_medium(m);
    if (checked != AK_OK) {
        return checked;
    }
    set_sizes(m, s);
    const ak_status spans = mask_spans(m.mask, s);
    if (spans != AK_OK) {
        return spans;
    }
    copy_multiplier(m.multiplier, s);
    copy_tables(m, s);
    if (!allocate_buffers(s)) {
        return AK_E_MEMORY;
    }
    s.transforms = std::make_unique<BoxTransforms>(
        static_cast<int>(s.box_x), static_cast<int>(s.box_y), s.scratch[0].rows.get(),
        s.spectrum.get(), s.scratch[0].band.get());
    return s.transforms->ok() ? AK_OK : AK_E_PLAN;
}

// ---- ak_slab_prepare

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

bool indices_in_range(const Slab& s, const int32_t* node_index) {
    const int64_t count = s.window_x * s.window_y;
    for (int64_t w = 0; w < count; ++w) {
        if (node_index[w] < 0 || node_index[w] > s.n_nodes - 2) {
            return false;
        }
    }
    return true;
}

// dst = (1 - tau S)^-1 of the column-major block src (LU with partial pivoting); NaN if 1 - tau S
// is exactly singular.
void invert_block(int64_t g, double tau, const double* src, double* dst) {
    double a[MAX_GROUND * MAX_GROUND];
    int pivots[MAX_GROUND];
    const int n = static_cast<int>(g);
    for (int64_t i = 0; i < g * g; ++i) {
        a[i] = -tau * src[i];
        dst[i] = 0.0;
    }
    for (int64_t i = 0; i < g; ++i) {
        a[i * g + i] += 1.0;
        dst[i * g + i] = 1.0;
    }
    if (small_getrf(n, a, pivots) != 0) {
        std::fill(dst, dst + g * g, std::numeric_limits<double>::quiet_NaN());
    } else {
        small_getrs(n, n, a, pivots, dst);
    }
}

void invert_tables(Slab& s, double tau, int32_t threads) {
    const int64_t g = s.n_ground, gg = g * g;
    s.inverse.resize(s.generator.size());
    s.inverse_outside.resize(s.outside.size());
    const double* generator = s.generator.data();
    double* inverse = s.inverse.data();
    parallel_for(s.n_velocity * s.n_nodes, threads, BLOCK_CHUNK, [=](int64_t b, int32_t) {
        invert_block(g, tau, generator + b * gg, inverse + b * gg);
    });
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        invert_block(g, tau, s.outside.data() + v * gg, s.inverse_outside.data() + v * gg);
    }
}

ak_status prepare(Slab& s, const ak_context& ctx, double tau, const int32_t* node_index,
                  const double* node_weight) {
    if (!indices_in_range(s, node_index)) {
        return AK_E_SHAPE;
    }
    const auto count = static_cast<std::size_t>(s.window_x * s.window_y);
    s.prepared = false; // until the tables below are complete
    s.node_index.assign(node_index, node_index + count);
    s.node_weight.assign(node_weight, node_weight + count);
    invert_tables(s, tau, apply_threads(s, ctx));
    s.prepared = true;
    return AK_OK;
}

// ---- pixel products (column-major g x g blocks)

// out = A y.
void matvec(int64_t g, const double* a, const double* y, double* out) {
    std::fill(out, out + g, 0.0);
    for (int64_t j = 0; j < g; ++j) {
        const double* column = a + j * g;
        const double yj = y[j];
        for (int64_t i = 0; i < g; ++i) {
            out[i] += column[i] * yj;
        }
    }
}

// out = ((1 - t) A0 + t A1) y, A0 and A1 consecutive blocks.
void matvec_between(int64_t g, const double* a0, double t, const double* y, double* out) {
    const double* a1 = a0 + g * g;
    std::fill(out, out + g, 0.0);
    for (int64_t j = 0; j < g; ++j) {
        const double y0 = (1.0 - t) * y[j], y1 = t * y[j];
        for (int64_t i = 0; i < g; ++i) {
            out[i] += a0[j * g + i] * y0 + a1[j * g + i] * y1;
        }
    }
}

// The g components of packed pixel p.
void gather(const Slab& s, const double* y, int64_t p, double* values) {
    for (int64_t c = 0; c < s.n_ground; ++c) {
        values[c] = y[c * s.pixels + p];
    }
}

// x = M y at a window pixel w (interpolated M) or off the window (w < 0, M0).
void precondition(const Slab& s, const ClassTables& k, int64_t w, const double* y, double* x) {
    if (w >= 0) {
        const int64_t gg = s.n_ground * s.n_ground;
        matvec_between(s.n_ground, k.inverse + s.node_index[w] * gg, s.node_weight[w], y, x);
    } else {
        matvec(s.n_ground, k.inverse_outside, y, x);
    }
}

// p = gamma_c x + S x at a window pixel w (interpolated S) or off the window (w < 0, S0).
void pump(const Slab& s, const ClassTables& k, int64_t w, const double* x, double* p) {
    if (w >= 0) {
        const int64_t gg = s.n_ground * s.n_ground;
        matvec_between(s.n_ground, k.generator + s.node_index[w] * gg, s.node_weight[w], x, p);
    } else {
        matvec(s.n_ground, k.outside, x, p);
    }
    for (int64_t i = 0; i < s.n_ground; ++i) {
        p[i] += s.rate * x[i];
    }
}

// Window index of pixel (x, j), or -1 off the window.
int64_t window_index(const Slab& s, int64_t x, int64_t j) {
    const int64_t wx = x - s.offset_x, wy = j - s.offset_y;
    const bool inside = wx >= 0 && wx < s.window_x && wy >= 0 && wy < s.window_y;
    return inside ? wx * s.window_y + wy : -1;
}

// Pass 1 over the mask segment of row x: rows[c][j] = (gamma_c + S)(M y), 0 off the segment.
void pump_row(const Apply& a, int64_t x, double* rows) {
    const Slab& s = a.slab;
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    const int64_t stride = row_stride(s);
    double y[MAX_GROUND], m[MAX_GROUND], p[MAX_GROUND];
    for (int64_t c = 0; c < s.n_ground; ++c) {
        std::fill(rows + c * stride, rows + c * stride + span.start, 0.0);
        std::fill(rows + c * stride + span.end, rows + c * stride + s.box_y, 0.0);
    }
    for (int64_t j = span.start; j < span.end; ++j) {
        const int64_t w = window_index(s, x, j);
        gather(s, a.y, span.packed + j - span.start, y);
        precondition(s, a.tables, w, y, m);
        pump(s, a.tables, w, m, p);
        for (int64_t c = 0; c < s.n_ground; ++c) {
            rows[c * stride + j] = p[c];
        }
    }
}

// Pass 3 over the mask segment of row x: out = M y - rows (the convolution).
void update_row(const Apply& a, int64_t x, const double* rows) {
    const Slab& s = a.slab;
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    const int64_t stride = row_stride(s);
    double y[MAX_GROUND], m[MAX_GROUND];
    for (int64_t j = span.start; j < span.end; ++j) {
        const int64_t packed = span.packed + j - span.start;
        gather(s, a.y, packed, y);
        precondition(s, a.tables, window_index(s, x, j), y, m);
        for (int64_t c = 0; c < s.n_ground; ++c) {
            a.out[c * s.pixels + packed] = m[c] - rows[c * stride + j];
        }
    }
}

// ---- the three passes

void forward_row(const Apply& a, int64_t x, int32_t thread) {
    const Slab& s = a.slab;
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    if (span.start == span.end) {
        for (int64_t c = 0; c < s.n_ground; ++c) {
            std::memset(spectrum_row(s, c, x), 0, sizeof(fftw_complex) * s.half);
        }
        return; // off the cell: a zero row
    }
    double* rows = s.scratch[static_cast<std::size_t>(thread)].rows.get();
    pump_row(a, x, rows);
    for (int64_t c = 0; c < s.n_ground; ++c) {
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
void column_band(const Apply& a, int64_t task, int32_t thread) {
    const Slab& s = a.slab;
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

void inverse_row(const Apply& a, int64_t x, int32_t thread) {
    const Slab& s = a.slab;
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    if (span.start == span.end) {
        return; // no output pixel
    }
    double* rows = s.scratch[static_cast<std::size_t>(thread)].rows.get();
    for (int64_t c = 0; c < s.n_ground; ++c) {
        s.transforms->row_inverse(spectrum_row(s, c, x), rows + c * row_stride(s));
    }
    update_row(a, x, rows);
}

double elapsed_ms(Clock::time_point start) {
    return MS * std::chrono::duration<double>(Clock::now() - start).count();
}

void run_passes(const Apply& a, double* stage_ms) {
    const Slab& s = a.slab;
    double ms[AK_SLAB_STAGES];
    Clock::time_point start = Clock::now();
    parallel_for(s.box_x, a.threads, ROW_CHUNK,
                 [&a](int64_t x, int32_t t) { forward_row(a, x, t); });
    ms[0] = elapsed_ms(start);
    start = Clock::now();
    parallel_for(s.n_ground * band_count(s), a.threads, 1,
                 [&a](int64_t k, int32_t t) { column_band(a, k, t); });
    ms[1] = elapsed_ms(start);
    start = Clock::now();
    parallel_for(s.box_x, a.threads, ROW_CHUNK,
                 [&a](int64_t x, int32_t t) { inverse_row(a, x, t); });
    ms[2] = elapsed_ms(start);
    if (stage_ms != nullptr) {
        std::copy(ms, ms + AK_SLAB_STAGES, stage_ms);
    } else {
        // the caller does not want the stage times
    }
}

ClassTables class_tables(const Slab& s, int64_t v) {
    const int64_t gg = s.n_ground * s.n_ground;
    return {s.generator.data() + v * s.n_nodes * gg, s.inverse.data() + v * s.n_nodes * gg,
            s.outside.data() + v * gg, s.inverse_outside.data() + v * gg};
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
                                               const int32_t* node_index,
                                               const double* node_weight) {
    try {
        const std::shared_ptr<Slab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        const ak_status context = check_context_f64(ctx);
        if (context != AK_OK) {
            return context;
        }
        if (node_index == nullptr || node_weight == nullptr) {
            return AK_E_ARG;
        }
        if (!aligned(node_index) || !aligned(node_weight)) {
            return AK_E_ALIGN;
        }
        std::lock_guard<std::mutex> hold(found->busy);
        return prepare(*found, *ctx, tau, node_index, node_weight);
    } catch (...) { // std::bad_alloc, or a pool thread that cannot start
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
        const Apply apply{*found, class_tables(*found, velocity), y, out,
                          apply_threads(*found, *ctx)};
        run_passes(apply, stage_ms);
        return AK_OK;
    } catch (...) { // a pool thread that cannot start
        return AK_E_MEMORY;
    }
}
