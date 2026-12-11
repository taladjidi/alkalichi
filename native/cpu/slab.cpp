// Tier-2 plane slab operator out = A M y of one velocity class (ak_slab_* in backend.h), in three
// blocked passes (layout b): rows, column bands, rows. Pass structure adapted from NLSE_tangui
// native/cpu/blocked.cpp at 8d79b46 (GPL-3.0).
#include "slab.h"
#include "slab_registry.h"

#include <algorithm>
#include <cstring>

#include "checks.h"
#include "export.h"
#include "pool.h"
#include "slab_operator.h"
#include "slab_pixel.h"

namespace {

constexpr int64_t ROW_ALIGN = 4; // doubles; scratch rows start on 32 B, FFTW's SIMD alignment
constexpr int64_t LOOKUP_ROWS =
    4; // window rows per pool task of the node lookup: 2048 pixels at Wy = 512
constexpr int64_t INVERSE_CHUNK = 8;    // g x g inverses per pool task in invert_window
constexpr int64_t DENSE_ROWS = 4;       // output pixels per step of the dense product, in registers
constexpr int64_t DENSE_CHUNK = 32;     // output pixels per pool task of it: 64 tasks at P = 2048
constexpr int64_t MAX_DENSE_WIDTH = 12; // widest product kernel; wider fields go by column pairs

SlabRegistry<Slab> g_slabs;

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
            }
        }
    });
}

namespace {

// Flat nodes i n_defect + k that the window's pixels interpolate (node_index's corners), ascending.
std::vector<int64_t> window_nodes(const Slab& s) {
    std::vector<uint8_t> touched(static_cast<std::size_t>(s.n_nodes * s.n_defect), 0);
    const int64_t next_i = s.n_defect, next_k = s.n_defect > 1 ? 1 : 0;
    for (const int32_t b : s.node_index) {
        for (const int64_t corner : {int64_t{0}, next_i, next_k, next_i + next_k}) {
            touched[static_cast<std::size_t>(b + corner)] = 1;
        }
    }
    std::vector<int64_t> nodes;
    for (std::size_t k = 0; k < touched.size(); ++k) {
        if (touched[k] != 0) {
            nodes.push_back(static_cast<int64_t>(k));
        }
    }
    return nodes;
}

// invert_tables restricted to the nodes of window_nodes, every class, and S0's: the pixel kernels
// read no other node (the others keep an earlier tau's inverse, or 0).
void invert_window(Slab& s, double tau, int32_t threads) {
    const int64_t g = s.n_ground, gg = g * g, nodes = s.n_nodes * s.n_defect;
    const std::vector<int64_t> window = window_nodes(s);
    const auto count = static_cast<int64_t>(window.size());
    s.inverse.resize(s.generator.size());
    s.inverse_outside.resize(s.outside.size());
    const double* generator = s.generator.data();
    double* inverse = s.inverse.data();
    const int64_t* node = window.data();
    parallel_for(s.n_velocity * count, threads, INVERSE_CHUNK, [=](int64_t t, int32_t) {
        const int64_t b = t / count * nodes + node[t % count]; // class t / count
        invert_block(g, tau, generator + b * gg, inverse + b * gg);
    });
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        invert_block(g, tau, s.outside.data() + v * gg, s.inverse_outside.data() + v * gg);
    }
}

} // namespace

void finish_prepare(Slab& s, double tau, int32_t threads) {
    invert_window(s, tau, threads);
    s.prepared = true;
}

std::shared_ptr<Slab> find_slab(ak_slab id) { return g_slabs.find(id); }

int64_t row_stride(const Slab& s) { return (s.box_y + ROW_ALIGN - 1) / ROW_ALIGN * ROW_ALIGN; }

namespace {

fftw_complex* spectrum_row(const Slab& s, int64_t component, int64_t x) {
    return s.spectrum.get() + (component * s.box_x + x) * s.half;
}

// Doubles per pixel of the dense pass's buffers: g rounded up to even, the product's SIMD pairs.
int64_t dense_width(const Slab& s) { return (s.n_ground + 1) / 2 * 2; }

// ---- ak_slab_create

// One scratch slot per pool thread, and the spectrum and bands of the FFT: false if memory cannot
// be had.
bool allocate_buffers(Slab& s) {
    const bool fft = !s.dense;
    if (fft) {
        s.spectrum = complex_buffer(static_cast<std::size_t>(s.n_ground * s.box_x * s.half));
    }
    s.scratch.resize(static_cast<std::size_t>(Pool::max_threads()));
    bool ok = !fft || s.spectrum != nullptr;
    for (ThreadScratch& slot : s.scratch) {
        slot.rows = real_buffer(static_cast<std::size_t>(s.n_ground * row_stride(s)));
        if (fft) {
            slot.band = complex_buffer(static_cast<std::size_t>(BAND_WIDTH * s.box_x));
        }
        ok = ok && slot.rows != nullptr && (!fft || slot.band != nullptr);
    }
    return ok;
}

// The dense convolution between the mask pixels, packed (from convolution [Bx By][Bx By]), and
// pass 2's buffers, zeroed (the padding column of an odd g stays 0): false if memory cannot be had.
bool copy_dense(const double* convolution, Slab& s) {
    const int64_t box = s.box_x * s.box_y, p = s.pixels;
    const std::vector<int32_t> packed = packed_indices(s);
    std::vector<int64_t> pixel(static_cast<std::size_t>(p)); // box index of packed pixel q
    for (int64_t b = 0; b < box; ++b) {
        if (packed[static_cast<std::size_t>(b)] >= 0) {
            pixel[static_cast<std::size_t>(packed[static_cast<std::size_t>(b)])] = b;
        }
    }
    s.matrix.resize(static_cast<std::size_t>(p * p));
    for (int64_t i = 0; i < p; ++i) {
        const double* row = convolution + pixel[static_cast<std::size_t>(i)] * box;
        for (int64_t j = 0; j < p; ++j) {
            s.matrix[static_cast<std::size_t>(i * p + j)] = row[pixel[static_cast<std::size_t>(j)]];
        }
    }
    const auto entries = static_cast<std::size_t>(std::max<int64_t>(1, p * dense_width(s)));
    s.dense_in = real_buffer(entries);
    s.dense_out = real_buffer(entries);
    if (s.dense_in == nullptr || s.dense_out == nullptr) {
        return false;
    } else {
        std::fill(s.dense_in.get(), s.dense_in.get() + entries, 0.0);
        std::fill(s.dense_out.get(), s.dense_out.get() + entries, 0.0);
        return true;
    }
}

ak_status build_slab(const ak_slab_medium& m, Slab& s) {
    const ak_status built = build_tables(m, s, true, true);
    if (built != AK_OK) {
        return built;
    }
    if (m.weight != nullptr) {
        s.weight.assign(m.weight, m.weight + s.box_x * s.box_y);
    }
    s.dense = m.convolution != nullptr;
    if (!allocate_buffers(s) || (s.dense && !copy_dense(m.convolution, s))) {
        return AK_E_MEMORY;
    }
    if (s.dense) {
        return AK_OK; // no transforms to plan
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

// ---- the dense passes (a dense convolution)

// Pass 1 of row x: the fields' mask segment into the pixel-major input. A row without mask pixels
// has none there.
void dense_forward_row(const Passes& a, int64_t x, int32_t thread) {
    const Slab& s = a.slab;
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    if (span.start == span.end) {
        return;
    }
    double* rows = s.scratch[static_cast<std::size_t>(thread)].rows.get();
    a.work.fill(x, rows);
    const int64_t stride = row_stride(s), width = dense_width(s);
    double* in = s.dense_in.get() + span.packed * width;
    for (int64_t j = span.start; j < span.end; ++j) {
        for (int64_t c = 0; c < a.components; ++c) {
            in[(j - span.start) * width + c] = rows[c * stride + j];
        }
    }
}

// out[i][c] = sum_j matrix[i][j] in[j][c] for output pixels i in [first, last) and the K columns
// from `column`, rows of `width` doubles: DENSE_ROWS outputs at a time, j ascending for each (the
// same sum at any thread count).
template <int K> void dense_product(const Slab& s, int64_t column, int64_t first, int64_t last) {
    const int64_t p = s.pixels, width = dense_width(s);
    const double* in = s.dense_in.get() + column;
    double* out = s.dense_out.get() + column;
    int64_t i = first;
    for (; i + DENSE_ROWS <= last; i += DENSE_ROWS) {
        double acc[DENSE_ROWS][K] = {};
        const double* row = s.matrix.data() + i * p;
        for (int64_t j = 0; j < p; ++j) {
            const double* f = in + j * width;
            for (int64_t r = 0; r < DENSE_ROWS; ++r) {
                const double a = row[r * p + j];
                for (int c = 0; c < K; ++c) {
                    acc[r][c] += a * f[c];
                }
            }
        }
        for (int64_t r = 0; r < DENSE_ROWS; ++r) {
            for (int c = 0; c < K; ++c) {
                out[(i + r) * width + c] = acc[r][c];
            }
        }
    }
    for (; i < last; ++i) {
        double acc[K] = {};
        const double* row = s.matrix.data() + i * p;
        for (int64_t j = 0; j < p; ++j) {
            for (int c = 0; c < K; ++c) {
                acc[c] += row[j] * in[j * width + c];
            }
        }
        for (int c = 0; c < K; ++c) {
            out[i * width + c] = acc[c];
        }
    }
}

// Pass 2, task = block of DENSE_CHUNK output pixels: the product of the first `components`
// columns, rounded up to even (one kernel up to MAX_DENSE_WIDTH, else column pairs).
void dense_task(const Passes& a, int64_t task) {
    const Slab& s = a.slab;
    const int64_t first = task * DENSE_CHUNK, last = std::min(s.pixels, first + DENSE_CHUNK);
    const int64_t columns = (a.components + 1) / 2 * 2;
    switch (columns) {
    case 2:
        return dense_product<2>(s, 0, first, last);
    case 4:
        return dense_product<4>(s, 0, first, last);
    case 6:
        return dense_product<6>(s, 0, first, last);
    case 8:
        return dense_product<8>(s, 0, first, last);
    case 10:
        return dense_product<10>(s, 0, first, last);
    case MAX_DENSE_WIDTH:
        return dense_product<MAX_DENSE_WIDTH>(s, 0, first, last);
    default:
        for (int64_t c = 0; c < columns; c += 2) {
            dense_product<2>(s, c, first, last);
        }
    }
}

// Pass 3 of row x: its mask segment from the pixel-major output into the rows, then drain.
void dense_inverse_row(const Passes& a, int64_t x, int32_t thread) {
    const Slab& s = a.slab;
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    if (span.start == span.end) {
        return; // no output pixel
    }
    double* rows = s.scratch[static_cast<std::size_t>(thread)].rows.get();
    const int64_t stride = row_stride(s), width = dense_width(s);
    const double* out = s.dense_out.get() + span.packed * width;
    for (int64_t j = span.start; j < span.end; ++j) {
        for (int64_t c = 0; c < a.components; ++c) {
            rows[c * stride + j] = out[(j - span.start) * width + c];
        }
    }
    a.work.drain(x, rows);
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

} // namespace

void convolve_box(const Slab& s, const RowWork& work, int64_t components, int32_t threads,
                  double* stage_ms) {
    const Passes a{s, work, components};
    double ms[AK_SLAB_STAGES];
    Clock::time_point start = Clock::now();
    parallel_for(s.box_x, threads, ROW_CHUNK, [&a](int64_t x, int32_t t) {
        return a.slab.dense ? dense_forward_row(a, x, t) : forward_row(a, x, t);
    });
    ms[0] = elapsed_ms(start);
    start = Clock::now();
    if (s.dense) {
        parallel_for((s.pixels + DENSE_CHUNK - 1) / DENSE_CHUNK, threads, 1,
                     [&a](int64_t k, int32_t) { dense_task(a, k); });
    } else {
        parallel_for(components * band_count(s), threads, 1,
                     [&s](int64_t k, int32_t t) { column_band(s, k, t); });
    }
    ms[1] = elapsed_ms(start);
    start = Clock::now();
    parallel_for(s.box_x, threads, ROW_CHUNK, [&a](int64_t x, int32_t t) {
        return a.slab.dense ? dense_inverse_row(a, x, t) : inverse_row(a, x, t);
    });
    ms[2] = elapsed_ms(start);
    if (stage_ms != nullptr) {
        for (int i = 0; i < AK_SLAB_STAGES; ++i) {
            stage_ms[i] += ms[i];
        }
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
        *out = g_slabs.add(std::move(slab));
        return AK_OK;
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
        const OperatorRows rows(*found, class_tables(*found, velocity), y, out, found->pixels);
        if (stage_ms != nullptr) {
            std::fill(stage_ms, stage_ms + AK_SLAB_STAGES, 0.0);
        }
        convolve_box(*found, rows, found->n_ground, apply_threads(*found, *ctx), stage_ms);
        return AK_OK;
    } catch (...) { // a pool thread that cannot start
        return AK_E_MEMORY;
    }
}
