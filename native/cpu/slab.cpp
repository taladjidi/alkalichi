// Tier-2 plane slab operator out = A M y of one velocity class (ak_slab_* in backend.h), in three
// blocked passes (layout b): rows, column bands, rows. Pass structure adapted from NLSE_tangui
// native/cpu/blocked.cpp at 8d79b46 (GPL-3.0).
#include "slab.h"
#include "slab_registry.h"

#include <algorithm>
#include <cstring>

#include "checks.h"
#include "export.h"
#include "lit_plan.h"
#include "pool.h"
#include "slab_operator.h"
#include "slab_pixel.h"

namespace {

constexpr int64_t ROW_ALIGN = 4; // doubles; scratch rows start on 32 B, FFTW's SIMD alignment
constexpr int64_t LOOKUP_ROWS =
    4; // window rows per pool task of the node lookup: 2048 pixels at Wy = 512

SlabRegistry<Slab> g_slabs;

} // namespace

void lookup_nodes(Slab& s, const double* intensity, int32_t threads) {
    const auto count = static_cast<std::size_t>(s.window_x * s.window_y);
    s.prepared = false; // until the interpolation and the inverses are complete
    s.node_index.resize(count);
    s.node_weight.resize(count);
    const bool defect = s.n_defect > 1 && !s.weights; // a looked-up second axis
    int64_t weight_axes = defect ? 1 : 0;             // u of I_d
    if (s.weights) {
        weight_axes = 2 * s.n_defect; // the term weights a_k, b_k
    }
    s.defect_weight.resize(weight_axes * count);
    const double* nodes = s.nodes.data();
    const double* defect_nodes = s.defect_nodes.data();
    const int64_t n_nodes = s.n_nodes, n_defect = s.n_defect, wy = s.window_y;
    const bool weights = s.weights;
    const auto pixels = static_cast<int64_t>(count);
    int32_t* index = s.node_index.data();
    double* weight = s.node_weight.data();
    double* defect_weight = s.defect_weight.data();
    parallel_for(s.window_x, threads, LOOKUP_ROWS, [=](int64_t x, int32_t) {
        for (int64_t w = x * wy; w < (x + 1) * wy; ++w) {
            node_lookup(nodes, n_nodes, intensity[w], index[w], weight[w]);
            if (defect) {
                int32_t k = 0;
                node_lookup(defect_nodes, n_defect, intensity[pixels + w], k, defect_weight[w]);
                index[w] = static_cast<int32_t>(index[w] * n_defect + k);
            } else if (weights) {
                index[w] = static_cast<int32_t>(index[w] * n_defect);
                for (int64_t l = 0; l < 2 * n_defect; ++l) {
                    defect_weight[l * pixels + w] = intensity[(1 + l) * pixels + w];
                }
            }
        }
    });
}

void finish_prepare(Slab& s, double tau, int32_t threads) {
    invert_window(s, tau, window_nodes(s, s.node_index), threads);
    s.prepared = true;
}

std::shared_ptr<Slab> find_slab(ak_slab id) { return g_slabs.find(id); }

int64_t row_stride(const Slab& s) { return (s.box_y + ROW_ALIGN - 1) / ROW_ALIGN * ROW_ALIGN; }

namespace {

// Of box row x, one of the s.columns.lit rows from s.lit_first on.
fftw_complex* spectrum_row(const Slab& s, int64_t component, int64_t x) {
    return s.spectrum.get() +
           (component * s.columns.lit + x - s.lit_first) * padded_columns(s.half);
}

// Doubles per pixel of the dense pass's buffers: g rounded up to even, the product's SIMD pairs.
int64_t dense_width(const Slab& s) { return (s.n_ground + 1) / 2 * 2; }

// ---- ak_slab_create

// `slots` scratch slots in w, each with the columns' unless the slab has a matrix
// convolution: false if memory cannot be had.
bool allocate_scratch(const Slab& s, int64_t slots, Workspace& w) {
    const bool fft = !s.dense;
    w.scratch.resize(static_cast<std::size_t>(slots));
    bool ok = true;
    for (ThreadScratch& slot : w.scratch) {
        slot.rows = real_buffer(static_cast<std::size_t>(s.n_ground * row_stride(s)));
        if (fft) {
            slot.band = complex_buffer(column_scratch(s.columns));
        }
        ok = ok && slot.rows != nullptr && (!fft || slot.band != nullptr);
    }
    return ok;
}

// One scratch slot per pool thread, the spectrum of the FFT and a reduced slab's wall buffer, after
// plan_box: false if memory cannot be had.
bool allocate_buffers(Slab& s) {
    const bool fft = !s.dense;
    if (fft) {
        s.spectrum = complex_buffer(
            static_cast<std::size_t>(s.n_ground * s.columns.lit * padded_columns(s.half)));
    }
    const bool reduced = s.reduced.n_levels > 0;
    if (reduced) {
        s.buffers.wall =
            real_buffer(static_cast<std::size_t>(2 * s.n_ground * s.box_x * s.reduced.n_modes));
    }
    const bool scratch = allocate_scratch(s, Pool::max_threads(), s.buffers);
    return scratch && (!fft || s.spectrum != nullptr) && (!reduced || s.buffers.wall != nullptr);
}

// Box pixels up to the last mask pixel: the rows of the matrix product.
int64_t matrix_rows(const Slab& s) {
    for (int64_t x = s.box_x - 1; x >= 0; --x) {
        const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
        if (span.start != span.end) {
            return x * s.box_y + span.end;
        }
    }
    return 0;
}

// Pass 2's buffers of w, after copy_hierarchical, zeroed (pixels off the mask and the padding
// column of an odd g stay 0): false if memory cannot be had.
bool allocate_dense(const Slab& s, Workspace& w) {
    const int64_t width = dense_width(s);
    const auto entries = static_cast<std::size_t>(std::max<int64_t>(1, s.convolution.rows * width));
    const auto sends =
        static_cast<std::size_t>(std::max<int64_t>(1, sent_size(s.convolution, width)));
    w.dense_in = real_buffer(entries);
    w.dense_out = real_buffer(entries);
    w.sent = real_buffer(sends);
    if (w.dense_in == nullptr || w.dense_out == nullptr || w.sent == nullptr) {
        return false;
    } else {
        std::fill(w.dense_in.get(), w.dense_in.get() + entries, 0.0);
        std::fill(w.dense_out.get(), w.dense_out.get() + entries, 0.0);
        return true;
    }
}

// The HODLR convolution and pass 2's buffers: AK_E_SHAPE as copy_hierarchical, AK_E_MEMORY.
ak_status copy_convolution(const ak_slab_medium& m, Slab& s) {
    const ak_status copied = copy_hierarchical(m, matrix_rows(s), s.convolution);
    if (copied != AK_OK) {
        return copied;
    }
    return allocate_dense(s, s.buffers) ? AK_OK : AK_E_MEMORY;
}

// The box indices of the first `block` mask pixels (Slab block), after copy_convolution: AK_E_SHAPE
// for block < 0, above the mask pixels, with no convolution, or reaching past its first leaf.
ak_status copy_block(const ak_slab_medium& m, Slab& s) {
    if (m.block < 0 || m.block > s.pixels || (m.block > 0 && !s.dense)) {
        return AK_E_SHAPE;
    }
    for (int64_t x = 0; x < s.box_x && std::ssize(s.block) < m.block; ++x) {
        const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
        for (int64_t j = span.start; j < span.end && std::ssize(s.block) < m.block; ++j) {
            s.block.push_back(x * s.box_y + j);
        }
    }
    return s.block.empty() || s.block.back() < s.convolution.leaf ? AK_OK : AK_E_SHAPE;
}

// The columns' plan and weights, which replace the multipliers.
void plan_box(Slab& s) {
    const LitRows rows = rows_of(s);
    s.lit_first = rows.first;
    s.columns = plan_columns(s.box_x, std::max<int64_t>(1, std::ssize(rows.spans))); // 1: no pixel
    s.column_weight = band_weight(s.columns, s.multiplier, s.half);
    s.multiplier = std::vector<double>();
    const int64_t size = s.box_x * s.half;
    for (int64_t l = 0; l < s.reduced.n_levels; ++l) {
        const double* level = s.reduced.multiplier.data() + l * size;
        s.level_weight.push_back(band_weight(s.columns, {level, level + size}, s.half));
    }
    s.reduced.multiplier = std::vector<double>();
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
    if (!s.dense) {
        plan_box(s);
    }
    if (!s.columns.ok) {
        return AK_E_PLAN;
    }
    if (!allocate_buffers(s)) {
        return AK_E_MEMORY;
    }
    if (s.dense) { // no transforms to plan
        const ak_status copied = copy_convolution(m, s);
        return copied != AK_OK ? copied : copy_block(m, s);
    } else if (m.block != 0) {
        return AK_E_SHAPE;
    }
    s.transforms = std::make_unique<BoxTransforms>(
        static_cast<int>(s.box_y), s.buffers.scratch[0].rows.get(), s.spectrum.get());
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
    return std::clamp<int32_t>(ctx.n_threads, 1, static_cast<int32_t>(s.buffers.scratch.size()));
}

bool grow_lanes(Slab& s, int64_t count) {
    while (std::ssize(s.lanes) < count) {
        Workspace w;
        if (!allocate_scratch(s, 1, w) || !allocate_dense(s, w)) {
            return false;
        }
        s.lanes.push_back(std::move(w));
    }
    return true;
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
    const Workspace& buffers;
    const RowWork& work;
    int64_t components;
    bool reduced; // R_l of a reduced slab, not G
};

// ---- the wall's part of R_l (ak_slab_reduction)

// The q values of component c and box row x in the wall buffer's half 0 (input) or 1 (output).
double* wall_row(const Passes& a, int64_t half, int64_t c, int64_t x) {
    const Slab& s = a.slab;
    return a.buffers.wall.get() + ((half * s.n_ground + c) * s.box_x + x) * s.reduced.n_modes;
}

// The products of row x's fields with the modes along y.
void project_row(const Passes& a, int64_t x, const double* rows) {
    const Slab& s = a.slab;
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    for (int64_t c = 0; c < a.components; ++c) {
        const double* f = rows + c * row_stride(s);
        double* out = wall_row(a, 0, c, x);
        for (int64_t b = 0; b < s.reduced.n_modes; ++b) {
            const double* mode = s.reduced.wall_y.data() + b * s.box_y;
            double sum = 0.0;
            for (int64_t j = span.start; j < span.end; ++j) {
                sum += mode[j] * f[j];
            }
            out[b] = sum;
        }
    }
}

// Component c: the modes along x of the projected rows, C_l, and back to rows of y modes.
void wall_component(const Passes& a, int64_t c) {
    const Slab& s = a.slab;
    const int64_t q = s.reduced.n_modes, qq = q * q;
    const double* wall_x = s.reduced.wall_x.data();
    const double* core = s.reduced.wall_core.data() + s.reduced.level[c] * qq * qq;
    std::vector<double> in(static_cast<std::size_t>(qq), 0.0), out(in);
    for (int64_t x = s.lit_first; x < s.lit_first + s.columns.lit; ++x) {
        const double* row = wall_row(a, 0, c, x);
        for (int64_t e = 0; e < qq; ++e) {
            in[e] += wall_x[x * q + e / q] * row[e % q];
        }
    }
    for (int64_t e = 0; e < qq * qq; ++e) {
        out[e / qq] += core[e] * in[e % qq];
    }
    for (int64_t x = s.lit_first; x < s.lit_first + s.columns.lit; ++x) {
        double* row = wall_row(a, 1, c, x);
        std::fill(row, row + q, 0.0);
        for (int64_t e = 0; e < qq; ++e) {
            row[e % q] += wall_x[x * q + e / q] * out[e];
        }
    }
}

// Adds the wall's part to row x's convolved fields, on the mask segment.
void expand_row(const Passes& a, int64_t x, double* rows) {
    const Slab& s = a.slab;
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    for (int64_t c = 0; c < a.components; ++c) {
        double* f = rows + c * row_stride(s);
        const double* in = wall_row(a, 1, c, x);
        for (int64_t b = 0; b < s.reduced.n_modes; ++b) {
            const double* mode = s.reduced.wall_y.data() + b * s.box_y;
            for (int64_t j = span.start; j < span.end; ++j) {
                f[j] += in[b] * mode[j];
            }
        }
    }
}

// Pass 1 of row x, one of the lit rows.
void forward_row(const Passes& a, int64_t x, int32_t thread) {
    const Slab& s = a.slab;
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    if (span.start == span.end) {
        for (int64_t c = 0; c < a.components; ++c) {
            std::memset(spectrum_row(s, c, x), 0, sizeof(fftw_complex) * padded_columns(s.half));
            if (a.reduced) {
                std::fill_n(wall_row(a, 0, c, x), s.reduced.n_modes, 0.0);
            }
        }
        return; // off the cell: a zero row
    }
    double* rows = a.buffers.scratch[static_cast<std::size_t>(thread)].rows.get();
    a.work.fill(x, rows);
    if (a.reduced) {
        project_row(a, x, rows);
    }
    for (int64_t c = 0; c < a.components; ++c) {
        fftw_complex* spectrum = spectrum_row(s, c, x);
        s.transforms->row_forward(rows + c * row_stride(s), spectrum);
        std::memset(spectrum + s.half, 0, sizeof(fftw_complex) * (padded_columns(s.half) - s.half));
    }
}

int64_t band_count(const Slab& s) { return padded_columns(s.half) / BAND_WIDTH; }

// Pass 2, task = component * band_count + band: columns along x, multiplied, back.
void column_band(const Passes& a, ColumnKernels kernels, int64_t task, int32_t thread) {
    const Slab& s = a.slab;
    const int64_t component = task / band_count(s), band = task % band_count(s);
    const std::vector<double>& weight =
        a.reduced ? s.level_weight[static_cast<std::size_t>(s.reduced.level[component])]
                  : s.column_weight;
    fftw_complex* field = spectrum_row(s, component, s.lit_first) + band * BAND_WIDTH;
    convolve_band(s.columns, kernels, weight.data() + band * BAND_WIDTH * s.box_x, field,
                  padded_columns(s.half),
                  a.buffers.scratch[static_cast<std::size_t>(thread)].band.get());
}

// ---- the matrix passes (a HODLR convolution)

// Pass 1 of row x: the fields' mask segment into the pixel-major input, by box pixel. A row
// without mask pixels has none there.
void dense_forward_row(const Passes& a, int64_t x, int32_t thread) {
    const Slab& s = a.slab;
    const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
    if (span.start == span.end) {
        return;
    }
    double* rows = a.buffers.scratch[static_cast<std::size_t>(thread)].rows.get();
    a.work.fill(x, rows);
    const int64_t stride = row_stride(s), width = dense_width(s);
    double* in = a.buffers.dense_in.get() + (x * s.box_y + span.start) * width;
    for (int64_t j = span.start; j < span.end; ++j) {
        for (int64_t c = 0; c < a.components; ++c) {
            in[(j - span.start) * width + c] = rows[c * stride + j];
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
    double* rows = a.buffers.scratch[static_cast<std::size_t>(thread)].rows.get();
    const int64_t stride = row_stride(s), width = dense_width(s);
    const double* out = a.buffers.dense_out.get() + (x * s.box_y + span.start) * width;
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
    double* rows = a.buffers.scratch[static_cast<std::size_t>(thread)].rows.get();
    for (int64_t c = 0; c < a.components; ++c) {
        s.transforms->row_inverse(spectrum_row(s, c, x), rows + c * row_stride(s));
    }
    if (a.reduced) {
        expand_row(a, x, rows);
    }
    a.work.drain(x, rows);
}

} // namespace

void convolve_box(const Slab& s, const Workspace& w, const RowWork& work, int64_t components,
                  int32_t threads, double* stage_ms) {
    const Passes a{s, w, work, components, s.reduced.n_levels > 0 && !work.plain()};
    double ms[AK_SLAB_STAGES];
    Clock::time_point start = Clock::now();
    // the rows from the first to the last with a mask pixel (FFT), else all: dense_* skip the dark
    const int64_t first = s.dense ? 0 : s.lit_first, rows = s.dense ? s.box_x : s.columns.lit;
    parallel_for(rows, threads, ROW_CHUNK, [&a, first](int64_t k, int32_t t) {
        return a.slab.dense ? dense_forward_row(a, first + k, t) : forward_row(a, first + k, t);
    });
    ms[0] = elapsed_ms(start);
    start = Clock::now();
    if (s.dense) {
        const Hierarchical& h = s.convolution;
        const int64_t width = dense_width(s), columns = (components + 1) / 2 * 2;
        const double* in = w.dense_in.get();
        double* sent = w.sent.get();
        parallel_for(static_cast<int64_t>(h.sends.size()), threads, 1,
                     [&](int64_t k, int32_t) { send(h, in, width, columns, sent, k); });
        double* out = w.dense_out.get();
        parallel_for(receive_tasks(h), threads, 1,
                     [&](int64_t k, int32_t) { receive(h, in, sent, width, columns, out, k); });
    } else {
        const ColumnKernels kernels = select_column_kernels();
        parallel_for(components * band_count(s), threads, 1,
                     [&](int64_t k, int32_t t) { column_band(a, kernels, k, t); });
        for (int64_t c = 0; a.reduced && c < components; ++c) {
            wall_component(a, c);
        }
    }
    ms[1] = elapsed_ms(start);
    start = Clock::now();
    parallel_for(rows, threads, ROW_CHUNK, [&a, first](int64_t k, int32_t t) {
        return a.slab.dense ? dense_inverse_row(a, first + k, t) : inverse_row(a, first + k, t);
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

extern "C" AK_EXPORT ak_status ak_slab_set_tables(ak_slab slab, const double* generator) {
    try {
        const std::shared_ptr<Slab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        std::lock_guard<std::mutex> hold(found->busy);
        const ak_status status = set_generator(*found, generator);
        if (status == AK_OK) {
            found->drives.clear(); // formed again from the new S by the next solve
            found->drives_thermal.clear();
        }
        return status;
    } catch (...) { // std::bad_alloc, or std::system_error from the lock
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
        convolve_box(*found, found->buffers, rows, found->n_ground, apply_threads(*found, *ctx),
                     stage_ms);
        return AK_OK;
    } catch (...) { // a pool thread that cannot start
        return AK_E_MEMORY;
    }
}
