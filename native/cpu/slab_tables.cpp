// Host side of the tier-2 plane slab shared by _alkalichi_cpu and _alkalichi_cuda (slab_tables.h).
#include "slab_tables.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

#include "checks.h"
#include "pool.h"
#include "slab_pixel.h"
#include "small.h"

namespace {

constexpr int64_t BLOCK_CHUNK = 8; // g x g inverses per pool task in invert_window
// Largest |(1 - tau S) M - 1|_F of an interpolated M at its cell's midpoint (invert_pixels). GMRES
// steps with M exact above 0.3 equal those with M exact everywhere within 4 % on seven two-beam
// slabs, 0 to 7 % of the pixels exact; above 0.1, up to 21 % for no fewer steps.
constexpr double POOR_INVERSE = 0.3;
constexpr double MIDPOINT = 0.5;

// 0 = I_0 < I_1 < ... < I_(n-1) finite, as pumping.py interpolation_weights assumes; NaN fails.
bool nodes_valid(const double* nodes, int64_t n_nodes) {
    bool valid = nodes[0] == 0.0 && std::isfinite(nodes[n_nodes - 1]);
    for (int64_t k = 1; k < n_nodes; ++k) {
        valid = valid && nodes[k] > nodes[k - 1];
    }
    return valid;
}

// AK_DEFECT_WEIGHTS's shape: K in [1, AK_SLAB_MAX_TERMS] terms, n_base in [1, K].
bool terms_valid(const ak_slab_medium& m) {
    return m.n_defect_nodes <= AK_SLAB_MAX_TERMS && m.n_base >= 1 && m.n_base <= m.n_defect_nodes;
}

ak_status check_medium(const ak_slab_medium& m, bool accepts_dense) {
    const bool weighted = m.defect_mode == AK_DEFECT_WEIGHTS;
    if (m.n_defect_nodes < 1 || (m.defect_mode != AK_DEFECT_INTERPOLATE && !weighted) ||
        (weighted && !terms_valid(m))) {
        return AK_E_SHAPE;
    }
    const bool defect = m.n_defect_nodes != 1 && !weighted; // its nodes are read
    const bool fft = m.convolution == nullptr;              // the multiplier is read
    if (m.mask == nullptr || (fft && m.multiplier == nullptr) || m.nodes == nullptr ||
        m.generator == nullptr || m.outside == nullptr || (defect && m.defect_nodes == nullptr) ||
        (!accepts_dense && (!fft || m.weight != nullptr))) {
        return AK_E_ARG;
    }
    if (!aligned(m.mask) || (fft && !aligned(m.multiplier)) || !aligned(m.nodes) ||
        !aligned(m.generator) || !aligned(m.outside) || (defect && !aligned(m.defect_nodes)) ||
        !aligned(m.convolution) || !aligned(m.weight)) {
        return AK_E_ALIGN;
    }
    if (defect && (m.n_defect_nodes < 2 || !nodes_valid(m.defect_nodes, m.n_defect_nodes))) {
        return AK_E_SHAPE;
    }
    const bool box = m.box_x >= 1 && m.box_y >= 1;
    const bool window = m.window_x >= 1 && m.window_y >= 1 && m.offset_x >= 0 && m.offset_y >= 0 &&
                        int64_t{m.offset_x} + m.window_x <= m.box_x &&
                        int64_t{m.offset_y} + m.window_y <= m.box_y;
    const bool tables =
        m.n_velocity >= 1 && m.n_ground >= 1 && m.n_ground <= MAX_GROUND && m.n_nodes >= 2;
    return box && window && tables && nodes_valid(m.nodes, m.n_nodes) ? AK_OK : AK_E_SHAPE;
}

// ak_slab_medium's reduction, once check_medium has passed.
ak_status check_reduction(const ak_slab_medium& m, bool accepted) {
    const ak_slab_reduction& r = *m.reduction;
    if (!accepted || m.convolution != nullptr || m.defect_mode != AK_DEFECT_INTERPOLATE ||
        m.n_ground >= MAX_GROUND || r.n_levels < 1 || r.n_modes < 1) {
        return AK_E_SHAPE;
    }
    if (r.level == nullptr || r.multiplier == nullptr || r.wall_x == nullptr ||
        r.wall_y == nullptr || r.wall_core == nullptr || r.drive == nullptr) {
        return AK_E_ARG;
    }
    if (!aligned(r.level) || !aligned(r.multiplier) || !aligned(r.wall_x) || !aligned(r.wall_y) ||
        !aligned(r.wall_core) || !aligned(r.drive)) {
        return AK_E_ALIGN;
    }
    const bool levels = std::all_of(r.level, r.level + m.n_ground,
                                    [&r](int32_t l) { return l >= 0 && l < r.n_levels; });
    return levels ? AK_OK : AK_E_SHAPE;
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

ak_status mask_spans(const double* mask, SlabTables& s) {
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

// s.generator from S at the nodes [n_nodes][n_defect][V][g][g] row-major (ak_slab_medium
// generator): [V][n_nodes][n_defect][g][g] column-major blocks, flat node k = i n_defect + j.
void copy_generator(const double* generator, SlabTables& s) {
    const int64_t gg = s.n_ground * s.n_ground, n_k = s.n_nodes * s.n_defect;
    s.generator.resize(static_cast<std::size_t>(s.n_velocity * n_k * gg));
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        for (int64_t k = 0; k < n_k; ++k) {
            transpose_block(s.n_ground, generator + (k * s.n_velocity + v) * gg,
                            s.generator.data() + (v * n_k + k) * gg);
        }
    }
}

// S0 [V][g][g] row-major -> column-major, after the generator (copy_generator).
void copy_tables(const ak_slab_medium& m, SlabTables& s) {
    const int64_t gg = s.n_ground * s.n_ground;
    copy_generator(m.generator, s);
    s.outside.resize(static_cast<std::size_t>(s.n_velocity * gg));
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        transpose_block(s.n_ground, m.outside + v * gg, s.outside.data() + v * gg);
    }
}

// `count` multipliers [count][Bx][half] times 1 / (Bx By).
std::vector<double> scaled_multipliers(const double* multiplier, int64_t count,
                                       const SlabTables& s) {
    const double scale = 1.0 / (static_cast<double>(s.box_x) * static_cast<double>(s.box_y));
    std::vector<double> scaled(static_cast<std::size_t>(count * s.box_x * s.half));
    for (std::size_t i = 0; i < scaled.size(); ++i) {
        scaled[i] = scale * multiplier[i];
    }
    return scaled;
}

// The drives [nodes][V][g] of a reduction, class-major as drive_table.
std::vector<double> class_major_drive(const double* drive, const SlabTables& s) {
    const int64_t g = s.n_ground, n_k = s.n_nodes * s.n_defect;
    std::vector<double> table(static_cast<std::size_t>(s.n_velocity * n_k * g));
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        for (int64_t k = 0; k < n_k; ++k) {
            const double* row = drive + (k * s.n_velocity + v) * g;
            std::copy(row, row + g, table.data() + (v * n_k + k) * g);
        }
    }
    return table;
}

void copy_reduction(const ak_slab_reduction& r, SlabTables& s) {
    ReducedTables& t = s.reduced;
    const int64_t q = r.n_modes;
    t.n_levels = r.n_levels;
    t.n_modes = q;
    t.level.assign(r.level, r.level + s.n_ground);
    t.multiplier = scaled_multipliers(r.multiplier, r.n_levels, s);
    t.wall_x.assign(r.wall_x, r.wall_x + s.box_x * q);
    t.wall_y.resize(static_cast<std::size_t>(q * s.box_y));
    for (int64_t y = 0; y < s.box_y; ++y) {
        for (int64_t b = 0; b < q; ++b) {
            t.wall_y[static_cast<std::size_t>(b * s.box_y + y)] = r.wall_y[y * q + b];
        }
    }
    t.wall_core.assign(r.wall_core, r.wall_core + r.n_levels * q * q * q * q);
    t.drive = class_major_drive(r.drive, s);
    s.n_table = s.n_ground + 1;
}

void set_sizes(const ak_slab_medium& m, SlabTables& s) {
    s.box_x = m.box_x;
    s.box_y = m.box_y;
    s.half = m.box_y / 2 + 1;
    s.window_x = m.window_x;
    s.window_y = m.window_y;
    s.offset_x = m.offset_x;
    s.offset_y = m.offset_y;
    s.n_velocity = m.n_velocity;
    s.n_ground = m.n_ground;
    s.n_table = m.n_ground;
    s.n_nodes = m.n_nodes;
    s.n_defect = m.n_defect_nodes;
    s.weights = m.defect_mode == AK_DEFECT_WEIGHTS;
    s.n_base = s.weights ? m.n_base : s.n_defect;
    s.rate = m.rate;
}

// dst = (1 - tau S)^-1 of the column-major g x g block src (LU with partial pivoting); NaN if
// 1 - tau S is exactly singular.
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

// |(1 - tau S) M - 1|_F with S and M interpolated at the midpoint of the cell of flat node `node`,
// from class tables of S and of M at the nodes.
double midpoint_error(const SlabTables& s, const double* generator, const double* inverse,
                      double tau, int64_t node) {
    const int64_t g = s.n_ground, gg = g * g, along = s.n_defect * gg;
    const Corners<double> rate{generator + node * gg, along, gg, MIDPOINT, MIDPOINT};
    const Corners<double> m{inverse + node * gg, along, gg, MIDPOINT, MIDPOINT};
    double column[MAX_GROUND], pumped[MAX_GROUND];
    double squares = 0.0;
    for (int64_t j = 0; j < g; ++j) {
        for (int64_t i = 0; i < g; ++i) {
            column[i] = interpolate(m, j * g + i);
        }
        matvec_bilinear<0>(g, rate, column, pumped);
        for (int64_t i = 0; i < g; ++i) {
            const double error = column[i] - tau * pumped[i] - (i == j ? 1.0 : 0.0);
            squares += error * error;
        }
    }
    return std::sqrt(squares);
}

// dst = (1 - tau S)^-1 of window pixel w, S interpolated from the class table `generator`.
void invert_pixel(const SlabTables& s, const double* generator, double tau,
                  const WindowLookup& window, int64_t w, double* dst) {
    const int64_t gg = s.n_ground * s.n_ground;
    const Corners<double> rate{generator + window.index[w] * gg, s.n_defect * gg, gg,
                               window.weight[w], window.defect[w]};
    double interpolated[MAX_GROUND * MAX_GROUND];
    for (int64_t e = 0; e < gg; ++e) {
        interpolated[e] = interpolate(rate, e);
    }
    invert_block(s.n_ground, tau, interpolated, dst);
}

} // namespace

ak_status set_generator(SlabTables& s, const double* generator) {
    if (generator == nullptr) {
        return AK_E_ARG;
    } else if (!aligned(generator)) {
        return AK_E_ALIGN;
    } else if (s.reduced.n_levels > 0) {
        return AK_E_SHAPE;
    } else {
        copy_generator(generator, s);
        s.drives.clear(); // formed again from the new S by the next solve
        s.drives_thermal.clear();
        s.prepared = false;
        return AK_OK;
    }
}

std::vector<int64_t> window_nodes(const SlabTables& s, const std::vector<int32_t>& node_index) {
    std::vector<uint8_t> touched(static_cast<std::size_t>(s.n_nodes * s.n_defect), 0);
    const int64_t next_i = s.n_defect, next_k = s.n_defect > 1 ? 1 : 0;
    for (const int32_t b : node_index) {
        if (s.weights) { // b = i n_defect: the bases k < n_base of nodes i and i + 1
            for (int64_t k = 0; k < s.n_base; ++k) {
                touched[static_cast<std::size_t>(b + k)] = 1;
                touched[static_cast<std::size_t>(b + next_i + k)] = 1;
            }
        } else {
            for (const int64_t corner : {int64_t{0}, next_i, next_k, next_i + next_k}) {
                touched[static_cast<std::size_t>(b + corner)] = 1;
            }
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

void invert_window(SlabTables& s, double tau, const std::vector<int64_t>& window, int32_t threads) {
    const int64_t g = s.n_ground, gg = g * g, nodes = s.n_nodes * s.n_defect;
    const auto count = static_cast<int64_t>(window.size());
    s.inverse.resize(s.generator.size());
    s.inverse_outside.resize(s.outside.size());
    const double* generator = s.generator.data();
    double* inverse = s.inverse.data();
    const int64_t* node = window.data();
    parallel_for(s.n_velocity * count, threads, BLOCK_CHUNK, [=](int64_t t, int32_t) {
        const int64_t b = t / count * nodes + node[t % count]; // class t / count
        invert_block(g, tau, generator + b * gg, inverse + b * gg);
    });
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        invert_block(g, tau, s.outside.data() + v * gg, s.inverse_outside.data() + v * gg);
    }
}

void invert_pixels(const SlabTables& s, int64_t v, double tau, const WindowLookup& window,
                   int32_t threads, PixelInverses& out) {
    const int64_t gg = s.n_ground * s.n_ground, pixels = s.window_x * s.window_y;
    const double* generator = s.generator.data() + v * class_block(s);
    const double* inverse = s.inverse.data() + v * class_block(s);
    std::vector<std::optional<bool>> poor(static_cast<std::size_t>(s.n_nodes * s.n_defect));
    std::vector<int64_t> exact; // the window pixel of each block
    out.slot.assign(static_cast<std::size_t>(pixels), -1);
    for (int64_t w = 0; w < pixels; ++w) {
        std::optional<bool>& cell = poor[static_cast<std::size_t>(window.index[w])];
        if (!cell.has_value()) { // a NaN error is poor
            cell = !(midpoint_error(s, generator, inverse, tau, window.index[w]) <= POOR_INVERSE);
        }
        if (*cell) {
            out.slot[static_cast<std::size_t>(w)] = static_cast<int32_t>(exact.size());
            exact.push_back(w);
        }
    }
    out.count = std::ssize(exact);
    if (std::ssize(out.blocks) < out.count * gg) {
        out.blocks.resize(static_cast<std::size_t>(out.count * gg));
    }
    double* blocks = out.blocks.data();
    parallel_for(out.count, threads, BLOCK_CHUNK, [&](int64_t b, int32_t) {
        invert_pixel(s, generator, tau, window, exact[static_cast<std::size_t>(b)],
                     blocks + b * gg);
    });
}

ak_status build_tables(const ak_slab_medium& m, SlabTables& s, bool accepts_dense,
                       bool accepts_reduction) {
    const ak_status checked = check_medium(m, accepts_dense);
    if (checked != AK_OK) {
        return checked;
    }
    const ak_status reduction =
        m.reduction == nullptr ? AK_OK : check_reduction(m, accepts_reduction);
    if (reduction != AK_OK) {
        return reduction;
    }
    set_sizes(m, s);
    const ak_status spans = mask_spans(m.mask, s);
    if (spans != AK_OK) {
        return spans;
    }
    if (m.convolution == nullptr) {
        s.multiplier = scaled_multipliers(m.multiplier, 1, s);
    }
    copy_tables(m, s);
    if (m.reduction != nullptr) {
        copy_reduction(*m.reduction, s);
    }
    s.nodes.assign(m.nodes, m.nodes + s.n_nodes);
    if (s.n_defect > 1 && !s.weights) {
        s.defect_nodes.assign(m.defect_nodes, m.defect_nodes + s.n_defect);
    }
    return AK_OK;
}

ak_status check_problem(const ak_slab_problem* p, const double* initial, const double* deviation,
                        const double* chi, const ak_slab_report* report) {
    if (p == nullptr || deviation == nullptr || chi == nullptr || report == nullptr ||
        p->intensity == nullptr || p->thermal == nullptr || p->readout == nullptr ||
        p->trace == nullptr) {
        return AK_E_ARG;
    }
    if (p->restart < 1 || p->restart > AK_SLAB_MAX_RESTART || p->max_restarts < 0 ||
        p->n_readouts < 1) {
        return AK_E_ARG;
    }
    const bool all_aligned = aligned(p->intensity) && aligned(p->thermal) && aligned(p->readout) &&
                             aligned(p->trace) && aligned(initial) && aligned(deviation) &&
                             aligned(chi) && aligned(report);
    return all_aligned ? AK_OK : AK_E_ALIGN;
}

std::vector<int32_t> box_indices(const SlabTables& s) {
    std::vector<int32_t> box;
    box.reserve(static_cast<std::size_t>(s.pixels));
    for (int64_t x = 0; x < s.box_x; ++x) {
        const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
        for (int64_t j = span.start; j < span.end; ++j) {
            box.push_back(static_cast<int32_t>(x * s.box_y + j));
        }
    }
    return box;
}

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

std::vector<double> drive_table(const SlabTables& s, const double* thermal) {
    const int64_t g = s.n_ground, gg = g * g, nodes = s.n_nodes * s.n_defect;
    std::vector<double> table(static_cast<std::size_t>(s.n_velocity * nodes * g), 0.0);
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        const double* outside = s.outside.data() + v * gg;
        for (int64_t k = 0; k < nodes; ++k) { // node index i n_defect + k
            const double* a = s.generator.data() + (v * nodes + k) * gg;
            double* d = table.data() + (v * nodes + k) * g;
            if (k % s.n_defect < s.n_base) {
                for (int64_t h = 0; h < g; ++h) {
                    for (int64_t c = 0; c < g; ++c) {
                        d[c] += (a[h * g + c] - outside[h * g + c]) * thermal[h];
                    }
                }
            } else { // a slope term (AK_DEFECT_WEIGHTS)
                for (int64_t h = 0; h < g; ++h) {
                    for (int64_t c = 0; c < g; ++c) {
                        d[c] += a[h * g + c] * thermal[h];
                    }
                }
            }
        }
    }
    return table;
}

const std::vector<double>& slab_drives(SlabTables& s, const double* thermal) {
    if (s.reduced.n_levels > 0) {
        return s.reduced.drive;
    }
    if (!std::equal(s.drives_thermal.begin(), s.drives_thermal.end(), thermal) ||
        s.drives.empty()) {
        s.drives = drive_table(s, thermal);
        s.drives_thermal.assign(thermal, thermal + s.n_ground);
    }
    return s.drives;
}

ak_status check_apply(const SlabTables& s, int32_t velocity, const double* y, const double* out,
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

ak_status check_fine(const SlabTables& s, const ak_slab_fine* fine, const double* deviation,
                     const double* chi) {
    if (fine == nullptr || deviation == nullptr || chi == nullptr || fine->intensity == nullptr ||
        fine->runs == nullptr || fine->thermal == nullptr || fine->readout == nullptr ||
        fine->trace == nullptr || fine->factor_x < 1 || fine->factor_y < 1 ||
        fine->n_readouts < 1) {
        return AK_E_ARG;
    }
    if (!(aligned(fine->intensity) && aligned(fine->thermal) && aligned(fine->readout) &&
          aligned(fine->trace) && aligned(deviation) && aligned(chi))) {
        return AK_E_ALIGN;
    }
    if (s.weights) { // shortcut: no fine readout of term weights yet (backend.h ak_slab_fine)
        return AK_E_SHAPE;
    }
    const int64_t rows = fine->factor_x * s.window_x, columns = fine->factor_y * s.window_y;
    for (int64_t u = 0; u < rows; ++u) {
        const int64_t start = fine->runs[2 * u], end = fine->runs[2 * u + 1];
        if (start < 0 || start > end || end > columns) {
            return AK_E_SHAPE;
        }
    }
    return AK_OK;
}
