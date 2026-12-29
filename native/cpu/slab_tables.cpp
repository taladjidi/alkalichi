// Host side of the tier-2 plane slab shared by _alkalichi_cpu and _alkalichi_cuda (slab_tables.h).
#include "slab_tables.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "checks.h"
#include "pool.h"
#include "slab_pixel.h"
#include "small.h"

namespace {

constexpr int64_t BLOCK_CHUNK = 8; // g x g inverses per pool task in invert_window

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

// n_defect_nodes as the defect mode takes it; false for an unknown mode.
bool mode_valid(const ak_slab_medium& m) {
    switch (m.defect_mode) {
    case AK_DEFECT_INTERPOLATE:
        return m.n_defect_nodes >= 1;
    case AK_DEFECT_WEIGHTS:
        return m.n_defect_nodes >= 1 && terms_valid(m);
    case AK_DEFECT_LISTED:
        return m.n_defect_nodes == 1;
    default:
        return false;
    }
}

ak_status check_medium(const ak_slab_medium& m, bool accepts_dense) {
    if (!mode_valid(m)) {
        return AK_E_SHAPE;
    }
    const bool weighted = m.defect_mode == AK_DEFECT_WEIGHTS;
    const bool grid = m.defect_mode != AK_DEFECT_LISTED;    // the nodes' intensities are read
    const bool defect = m.n_defect_nodes != 1 && !weighted; // its nodes are read
    const bool fft = m.convolution == nullptr;              // the multiplier is read
    if (m.mask == nullptr || (fft && m.multiplier == nullptr) || (grid && m.nodes == nullptr) ||
        m.generator == nullptr || m.outside == nullptr || (defect && m.defect_nodes == nullptr) ||
        (!accepts_dense && (!fft || m.weight != nullptr))) {
        return AK_E_ARG;
    }
    if (!aligned(m.mask) || (fft && !aligned(m.multiplier)) || (grid && !aligned(m.nodes)) ||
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
    const bool tables = m.n_velocity >= 1 && m.n_ground >= 1 && m.n_ground <= MAX_GROUND;
    const bool nodes = grid ? m.n_nodes >= 2 && nodes_valid(m.nodes, m.n_nodes) : m.n_nodes >= 1;
    return box && window && tables && nodes ? AK_OK : AK_E_SHAPE;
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
// generator): [V][n_nodes][n_defect][g][g] column-major blocks, flat node k = i n_defect + j. On
// the pool: a trapped two-beam table is some 100 MB, replaced at every evaluation of its closure.
void copy_generator(const double* generator, SlabTables& s) {
    const int64_t gg = s.n_ground * s.n_ground, n_k = s.n_nodes * s.n_defect;
    s.generator.resize(static_cast<std::size_t>(s.n_velocity * n_k * gg));
    parallel_for(s.n_velocity, Pool::physical_cores(), 1, [&](int64_t v, int32_t) {
        for (int64_t k = 0; k < n_k; ++k) {
            transpose_block(s.n_ground, generator + (k * s.n_velocity + v) * gg,
                            s.generator.data() + (v * n_k + k) * gg);
        }
    });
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
    s.listed = m.defect_mode == AK_DEFECT_LISTED;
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

// The four nodes of window pixel w on a class table of g x g blocks.
Corners<double> window_corners(const SlabTables& s, const WindowLookup& window, const double* table,
                               int64_t w) {
    const int64_t gg = s.n_ground * s.n_ground;
    if (s.listed) {
        return listed(table, gg, window.index + CORNERS * w, window.defect + CORNERS * w);
    } else {
        return bilinear(table + window.index[w] * gg, s.n_defect * gg, gg, window.weight[w],
                        window.defect[w]);
    }
}

// dst = (1 - tau S)^-1 of window pixel w, S interpolated from the class table `generator`.
void invert_pixel(const SlabTables& s, const double* generator, double tau,
                  const WindowLookup& window, int64_t w, double* dst) {
    const int64_t gg = s.n_ground * s.n_ground;
    const Corners<double> rate = window_corners(s, window, generator, w);
    double interpolated[MAX_GROUND * MAX_GROUND];
    for (int64_t e = 0; e < gg; ++e) {
        interpolated[e] = interpolate(rate, e);
    }
    invert_block(s.n_ground, tau, interpolated, dst);
}

} // namespace

void node_drive(const SlabTables& s, const double* thermal, int64_t v, int64_t k, double* d) {
    const int64_t g = s.n_ground, gg = g * g;
    const double* outside = s.outside.data() + v * gg;
    const double* a = s.generator.data() + (v * s.n_nodes * s.n_defect + k) * gg;
    std::fill(d, d + g, 0.0);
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

namespace {

// set_generator of a slab of listed nodes without nodes: the whole table, of `count` nodes.
ak_status replace_generator(SlabTables& s, const double* generator, int64_t count) {
    if (count < 1 || count > std::numeric_limits<int32_t>::max()) {
        return AK_E_SHAPE;
    }
    s.prepared = false;
    s.n_nodes = count;
    s.drives.clear();
    s.drives_thermal.clear();
    copy_generator(generator, s);
    return AK_OK;
}

} // namespace

ak_status set_generator(SlabTables& s, const double* generator, const int64_t* nodes,
                        int64_t count) {
    if (generator == nullptr || (nodes == nullptr && !s.listed)) {
        return AK_E_ARG;
    } else if (!aligned(generator) || !aligned(nodes)) {
        return AK_E_ALIGN;
    } else if (s.reduced.n_levels > 0 || count < 0) {
        return AK_E_SHAPE;
    } else if (nodes == nullptr) {
        return replace_generator(s, generator, count);
    }
    const int64_t g = s.n_ground, gg = g * g, n_k = s.n_nodes * s.n_defect;
    if (!std::all_of(nodes, nodes + count, [n_k](int64_t k) { return k >= 0 && k < n_k; })) {
        return AK_E_SHAPE;
    }
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        for (int64_t j = 0; j < count; ++j) {
            const int64_t at = v * n_k + nodes[j];
            transpose_block(g, generator + (j * s.n_velocity + v) * gg,
                            s.generator.data() + at * gg);
            if (!s.drives.empty()) {
                node_drive(s, s.drives_thermal.data(), v, nodes[j], s.drives.data() + at * g);
            }
        }
    }
    if (s.drives.empty()) {
        s.drives_thermal.clear(); // a device's own drives are formed again on this sign
    }
    s.prepared = false;
    return AK_OK;
}

int64_t intensity_axes(const SlabTables& s) {
    if (s.listed) {
        return 2 * CORNERS;
    } else if (s.weights) {
        return 1 + 2 * s.n_defect;
    } else {
        return s.n_defect > 1 ? 2 : 1;
    }
}

ak_status check_listed(const SlabTables& s, const double* intensity, int64_t pixels) {
    const auto last = static_cast<double>(s.n_nodes - 1);
    const int64_t entries = s.listed ? CORNERS * pixels : 0;
    const bool valid = std::all_of(intensity, intensity + entries,
                                   [last](double k) { return k >= 0.0 && k <= last; });
    return valid ? AK_OK : AK_E_SHAPE;
}

void number_cells(SlabTables& s, const int32_t* index) {
    const int64_t pixels = s.window_x * s.window_y, key_size = s.listed ? CORNERS : 1;
    // the cells of each first node, chained: the last one found, then next[cell]
    std::vector<int32_t> last(static_cast<std::size_t>(s.n_nodes * s.n_defect), -1), next;
    PixelCells& cells = s.cells;
    cells.cell.resize(static_cast<std::size_t>(pixels));
    cells.first.clear();
    for (int64_t w = 0; w < pixels; ++w) {
        const int32_t* key = index + key_size * w;
        int32_t& head = last[static_cast<std::size_t>(key[0])];
        int32_t c = head;
        while (c >= 0 && !std::equal(key, key + key_size, index + key_size * cells.first[c])) {
            c = next[c];
        }
        if (c < 0) {
            c = static_cast<int32_t>(next.size());
            next.push_back(head);
            cells.first.push_back(static_cast<int32_t>(w));
            head = c;
        }
        cells.cell[w] = c;
    }
}

std::vector<int64_t> window_nodes(const SlabTables& s, const std::vector<int32_t>& node_index) {
    std::vector<uint8_t> touched(static_cast<std::size_t>(s.n_nodes * s.n_defect), 0);
    const int64_t next_i = s.n_defect, next_k = s.n_defect > 1 ? 1 : 0;
    for (const int32_t b : node_index) {
        if (s.listed) {
            touched[static_cast<std::size_t>(b)] = 1;
        } else if (s.weights) { // b = i n_defect: the bases k < n_base of nodes i and i + 1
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
    std::vector<uint8_t> poor(s.cells.first.size()); // per cell
    std::vector<int64_t> exact;                      // the window pixel of each block
    for (std::size_t c = 0; c < poor.size(); ++c) {
        const int64_t w = s.cells.first[c];
        poor[c] = poor_cell<0>(s.n_ground, window_corners(s, window, generator, w),
                               window_corners(s, window, inverse, w), tau);
    }
    out.slot.assign(static_cast<std::size_t>(pixels), -1);
    for (int64_t w = 0; w < pixels; ++w) {
        if (poor[static_cast<std::size_t>(s.cells.cell[w])] != 0) {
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
    if (!s.listed) {
        s.nodes.assign(m.nodes, m.nodes + s.n_nodes);
    }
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
    const int64_t g = s.n_ground, nodes = s.n_nodes * s.n_defect;
    std::vector<double> table(static_cast<std::size_t>(s.n_velocity * nodes * g), 0.0);
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        for (int64_t k = 0; k < nodes; ++k) { // node index i n_defect + k
            node_drive(s, thermal, v, k, table.data() + (v * nodes + k) * g);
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
        std::vector<double> table = drive_table(s, thermal);
        s.drives.clear(); // no drives under a changed drives_thermal if the assignment throws
        s.drives_thermal.assign(thermal, thermal + s.n_ground);
        s.drives = std::move(table);
    }
    return s.drives;
}

std::vector<double> side_by_side(const SlabTables& s, const ak_slab_problem& p, int32_t threads) {
    const int64_t row = s.n_velocity * s.n_ground, table = s.n_nodes * row;
    std::vector<double> out(static_cast<std::size_t>(2 * p.n_readouts * table));
    parallel_for(s.n_nodes, threads, 1, [&](int64_t i, int32_t) {
        for (int64_t r = 0; r < p.n_readouts; ++r) {
            const int64_t first = r - r % READOUTS_PER_PASS;
            const int64_t n = std::min<int64_t>(READOUTS_PER_PASS, p.n_readouts - first);
            const double* from = p.readout + 2 * (r * table + i * row);
            double* to = out.data() + 2 * (first * table + i * row * n + r - first);
            for (int64_t e = 0; e < row; ++e) {
                to[2 * e * n] = from[2 * e];
                to[2 * e * n + 1] = from[2 * e + 1];
            }
        }
    });
    return out;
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
    if (s.weights) { // shortcut: no fine readout of it (backend.h ak_slab_fine)
        return AK_E_SHAPE;
    }
    if (fine->first_x < 0 || fine->first_y < 0 || fine->window_x < 1 || fine->window_y < 1 ||
        fine->first_x + fine->window_x > s.window_x ||
        fine->first_y + fine->window_y > s.window_y) {
        return AK_E_SHAPE;
    }
    const int64_t rows = fine->factor_x * fine->window_x;
    const int64_t columns = fine->factor_y * fine->window_y;
    for (int64_t u = 0; u < rows; ++u) {
        const int64_t start = fine->runs[2 * u], end = fine->runs[2 * u + 1];
        if (start < 0 || start > end || end > columns) {
            return AK_E_SHAPE;
        }
    }
    return AK_OK;
}
