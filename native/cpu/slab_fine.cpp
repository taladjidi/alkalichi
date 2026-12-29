// Fine readout of a coarse tier-2 plane slab (ak_slab_fine_chi in backend.h): the coarse deviation
// interpolated to each fine pixel and chi read out there, in one pass that never stores the fine
// deviation. A pool task takes one fine row and COLUMN_CHUNK coarse columns: it interpolates the
// FINE_TAPS stencil rows along x into a tile of the chunk's columns and FINE_TAPS - 1 more, then
// each fine pixel along y from the tile into V g doubles and reads chi of every readout table
// out (chi_pixel, stride 1; of four nodes a pixel its Corners overload).
// Only taps on the cell mask enter, each axis at the order they allow (slab_fine.h).
#include <algorithm>
#include <vector>

#include "export.h"
#include "pool.h"
#include "slab.h"
#include "slab_fine.h"
#include "slab_pixel.h"

namespace {

// Coarse window columns per pool task: the tile is (COLUMN_CHUNK + FINE_TAPS - 1) x V g doubles,
// 27 KiB at V g = 95, within a 128 KiB L1 (Apple M-series performance cores).
constexpr int64_t COLUMN_CHUNK = 32;

// The arguments of one ak_slab_fine_chi pass.
struct FinePass {
    const Slab& s;
    const ak_slab_fine& fine;
    const double* deviation; // [V][g][P]
    double* chi;             // [n_readouts][fx Wx][fy Wy] complex interleaved
    int64_t fine_y;          // fy Wy
    int64_t fine_pixels;     // fx Wx fy Wy: the stride of the intensity axes and the chi planes
    int64_t table;           // entries n_nodes n_defect V n_table of one readout table
    int64_t n_chunks;        // column chunks per fine row
    int64_t scratch;         // doubles per thread: the tile, one pixel's V g and its readout_row
};

// tile[jj][e] = sum_k wx_k delta_e(box row sx.box[k], box column of coarse window column
// first + FINE_FIRST + jj, wrapped), the Lagrange weights of the rows on the mask in that column
// (lagrange_weights); valid[jj] = 1 if any is, else the tile row is 0 and valid[jj] = 0. Taps of
// weight 0 are skipped, so that factor 1 reads the deviation unchanged.
void fill_tile(const Slab& s, const FineStencil& sx, const double* deviation, int64_t first,
               int64_t n, double* tile, unsigned char* valid) {
    const int64_t n_e = s.n_velocity * s.n_ground;
    for (int64_t jj = 0; jj < n; ++jj) {
        const int64_t column = wrap_index(s.offset_y + first + FINE_FIRST + jj, s.box_y);
        int64_t tap[FINE_TAPS];
        unsigned bits = 0U;
        for (int k = 0; k < FINE_TAPS; ++k) {
            tap[k] = fine_tap(s.rows[static_cast<std::size_t>(sx.box[k])], column);
            bits |= tap[k] >= 0 ? 1U << k : 0U;
        }
        double wx[FINE_TAPS];
        lagrange_weights(sx.t, bits, wx);
        double* row = tile + jj * n_e;
        std::fill(row, row + n_e, 0.0);
        for (int k = 0; k < FINE_TAPS; ++k) {
            if (wx[k] != 0.0) {
                const double w = wx[k];
                const double* source = deviation + tap[k];
                for (int64_t e = 0; e < n_e; ++e) {
                    row[e] += w * source[e * s.pixels];
                }
            }
        }
        valid[jj] = bits != 0U ? 1 : 0;
    }
}

// delta[e] = sum_k wy_k tile[column + k][e], wy the Lagrange weights at t of the tile columns
// that had a tap on the mask; taps of weight 0 skipped.
void interpolate_column(const double* tile, const unsigned char* valid, int64_t n_e, int64_t column,
                        double t, double* delta) {
    unsigned bits = 0U;
    for (int k = 0; k < FINE_TAPS; ++k) {
        bits |= valid[column + k] != 0 ? 1U << k : 0U;
    }
    double wy[FINE_TAPS];
    lagrange_weights(t, bits, wy);
    std::fill(delta, delta + n_e, 0.0);
    for (int k = 0; k < FINE_TAPS; ++k) {
        const double* row = tile + (column + k) * n_e;
        const double w = wy[k];
        // else: no tap of this column on the mask, or a zero weight: adds nothing
        if (w != 0.0) {
            for (int64_t e = 0; e < n_e; ++e) {
                delta[e] += w * row[e];
            }
        }
    }
}

// chi of fine pixel `pixel` of a slab of two intensity axes or of listed nodes from its deviation
// (null off the fine mask) for every readout table: the rows of its four nodes (corner_nodes).
void read_corners(const FinePass& f, int64_t pixel, const double* delta) {
    const Slab& s = f.s;
    const int64_t g = s.n_table, n_v = s.n_velocity, n_e = n_v * g;
    int32_t node[CORNERS];
    double weight[CORNERS];
    corner_nodes(s.nodes.data(), s.n_nodes, s.defect_nodes.data(), s.n_defect, s.listed,
                 f.fine.intensity, f.fine_pixels, pixel, node, weight);
    const Corners<double> trace = listed(f.fine.trace, n_e, node, weight);
    for (int64_t r = 0; r < f.fine.n_readouts; ++r) {
        const Corners<double> rows = listed(f.fine.readout + AK_COMPLEX_PARTS * r * f.table,
                                            AK_COMPLEX_PARTS * n_e, node, weight);
        chi_pixel(g, n_v, 1, f.fine.thermal, rows, trace, delta,
                  f.chi + 2 * (r * f.fine_pixels + pixel));
    }
}

// chi of fine pixel `pixel` of a slab of one intensity axis, as read_corners. The first
// table's call stands alone, in the form of chi_readout's (slab_operator.cpp), so that factor 1
// gives its chi bit for bit under -ffp-contract=fast: one loop over every table did not (1 ulp).
void read_pixel(const FinePass& f, int64_t pixel, const double* delta) {
    const Slab& s = f.s;
    const int64_t n_e = s.n_velocity * s.n_table;
    int32_t node = 0;
    double t = 0.0;
    node_lookup(s.nodes.data(), s.n_nodes, f.fine.intensity[pixel], node, t);
    chi_pixel(s.n_table, s.n_velocity, 1, f.fine.thermal, f.fine.readout + 2 * node * n_e,
              f.fine.trace + node * n_e, t, delta, f.chi + 2 * pixel);
    for (int64_t r = 1; r < f.fine.n_readouts; ++r) {
        chi_pixel(s.n_table, s.n_velocity, 1, f.fine.thermal,
                  f.fine.readout + 2 * (r * f.table + node * n_e), f.fine.trace + node * n_e, t,
                  delta, f.chi + 2 * (r * f.fine_pixels + pixel));
    }
}

// chi of fine row u over the fine columns of coarse window columns [first, last).
void fine_chunk(const FinePass& f, int64_t item, double* scratch) {
    const Slab& s = f.s;
    const int64_t n_e = s.n_velocity * s.n_ground, fy = f.fine.factor_y;
    const int64_t u = item / f.n_chunks, first = item % f.n_chunks * COLUMN_CHUNK;
    const int64_t last = std::min(f.fine.window_y, first + COLUMN_CHUNK);
    const int64_t begin = first * fy, end = last * fy;
    const int64_t run_start = f.fine.runs[2 * u], run_end = f.fine.runs[2 * u + 1];
    double* tile = scratch;
    double* delta = scratch + (COLUMN_CHUNK + FINE_TAPS - 1) * n_e;
    unsigned char valid[COLUMN_CHUNK + FINE_TAPS - 1] = {};
    // else: no pixel of the chunk on the fine mask: the tile is not read
    if (std::max(begin, run_start) < std::min(end, run_end)) {
        fill_tile(s, fine_stencil(u, f.fine.factor_x, s.offset_x + f.fine.first_x, s.box_x),
                  f.deviation, f.fine.first_y + first, last - first + FINE_TAPS - 1, tile, valid);
    }
    for (int64_t w = begin; w < end; ++w) {
        const bool on_mask = w >= run_start && w < run_end;
        // else: off the fine mask: thermal populations, as chi_readout off the cell
        if (on_mask) {
            interpolate_column(tile, valid, n_e, w / fy - first,
                               static_cast<double>(w % fy) / static_cast<double>(fy), delta);
        }
        const double* values = readout_row(s, on_mask ? delta : nullptr, 1, delta + n_e).values;
        if (s.n_defect > 1 || s.listed) {
            read_corners(f, u * f.fine_y + w, values);
        } else {
            read_pixel(f, u * f.fine_y + w, values);
        }
    }
}

void fine_readout(const Slab& s, const ak_context& ctx, const ak_slab_fine& fine,
                  const double* deviation, double* chi) {
    const int32_t threads = apply_threads(s, ctx);
    const int64_t n_e = s.n_velocity * s.n_ground, n_table = s.n_velocity * s.n_table;
    const FinePass f{s,
                     fine,
                     deviation,
                     chi,
                     fine.factor_y * fine.window_y,
                     fine.factor_x * fine.window_x * fine.factor_y * fine.window_y,
                     s.n_nodes * s.n_defect * n_table,
                     (fine.window_y + COLUMN_CHUNK - 1) / COLUMN_CHUNK,
                     (COLUMN_CHUNK + FINE_TAPS) * n_e + n_table};
    std::vector<double> scratch(static_cast<std::size_t>(threads * f.scratch));
    parallel_for(
        fine.factor_x * fine.window_x * f.n_chunks, threads, 1,
        [&](int64_t item, int32_t t) { fine_chunk(f, item, scratch.data() + t * f.scratch); });
}

} // namespace

extern "C" AK_EXPORT ak_status ak_slab_fine_chi(ak_slab slab, const ak_context* ctx,
                                                const ak_slab_fine* fine, const double* deviation,
                                                double* chi) {
    try {
        const std::shared_ptr<Slab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        if (found->dense) {
            return AK_E_SHAPE; // nodes on rows are not a plane: no fine readout
        }
        const ak_status context = check_context_f64(ctx);
        if (context != AK_OK) {
            return context;
        }
        const ak_status checked = check_fine(*found, fine, deviation, chi);
        if (checked != AK_OK) {
            return checked;
        }
        const ak_status nodes =
            check_listed(*found, fine->intensity,
                         fine->factor_x * fine->window_x * fine->factor_y * fine->window_y);
        if (nodes != AK_OK) {
            return nodes;
        }
        std::lock_guard<std::mutex> hold(found->busy);
        fine_readout(*found, *ctx, *fine, deviation, chi);
        return AK_OK;
    } catch (...) { // std::bad_alloc, or a pool thread that cannot start
        return AK_E_MEMORY;
    }
}
