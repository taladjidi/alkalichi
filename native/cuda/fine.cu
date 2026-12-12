// Fine readout of the CUDA tier-2 slab (ak_slab_fine_chi of alkalichi/cuda.h; the CPU's is
// native/cpu/slab_fine.cpp) and the point restriction of a device intensity (ak_cuda_restrict).
// The fine rows go in bands: per band, one thread per (fine row, tile column) takes the x pass of
// every population into a device tile, then one thread per fine pixel takes the y pass and reads
// chi out. AK_F64: each sum runs in the CPU's order (from 0, taps in order, zero weights skipped)
// into a band of deviations, read out by chi_pixel (slab_pixel.h, the band's pixels as stride), so
// chi is the CPU library's to float64 rounding. AK_F32 and AK_MIXED: the tile, the y pass and the
// readout in float32, as native/metal/fine.cpp's: chi - chi_ref(0) from node tables formed in
// float64 and rounded once, widened and added to chi_ref(0) in float64. The fine deviation is
// never stored whole. A slab of two intensity axes reads every readout table out of one y pass
// (chi32_grid_kernel: FINE_READOUTS tables a launch), the rows bilinear in (I_f, I_d).
#include <algorithm>
#include <complex>
#include <mutex>
#include <vector>

#include "alkalichi/cuda.h"
#include "checks.h"
#include "export.h"
#include "slab.h"
#include "slab_fine.h"
#include "slab_pixel.h"

namespace {

// Device scratch of one band of fine rows, bytes: tile, deviations (float64 only), intensity and
// chi. A choice: 0.8 % of the RTX 3050's 8 GB; the float64 readout's peak was 64-66 MiB above the
// solve's at 1024^2 and 2048^2 (bench_slab_fine.py, 2026-12-04).
constexpr int64_t FINE_BAND_BYTES = int64_t{64} << 20;
// Patterns of the taps of one stencil on the mask (bit k: tap k): the rows of a weight table.
constexpr int64_t TAP_PATTERNS = int64_t{1} << FINE_TAPS;

// What both fine kernels read, by value: one band of fine rows.
struct FineBand {
    Geometry geo;
    int64_t box_x = 0;
    int64_t factor_x = 0, factor_y = 0;
    int64_t first = 0, rows = 0;   // the band's fine rows [first, first + rows)
    int64_t columns = 0;           // tile columns: Wy + FINE_TAPS - 1
    int64_t fine_y = 0;            // fy Wy
    int64_t stride = 0;            // fine pixels of a full band: the deviations' stride, and that
                                   // of the band's intensity axes and chi planes
    const int32_t* runs = nullptr; // [fx Wx][2] the fine mask
};

// The float64 node axes of fine_chi_kernel: the slab's nodes on the device (DeviceTables).
struct NodeAxes {
    const double* nodes = nullptr;        // [n_nodes] I_f
    const double* defect_nodes = nullptr; // [n_defect] I_d; null with one axis
    int64_t n_nodes = 0, n_defect = 1;
    int64_t n_readouts = 1; // readout tables [n_readouts][n_nodes][n_defect][V][g]
};

// The float32 tables of chi32_kernel and chi32_grid_kernel on the device, by value: the `tables`
// readout tables of one launch, each array [tables][...] from the launch's first. Per node (i, k)
// (index i n_defect + k of n = n_nodes n_defect) and class v, N0 = r_ik,v . p_th and D0 =
// tr_ik,v . p_th; chi_ref(i, k) = sum_v N0 / D0.
struct NarrowTables {
    const float4* entry = nullptr;       // [n][V g] (re r, im r, tr, 0)
    const float4* klass = nullptr;       // [n][V] (re N0, im N0, D0, 0)
    const float4* step = nullptr;        // [n][V] klass(i + 1, k) - klass(i, k), 0 past the last
    const float4* across = nullptr;      // [n][V] klass(i, k + 1) - klass(i, k); two axes only
    const float4* diagonal = nullptr;    // [n][V] klass(i + 1, k + 1) - klass(i, k); two axes only
    const float2* offset = nullptr;      // [n] chi_ref(i, k) - chi_ref(0, 0)
    const float* nodes = nullptr;        // [n_nodes] I_f, W/m^2 (not per table)
    const float* defect_nodes = nullptr; // [n_defect] I_d, W/m^2; two axes only (not per table)
    const float* weight_x = nullptr;     // [fx][TAP_PATTERNS][FINE_TAPS] (weight_table)
    const float* weight_y = nullptr;     // [fy][TAP_PATTERNS][FINE_TAPS]
    int64_t n_nodes = 0, n_defect = 1;
    int64_t tables = 1;                    // of this launch: 1, or up to FINE_READOUTS on two axes
    double2 reference[FINE_READOUTS] = {}; // chi_ref(0, 0) of each
};

// The host arrays of NarrowTables for every readout table, formed in float64 and rounded once.
struct HostTables {
    std::vector<float4> entry, klass, step, across, diagonal;
    std::vector<float2> offset;
    std::vector<float> nodes, defect_nodes, weight_x, weight_y;
    std::vector<double2> reference;
};

// Device copies of HostTables.
struct DeviceTables32 {
    Device<float4> entry, klass, step, across, diagonal;
    Device<float2> offset;
    Device<float> nodes, defect_nodes, weight_x, weight_y;
};

__device__ int64_t fine_index() { return int64_t{blockIdx.x} * blockDim.x + threadIdx.x; }

// tile[r][e][jj] = the x pass of fill_tile (slab_fine.cpp) at fine row first + r and coarse
// window column jj + FINE_FIRST; valid[r][jj] = 1 if a tap is on the mask. A row with no fine
// pixel in the cell is skipped: its tile is never read.
__global__ void tile_kernel(FineBand b, const double* deviation, double* tile,
                            unsigned char* valid) {
    const int64_t i = fine_index();
    if (i >= b.rows * b.columns) {
        return;
    }
    const int64_t r = i / b.columns, jj = i % b.columns, u = b.first + r;
    if (b.runs[2 * u] == b.runs[2 * u + 1]) {
        return;
    }
    const Geometry& geo = b.geo;
    const int64_t n_e = geo.n_velocity * geo.n_ground;
    const FineStencil sx = fine_stencil(u, b.factor_x, geo.offset_x, b.box_x);
    const int64_t column = wrap_index(geo.offset_y + jj + FINE_FIRST, geo.box_y);
    int64_t tap[FINE_TAPS];
    unsigned bits = 0U;
    for (int k = 0; k < FINE_TAPS; ++k) {
        tap[k] = geo.packed_of[sx.box[k] * geo.box_y + column]; // fine_tap's index, -1 off the mask
        bits |= tap[k] >= 0 ? 1U << k : 0U;
    }
    double wx[FINE_TAPS];
    lagrange_weights(sx.t, bits, wx);
    double* out = tile + r * n_e * b.columns + jj;
    for (int64_t e = 0; e < n_e; ++e) {
        double sum = 0.0;
        for (int k = 0; k < FINE_TAPS; ++k) {
            if (wx[k] != 0.0) {
                sum += wx[k] * deviation[e * geo.pixels + tap[k]];
            }
        }
        out[e * b.columns] = sum;
    }
    valid[i] = bits != 0U ? 1 : 0;
}

// chi of fine pixel i of the band for every readout table: node lookup at its intensity, on the
// fine mask the y pass of interpolate_column (slab_fine.cpp) into delta[e][i], then chi_pixel
// (read_pixel and read_grid_pixel of slab_fine.cpp, in their forms). intensity [axes][stride],
// chi [n_readouts][stride].
__global__ void fine_chi_kernel(FineBand b, ChiTables tables, NodeAxes axes,
                                const double* intensity, const double* tile,
                                const unsigned char* valid, double* delta, double* chi) {
    const int64_t i = fine_index();
    if (i >= b.rows * b.fine_y) {
        return;
    }
    const Geometry& geo = b.geo;
    const int64_t n_e = geo.n_velocity * geo.n_ground;
    const int64_t r = i / b.fine_y, w = i % b.fine_y, u = b.first + r;
    int32_t node = 0;
    double t = 0.0;
    node_lookup(axes.nodes, axes.n_nodes, intensity[i], node, t);
    const bool on_mask = w >= b.runs[2 * u] && w < b.runs[2 * u + 1];
    // else: off the fine mask: thermal populations, as chi_readout off the cell
    if (on_mask) {
        const int64_t column = w / b.factor_y;
        unsigned bits = 0U;
        for (int k = 0; k < FINE_TAPS; ++k) {
            bits |= valid[r * b.columns + column + k] != 0 ? 1U << k : 0U;
        }
        double wy[FINE_TAPS];
        lagrange_weights(static_cast<double>(w % b.factor_y) / static_cast<double>(b.factor_y),
                         bits, wy);
        const double* row = tile + r * n_e * b.columns + column;
        for (int64_t e = 0; e < n_e; ++e) {
            double sum = 0.0;
            for (int k = 0; k < FINE_TAPS; ++k) {
                // else: no tap of this column on the mask, or a zero weight: adds nothing
                if (wy[k] != 0.0) {
                    sum += wy[k] * row[e * b.columns + k];
                }
            }
            delta[e * b.stride + i] = sum;
        }
    }
    const double* pixel_delta = on_mask ? delta + i : nullptr;
    const int64_t table = axes.n_nodes * axes.n_defect * n_e; // entries of one readout table
    if (axes.n_defect > 1) {
        int32_t k = 0;
        double weight = 0.0;
        node_lookup(axes.defect_nodes, axes.n_defect, intensity[b.stride + i], k, weight);
        const int64_t low = (node * axes.n_defect + k) * n_e;
        const Corners<double> trace{tables.trace + low, axes.n_defect * n_e, n_e, t, weight};
        for (int64_t q = 0; q < axes.n_readouts; ++q) {
            const Corners<double> rows{tables.readout + AK_COMPLEX_PARTS * (q * table + low),
                                       AK_COMPLEX_PARTS * axes.n_defect * n_e,
                                       AK_COMPLEX_PARTS * n_e, t, weight};
            chi_pixel(geo.n_ground, geo.n_velocity, b.stride, tables.thermal, rows, trace,
                      pixel_delta, chi + AK_COMPLEX_PARTS * (q * b.stride + i));
        }
    } else {
        chi_pixel(geo.n_ground, geo.n_velocity, b.stride, tables.thermal,
                  tables.readout + AK_COMPLEX_PARTS * node * n_e, tables.trace + node * n_e, t,
                  pixel_delta, chi + AK_COMPLEX_PARTS * i);
        for (int64_t q = 1; q < axes.n_readouts; ++q) {
            chi_pixel(geo.n_ground, geo.n_velocity, b.stride, tables.thermal,
                      tables.readout + AK_COMPLEX_PARTS * (q * table + node * n_e),
                      tables.trace + node * n_e, t, pixel_delta,
                      chi + AK_COMPLEX_PARTS * (q * b.stride + i));
        }
    }
}

// The x pass of tile_kernel in float32: tile[r][e][jj] = sum_k w_k delta_e(tap k), the weights
// of weight_x at the row's fraction and taps, each deviation rounded to float32.
__global__ void rows32_kernel(FineBand b, const float* weight_x, const double* deviation,
                              float* tile, unsigned char* valid) {
    const int64_t i = fine_index();
    if (i >= b.rows * b.columns) {
        return;
    }
    const int64_t r = i / b.columns, jj = i % b.columns, u = b.first + r;
    if (b.runs[2 * u] == b.runs[2 * u + 1]) {
        return;
    }
    const Geometry& geo = b.geo;
    const int64_t n_e = geo.n_velocity * geo.n_ground;
    const FineStencil sx = fine_stencil(u, b.factor_x, geo.offset_x, b.box_x);
    const int64_t column = wrap_index(geo.offset_y + jj + FINE_FIRST, geo.box_y);
    int64_t tap[FINE_TAPS];
    unsigned bits = 0U;
    for (int k = 0; k < FINE_TAPS; ++k) {
        tap[k] = geo.packed_of[sx.box[k] * geo.box_y + column];
        bits |= tap[k] >= 0 ? 1U << k : 0U;
    }
    const float* table = weight_x + ((u % b.factor_x) * TAP_PATTERNS + bits) * FINE_TAPS;
    float wx[FINE_TAPS];
    for (int k = 0; k < FINE_TAPS; ++k) {
        wx[k] = table[k];
    }
    float* out = tile + r * n_e * b.columns + jj;
    for (int64_t e = 0; e < n_e; ++e) {
        float sum = 0.0f;
        for (int k = 0; k < FINE_TAPS; ++k) {
            if (wx[k] != 0.0f) {
                sum += wx[k] * static_cast<float>(deviation[e * geo.pixels + tap[k]]);
            }
        }
        out[e * b.columns] = sum;
    }
    valid[i] = bits != 0U ? 1 : 0;
}

// The y pass of fine pixel i of the band from the float32 tile: delta of entry e.
__device__ float column_delta(const float* row, int64_t columns, const float* wy, int64_t e) {
    float delta = 0.0f;
    for (int k = 0; k < FINE_TAPS; ++k) {
        delta += wy[k] != 0.0f ? wy[k] * row[e * columns + k] : 0.0f;
    }
    return delta;
}

// chi of fine pixel i of the band in float32 (native/metal/slab.metal fine_chi): the node lookup,
// the y pass on the fine mask (delta = 0 off it), and per class v with dN = t (N0(i+1) - N0) +
// r(t) . delta and dD = t (D0(i+1) - D0) + tr(t) . delta, (N0 + dN) / (D0 + dD) - N0 / D0 =
// (dN D0 - N0 dD) / (D0 (D0 + dD)); their sum plus chi_ref(i) - chi_ref(0) is widened and added
// to chi_ref(0).
template <int G>
__global__ void chi32_kernel(FineBand b, NarrowTables tables, const double* intensity,
                             const float* tile, const unsigned char* valid, double* chi) {
    const int64_t i = fine_index();
    if (i >= b.rows * b.fine_y) {
        return;
    }
    const int64_t g = width<G>(b.geo.n_ground), n_v = b.geo.n_velocity, n_e = n_v * g;
    const int64_t r = i / b.fine_y, w = i % b.fine_y, u = b.first + r;
    int32_t node = 0;
    float t = 0.0f;
    node_lookup(tables.nodes, tables.n_nodes, static_cast<float>(intensity[i]), node, t);
    const bool on_mask = w >= b.runs[2 * u] && w < b.runs[2 * u + 1];
    const int64_t column = w / b.factor_y;
    unsigned bits = 0U;
    for (int k = 0; k < FINE_TAPS; ++k) {
        bits |= on_mask && valid[r * b.columns + column + k] != 0 ? 1U << k : 0U;
    }
    const float* table = tables.weight_y + ((w % b.factor_y) * TAP_PATTERNS + bits) * FINE_TAPS;
    float wy[FINE_TAPS];
    for (int k = 0; k < FINE_TAPS; ++k) {
        wy[k] = table[k];
    }
    const float* row = tile + r * n_e * b.columns + column;
    const float4* r0 = tables.entry + node * n_e;
    const float4* r1 = r0 + n_e;
    float2 sum = tables.offset[node];
    for (int64_t v = 0; v < n_v; ++v) {
        const float4 n0 = tables.klass[node * n_v + v], step = tables.step[node * n_v + v];
        float dn_re = t * step.x, dn_im = t * step.y, dd = t * step.z;
        for (int64_t c = 0; c < g && on_mask; ++c) {
            const int64_t e = v * g + c;
            const float delta = column_delta(row, b.columns, wy, e);
            const float4 a = r0[e], z = r1[e];
            dn_re += ((1.0f - t) * a.x + t * z.x) * delta;
            dn_im += ((1.0f - t) * a.y + t * z.y) * delta;
            dd += ((1.0f - t) * a.z + t * z.z) * delta;
        }
        const float scale = 1.0f / (n0.z * (n0.z + dd));
        sum.x += (dn_re * n0.z - n0.x * dd) * scale;
        sum.y += (dn_im * n0.z - n0.y * dd) * scale;
    }
    chi[AK_COMPLEX_PARTS * i] = tables.reference[0].x + static_cast<double>(sum.x);
    chi[AK_COMPLEX_PARTS * i + 1] = tables.reference[0].y + static_cast<double>(sum.y);
}

// chi32_kernel on a slab of two intensity axes for the launch's tables at once (native/metal/
// slab.metal fine_chi_grid): node (i, k) at weights (t, u), the rows bilinear in (t, u) and dN =
// t (1 - u) step + u (1 - t) across + t u diagonal + r(t, u) . delta (dD likewise); chi of table q
// at chi[q][stride], intensity [2][stride].
template <int G>
__global__ void chi32_grid_kernel(FineBand b, NarrowTables tables, const double* intensity,
                                  const float* tile, const unsigned char* valid, double* chi) {
    const int64_t i = fine_index();
    if (i >= b.rows * b.fine_y) {
        return;
    }
    const int64_t g = width<G>(b.geo.n_ground), n_v = b.geo.n_velocity, n_e = n_v * g;
    const int64_t r = i / b.fine_y, w = i % b.fine_y, u = b.first + r;
    int32_t fluid = 0, defect = 0;
    float t = 0.0f, s = 0.0f;
    node_lookup(tables.nodes, tables.n_nodes, static_cast<float>(intensity[i]), fluid, t);
    node_lookup(tables.defect_nodes, tables.n_defect, static_cast<float>(intensity[b.stride + i]),
                defect, s);
    const bool on_mask = w >= b.runs[2 * u] && w < b.runs[2 * u + 1];
    const int64_t column = w / b.factor_y;
    unsigned bits = 0U;
    for (int k = 0; k < FINE_TAPS; ++k) {
        bits |= on_mask && valid[r * b.columns + column + k] != 0 ? 1U << k : 0U;
    }
    const float* table = tables.weight_y + ((w % b.factor_y) * TAP_PATTERNS + bits) * FINE_TAPS;
    float wy[FINE_TAPS];
    for (int k = 0; k < FINE_TAPS; ++k) {
        wy[k] = table[k];
    }
    const float w00 = (1.0f - t) * (1.0f - s), w10 = t * (1.0f - s), w01 = (1.0f - t) * s;
    const float w11 = t * s;
    const int64_t n = tables.n_nodes * tables.n_defect, node = fluid * tables.n_defect + defect;
    const float* row = tile + r * n_e * b.columns + column;
    for (int64_t q = 0; q < tables.tables; ++q) {
        const float4* r00 = tables.entry + (q * n + node) * n_e;
        const float4* r10 = r00 + tables.n_defect * n_e;
        const float4* r01 = r00 + n_e;
        const float4* r11 = r10 + n_e;
        const int64_t first = (q * n + node) * n_v;
        float2 sum = tables.offset[q * n + node];
        for (int64_t v = 0; v < n_v; ++v) {
            const float4 n0 = tables.klass[first + v], along = tables.step[first + v];
            const float4 across = tables.across[first + v], diagonal = tables.diagonal[first + v];
            float dn_re = w10 * along.x + w01 * across.x + w11 * diagonal.x;
            float dn_im = w10 * along.y + w01 * across.y + w11 * diagonal.y;
            float dd = w10 * along.z + w01 * across.z + w11 * diagonal.z;
            for (int64_t c = 0; c < g && on_mask; ++c) {
                const int64_t e = v * g + c;
                const float delta = column_delta(row, b.columns, wy, e);
                const float4 a = r00[e], z = r10[e], y = r01[e], x = r11[e];
                dn_re += (w00 * a.x + w10 * z.x + w01 * y.x + w11 * x.x) * delta;
                dn_im += (w00 * a.y + w10 * z.y + w01 * y.y + w11 * x.y) * delta;
                dd += (w00 * a.z + w10 * z.z + w01 * y.z + w11 * x.z) * delta;
            }
            const float scale = 1.0f / (n0.z * (n0.z + dd));
            sum.x += (dn_re * n0.z - n0.x * dd) * scale;
            sum.y += (dn_im * n0.z - n0.y * dd) * scale;
        }
        chi[AK_COMPLEX_PARTS * (q * b.stride + i)] =
            tables.reference[q].x + static_cast<double>(sum.x);
        chi[AK_COMPLEX_PARTS * (q * b.stride + i) + 1] =
            tables.reference[q].y + static_cast<double>(sum.y);
    }
}

// coarse[x][y] = fine[fx x][fy y].
__global__ void restrict_kernel(int64_t window_x, int64_t window_y, int64_t factor_x,
                                int64_t factor_y, const double* fine, double* coarse) {
    const int64_t i = fine_index();
    if (i >= window_x * window_y) {
        return;
    }
    const int64_t x = i / window_y, y = i % window_y;
    coarse[i] = fine[factor_x * x * factor_y * window_y + factor_y * y];
}

// weight[q][bits][k]: lagrange_weights (slab_fine.h) at q / factor with the taps of bits, in
// float64, rounded to float32; q in [0, factor), bits in [0, TAP_PATTERNS).
std::vector<float> weight_table(int64_t factor) {
    std::vector<float> table(static_cast<std::size_t>(factor * TAP_PATTERNS * FINE_TAPS));
    double weight[FINE_TAPS];
    for (int64_t q = 0; q < factor; ++q) {
        for (int64_t bits = 0; bits < TAP_PATTERNS; ++bits) {
            lagrange_weights(static_cast<double>(q) / static_cast<double>(factor),
                             static_cast<unsigned>(bits), weight);
            for (int k = 0; k < FINE_TAPS; ++k) {
                table[static_cast<std::size_t>((q * TAP_PATTERNS + bits) * FINE_TAPS + k)] =
                    static_cast<float>(weight[k]);
            }
        }
    }
    return table;
}

// entry[e] = (re r, im r, tr, 0) of every readout table, node and population, rounded to float32.
std::vector<float4> entry_table(const SlabTables& s, const ak_slab_fine& fine) {
    const int64_t count = s.n_nodes * s.n_defect * s.n_velocity * s.n_ground;
    std::vector<float4> entry(static_cast<std::size_t>(fine.n_readouts * count));
    for (int64_t e = 0; e < fine.n_readouts * count; ++e) {
        entry[static_cast<std::size_t>(e)] =
            make_float4(static_cast<float>(fine.readout[AK_COMPLEX_PARTS * e]),
                        static_cast<float>(fine.readout[AK_COMPLEX_PARTS * e + 1]),
                        static_cast<float>(fine.trace[e % count]), 0.0f);
    }
    return entry;
}

// (re, im, den) of class row `to` of sums less row `from`, 0 when not inside the table.
float4 class_step(const ClassSums& sums, int64_t from, int64_t to, bool inside) {
    const auto f = static_cast<std::size_t>(from), t = static_cast<std::size_t>(to);
    const std::complex<double> step = inside ? sums.num[t] - sums.num[f] : 0.0;
    return make_float4(static_cast<float>(step.real()), static_cast<float>(step.imag()),
                       static_cast<float>(inside ? sums.den[t] - sums.den[f] : 0.0), 0.0f);
}

// klass, step, across, diagonal (two axes), offset and reference of HostTables from the class sums
// (slab_fine.h) of every readout table and node.
void class_tables(const SlabTables& s, const ak_slab_fine& fine, HostTables& h) {
    const int64_t d = s.n_defect, n = s.n_nodes * d, n_v = s.n_velocity;
    for (int64_t q = 0; q < fine.n_readouts; ++q) {
        const ClassSums sums = class_sums(s, fine, q);
        for (int64_t node = 0; node < n; ++node) {
            const bool along = node / d + 1 < s.n_nodes, across = node % d + 1 < d;
            for (int64_t v = 0; v < n_v; ++v) {
                const int64_t k = node * n_v + v;
                const auto at = static_cast<std::size_t>(k);
                h.klass.push_back(make_float4(static_cast<float>(sums.num[at].real()),
                                              static_cast<float>(sums.num[at].imag()),
                                              static_cast<float>(sums.den[at]), 0.0f));
                h.step.push_back(class_step(sums, k, k + d * n_v, along));
                if (d > 1) {
                    h.across.push_back(class_step(sums, k, k + n_v, across));
                    h.diagonal.push_back(class_step(sums, k, k + (d + 1) * n_v, along && across));
                } // else: one axis, no steps across
            }
            const std::complex<double> change =
                sums.reference[static_cast<std::size_t>(node)] - sums.reference[0];
            h.offset.push_back(
                make_float2(static_cast<float>(change.real()), static_cast<float>(change.imag())));
        }
        h.reference.push_back(make_double2(sums.reference[0].real(), sums.reference[0].imag()));
    }
}

HostTables host_tables(const SlabTables& s, const ak_slab_fine& fine) {
    HostTables h;
    h.entry = entry_table(s, fine);
    class_tables(s, fine, h);
    h.nodes.assign(s.nodes.begin(), s.nodes.end());                      // rounded to float32
    h.defect_nodes.assign(s.defect_nodes.begin(), s.defect_nodes.end()); // empty with one axis
    h.weight_x = weight_table(fine.factor_x);
    h.weight_y = weight_table(fine.factor_y);
    return h;
}

DeviceTables32 device_tables(const HostTables& h, cudaStream_t stream) {
    return {device_copy(h.entry.data(), std::ssize(h.entry), stream),
            device_copy(h.klass.data(), std::ssize(h.klass), stream),
            device_copy(h.step.data(), std::ssize(h.step), stream),
            device_copy(h.across.data(), std::ssize(h.across), stream),
            device_copy(h.diagonal.data(), std::ssize(h.diagonal), stream),
            device_copy(h.offset.data(), std::ssize(h.offset), stream),
            device_copy(h.nodes.data(), std::ssize(h.nodes), stream),
            device_copy(h.defect_nodes.data(), std::ssize(h.defect_nodes), stream),
            device_copy(h.weight_x.data(), std::ssize(h.weight_x), stream),
            device_copy(h.weight_y.data(), std::ssize(h.weight_y), stream)};
}

// NarrowTables of the launch that reads tables [first, first + count) out.
NarrowTables launch_tables(const SlabTables& s, const HostTables& host, const DeviceTables32& d,
                           int64_t first, int64_t count) {
    const int64_t n = s.n_nodes * s.n_defect, classes = n * s.n_velocity;
    const bool grid = s.n_defect > 1;
    NarrowTables t{d.entry.get() + first * classes * s.n_ground,
                   d.klass.get() + first * classes,
                   d.step.get() + first * classes,
                   grid ? d.across.get() + first * classes : nullptr,
                   grid ? d.diagonal.get() + first * classes : nullptr,
                   d.offset.get() + first * n,
                   d.nodes.get(),
                   d.defect_nodes.get(),
                   d.weight_x.get(),
                   d.weight_y.get(),
                   s.n_nodes,
                   s.n_defect,
                   count};
    for (int64_t q = 0; q < count; ++q) {
        t.reference[q] = host.reference[static_cast<std::size_t>(first + q)];
    }
    return t;
}

// Fine rows of one band: as many as FINE_BAND_BYTES holds at row_bytes each, in [1, fine_x].
int64_t band_rows(int64_t row_bytes, int64_t fine_x) {
    return std::clamp(FINE_BAND_BYTES / row_bytes, int64_t{1}, fine_x);
}

// The band of `rows` fine rows at most; first and rows are set per band.
FineBand fine_band(const CudaSlab& s, const ak_slab_fine& fine, int64_t rows, const int32_t* runs) {
    FineBand b;
    b.geo = geometry(s);
    b.box_x = s.box_x;
    b.factor_x = fine.factor_x;
    b.factor_y = fine.factor_y;
    b.columns = s.window_y + FINE_TAPS - 1;
    b.fine_y = fine.factor_y * s.window_y;
    b.stride = rows * b.fine_y;
    b.runs = runs;
    return b;
}

// Band b's intensity, each of `axes` planes of fine_pixels, into the device scratch `intensity`
// [axes][stride], on `stream`.
void load_band(const FineBand& b, const ak_slab_fine& fine, int64_t axes, int64_t fine_pixels,
               double* intensity, cudaStream_t stream) {
    for (int64_t a = 0; a < axes; ++a) {
        check(cudaMemcpyAsync(intensity + a * b.stride,
                              fine.intensity + a * fine_pixels + b.first * b.fine_y,
                              b.rows * b.fine_y * sizeof(double), cudaMemcpyDefault, stream));
    }
}

// Band b's chi of every readout table from the device scratch `band_chi` [n_readouts][stride]
// into chi [n_readouts][fine_pixels], on `stream`.
void store_band(const FineBand& b, int64_t n_readouts, int64_t fine_pixels, const double* band_chi,
                double* chi, cudaStream_t stream) {
    for (int64_t q = 0; q < n_readouts; ++q) {
        check(cudaMemcpyAsync(chi + AK_COMPLEX_PARTS * (q * fine_pixels + b.first * b.fine_y),
                              band_chi + AK_COMPLEX_PARTS * q * b.stride,
                              AK_COMPLEX_PARTS * b.rows * b.fine_y * sizeof(double),
                              cudaMemcpyDefault, stream));
    }
}

// The float64 fine readout on `stream`, band by band; waits for it.
void fine_readout(const CudaSlab& s, cudaStream_t stream, const ak_slab_fine& fine,
                  const double* deviation, double* chi) {
    const int64_t n_e = s.n_velocity * s.n_ground, n = s.n_nodes * s.n_defect;
    const int64_t fine_x = fine.factor_x * s.window_x, fine_y = fine.factor_y * s.window_y;
    const int64_t columns = s.window_y + FINE_TAPS - 1, pixels = fine_x * fine_y;
    const int64_t axes = s.n_defect > 1 ? 2 : 1, n_readouts = fine.n_readouts;
    const int64_t rows = band_rows(
        static_cast<int64_t>(sizeof(double)) *
                (n_e * (columns + fine_y) + (axes + AK_COMPLEX_PARTS * n_readouts) * fine_y) +
            columns,
        fine_x);
    const Device<int32_t> runs = device_copy(fine.runs, AK_COMPLEX_PARTS * fine_x, stream);
    const Device<double> thermal = device_copy(fine.thermal, s.n_ground, stream);
    const Device<double> readout =
        device_copy(fine.readout, AK_COMPLEX_PARTS * n_readouts * n * n_e, stream);
    const Device<double> trace = device_copy(fine.trace, n * n_e, stream);
    FineBand b = fine_band(s, fine, rows, runs.get());
    const Device<double> tile = device<double>(rows * n_e * columns);
    const Device<unsigned char> valid = device<unsigned char>(rows * columns);
    const Device<double> delta = device<double>(n_e * b.stride);
    const Device<double> intensity = device<double>(axes * b.stride);
    const Device<double> band_chi = device<double>(AK_COMPLEX_PARTS * n_readouts * b.stride);
    const ChiTables tables{thermal.get(), readout.get(), trace.get()};
    const NodeAxes node_axes{s.device.nodes.get(), s.device.defect_nodes.get(), s.n_nodes,
                             s.n_defect, n_readouts};
    for (int64_t first = 0; first < fine_x; first += rows) {
        b.first = first;
        b.rows = std::min(rows, fine_x - first);
        load_band(b, fine, axes, pixels, intensity.get(), stream);
        tile_kernel<<<blocks(b.rows * columns), THREADS, 0, stream>>>(b, deviation, tile.get(),
                                                                      valid.get());
        check_launch();
        fine_chi_kernel<<<blocks(b.rows * fine_y), THREADS, 0, stream>>>(
            b, tables, node_axes, intensity.get(), tile.get(), valid.get(), delta.get(),
            band_chi.get());
        check_launch();
        store_band(b, n_readouts, pixels, band_chi.get(), chi, stream);
    }
    check(cudaStreamSynchronize(stream));
}

// The float32 fine readout on `stream`, band by band; waits for it.
void fine_readout32(const CudaSlab& s, cudaStream_t stream, const ak_slab_fine& fine,
                    const double* deviation, double* chi) {
    const int64_t n_e = s.n_velocity * s.n_ground;
    const int64_t fine_x = fine.factor_x * s.window_x, fine_y = fine.factor_y * s.window_y;
    const int64_t columns = s.window_y + FINE_TAPS - 1, pixels = fine_x * fine_y;
    const bool grid = s.n_defect > 1;
    const int64_t axes = grid ? 2 : 1, n_readouts = fine.n_readouts, per = grid ? FINE_READOUTS : 1;
    const int64_t rows = band_rows(static_cast<int64_t>(sizeof(float)) * n_e * columns + columns +
                                       static_cast<int64_t>(sizeof(double)) *
                                           (axes + AK_COMPLEX_PARTS * n_readouts) * fine_y,
                                   fine_x);
    const Device<int32_t> runs = device_copy(fine.runs, AK_COMPLEX_PARTS * fine_x, stream);
    const HostTables host = host_tables(s, fine);
    const DeviceTables32 copies = device_tables(host, stream);
    FineBand b = fine_band(s, fine, rows, runs.get());
    const Device<float> tile = device<float>(rows * n_e * columns);
    const Device<unsigned char> valid = device<unsigned char>(rows * columns);
    const Device<double> intensity = device<double>(axes * b.stride);
    const Device<double> band_chi = device<double>(AK_COMPLEX_PARTS * n_readouts * b.stride);
    for (int64_t first = 0; first < fine_x; first += rows) {
        b.first = first;
        b.rows = std::min(rows, fine_x - first);
        load_band(b, fine, axes, pixels, intensity.get(), stream);
        rows32_kernel<<<blocks(b.rows * columns), THREADS, 0, stream>>>(
            b, copies.weight_x.get(), deviation, tile.get(), valid.get());
        check_launch();
        for (int64_t q = 0; q < n_readouts; q += per) {
            const NarrowTables tables =
                launch_tables(s, host, copies, q, std::min(per, n_readouts - q));
            double* out = band_chi.get() + AK_COMPLEX_PARTS * q * b.stride;
            with_ground(s.n_ground, [&]<int G>(std::integral_constant<int, G>) {
                if (grid) {
                    chi32_grid_kernel<G><<<blocks(b.rows * fine_y), THREADS, 0, stream>>>(
                        b, tables, intensity.get(), tile.get(), valid.get(), out);
                } else {
                    chi32_kernel<G><<<blocks(b.rows * fine_y), THREADS, 0, stream>>>(
                        b, tables, intensity.get(), tile.get(), valid.get(), out);
                }
            });
            check_launch();
        }
        store_band(b, n_readouts, pixels, band_chi.get(), chi, stream);
    }
    check(cudaStreamSynchronize(stream));
}

} // namespace

extern "C" AK_EXPORT ak_status ak_slab_fine_chi(ak_slab slab, const ak_context* ctx,
                                                const ak_slab_fine* fine, const double* deviation,
                                                double* chi) {
    try {
        const std::shared_ptr<CudaSlab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        const ak_status context = check_device_context(ctx, true); // AK_F32, AK_MIXED: float32
        if (context != AK_OK) {
            return context;
        }
        if (found->radial != nullptr) {
            return AK_E_SHAPE; // no box to read out on
        }
        const ak_status checked = check_fine(*found, fine, deviation, chi);
        if (checked != AK_OK) {
            return checked;
        }
        std::lock_guard<std::mutex> hold(found->busy);
        const auto stream = static_cast<cudaStream_t>(ctx->stream);
        if (ctx->precision == AK_F64) {
            fine_readout(*found, stream, *fine, deviation, chi);
        } else {
            fine_readout32(*found, stream, *fine, deviation, chi);
        }
        return AK_OK;
    } catch (const Failure& failure) {
        return failure.status;
    } catch (...) { // std::bad_alloc
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT ak_status ak_cuda_restrict(const ak_context* ctx, const double* fine,
                                                int64_t window_x, int64_t window_y,
                                                int32_t factor_x, int32_t factor_y,
                                                double* coarse) {
    try {
        const ak_status context = check_device_context(ctx, false);
        if (context != AK_OK) {
            return context;
        }
        if (fine == nullptr || coarse == nullptr || window_x < 0 || window_y < 0 || factor_x < 1 ||
            factor_y < 1) {
            return AK_E_ARG;
        }
        if (!(aligned(fine) && aligned(coarse))) {
            return AK_E_ALIGN;
        }
        const auto stream = static_cast<cudaStream_t>(ctx->stream);
        restrict_kernel<<<blocks(window_x * window_y), THREADS, 0, stream>>>(
            window_x, window_y, factor_x, factor_y, fine, coarse);
        check_launch();
        check(cudaStreamSynchronize(stream));
        return AK_OK;
    } catch (const Failure& failure) {
        return failure.status;
    }
}
