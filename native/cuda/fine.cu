// Fine readout of the CUDA tier-2 slab (ak_slab_fine_chi of alkalichi/cuda.h; the CPU's is
// native/cpu/slab_fine.cpp) and the point restriction of a device intensity (ak_cuda_restrict).
// The fine rows go in bands: per band, one thread per (fine row, tile column) takes the x pass of
// every population into a device tile, then one thread per fine pixel takes the y pass and reads
// chi out. AK_F64: each sum runs in the CPU's order (from 0, taps in order, zero weights skipped)
// into a band of deviations, read out by chi_pixel (slab_pixel.h, the band's pixels as stride), so
// chi is the CPU library's to float64 rounding. AK_F32 and AK_MIXED: the tile, the y pass and the
// readout in float32, as native/metal/fine.cpp's: chi - chi_ref from node tables formed in
// float64 and rounded once (contrast_rows), widened and added to chi_ref in float64. The fine
// deviation is never stored whole. A slab of two intensity axes or of listed nodes takes the rows
// of four nodes a pixel (corner_nodes) and FINE_READOUTS tables a launch in float32.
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
    bool corners = false; // four nodes a pixel (corner_nodes): two intensity axes, or listed nodes
    int64_t n_readouts = 1; // readout tables [n_readouts][n_nodes][n_defect][V][n_table]
};

// The float32 tables of chi32_kernel on the device, by value: the `tables` readout tables of one
// launch, each array [tables][...] from the launch's first. Per node (n = n_nodes n_defect of them,
// (i, k) of two intensity axes at i n_defect + k) and class v, the rows of contrast_rows
// (slab_fine.h).
struct NarrowTables {
    const float4* entry = nullptr;       // [n][V n_table]
    const float4* klass = nullptr;       // [n][V]
    const float* nodes = nullptr;        // [n_nodes] I_f, W/m^2 (not per table)
    const float* defect_nodes = nullptr; // [n_defect] I_d, W/m^2; two axes only (not per table)
    const float* weight_x = nullptr;     // [fx][TAP_PATTERNS][FINE_TAPS] (weight_table)
    const float* weight_y = nullptr;     // [fy][TAP_PATTERNS][FINE_TAPS]
    int64_t n_nodes = 0, n_defect = 1;
    int64_t tables = 1;                    // of this launch, up to FINE_READOUTS
    double2 reference[FINE_READOUTS] = {}; // chi_ref of each
};

// The host arrays of NarrowTables for every readout table, formed in float64 and rounded once.
struct HostTables {
    std::vector<float4> entry, klass;
    std::vector<float> nodes, defect_nodes, weight_x, weight_y;
    std::vector<double2> reference;
};

// Device copies of HostTables.
struct DeviceTables32 {
    Device<float4> entry, klass;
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

// chi of fine pixel i of the band for every readout table: its nodes at its intensity (a listed
// node outside the table sets *invalid), on the fine mask the y pass of interpolate_column
// (slab_fine.cpp) into delta[v][c][i] (c < n_table), then chi_pixel (read_pixel and read_corners
// of slab_fine.cpp, in their forms). intensity [axes][stride], chi [n_readouts][stride].
__global__ void fine_chi_kernel(FineBand b, ChiTables tables, NodeAxes axes,
                                const double* intensity, const double* tile,
                                const unsigned char* valid, double* delta, double* chi,
                                int32_t* invalid) {
    const int64_t i = fine_index();
    if (i >= b.rows * b.fine_y) {
        return;
    }
    const Geometry& geo = b.geo;
    const int64_t n_v = geo.n_velocity, g = geo.n_ground, n_e = n_v * g;
    const int64_t n_table = geo.n_table, n_t = n_v * n_table;
    const int64_t r = i / b.fine_y, w = i % b.fine_y, u = b.first + r;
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
            delta[(e / g * n_table + e % g) * b.stride + i] = sum;
        }
        for (int64_t e = g; e < n_t && n_table > g; e += n_table) {
            delta[e * b.stride + i] = 0.0; // a reduced slab's last column
        }
    }
    const double* pixel_delta = on_mask ? delta + i : nullptr;
    const int64_t table = axes.n_nodes * axes.n_defect * n_t; // entries of one readout table
    if (axes.corners) {
        int32_t node[CORNERS];
        double weight[CORNERS];
        if (!corner_nodes(axes.nodes, axes.n_nodes, axes.defect_nodes, axes.n_defect,
                          geo.nodes.listed, intensity, b.stride, i, node, weight)) {
            *invalid = 1;
        }
        const Corners<double> trace = listed(tables.trace, n_t, node, weight);
        for (int64_t q = 0; q < axes.n_readouts; ++q) {
            const Corners<double> rows = listed(tables.readout + AK_COMPLEX_PARTS * q * table,
                                                AK_COMPLEX_PARTS * n_t, node, weight);
            chi_pixel(n_table, n_v, b.stride, tables.thermal, rows, trace, pixel_delta,
                      chi + AK_COMPLEX_PARTS * (q * b.stride + i));
        }
    } else {
        int32_t node = 0;
        double t = 0.0;
        node_lookup(axes.nodes, axes.n_nodes, intensity[i], node, t);
        chi_pixel(n_table, n_v, b.stride, tables.thermal,
                  tables.readout + AK_COMPLEX_PARTS * node * n_t, tables.trace + node * n_t, t,
                  pixel_delta, chi + AK_COMPLEX_PARTS * i);
        for (int64_t q = 1; q < axes.n_readouts; ++q) {
            chi_pixel(n_table, n_v, b.stride, tables.thermal,
                      tables.readout + AK_COMPLEX_PARTS * (q * table + node * n_t),
                      tables.trace + node * n_t, t, pixel_delta,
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

// chi of fine pixel i of the band in float32 for the launch's tables at once (native/metal/
// slab.metal fine_chi): its NODES nodes and weights at its intensity ([axes][stride]): 2 of one
// intensity axis, or the 4 of corner_nodes, where a listed node outside the table sets *invalid.
// Then the y pass on the fine mask (delta = 0 off it) and the sum over the classes of
// contrast_rows (slab_fine.h), widened and added to chi_ref. chi of table q at chi[q][stride].
template <int G, int NODES>
__global__ void chi32_kernel(FineBand b, NarrowTables tables, const double* intensity,
                             const float* tile, const unsigned char* valid, double* chi,
                             int32_t* invalid) {
    const int64_t i = fine_index();
    if (i >= b.rows * b.fine_y) {
        return;
    }
    const int64_t g = width<G>(b.geo.n_ground), n_v = b.geo.n_velocity, n_e = n_v * g;
    const int64_t n_table = g + b.geo.n_table - b.geo.n_ground, n_t = n_v * n_table;
    const int64_t r = i / b.fine_y, w = i % b.fine_y, u = b.first + r;
    int32_t node[NODES];
    float weight[NODES];
    if constexpr (NODES == CORNERS) {
        if (!corner_nodes(tables.nodes, tables.n_nodes, tables.defect_nodes, tables.n_defect,
                          b.geo.nodes.listed, intensity, b.stride, i, node, weight)) {
            *invalid = 1;
        }
    } else {
        node_lookup(tables.nodes, tables.n_nodes, static_cast<float>(intensity[i]), node[0],
                    weight[1]);
        node[1] = node[0] + 1;
        weight[0] = 1.0f - weight[1];
    }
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
    const int64_t n = tables.n_nodes * tables.n_defect;
    for (int64_t q = 0; q < tables.tables; ++q) {
        float2 sum = make_float2(0.0f, 0.0f);
        for (int64_t v = 0; v < n_v; ++v) {
            float num_re = 0.0f, num_im = 0.0f, den = 0.0f;
            const float4* rows[NODES];
            for (int j = 0; j < NODES; ++j) {
                const float4 k = tables.klass[(q * n + node[j]) * n_v + v];
                num_re += weight[j] * k.x;
                num_im += weight[j] * k.y;
                den += weight[j] * k.z;
                rows[j] = tables.entry + (q * n + node[j]) * n_t + v * n_table;
            }
            for (int64_t c = 0; c < g && on_mask; ++c) {
                const float delta = column_delta(row, b.columns, wy, v * g + c);
                for (int j = 0; j < NODES; ++j) {
                    const float4 a = rows[j][c];
                    const float scale = weight[j] * delta;
                    num_re += scale * a.x;
                    num_im += scale * a.y;
                    den += scale * a.z;
                }
            }
            sum.x += num_re / den;
            sum.y += num_im / den;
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

HostTables host_tables(const SlabTables& s, const ak_slab_fine& fine) {
    const int64_t classes = s.n_nodes * s.n_defect * s.n_velocity, entries = classes * s.n_table;
    HostTables h;
    h.entry.resize(static_cast<std::size_t>(fine.n_readouts * entries));
    h.klass.resize(static_cast<std::size_t>(fine.n_readouts * classes));
    for (int64_t q = 0; q < fine.n_readouts; ++q) {
        const std::complex<double> reference =
            contrast_rows(s, fine, q, reinterpret_cast<float*>(h.entry.data() + q * entries),
                          reinterpret_cast<float*>(h.klass.data() + q * classes));
        h.reference.push_back(make_double2(reference.real(), reference.imag()));
    }
    h.nodes.assign(s.nodes.begin(), s.nodes.end());                      // rounded to float32
    h.defect_nodes.assign(s.defect_nodes.begin(), s.defect_nodes.end()); // empty with one axis
    h.weight_x = weight_table(fine.factor_x);
    h.weight_y = weight_table(fine.factor_y);
    return h;
}

DeviceTables32 device_tables(const HostTables& h, cudaStream_t stream) {
    return {device_copy(h.entry.data(), std::ssize(h.entry), stream),
            device_copy(h.klass.data(), std::ssize(h.klass), stream),
            device_copy(h.nodes.data(), std::ssize(h.nodes), stream),
            device_copy(h.defect_nodes.data(), std::ssize(h.defect_nodes), stream),
            device_copy(h.weight_x.data(), std::ssize(h.weight_x), stream),
            device_copy(h.weight_y.data(), std::ssize(h.weight_y), stream)};
}

// NarrowTables of the launch that reads tables [first, first + count) out.
NarrowTables launch_tables(const SlabTables& s, const HostTables& host, const DeviceTables32& d,
                           int64_t first, int64_t count) {
    const int64_t classes = s.n_nodes * s.n_defect * s.n_velocity;
    NarrowTables t{d.entry.get() + first * classes * s.n_table,
                   d.klass.get() + first * classes,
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
    b.geo.offset_x += fine.first_x;
    b.geo.offset_y += fine.first_y;
    b.box_x = s.box_x;
    b.factor_x = fine.factor_x;
    b.factor_y = fine.factor_y;
    b.columns = fine.window_y + FINE_TAPS - 1;
    b.fine_y = fine.factor_y * fine.window_y;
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

// Waits for `stream`; throws AK_E_SHAPE if a kernel met a listed node outside the table (*invalid
// != 0).
void check_nodes(const Device<int32_t>& invalid, cudaStream_t stream) {
    int32_t bad = 0;
    upload(&bad, invalid.get(), 1, stream);
    if (bad != 0) {
        throw Failure{AK_E_SHAPE};
    }
}

// The float64 fine readout on `stream`, band by band; waits for it.
void fine_readout(const CudaSlab& s, cudaStream_t stream, const ak_slab_fine& fine,
                  const double* deviation, double* chi) {
    const int64_t n_e = s.n_velocity * s.n_ground, n_t = s.n_velocity * s.n_table;
    const int64_t n = s.n_nodes * s.n_defect;
    const int64_t fine_x = fine.factor_x * fine.window_x, fine_y = fine.factor_y * fine.window_y;
    const int64_t columns = fine.window_y + FINE_TAPS - 1, pixels = fine_x * fine_y;
    const int64_t axes = intensity_axes(s), n_readouts = fine.n_readouts;
    const int32_t none = 0;
    const Device<int32_t> invalid = device_copy(&none, 1, stream);
    const int64_t rows =
        band_rows(static_cast<int64_t>(sizeof(double)) *
                          (n_e * columns + (n_t + axes + AK_COMPLEX_PARTS * n_readouts) * fine_y) +
                      columns,
                  fine_x);
    const Device<int32_t> runs = device_copy(fine.runs, AK_COMPLEX_PARTS * fine_x, stream);
    const Device<double> thermal = device_copy(fine.thermal, s.n_table, stream);
    const Device<double> readout =
        device_copy(fine.readout, AK_COMPLEX_PARTS * n_readouts * n * n_t, stream);
    const Device<double> trace = device_copy(fine.trace, n * n_t, stream);
    FineBand b = fine_band(s, fine, rows, runs.get());
    const Device<double> tile = device<double>(rows * n_e * columns);
    const Device<unsigned char> valid = device<unsigned char>(rows * columns);
    const Device<double> delta = device<double>(n_t * b.stride);
    const Device<double> intensity = device<double>(axes * b.stride);
    const Device<double> band_chi = device<double>(AK_COMPLEX_PARTS * n_readouts * b.stride);
    const ChiTables tables{thermal.get(), readout.get(), trace.get()};
    const NodeAxes node_axes{s.device.nodes.get(),
                             s.device.defect_nodes.get(),
                             s.n_nodes,
                             s.n_defect,
                             axes > 1,
                             n_readouts};
    for (int64_t first = 0; first < fine_x; first += rows) {
        b.first = first;
        b.rows = std::min(rows, fine_x - first);
        load_band(b, fine, axes, pixels, intensity.get(), stream);
        tile_kernel<<<blocks(b.rows * columns), THREADS, 0, stream>>>(b, deviation, tile.get(),
                                                                      valid.get());
        check_launch();
        fine_chi_kernel<<<blocks(b.rows * fine_y), THREADS, 0, stream>>>(
            b, tables, node_axes, intensity.get(), tile.get(), valid.get(), delta.get(),
            band_chi.get(), invalid.get());
        check_launch();
        store_band(b, n_readouts, pixels, band_chi.get(), chi, stream);
    }
    check_nodes(invalid, stream);
}

// The float32 fine readout on `stream`, band by band; waits for it.
void fine_readout32(const CudaSlab& s, cudaStream_t stream, const ak_slab_fine& fine,
                    const double* deviation, double* chi) {
    const int64_t n_e = s.n_velocity * s.n_ground;
    const int64_t fine_x = fine.factor_x * fine.window_x, fine_y = fine.factor_y * fine.window_y;
    const int64_t columns = fine.window_y + FINE_TAPS - 1, pixels = fine_x * fine_y;
    const int64_t axes = intensity_axes(s), n_readouts = fine.n_readouts;
    const int32_t none = 0;
    const Device<int32_t> invalid = device_copy(&none, 1, stream);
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
        for (int64_t q = 0; q < n_readouts; q += FINE_READOUTS) {
            const NarrowTables tables =
                launch_tables(s, host, copies, q, std::min<int64_t>(FINE_READOUTS, n_readouts - q));
            double* out = band_chi.get() + AK_COMPLEX_PARTS * q * b.stride;
            with_ground(s.n_ground, [&]<int G>(std::integral_constant<int, G>) {
                const auto launch = axes > 1 ? chi32_kernel<G, CORNERS> : chi32_kernel<G, 2>;
                launch<<<blocks(b.rows * fine_y), THREADS, 0, stream>>>(
                    b, tables, intensity.get(), tile.get(), valid.get(), out, invalid.get());
            });
            check_launch();
        }
        store_band(b, n_readouts, pixels, band_chi.get(), chi, stream);
    }
    check_nodes(invalid, stream);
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
