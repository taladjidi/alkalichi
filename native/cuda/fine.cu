// Fine readout of the CUDA tier-2 slab (ak_slab_fine_chi of alkalichi/cuda.h; the CPU's is
// native/cpu/slab_fine.cpp) and the point restriction of a device intensity (ak_cuda_restrict).
// The fine rows go in bands: per band, one thread per (fine row, tile column) takes the x pass of
// every population into a device tile, then one thread per fine pixel takes the y pass and reads
// chi out. AK_F64: each sum runs in the CPU's order (from 0, taps in order, zero weights skipped)
// into a band of deviations, read out by chi_pixel (slab_pixel.h, the band's pixels as stride), so
// chi is the CPU library's to float64 rounding. AK_F32 and AK_MIXED: the tile, the y pass and the
// readout in float32, as native/metal/fine.cpp's: chi - chi_ref(0) from node tables formed in
// float64 and rounded once, widened and added to chi_ref(0) in float64. The fine deviation is
// never stored whole.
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
    int64_t stride = 0;            // fine pixels of a full band: the deviations' stride
    const int32_t* runs = nullptr; // [fx Wx][2] the fine mask
};

// The float32 tables of chi32_kernel on the device, by value. Per node i and class v, N0 = r_i,v .
// p_th and D0 = tr_i,v . p_th; chi_ref(i) = sum_v N0 / D0.
struct NarrowTables {
    const float4* entry = nullptr;   // [n_nodes][V g] (re r, im r, tr, 0)
    const float4* klass = nullptr;   // [n_nodes][V] (re N0, im N0, D0, 0)
    const float4* step = nullptr;    // [n_nodes][V] klass(i + 1) - klass(i), 0 at the last node
    const float2* offset = nullptr;  // [n_nodes] chi_ref(i) - chi_ref(0)
    const float* nodes = nullptr;    // [n_nodes] I_i, W/m^2
    const float* weight_x = nullptr; // [fx][TAP_PATTERNS][FINE_TAPS] (weight_table)
    const float* weight_y = nullptr; // [fy][TAP_PATTERNS][FINE_TAPS]
    int64_t n_nodes = 0;
    double2 reference = {0.0, 0.0}; // chi_ref(0)
};

// The host arrays of NarrowTables, formed in float64 and rounded once.
struct HostTables {
    std::vector<float4> entry, klass, step;
    std::vector<float2> offset;
    std::vector<float> nodes, weight_x, weight_y;
    double2 reference = {0.0, 0.0};
};

// Device copies of HostTables.
struct DeviceTables32 {
    Device<float4> entry, klass, step;
    Device<float2> offset;
    Device<float> nodes, weight_x, weight_y;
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

// chi of fine pixel i of the band: node lookup at its intensity, on the fine mask the y pass of
// interpolate_column (slab_fine.cpp) into delta[e][i], then chi_pixel.
__global__ void fine_chi_kernel(FineBand b, ChiTables tables, const double* nodes, int64_t n_nodes,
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
    node_lookup(nodes, n_nodes, intensity[i], node, t);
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
    chi_pixel(geo.n_ground, geo.n_velocity, b.stride, tables.thermal,
              tables.readout + AK_COMPLEX_PARTS * node * n_e, tables.trace + node * n_e, t,
              on_mask ? delta + i : nullptr, chi + AK_COMPLEX_PARTS * i);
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
    chi[AK_COMPLEX_PARTS * i] = tables.reference.x + static_cast<double>(sum.x);
    chi[AK_COMPLEX_PARTS * i + 1] = tables.reference.y + static_cast<double>(sum.y);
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

// entry[e] = (re r, im r, tr, 0) of every node and population, rounded to float32.
std::vector<float4> entry_table(const SlabTables& s, const ak_slab_fine& fine) {
    const int64_t count = s.n_nodes * s.n_velocity * s.n_ground;
    std::vector<float4> entry(static_cast<std::size_t>(count));
    for (int64_t e = 0; e < count; ++e) {
        entry[static_cast<std::size_t>(e)] =
            make_float4(static_cast<float>(fine.readout[AK_COMPLEX_PARTS * e]),
                        static_cast<float>(fine.readout[AK_COMPLEX_PARTS * e + 1]),
                        static_cast<float>(fine.trace[e]), 0.0f);
    }
    return entry;
}

// klass, step, offset and reference of HostTables from the class sums (slab_fine.h) of every node.
void class_tables(const SlabTables& s, const ak_slab_fine& fine, HostTables& h) {
    const int64_t n = s.n_nodes, n_v = s.n_velocity;
    const ClassSums sums = class_sums(s, fine);
    h.klass.resize(sums.num.size());
    h.step.resize(sums.num.size());
    h.offset.resize(static_cast<std::size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t v = 0; v < n_v; ++v) {
            const auto k = static_cast<std::size_t>(i * n_v + v);
            const std::size_t next = i + 1 < n ? k + static_cast<std::size_t>(n_v) : k;
            const std::complex<double> step = sums.num[next] - sums.num[k];
            h.klass[k] = make_float4(static_cast<float>(sums.num[k].real()),
                                     static_cast<float>(sums.num[k].imag()),
                                     static_cast<float>(sums.den[k]), 0.0f);
            h.step[k] =
                make_float4(static_cast<float>(step.real()), static_cast<float>(step.imag()),
                            static_cast<float>(sums.den[next] - sums.den[k]), 0.0f);
        }
        const std::complex<double> change =
            sums.reference[static_cast<std::size_t>(i)] - sums.reference[0];
        h.offset[static_cast<std::size_t>(i)] =
            make_float2(static_cast<float>(change.real()), static_cast<float>(change.imag()));
    }
    h.reference = make_double2(sums.reference[0].real(), sums.reference[0].imag());
}

HostTables host_tables(const SlabTables& s, const ak_slab_fine& fine) {
    HostTables h;
    h.entry = entry_table(s, fine);
    class_tables(s, fine, h);
    h.nodes.assign(s.nodes.begin(), s.nodes.end()); // rounded to float32
    h.weight_x = weight_table(fine.factor_x);
    h.weight_y = weight_table(fine.factor_y);
    return h;
}

DeviceTables32 device_tables(const HostTables& h, cudaStream_t stream) {
    return {device_copy(h.entry.data(), std::ssize(h.entry), stream),
            device_copy(h.klass.data(), std::ssize(h.klass), stream),
            device_copy(h.step.data(), std::ssize(h.step), stream),
            device_copy(h.offset.data(), std::ssize(h.offset), stream),
            device_copy(h.nodes.data(), std::ssize(h.nodes), stream),
            device_copy(h.weight_x.data(), std::ssize(h.weight_x), stream),
            device_copy(h.weight_y.data(), std::ssize(h.weight_y), stream)};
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

// Band b's intensity into the device scratch `intensity`, on `stream`.
void load_band(const FineBand& b, const ak_slab_fine& fine, double* intensity,
               cudaStream_t stream) {
    check(cudaMemcpyAsync(intensity, fine.intensity + b.first * b.fine_y,
                          b.rows * b.fine_y * sizeof(double), cudaMemcpyDefault, stream));
}

// Band b's chi from the device scratch `band_chi` into chi, on `stream`.
void store_band(const FineBand& b, const double* band_chi, double* chi, cudaStream_t stream) {
    check(cudaMemcpyAsync(chi + AK_COMPLEX_PARTS * b.first * b.fine_y, band_chi,
                          AK_COMPLEX_PARTS * b.rows * b.fine_y * sizeof(double), cudaMemcpyDefault,
                          stream));
}

// The float64 fine readout on `stream`, band by band; waits for it.
void fine_readout(const CudaSlab& s, cudaStream_t stream, const ak_slab_fine& fine,
                  const double* deviation, double* chi) {
    const int64_t n_e = s.n_velocity * s.n_ground;
    const int64_t fine_x = fine.factor_x * s.window_x, fine_y = fine.factor_y * s.window_y;
    const int64_t columns = s.window_y + FINE_TAPS - 1;
    const int64_t rows =
        band_rows(static_cast<int64_t>(sizeof(double)) *
                          (n_e * (columns + fine_y) + (1 + AK_COMPLEX_PARTS) * fine_y) +
                      columns,
                  fine_x);
    const Device<int32_t> runs = device_copy(fine.runs, AK_COMPLEX_PARTS * fine_x, stream);
    const Device<double> thermal = device_copy(fine.thermal, s.n_ground, stream);
    const Device<double> readout =
        device_copy(fine.readout, AK_COMPLEX_PARTS * s.n_nodes * n_e, stream);
    const Device<double> trace = device_copy(fine.trace, s.n_nodes * n_e, stream);
    FineBand b = fine_band(s, fine, rows, runs.get());
    const Device<double> tile = device<double>(rows * n_e * columns);
    const Device<unsigned char> valid = device<unsigned char>(rows * columns);
    const Device<double> delta = device<double>(n_e * b.stride);
    const Device<double> intensity = device<double>(b.stride);
    const Device<double> band_chi = device<double>(AK_COMPLEX_PARTS * b.stride);
    const ChiTables tables{thermal.get(), readout.get(), trace.get()};
    for (int64_t first = 0; first < fine_x; first += rows) {
        b.first = first;
        b.rows = std::min(rows, fine_x - first);
        load_band(b, fine, intensity.get(), stream);
        tile_kernel<<<blocks(b.rows * columns), THREADS, 0, stream>>>(b, deviation, tile.get(),
                                                                      valid.get());
        check_launch();
        fine_chi_kernel<<<blocks(b.rows * fine_y), THREADS, 0, stream>>>(
            b, tables, s.device.nodes.get(), s.n_nodes, intensity.get(), tile.get(), valid.get(),
            delta.get(), band_chi.get());
        check_launch();
        store_band(b, band_chi.get(), chi, stream);
    }
    check(cudaStreamSynchronize(stream));
}

// The float32 fine readout on `stream`, band by band; waits for it.
void fine_readout32(const CudaSlab& s, cudaStream_t stream, const ak_slab_fine& fine,
                    const double* deviation, double* chi) {
    const int64_t n_e = s.n_velocity * s.n_ground;
    const int64_t fine_x = fine.factor_x * s.window_x, fine_y = fine.factor_y * s.window_y;
    const int64_t columns = s.window_y + FINE_TAPS - 1;
    const int64_t rows =
        band_rows(static_cast<int64_t>(sizeof(float)) * n_e * columns + columns +
                      static_cast<int64_t>(sizeof(double)) * (1 + AK_COMPLEX_PARTS) * fine_y,
                  fine_x);
    const Device<int32_t> runs = device_copy(fine.runs, AK_COMPLEX_PARTS * fine_x, stream);
    const HostTables host = host_tables(s, fine);
    const DeviceTables32 copies = device_tables(host, stream);
    const NarrowTables tables{copies.entry.get(),    copies.klass.get(), copies.step.get(),
                              copies.offset.get(),   copies.nodes.get(), copies.weight_x.get(),
                              copies.weight_y.get(), s.n_nodes,          host.reference};
    FineBand b = fine_band(s, fine, rows, runs.get());
    const Device<float> tile = device<float>(rows * n_e * columns);
    const Device<unsigned char> valid = device<unsigned char>(rows * columns);
    const Device<double> intensity = device<double>(b.stride);
    const Device<double> band_chi = device<double>(AK_COMPLEX_PARTS * b.stride);
    for (int64_t first = 0; first < fine_x; first += rows) {
        b.first = first;
        b.rows = std::min(rows, fine_x - first);
        load_band(b, fine, intensity.get(), stream);
        rows32_kernel<<<blocks(b.rows * columns), THREADS, 0, stream>>>(
            b, tables.weight_x, deviation, tile.get(), valid.get());
        check_launch();
        with_ground(s.n_ground, [&]<int G>(std::integral_constant<int, G>) {
            chi32_kernel<G><<<blocks(b.rows * fine_y), THREADS, 0, stream>>>(
                b, tables, intensity.get(), tile.get(), valid.get(), band_chi.get());
        });
        check_launch();
        store_band(b, band_chi.get(), chi, stream);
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
