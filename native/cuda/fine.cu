// Fine readout of the CUDA tier-2 slab (ak_slab_fine_chi of alkalichi/cuda.h; the CPU's is
// native/cpu/slab_fine.cpp) and the point restriction of a device intensity (ak_cuda_restrict).
// The fine rows go in bands: per band, one thread per (fine row, tile column) takes the x pass of
// every population into a device tile, then one thread per fine pixel takes the y pass into a
// band of deviations and reads chi out there (chi_pixel of slab_pixel.h, the band's pixels as
// stride). Each sum runs in the CPU's order (from 0, taps in order, zero weights skipped), so chi
// is the CPU library's to float64 rounding; the fine deviation is never stored whole.
#include <algorithm>
#include <mutex>

#include "alkalichi/cuda.h"
#include "checks.h"
#include "export.h"
#include "slab.h"
#include "slab_fine.h"
#include "slab_pixel.h"

namespace {

// Device scratch of one band of fine rows, bytes: tile, deviations, intensity and chi. A choice:
// 0.8 % of the RTX 3050's 8 GB; the readout's peak was 64-66 MiB above the solve's at 1024^2 and
// 2048^2 (bench_slab_fine.py, 2026-12-04).
constexpr int64_t FINE_BAND_BYTES = int64_t{64} << 20;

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
            } else {
                // off the mask or a zero weight: adds nothing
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
                if (wy[k] != 0.0) {
                    sum += wy[k] * row[e * b.columns + k];
                } else {
                    // no tap of this column on the mask, or a zero weight: adds nothing
                }
            }
            delta[e * b.stride + i] = sum;
        }
    } else {
        // off the fine mask: thermal populations, as chi_readout off the cell
    }
    chi_pixel(geo.n_ground, geo.n_velocity, b.stride, tables.thermal,
              tables.readout + PARTS * node * n_e, tables.trace + node * n_e, t,
              on_mask ? delta + i : nullptr, chi + PARTS * i);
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

// The fine readout on `stream`, band by band; waits for it.
void fine_readout(const CudaSlab& s, cudaStream_t stream, const ak_slab_fine& fine,
                  const double* deviation, double* chi) {
    const int64_t n_e = s.n_velocity * s.n_ground;
    const int64_t fine_x = fine.factor_x * s.window_x, fine_y = fine.factor_y * s.window_y;
    const int64_t columns = s.window_y + FINE_TAPS - 1;
    const int64_t row_bytes =
        static_cast<int64_t>(sizeof(double)) * (n_e * (columns + fine_y) + (1 + PARTS) * fine_y) +
        columns;
    const int64_t rows = std::clamp(FINE_BAND_BYTES / row_bytes, int64_t{1}, fine_x);
    const Device<int32_t> runs = device_copy(fine.runs, PARTS * fine_x, stream);
    const Device<double> thermal = device_copy(fine.thermal, s.n_ground, stream);
    const Device<double> readout = device_copy(fine.readout, PARTS * s.n_nodes * n_e, stream);
    const Device<double> trace = device_copy(fine.trace, s.n_nodes * n_e, stream);
    FineBand b;
    b.geo = geometry(s);
    b.box_x = s.box_x;
    b.factor_x = fine.factor_x;
    b.factor_y = fine.factor_y;
    b.columns = columns;
    b.fine_y = fine_y;
    b.stride = rows * fine_y;
    b.runs = runs.get();
    const Device<double> tile = device<double>(rows * n_e * columns);
    const Device<unsigned char> valid = device<unsigned char>(rows * columns);
    const Device<double> delta = device<double>(n_e * b.stride);
    const Device<double> intensity = device<double>(b.stride);
    const Device<double> band_chi = device<double>(PARTS * b.stride);
    const ChiTables tables{thermal.get(), readout.get(), trace.get()};
    for (int64_t first = 0; first < fine_x; first += rows) {
        b.first = first;
        b.rows = std::min(rows, fine_x - first);
        const int64_t count = b.rows * fine_y;
        check(cudaMemcpyAsync(intensity.get(), fine.intensity + first * fine_y,
                              count * sizeof(double), cudaMemcpyDefault, stream));
        tile_kernel<<<blocks(b.rows * columns), THREADS, 0, stream>>>(b, deviation, tile.get(),
                                                                      valid.get());
        check_launch();
        fine_chi_kernel<<<blocks(count), THREADS, 0, stream>>>(
            b, tables, s.device.nodes.get(), s.n_nodes, intensity.get(), tile.get(), valid.get(),
            delta.get(), band_chi.get());
        check_launch();
        check(cudaMemcpyAsync(chi + PARTS * first * fine_y, band_chi.get(),
                              PARTS * count * sizeof(double), cudaMemcpyDefault, stream));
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
        const ak_status context = check_device_context(ctx, false);
        if (context != AK_OK) {
            return context;
        }
        const ak_status checked = check_fine(*found, fine, deviation, chi);
        if (checked != AK_OK) {
            return checked;
        }
        std::lock_guard<std::mutex> hold(found->busy);
        fine_readout(*found, static_cast<cudaStream_t>(ctx->stream), *fine, deviation, chi);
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
