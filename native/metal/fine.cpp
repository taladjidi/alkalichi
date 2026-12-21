// Fine readout of a coarse slab on the Apple GPU (ak_slab_fine_chi of alkalichi/metal.h): the
// semantics of native/cpu/slab_fine.cpp in float32 on the device. The host narrows the window's
// deviation patch (the box rows and columns the stencils reach, FINE_FIRST to FINE_TAPS - 1 +
// FINE_FIRST past the window, wrapped) and the fine intensity; slab.metal's fine_rows interpolates
// the patch along x into a tile of fine rows, a band at a time, and fine_chi reads each fine
// pixel's chi out of it as the change from chi_ref(0), with the node tables formed in float64 here
// (fine_chi_grid on a slab of two intensity axes, for every readout table). The host adds
// chi_ref(0) in float64 while widening to complex128.
#include "slab.h"

#include <algorithm>
#include <cmath>
#include <complex>

#include "export.h"
#include "pool.h"
#include "slab_fine.h"

namespace {

// Bytes of the x-pass tile of one band at most: 4 bands of the 1024^2 map at f = 4 (n_e 115,
// 261 patch columns: 120 KB per fine row).
constexpr std::size_t TILE_BYTES = std::size_t{32} << 20;
constexpr int64_t PATCH_CHUNK = 8;       // patch rows per pool chunk of the narrowing
constexpr int64_t WIDEN_CHUNK = 1 << 16; // floats per pool chunk of the widening
constexpr int64_t ENTRY = 4, CLASS = 4;  // floats per entry and per class row of the tables

// slab.metal FineGeo.
struct FineGeo {
    uint32_t factor_x, factor_y;
    uint32_t patch_x, patch_y;
    uint32_t fine_y;
    uint32_t first_row, band_rows;
    uint32_t n_velocity, n_nodes;
    uint32_t n_defect, n_readouts, fine_pixels;
};

// Device buffers of the fine readout, kept on the slab (MetalSlab::fine) and grown on demand.
struct FineBuffers {
    Buffer patch, on_mask, intensity, runs, tile, valid, chi, tables;
};

// Byte offsets in FineBuffers::tables (slab.metal fine_chi and fine_chi_grid), n = n_nodes
// n_defect: entry [n_readouts][n][V g] float4, klass [n_readouts][corners][n][V] float4,
// offset [n_readouts][n] float2, nodes [n_nodes], inverse_step [n_nodes], defect_nodes
// [n_defect], defect_inverse_step [n_defect]; the *_bytes are one table's.
struct TableLayout {
    int64_t corners; // klass rows of a node and class: N0 and its steps, 2 or 4 on two axes
    std::size_t entry_bytes, klass_bytes, offset_bytes;
    std::size_t entry = 0, klass, offset, nodes, inverse_step, defect_nodes, defect_inverse_step,
                bytes;
    TableLayout(const SlabTables& s, int64_t n_readouts) : corners(s.n_defect > 1 ? 4 : 2) {
        const auto n = static_cast<std::size_t>(s.n_nodes * s.n_defect);
        const auto tables = static_cast<std::size_t>(n_readouts);
        entry_bytes =
            n * static_cast<std::size_t>(s.n_velocity * s.n_ground * ENTRY) * sizeof(float);
        klass_bytes = n * static_cast<std::size_t>(corners * s.n_velocity * CLASS) * sizeof(float);
        offset_bytes = 2 * n * sizeof(float);
        klass = entry + tables * entry_bytes;
        offset = klass + tables * klass_bytes;
        nodes = offset + tables * offset_bytes;
        inverse_step = nodes + static_cast<std::size_t>(s.n_nodes) * sizeof(float);
        defect_nodes = inverse_step + static_cast<std::size_t>(s.n_nodes) * sizeof(float);
        defect_inverse_step = defect_nodes + static_cast<std::size_t>(s.n_defect) * sizeof(float);
        bytes = defect_inverse_step + static_cast<std::size_t>(s.n_defect) * sizeof(float);
    }
};

// b, or a new zeroed buffer of `bytes` if it is smaller.
void fit(MTL::Device* device, Buffer& b, std::size_t bytes) {
    if (b.get() == nullptr || b.get()->length() < bytes) {
        b = shared_buffer(device, bytes);
    }
}

// One axis's nodes in float32 and inverse_step[i] = 1 / log(I_(i+1) / I_i) (0 at the last;
// unused at node 0).
void fill_nodes(const std::vector<double>& source, int64_t n, float* nodes, float* inverse_step) {
    for (int64_t i = 0; i < n; ++i) {
        const auto at = static_cast<std::size_t>(i);
        nodes[i] = static_cast<float>(source[at]);
        inverse_step[i] =
            i + 1 == n ? 0.0f : static_cast<float>(1.0 / std::log(source[at + 1] / source[at]));
    }
}

// row[0..2] = (re, im, den) of N0 at klass row `to` less row `from` of sums, 0 off the table.
void class_step(const ClassSums& sums, int64_t from, int64_t to, bool inside, float* row) {
    const auto f = static_cast<std::size_t>(from), t = static_cast<std::size_t>(to);
    const std::complex<double> step = inside ? sums.num[t] - sums.num[f] : 0.0;
    row[0] = static_cast<float>(step.real());
    row[1] = static_cast<float>(step.imag());
    row[2] = static_cast<float>(inside ? sums.den[t] - sums.den[f] : 0.0);
}

// The node tables (TableLayout) from the call's readout tables, trace and thermal, formed in
// float64 and rounded once; returns chi_ref(0) of each table. N0, D0 and chi_ref per node (i, k)
// and class are class_sums (slab_fine.h); klass holds N0, then the steps to node i + 1 and, on two
// axes, to (i, k + 1) and (i + 1, k + 1) (0 past the last node); offset[i, k] = chi_ref(i, k) -
// chi_ref(0, 0).
std::vector<std::complex<double>> fill_tables(const SlabTables& s, const ak_slab_fine& fine,
                                              const TableLayout& at, char* out) {
    const int64_t g = s.n_ground, n_v = s.n_velocity, n_e = n_v * g, d = s.n_defect;
    const int64_t n = s.n_nodes * d;
    std::vector<std::complex<double>> base;
    for (int64_t r = 0; r < fine.n_readouts; ++r) {
        const auto table = static_cast<std::size_t>(r);
        auto* entry = reinterpret_cast<float*>(out + at.entry + table * at.entry_bytes);
        auto* klass = reinterpret_cast<float*>(out + at.klass + table * at.klass_bytes);
        auto* offset = reinterpret_cast<float*>(out + at.offset + table * at.offset_bytes);
        const double* readout = fine.readout + 2 * r * n * n_e;
        const ClassSums sums = class_sums(s, fine, r);
        for (int64_t e = 0; e < n * n_e; ++e) {
            entry[ENTRY * e] = static_cast<float>(readout[2 * e]);
            entry[ENTRY * e + 1] = static_cast<float>(readout[2 * e + 1]);
            entry[ENTRY * e + 2] = static_cast<float>(fine.trace[e]);
        }
        for (int64_t q = 0; q < n; ++q) {
            const bool along = q / d + 1 < s.n_nodes, across = q % d + 1 < d;
            for (int64_t v = 0; v < n_v; ++v) {
                const int64_t k = q * n_v + v;
                float* row = klass + CLASS * k;
                const auto at_k = static_cast<std::size_t>(k);
                row[0] = static_cast<float>(sums.num[at_k].real());
                row[1] = static_cast<float>(sums.num[at_k].imag());
                row[2] = static_cast<float>(sums.den[at_k]);
                class_step(sums, k, k + d * n_v, along, row + CLASS * n * n_v);
                if (at.corners == 4) {
                    class_step(sums, k, k + n_v, across, row + 2 * CLASS * n * n_v);
                    class_step(sums, k, k + (d + 1) * n_v, along && across,
                               row + 3 * CLASS * n * n_v);
                } // else: one axis, no steps across
            }
            const std::complex<double> change =
                sums.reference[static_cast<std::size_t>(q)] - sums.reference[0];
            offset[2 * q] = static_cast<float>(change.real());
            offset[2 * q + 1] = static_cast<float>(change.imag());
        }
        base.push_back(sums.reference[0]);
    }
    fill_nodes(s.nodes, s.n_nodes, reinterpret_cast<float*>(out + at.nodes),
               reinterpret_cast<float*>(out + at.inverse_step));
    if (d > 1) {
        fill_nodes(s.defect_nodes, d, reinterpret_cast<float*>(out + at.defect_nodes),
                   reinterpret_cast<float*>(out + at.defect_inverse_step));
    } // else: one axis, no defect nodes
    return base;
}

// Patch columns [b0, b1) at consecutive box columns from column0: one run, or more where the
// patch wraps around the box.
struct ColumnRun {
    int64_t b0, b1, column0;
};

std::vector<ColumnRun> column_runs(const SlabTables& s, int64_t patch_y) {
    std::vector<ColumnRun> runs;
    for (int64_t b = 0; b < patch_y; ++b) {
        const int64_t column = wrap_index(s.offset_y + FINE_FIRST + b, s.box_y);
        if (runs.empty() || column != runs.back().column0 + b - runs.back().b0) {
            runs.push_back({b, b + 1, column});
        } else {
            runs.back().b1 = b + 1;
        }
    }
    return runs;
}

// Patch row `item` = e patch_x + a: patch[e][a][b] = deviation_e at box row offset_x + FINE_FIRST
// + a and the run's box column of b, 0 off the mask; for e = 0 also on_mask[a][b]. T: the
// state's float or double.
template <typename T>
void patch_row(const SlabTables& s, const T* deviation, const FineGeo& fg,
               const std::vector<ColumnRun>& runs, int64_t item, float* patch,
               unsigned char* on_mask) {
    const int64_t e = item / fg.patch_x, a = item % fg.patch_x;
    const RowSpan& span =
        s.rows[static_cast<std::size_t>(wrap_index(s.offset_x + FINE_FIRST + a, s.box_x))];
    const T* source = deviation + e * s.pixels + span.packed - span.start;
    float* out = patch + item * fg.patch_y;
    unsigned char* mask = on_mask + a * fg.patch_y;
    std::fill_n(out, fg.patch_y, 0.0f);
    if (e == 0) {
        std::fill_n(mask, fg.patch_y, 0);
    }
    for (const ColumnRun& run : runs) {
        const int64_t first = std::max(run.column0, span.start);
        const int64_t last = std::min(run.column0 + run.b1 - run.b0, span.end);
        const int64_t shift = run.b0 - run.column0; // b of box column j is j + shift
        for (int64_t j = first; j < last; ++j) {
            out[j + shift] = static_cast<float>(source[j]);
        }
        if (e == 0 && first < last) {
            std::fill(mask + first + shift, mask + last + shift, 1);
        }
    }
}

template <typename T>
void fill_patch(const SlabTables& s, const T* deviation, const FineGeo& fg, int32_t threads,
                float* patch, unsigned char* on_mask) {
    const std::vector<ColumnRun> runs = column_runs(s, fg.patch_y);
    const int64_t rows = s.n_velocity * s.n_ground * fg.patch_x;
    parallel_for(rows, threads, PATCH_CHUNK, [&](int64_t item, int32_t) {
        patch_row(s, deviation, fg, runs, item, patch, on_mask);
    });
}

// Chunk c of chi = base + in over n floats (re, im interleaved).
void widen_chunk(const float* in, std::complex<double> base, int64_t n, int64_t c, double* chi) {
    const int64_t end = std::min(n, (c + 1) * WIDEN_CHUNK);
    for (int64_t i = c * WIDEN_CHUNK; i < end; i += 2) {
        chi[i] = base.real() + static_cast<double>(in[i]);
        chi[i + 1] = base.imag() + static_cast<double>(in[i + 1]);
    }
}

// fine_rows then the readout per band of band_rows fine rows, in one command buffer: fine_chi
// per readout table, or fine_chi_grid per FINE_READOUTS tables on two axes.
void run_bands(const MetalSlab& s, const FineBuffers& b, FineGeo fg, const TableLayout& at,
               int64_t n_readouts, int64_t fine_x, int64_t band_rows) {
    const bool grid = s.n_defect > 1;
    const int64_t per = grid ? FINE_READOUTS : 1;
    Batch batch(s);
    MTL::ComputeCommandEncoder* e = batch.encoder();
    const MTL::Size group(PIXEL_GROUP_X, PIXEL_GROUP_Y, 1);
    for (int64_t first = 0; first < fine_x; first += band_rows) {
        fg.first_row = static_cast<uint32_t>(first);
        fg.band_rows = static_cast<uint32_t>(std::min(band_rows, fine_x - first));
        e->setComputePipelineState(s.kernels->fine_rows.get());
        e->setBytes(&fg, sizeof(fg), 0);
        e->setBuffer(b.patch.get(), 0, 1);
        e->setBuffer(b.on_mask.get(), 0, 2);
        e->setBuffer(b.tile.get(), 0, 3);
        e->setBuffer(b.valid.get(), 0, 4);
        e->dispatchThreads(MTL::Size(fg.patch_y, fg.band_rows, 1), group);
        e->setComputePipelineState(grid ? s.kernels->fine_chi_grid.get()
                                        : s.kernels->fine_chi.get());
        e->setBuffer(b.intensity.get(), 0, 1);
        e->setBuffer(b.runs.get(), 0, 2);
        e->setBuffer(b.tables.get(), at.nodes, 5);
        e->setBuffer(b.tables.get(), at.inverse_step, 6);
        e->setBuffer(b.tables.get(), at.defect_nodes, 11);
        e->setBuffer(b.tables.get(), at.defect_inverse_step, 12);
        for (int64_t r = 0; r < n_readouts; r += per) {
            const auto table = static_cast<std::size_t>(r);
            fg.n_readouts = static_cast<uint32_t>(std::min(per, n_readouts - r));
            e->setBytes(&fg, sizeof(fg), 0);
            e->setBuffer(b.tables.get(), at.entry + table * at.entry_bytes, 7);
            e->setBuffer(b.tables.get(), at.klass + table * at.klass_bytes, 8);
            e->setBuffer(b.tables.get(), at.offset + table * at.offset_bytes, 9);
            e->setBuffer(b.chi.get(), table * fg.fine_pixels * 2 * sizeof(float), 10);
            e->dispatchThreads(MTL::Size(fg.fine_y, fg.band_rows, 1), group);
        }
    }
    batch.run();
}

template <typename T>
void fine_readout(MetalSlab& s, const ak_context& ctx, const ak_slab_fine& fine, const T* deviation,
                  double* chi) {
    const int32_t threads = std::clamp<int32_t>(ctx.n_threads, 1, Pool::max_threads());
    const int64_t n_e = s.n_velocity * s.n_ground, fine_x = fine.factor_x * s.window_x;
    const int64_t fine_y = fine.factor_y * s.window_y, pixels = fine_x * fine_y;
    const int64_t axes = s.n_defect > 1 ? 2 : 1, n_readouts = fine.n_readouts;
    const FineGeo fg{static_cast<uint32_t>(fine.factor_x),
                     static_cast<uint32_t>(fine.factor_y),
                     static_cast<uint32_t>(s.window_x + FINE_TAPS - 1),
                     static_cast<uint32_t>(s.window_y + FINE_TAPS - 1),
                     static_cast<uint32_t>(fine_y),
                     0,
                     0,
                     static_cast<uint32_t>(s.n_velocity),
                     static_cast<uint32_t>(s.n_nodes),
                     static_cast<uint32_t>(s.n_defect),
                     0,
                     static_cast<uint32_t>(pixels)};
    const auto row_bytes = static_cast<std::size_t>(n_e) * fg.patch_y * sizeof(float);
    const int64_t band_rows =
        std::clamp<int64_t>(static_cast<int64_t>(TILE_BYTES / row_bytes), 1, fine_x);
    const TableLayout at(s, n_readouts);
    // else: the last call's buffers, grown below if this one needs more
    if (s.fine == nullptr) {
        s.fine = std::make_shared<FineBuffers>();
    }
    FineBuffers& b = *std::static_pointer_cast<FineBuffers>(s.fine);
    const std::size_t patch = static_cast<std::size_t>(fg.patch_x) * fg.patch_y;
    fit(s.device, b.patch, static_cast<std::size_t>(n_e) * patch * sizeof(float));
    fit(s.device, b.on_mask, patch);
    fit(s.device, b.intensity, static_cast<std::size_t>(axes * pixels) * sizeof(float));
    fit(s.device, b.runs, static_cast<std::size_t>(2 * fine_x) * sizeof(int32_t));
    fit(s.device, b.tile, static_cast<std::size_t>(band_rows) * row_bytes);
    fit(s.device, b.valid, static_cast<std::size_t>(band_rows) * fg.patch_y);
    fit(s.device, b.chi, static_cast<std::size_t>(n_readouts * 2 * pixels) * sizeof(float));
    fit(s.device, b.tables, at.bytes);
    const std::vector<std::complex<double>> base = fill_tables(s, fine, at, host<char>(b.tables));
    fill_patch(s, deviation, fg, threads, host<float>(b.patch), host<unsigned char>(b.on_mask));
    narrow(fine.intensity, host<float>(b.intensity), axes * pixels, threads);
    std::copy_n(fine.runs, 2 * fine_x, host<int32_t>(b.runs));
    run_bands(s, b, fg, at, n_readouts, fine_x, band_rows);
    for (int64_t r = 0; r < n_readouts; ++r) {
        const float* out = host<float>(b.chi) + r * 2 * pixels;
        const std::complex<double> table_base = base[static_cast<std::size_t>(r)];
        parallel_for((2 * pixels + WIDEN_CHUNK - 1) / WIDEN_CHUNK, threads, 1,
                     [&](int64_t c, int32_t) {
                         widen_chunk(out, table_base, 2 * pixels, c, chi + r * 2 * pixels);
                     });
    }
}

} // namespace

extern "C" AK_EXPORT ak_status ak_slab_fine_chi(ak_slab slab, const ak_context* ctx,
                                                const ak_slab_fine* fine, const double* deviation,
                                                double* chi) {
    try {
        const std::shared_ptr<MetalSlab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        const ak_status context = check_state_context(ctx);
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
        if (ctx->precision == AK_F32) {
            fine_readout(*found, *ctx, *fine, reinterpret_cast<const float*>(deviation), chi);
        } else {
            fine_readout(*found, *ctx, *fine, deviation, chi);
        }
        return AK_OK;
    } catch (const Failure& failure) {
        return failure.status;
    } catch (...) { // std::bad_alloc, or a pool thread that cannot start
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT ak_status ak_slab_fine_chi_device(ak_slab slab, const ak_context* ctx,
                                                       const ak_slab_fine* fine,
                                                       const ak_metal_buffer* deviation,
                                                       ak_metal_buffer* chi) {
    try {
        const std::shared_ptr<MetalSlab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        const ak_status context = check_state_context(ctx);
        if (context != AK_OK) {
            return context;
        }
        if (fine == nullptr || fine->intensity == nullptr || fine->factor_x < 1 ||
            fine->factor_y < 1) {
            return AK_E_ARG;
        }
        if (found->radial != nullptr || found->weights) {
            return AK_E_SHAPE; // plane slabs only, one or two axes
        }
        const int64_t axes = found->n_defect > 1 ? 2 : 1;
        const std::size_t intensity_need =
            static_cast<std::size_t>(axes * fine->factor_x * found->window_x * fine->factor_y *
                                     found->window_y * sizeof(double));
        HeldBuffers helds; // released on every exit, including a throw from fine_readout
        ak_status checked =
            check_metal_contents(fine->intensity, found->device, intensity_need, &helds.intensity);
        if (checked != AK_OK) {
            return checked;
        }
        const std::size_t state_need =
            static_cast<std::size_t>(found->n_velocity * found->n_ground * found->pixels *
                                     (ctx->precision == AK_F32 ? sizeof(float) : sizeof(double)));
        const std::size_t chi_need = static_cast<std::size_t>(
            std::max<int32_t>(fine->n_readouts, 0) * fine->factor_x * found->window_x *
            fine->factor_y * found->window_y * AK_COMPLEX_PARTS * sizeof(double));
        void *deviation_ptr = nullptr, *chi_ptr = nullptr;
        if (deviation != nullptr) {
            checked = check_metal_buffer(deviation->buffer, found->device, state_need,
                                         &deviation_ptr, &helds.deviation);
        }
        if (checked == AK_OK && chi != nullptr) {
            checked =
                check_metal_buffer(chi->buffer, found->device, chi_need, &chi_ptr, &helds.chi);
        }
        if (checked != AK_OK || deviation == nullptr || chi == nullptr) {
            return checked == AK_OK ? AK_E_ARG : checked;
        }
        checked = check_fine(*found, fine, static_cast<const double*>(deviation_ptr),
                             static_cast<double*>(chi_ptr));
        if (checked != AK_OK) {
            return checked;
        }
        std::lock_guard<std::mutex> hold(found->busy);
        if (ctx->precision == AK_F32) {
            fine_readout(*found, *ctx, *fine, reinterpret_cast<const float*>(deviation_ptr),
                         static_cast<double*>(chi_ptr));
        } else {
            fine_readout(*found, *ctx, *fine, static_cast<const double*>(deviation_ptr),
                         static_cast<double*>(chi_ptr));
        }
        return AK_OK;
    } catch (const Failure& failure) {
        return failure.status;
    } catch (...) { // std::bad_alloc, or a pool thread that cannot start
        return AK_E_MEMORY;
    }
}
