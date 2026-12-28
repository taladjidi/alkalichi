// The radial slab solve on the Apple GPU (radial.h): restarted right-preconditioned GMRES of
// native/cpu/slab_solve.cpp (the preconditioner M of the node inverses and of the pixels' own
// (slab_tables.h PixelInverses), the coarse block Q, CGS1, Givens rotations), over every velocity
// class at once. A command buffer holds one whole cycle:
// `restart` Arnoldi steps, the update and the true residual; each class's state lives on the
// device (radial.metal RadialClass), so a class that stops mid-cycle is skipped by the later
// steps, and the host only reads the states between cycles. The HODLR product runs on every class
// in the step at once as simdgroup GEMMs over the field [rows][ncol]. Basis, solution and products
// are float32: a class stops at |r| <= aim tau |d| (RADIAL_AIM_FRACTION) or when a cycle no
// longer gains (RADIAL_STALL_RATIO, native/cpu/radial_control.h). Then each class is certified as
// solve.cpp's plane classes are: r = b - A delta formed in float64 on the host (the host tables and
// the float64 HODLR factors, by the CPU library's product) for the state as stored, and a class
// above the tolerance gets correction solves A e = r on the device, delta += e summed in float64,
// up to MAX_CORRECTIONS times.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include "radial.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "gmres_control.h"
#include "hierarchical.h"
#include "pool.h"
#include "radial_host.h"
#include "slab_pixel.h"

namespace {

constexpr uint32_t GEMM_THREADS = 128; // radial_gemm: 4 SIMD groups
constexpr uint32_t PIXEL_THREADS = 64; // threads of a radial_pixels group
static_assert(MAX_CORRECTIONS == AK_METAL_REFINEMENTS, "metal.h's count of the corrections");
constexpr int64_t CHECK_PIXELS = 128; // pixels of a check task: 15 tasks per class at 1858 pixels

// radial.metal RadialGeo.
struct RadialGeo {
    uint32_t pixels, classes, n, ncol;
    uint32_t n_nodes, n_defect, block, restart;
    uint32_t max_cycles, correction;
    float rate, stall;
    uint32_t n_base, stride;
    uint32_t listed, exact;
};

// radial.metal RadialClass.
struct RadialClass {
    int32_t phase, k, used, cycles, calls, pad;
    float atol, beta, warm;
    float g[RADIAL_RESTART + 1], cs[RADIAL_RESTART], sn[RADIAL_RESTART];
    float r[RADIAL_RESTART * RADIAL_RESTART];
};

// radial.metal Gemm.
struct Gemm {
    uint32_t m, k, lda, a_batch, b_batch, c_batch, b_xor, add;
    int32_t mode;
};

} // namespace

struct Radial : RadialHost {
    std::vector<int64_t> ranks;                          // [levels] padded to GEMM_ROWS
    std::vector<std::size_t> left_at, right_at, sent_at; // float offsets per level
    Buffer factors, sent, row_buffer, window_buffer;
    Buffer state, field, conv, x, y, basis, drive, qv, einv;
    std::vector<PixelInverses> inverses; // [V] of the last solve, float64
    DeviceInverses exact;                // `inverses` in float32
    explicit Radial(MTL::Device* device) : exact(device) {}
};

namespace {

// The float32 factors: the diagonal as is, left_l [size][k'] and right_l [2^(l+1)][k'][half]
// with the rank padded to k' (zero columns and rows).
void float_factors(const MetalSlab& s, Radial& r) {
    const Hierarchical& h = r.h;
    const FactorLayout layout = layout_factors(h, r.size, r.ncol);
    const auto floats = static_cast<std::size_t>(layout.entries);
    const auto sent = static_cast<std::size_t>(layout.sent);
    r.ranks = layout.ranks;
    r.left_at.assign(layout.left_at.begin(), layout.left_at.end());
    r.right_at.assign(layout.right_at.begin(), layout.right_at.end());
    r.sent_at.assign(layout.sent_at.begin(), layout.sent_at.end());
    r.factors = shared_buffer(s.device, floats * sizeof(float));
    r.sent = shared_buffer(s.device, std::max<std::size_t>(sent, 1) * sizeof(float));
    copy_factors(h, layout, r.size, host<float>(r.factors));
}

// A shared buffer of `count` T, or the old one if it has that size.
template <class T> void ensure(const MetalSlab& s, Buffer& b, int64_t count) {
    const auto bytes = static_cast<std::size_t>(std::max<int64_t>(count, 1)) * sizeof(T);
    if (b.get() == nullptr || b.get()->length() != std::max<std::size_t>(bytes, 16)) {
        b = shared_buffer(s.device, bytes);
    }
}

// out = A y of class v at window pixel w, A the float64 table `table` (S or M, [V] class-major) of
// `terms` weighted terms with AK_DEFECT_WEIGHTS (K for S, n_base for M).
void host_matvec(const MetalSlab& s, const double* table, int64_t terms, int64_t v, int32_t w,
                 const double* y, double* out) {
    const int64_t gg = s.n_ground * s.n_ground;
    const double* rows = table + v * s.n_nodes * s.n_defect * gg;
    const auto at = static_cast<std::size_t>(w);
    if (s.weights) {
        matvec_terms<0>(s.n_ground, weighted(s, rows, gg, at, terms), y, out);
    } else if (four_nodes(s)) {
        matvec_corners<0>(s.n_ground, corners(s, rows, gg, at), y, out);
    } else {
        matvec_between<0>(s.n_ground, rows + s.host_index[at] * gg, s.host_weight[at], y, out);
    }
}

// The block of window pixel w's own M of a class, null where M interpolates the node inverses.
const double* exact_block(const MetalSlab& s, const PixelInverses& own, int32_t w) {
    const int32_t k = own.count > 0 ? own.slot[static_cast<std::size_t>(w)] : -1;
    return k >= 0 ? own.blocks.data() + k * s.n_ground * s.n_ground : nullptr;
}

// x = M y of class v at window pixel w: its own inverse or the interpolated ones.
void host_precondition(const MetalSlab& s, const Radial& r, int64_t v, int32_t w, const double* y,
                       double* x) {
    const double* block = exact_block(s, r.inverses[static_cast<std::size_t>(v)], w);
    if (block != nullptr) {
        matvec<0>(s.n_ground, block, y, x);
    } else {
        host_matvec(s, s.inverse.data(), s.n_base, v, w, y, x);
    }
}

// The pixel inverses of every class at tau, on the host and the device.
void prepare_inverses(const MetalSlab& s, Radial& r, double tau, int32_t threads) {
    r.inverses.resize(static_cast<std::size_t>(s.n_velocity));
    parallel_for(s.n_velocity, threads, 1, [&](int64_t v, int32_t) {
        pixel_inverses(s, v, tau, 1, r.inverses[static_cast<std::size_t>(v)]);
    });
    store_inverses(s, r.inverses, threads, r.exact);
}

// Class v's E = Z^T A M Z (column-major z x z, z = g p, entry (a p + i, c p + q)): pixel q's
// M e_c on the diagonal, minus G[row_i][row_q] (gamma_c + S) M e_c in every row (slab_operator.cpp
// block_column).
void block_matrix(const MetalSlab& s, const Radial& r, int64_t v, double* e) {
    const int64_t g = s.n_ground, p = r.block, z = g * p;
    double unit[MAX_GROUND] = {}, xv[MAX_GROUND], pv[MAX_GROUND];
    for (int64_t q = 0; q < p; ++q) {
        const int32_t w = r.windows[static_cast<std::size_t>(q)];
        const int64_t box = r.rows[static_cast<std::size_t>(q)];
        for (int64_t c = 0; c < g; ++c) {
            unit[c] = 1.0;
            host_precondition(s, r, v, w, unit, xv);
            host_matvec(s, s.generator.data(), s.n_defect, v, w, xv, pv);
            unit[c] = 0.0;
            double* column = e + (c * p + q) * z;
            for (int64_t a = 0; a < g; ++a) {
                const double pump = pv[a] + s.rate * xv[a];
                for (int64_t i = 0; i < p; ++i) {
                    const int64_t row = r.rows[static_cast<std::size_t>(i)];
                    column[a * p + i] =
                        -r.h.factors[static_cast<std::size_t>(row * r.h.leaf + box)] * pump;
                }
                column[a * p + q] += xv[a];
            }
        }
    }
}

// einv = E^-1 of every class, float64 by LAPACK (dgetrf, dgetri), stored float32; AK_E_LAPACK
// for a singular E.
void invert_blocks(const MetalSlab& s, const Radial& r, int32_t threads) {
    const int64_t z = s.n_ground * r.block;
    if (z == 0) {
        return;
    }
    std::vector<int> failed(static_cast<std::size_t>(s.n_velocity), 0);
    parallel_for(s.n_velocity, threads, 1, [&](int64_t v, int32_t) {
        std::vector<double> e(static_cast<std::size_t>(z * z));
        std::vector<__LAPACK_int> pivots(static_cast<std::size_t>(z));
        __LAPACK_int n = static_cast<__LAPACK_int>(z), info = 0, query = -1;
        double size = 0.0;
        dgetri_(&n, e.data(), &n, pivots.data(), &size, &query, &info); // the workspace query
        __LAPACK_int lwork = std::max<__LAPACK_int>(static_cast<__LAPACK_int>(size), 1);
        std::vector<double> work(static_cast<std::size_t>(lwork));
        block_matrix(s, r, v, e.data());
        dgetrf_(&n, &n, e.data(), &n, pivots.data(), &info);
        if (info == 0) {
            dgetri_(&n, e.data(), &n, pivots.data(), work.data(), &lwork, &info);
        }
        failed[static_cast<std::size_t>(v)] = info != 0 ? 1 : 0;
        std::copy(e.begin(), e.end(), host<float>(r.einv) + v * z * z);
    });
    if (std::any_of(failed.begin(), failed.end(), [](int f) { return f != 0; })) {
        throw Failure{AK_E_LAPACK};
    }
}

// Each class's reference tau |d| and its drive d / s [V][g][P] (float32 on the device), s its
// device_scale (gmres_control.h).
std::vector<double> fill_drives(const MetalSlab& s, const Radial& r, const double* table,
                                double tau, int32_t threads) {
    const int64_t g = s.n_ground, n = g * s.pixels, rows = s.n_nodes * s.n_defect * g;
    std::vector<double> reference(static_cast<std::size_t>(s.n_velocity));
    float* drive = host<float>(r.drive);
    parallel_for(s.n_velocity, threads, 1, [&](int64_t v, int32_t) {
        std::vector<double> d(static_cast<std::size_t>(n)); // [g][P]
        double pixel[MAX_GROUND], squares = 0.0;
        for (int64_t p = 0; p < s.pixels; ++p) {
            pixel_drive(s, table + v * rows, static_cast<std::size_t>(r.windows[p]), pixel);
            for (int64_t a = 0; a < g; ++a) {
                d[static_cast<std::size_t>(a * s.pixels + p)] = pixel[a];
                squares += pixel[a] * pixel[a];
            }
        }
        reference[static_cast<std::size_t>(v)] = tau * std::sqrt(squares);
        const double scale = device_scale(reference[static_cast<std::size_t>(v)]);
        for (int64_t i = 0; i < n; ++i) {
            drive[v * n + i] = static_cast<float>(d[static_cast<std::size_t>(i)] / scale);
        }
    });
    return reference;
}

// y = M^-1 delta0 / s per pixel, in place on the start (float64: 1 - tau S where M is the pixel's
// own inverse, else the LU of the interpolated M), s the class's device_scale of its reference.
void warm_start(const MetalSlab& s, const Radial& r, const std::vector<double>& reference,
                double tau, int32_t threads) {
    const int64_t g = s.n_ground, n = g * s.pixels, gg = g * g;
    float* y = host<float>(r.y);
    parallel_for(s.n_velocity, threads, 1, [&](int64_t v, int32_t) {
        const double* inverse = s.inverse.data() + v * class_block(s);
        const double* generator = s.generator.data() + v * class_block(s);
        const PixelInverses& own = r.inverses[static_cast<std::size_t>(v)];
        const double scale = device_scale(reference[static_cast<std::size_t>(v)]);
        double values[MAX_GROUND];
        for (int64_t p = 0; p < s.pixels; ++p) {
            const auto w = static_cast<std::size_t>(r.windows[p]);
            for (int64_t a = 0; a < g; ++a) {
                values[a] = y[v * n + a * s.pixels + p];
            }
            if (exact_block(s, own, r.windows[p]) != nullptr) {
                unprecondition_exact<0>(g, corners(s, generator, gg, w), tau, values);
            } else if (s.weights) {
                unprecondition<0>(g, weighted(s, inverse, gg, w, s.n_base), values);
            } else if (four_nodes(s)) {
                unprecondition<0>(g, corners(s, inverse, gg, w), values);
            } else {
                unprecondition<0>(g, inverse + s.host_index[w] * gg, s.host_weight[w], values);
            }
            for (int64_t a = 0; a < g; ++a) {
                y[v * n + a * s.pixels + p] = static_cast<float>(values[a] / scale);
            }
        }
    });
}

RadialGeo radial_geo(const MetalSlab& s, const Radial& r, const ak_slab_problem& p) {
    return {static_cast<uint32_t>(s.pixels),
            static_cast<uint32_t>(s.n_velocity),
            static_cast<uint32_t>(s.n_ground * s.pixels),
            static_cast<uint32_t>(r.ncol),
            static_cast<uint32_t>(s.n_nodes),
            static_cast<uint32_t>(s.n_defect),
            static_cast<uint32_t>(r.block),
            static_cast<uint32_t>(p.restart),
            static_cast<uint32_t>(std::max(p.max_restarts, 0)),
            0,
            static_cast<float>(s.rate),
            static_cast<float>(RADIAL_STALL_RATIO),
            static_cast<uint32_t>(s.weights ? s.n_base : 0),
            static_cast<uint32_t>(s.window_x * s.window_y),
            s.listed ? 1U : 0U,
            r.exact.count > 0 ? 1U : 0U};
}

// Threads of a per-class group of `pipe`: RADIAL_THREADS, or fewer whole SIMD groups.
uint32_t class_threads(MTL::ComputePipelineState* pipe) {
    const auto most = static_cast<uint32_t>(pipe->maxTotalThreadsPerThreadgroup());
    return std::min(RADIAL_THREADS, most / SIMD_WIDTH * SIMD_WIDTH);
}

// Dispatches `pipe` with one group per class.
void dispatch_classes(MTL::ComputeCommandEncoder* e, const MetalSlab& s,
                      MTL::ComputePipelineState* pipe) {
    e->setComputePipelineState(pipe);
    e->dispatchThreadgroups(MTL::Size(static_cast<NS::UInteger>(s.n_velocity), 1, 1),
                            MTL::Size(class_threads(pipe), 1, 1));
}

void encode_gemm(MTL::ComputeCommandEncoder* e, const MetalSlab& s, const Radial& r,
                 const RadialGeo& geo, const Gemm& q, int64_t batches, MTL::Buffer* a,
                 std::size_t a_at, MTL::Buffer* b, std::size_t b_at, MTL::Buffer* c,
                 std::size_t c_at) {
    e->setComputePipelineState(s.kernels->radial_gemm.get());
    e->setBytes(&geo, sizeof(geo), 0);
    e->setBytes(&q, sizeof(q), 1);
    e->setBuffer(r.state.get(), 0, 2);
    e->setBuffer(a, a_at * sizeof(float), 3);
    e->setBuffer(b, b_at * sizeof(float), 4);
    e->setBuffer(c, c_at * sizeof(float), 5);
    e->dispatchThreadgroups(
        MTL::Size(static_cast<NS::UInteger>(r.ncol / static_cast<uint32_t>(GEMM_COLUMNS)),
                  q.m / static_cast<uint32_t>(GEMM_ROWS), static_cast<NS::UInteger>(batches)),
        MTL::Size(GEMM_THREADS, 1, 1));
}

// conv = G * field on the column tiles of the classes in phase `mode`: the sends right_l field of
// every level, the diagonal blocks, then left_l (the partner half's send) per level.
void encode_hodlr(MTL::ComputeCommandEncoder* e, const MetalSlab& s, const Radial& r,
                  const RadialGeo& geo, int32_t mode) {
    const Hierarchical& h = r.h;
    const auto leaf = static_cast<uint32_t>(h.leaf), ncol = static_cast<uint32_t>(r.ncol);
    for (int64_t l = 0; l < h.levels; ++l) {
        const auto level = static_cast<std::size_t>(l);
        const auto k = static_cast<uint32_t>(r.ranks[level]);
        const auto half = static_cast<uint32_t>(h.leaf << (h.levels - l - 1));
        const Gemm send{k, half, half, k * half, half * ncol, k * ncol, 0, 0, mode};
        encode_gemm(e, s, r, geo, send, int64_t{2} << l, r.factors.get(), r.right_at[level],
                    r.field.get(), 0, r.sent.get(), r.sent_at[level]);
    }
    const Gemm diagonal{leaf, leaf, leaf, leaf * leaf, leaf * ncol, leaf * ncol, 0, 0, mode};
    encode_gemm(e, s, r, geo, diagonal, int64_t{1} << h.levels, r.factors.get(), 0, r.field.get(),
                0, r.conv.get(), 0);
    for (int64_t l = 0; l < h.levels; ++l) {
        const auto level = static_cast<std::size_t>(l);
        const auto k = static_cast<uint32_t>(r.ranks[level]);
        const auto half = static_cast<uint32_t>(h.leaf << (h.levels - l - 1));
        const Gemm receive{half, k, k, half * k, k * ncol, half * ncol, 1, 1, mode};
        encode_gemm(e, s, r, geo, receive, int64_t{2} << l, r.factors.get(), r.left_at[level],
                    r.sent.get(), r.sent_at[level], r.conv.get(), 0);
    }
}

// One operator pass over the classes in phase `mode` (radial.metal radial_pixels), then G *.
void encode_radial_operator(MTL::ComputeCommandEncoder* e, const MetalSlab& s, const Radial& r,
                            const RadialGeo& geo, int32_t mode) {
    e->setComputePipelineState(s.kernels->radial_pixels.get());
    e->setBytes(&geo, sizeof(geo), 0);
    e->setBytes(&mode, sizeof(mode), 1);
    MTL::Buffer* buffers[] = {r.state.get(),       r.row_buffer.get(),  r.window_buffer.get(),
                              s.node_index.get(),  s.node_weight.get(), s.defect_weight.get(),
                              s.inverse32.get(),   s.generator32.get(), r.basis.get(),
                              r.qv.get(),          r.y.get(),           r.drive.get(),
                              r.x.get(),           r.field.get(),       r.exact.slot.get(),
                              r.exact.blocks.get()};
    for (std::size_t i = 0; i < std::size(buffers); ++i) {
        e->setBuffer(buffers[i], 0, static_cast<NS::UInteger>(i + 2));
    }
    e->dispatchThreads(
        MTL::Size(static_cast<NS::UInteger>(s.pixels), static_cast<NS::UInteger>(s.n_velocity), 1),
        MTL::Size(PIXEL_THREADS, 1, 1));
    encode_hodlr(e, s, r, geo, mode);
}

// The kernels of radial_arnoldi and radial_residual share their arguments.
void encode_finish(MTL::ComputeCommandEncoder* e, const MetalSlab& s, const Radial& r,
                   const RadialGeo& geo, MTL::ComputePipelineState* pipe) {
    e->setBytes(&geo, sizeof(geo), 0);
    e->setBuffer(r.state.get(), 0, 1);
    e->setBuffer(r.row_buffer.get(), 0, 2);
    e->setBuffer(r.basis.get(), 0, 3);
    e->setBuffer(r.x.get(), 0, 4);
    e->setBuffer(r.conv.get(), 0, 5);
    dispatch_classes(e, s, pipe);
}

// The true residual of the classes in phase PHASE_RESIDUAL (radial_residual also reads the drive).
void encode_residual(MTL::ComputeCommandEncoder* e, const MetalSlab& s, const Radial& r,
                     const RadialGeo& geo) {
    encode_radial_operator(e, s, r, geo, PHASE_RESIDUAL);
    e->setBuffer(r.drive.get(), 0, 6);
    e->setBuffer(r.y.get(), 0, 7);
    encode_finish(e, s, r, geo, s.kernels->radial_residual.get());
}

// One GMRES cycle of every class in it: `restart` Arnoldi steps, the update, the true residual.
void encode_cycle(MTL::ComputeCommandEncoder* e, const MetalSlab& s, const Radial& r,
                  const RadialGeo& geo) {
    for (uint32_t k = 0; k < geo.restart; ++k) {
        if (r.block > 0) {
            e->setComputePipelineState(s.kernels->radial_block.get());
            e->setBytes(&geo, sizeof(geo), 0);
            e->setBuffer(r.state.get(), 0, 1);
            e->setBuffer(r.basis.get(), 0, 2);
            e->setBuffer(r.einv.get(), 0, 3);
            e->setBuffer(r.qv.get(), 0, 4);
            dispatch_classes(e, s, s.kernels->radial_block.get());
        }
        encode_radial_operator(e, s, r, geo, PHASE_ARNOLDI);
        encode_finish(e, s, r, geo, s.kernels->radial_arnoldi.get());
    }
    e->setBytes(&geo, sizeof(geo), 0);
    e->setBuffer(r.state.get(), 0, 1);
    e->setBuffer(r.basis.get(), 0, 2);
    e->setBuffer(r.einv.get(), 0, 3);
    e->setBuffer(r.y.get(), 0, 4);
    dispatch_classes(e, s, s.kernels->radial_update.get());
    encode_residual(e, s, r, geo);
}

bool all_done(const Radial& r, int64_t classes) {
    const RadialClass* c = host<RadialClass>(r.state);
    return std::all_of(c, c + classes, [](const RadialClass& k) { return k.phase == PHASE_DONE; });
}

// Each class's state for a slab solve that stops at aim tau |d| (`reference`), in the units of its
// device problem (over device_scale): a class without drive is done at delta 0, as the CPU's; a
// warm start whose residual exceeds tau |d| is dropped.
void start_states(const MetalSlab& s, const Radial& r, const std::vector<double>& reference,
                  double aim, bool warm) {
    RadialClass* c = host<RadialClass>(r.state);
    const std::size_t n = static_cast<std::size_t>(s.n_ground) * s.pixels;
    for (std::size_t v = 0; v < reference.size(); ++v) {
        const double relative = reference[v] / device_scale(reference[v]); // in [1, 2), 0 or NaN
        c[v] = RadialClass{};
        c[v].atol = static_cast<float>(aim * relative);
        c[v].warm = warm ? static_cast<float>(relative) : 0.0f;
        if (reference[v] == 0.0) {
            c[v].phase = PHASE_DONE;
            std::fill_n(host<float>(r.x) + v * n, n, 0.0f);
        } else {
            c[v].phase = PHASE_RESIDUAL;
        }
    }
}

// The cycles of the classes not done, one command buffer each (the first starts with their true
// residuals), until every class is done or max_restarts + 1 cycles ran.
void run_cycles(const MetalSlab& s, const Radial& r, const RadialGeo& geo, int32_t max_restarts,
                RadialResult& out) {
    for (int32_t cycle = 0; cycle <= std::max(max_restarts, 0) && !all_done(r, s.n_velocity);
         ++cycle) {
        Batch batch(s);
        if (cycle == 0) {
            encode_residual(batch.encoder(), s, r, geo);
        }
        encode_cycle(batch.encoder(), s, r, geo);
        out.gpu_ms += batch.run();
        out.trips += 1;
    }
}

// The float64 residuals r = b - A delta of a list of classes: [K][g][P] in the list's order, and
// their norms.
struct Residuals {
    std::vector<double> r, norm;
};

// Column `column` of the [h.rows][width] field `in`: u = (gamma_c + S) delta + d of class v at the
// box row of each packed pixel in [begin, end), as radial_pixels forms it, in float64 from the
// host tables.
template <typename T>
void pump_class(const MetalSlab& s, const Radial& r, const double* table, const T* delta, int64_t v,
                int64_t begin, int64_t end, int64_t column, int64_t width, double* in) {
    const int64_t g = s.n_ground, rows = s.n_nodes * s.n_defect * g;
    double y[MAX_GROUND], z[MAX_GROUND], d[MAX_GROUND];
    for (int64_t p = begin; p < end; ++p) {
        const int32_t w = r.windows[static_cast<std::size_t>(p)];
        for (int64_t a = 0; a < g; ++a) {
            y[a] = static_cast<double>(delta[a * s.pixels + p]);
        }
        host_matvec(s, s.generator.data(), s.n_defect, v, w, y, z);
        pixel_drive(s, table + v * rows, static_cast<std::size_t>(w), d);
        double* u = in + r.rows[static_cast<std::size_t>(p)] * width + column;
        for (int64_t a = 0; a < g; ++a) {
            u[a] = z[a] + s.rate * y[a] + d[a];
        }
    }
}

// r = out - delta of the class in column `column` of the [h.rows][width] field `out`, into
// `residual` [g][P]; returns |r|^2, summed in element order.
template <typename T>
double class_residual(const MetalSlab& s, const Radial& r, const double* out, int64_t width,
                      int64_t column, const T* delta, double* residual) {
    double sum = 0.0;
    for (int64_t a = 0; a < s.n_ground; ++a) {
        for (int64_t p = 0; p < s.pixels; ++p) {
            const int64_t i = a * s.pixels + p;
            const double e = out[r.rows[static_cast<std::size_t>(p)] * width + column + a] -
                             static_cast<double>(delta[i]);
            residual[i] = e;
            sum += e * e;
        }
    }
    return sum;
}

// The float64 residuals of `classes` in `deviation`, the state as stored: one HODLR product over
// their columns, on `threads`.
template <typename T>
Residuals check_classes(const MetalSlab& s, const Radial& r, const double* table,
                        const T* deviation, const std::vector<int64_t>& classes, int32_t threads) {
    const int64_t g = s.n_ground, n = g * s.pixels, count = std::ssize(classes);
    const int64_t width = round_up(count * g, 2); // hierarchical.h: an even column count
    std::vector<double> in(static_cast<std::size_t>(r.h.rows * width), 0.0), out(in.size(), 0.0);
    double* u = in.data();
    const int64_t chunks = (s.pixels + CHECK_PIXELS - 1) / CHECK_PIXELS;
    parallel_for(count * chunks, threads, 1, [&](int64_t task, int32_t) {
        const int64_t k = task / chunks, begin = task % chunks * CHECK_PIXELS;
        const int64_t v = classes[static_cast<std::size_t>(k)];
        pump_class(s, r, table, deviation + v * n, v, begin,
                   std::min(begin + CHECK_PIXELS, s.pixels), k * g, width, u);
    });
    hodlr_product(r.h, u, width, out.data(), threads);
    Residuals c{std::vector<double>(static_cast<std::size_t>(count * n)),
                std::vector<double>(static_cast<std::size_t>(count))};
    parallel_for(count, threads, 1, [&](int64_t k, int32_t) {
        const T* delta = deviation + classes[static_cast<std::size_t>(k)] * n;
        const double squares =
            class_residual(s, r, out.data(), width, k * g, delta, c.r.data() + k * n);
        c.norm[static_cast<std::size_t>(k)] = std::sqrt(squares);
    });
    return c;
}

// Correction solves of the classes classes[k], k in `failed`, every other class done: A e = r / |r|
// from zero (r = c.r[k], b given), to aim tau |d| / |r| (what is still missing, relative to |r|),
// then delta += |r| e in the state's T.
template <typename T>
void correct(const MetalSlab& s, const Radial& r, RadialGeo geo,
             const std::vector<int64_t>& classes, const std::vector<int64_t>& failed,
             const Residuals& c, const std::vector<double>& reference, double aim,
             int32_t max_restarts, T* deviation, int32_t threads, RadialResult& out) {
    const int64_t n = s.n_ground * s.pixels;
    RadialClass* state = host<RadialClass>(r.state);
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        state[v] = RadialClass{};
        state[v].phase = PHASE_DONE;
    }
    for (const int64_t k : failed) {
        const int64_t v = classes[static_cast<std::size_t>(k)];
        const double norm = c.norm[static_cast<std::size_t>(k)];
        float* drive = host<float>(r.drive) + v * n;
        for (int64_t i = 0; i < n; ++i) {
            drive[i] = static_cast<float>(c.r[static_cast<std::size_t>(k * n + i)] / norm);
        }
        std::fill_n(host<float>(r.y) + v * n, n, 0.0f);
        state[v].phase = PHASE_RESIDUAL;
        state[v].atol = static_cast<float>(aim * reference[static_cast<std::size_t>(v)] / norm);
    }
    geo.correction = 1;
    run_cycles(s, r, geo, max_restarts, out);
    for (const int64_t k : failed) {
        const int64_t v = classes[static_cast<std::size_t>(k)];
        out.calls += state[v].calls;
        widen(host<float>(r.x) + v * n, deviation + v * n, n, threads, true,
              c.norm[static_cast<std::size_t>(k)]);
    }
}

// The classes of `deviation` certified in float64: each class with drive checked, out.residual[v]
// = |r| / (tau |d|); a class above the tolerance gets correction solves and is checked again, at
// most MAX_CORRECTIONS times, then keeps its residual (a NaN one is not refined).
template <typename T>
void certify(const MetalSlab& s, const Radial& r, const ak_slab_problem& p, const RadialGeo& geo,
             const double* table, const std::vector<double>& reference, double aim, T* deviation,
             int32_t threads, RadialResult& out) {
    out.residual.assign(reference.size(), 0.0); // a class without drive: residual 0
    std::vector<int64_t> classes = driven_classes<int64_t>(reference);
    for (int32_t pass = 0; !classes.empty(); ++pass) {
        const double checking = now_ms();
        const Residuals c = check_classes(s, r, table, deviation, classes, threads);
        out.check_ms += now_ms() - checking;
        out.checks += std::ssize(classes);
        std::vector<int64_t> failed; // indices into classes
        for (std::size_t k = 0; k < classes.size(); ++k) {
            const auto v = static_cast<std::size_t>(classes[k]);
            out.residual[v] = c.norm[k] / reference[v];
            if (c.norm[k] > p.tolerance * reference[v]) {
                failed.push_back(static_cast<int64_t>(k));
            }
        }
        if (pass == MAX_CORRECTIONS || failed.empty()) {
            return;
        }
        correct(s, r, geo, classes, failed, c, reference, aim, p.max_restarts, deviation, threads,
                out);
        out.refinements += std::ssize(failed);
        classes = classes_at(classes, failed);
    }
}

} // namespace

std::shared_ptr<Radial> make_radial(const MetalSlab& s, const ak_slab_medium& m) {
    auto r = std::make_shared<Radial>(s.device);
    const ak_status status = read_radial(s, m, *r);
    if (status != AK_OK) {
        throw Failure{status};
    }
    float_factors(s, *r);
    r->row_buffer = shared_buffer(s.device, r->rows.size() * sizeof(int32_t));
    std::copy(r->rows.begin(), r->rows.end(), host<int32_t>(r->row_buffer));
    r->window_buffer = shared_buffer(s.device, r->windows.size() * sizeof(int32_t));
    std::copy(r->windows.begin(), r->windows.end(), host<int32_t>(r->window_buffer));
    return r;
}

double radial_dwell_time(const MetalSlab& s, const double* intensity, int32_t threads) {
    const Radial& r = *s.radial;
    return hodlr_dwell_time(r.h, r.rows, r.windows, r.weight, intensity, threads);
}

float* radial_start(MetalSlab& s, int32_t restart) {
    if (restart < 1 || restart > RADIAL_RESTART) {
        throw Failure{AK_E_SHAPE};
    }
    Radial& r = *s.radial;
    const int64_t n = s.n_ground * s.pixels, z = s.n_ground * r.block, v = s.n_velocity;
    ensure<RadialClass>(s, r.state, v);
    ensure<float>(s, r.field, r.size * r.ncol);
    ensure<float>(s, r.conv, r.size * r.ncol);
    ensure<float>(s, r.x, v * n);
    ensure<float>(s, r.y, v * n);
    ensure<float>(s, r.drive, v * n);
    ensure<float>(s, r.basis, v * (restart + 1) * n);
    ensure<float>(s, r.qv, v * z);
    ensure<float>(s, r.einv, v * z * z);
    return host<float>(r.y);
}

template <typename T>
RadialResult radial_solve(MetalSlab& s, const ak_slab_problem& p, const double* table, double tau,
                          bool warm, int32_t threads, T* deviation) {
    Radial& r = *s.radial;
    RadialResult out;
    double start = now_ms();
    const std::vector<double> reference = fill_drives(s, r, table, tau, threads);
    prepare_inverses(s, r, tau, threads);
    if (warm) {
        warm_start(s, r, reference, tau, threads);
    }
    const double aim = RADIAL_AIM_FRACTION * p.tolerance;
    start_states(s, r, reference, aim, warm);
    out.drive_ms = now_ms() - start;
    start = now_ms();
    invert_blocks(s, r, threads);
    out.block_ms = now_ms() - start;
    const RadialGeo geo = radial_geo(s, r, p);
    run_cycles(s, r, geo, p.max_restarts, out);
    const RadialClass* c = host<RadialClass>(r.state);
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        out.calls += c[v].calls;
    }
    const int64_t n = s.n_ground * s.pixels;
    parallel_for(s.n_velocity, threads, 1, [&](int64_t v, int32_t) {
        widen(host<float>(r.x) + v * n, deviation + v * n, n, 1, false,
              device_scale(reference[static_cast<std::size_t>(v)]));
    });
    certify(s, r, p, geo, table, reference, aim, deviation, threads, out);
    return out;
}

template RadialResult radial_solve<float>(MetalSlab&, const ak_slab_problem&, const double*, double,
                                          bool, int32_t, float*);
template RadialResult radial_solve<double>(MetalSlab&, const ak_slab_problem&, const double*,
                                           double, bool, int32_t, double*);
