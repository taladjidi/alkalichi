// The radial slab solve on the Apple GPU (radial.h): restarted right-preconditioned GMRES of
// native/cpu/slab_solve.cpp (the node-inverse preconditioner M and the coarse block Q, CGS1,
// Givens rotations), over every velocity class at once. A command buffer holds one whole cycle:
// `restart` Arnoldi steps, the update and the true residual; each class's state lives on the
// device (radial.metal RadialClass), so a class that stops mid-cycle is skipped by the later
// steps, and the host only reads the states between cycles. The HODLR product runs on every class
// in the step at once as simdgroup GEMMs over the field [rows][ncol]. Basis, solution and products
// are float32: a class stops at |r| <= (tolerance - RADIAL_MARGIN) tau |d| and reports
// |r| / (tau |d|) + RADIAL_MARGIN.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include "radial.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

#include "hierarchical.h"
#include "pool.h"
#include "slab_pixel.h"

namespace {

constexpr uint32_t GEMM_ROWS = 64, GEMM_COLUMNS = 32; // radial.metal radial_gemm's tile
constexpr uint32_t GEMM_THREADS = 128;                // its 4 SIMD groups
constexpr uint32_t PIXEL_THREADS = 64;                // threads of a radial_pixels group
constexpr uint32_t SIMD_WIDTH = 32;                   // threads of a SIMD group on Apple GPUs
constexpr int64_t DWELL_COLUMNS = 2; // hierarchical.h `times` takes an even column count
// Margin (reference units) between a class's float32 residual and its float64 one: 1.13 times the
// largest r64 - r32 measured with it, 2.21e-6 (r64 at most 9.70e-6), on the swimmer fit's 200-slab
// pair march (2048 nodes, 19 classes x 10 ground states, tolerance 1e-5, 2026-12-11). The gap is
// the float32 operator's floor and grows as the aim tightens (2.00e-6 at a margin of 2e-6, r64 up
// to 9.98e-6). Measured, not rigorous: shortcut: no float64 check of a radial class, add the
// plane solver's Checker if a march reports a residual its float64 one exceeds.
constexpr double RADIAL_MARGIN = 2.5e-6;
constexpr int32_t PHASE_RESIDUAL = 0, PHASE_DONE = 3; // radial.metal phases
constexpr int32_t MODE_ARNOLDI = 1;

// radial.metal RadialGeo.
struct RadialGeo {
    uint32_t pixels, classes, n, ncol;
    uint32_t n_nodes, n_defect, block, restart;
    uint32_t max_cycles;
    float rate;
};

// radial.metal RadialClass.
struct RadialClass {
    int32_t phase, k, used, cycles, calls, pad;
    float atol, beta;
    float g[RADIAL_RESTART + 1], cs[RADIAL_RESTART], sn[RADIAL_RESTART];
    float r[RADIAL_RESTART * RADIAL_RESTART];
};

// radial.metal Gemm.
struct Gemm {
    uint32_t m, k, lda, a_batch, b_batch, c_batch, b_xor, add;
    int32_t mode;
};

double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

int64_t round_up(int64_t a, int64_t b) { return (a + b - 1) / b * b; }

} // namespace

struct Radial {
    Hierarchical h;               // float64, for tau
    std::vector<double> weight;   // [Bx][By] tau's area weight; empty: 1
    std::vector<int32_t> rows;    // [P] box pixel (HODLR row) of each packed pixel
    std::vector<int32_t> windows; // [P] window pixel of each packed pixel
    int64_t block = 0, size = 0, ncol = 0;
    std::vector<int64_t> ranks;                          // [levels] padded to GEMM_ROWS
    std::vector<std::size_t> left_at, right_at, sent_at; // float offsets per level
    Buffer factors, sent, row_buffer, window_buffer;
    int32_t restart = 0; // the per-solve buffers' cycle length; 0: none yet
    Buffer state, field, conv, x, y, basis, drive, qv, einv;
};

namespace {

// rows and windows of every packed pixel; AK_E_SHAPE for a mask pixel off the window.
void pixel_maps(const MetalSlab& s, Radial& r) {
    for (int64_t x = 0; x < s.box_x; ++x) {
        const RowSpan& span = s.rows[static_cast<std::size_t>(x)];
        for (int64_t j = span.start; j < span.end; ++j) {
            const int64_t wx = x - s.offset_x, wy = j - s.offset_y;
            if (wx < 0 || wx >= s.window_x || wy < 0 || wy >= s.window_y) {
                throw Failure{AK_E_SHAPE};
            }
            r.rows.push_back(static_cast<int32_t>(x * s.box_y + j));
            r.windows.push_back(static_cast<int32_t>(wx * s.window_y + wy));
        }
    }
}

// The float32 factors: the diagonal as is, left_l [size][k'] and right_l [2^(l+1)][k'][half]
// with the rank padded to k' (zero columns and rows).
void float_factors(const MetalSlab& s, Radial& r) {
    const Hierarchical& h = r.h;
    std::size_t floats = static_cast<std::size_t>(r.size * h.leaf), sent = 0;
    for (int64_t l = 0; l < h.levels; ++l) {
        const int64_t k = round_up(std::max<int64_t>(h.ranks[l], 1), GEMM_ROWS);
        r.ranks.push_back(k);
        r.left_at.push_back(floats);
        r.right_at.push_back(floats + static_cast<std::size_t>(r.size * k));
        r.sent_at.push_back(sent);
        floats += static_cast<std::size_t>(2 * r.size * k);
        sent += static_cast<std::size_t>((int64_t{2} << l) * k * r.ncol);
    }
    r.factors = shared_buffer(s.device, floats * sizeof(float));
    r.sent = shared_buffer(s.device, std::max<std::size_t>(sent, 1) * sizeof(float));
    float* f = host<float>(r.factors);
    std::copy(h.factors.begin(), h.factors.begin() + r.size * h.leaf, f);
    for (int64_t l = 0; l < h.levels; ++l) {
        const auto level = static_cast<std::size_t>(l);
        const int64_t k = h.ranks[level], kp = r.ranks[level], half = h.leaf << (h.levels - l - 1);
        const double* left = h.factors.data() + h.left_at[level];
        const double* right = h.factors.data() + h.right_at[level];
        for (int64_t a = 0; a < r.size; ++a) {
            std::copy(left + a * k, left + (a + 1) * k, f + r.left_at[level] + a * kp);
        }
        for (int64_t b = 0; b < (int64_t{2} << l); ++b) {
            for (int64_t i = 0; i < k; ++i) {
                const double* row = right + (b * k + i) * half;
                std::copy(row, row + half, f + r.right_at[level] + (b * kp + i) * half);
            }
        }
    }
}

// A shared buffer of `count` T, or the old one if it has that size.
template <class T> void ensure(const MetalSlab& s, Buffer& b, int64_t count) {
    const auto bytes = static_cast<std::size_t>(std::max<int64_t>(count, 1)) * sizeof(T);
    if (b.get() == nullptr || b.get()->length() != std::max<std::size_t>(bytes, 16)) {
        b = shared_buffer(s.device, bytes);
    }
}

// out = A y of class v at window pixel w, A the float64 table `table` (S or M, [V] class-major).
void host_matvec(const MetalSlab& s, const double* table, int64_t v, int32_t w, const double* y,
                 double* out) {
    const int64_t gg = s.n_ground * s.n_ground;
    const double* rows = table + v * s.n_nodes * s.n_defect * gg;
    const auto at = static_cast<std::size_t>(w);
    if (s.n_defect > 1) {
        matvec_bilinear<0>(s.n_ground, corners(s, rows, gg, at), y, out);
    } else {
        matvec_between<0>(s.n_ground, rows + s.host_index[at] * gg, s.host_weight[at], y, out);
    }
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
            host_matvec(s, s.inverse.data(), v, w, unit, xv);
            host_matvec(s, s.generator.data(), v, w, xv, pv);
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

// The drive d [V][g][P] (float32 on the device) and each class's reference tau |d|.
std::vector<double> fill_drives(const MetalSlab& s, const Radial& r, const double* table,
                                double tau, int32_t threads) {
    const int64_t g = s.n_ground, n = g * s.pixels, rows = s.n_nodes * s.n_defect * g;
    std::vector<double> reference(static_cast<std::size_t>(s.n_velocity));
    float* drive = host<float>(r.drive);
    parallel_for(s.n_velocity, threads, 1, [&](int64_t v, int32_t) {
        double d[MAX_GROUND], squares = 0.0;
        for (int64_t p = 0; p < s.pixels; ++p) {
            pixel_drive(s, table + v * rows, static_cast<std::size_t>(r.windows[p]), d);
            for (int64_t a = 0; a < g; ++a) {
                drive[v * n + a * s.pixels + p] = static_cast<float>(d[a]);
                squares += d[a] * d[a];
            }
        }
        reference[static_cast<std::size_t>(v)] = tau * std::sqrt(squares);
    });
    return reference;
}

// y = M^-1 delta0 per pixel, in place on the start (float64 LU of the interpolated M).
void warm_start(const MetalSlab& s, const Radial& r, int32_t threads) {
    const int64_t g = s.n_ground, n = g * s.pixels, gg = g * g;
    float* y = host<float>(r.y);
    parallel_for(s.n_velocity, threads, 1, [&](int64_t v, int32_t) {
        const double* inverse = s.inverse.data() + v * s.n_nodes * s.n_defect * gg;
        double values[MAX_GROUND];
        for (int64_t p = 0; p < s.pixels; ++p) {
            const auto w = static_cast<std::size_t>(r.windows[p]);
            for (int64_t a = 0; a < g; ++a) {
                values[a] = y[v * n + a * s.pixels + p];
            }
            if (s.n_defect > 1) {
                unprecondition<0>(g, corners(s, inverse, gg, w), values);
            } else {
                unprecondition<0>(g, inverse + s.host_index[w] * gg, s.host_weight[w], values);
            }
            for (int64_t a = 0; a < g; ++a) {
                y[v * n + a * s.pixels + p] = static_cast<float>(values[a]);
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
            static_cast<float>(s.rate)};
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
    e->dispatchThreadgroups(MTL::Size(static_cast<NS::UInteger>(r.ncol / GEMM_COLUMNS),
                                      q.m / GEMM_ROWS, static_cast<NS::UInteger>(batches)),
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
    MTL::Buffer* buffers[] = {r.state.get(),      r.row_buffer.get(),  r.window_buffer.get(),
                              s.node_index.get(), s.node_weight.get(), s.defect_weight.get(),
                              s.inverse32.get(),  s.generator32.get(), r.basis.get(),
                              r.qv.get(),         r.y.get(),           r.drive.get(),
                              r.x.get(),          r.field.get()};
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

// The true residual of the classes in phase PHASE_RESIDUAL.
void encode_residual(MTL::ComputeCommandEncoder* e, const MetalSlab& s, const Radial& r,
                     const RadialGeo& geo) {
    encode_radial_operator(e, s, r, geo, PHASE_RESIDUAL);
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
        encode_radial_operator(e, s, r, geo, MODE_ARNOLDI);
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

// The worst class's residual in reference units plus the margin, its index, the calls.
void harvest(const Radial& r, const std::vector<double>& reference, RadialResult& out) {
    const RadialClass* c = host<RadialClass>(r.state);
    out.residual = -1.0;
    for (std::size_t v = 0; v < reference.size(); ++v) {
        const double beta = c[v].beta;
        const double relative = reference[v] > 0.0 ? beta / reference[v] + RADIAL_MARGIN
                                                   : (beta > 0.0 ? INFINITY : 0.0);
        if (!std::isnan(out.residual) && !(relative <= out.residual)) { // a NaN is the worst
            out.residual = relative;
            out.worst = static_cast<int64_t>(v);
        }
        out.calls += c[v].calls;
    }
}

} // namespace

std::shared_ptr<Radial> make_radial(const MetalSlab& s, const ak_slab_medium& m) {
    auto r = std::make_shared<Radial>();
    pixel_maps(s, *r);
    const int64_t rows = r->rows.empty() ? 0 : r->rows.back() + 1;
    const ak_status copied = copy_hierarchical(m, rows, r->h);
    r->block = m.block;
    if (copied != AK_OK) {
        throw Failure{copied};
    } else if (r->h.leaf % GEMM_ROWS != 0 || m.block < 0 || m.block > s.pixels ||
               s.n_ground * m.block > RADIAL_BLOCK ||
               (m.block > 0 && r->rows[static_cast<std::size_t>(m.block - 1)] >= r->h.leaf)) {
        throw Failure{AK_E_SHAPE};
    }
    r->size = r->h.leaf << r->h.levels;
    r->ncol = round_up(s.n_velocity * s.n_ground, GEMM_COLUMNS);
    if (m.weight != nullptr) {
        r->weight.assign(m.weight, m.weight + s.box_x * s.box_y);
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
    const Hierarchical& h = r.h;
    std::vector<double> in(static_cast<std::size_t>(r.size * DWELL_COLUMNS), 0.0);
    std::vector<double> out(in.size(), 0.0);
    std::vector<double> sent(static_cast<std::size_t>(sent_size(h, DWELL_COLUMNS)), 0.0);
    for (std::size_t p = 0; p < r.rows.size(); ++p) {
        in[static_cast<std::size_t>(r.rows[p] * DWELL_COLUMNS)] = intensity[r.windows[p]];
    }
    parallel_for(static_cast<int64_t>(h.sends.size()), threads, 1, [&](int64_t k, int32_t) {
        send(h, in.data(), DWELL_COLUMNS, DWELL_COLUMNS, sent.data(), k);
    });
    parallel_for(receive_tasks(h), threads, 1, [&](int64_t k, int32_t) {
        receive(h, in.data(), sent.data(), DWELL_COLUMNS, DWELL_COLUMNS, out.data(), k);
    });
    double spread = 0.0, norm = 0.0;
    for (std::size_t p = 0; p < r.rows.size(); ++p) {
        const auto b = static_cast<std::size_t>(r.rows[p]);
        const double i = in[b * DWELL_COLUMNS], a = r.weight.empty() ? 1.0 : r.weight[b];
        spread += a * i * out[b * DWELL_COLUMNS];
        norm += a * i * i;
    }
    return norm > 0.0 ? spread / norm : 0.0;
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
    r.restart = restart;
    return host<float>(r.y);
}

RadialResult radial_solve(MetalSlab& s, const ak_slab_problem& p, const double* table, double tau,
                          bool warm, int32_t threads) {
    if (!(p.tolerance > RADIAL_MARGIN)) {
        throw Failure{AK_E_SHAPE};
    }
    Radial& r = *s.radial;
    RadialResult out;
    double start = now_ms();
    const std::vector<double> reference = fill_drives(s, r, table, tau, threads);
    if (warm) {
        warm_start(s, r, threads);
    }
    const double aim = p.tolerance - RADIAL_MARGIN;
    RadialClass* c = host<RadialClass>(r.state);
    const std::size_t n = static_cast<std::size_t>(s.n_ground) * s.pixels;
    for (std::size_t v = 0; v < reference.size(); ++v) {
        c[v] = RadialClass{};
        c[v].atol = static_cast<float>(aim * reference[v]);
        if (reference[v] == 0.0) { // as the CPU: delta 0, residual 0
            c[v].phase = PHASE_DONE;
            std::fill_n(host<float>(r.x) + v * n, n, 0.0f);
        } else {
            c[v].phase = PHASE_RESIDUAL;
        }
    }
    out.drive_ms = now_ms() - start;
    start = now_ms();
    invert_blocks(s, r, threads);
    out.block_ms = now_ms() - start;
    const RadialGeo geo = radial_geo(s, r, p);
    for (int32_t cycle = 0; cycle <= std::max(p.max_restarts, 0) && !all_done(r, s.n_velocity);
         ++cycle) {
        Batch batch(s);
        if (cycle == 0) {
            encode_residual(batch.encoder(), s, r, geo);
        }
        encode_cycle(batch.encoder(), s, r, geo);
        out.gpu_ms += batch.run();
        out.trips += 1;
    }
    harvest(r, reference, out);
    return out;
}

const float* radial_delta(const MetalSlab& s) { return host<float>(s.radial->x); }
