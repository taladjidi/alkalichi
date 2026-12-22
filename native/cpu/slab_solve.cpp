// Tier-2 plane slab solve (ak_slab_solve in backend.h): per velocity class, right-preconditioned
// restarted GMRES on packed vectors with one classical Gram-Schmidt pass per Arnoldi step (JAX's
// gmres does two), Givens rotations and JAX's breakdown threshold; then the chi readout. Every
// true residual b - A M y is one convolution of the drive plus the pump of M y (ResidualRows): b
// is never formed, so the stopping test |r| <= tolerance tau |m (S - S0) p_th| takes its
// reference from the drive the residual pass forms: the deviation the drive alone builds in one
// dwell time tau, |b| when G * keeps the drive's shape (<= |b| by Cauchy-Schwarz when the drive
// is the intensity's). A cycle whose estimate meets the tolerance forms its residual from its
// basis (A M V = V Hbar holds with or without orthogonality, to the float32 rounding of the basis,
// whose bound rounding_bound adds): if that meets the tolerance too, the class ends with delta =
// M y and no operator call, its residual reported as the formed one plus the bound; else, and
// after a breakdown, a NaN or a cycle that ran out, the true residual is recomputed and the next
// cycle restarts from it. A NaN residual ends the class and is reported as NaN. The Krylov basis
// is float32, so that the sweeps read half the bytes; the solution y, the new vector w = A M V_k
// before it is rounded into the basis and every true residual are float64. Its rounding reaches y
// in every direction, also in a mode the operator barely damps and float64 never excites (the
// population of a conserving table: 2-3e-7 of max |delta| at any tolerance, tests/test_pumping.py
// NATIVE_DEVIATION_FLOOR), which the residual cannot see. The solve's own
// vectors (basis, y, w) put their g components padded_stride(P) entries apart, the initial state
// and delta keep the ABI's P: warm_start, ResidualRows and apply_preconditioner convert as they go.
// A slab with a coarse block (Slab block: the near-axis pixels of a radial grid) preconditions on
// the right by M Q, Q v = v + Z (E^-1 Z^T v - Z^T v) with E = Z^T A M Z formed per class from its
// tables (block_matrix) and factored by LAPACK: A M Q V = V Hbar holds as before, so the cycle,
// its formed residual and its rounding bound are unchanged; y keeps M^-1 delta and moves by Q V z.
// A plane slab starts each class from those solved before it (class_starts.h). Also ak_combine, the
// linear combination that forms a march start, in chunks of one huge page's size.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <optional>
#include <vector>

#include "checks.h"
#include "class_starts.h"
#include "export.h"
#include "hessenberg.h"
#include "lapack.h"
#include "pool.h"
#include "slab.h"
#include "slab_operator.h"

namespace {

// Doubles per pool task in a vector sweep (16 KiB, in L1). A radial slab's class has n ~ 18600:
// warm two-beam slab at 2048 nodes 46.5 ms against 62.3 at 8192, 47.4 at 1024, 50.3 at 4096;
// plane march (bench_slab_march.py, 128^2) alike at 2048 and 8192, sweeps +15 % at 1024 (M3 Max,
// 2026-12-11).
constexpr int64_t SWEEP_CHUNK = 2048;
// Doubles per cache line: 128 B on Apple M (sysctl hw.cachelinesize = 128 on the M3 Max), two lines
// of x86-64's 64 B.
constexpr int64_t CACHE_LINE = 16;
constexpr int64_t WORK_VECTORS = 2; // float64 vectors next to the float32 basis: y and w
// Unit roundoff of float32, 2^-24 (IEEE 754 binary32, round to nearest): a basis vector rounded to
// float32 is within it of the unit vector it stores, in norm (subnormal entries add < 1e-38).
constexpr double BASIS_ROUNDING = 0x1p-24;
constexpr int64_t LANES =
    8; // independent partial sums of a dot product: 4 NEON or 2 AVX2 FMA chains
// Doubles of the formed residual one sweep task holds on its stack at a time: 8 KiB, in L1 (256,
// 1024 and 4096 time alike in bench_slab_march.py).
constexpr int64_t FORM_BLOCK = 1024;
// Doubles per pool task of ak_combine: 2 MiB, one x86-64 transparent huge page. NumPy does not
// align out to 2 MiB, so a task straddles two huge pages and each is first touched by at most two
// threads (SWEEP_CHUNK tasks, where many threads fault one page: 0.094 s against 0.032 s for 128 MB
// on 8 threads).
constexpr int64_t COMBINE_CHUNK = 262144;
// Bytes between the starts of two lanes' vectors in the slab's mapping: 16 KiB, the page of Apple
// silicon (sysctl hw.pagesize on the M3 Max; four x86-64 pages), so that no two lanes share a page
// or a cache line.
constexpr std::size_t LANE_ALIGN = 16384;
// report->stage_ms: the AK_SLAB_STAGES operator passes, then sweeps, setup and readout (backend.h).
constexpr int STAGE_SWEEPS = AK_SLAB_STAGES;
constexpr int STAGE_SETUP = STAGE_SWEEPS + 1;
constexpr int STAGE_READOUT = STAGE_SETUP + 1;
static_assert(STAGE_READOUT + 1 == AK_SLAB_SOLVE_STAGES, "stage_ms layout of ak_slab_report");

// What the sweep chunks read and write: vectors of n = g stride entries, component c at c stride
// with its P pixels first and zeros up to stride, and the per-chunk sums.
struct Vectors {
    int64_t n;
    int64_t stride; // padded_stride(pixels)
    int64_t pixels; // P
    int32_t restart;
    float* basis; // [restart + 1][n], float32
    double* y;    // the solution's coefficients
    double* work; // w = A M V_k, or a true residual, before it is rounded into the basis
    std::vector<double>& partial; // [chunks][restart + 2] per-chunk sums
};

// The coarse block of one class: E = Z^T A M Z over the slab's block pixels, its LU factors and
// the scratch of its solves; entry (c, q) of the block at c p + q, at c stride + q of a vector.
struct Block {
    const ak_lapack* lapack = nullptr;
    int64_t pixels = 0;       // p
    int64_t size = 0;         // z = g p
    bool factored = false;    // this class's E is factored: Q applies
    std::vector<double> lu;   // [z][z] column-major: E, then its LU factors (dgetrf)
    std::vector<int> pivots;  // [z]
    std::vector<double> rhs;  // [z]
    std::vector<double> sums; // [z]
};

// One class's GMRES: the slab, its tables, the vectors, delta, the convolution's buffers and the
// counters.
struct Krylov {
    const Slab& s;
    ClassTables k;
    const double* drive_rows; // the class's [n_nodes][n_defect][g] D_k (drive_table)
    int32_t threads;
    Vectors vec;
    double* delta;
    double* stage_ms;
    Block& block;
    const Workspace& buffers; // a scratch slot per thread
    int64_t calls = 0;
    int64_t moved = 0;   // bytes read or written by the sweeps
    bool formed = false; // the class ended on its formed residual
};

float* column(const Vectors& vec, int64_t i) { return vec.basis + i * vec.n; }

// Bytes of one basis vector (float32) and of one float64 vector (y, w, delta).
int64_t basis_bytes(const Vectors& vec) { return vec.n * static_cast<int64_t>(sizeof(float)); }
int64_t work_bytes(const Vectors& vec) { return vec.n * static_cast<int64_t>(sizeof(double)); }

// Bytes of the solve's vectors of n entries: y and w (float64) first, then the restart + 1 basis
// vectors (float32).
std::size_t vector_bytes(int64_t n, int64_t restart) {
    return static_cast<std::size_t>(n) *
           (WORK_VECTORS * sizeof(double) + static_cast<std::size_t>(restart + 1) * sizeof(float));
}

// Doubles between the g components of the solve's vectors: P rounded up to an odd number of cache
// lines, so that a pixel's components fall in distinct sets of a cache of any power-of-two set
// count. At P a power of two they shared sets: pass 1 took 10.92 ns per pixel at 256^2 against 9.60
// at 250^2 (benchmarks/profiles/2026-12-05-operator-reuse.md).
int64_t padded_stride(int64_t pixels) {
    const int64_t lines = (pixels + CACHE_LINE - 1) / CACHE_LINE;
    return (lines % 2 == 0 ? lines + 1 : lines) * CACHE_LINE;
}

// Zeroes the entries [P, stride) of each component of w, which no row function writes. The sweeps'
// norms and dots run over the padding, and each basis vector takes its padding from w's: a NaN that
// a sweep left there in an earlier class or solve (a NaN coefficient times 0) would enter every one
// of the next class. y's padding is never read.
void clear_padding(const Vectors& vec) {
    for (int64_t c = 0; c < vec.n; c += vec.stride) {
        std::fill(vec.work + c + vec.pixels, vec.work + c + vec.stride, 0.0);
    }
}

int64_t chunk_count(const Vectors& vec) { return (vec.n + SWEEP_CHUNK - 1) / SWEEP_CHUNK; }

// [begin, end) of chunk c.
void chunk_range(const Vectors& vec, int64_t c, int64_t& begin, int64_t& end) {
    begin = c * SWEEP_CHUNK;
    end = std::min(vec.n, begin + SWEEP_CHUNK);
}

// Sums partial[c][0..count) over the chunks in chunk order (the same at any thread count).
void reduce_chunks(const Vectors& vec, int64_t count, double* sums) {
    const int64_t stride = vec.restart + 2;
    std::fill(sums, sums + count, 0.0);
    for (int64_t c = 0; c < chunk_count(vec); ++c) {
        for (int64_t i = 0; i < count; ++i) {
            sums[i] += vec.partial[static_cast<std::size_t>(c * stride + i)];
        }
    }
}

double* chunk_partial(const Vectors& vec, int64_t c) {
    return vec.partial.data() + c * (vec.restart + 2);
}

// sum a[e] b[e] over [begin, end) in LANES partial sums, added in a fixed order; a float a (a basis
// vector) is widened.
template <class A> double dot(const A* a, const double* b, int64_t begin, int64_t end) {
    double lanes[LANES] = {};
    int64_t e = begin;
    for (; e + LANES <= end; e += LANES) {
        for (int64_t l = 0; l < LANES; ++l) {
            lanes[l] += static_cast<double>(a[e + l]) * b[e + l];
        }
    }
    double sum = 0.0;
    for (int64_t l = 0; l < LANES; ++l) {
        sum += lanes[l];
    }
    for (; e < end; ++e) {
        sum += static_cast<double>(a[e]) * b[e];
    }
    return sum;
}

// Chunk c of the Gram-Schmidt dots: <V_i, w> for i < count, then <w, w>.
void dots_chunk(const Vectors& vec, int64_t count, const double* w, int64_t c) {
    int64_t begin = 0, end = 0;
    chunk_range(vec, c, begin, end);
    double* out = chunk_partial(vec, c);
    for (int64_t i = 0; i < count; ++i) {
        out[i] = dot(column(vec, i), w, begin, end);
    }
    out[count] = dot(w, w, begin, end);
}

// Chunk c of w -= sum_i h_i V_i (i < count), then <w, w> into partial slot 0.
void update_chunk(const Vectors& vec, int64_t count, const double* h, double* w, int64_t c) {
    int64_t begin = 0, end = 0;
    chunk_range(vec, c, begin, end);
    for (int64_t i = 0; i < count; ++i) {
        const float* v = column(vec, i);
        const double hi = h[i];
        for (int64_t e = begin; e < end; ++e) {
            w[e] -= hi * static_cast<double>(v[e]);
        }
    }
    chunk_partial(vec, c)[0] = dot(w, w, begin, end);
}

// Chunk c of y += sum_i z_i V_i (i < count).
void correct_chunk(const Vectors& vec, int64_t count, const double* z, int64_t c) {
    int64_t begin = 0, end = 0;
    chunk_range(vec, c, begin, end);
    for (int64_t i = 0; i < count; ++i) {
        const float* v = column(vec, i);
        for (int64_t e = begin; e < end; ++e) {
            vec.y[e] += z[i] * static_cast<double>(v[e]);
        }
    }
}

// The elements [first, last) of y += sum_i z_i V_i (i < count) and r = sum_i a_i V_i (i <= count);
// returns <r, r>. Each V_i is read once for both.
double correct_form_block(const Vectors& vec, int64_t count, const double* z, const double* a,
                          int64_t first, int64_t last) {
    double r[FORM_BLOCK] = {};
    double* y = vec.y;
    for (int64_t i = 0; i < count; ++i) {
        const float* v = column(vec, i);
        for (int64_t e = first; e < last; ++e) {
            const double ve = static_cast<double>(v[e]);
            y[e] += z[i] * ve;
            r[e - first] += a[i] * ve;
        }
    }
    const float* v = column(vec, count);
    for (int64_t e = first; e < last; ++e) {
        r[e - first] += a[count] * static_cast<double>(v[e]);
    }
    return dot(r, r, 0, last - first);
}

// Chunk c of correct_form_block, block by block; <r, r> into partial slot 0.
void correct_form_chunk(const Vectors& vec, int64_t count, const double* z, const double* a,
                        int64_t c) {
    int64_t begin = 0, end = 0;
    chunk_range(vec, c, begin, end);
    double sum = 0.0;
    for (int64_t first = begin; first < end; first += FORM_BLOCK) {
        sum += correct_form_block(vec, count, z, a, first, std::min(end, first + FORM_BLOCK));
    }
    chunk_partial(vec, c)[0] = sum;
}

// Chunk c of w = v, widened to float64.
void widen_chunk(const Vectors& vec, const float* v, double* w, int64_t c) {
    int64_t begin = 0, end = 0;
    chunk_range(vec, c, begin, end);
    for (int64_t e = begin; e < end; ++e) {
        w[e] = static_cast<double>(v[e]);
    }
}

// Chunk c of v = factor w, rounded to float32.
void normalize_chunk(const Vectors& vec, double factor, const double* w, float* v, int64_t c) {
    int64_t begin = 0, end = 0;
    chunk_range(vec, c, begin, end);
    for (int64_t e = begin; e < end; ++e) {
        v[e] = static_cast<float>(factor * w[e]);
    }
}

// h[0..count) = <V_i, w>; returns |w|.
double gram_dots(Krylov& kr, int64_t count, const double* w, double* h) {
    const Clock::time_point start = Clock::now();
    parallel_for(chunk_count(kr.vec), kr.threads, 1,
                 [&](int64_t c, int32_t) { dots_chunk(kr.vec, count, w, c); });
    reduce_chunks(kr.vec, count + 1, h);
    const double norm = std::sqrt(h[count]);
    kr.moved += count * basis_bytes(kr.vec) + work_bytes(kr.vec);
    kr.stage_ms[STAGE_SWEEPS] += elapsed_ms(start);
    return norm;
}

// w -= sum_i h_i V_i; returns |w|.
double gram_update(Krylov& kr, int64_t count, const double* h, double* w) {
    const Clock::time_point start = Clock::now();
    parallel_for(chunk_count(kr.vec), kr.threads, 1,
                 [&](int64_t c, int32_t) { update_chunk(kr.vec, count, h, w, c); });
    double sum = 0.0;
    reduce_chunks(kr.vec, 1, &sum);
    kr.moved += count * basis_bytes(kr.vec) + 2 * work_bytes(kr.vec);
    kr.stage_ms[STAGE_SWEEPS] += elapsed_ms(start);
    return std::sqrt(sum);
}

void correct_sweep(Krylov& kr, int64_t count, const double* z) {
    const Clock::time_point start = Clock::now();
    parallel_for(chunk_count(kr.vec), kr.threads, 1,
                 [&](int64_t c, int32_t) { correct_chunk(kr.vec, count, z, c); });
    kr.moved += count * basis_bytes(kr.vec) + 2 * work_bytes(kr.vec);
    kr.stage_ms[STAGE_SWEEPS] += elapsed_ms(start);
}

// y += sum_i z_i V_i (i < count); returns |sum_i a_i V_i| (i <= count), r never stored.
double correct_form_sweep(Krylov& kr, int64_t count, const double* z, const double* a) {
    const Clock::time_point start = Clock::now();
    parallel_for(chunk_count(kr.vec), kr.threads, 1,
                 [&](int64_t c, int32_t) { correct_form_chunk(kr.vec, count, z, a, c); });
    double sum = 0.0;
    reduce_chunks(kr.vec, 1, &sum);
    kr.moved += (count + 1) * basis_bytes(kr.vec) + 2 * work_bytes(kr.vec);
    kr.stage_ms[STAGE_SWEEPS] += elapsed_ms(start);
    return std::sqrt(sum);
}

// v = factor w, rounded into the float32 basis.
void normalize_sweep(Krylov& kr, double factor, const double* w, float* v) {
    const Clock::time_point start = Clock::now();
    parallel_for(chunk_count(kr.vec), kr.threads, 1,
                 [&](int64_t c, int32_t) { normalize_chunk(kr.vec, factor, w, v, c); });
    kr.moved += basis_bytes(kr.vec) + work_bytes(kr.vec);
    kr.stage_ms[STAGE_SWEEPS] += elapsed_ms(start);
}

// E of the class (block_matrix) and its LU factors; factored is false without a block or for an
// exactly singular E (dgetrf info > 0), and Q is then the identity.
void form_block(Krylov& kr) {
    Block& b = kr.block;
    b.factored = false;
    if (b.size == 0) {
        return;
    }
    const Clock::time_point start = Clock::now();
    block_matrix(kr.s, kr.k, kr.threads, b.lu.data());
    const int z = static_cast<int>(b.size);
    int info = 0;
    b.lapack->dgetrf(&z, &z, b.lu.data(), &z, b.pivots.data(), &info);
    b.factored = info == 0;
    kr.stage_ms[STAGE_SETUP] += elapsed_ms(start);
}

// b.rhs = E^-1 b.rhs from dgetrf's factors P E = L U: the row swaps, then L (unit lower) and U by
// columns.
void solve_block(Block& b) {
    const int64_t z = b.size;
    double* x = b.rhs.data();
    for (int64_t i = 0; i < z; ++i) {
        std::swap(x[i], x[b.pivots[static_cast<std::size_t>(i)] - 1]);
    }
    for (int64_t j = 0; j < z; ++j) {
        const double* l = b.lu.data() + j * z;
        const double xj = x[j];
        for (int64_t i = j + 1; i < z; ++i) {
            x[i] -= l[i] * xj;
        }
    }
    for (int64_t j = z - 1; j >= 0; --j) {
        const double* u = b.lu.data() + j * z;
        x[j] /= u[j];
        const double xj = x[j];
        for (int64_t i = 0; i < j; ++i) {
            x[i] -= u[i] * xj;
        }
    }
}

// x = Q x: x's block entries replaced by E^-1 of them.
void apply_block(Krylov& kr, double* x) {
    Block& b = kr.block;
    for (int64_t e = 0; e < b.size; ++e) {
        b.rhs[static_cast<std::size_t>(e)] = x[e / b.pixels * kr.vec.stride + e % b.pixels];
    }
    solve_block(b);
    for (int64_t e = 0; e < b.size; ++e) {
        x[e / b.pixels * kr.vec.stride + e % b.pixels] = b.rhs[static_cast<std::size_t>(e)];
    }
}

// out = A M Q v, v a basis vector: with a factored block, Q v is formed in out and the operator
// runs in place.
void apply_operator(Krylov& kr, const float* v, double* out) {
    if (kr.block.factored) {
        const Clock::time_point start = Clock::now();
        parallel_for(chunk_count(kr.vec), kr.threads, 1,
                     [&](int64_t c, int32_t) { widen_chunk(kr.vec, v, out, c); });
        apply_block(kr, out);
        kr.moved += basis_bytes(kr.vec) + work_bytes(kr.vec);
        kr.stage_ms[STAGE_SWEEPS] += elapsed_ms(start);
        convolve_box(kr.s, kr.buffers, OperatorRows<double>(kr.s, kr.k, out, out, kr.vec.stride),
                     kr.s.n_ground, kr.threads, kr.stage_ms);
    } else {
        convolve_box(kr.s, kr.buffers, OperatorRows<float>(kr.s, kr.k, v, out, kr.vec.stride),
                     kr.s.n_ground, kr.threads, kr.stage_ms);
    }
    ++kr.calls;
}

// y += (Q - 1) V z after the sweep's y += V z: with t = Z^T V z, y's block entries move by
// E^-1 t - t.
void correct_block(Krylov& kr, int64_t count, const double* z) {
    Block& b = kr.block;
    if (!b.factored) {
        return;
    }
    for (int64_t e = 0; e < b.size; ++e) {
        const int64_t at = e / b.pixels * kr.vec.stride + e % b.pixels;
        double sum = 0.0;
        for (int64_t i = 0; i < count; ++i) {
            sum += z[i] * static_cast<double>(column(kr.vec, i)[at]);
        }
        b.sums[static_cast<std::size_t>(e)] = sum;
    }
    b.rhs = b.sums;
    solve_block(b);
    for (int64_t e = 0; e < b.size; ++e) {
        const auto i = static_cast<std::size_t>(e);
        kr.vec.y[e / b.pixels * kr.vec.stride + e % b.pixels] += b.rhs[i] - b.sums[i];
    }
}

// One Arnoldi cycle from V_0 = r / |r| (w holds r on entry): the basis and the small problem. Each
// w = A M V_k is orthogonalised in float64, then rounded into V_(k+1). Returns how it ended;
// update_solution then moves y.
Cycle arnoldi_cycle(Krylov& kr, Hessenberg& hs, double r_norm, double atol) {
    const int64_t ld = kr.vec.restart + 1;
    double* w = kr.vec.work;
    std::fill(hs.beta.begin(), hs.beta.end(), 0.0);
    hs.beta[0] = r_norm;
    normalize_sweep(kr, 1.0 / r_norm, w, column(kr.vec, 0));
    std::vector<double> h(static_cast<std::size_t>(ld) + 1);
    Cycle cycle{0, false};
    for (int64_t k = 0; k < kr.vec.restart; ++k) {
        apply_operator(kr, column(kr.vec, k), w);
        const double before = gram_dots(kr, k + 1, w, h.data());
        const double after = gram_update(kr, k + 1, h.data(), w);
        const bool breakdown = !(after > BREAKDOWN * before);
        if (!breakdown) {
            normalize_sweep(kr, 1.0 / after, w, column(kr.vec, k + 1));
            h[static_cast<std::size_t>(k + 1)] = after;
        } else {
            h[static_cast<std::size_t>(k + 1)] = 0.0; // jax _safe_normalize: no new direction
        }
        triangularise(hs, k, h.data());
        std::copy(h.begin(), h.begin() + k + 1, hs.r.begin() + k * ld);
        cycle = {k + 1, breakdown};
        if (breakdown || !(std::abs(hs.beta[static_cast<std::size_t>(k + 1)]) > atol)) {
            break;
        }
    }
    return cycle;
}

// Bound on |b - A M y| - |formed residual| after the cycle's update y += V z, from r0 = r_norm V_0
// and A M V_k = V Hbar_k holding for the unrounded basis vectors: each stored V_i is off by e_i,
// |e_i| <= BASIS_ROUNDING, so the true residual is the formed one plus sum_k z_k h_(k+1,k)
// e_(k+1) - r_norm e_0. The Givens rotation of step k gives |h_(k+1,k)| = |sn_k R_kk|.
double rounding_bound(const Hessenberg& hs, const Cycle& cycle, int32_t restart, double r_norm,
                      const double* z) {
    const int64_t ld = restart + 1;
    double sum = r_norm;
    for (int64_t k = 0; k < cycle.used; ++k) {
        const double diagonal = hs.r[static_cast<std::size_t>(k * ld + k)];
        sum += std::abs(z[k] * hs.sn[static_cast<std::size_t>(k)] * diagonal);
    }
    return BASIS_ROUNDING * sum;
}

// y += Q V z, z = R^-1 g of the cycle from a residual of norm r_norm. When its estimate meets atol,
// the same sweep forms the residual from the basis (residual_coefficients) and the norm plus its
// rounding_bound is returned, a bound of the true residual; else nothing.
std::optional<double> update_solution(Krylov& kr, const Hessenberg& hs, const Cycle& cycle,
                                      double r_norm, double atol) {
    std::vector<double> z(static_cast<std::size_t>(cycle.used));
    back_substitute(hs, cycle.used, kr.vec.restart, z.data());
    if (!estimate_met(hs, cycle, atol)) {
        correct_sweep(kr, cycle.used, z.data());
        correct_block(kr, cycle.used, z.data());
        return std::nullopt;
    }
    std::vector<double> a(static_cast<std::size_t>(cycle.used) + 1);
    residual_coefficients(hs, cycle.used, a.data());
    const double formed = correct_form_sweep(kr, cycle.used, z.data(), a.data());
    correct_block(kr, cycle.used, z.data());
    return formed + rounding_bound(hs, cycle, kr.vec.restart, r_norm, z.data());
}

// delta = M y, the solution, without the operator's convolution.
void store_solution(Krylov& kr) {
    const Clock::time_point start = Clock::now();
    apply_preconditioner(kr.s, kr.k, kr.vec.y, kr.vec.stride, kr.delta, kr.threads);
    kr.moved += 2 * work_bytes(kr.vec);
    kr.stage_ms[STAGE_SWEEPS] += elapsed_ms(start);
}

// |b - A M y| and the drive's |m (S - S0) p_th| of one true residual.
struct Residual {
    double norm;  // |r|
    double drive; // |m (S - S0) p_th|
};

// r = b - A M y in one convolution (ResidualRows), delta = M y. y null is y = 0: r = b, the
// right-hand side, not counted as an operator call and timed in the setup stage.
Residual true_residual(Krylov& kr, const double* y, double* r) {
    std::vector<double> sums(static_cast<std::size_t>(RESIDUAL_SUMS * kr.s.box_x), 0.0);
    double ms[AK_SLAB_STAGES] = {};
    convolve_box(
        kr.s, kr.buffers,
        ResidualRows(kr.s, kr.k, kr.drive_rows, y, r, kr.vec.stride, kr.delta, sums.data()),
        kr.s.n_ground, kr.threads, ms);
    if (y != nullptr) {
        ++kr.calls;
        for (int i = 0; i < AK_SLAB_STAGES; ++i) {
            kr.stage_ms[i] += ms[i];
        }
    } else {
        kr.stage_ms[STAGE_SETUP] += std::accumulate(ms, ms + AK_SLAB_STAGES, 0.0);
    }
    Residual total{0.0, 0.0};
    for (int64_t x = 0; x < kr.s.box_x; ++x) { // in row order: the same sum at any thread count
        total.norm += sums[static_cast<std::size_t>(RESIDUAL_SUMS * x)];
        total.drive += sums[static_cast<std::size_t>(RESIDUAL_SUMS * x + 1)];
    }
    return {std::sqrt(total.norm), std::sqrt(total.drive)};
}

// GMRES for one class; returns its residual relative to tau |m (S - S0) p_th| (0 for a class
// without drive): b - A M y from the operator, or formed from the last cycle's basis when that met
// the tolerance. A warm start whose residual exceeds that reference is dropped for y = 0.
double solve_class(Krylov& kr, const ak_slab_problem& problem, const double* initial, double tau) {
    clear_padding(kr.vec);
    if (initial != nullptr) {
        const Clock::time_point start = Clock::now();
        warm_start(kr.s, kr.k, tau, initial, kr.vec.y, kr.vec.stride, kr.threads);
        kr.stage_ms[STAGE_SETUP] += elapsed_ms(start);
    } else {
        std::fill(kr.vec.y, kr.vec.y + kr.vec.n, 0.0);
    }
    double* r = kr.vec.work;
    const Residual first = true_residual(kr, initial != nullptr ? kr.vec.y : nullptr, r);
    const double reference = tau * first.drive; // the deviation the drive builds in one dwell
    if (reference == 0.0) {
        std::fill(kr.delta, kr.delta + kr.s.n_ground * kr.s.pixels, 0.0);
        return 0.0;
    }
    const double atol = problem.tolerance * reference;
    double r_norm = first.norm;
    if (initial != nullptr && r_norm > reference) { // GMRES stagnates from a start that far off
        std::fill(kr.vec.y, kr.vec.y + kr.vec.n, 0.0);
        r_norm = true_residual(kr, nullptr, r).norm;
    }
    if (r_norm > atol) {
        form_block(kr);
    }
    Hessenberg hs(kr.vec.restart);
    // NaN > atol is false: a NaN residual (NaN intensity or initial) ends the class, checked per
    // restart
    for (int32_t outer = 0; outer < problem.max_restarts && r_norm > atol; ++outer) {
        const Cycle cycle = arnoldi_cycle(kr, hs, r_norm, atol);
        const std::optional<double> formed = update_solution(kr, hs, cycle, r_norm, atol);
        if (formed.has_value() && *formed <= atol) {
            store_solution(kr); // the class ends without an operator call
            kr.formed = true;
            r_norm = *formed;
        } else {
            // the true residual, the next cycle's r0
            r_norm = true_residual(kr, kr.vec.y, r).norm;
        }
    }
    return r_norm / reference;
}

// drive_table at p_th thermal, formed again only when p_th differs from the last solve's; a
// reduced slab's own drive.
const std::vector<double>& slab_drives(Slab& s, const double* thermal) {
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

// The slab's coarse block with room for E and its solves, not yet factored.
Block coarse_block(const Slab& s) {
    Block b;
    b.lapack = lapack_routines();
    b.pixels = std::ssize(s.block);
    b.size = s.n_ground * b.pixels;
    const auto z = static_cast<std::size_t>(b.size);
    b.lu.resize(z * z);
    b.pivots.resize(z);
    b.rhs.resize(z);
    b.sums.resize(z);
    return b;
}

// One lane's own memory: its Krylov vectors (y and w, then the basis, in the slab's mapping), the
// sweeps' per-chunk sums, its coarse block, the convolution's buffers and its stage times.
struct Lane {
    double* y;
    float* basis;
    std::vector<double> partial; // [chunks][restart + 2]
    Block block;
    const Workspace* buffers; // a scratch slot per thread the lane runs on
    double stage_ms[AK_SLAB_SOLVE_STAGES] = {};
};

// What the solve of every class reads: the problem, the call's arrays, the drives at p_th, tau and
// the vectors' sizes.
struct Classes {
    const ak_slab_problem& p;
    const double* initial; // [V][g][P] or null
    double* deviation;     // [V][g][P]
    const double* drives;  // [V][n_nodes][n_defect][g] (drive_table)
    double tau;
    int64_t n;      // entries of one of the solve's vectors: g stride
    int64_t stride; // padded_stride(P)
};

// What one class's solve reports; the classes' are combined in class order (add_results).
struct ClassResult {
    double residual = 0.0;
    int64_t calls = 0;
    int64_t moved = 0;
    bool formed = false;
};

// The drives at p_th and the slab prepared at tau (report.tau), timed in the setup stage.
const std::vector<double>& prepare_solve(Slab& s, const ak_context& ctx, const ak_slab_problem& p,
                                         int32_t threads, ak_slab_report& report) {
    const Clock::time_point start = Clock::now();
    const std::vector<double>& drives = slab_drives(s, p.thermal);
    if (s.n_defect > 1 &&
        !s.weights) { // tau of the drive map (two axes): it needs the lookup first
        lookup_nodes(s, p.intensity, threads);
        report.tau =
            dwell_time(s, drive_strength(s, drives.data(), threads).data(), threads, nullptr);
        finish_prepare(s, report.tau, threads);
    } else {
        report.tau = dwell_time(s, p.intensity, threads, nullptr);
        prepare(s, ctx, report.tau, p.intensity);
    }
    report.stage_ms[STAGE_SETUP] += elapsed_ms(start);
    return drives;
}

// Classes solved at once: p.lanes at most, and at most the threads and the classes; 1 on a slab
// without a matrix convolution, whose spectrum (the FFT's) is the slab's own.
int64_t lane_count(const Slab& s, const ak_slab_problem& p, int32_t threads) {
    return s.dense ? std::min<int64_t>({p.lanes, threads, s.n_velocity}) : 1;
}

// Bytes of one lane's vectors in the slab's mapping, rounded up to LANE_ALIGN.
std::size_t lane_bytes(int64_t n, int64_t restart) {
    return (vector_bytes(n, restart) + LANE_ALIGN - 1) / LANE_ALIGN * LANE_ALIGN;
}

// `count` lanes on the slab's mapping (the last solve's when its size is the same: its pages are
// faulted in already) and, with more than one, the slab's lane workspaces; one lane takes the
// pool's. Empty if memory cannot be had.
std::vector<Lane> make_lanes(Slab& s, int64_t count, int64_t n, int64_t restart) {
    const std::size_t step = lane_bytes(n, restart);
    const std::size_t bytes = step * static_cast<std::size_t>(count);
    if (s.vectors == nullptr || s.vectors->bytes() != bytes) {
        s.vectors.reset(); // the old mapping goes first: one at the peak
        s.vectors = std::make_unique<Mapping>(bytes);
    }
    if (s.vectors->data() == nullptr || (count > 1 && !grow_lanes(s, count))) {
        s.vectors.reset();
        return {};
    }
    const auto partial =
        static_cast<std::size_t>((n + SWEEP_CHUNK - 1) / SWEEP_CHUNK * (restart + 2));
    std::vector<Lane> lanes;
    lanes.reserve(static_cast<std::size_t>(count));
    for (int64_t l = 0; l < count; ++l) {
        auto* y = reinterpret_cast<double*>(static_cast<char*>(s.vectors->data()) +
                                            static_cast<std::size_t>(l) * step);
        const Workspace* buffers = count > 1 ? &s.lanes[static_cast<std::size_t>(l)] : &s.buffers;
        lanes.push_back(Lane{y, reinterpret_cast<float*>(y + WORK_VECTORS * n),
                             std::vector<double>(partial), coarse_block(s), buffers});
    }
    return lanes;
}

// GMRES of class v on lane `lane` from `initial` (null: zero), its steps on `threads` threads.
ClassResult solve_one(const Slab& s, const Classes& c, Lane& lane, int32_t threads, int64_t v,
                      const double* initial) {
    const int64_t packed = s.n_ground * s.pixels; // doubles of one class of initial and deviation
    Krylov kr{
        s,
        class_tables(s, v),
        c.drives + v * s.n_nodes * s.n_defect * s.n_ground,
        threads,
        {c.n, c.stride, s.pixels, c.p.restart, lane.basis, lane.y, lane.y + c.n, lane.partial},
        c.deviation + v * packed,
        lane.stage_ms,
        lane.block,
        *lane.buffers};
    const double residual = solve_class(kr, c.p, initial, c.tau);
    return {residual, kr.calls, kr.moved, kr.formed};
}

// The initial [n] of class v, null when the solve is cold.
const double* class_initial(const Classes& c, int64_t v, int64_t n) {
    return c.initial != nullptr ? c.initial + v * n : nullptr;
}

// The start of order `order` of the class whose initial is `initial` (null: 0) into c.start.
void form_start(const ClassStarts<double>& c, const double* initial, int32_t order,
                int32_t threads) {
    parallel_for((c.n + SWEEP_CHUNK - 1) / SWEEP_CHUNK, threads, 1, [&](int64_t chunk, int32_t) {
        const int64_t end = std::min(c.n, (chunk + 1) * SWEEP_CHUNK);
        for (int64_t e = chunk * SWEEP_CHUNK; e < end; ++e) {
            c.start[e] = start_entry(c, e, initial != nullptr ? initial[e] : 0.0, order);
        }
    });
}

// The differences advanced by the solution of the class started at `order`, their squared norms in
// sums [START_SUMS], added in chunk order: the same at any thread count.
void advance_start(const ClassStarts<double>& c, const double* solution, int32_t order,
                   double* sums, int32_t threads) {
    const int64_t chunks = (c.n + SWEEP_CHUNK - 1) / SWEEP_CHUNK;
    std::vector<double> partial(static_cast<std::size_t>(chunks * START_SUMS));
    parallel_for(chunks, threads, 1, [&](int64_t chunk, int32_t) {
        const int64_t end = std::min(c.n, (chunk + 1) * SWEEP_CHUNK);
        double local[START_SUMS]{}; // one store per chunk: no false sharing of partial
        for (int64_t e = chunk * SWEEP_CHUNK; e < end; ++e) {
            advance_entry(c, e, solution[e], order, local);
        }
        std::copy(local, local + START_SUMS, partial.begin() + chunk * START_SUMS);
    });
    std::fill(sums, sums + START_SUMS, 0.0);
    for (std::size_t i = 0; i < partial.size(); ++i) {
        sums[i % START_SUMS] += partial[i];
    }
}

// Bytes of a slab's class starts: one float64 start and `top` float32 differences of `packed`
// entries.
std::size_t start_bytes(int64_t packed, int32_t top) {
    return static_cast<std::size_t>(packed) *
           (sizeof(double) + static_cast<std::size_t>(top) * sizeof(float));
}

int32_t slab_start_cap(const Slab& s) { return start_cap(s.n_defect > 1 && !s.weights); }

// The slab's class starts on its mapping (the last solve's when its size is the same); false if
// memory cannot be had.
bool map_starts(Slab& s) {
    const std::size_t bytes = start_bytes(s.n_ground * s.pixels, slab_start_cap(s));
    if (s.starts == nullptr || s.starts->bytes() != bytes) {
        s.starts.reset();
        s.starts = std::make_unique<Mapping>(bytes);
    }
    if (s.starts->data() == nullptr) {
        s.starts.reset();
        return false;
    }
    return true;
}

// The class starts laid out on the slab's mapping (map_starts).
ClassStarts<double> mapped_starts(const Slab& s) {
    const int64_t packed = s.n_ground * s.pixels;
    auto* start = static_cast<double*>(s.starts->data());
    return {start, reinterpret_cast<float*>(start + packed), packed, slab_start_cap(s)};
}

// The classes of a slab without a matrix convolution, in order on one lane, each started from those
// solved before it (class_starts.h).
void solve_in_order(const Slab& s, const Classes& c, Lane& lane, int32_t threads,
                    std::vector<ClassResult>& results) {
    const int64_t packed = s.n_ground * s.pixels;
    const ClassStarts<double> starts = mapped_starts(s);
    int32_t order = 0;
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        const Clock::time_point formed = Clock::now();
        form_start(starts, class_initial(c, v, packed), order, threads);
        lane.stage_ms[STAGE_SETUP] += elapsed_ms(formed);
        const bool zero = c.initial == nullptr && order == 0; // a cold class: no start to check
        results[static_cast<std::size_t>(v)] =
            solve_one(s, c, lane, threads, v, zero ? nullptr : starts.start);
        if (v + 1 < s.n_velocity) {
            const Clock::time_point solved = Clock::now();
            double sums[START_SUMS];
            advance_start(starts, c.deviation + v * packed, order, sums, threads);
            order = next_order(sums, v + 1, starts.top, c.initial == nullptr);
            lane.stage_ms[STAGE_SETUP] += elapsed_ms(solved);
        }
    }
}

// Every class: without a matrix convolution one after another (solve_in_order); else one after
// another, each step on `threads` threads, with one lane, or up to one class per lane at once, each
// on its lane's one thread.
std::vector<ClassResult> solve_classes(const Slab& s, const Classes& c, std::vector<Lane>& lanes,
                                       int32_t threads) {
    std::vector<ClassResult> results(static_cast<std::size_t>(s.n_velocity));
    const int64_t packed = s.n_ground * s.pixels; // doubles of one class of initial and deviation
    if (!s.dense) {
        solve_in_order(s, c, lanes[0], threads, results);
    } else if (lanes.size() == 1) {
        for (int64_t v = 0; v < s.n_velocity; ++v) {
            results[static_cast<std::size_t>(v)] =
                solve_one(s, c, lanes[0], threads, v, class_initial(c, v, packed));
        }
    } else {
        parallel_for(
            s.n_velocity, static_cast<int32_t>(lanes.size()), 1, [&](int64_t v, int32_t t) {
                results[static_cast<std::size_t>(v)] = solve_one(
                    s, c, lanes[static_cast<std::size_t>(t)], 1, v, class_initial(c, v, packed));
            });
    }
    return results;
}

// The classes' results into the report in class order (the same at any lane count), and the
// lanes' stage times summed: with more than one lane, thread ms, not wall.
void add_results(const std::vector<ClassResult>& results, const std::vector<Lane>& lanes,
                 ak_slab_report& report) {
    for (const ClassResult& r : results) {
        report.residual = worst(report.residual, r.residual);
        report.operator_calls += r.calls;
        report.formed_classes += r.formed ? 1 : 0;
        report.sweep_bytes += r.moved;
    }
    for (const Lane& lane : lanes) {
        for (int i = 0; i < AK_SLAB_SOLVE_STAGES; ++i) {
            report.stage_ms[i] += lane.stage_ms[i];
        }
    }
}

// Every class, then chi; the slab's lock is held.
ak_status solve(Slab& s, const ak_context& ctx, const ak_slab_problem& p, const double* initial,
                double* deviation, double* chi, ak_slab_report& report) {
    const int32_t threads = apply_threads(s, ctx);
    const std::vector<double>& drives = prepare_solve(s, ctx, p, threads, report);
    const int64_t stride = padded_stride(s.pixels);
    const int64_t n = s.n_ground * stride;
    std::vector<Lane> lanes = make_lanes(s, lane_count(s, p, threads), n, p.restart);
    if (lanes.empty() || (!s.dense && !map_starts(s))) {
        return AK_E_MEMORY;
    }
    if (lanes[0].block.size > 0 && lanes[0].block.lapack == nullptr) {
        return AK_E_LAPACK;
    }
    const Classes c{p, initial, deviation, drives.data(), report.tau, n, stride};
    add_results(solve_classes(s, c, lanes, threads), lanes, report);
    const Clock::time_point start = Clock::now();
    const int64_t table = s.n_nodes * s.n_defect * s.n_velocity * s.n_table; // entries per readout
    for (int64_t r = 0; r < p.n_readouts; ++r) {
        const ChiTables tables{p.thermal, p.readout + 2 * r * table, p.trace};
        chi_readout(s, tables, deviation, chi + 2 * r * s.window_x * s.window_y, threads);
    }
    report.stage_ms[STAGE_READOUT] += elapsed_ms(start);
    return AK_OK;
}

// The terms of an ak_combine call with count in [1, AK_COMBINE_MAX_TERMS]: AK_E_ARG for a null
// array, AK_E_ALIGN for one off the ABI alignment.
ak_status combine_terms(const double* const* arrays, const double* coefficients, int32_t count,
                        Terms& terms) {
    terms.count = count;
    for (int32_t k = 0; k < count; ++k) {
        if (arrays[k] == nullptr) {
            return AK_E_ARG;
        } else if (!aligned(arrays[k])) {
            return AK_E_ALIGN;
        } else {
            terms.arrays[k] = arrays[k];
            terms.coefficients[k] = coefficients[k];
        }
    }
    return AK_OK;
}

// Chunk c of out = sum_k c_k a_k over n doubles; each element's terms are read before it is
// written.
void combine_chunk(const Terms& terms, double* out, int64_t n, int64_t c) {
    const int64_t begin = c * COMBINE_CHUNK;
    const int64_t end = std::min(n, begin + COMBINE_CHUNK);
    for (int64_t e = begin; e < end; ++e) {
        double sum = 0.0;
        for (int32_t k = 0; k < terms.count; ++k) {
            sum += terms.coefficients[k] * terms.arrays[k][e];
        }
        out[e] = sum;
    }
}

} // namespace

extern "C" AK_EXPORT ak_status ak_slab_solve(ak_slab slab, const ak_context* ctx,
                                             const ak_slab_problem* problem, const double* initial,
                                             double* deviation, double* chi,
                                             ak_slab_report* report) {
    try {
        const std::shared_ptr<Slab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        const ak_status context = check_context_f64(ctx);
        if (context != AK_OK) {
            return context;
        }
        const ak_status checked = check_problem(problem, initial, deviation, chi, report);
        if (checked != AK_OK) {
            return checked;
        }
        if (problem->lanes < 1) {
            return AK_E_ARG;
        }
        *report = ak_slab_report{};
        std::lock_guard<std::mutex> hold(found->busy);
        return solve(*found, *ctx, *problem, initial, deviation, chi, *report);
    } catch (...) { // std::bad_alloc, or a pool thread that cannot start
        return AK_E_MEMORY;
    }
}

extern "C" AK_EXPORT ak_status ak_combine(double* out, const double* const* arrays,
                                          const double* coefficients, int32_t count, int64_t n) {
    if (out == nullptr || arrays == nullptr || coefficients == nullptr || count < 1 ||
        count > AK_COMBINE_MAX_TERMS || n < 0) {
        return AK_E_ARG;
    }
    if (!aligned(out)) {
        return AK_E_ALIGN;
    }
    Terms terms{};
    const ak_status checked = combine_terms(arrays, coefficients, count, terms);
    if (checked != AK_OK) {
        return checked;
    }
    try {
        parallel_for((n + COMBINE_CHUNK - 1) / COMBINE_CHUNK, Pool::max_threads(), 1,
                     [&](int64_t c, int32_t) { combine_chunk(terms, out, n, c); });
        return AK_OK;
    } catch (...) { // a pool thread that cannot start
        return AK_E_MEMORY;
    }
}
