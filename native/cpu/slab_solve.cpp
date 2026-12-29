// Tier-2 plane slab solve (ak_slab_solve in backend.h): per velocity class, right-preconditioned
// restarted GMRES on packed vectors with one classical Gram-Schmidt pass per Arnoldi step, or per
// two steps from BLOCK_FROM on (block_step; JAX's gmres does two passes a step), Givens rotations
// and JAX's breakdown threshold; then the chi readout. Every true residual b - A M y is one
// convolution of the drive plus the pump of M y (ResidualRows): b is never formed, so the stopping
// test |r| <= tolerance tau |m (S - S0) p_th| takes its reference from the drive the residual pass
// forms: the deviation the drive alone builds in one dwell time tau, |b| when G * keeps the drive's
// shape (<= |b| by Cauchy-Schwarz when the drive is the intensity's). A cycle whose estimate meets
// the tolerance forms its residual from its basis (A M V = V Hbar holds with or without
// orthogonality, to the float32 rounding of the basis, whose bound defect_bound adds): if that
// meets the tolerance too, the class ends with delta = M y and no operator call, its residual
// reported as the formed one plus the bound; else, and after a breakdown, a NaN or a cycle that ran
// out, the true residual is recomputed and the next cycle restarts from it. A NaN residual ends the
// class and is reported as NaN. The Krylov basis is float32, so that the sweeps read half the
// bytes; the solution y, the new vector w = A M V_k before it is rounded into the basis and every
// true residual are float64. Its rounding reaches y in every direction, also in a mode the operator
// barely damps and float64 never excites (the population of a conserving table: 2-3e-7 of max
// |delta| at any tolerance, tests/test_pumping.py NATIVE_DEVIATION_FLOOR), which the residual
// cannot see. The solve's own vectors (basis, y, w, ahead) put their g components padded_stride(P)
// entries apart, the initial state and delta keep the ABI's P: warm_start, ResidualRows and
// apply_preconditioner convert as they go. A slab with a coarse block (Slab block: the near-axis
// pixels of a radial grid) preconditions on the right by M Q, Q v = v + Z (E^-1 Z^T v - Z^T v) with
// E = Z^T A M Z formed per class from its tables (block_matrix) and factored by panel_getrf: A M Q
// V = V Hbar holds as before, so the cycle, its formed residual and its rounding bound are
// unchanged; y keeps M^-1 delta and moves by Q V z. A plane slab starts each class from those
// solved before it (class_starts.h). Also ak_combine, the linear combination that forms a march
// start, in chunks of one huge page's size.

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
#include "panel_lu.h"
#include "pool.h"
#include "slab.h"
#include "slab_operator.h"
#include "slab_pixel.h"
#include "small.h"

namespace {

// Doubles per pool task in a vector sweep (16 KiB, in L1). A radial slab's class has n ~ 18600:
// warm two-beam slab at 2048 nodes 46.5 ms against 62.3 at 8192, 47.4 at 1024, 50.3 at 4096;
// plane march (bench_slab_march.py, 128^2) alike at 2048 and 8192, sweeps +15 % at 1024 (M3 Max,
// 2026-12-11).
constexpr int64_t SWEEP_CHUNK = 2048;
// The same for vectors of LONG_SWEEP entries and more, which no cache holds: longer runs of each
// basis vector stream faster from memory. Two beams, one step at a time, sweeps of a warm slab: 70
// ms against 83 at 2048 and 72 at 32768 (256^2), 381 against 450 and 387 (512^2) (M3 Max, 16
// threads, benchmarks/profiles/2026-12-23-cpu-sweeps.md).
constexpr int64_t LONG_SWEEP_CHUNK = 16384;
constexpr int64_t LONG_SWEEP = 8 * LONG_SWEEP_CHUNK; // at least 8 tasks
// Pixels from which a solve runs on the efficiency cores too: below, its passes are too short to
// repay waking them. Warm slabs on the M3 Max's 12 performance cores against all 16 (2026-12-24):
// one beam 256^2 (68 121 pixels) 13.6 ms against 17.2, two beams 256^2 (65 536) 156 against 163,
// two beams near resonance (202 621) and one beam 512^2 (267 289) alike, two beams 512^2 (262 144)
// 1189 against 1134.
constexpr int64_t EFFICIENCY_CORE_PIXELS = 512 * 512;
// Doubles per cache line: 128 B on Apple M (sysctl hw.cachelinesize = 128 on the M3 Max), two lines
// of x86-64's 64 B.
constexpr int64_t CACHE_LINE = 16;
// float64 vectors next to the float32 basis: y, w and a two-step block's second vector, `ahead`.
constexpr int64_t WORK_VECTORS = 3;
// Basis vectors from which the Arnoldi steps go two at a time (block_step): before it the basis is
// cheap to read, and most warm classes close.
constexpr int64_t BLOCK_FROM = 4;
// Smallest |q|^2 / |u|^2 of a block's second vector u before and after its projection off the
// first, q: |q|^2 is the difference of two float64 sums, so |q| keeps few digits below it, and the
// block keeps its first vector alone.
constexpr double BLOCK_BREAKDOWN = 1e-8;
// Unit roundoff of float32, 2^-24 (IEEE 754 binary32, round to nearest): a basis vector rounded to
// float32 is within it of the unit vector it stores, in norm (subnormal entries add < 1e-38).
constexpr double BASIS_ROUNDING = 0x1p-24;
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
    float* basis;  // [restart + 1][n], float32
    double* y;     // the solution's coefficients
    double* work;  // w = A M Q V_k, or a true residual, before it is rounded into the basis
    double* ahead; // A M Q w of a two-step block
    std::vector<double>& partial; // [chunks][partial_stride] per-chunk sums
};

// The coarse block of one class: E = Z^T A M Z over the slab's block pixels, its LU factors and
// the scratch of its solves; entry (c, q) of the block at c p + q, at c stride + q of a vector.
struct Block {
    int64_t pixels = 0;       // p
    int64_t size = 0;         // z = g p
    bool factored = false;    // this class's E is factored: Q applies
    std::vector<double> lu;   // [z][z] column-major: E, then its LU factors (panel_getrf)
    std::vector<int> pivots;  // [z] row k is swapped with row pivots[k], 0-based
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

// Bytes of the solve's vectors of n entries: y, w and `ahead` (float64) first, then the restart + 1
// basis vectors (float32).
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

// Zeroes the entries [P, stride) of each component of w and `ahead`, which no row function writes.
// The sweeps' norms and dots run over the padding, and each basis vector takes its padding from
// theirs: a NaN that a sweep left there in an earlier class or solve (a NaN coefficient times 0)
// would enter every one of the next class. y's padding is never read.
void clear_padding(const Vectors& vec) {
    for (int64_t c = 0; c < vec.n; c += vec.stride) {
        std::fill(vec.work + c + vec.pixels, vec.work + c + vec.stride, 0.0);
        std::fill(vec.ahead + c + vec.pixels, vec.ahead + c + vec.stride, 0.0);
    }
}

// Entries per pool task of a sweep over vectors of n entries, by n alone: the sums are the same at
// any thread count.
int64_t sweep_chunk(int64_t n) { return n >= LONG_SWEEP ? LONG_SWEEP_CHUNK : SWEEP_CHUNK; }

int64_t sweep_chunks(int64_t n) { return (n + sweep_chunk(n) - 1) / sweep_chunk(n); }

int64_t chunk_count(const Vectors& vec) { return sweep_chunks(vec.n); }

// [begin, end) of chunk c.
void chunk_range(const Vectors& vec, int64_t c, int64_t& begin, int64_t& end) {
    begin = c * sweep_chunk(vec.n);
    end = std::min(vec.n, begin + sweep_chunk(vec.n));
}

// Sums of one chunk at most: a block's two dots per basis vector (restart - 1 of them) and |w|^2.
int64_t partial_stride(int64_t restart) { return 2 * restart + 1; }

// Sums partial[c][0..count) over the chunks in chunk order (the same at any thread count).
void reduce_chunks(const Vectors& vec, int64_t count, double* sums) {
    const int64_t stride = partial_stride(vec.restart);
    std::fill(sums, sums + count, 0.0);
    for (int64_t c = 0; c < chunk_count(vec); ++c) {
        for (int64_t i = 0; i < count; ++i) {
            sums[i] += vec.partial[static_cast<std::size_t>(c * stride + i)];
        }
    }
}

double* chunk_partial(const Vectors& vec, int64_t c) {
    return vec.partial.data() + c * partial_stride(vec.restart);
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

// Chunk c of a block's Gram-Schmidt dots: <V_i, w> and <V_i, ahead> for i < count, V_i read once
// for both, then <w, w>.
void block_dots_chunk(const Vectors& vec, int64_t count, int64_t c) {
    int64_t begin = 0, end = 0;
    chunk_range(vec, c, begin, end);
    double* out = chunk_partial(vec, c);
    for (int64_t i = 0; i < count; ++i) {
        dot_pair(column(vec, i), vec.work, vec.ahead, begin, end, out + 2 * i);
    }
    out[2 * count] = dot(vec.work, vec.work, begin, end);
}

// Chunk c of w -= sum_i h_i V_i and ahead -= sum_i p_i V_i (i < count), then <w, w>, <w, ahead> and
// <ahead, ahead> into partial slots 0 to 2.
void block_update_chunk(const Vectors& vec, int64_t count, const double* h, const double* p,
                        int64_t c) {
    int64_t begin = 0, end = 0;
    chunk_range(vec, c, begin, end);
    double* w = vec.work;
    double* ahead = vec.ahead;
    for (int64_t i = 0; i < count; ++i) {
        const float* v = column(vec, i);
        for (int64_t e = begin; e < end; ++e) {
            const double ve = static_cast<double>(v[e]);
            w[e] -= h[i] * ve;
            ahead[e] -= p[i] * ve;
        }
    }
    double* out = chunk_partial(vec, c);
    dot_pair(w, w, ahead, begin, end, out);
    out[2] = dot(ahead, ahead, begin, end);
}

// Chunk c of V_(k+1) = first w and V_(k+2) = second (ahead - along w), rounded to float32.
void block_normalize_chunk(const Vectors& vec, int64_t k, double first, double second, double along,
                           int64_t c) {
    int64_t begin = 0, end = 0;
    chunk_range(vec, c, begin, end);
    float* v = column(vec, k + 1);
    float* next = column(vec, k + 2);
    for (int64_t e = begin; e < end; ++e) {
        v[e] = static_cast<float>(first * vec.work[e]);
        next[e] = static_cast<float>(second * (vec.ahead[e] - along * vec.work[e]));
    }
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

// Chunk c of w = v in float64.
template <class V> void widen_chunk(const Vectors& vec, const V* v, double* w, int64_t c) {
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

// h[0..count) = <V_i, w> and p[0..count) = <V_i, ahead>; returns |w|.
double block_dots(Krylov& kr, int64_t count, double* h, double* p) {
    const Clock::time_point start = Clock::now();
    parallel_for(chunk_count(kr.vec), kr.threads, 1,
                 [&](int64_t c, int32_t) { block_dots_chunk(kr.vec, count, c); });
    std::vector<double> sums(static_cast<std::size_t>(2 * count + 1));
    reduce_chunks(kr.vec, 2 * count + 1, sums.data());
    for (int64_t i = 0; i < count; ++i) {
        h[i] = sums[static_cast<std::size_t>(2 * i)];
        p[i] = sums[static_cast<std::size_t>(2 * i + 1)];
    }
    kr.moved += count * basis_bytes(kr.vec) + 2 * work_bytes(kr.vec);
    kr.stage_ms[STAGE_SWEEPS] += elapsed_ms(start);
    return std::sqrt(sums.back());
}

// The products of a block's two vectors after block_update.
struct BlockNorms {
    double first;  // <w, w>
    double cross;  // <w, ahead>
    double second; // <ahead, ahead>
};

// w -= sum_i h_i V_i and ahead -= sum_i p_i V_i (i < count).
BlockNorms block_update(Krylov& kr, int64_t count, const double* h, const double* p) {
    const Clock::time_point start = Clock::now();
    parallel_for(chunk_count(kr.vec), kr.threads, 1,
                 [&](int64_t c, int32_t) { block_update_chunk(kr.vec, count, h, p, c); });
    double sums[3];
    reduce_chunks(kr.vec, 3, sums);
    kr.moved += count * basis_bytes(kr.vec) + 4 * work_bytes(kr.vec);
    kr.stage_ms[STAGE_SWEEPS] += elapsed_ms(start);
    return {sums[0], sums[1], sums[2]};
}

// V_(k+1) = first w and V_(k+2) = second (ahead - along w), rounded into the float32 basis.
void block_normalize(Krylov& kr, int64_t k, double first, double second, double along) {
    const Clock::time_point start = Clock::now();
    parallel_for(chunk_count(kr.vec), kr.threads, 1, [&](int64_t c, int32_t) {
        block_normalize_chunk(kr.vec, k, first, second, along, c);
    });
    kr.moved += 2 * basis_bytes(kr.vec) + 2 * work_bytes(kr.vec);
    kr.stage_ms[STAGE_SWEEPS] += elapsed_ms(start);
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
// exactly singular E (panel_getrf > 0), and Q is then the identity.
void form_block(Krylov& kr) {
    Block& b = kr.block;
    b.factored = false;
    if (b.size == 0) {
        return;
    }
    const Clock::time_point start = Clock::now();
    block_matrix(kr.s, kr.k, kr.threads, b.lu.data());
    b.factored = panel_getrf(static_cast<int>(b.size), b.lu.data(), b.pivots.data()) == 0;
    kr.stage_ms[STAGE_SETUP] += elapsed_ms(start);
}

// x = Q x: x's block entries replaced by E^-1 of them.
void apply_block(Krylov& kr, double* x) {
    Block& b = kr.block;
    for (int64_t e = 0; e < b.size; ++e) {
        b.rhs[static_cast<std::size_t>(e)] = x[e / b.pixels * kr.vec.stride + e % b.pixels];
    }
    small_getrs(static_cast<int>(b.size), 1, b.lu.data(), b.pivots.data(), b.rhs.data());
    for (int64_t e = 0; e < b.size; ++e) {
        x[e / b.pixels * kr.vec.stride + e % b.pixels] = b.rhs[static_cast<std::size_t>(e)];
    }
}

// out = A M Q v, v a basis vector (float) or w (double): with a factored block, Q v is formed in
// out and the operator runs in place.
template <class V> void apply_operator(Krylov& kr, const V* v, double* out) {
    if (kr.block.factored) {
        const Clock::time_point start = Clock::now();
        parallel_for(chunk_count(kr.vec), kr.threads, 1,
                     [&](int64_t c, int32_t) { widen_chunk(kr.vec, v, out, c); });
        apply_block(kr, out);
        kr.moved += kr.vec.n * static_cast<int64_t>(sizeof(V)) + work_bytes(kr.vec);
        kr.stage_ms[STAGE_SWEEPS] += elapsed_ms(start);
        convolve_box(kr.s, kr.buffers, OperatorRows<double>(kr.s, kr.k, out, out, kr.vec.stride),
                     kr.s.n_ground, kr.threads, kr.stage_ms);
    } else {
        convolve_box(kr.s, kr.buffers, OperatorRows<V>(kr.s, kr.k, v, out, kr.vec.stride),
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
    small_getrs(static_cast<int>(b.size), 1, b.lu.data(), b.pivots.data(), b.rhs.data());
    for (int64_t e = 0; e < b.size; ++e) {
        const auto i = static_cast<std::size_t>(e);
        kr.vec.y[e / b.pixels * kr.vec.stride + e % b.pixels] += b.rhs[i] - b.sums[i];
    }
}

// The columns one Arnoldi step or block added to the relation, the last a breakdown or not.
struct Added {
    int64_t columns;
    bool breakdown;
};

// Step k: V_(k+1) from w = A M Q V_k, orthogonalised in float64, then rounded into the basis;
// column k of the relation and its rounding.
Added single_step(Krylov& kr, Relation& rel, int64_t k) {
    double* w = kr.vec.work;
    std::vector<double> h(static_cast<std::size_t>(k) + 2); // gram_dots adds <w, w>
    apply_operator(kr, column(kr.vec, k), w);
    const double before = gram_dots(kr, k + 1, w, h.data());
    const double after = gram_update(kr, k + 1, h.data(), w);
    const bool breakdown = !(after > BREAKDOWN * before);
    if (!breakdown) {
        normalize_sweep(kr, 1.0 / after, w, column(kr.vec, k + 1));
    }
    h.back() = breakdown ? 0.0 : after; // jax _safe_normalize: no new direction
    single_column(rel, k, h.data());
    return {1, breakdown};
}

// Steps k and k + 1 at once: w = A M Q V_k and A M Q w are orthogonalised together, so that the
// basis is read twice in two steps, not four times (s-step GMRES at s = 2,
// https://www2.eecs.berkeley.edu/Pubs/TechRpts/2010/EECS-2010-37.pdf). A second vector all but
// along the first is dropped: the step is then step k alone.
Added block_step(Krylov& kr, Relation& rel, int64_t k) {
    std::vector<double> h(static_cast<std::size_t>(k) + 2), p(static_cast<std::size_t>(k) + 3);
    apply_operator(kr, column(kr.vec, k), kr.vec.work);
    apply_operator(kr, kr.vec.work, kr.vec.ahead);
    const double before = block_dots(kr, k + 1, h.data(), p.data());
    const BlockNorms u = block_update(kr, k + 1, h.data(), p.data());
    const double after = std::sqrt(u.first);
    if (!(after > BREAKDOWN * before)) {
        h.back() = 0.0; // jax _safe_normalize: no new direction
        single_column(rel, k, h.data());
        return {1, true};
    }
    h.back() = after;
    single_column(rel, k, h.data());
    const double along = u.cross / u.first;
    const double rest = u.second - along * u.cross;
    if (!(rest > BLOCK_BREAKDOWN * u.second)) {
        normalize_sweep(kr, 1.0 / after, kr.vec.work, column(kr.vec, k + 1));
        return {1, false};
    }
    p[static_cast<std::size_t>(k + 1)] = along * after;
    p[static_cast<std::size_t>(k + 2)] = std::sqrt(rest);
    block_normalize(kr, k, 1.0 / after, 1.0 / p.back(), along);
    block_column(rel, k, p.data());
    return {2, false};
}

// True iff the next steps go as a block at k basis vectors past V_0: there is room for two, and one
// more step at the last one's reduction (of the estimate, from `previous`) would not meet atol.
bool block_next(const Hessenberg& hs, double previous, int64_t k, int64_t restart, double atol) {
    if (k < BLOCK_FROM || k + 2 > restart) {
        return false;
    }
    const double last = hs.beta[static_cast<std::size_t>(k)];
    return last * last > atol * previous;
}

// One Arnoldi cycle from V_0 = r / |r| (w holds r on entry): the basis, its relation and the small
// problem. Returns how it ended; update_solution then moves y.
Cycle arnoldi_cycle(Krylov& kr, Hessenberg& hs, Relation& rel, double r_norm, double atol) {
    const int64_t restart = kr.vec.restart;
    std::fill(hs.beta.begin(), hs.beta.end(), 0.0);
    hs.beta[0] = r_norm;
    normalize_sweep(kr, 1.0 / r_norm, kr.vec.work, column(kr.vec, 0));
    Cycle cycle{0, false};
    double previous = r_norm;
    while (cycle.used < restart && !cycle.breakdown) {
        const int64_t k = cycle.used;
        const bool block = block_next(hs, previous, k, restart, atol);
        const Added added = block ? block_step(kr, rel, k) : single_step(kr, rel, k);
        for (int64_t j = k; j < k + added.columns; ++j) {
            previous = std::abs(hs.beta[static_cast<std::size_t>(j)]);
            add_column(hs, j, rel);
            cycle = {j + 1, added.breakdown};
            if (!(std::abs(hs.beta[static_cast<std::size_t>(j + 1)]) > atol)) {
                return cycle;
            }
        }
    }
    return cycle;
}

// y += Q V z, z = R^-1 g of the cycle from a residual of norm r_norm. When its estimate meets atol,
// the same sweep forms the residual from the basis (residual_coefficients); its norm plus the bound
// of the basis's rounding is returned, a bound of the true residual: r0 = r_norm V_0 holds for the
// unrounded V_0, and the relation's columns to their defects. Else nothing.
std::optional<double> update_solution(Krylov& kr, const Hessenberg& hs, const Relation& rel,
                                      const Cycle& cycle, double r_norm, double atol) {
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
    return formed + BASIS_ROUNDING * r_norm + defect_bound(rel, cycle.used, z.data());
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
    Relation rel(kr.vec.restart, BASIS_ROUNDING);
    // NaN > atol is false: a NaN residual (NaN intensity or initial) ends the class, checked per
    // restart
    for (int32_t outer = 0; outer < problem.max_restarts && r_norm > atol; ++outer) {
        const Cycle cycle = arnoldi_cycle(kr, hs, rel, r_norm, atol);
        const std::optional<double> formed = update_solution(kr, hs, rel, cycle, r_norm, atol);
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

// The slab's coarse block with room for E and its solves, not yet factored.
Block coarse_block(const Slab& s) {
    Block b;
    b.pixels = std::ssize(s.block);
    b.size = s.n_ground * b.pixels;
    const auto z = static_cast<std::size_t>(b.size);
    b.lu.resize(z * z);
    b.pivots.resize(z);
    b.rhs.resize(z);
    b.sums.resize(z);
    return b;
}

// One lane's own memory: its Krylov vectors (y, w and `ahead`, then the basis, in the slab's
// mapping), the sweeps' per-chunk sums, its coarse block, the convolution's buffers and its stage
// times.
struct Lane {
    double* y;
    float* basis;
    std::vector<double> partial; // [chunks][partial_stride]
    Block block;
    const Workspace* buffers; // a scratch slot per thread the lane runs on
    double stage_ms[AK_SLAB_SOLVE_STAGES] = {};
    PixelInverses exact; // of the class being solved, two intensity axes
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
    if (four_nodes(s)) { // tau of the drive map: it needs the lookup first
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
    const auto partial = static_cast<std::size_t>(sweep_chunks(n) * partial_stride(restart));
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

// Class v's tables with, on a slab of four nodes a pixel, the lane's pixel inverses, timed in the
// setup stage.
ClassTables solve_tables(const Slab& s, Lane& lane, int32_t threads, double tau, int64_t v) {
    ClassTables k = class_tables(s, v);
    if (four_nodes(s)) {
        const Clock::time_point start = Clock::now();
        const WindowLookup window{s.node_index.data(), s.node_weight.data(),
                                  s.defect_weight.data()};
        invert_pixels(s, v, tau, window, threads, lane.exact);
        if (lane.exact.count > 0) {
            k.slot = lane.exact.slot.data();
            k.exact = lane.exact.blocks.data();
        }
        lane.stage_ms[STAGE_SETUP] += elapsed_ms(start);
    }
    return k;
}

// GMRES of class v on lane `lane` from `initial` (null: zero), its steps on `threads` threads.
ClassResult solve_one(const Slab& s, const Classes& c, Lane& lane, int32_t threads, int64_t v,
                      const double* initial) {
    const int64_t packed = s.n_ground * s.pixels; // doubles of one class of initial and deviation
    Krylov kr{s,
              solve_tables(s, lane, threads, c.tau, v),
              c.drives + v * s.n_nodes * s.n_defect * s.n_ground,
              threads,
              {c.n, c.stride, s.pixels, c.p.restart, lane.basis, lane.y, lane.y + c.n,
               lane.y + 2 * c.n, lane.partial},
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
    const int64_t size = sweep_chunk(c.n);
    parallel_for(sweep_chunks(c.n), threads, 1, [&](int64_t chunk, int32_t) {
        const int64_t end = std::min(c.n, (chunk + 1) * size);
        for (int64_t e = chunk * size; e < end; ++e) {
            c.start[e] = start_entry(c, e, initial != nullptr ? initial[e] : 0.0, order);
        }
    });
}

// The differences advanced by the solution of the class started at `order`, their squared norms in
// sums [START_SUMS], added in chunk order: the same at any thread count.
void advance_start(const ClassStarts<double>& c, const double* solution, int32_t order,
                   double* sums, int32_t threads) {
    const int64_t size = sweep_chunk(c.n);
    const int64_t chunks = sweep_chunks(c.n);
    std::vector<double> partial(static_cast<std::size_t>(chunks * START_SUMS));
    parallel_for(chunks, threads, 1, [&](int64_t chunk, int32_t) {
        const int64_t end = std::min(c.n, (chunk + 1) * size);
        double local[START_SUMS]{}; // one store per chunk: no false sharing of partial
        for (int64_t e = chunk * size; e < end; ++e) {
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

int32_t slab_start_cap(const Slab& s) { return start_cap(four_nodes(s)); }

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

// The threads of a solve: the call's, less the efficiency cores below EFFICIENCY_CORE_PIXELS. A
// matrix convolution keeps them all: its lanes are whole classes, not short passes.
int32_t solve_threads(const Slab& s, const ak_context& ctx) {
    const int32_t threads = apply_threads(s, ctx);
    return s.dense || s.pixels >= EFFICIENCY_CORE_PIXELS
               ? threads
               : std::min(threads, Pool::performance_cores());
}

// chi [n_readouts][Wx][Wy] of the deviation.
void read_chi(const Slab& s, const ak_slab_problem& p, const double* deviation, double* chi,
              int32_t threads) {
    const int64_t table = 2 * s.n_nodes * s.n_defect * s.n_velocity * s.n_table; // reals a readout
    const int64_t map = 2 * s.window_x * s.window_y;
    if (s.listed) {
        const std::vector<double> readouts = side_by_side(s, p, threads);
        for (int64_t r = 0; r < p.n_readouts; r += READOUTS_PER_PASS) {
            listed_chi_readout(s, {p.thermal, readouts.data() + r * table, p.trace},
                               std::min<int64_t>(READOUTS_PER_PASS, p.n_readouts - r), deviation,
                               chi + r * map, threads);
        }
    } else {
        for (int64_t r = 0; r < p.n_readouts; ++r) {
            chi_readout(s, {p.thermal, p.readout + r * table, p.trace}, deviation, chi + r * map,
                        threads);
        }
    }
}

// Every class, then chi; the slab's lock is held.
ak_status solve(Slab& s, const ak_context& ctx, const ak_slab_problem& p, const double* initial,
                double* deviation, double* chi, ak_slab_report& report) {
    const int32_t threads = solve_threads(s, ctx);
    const std::vector<double>& drives = prepare_solve(s, ctx, p, threads, report);
    const int64_t stride = padded_stride(s.pixels);
    const int64_t n = s.n_ground * stride;
    std::vector<Lane> lanes = make_lanes(s, lane_count(s, p, threads), n, p.restart);
    if (lanes.empty() || (!s.dense && !map_starts(s))) {
        return AK_E_MEMORY;
    }
    const Classes c{p, initial, deviation, drives.data(), report.tau, n, stride};
    add_results(solve_classes(s, c, lanes, threads), lanes, report);
    const Clock::time_point start = Clock::now();
    read_chi(s, p, deviation, chi, threads);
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
        const ak_status nodes =
            check_listed(*found, problem->intensity, found->window_x * found->window_y);
        if (nodes != AK_OK) {
            return nodes;
        }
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
