// The radial slab solve on the GPU (radial.h): restarted right-preconditioned GMRES of
// native/cpu/slab_solve.cpp (the node-inverse preconditioner M and the coarse block Q, CGS1,
// Givens rotations) over every velocity class at once, as native/metal/radial.cpp. Each class's
// state lives on the device (RadialClass): a kernel works on the classes in the phase it serves and
// skips the others, so that one launch sequence holds a whole cycle; the host reads the phases
// between cycles. The HODLR product runs on every class in the step at once as tiled GEMMs over
// the field [rows][ncol] (no reduced-precision matrix unit: plain FMA). The cycles run in T, float
// (AK_F32, AK_MIXED) or double (AK_F64); a class stops at |r| <= aim tau |d| (RADIAL_AIM_FRACTION)
// or when a cycle no longer gains (RADIAL_STALL_RATIO). Then each class with drive is checked in
// float64 on the device (the float64 tables and HODLR factors) for the state as stored, and a class
// above the tolerance gets correction solves A e = r / |r| in T, delta += |r| M e in float64, up to
// RADIAL_REFINEMENTS times. The coarse block E = Z^T A M Z is formed and inverted in T on the
// device (cuBLAS getrf and getri, batched over the classes): it only preconditions, the float64
// check guards the accuracy.
#include "radial.h"

#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

#include "gmres_control.h"
#include "hessenberg.h"
#include "hierarchical.h"
#include "pool.h"
#include "radial_host.h"
#include "slab_pixel.h"
#include "sweeps.h"

namespace {

// PHASE_RESIDUAL, PHASE_DONE: radial_control.h
constexpr int32_t PHASE_ARNOLDI = 1;
constexpr int32_t PHASE_UPDATE = 2;
constexpr int GEMM_SPAN = 4;   // rows and columns of C per thread
constexpr int GEMM_DEPTH = 16; // inner entries per shared-memory step
constexpr int GEMM_THREADS = (GEMM_ROWS / GEMM_SPAN) * (GEMM_COLUMNS / GEMM_SPAN); // 128
constexpr int WARPS = THREADS / WARP; // warps of a per-class block

// A class's GMRES state (native/metal/radial.metal RadialClass) in T.
template <class T> struct RadialClass {
    int32_t phase, k, used, cycles, calls, pad;
    T atol, beta; // the stopping residual and the last true one
    T warm;       // a warm start's tau |d|: a first residual above it drops the start; 0: none
    T g[RADIAL_RESTART + 1]; // the rotated right-hand side
    T cs[RADIAL_RESTART], sn[RADIAL_RESTART];
    T r[RADIAL_RESTART * RADIAL_RESTART]; // the rotated Hessenberg, column k at r[j R + k]
};

// The window's node interpolation and a [V][n_nodes][n_defect][g][g] table's class stride.
struct Nodes {
    const int32_t* index; // [Wx][Wy] flat node i n_defect + k
    const double* weight; // [Wx][Wy] t
    const double* defect; // [Wx][Wy] u; null with one axis
    int64_t n_defect, g, class_block;
    TermWeights terms; // AK_DEFECT_WEIGHTS: index is i K
};

// What the solve's kernels read, by value.
template <class T> struct RadialArgs {
    int64_t pixels, classes, n, ncol, block, restart, max_cycles; // P, V, g P, field columns, p
    int32_t correction; // 1: b = drive (a correction solve), 0: b = G * drive
    T rate, stall;
    Nodes nodes;
    RadialClass<T>* state;
    const int32_t* rows;    // [P] box pixel (HODLR row)
    const int32_t* windows; // [P] window pixel
    const T* inverse;       // [V][...][g][g] M at the nodes
    const T* generator;     // S at the nodes
    const T* einv;          // [V][z][z] column-major E^-1, z = g p
    T* basis;               // [V][restart + 1][g][P]
    T* qv;                  // [V][z]
    T* y;                   // [V][g][P]
    T* drive;
    T* x;
    T* field; // [rows][ncol]
    T* conv;
};

// C (+)= A B per batch (row-major; B and C have ncol entries per row).
struct Gemm {
    int64_t m, k, lda; // rows and inner size of A
    int64_t a_batch, b_batch, c_batch, ncol;
    int64_t b_xor; // B batch = batch ^ b_xor (a HODLR level's partner half)
    int32_t add;   // C += A B, else C = A B
};

// The column tiles a GEMM serves: those holding a class in phase `mode`, or every column below
// classes g with a null state (the float64 check).
template <class T> struct Active {
    const RadialClass<T>* state;
    int64_t classes, g;
    int32_t mode;
};

__device__ int64_t thread_index() { return int64_t{blockIdx.x} * blockDim.x + threadIdx.x; }

// out = A in of class v at window pixel w, A a [V][...] node table (M or S), interpolated; with
// term weights its first n terms (n_base for M, K for S).
template <int G, class T>
__device__ void node_matvec(const Nodes& nd, const T* table, int64_t n, int64_t v, int64_t w,
                            const T* in, T* out) {
    const int64_t gg = nd.g * nd.g;
    const T* a0 = table + v * nd.class_block + nd.index[w] * gg;
    if (nd.terms.n_base > 0) {
        matvec_terms<G>(nd.g, weighted(nd.terms, a0, gg, n, w), in, out);
    } else if (nd.n_defect > 1) {
        const Corners<T> c{a0, nd.n_defect * gg, gg, static_cast<T>(nd.weight[w]),
                           static_cast<T>(nd.defect[w])};
        matvec_bilinear<G>(nd.g, c, in, out);
    } else {
        matvec_between<G>(nd.g, a0, static_cast<T>(nd.weight[w]), in, out);
    }
}

// d = the drive at window pixel w from class rows `table` [n_nodes][n_defect][g] of drive_table.
__device__ void node_drive(const Nodes& nd, const double* table, int64_t w, double* d) {
    const double* d0 = table + nd.index[w] * nd.g;
    if (nd.terms.n_base > 0) {
        drive(nd.g, weighted(nd.terms, d0, nd.g, nd.n_defect, w), d);
    } else if (nd.n_defect > 1) {
        drive(nd.g, Corners<double>{d0, nd.n_defect * nd.g, nd.g, nd.weight[w], nd.defect[w]}, d);
    } else {
        drive(nd.g, d0, nd.weight[w], d);
    }
}

// The warp's sum of `value` in lane 0.
template <class T> __device__ T warp_sum(T value) {
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(FULL_MASK, value, offset);
    }
    return value;
}

// The block's sum of `value` for every thread (all THREADS threads call it).
template <class T> __device__ T block_total(T value, T* scratch) {
    value = warp_sum(value);
    if (threadIdx.x % WARP == 0) {
        scratch[threadIdx.x / WARP] = value;
    }
    __syncthreads();
    T total = T(0);
    for (int i = 0; i < WARPS; ++i) {
        total += scratch[i];
    }
    __syncthreads();
    return total;
}

// One pass of the operator over every class in phase `mode` (grid (P blocks, V)): x = M in, field
// = (gamma_c + S) x, plus the drive in a residual of a slab solve. In: the basis vector V_k with
// the coarse block's entries E^-1 V_k (qv) in an Arnoldi step, y in a residual.
template <int G, class T> __global__ void pixels_kernel(RadialArgs<T> a, int32_t mode) {
    const int64_t p = thread_index(), v = blockIdx.y;
    if (p >= a.pixels || a.state[v].phase != mode) {
        return;
    }
    const int64_t g = width<G>(a.nodes.g), at = v * a.n + p, z = a.block * g;
    T in[G > 0 ? G : MAX_GROUND], xv[G > 0 ? G : MAX_GROUND], pv[G > 0 ? G : MAX_GROUND];
    if (mode == PHASE_ARNOLDI) {
        const T* vk = a.basis + (v * (a.restart + 1) + a.state[v].k) * a.n;
        for (int64_t c = 0; c < g; ++c) {
            in[c] = p < a.block ? a.qv[v * z + c * a.block + p] : vk[c * a.pixels + p];
        }
    } else {
        for (int64_t c = 0; c < g; ++c) {
            in[c] = a.y[at + c * a.pixels];
        }
    }
    const int64_t w = a.windows[p];
    node_matvec<G>(a.nodes, a.inverse, a.nodes.terms.n_base, v, w, in, xv);
    node_matvec<G>(a.nodes, a.generator, a.nodes.n_defect, v, w, xv, pv);
    T* out = a.field + a.rows[p] * a.ncol + v * g;
    const bool driven = mode == PHASE_RESIDUAL && a.correction == 0;
    for (int64_t c = 0; c < g; ++c) {
        a.x[at + c * a.pixels] = xv[c];
        out[c] = pv[c] + a.rate * xv[c] + (driven ? a.drive[at + c * a.pixels] : T(0));
    }
}

// qv = E^-1 (V_k on the coarse block) of each class in an Arnoldi step: one block per class.
template <class T> __global__ void block_kernel(RadialArgs<T> a) {
    __shared__ T block[RADIAL_BLOCK];
    const int64_t v = blockIdx.x;
    if (a.state[v].phase != PHASE_ARNOLDI) {
        return; // uniform over the block
    }
    const int64_t z = a.block * a.nodes.g;
    const T* vk = a.basis + (v * (a.restart + 1) + a.state[v].k) * a.n;
    for (int64_t f = threadIdx.x; f < z; f += blockDim.x) {
        block[f] = vk[(f / a.block) * a.pixels + f % a.block];
    }
    __syncthreads();
    const T* e = a.einv + v * z * z; // column-major
    for (int64_t i = threadIdx.x; i < z; i += blockDim.x) {
        T sum = T(0);
        for (int64_t f = 0; f < z; ++f) {
            sum += e[f * z + i] * block[f];
        }
        a.qv[v * z + i] = sum;
    }
}

// Whether the column tile at `column` is served (uniform over a GEMM block).
template <class T> __device__ bool tile_active(const Active<T>& act, int64_t column) {
    if (column >= act.classes * act.g) {
        return false;
    } else if (act.state == nullptr) {
        return true;
    } else {
        const int64_t end = (column + GEMM_COLUMNS - 1) / act.g;
        const int64_t last = end < act.classes ? end : act.classes - 1;
        for (int64_t v = column / act.g; v <= last; ++v) {
            if (act.state[v].phase == act.mode) {
                return true;
            }
        }
        return false;
    }
}

// C (+)= A B per batch (grid (ncol / 32, m / 64, batches), GEMM_THREADS threads of 4 x 4 entries
// each): one block of the HODLR product, on the column tiles `act` serves. m, k and lda are
// multiples of the tile (make_radial pads the ranks).
template <class T>
__global__ void gemm_kernel(Gemm q, Active<T> act, const T* a, const T* b, T* c) {
    __shared__ T as[GEMM_DEPTH][GEMM_ROWS + 1]; // padded: the stores below hit distinct banks
    __shared__ T bs[GEMM_DEPTH][GEMM_COLUMNS];
    const int64_t column = int64_t{blockIdx.x} * GEMM_COLUMNS;
    if (!tile_active(act, column)) {
        return;
    }
    const int64_t row = int64_t{blockIdx.y} * GEMM_ROWS, batch = blockIdx.z;
    a += batch * q.a_batch + row * q.lda;
    b += (batch ^ q.b_xor) * q.b_batch + column;
    c += batch * q.c_batch + row * q.ncol + column;
    const int tx = threadIdx.x % (GEMM_COLUMNS / GEMM_SPAN),
              ty = threadIdx.x / (GEMM_COLUMNS / GEMM_SPAN);
    T acc[GEMM_SPAN][GEMM_SPAN] = {};
    for (int64_t k0 = 0; k0 < q.k; k0 += GEMM_DEPTH) {
        for (int e = threadIdx.x; e < GEMM_ROWS * GEMM_DEPTH; e += GEMM_THREADS) {
            as[e % GEMM_DEPTH][e / GEMM_DEPTH] = a[(e / GEMM_DEPTH) * q.lda + k0 + e % GEMM_DEPTH];
        }
        for (int e = threadIdx.x; e < GEMM_DEPTH * GEMM_COLUMNS; e += GEMM_THREADS) {
            bs[e / GEMM_COLUMNS][e % GEMM_COLUMNS] =
                b[(k0 + e / GEMM_COLUMNS) * q.ncol + e % GEMM_COLUMNS];
        }
        __syncthreads();
        for (int kk = 0; kk < GEMM_DEPTH; ++kk) {
            T fa[GEMM_SPAN], fb[GEMM_SPAN];
            for (int i = 0; i < GEMM_SPAN; ++i) {
                fa[i] = as[kk][ty * GEMM_SPAN + i];
                fb[i] = bs[kk][tx * GEMM_SPAN + i];
            }
            for (int i = 0; i < GEMM_SPAN; ++i) {
                for (int j = 0; j < GEMM_SPAN; ++j) {
                    acc[i][j] += fa[i] * fb[j];
                }
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < GEMM_SPAN; ++i) {
        for (int j = 0; j < GEMM_SPAN; ++j) {
            T* out = c + (ty * GEMM_SPAN + i) * q.ncol + tx * GEMM_SPAN + j;
            *out = q.add != 0 ? *out + acc[i][j] : acc[i][j];
        }
    }
}

// The field's entry of element i of class v: the convolution's output.
template <class T> __device__ T convolved(const RadialArgs<T>& a, int64_t v, int64_t i) {
    const int64_t c = i / a.pixels, p = i - c * a.pixels;
    return a.conv[a.rows[p] * a.ncol + v * a.nodes.g + c];
}

// The Givens rotations of Hessenberg column `col` (k + 2 entries) into class c's state; returns
// the residual estimate |g_{k+1}| (slab_solve.cpp's Arnoldi cycle).
template <class T> __device__ T rotate(RadialClass<T>& c, T* col, int k) {
    for (int j = 0; j < k; ++j) {
        const T t = c.cs[j] * col[j] + c.sn[j] * col[j + 1];
        col[j + 1] = -c.sn[j] * col[j] + c.cs[j] * col[j + 1];
        col[j] = t;
    }
    const T r = sqrt(col[k] * col[k] + col[k + 1] * col[k + 1]);
    c.cs[k] = r > T(0) ? col[k] / r : T(1);
    c.sn[k] = r > T(0) ? col[k + 1] / r : T(0);
    col[k] = r;
    for (int j = 0; j <= k; ++j) {
        c.r[j * RADIAL_RESTART + k] = col[j];
    }
    c.g[k + 1] = -c.sn[k] * c.g[k];
    c.g[k] = c.cs[k] * c.g[k];
    return abs(c.g[k + 1]);
}

// Arnoldi step k of each class in it (one block per class): w = x - conv = A M Q V_k into
// V_{k+1}, one classical Gram-Schmidt pass, normalised; then the rotations and the stopping test.
// Each thread reads back only the w entries it wrote.
template <class T> __global__ void arnoldi_kernel(RadialArgs<T> a) {
    __shared__ T partial[RADIAL_RESTART + 1][WARPS];
    __shared__ T h[RADIAL_RESTART + 2];
    __shared__ T scratch[WARPS];
    const int64_t v = blockIdx.x;
    RadialClass<T>& c = a.state[v];
    if (c.phase != PHASE_ARNOLDI) {
        return; // uniform over the block
    }
    const int k = c.k;
    const int64_t n = a.n;
    T* vs = a.basis + v * (a.restart + 1) * n;
    T* w = vs + (k + 1) * n;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        w[i] = a.x[v * n + i] - convolved(a, v, i);
    }
    for (int j = 0; j <= k; ++j) {
        T dot = T(0);
        for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
            dot += vs[j * n + i] * w[i];
        }
        dot = warp_sum(dot);
        if (threadIdx.x % WARP == 0) {
            partial[j][threadIdx.x / WARP] = dot;
        }
    }
    __syncthreads();
    if (threadIdx.x <= unsigned(k)) {
        T sum = T(0);
        for (int s = 0; s < WARPS; ++s) {
            sum += partial[threadIdx.x][s];
        }
        h[threadIdx.x] = sum;
    }
    __syncthreads();
    T squares = T(0);
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        T wi = w[i];
        for (int j = 0; j <= k; ++j) {
            wi -= h[j] * vs[j * n + i];
        }
        w[i] = wi;
        squares += wi * wi;
    }
    const T norm = sqrt(block_total(squares, scratch));
    const T scale = norm > T(0) ? T(1) / norm : T(0);
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        w[i] *= scale;
    }
    if (threadIdx.x == 0) {
        T col[RADIAL_RESTART + 1];
        T before = norm * norm;
        for (int j = 0; j <= k; ++j) {
            col[j] = h[j];
            before += h[j] * h[j];
        }
        col[k + 1] = norm;
        const bool breakdown = norm <= std::numeric_limits<T>::epsilon() * sqrt(before);
        const T estimate = rotate(c, col, k);
        c.calls += 1;
        if (estimate <= c.atol || breakdown || !isfinite(estimate) || k + 1 == int(a.restart)) {
            c.used = k + 1;
            c.phase = PHASE_UPDATE;
        } else {
            c.k = k + 1;
        }
    }
}

// y += Q V z, z = R^-1 g, of each class at the end of its cycle (one block per class); Q: the
// coarse block's entries of V z go through E^-1 (slab_solve.cpp correct_block).
template <class T> __global__ void update_kernel(RadialArgs<T> a) {
    __shared__ T zs[RADIAL_RESTART];
    __shared__ T block[RADIAL_BLOCK];
    const int64_t v = blockIdx.x;
    RadialClass<T>& c = a.state[v];
    if (c.phase != PHASE_UPDATE) {
        return; // uniform over the block
    }
    const int used = c.used;
    if (threadIdx.x == 0) {
        for (int j = used - 1; j >= 0; --j) {
            T sum = c.g[j];
            for (int i = j + 1; i < used; ++i) {
                sum -= c.r[j * RADIAL_RESTART + i] * zs[i];
            }
            const T d = c.r[j * RADIAL_RESTART + j];
            zs[j] = d != T(0) ? sum / d : T(0);
        }
    }
    __syncthreads();
    const int64_t n = a.n, z = a.block * a.nodes.g;
    const T* vs = a.basis + v * (a.restart + 1) * n;
    T* yv = a.y + v * n;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        T u = T(0);
        for (int j = 0; j < used; ++j) {
            u += zs[j] * vs[j * n + i];
        }
        const int64_t ci = i / a.pixels, p = i - ci * a.pixels;
        if (p < a.block) {
            block[ci * a.block + p] = u;
        } else {
            yv[i] += u;
        }
    }
    __syncthreads();
    const T* e = a.einv + v * z * z; // column-major
    for (int64_t i = threadIdx.x; i < z; i += blockDim.x) {
        T sum = T(0);
        for (int64_t f = 0; f < z; ++f) {
            sum += e[f * z + i] * block[f];
        }
        yv[(i / a.block) * a.pixels + i % a.block] += sum;
    }
    if (threadIdx.x == 0) {
        c.phase = PHASE_RESIDUAL;
    }
}

// The true residual r = b - A M y of each class in its residual pass (one block per class): conv
// - x, plus the drive in a correction solve. The class ends (delta = x) below its atol, after
// max_cycles cycles or when the cycle before stalled (a.stall), else its next cycle starts from
// V_0 = r / |r|. A warm start's first residual above c.warm sets y = 0 and keeps the class in its
// residual pass, which the cycle's last kernel then forms from the cold start.
template <class T> __global__ void residual_kernel(RadialArgs<T> a) {
    __shared__ T scratch[WARPS];
    const int64_t v = blockIdx.x;
    RadialClass<T>& c = a.state[v];
    if (c.phase != PHASE_RESIDUAL) {
        return; // uniform over the block
    }
    const T atol = c.atol, previous = c.beta, warm = c.warm; // read before thread 0 writes them
    const int cycles = c.cycles;
    const int64_t n = a.n;
    T* v0 = a.basis + v * (a.restart + 1) * n;
    T squares = T(0);
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const T given = a.correction != 0 ? a.drive[v * n + i] : T(0);
        const T r = convolved(a, v, i) - a.x[v * n + i] + given;
        v0[i] = r;
        squares += r * r;
    }
    const T beta = sqrt(block_total(squares, scratch));
    const bool dropped = warm > T(0) && beta > warm; // GMRES stagnates from a start that far off
    const bool stalled = cycles > 0 && beta > a.stall * previous;
    const bool ends = !dropped && (!(beta > atol) || cycles >= a.max_cycles || stalled);
    if (dropped) {
        for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
            a.y[v * n + i] = T(0);
        }
    } else if (!ends) {
        for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
            v0[i] /= beta;
        }
    }
    if (threadIdx.x == 0) {
        c.calls += 1;
        c.beta = beta;
        c.warm = T(0);
        if (ends) {
            c.phase = PHASE_DONE;
        } else if (dropped) {
            c.phase = PHASE_RESIDUAL; // the cold start's r = b, formed by the cycle's last pass
        } else {
            c.phase = PHASE_ARNOLDI;
            c.k = 0;
            c.cycles += 1;
            c.g[0] = beta;
        }
    }
}

// What the float64 kernels (the drives, the check) read, by value.
struct WideArgs {
    int64_t pixels, n, ncol;
    double rate;
    Nodes nodes;
    const int32_t* rows;
    const int32_t* windows;
    const int32_t* classes; // [K] the checked classes, in their column order
    const double* generator;
    const double* table; // drive_table [V][n_nodes][n_defect][g]
    int64_t table_block; // n_nodes n_defect g: a class's rows of it
    const double* delta; // the deviation [V][g][P]
};

// Class v's E = Z^T A M Z in T (column-major z x z, z = g p, entry (c p + i, a p + q)) column by
// column (grid (z, V)): pixel q's M e_a on the diagonal, minus G[row_i][row_q] (gamma_c + S) M e_a
// in every row (slab_operator.cpp block_column).
template <int G, class T>
__global__ void form_block_kernel(RadialArgs<T> a, const T* diagonal, int64_t leaf, T* e) {
    __shared__ T xs[MAX_GROUND], ps[MAX_GROUND];
    const int64_t g = width<G>(a.nodes.g), p = a.block, z = g * p;
    const int64_t column = blockIdx.x, v = blockIdx.y, q = column % p;
    if (threadIdx.x == 0) {
        T unit[G > 0 ? G : MAX_GROUND] = {}, xv[G > 0 ? G : MAX_GROUND], pv[G > 0 ? G : MAX_GROUND];
        unit[column / p] = T(1);
        node_matvec<G>(a.nodes, a.inverse, a.nodes.terms.n_base, v, a.windows[q], unit, xv);
        node_matvec<G>(a.nodes, a.generator, a.nodes.n_defect, v, a.windows[q], xv, pv);
        for (int64_t c = 0; c < g; ++c) {
            xs[c] = xv[c];
            ps[c] = pv[c] + a.rate * xv[c];
        }
    }
    __syncthreads();
    T* out = e + (v * z + column) * z;
    const int64_t box = a.rows[q];
    for (int64_t f = threadIdx.x; f < z; f += blockDim.x) {
        const int64_t c = f / p, i = f % p;
        out[f] = -diagonal[a.rows[i] * leaf + box] * ps[c] + (i == q ? xs[c] : T(0));
    }
}

// The drive d of each class (one block per class) into `drive` [V][g][P] in T, and |d|^2 summed
// in float64 into squares[v].
template <int G, class T> __global__ void drive_kernel(WideArgs wa, T* drive, double* squares) {
    const int64_t v = blockIdx.x, g = width<G>(wa.nodes.g);
    const double* table = wa.table + v * wa.table_block;
    double sums[1] = {0.0};
    for (int64_t p = threadIdx.x; p < wa.pixels; p += blockDim.x) {
        double d[G > 0 ? G : MAX_GROUND];
        node_drive(wa.nodes, table, wa.windows[p], d);
        for (int64_t c = 0; c < g; ++c) {
            drive[v * wa.n + c * wa.pixels + p] = static_cast<T>(d[c]);
            sums[0] += d[c] * d[c];
        }
    }
    block_sums(sums);
    if (threadIdx.x == 0) {
        squares[v] = sums[0];
    }
}

// Column k g + c of `field` [rows][ncol] for checked class k (grid (P blocks, K)): u = (gamma_c +
// S) delta + d of its class at each packed pixel's box row, in float64.
template <int G> __global__ void check_pump_kernel(WideArgs wa, double* field) {
    const int64_t p = thread_index(), k = blockIdx.y;
    if (p >= wa.pixels) {
        return;
    }
    const int64_t g = width<G>(wa.nodes.g), v = wa.classes[k], w = wa.windows[p];
    double y[G > 0 ? G : MAX_GROUND], u[G > 0 ? G : MAX_GROUND], d[G > 0 ? G : MAX_GROUND];
    for (int64_t c = 0; c < g; ++c) {
        y[c] = wa.delta[v * wa.n + c * wa.pixels + p];
    }
    node_matvec<G>(wa.nodes, wa.generator, wa.nodes.n_defect, v, w, y, u);
    node_drive(wa.nodes, wa.table + v * wa.table_block, w, d);
    double* out = field + wa.rows[p] * wa.ncol + k * g;
    for (int64_t c = 0; c < g; ++c) {
        out[c] = u[c] + wa.rate * y[c] + d[c];
    }
}

// r = conv - delta of checked class k (one block per class) into residual [K][g][P], and
// norms[k] = |r| (float64 block sums).
__global__ void check_residual_kernel(WideArgs wa, const double* conv, double* residual,
                                      double* norms) {
    const int64_t k = blockIdx.x, v = wa.classes[k], g = wa.nodes.g;
    double sums[1] = {0.0};
    for (int64_t i = threadIdx.x; i < wa.n; i += blockDim.x) {
        const int64_t c = i / wa.pixels, p = i - c * wa.pixels;
        const double r = conv[wa.rows[p] * wa.ncol + k * g + c] - wa.delta[v * wa.n + i];
        residual[k * wa.n + i] = r;
        sums[0] += r * r;
    }
    block_sums(sums);
    if (threadIdx.x == 0) {
        norms[k] = std::sqrt(sums[0]);
    }
}

// delta = scale x, or delta += scale x with add (x in T), scale[i / n] that of element i's class (n
// elements a class).
template <class T>
__global__ void widen_kernel(const T* x, const double* scale, int64_t n, bool add, double* delta,
                             int64_t count) {
    const int64_t i = thread_index();
    if (i < count) {
        const double e = scale[i / n] * static_cast<double>(x[i]);
        delta[i] = add ? delta[i] + e : e;
    }
}

// drive = r / norm in T and y = 0, norm[i / n] that of element i's class: a correction solve's
// right side r / |r|, or every class's drive over its device_scale (fill_drives).
template <class T>
__global__ void correction_kernel(const double* r, const double* norm, int64_t n, T* drive, T* y,
                                  int64_t count) {
    const int64_t i = thread_index();
    if (i < count) {
        drive[i] = static_cast<T>(r[i] * (1.0 / norm[i / n]));
        y[i] = T(0);
    }
}

// Throws Failure{AK_E_MEMORY} for CUBLAS_STATUS_ALLOC_FAILED, Failure{AK_E_DEVICE} for any other
// error.
void check(cublasStatus_t result) {
    if (result == CUBLAS_STATUS_ALLOC_FAILED) {
        throw Failure{AK_E_MEMORY};
    } else if (result != CUBLAS_STATUS_SUCCESS) {
        throw Failure{AK_E_DEVICE};
    }
}

// cuBLAS getrfBatched and getriBatched in T.
cublasStatus_t getrf_batched(cublasHandle_t h, int n, float* const* a, int* pivots, int* info,
                             int batch) {
    return cublasSgetrfBatched(h, n, a, n, pivots, info, batch);
}
cublasStatus_t getrf_batched(cublasHandle_t h, int n, double* const* a, int* pivots, int* info,
                             int batch) {
    return cublasDgetrfBatched(h, n, a, n, pivots, info, batch);
}
cublasStatus_t getri_batched(cublasHandle_t h, int n, const float* const* a, const int* pivots,
                             float* const* c, int* info, int batch) {
    return cublasSgetriBatched(h, n, a, n, pivots, c, n, info, batch);
}
cublasStatus_t getri_batched(cublasHandle_t h, int n, const double* const* a, const int* pivots,
                             double* const* c, int* info, int batch) {
    return cublasDgetriBatched(h, n, a, n, pivots, c, n, info, batch);
}

// A cuBLAS handle, destroyed with its owner.
struct Blas {
    cublasHandle_t handle = nullptr;
    Blas() { check(cublasCreate(&handle)); }
    Blas(const Blas&) = delete;
    Blas& operator=(const Blas&) = delete;
    ~Blas() { cublasDestroy(handle); }
};

// The solve's device buffers in T, for one restart.
template <class T> struct Workspace {
    int32_t restart = 0; // 0: none yet
    Device<RadialClass<T>> state;
    Device<T> factors; // the padded HODLR factors in T
    Device<T> field, conv, sent, x, y, basis, drive, qv, einv;
    Device<T> block_matrix;        // [V][z][z] column-major: E, then its LU factors
    Device<T*> matrices, inverses; // [V] pointers into block_matrix and einv
};

} // namespace

struct Radial {
    Hierarchical h;               // float64, for tau
    std::vector<double> weight;   // [Bx][By] tau's area weight; empty: 1
    std::vector<int32_t> rows;    // [P] box pixel (HODLR row) of each packed pixel
    std::vector<int32_t> windows; // [P] window pixel of each packed pixel
    int64_t block = 0, size = 0, ncol = 0, sent_size = 0;
    std::vector<int64_t> ranks;                      // [levels] padded to GEMM_ROWS
    std::vector<int64_t> left_at, right_at, sent_at; // offsets per level
    std::vector<double> padded;                      // the factors with the padded ranks
    Device<double> factors;                          // padded, float64
    Device<int32_t> device_rows, device_windows;
    // The float64 check's buffers and the coarse block's pivots and info, for every class.
    Device<double> field, conv, sent, residual, norms;
    Device<double> scales; // [V] each class's device_scale (fill_drives)
    Device<int32_t> classes, pivots, info;
    Blas blas;
    Workspace<float> narrow;
    Workspace<double> wide;
};

namespace {

// The factors with each rank padded to k' (zero columns and rows): the diagonal as is, left_l
// [size][k'] and right_l [2^(l+1)][k'][half] (native/metal/radial.cpp float_factors).
void pad_factors(Radial& r) {
    const Hierarchical& h = r.h;
    FactorLayout layout = layout_factors(h, r.size, r.ncol);
    r.ranks = std::move(layout.ranks);
    r.left_at = std::move(layout.left_at);
    r.right_at = std::move(layout.right_at);
    r.sent_at = std::move(layout.sent_at);
    r.sent_size = std::max<int64_t>(layout.sent, 1);
    r.padded.assign(static_cast<std::size_t>(layout.entries), 0.0);
    std::copy(h.factors.begin(), h.factors.begin() + r.size * h.leaf, r.padded.begin());
    for (int64_t l = 0; l < h.levels; ++l) {
        const auto level = static_cast<std::size_t>(l);
        const int64_t k = h.ranks[level], kp = r.ranks[level], half = h.leaf << (h.levels - l - 1);
        const double* left = h.factors.data() + h.left_at[level];
        const double* right = h.factors.data() + h.right_at[level];
        for (int64_t a = 0; a < r.size; ++a) {
            std::copy(left + a * k, left + (a + 1) * k,
                      r.padded.begin() + r.left_at[level] + a * kp);
        }
        for (int64_t b = 0; b < (int64_t{2} << l); ++b) {
            for (int64_t i = 0; i < k; ++i) {
                const double* row = right + (b * k + i) * half;
                std::copy(row, row + half,
                          r.padded.begin() + r.right_at[level] + (b * kp + i) * half);
            }
        }
    }
}

template <class T> Workspace<T>& workspace(Radial& r) {
    if constexpr (std::is_same_v<T, float>) {
        return r.narrow;
    } else {
        return r.wide;
    }
}

// The workspace in T for `restart`, made on first use or for another restart; the field starts at
// zero (its rows off the mask and its columns past V g stay so).
template <class T>
Workspace<T>& ready_workspace(const CudaSlab& s, Radial& r, int32_t restart, cudaStream_t stream) {
    Workspace<T>& w = workspace<T>(r);
    if (w.restart == restart) {
        return w;
    }
    const int64_t n = s.n_ground * s.pixels, z = s.n_ground * r.block, v = s.n_velocity;
    w = Workspace<T>{};
    w.state = device<RadialClass<T>>(v);
    w.factors = device<T>(std::ssize(r.padded));
    if constexpr (std::is_same_v<T, float>) {
        upload(w.factors.get(), std::vector<float>(r.padded.begin(), r.padded.end()).data(),
               std::ssize(r.padded), stream);
    } else {
        upload(w.factors.get(), r.padded.data(), std::ssize(r.padded), stream);
    }
    w.field = device<T>(r.size * r.ncol);
    check(cudaMemsetAsync(w.field.get(), 0, r.size * r.ncol * sizeof(T), stream));
    w.conv = device<T>(r.size * r.ncol);
    w.sent = device<T>(r.sent_size);
    w.x = device<T>(v * n);
    w.y = device<T>(v * n);
    w.drive = device<T>(v * n);
    w.basis = device<T>(v * (restart + 1) * n);
    w.qv = device<T>(std::max<int64_t>(v * z, 1));
    w.einv = device<T>(std::max<int64_t>(v * z * z, 1));
    w.block_matrix = device<T>(std::max<int64_t>(v * z * z, 1));
    std::vector<T*> matrices, inverses;
    for (int64_t c = 0; c < v; ++c) {
        matrices.push_back(w.block_matrix.get() + c * z * z);
        inverses.push_back(w.einv.get() + c * z * z);
    }
    w.matrices = device_copy(matrices.data(), v, stream);
    w.inverses = device_copy(inverses.data(), v, stream);
    w.restart = restart;
    return w;
}

Nodes nodes_of(const CudaSlab& s) {
    return {s.device.node_index.get(),
            s.device.node_weight.get(),
            s.device.defect_weight.get(),
            s.n_defect,
            s.n_ground,
            s.n_nodes * s.n_defect * s.n_ground * s.n_ground,
            term_weights(s)};
}

template <class T>
RadialArgs<T> radial_args(const CudaSlab& s, const Radial& r, Workspace<T>& w,
                          const ak_slab_problem& p) {
    const Blocks<T>& b = arithmetic<T>(s).blocks;
    RadialArgs<T> a{};
    a.pixels = s.pixels;
    a.classes = s.n_velocity;
    a.n = s.n_ground * s.pixels;
    a.ncol = r.ncol;
    a.block = r.block;
    a.restart = p.restart;
    a.max_cycles = std::max(p.max_restarts, 0);
    a.correction = 0;
    a.rate = static_cast<T>(s.rate);
    a.stall = static_cast<T>(RADIAL_STALL_RATIO);
    a.nodes = nodes_of(s);
    a.state = w.state.get();
    a.rows = r.device_rows.get();
    a.windows = r.device_windows.get();
    a.inverse = b.inverse.get();
    a.generator = b.generator.get();
    a.einv = w.einv.get();
    a.basis = w.basis.get();
    a.qv = w.qv.get();
    a.y = w.y.get();
    a.drive = w.drive.get();
    a.x = w.x.get();
    a.field = w.field.get();
    a.conv = w.conv.get();
    return a;
}

WideArgs wide_args(const CudaSlab& s, const Radial& r, const double* table, const double* delta) {
    return {s.pixels,
            s.n_ground * s.pixels,
            r.ncol,
            s.rate,
            nodes_of(s),
            r.device_rows.get(),
            r.device_windows.get(),
            r.classes.get(),
            s.wide.blocks.generator.get(),
            table,
            s.n_nodes * s.n_defect * s.n_ground,
            delta};
}

template <class T>
void launch_gemm(cudaStream_t stream, const Gemm& q, int64_t batches, const Active<T>& act,
                 const T* a, const T* b, T* c) {
    const dim3 grid(static_cast<unsigned>(q.ncol / GEMM_COLUMNS),
                    static_cast<unsigned>(q.m / GEMM_ROWS), static_cast<unsigned>(batches));
    gemm_kernel<T><<<grid, GEMM_THREADS, 0, stream>>>(q, act, a, b, c);
    check_launch();
}

// conv = G * field on the column tiles `act` serves: the sends right_l field of every level, the
// diagonal blocks, then left_l (the partner half's send) per level (native/metal/radial.cpp
// encode_hodlr).
template <class T>
void hodlr(cudaStream_t stream, const Radial& r, const T* factors, const T* field, T* sent, T* conv,
           const Active<T>& act) {
    const Hierarchical& h = r.h;
    const int64_t leaf = h.leaf, ncol = r.ncol;
    for (int64_t l = 0; l < h.levels; ++l) {
        const auto level = static_cast<std::size_t>(l);
        const int64_t k = r.ranks[level], half = leaf << (h.levels - l - 1);
        const Gemm send{k, half, half, k * half, half * ncol, k * ncol, ncol, 0, 0};
        launch_gemm(stream, send, int64_t{2} << l, act, factors + r.right_at[level], field,
                    sent + r.sent_at[level]);
    }
    const Gemm diagonal{leaf, leaf, leaf, leaf * leaf, leaf * ncol, leaf * ncol, ncol, 0, 0};
    launch_gemm(stream, diagonal, int64_t{1} << h.levels, act, factors, field, conv);
    for (int64_t l = 0; l < h.levels; ++l) {
        const auto level = static_cast<std::size_t>(l);
        const int64_t k = r.ranks[level], half = leaf << (h.levels - l - 1);
        const Gemm receive{half, k, k, half * k, k * ncol, half * ncol, ncol, 1, 1};
        launch_gemm(stream, receive, int64_t{2} << l, act, factors + r.left_at[level],
                    sent + r.sent_at[level], conv);
    }
}

// One operator pass over the classes in phase `mode` (pixels_kernel), then G *.
template <class T>
void radial_operator(const CudaSlab& s, cudaStream_t stream, const Radial& r, const Workspace<T>& w,
                     const RadialArgs<T>& a, int32_t mode) {
    const dim3 grid(blocks(s.pixels), static_cast<unsigned>(s.n_velocity));
    with_ground(s.n_ground, [&]<int G>(std::integral_constant<int, G>) {
        pixels_kernel<G, T><<<grid, THREADS, 0, stream>>>(a, mode);
    });
    check_launch();
    hodlr<T>(stream, r, w.factors.get(), w.field.get(), w.sent.get(), w.conv.get(),
             Active<T>{w.state.get(), s.n_velocity, s.n_ground, mode});
}

// Launches `kernel` with one block per class.
template <class T>
void per_class(const CudaSlab& s, cudaStream_t stream, void (*kernel)(RadialArgs<T>),
               const RadialArgs<T>& a) {
    kernel<<<static_cast<unsigned>(s.n_velocity), THREADS, 0, stream>>>(a);
    check_launch();
}

// One GMRES cycle of every class in it: `restart` Arnoldi steps, the update, the true residual.
template <class T>
void cycle(const CudaSlab& s, cudaStream_t stream, const Radial& r, const Workspace<T>& w,
           const RadialArgs<T>& a) {
    for (int64_t k = 0; k < a.restart; ++k) {
        if (r.block > 0) {
            per_class<T>(s, stream, block_kernel<T>, a);
        }
        radial_operator<T>(s, stream, r, w, a, PHASE_ARNOLDI);
        per_class<T>(s, stream, arnoldi_kernel<T>, a);
    }
    per_class<T>(s, stream, update_kernel<T>, a);
    radial_operator<T>(s, stream, r, w, a, PHASE_RESIDUAL);
    per_class<T>(s, stream, residual_kernel<T>, a);
}

// Whether every class is done: the phases read back.
template <class T> bool all_done(const CudaSlab& s, cudaStream_t stream, const Workspace<T>& w) {
    std::vector<int32_t> phases(static_cast<std::size_t>(s.n_velocity));
    check(cudaMemcpy2DAsync(phases.data(), sizeof(int32_t), w.state.get(), sizeof(RadialClass<T>),
                            sizeof(int32_t), static_cast<std::size_t>(s.n_velocity),
                            cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    return std::all_of(phases.begin(), phases.end(), [](int32_t p) { return p == PHASE_DONE; });
}

// The cycles of the classes not done (the first starts with their true residuals), until every
// class is done or max_restarts + 1 cycles ran.
template <class T>
void run_cycles(const CudaSlab& s, cudaStream_t stream, const Radial& r, const Workspace<T>& w,
                const RadialArgs<T>& a, int32_t max_restarts) {
    for (int32_t c = 0; c <= std::max(max_restarts, 0) && !all_done<T>(s, stream, w); ++c) {
        if (c == 0) {
            radial_operator<T>(s, stream, r, w, a, PHASE_RESIDUAL);
            per_class<T>(s, stream, residual_kernel<T>, a);
        }
        cycle<T>(s, stream, r, w, a);
    }
}

// The states on the host, after the stream's work.
template <class T>
std::vector<RadialClass<T>> read_states(const CudaSlab& s, cudaStream_t stream,
                                        const Workspace<T>& w) {
    std::vector<RadialClass<T>> states(static_cast<std::size_t>(s.n_velocity));
    check(cudaMemcpyAsync(states.data(), w.state.get(), states.size() * sizeof(RadialClass<T>),
                          cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    return states;
}

// Each class's reference tau |d|, its drive d / s [V][g][P] in T on the device (formed in float64
// in r.residual), s its device_scale (gmres_control.h), and y = 0, and r.scales = the device_scale
// of each class.
template <class T>
std::vector<double> fill_drives(const CudaSlab& s, cudaStream_t stream, const Radial& r,
                                Workspace<T>& w, const double* table, double tau) {
    const Device<double> squares = device<double>(s.n_velocity);
    const WideArgs wa = wide_args(s, r, table, nullptr);
    with_ground(s.n_ground, [&]<int G>(std::integral_constant<int, G>) {
        drive_kernel<G, double><<<static_cast<unsigned>(s.n_velocity), THREADS, 0, stream>>>(
            wa, r.residual.get(), squares.get());
    });
    check_launch();
    std::vector<double> reference(static_cast<std::size_t>(s.n_velocity));
    check(cudaMemcpyAsync(reference.data(), squares.get(), reference.size() * sizeof(double),
                          cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    const int64_t n = s.n_ground * s.pixels, v_count = s.n_velocity;
    std::vector<double> scales(reference.size());
    for (std::size_t v = 0; v < reference.size(); ++v) {
        reference[v] = tau * std::sqrt(reference[v]);
        scales[v] = device_scale(reference[v]);
    }
    upload(r.scales.get(), scales.data(), std::ssize(scales), stream);
    correction_kernel<T><<<blocks(v_count * n), THREADS, 0, stream>>>(
        r.residual.get(), r.scales.get(), n, w.drive.get(), w.y.get(), v_count * n);
    check_launch();
    return reference;
}

// einv = E^-1 of every class: E formed and inverted in T (cuBLAS getrf, getri);
// Failure{AK_E_LAPACK} for a singular E.
template <class T>
void invert_blocks(const CudaSlab& s, cudaStream_t stream, Radial& r, Workspace<T>& w,
                   const RadialArgs<T>& a) {
    const int64_t z = s.n_ground * r.block, v = s.n_velocity;
    if (z == 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned>(z), static_cast<unsigned>(v));
    with_ground(s.n_ground, [&]<int G>(std::integral_constant<int, G>) {
        form_block_kernel<G, T>
            <<<grid, THREADS, 0, stream>>>(a, w.factors.get(), r.h.leaf, w.block_matrix.get());
    });
    check_launch();
    const auto n = static_cast<int>(z), batch = static_cast<int>(v);
    check(cublasSetStream(r.blas.handle, stream));
    check(getrf_batched(r.blas.handle, n, w.matrices.get(), r.pivots.get(), r.info.get(), batch));
    std::vector<int32_t> info(static_cast<std::size_t>(v));
    check(cudaMemcpyAsync(info.data(), r.info.get(), info.size() * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (std::any_of(info.begin(), info.end(), [](int32_t i) { return i != 0; })) {
        throw Failure{AK_E_LAPACK};
    }
    check(getri_batched(r.blas.handle, n, w.matrices.get(), r.pivots.get(), w.inverses.get(),
                        r.info.get(), batch));
}

// Each class's state for a slab solve that stops at aim tau |d| (`reference`), uploaded, in the
// units of its device problem (over device_scale): a class without drive is done at x = 0, as the
// CPU's; a warm start whose residual exceeds tau |d| is dropped.
template <class T>
void start_states(const CudaSlab& s, cudaStream_t stream, Workspace<T>& w,
                  const std::vector<double>& reference, double aim, bool warm) {
    const int64_t n = s.n_ground * s.pixels;
    std::vector<RadialClass<T>> states(reference.size(), RadialClass<T>{});
    for (std::size_t v = 0; v < reference.size(); ++v) {
        const double relative = reference[v] / device_scale(reference[v]); // in [1, 2), 0 or NaN
        states[v].atol = static_cast<T>(aim * relative);
        states[v].warm = warm ? static_cast<T>(relative) : T(0);
        states[v].phase = reference[v] == 0.0 ? PHASE_DONE : PHASE_RESIDUAL;
        if (reference[v] == 0.0) {
            check(cudaMemsetAsync(w.x.get() + v * n, 0, n * sizeof(T), stream));
        }
    }
    upload(w.state.get(), states.data(), std::ssize(states), stream);
}

// |r| of `classes` in `deviation` (r = b - A delta in float64 for the state as stored) into
// r.norms, r.residual [K][g][P]; returns the norms.
std::vector<double> check_classes(const CudaSlab& s, cudaStream_t stream, Radial& r,
                                  const double* table, const double* deviation,
                                  const std::vector<int32_t>& classes) {
    const auto count = static_cast<int64_t>(classes.size());
    upload(r.classes.get(), classes.data(), count, stream);
    const WideArgs wa = wide_args(s, r, table, deviation);
    check(cudaMemsetAsync(r.field.get(), 0, r.size * r.ncol * sizeof(double), stream));
    const dim3 grid(blocks(s.pixels), static_cast<unsigned>(count));
    with_ground(s.n_ground, [&]<int G>(std::integral_constant<int, G>) {
        check_pump_kernel<G><<<grid, THREADS, 0, stream>>>(wa, r.field.get());
    });
    check_launch();
    hodlr<double>(stream, r, r.factors.get(), r.field.get(), r.sent.get(), r.conv.get(),
                  Active<double>{nullptr, count, s.n_ground, 0});
    check_residual_kernel<<<static_cast<unsigned>(count), THREADS, 0, stream>>>(
        wa, r.conv.get(), r.residual.get(), r.norms.get());
    check_launch();
    std::vector<double> norms(classes.size());
    check(cudaMemcpyAsync(norms.data(), r.norms.get(), norms.size() * sizeof(double),
                          cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    return norms;
}

// Correction solves of classes[k], k in `failed`, every other class done: A e = r / |r| from zero
// (r = r.residual[k], b given) to aim tau |d| / |r|, then delta += |r| M e in float64. Returns
// their operator calls.
template <class T>
int64_t correct(const CudaSlab& s, cudaStream_t stream, StageClock& clock, Radial& r,
                Workspace<T>& w, RadialArgs<T> a, const std::vector<int32_t>& classes,
                const std::vector<int64_t>& failed, const std::vector<double>& norms,
                const std::vector<double>& reference, double aim, int32_t max_restarts,
                double* deviation) {
    const int64_t n = s.n_ground * s.pixels;
    std::vector<RadialClass<T>> states(static_cast<std::size_t>(s.n_velocity), RadialClass<T>{});
    for (RadialClass<T>& c : states) {
        c.phase = PHASE_DONE;
    }
    for (const int64_t k : failed) {
        const int64_t v = classes[static_cast<std::size_t>(k)];
        const double norm = norms[static_cast<std::size_t>(k)];
        correction_kernel<T>
            <<<blocks(n), THREADS, 0, stream>>>(r.residual.get() + k * n, r.norms.get() + k, n,
                                                w.drive.get() + v * n, w.y.get() + v * n, n);
        check_launch();
        states[static_cast<std::size_t>(v)].phase = PHASE_RESIDUAL;
        states[static_cast<std::size_t>(v)].atol =
            static_cast<T>(aim * reference[static_cast<std::size_t>(v)] / norm);
    }
    upload(w.state.get(), states.data(), std::ssize(states), stream);
    a.correction = 1;
    clock.mark(STAGE_PUMP);
    run_cycles<T>(s, stream, r, w, a, max_restarts);
    states = read_states<T>(s, stream, w);
    int64_t calls = 0;
    for (const int64_t k : failed) {
        const int64_t v = classes[static_cast<std::size_t>(k)];
        calls += states[static_cast<std::size_t>(v)].calls;
        widen_kernel<T><<<blocks(n), THREADS, 0, stream>>>(w.x.get() + v * n, r.norms.get() + k, n,
                                                           true, deviation + v * n, n);
        check_launch();
    }
    return calls;
}

// Each class of `deviation` with drive checked in float64, out.residual the largest |r| / (tau
// |d|) (NaN first); a class above the tolerance gets correction solves and is checked again, at
// most RADIAL_REFINEMENTS times, then keeps its residual (a NaN one is not corrected).
template <class T>
void certify(const CudaSlab& s, cudaStream_t stream, StageClock& clock, Radial& r, Workspace<T>& w,
             const RadialArgs<T>& a, const ak_slab_problem& p, const double* table,
             const std::vector<double>& reference, double aim, double* deviation,
             RadialResult& out) {
    std::vector<double> residual(reference.size(), 0.0); // a class without drive: residual 0
    std::vector<int32_t> classes = driven_classes<int32_t>(reference);
    for (int32_t pass = 0; !classes.empty(); ++pass) {
        clock.mark(STAGE_DRAIN);
        const std::vector<double> norms = check_classes(s, stream, r, table, deviation, classes);
        out.checks += std::ssize(classes);
        std::vector<int64_t> failed; // indices into classes
        for (std::size_t k = 0; k < classes.size(); ++k) {
            const auto v = static_cast<std::size_t>(classes[k]);
            residual[v] = norms[k] / reference[v];
            if (norms[k] > p.tolerance * reference[v]) {
                failed.push_back(static_cast<int64_t>(k));
            }
        }
        if (pass == RADIAL_REFINEMENTS || failed.empty()) {
            break;
        }
        clock.mark(STAGE_SETUP);
        out.calls += correct<T>(s, stream, clock, r, w, a, classes, failed, norms, reference, aim,
                                p.max_restarts, deviation);
        out.refinements += std::ssize(failed);
        classes = classes_at(classes, failed);
    }
    for (const double e : residual) {
        out.residual = worst(out.residual, e);
    }
}

} // namespace

std::shared_ptr<Radial> make_radial(const CudaSlab& s, const ak_slab_medium& m) {
    auto r = std::make_shared<Radial>();
    if (!pixel_maps(s, r->rows, r->windows)) {
        throw Failure{AK_E_SHAPE};
    }
    const int64_t rows = r->rows.empty() ? 0 : r->rows.back() + 1;
    const ak_status copied = copy_hierarchical(m, rows, r->h);
    r->block = m.block;
    if (copied != AK_OK) {
        throw Failure{copied};
    } else if (!radial_shape_ok(r->h, r->rows, m.block, s.pixels, s.n_ground)) {
        throw Failure{AK_E_SHAPE};
    }
    r->size = r->h.leaf << r->h.levels;
    r->ncol = round_up(s.n_velocity * s.n_ground, GEMM_COLUMNS);
    if (m.weight != nullptr) {
        r->weight.assign(m.weight, m.weight + s.box_x * s.box_y);
    }
    pad_factors(*r);
    const cudaStream_t stream = nullptr;
    const int64_t v = s.n_velocity, n = s.n_ground * s.pixels, z = s.n_ground * r->block;
    r->factors = device_copy(r->padded.data(), std::ssize(r->padded), stream);
    r->device_rows = device_copy(r->rows.data(), std::ssize(r->rows), stream);
    r->device_windows = device_copy(r->windows.data(), std::ssize(r->windows), stream);
    r->field = device<double>(r->size * r->ncol);
    r->conv = device<double>(r->size * r->ncol);
    r->sent = device<double>(r->sent_size);
    r->residual = device<double>(v * n);
    r->norms = device<double>(v);
    r->scales = device<double>(v);
    r->classes = device<int32_t>(v);
    r->pivots = device<int32_t>(std::max<int64_t>(v * z, 1));
    r->info = device<int32_t>(v);
    return r;
}

double radial_dwell_time(const CudaSlab& s, cudaStream_t stream, const double* intensity,
                         int32_t threads) {
    std::vector<double> host(static_cast<std::size_t>(s.window_x * s.window_y));
    check(cudaMemcpyAsync(host.data(), intensity, host.size() * sizeof(double), cudaMemcpyDefault,
                          stream));
    check(cudaStreamSynchronize(stream));
    const Radial& r = *s.radial;
    return hodlr_dwell_time(r.h, r.rows, r.windows, r.weight, host.data(), threads);
}

template <class T>
RadialResult radial_solve(CudaSlab& s, cudaStream_t stream, StageClock& clock,
                          const ak_slab_problem& p, const double* wide_drive, double tau,
                          const double* initial, double* deviation) {
    if (p.restart < 1 || p.restart > RADIAL_RESTART) {
        throw Failure{AK_E_SHAPE};
    }
    Radial& r = *s.radial;
    clock.mark(STAGE_SETUP);
    Workspace<T>& w = ready_workspace<T>(s, r, p.restart, stream);
    const int64_t n = s.n_ground * s.pixels;
    const std::vector<double> reference = fill_drives<T>(s, stream, r, w, wide_drive, tau);
    if (initial != nullptr) {
        warm_starts<T>(s, stream, tau, initial, r.scales.get(), w.y.get());
    }
    const RadialArgs<T> a = radial_args<T>(s, r, w, p);
    invert_blocks<T>(s, stream, r, w, a);
    const double aim = RADIAL_AIM_FRACTION * p.tolerance;
    start_states<T>(s, stream, w, reference, aim, initial != nullptr);
    RadialResult out;
    clock.mark(STAGE_PUMP);
    run_cycles<T>(s, stream, r, w, a, p.max_restarts);
    for (const RadialClass<T>& c : read_states<T>(s, stream, w)) {
        out.calls += c.calls;
    }
    widen_kernel<T><<<blocks(s.n_velocity * n), THREADS, 0, stream>>>(
        w.x.get(), r.scales.get(), n, false, deviation, s.n_velocity * n);
    check_launch();
    certify<T>(s, stream, clock, r, w, a, p, wide_drive, reference, aim, deviation, out);
    return out;
}

template RadialResult radial_solve<float>(CudaSlab&, cudaStream_t, StageClock&,
                                          const ak_slab_problem&, const double*, double,
                                          const double*, double*);
template RadialResult radial_solve<double>(CudaSlab&, cudaStream_t, StageClock&,
                                           const ak_slab_problem&, const double*, double,
                                           const double*, double*);
