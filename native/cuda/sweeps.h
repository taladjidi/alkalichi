#ifndef ALKALICHI_CUDA_SWEEPS_H
#define ALKALICHI_CUDA_SWEEPS_H

#include <algorithm>
#include <cstdint>

#include "class_starts.h"
#include "device.h"

// Vector sweeps of the GMRES (solve.cu) on vectors of n reals T (double, or float for the float32
// solve): dot products and updates over up to SWEEP_MAX basis vectors in one pass, reduced in a
// fixed order (the same sums on every run): per thread in T over a grid-stride loop (n /
// (SWEEP_BLOCKS THREADS) terms: 41 for the 512^2 window at g = 5), then in float64 per block
// (block_sums) and over the blocks (reduce).

// Blocks of a sweep: 32 per SM of the RTX 3050 (20 SMs). 160, 640 and 2560 blocks all ran the
// sweeps at 210 GB/s, the card's DRAM bandwidth (prototype kernels timed on the box, 2026-12-02).
constexpr int SWEEP_BLOCKS = 640;
// Basis vectors per sweep kernel, a template parameter (0..SWEEP_MAX instances): the vectors'
// sums stay in registers. >= KRYLOV_DIMENSION (alkalichi/nonlocal_chi.py), so the default restart
// takes one pass.
constexpr int SWEEP_MAX = 32;
constexpr int WARP = 32;                    // threads per warp
constexpr unsigned FULL_MASK = 0xffffffffU; // every lane of a warp

// Sums each of the SUMS values over the block's threads (warp shuffles, then the warps in order):
// thread 0 holds the block sums on return. Every thread of the block must call it.
template <int SUMS> __device__ void block_sums(double (&values)[SUMS]) {
    __shared__ double warps[THREADS / WARP][SUMS];
    const unsigned lane = threadIdx.x % WARP, warp = threadIdx.x / WARP;
    for (int i = 0; i < SUMS; ++i) {
        double v = values[i];
        for (int offset = WARP / 2; offset > 0; offset /= 2) {
            v += __shfl_down_sync(FULL_MASK, v, offset);
        }
        if (lane == 0) {
            warps[warp][i] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 0; i < SUMS; ++i) {
            double sum = 0.0;
            for (int k = 0; k < THREADS / WARP; ++k) {
                sum += warps[k][i];
            }
            values[i] = sum;
        }
    }
}

// The reductions' scratch for one solve of Krylov dimension `restart` over n_velocity classes:
// block partials [max(SWEEP_BLOCKS, rows)][slots], their sums, and the sums in pinned memory, which
// the kernels write directly (mapped memory, CUDA C++ guide). slots: the most values one pass sums,
// the restart + 2 of orthogonalise (up to restart vectors, w . w before and after), the START_SUMS
// of advance_start or the n_velocity of drive_norms; rows: the blocks of a pixel kernel that also
// sums through it (the true residual, the drive norms).
struct Sweeps {
    int64_t slots;
    Device<double> partial, sums;
    Pinned<double> host;
    Sweeps(int64_t restart, int64_t n_velocity, int64_t rows)
        : slots(std::max<int64_t>({restart + 2, START_SUMS, n_velocity})),
          partial(device<double>(std::max<int64_t>(SWEEP_BLOCKS, rows) * slots)),
          sums(device<double>(slots)), host(pinned<double>(slots)) {}
};

// One Gram-Schmidt step: h[i] = U_i . w for i < count and h[count] = w . w, U_i = vectors + i n,
// then w -= sum_i squares_i h_i U_i (the coefficients rounded to T) on the device, so that the host
// waits once; returns |w| after it.
template <class T>
double orthogonalise(Sweeps& sw, cudaStream_t stream, const T* vectors, int64_t count, int64_t n,
                     const double* squares, T* w, double* h);
// w -= sum_i c_i U_i for i < count (c_i rounded to T); returns |w| (waits for it).
template <class T>
double update(Sweeps& sw, cudaStream_t stream, const T* vectors, int64_t count, int64_t n,
              const double* c, T* w);
// Vectors of n reals the dot products of `orthogonalise` read: count basis vectors and w.
inline int64_t dots_moved(int64_t count) { return count + 1; }
// Vectors of n reals an `update` sweep moves: count basis vectors read, w read and written.
inline int64_t update_moved(int64_t count) { return count + 2; }
// The start of order `order` of the class whose initial is `initial` (device, null: 0) into
// starts.start (device), summed in float64.
template <class T>
void form_start(cudaStream_t stream, const ClassStarts<T>& starts, const double* initial,
                int32_t order);
// starts.differences advanced by the solution of the class started at `order`, their squared norms
// in sums [START_SUMS] (host); waits for them.
template <class T>
void advance_start(Sweeps& sw, cudaStream_t stream, const ClassStarts<T>& starts,
                   const double* solution, int32_t order, double* sums);
// Sums sw.partial[block][0..count) over `rows` blocks into sw.host (waits for them).
void reduce(Sweeps& sw, cudaStream_t stream, int64_t rows, int64_t count);

#endif // ALKALICHI_CUDA_SWEEPS_H
