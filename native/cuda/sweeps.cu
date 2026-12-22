// Vector sweeps of the CUDA GMRES (sweeps.h). The kernels are templated on the number of basis
// vectors: a run-time count loop ran the dots at 69 GB/s, the templated kernel at 210 GB/s, the
// RTX 3050's DRAM bandwidth (prototype kernels timed on the box, 2026-12-02).
#include "sweeps.h"

#include <algorithm>
#include <cmath>

namespace {

// The coefficients of one update kernel in T, passed by value.
template <class T> struct Coefficients {
    T c[SWEEP_MAX];
};

// partial[block][first + i] = sum over the block of U_i . w for i < COUNT, U_i = vectors + i n;
// partial[block][norm_slot] = w . w. Each thread sums in T, the block in float64.
template <int COUNT, class T>
__global__ void dots_kernel(const T* vectors, int64_t n, const T* w, double* partial, int64_t slots,
                            int64_t first, int64_t norm_slot) {
    T terms[COUNT + 1] = {};
    const int64_t stride = int64_t{gridDim.x} * blockDim.x;
    for (int64_t e = int64_t{blockIdx.x} * blockDim.x + threadIdx.x; e < n; e += stride) {
        const T we = w[e];
        for (int i = 0; i < COUNT; ++i) {
            terms[i] += vectors[i * n + e] * we;
        }
        terms[COUNT] += we * we;
    }
    double sums[COUNT + 1];
    for (int i = 0; i <= COUNT; ++i) {
        sums[i] = terms[i];
    }
    block_sums(sums);
    if (threadIdx.x == 0) {
        double* out = partial + int64_t{blockIdx.x} * slots;
        for (int i = 0; i < COUNT; ++i) {
            out[first + i] = sums[i];
        }
        out[norm_slot] = sums[COUNT];
    }
}

// w -= sum_i c_i U_i for i < COUNT; partial[block][0] = sum over the block of w . w. Each thread
// sums in T, the block in float64.
template <int COUNT, class T>
__global__ void update_kernel(const T* vectors, int64_t n, Coefficients<T> c, T* w, double* partial,
                              int64_t slots) {
    T term = 0;
    const int64_t stride = int64_t{gridDim.x} * blockDim.x;
    for (int64_t e = int64_t{blockIdx.x} * blockDim.x + threadIdx.x; e < n; e += stride) {
        T we = w[e];
        for (int i = 0; i < COUNT; ++i) {
            we -= c.c[i] * vectors[i * n + e];
        }
        w[e] = we;
        term += we * we;
    }
    double sums[1] = {term};
    block_sums(sums);
    if (threadIdx.x == 0) {
        partial[int64_t{blockIdx.x} * slots] = sums[0];
    }
}

// start = the start of order `order` from initial (null: 0).
__global__ void form_start_kernel(ClassStarts starts, const double* initial, int32_t order) {
    const int64_t stride = int64_t{gridDim.x} * blockDim.x;
    for (int64_t e = int64_t{blockIdx.x} * blockDim.x + threadIdx.x; e < starts.n; e += stride) {
        starts.start[e] = start_entry(starts, e, initial != nullptr ? initial[e] : 0.0, order);
    }
}

// The differences advanced by solution; partial[block][j] = sum over the block of |nabla^j E|^2.
__global__ void advance_start_kernel(ClassStarts starts, const double* solution, int32_t order,
                                     double* partial, int64_t slots) {
    double sums[START_SUMS] = {};
    const int64_t stride = int64_t{gridDim.x} * blockDim.x;
    for (int64_t e = int64_t{blockIdx.x} * blockDim.x + threadIdx.x; e < starts.n; e += stride) {
        advance_entry(starts, e, solution[e], order, sums);
    }
    block_sums(sums);
    if (threadIdx.x == 0) {
        for (int j = 0; j < START_SUMS; ++j) {
            partial[int64_t{blockIdx.x} * slots + j] = sums[j];
        }
    }
}

// sums[slot] = sum of partial[block][slot] over `rows` blocks, one block per slot.
__global__ void reduce_kernel(const double* partial, int64_t rows, int64_t slots, double* sums) {
    double total[1] = {0.0};
    for (int64_t b = threadIdx.x; b < rows; b += blockDim.x) {
        total[0] += partial[b * slots + blockIdx.x];
    }
    block_sums(total);
    if (threadIdx.x == 0) {
        sums[blockIdx.x] = total[0];
    }
}

// dots_kernel<count>, count in [COUNT, SWEEP_MAX].
template <int COUNT, class T>
void launch_dots(int count, cudaStream_t stream, const T* vectors, int64_t n, const T* w,
                 Sweeps& sw, int64_t first, int64_t norm_slot) {
    if constexpr (COUNT < SWEEP_MAX) {
        if (count != COUNT) {
            launch_dots<COUNT + 1>(count, stream, vectors, n, w, sw, first, norm_slot);
            return;
        }
    }
    dots_kernel<COUNT, T><<<SWEEP_BLOCKS, THREADS, 0, stream>>>(vectors, n, w, sw.partial.get(),
                                                                sw.slots, first, norm_slot);
}

// update_kernel<count>, count in [COUNT, SWEEP_MAX].
template <int COUNT, class T>
void launch_update(int count, cudaStream_t stream, const T* vectors, int64_t n,
                   const Coefficients<T>& c, T* w, Sweeps& sw) {
    if constexpr (COUNT < SWEEP_MAX) {
        if (count != COUNT) {
            launch_update<COUNT + 1>(count, stream, vectors, n, c, w, sw);
            return;
        }
    }
    update_kernel<COUNT, T>
        <<<SWEEP_BLOCKS, THREADS, 0, stream>>>(vectors, n, c, w, sw.partial.get(), sw.slots);
}

} // namespace

void reduce(Sweeps& sw, cudaStream_t stream, int64_t rows, int64_t count) {
    reduce_kernel<<<static_cast<unsigned>(count), THREADS, 0, stream>>>(sw.partial.get(), rows,
                                                                        sw.slots, sw.sums.get());
    check_launch();
    check(cudaMemcpyAsync(sw.host.get(), sw.sums.get(), count * sizeof(double),
                          cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
}

void form_start(cudaStream_t stream, const ClassStarts& starts, const double* initial,
                int32_t order) {
    form_start_kernel<<<SWEEP_BLOCKS, THREADS, 0, stream>>>(starts, initial, order);
    check_launch();
}

void advance_start(Sweeps& sw, cudaStream_t stream, const ClassStarts& starts,
                   const double* solution, int32_t order, double* sums) {
    advance_start_kernel<<<SWEEP_BLOCKS, THREADS, 0, stream>>>(starts, solution, order,
                                                               sw.partial.get(), sw.slots);
    check_launch();
    reduce(sw, stream, SWEEP_BLOCKS, START_SUMS);
    std::copy(sw.host.get(), sw.host.get() + START_SUMS, sums);
}

template <class T>
void dots(Sweeps& sw, cudaStream_t stream, const T* vectors, int64_t count, int64_t n, const T* w,
          double* h) {
    int64_t first = 0;
    do { // count = 0 still takes one pass, for w . w
        const int chunk = static_cast<int>(std::min<int64_t>(count - first, SWEEP_MAX));
        launch_dots<0, T>(chunk, stream, vectors + first * n, n, w, sw, first, count);
        check_launch();
        first += chunk;
    } while (first < count);
    reduce(sw, stream, SWEEP_BLOCKS, count + 1);
    std::copy(sw.host.get(), sw.host.get() + count + 1, h);
}

template <class T>
double update(Sweeps& sw, cudaStream_t stream, const T* vectors, int64_t count, int64_t n,
              const double* c, T* w) {
    int64_t first = 0;
    do { // the last chunk leaves |w|^2 in the partials
        const int chunk = static_cast<int>(std::min<int64_t>(count - first, SWEEP_MAX));
        Coefficients<T> coefficients{};
        std::copy(c + first, c + first + chunk, coefficients.c);
        launch_update<0, T>(chunk, stream, vectors + first * n, n, coefficients, w, sw);
        check_launch();
        first += chunk;
    } while (first < count);
    reduce(sw, stream, SWEEP_BLOCKS, 1);
    return std::sqrt(sw.host[0]);
}

// The instances solve.cu uses.
template void dots<double>(Sweeps&, cudaStream_t, const double*, int64_t, int64_t, const double*,
                           double*);
template void dots<float>(Sweeps&, cudaStream_t, const float*, int64_t, int64_t, const float*,
                          double*);
template double update<double>(Sweeps&, cudaStream_t, const double*, int64_t, int64_t,
                               const double*, double*);
template double update<float>(Sweeps&, cudaStream_t, const float*, int64_t, int64_t, const double*,
                              float*);
