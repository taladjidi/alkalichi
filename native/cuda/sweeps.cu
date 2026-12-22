// Vector sweeps of the CUDA GMRES (sweeps.h). The kernels are templated on the number of basis
// vectors: a run-time count loop ran the dots at 69 GB/s, the templated kernel at 210 GB/s, the
// RTX 3050's DRAM bandwidth (prototype kernels timed on the box, 2026-12-02).
#include "sweeps.h"

#include <algorithm>
#include <cmath>

namespace {

// The coefficients of one update kernel, passed by value.
struct Coefficients {
    double c[SWEEP_MAX];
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

// w -= sum_i c_i U_i for i < COUNT, or c_i dots_i U_i with dots; partial[block][0] = sum over the
// block of w . w. Each thread sums in T, the block in float64.
template <int COUNT, class T>
__global__ void update_kernel(const T* vectors, int64_t n, Coefficients coefficients,
                              const double* dots, T* w, double* partial, int64_t slots) {
    T c[COUNT + 1];
    for (int i = 0; i < COUNT; ++i) {
        c[i] = static_cast<T>(coefficients.c[i] * (dots != nullptr ? dots[i] : 1.0));
    }
    T term = 0;
    const int64_t stride = int64_t{gridDim.x} * blockDim.x;
    for (int64_t e = int64_t{blockIdx.x} * blockDim.x + threadIdx.x; e < n; e += stride) {
        T we = w[e];
        for (int i = 0; i < COUNT; ++i) {
            we -= c[i] * vectors[i * n + e];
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

// start = the start of order ORDER from initial (null: 0), summed in float64.
template <int ORDER, class T>
__global__ void form_start_kernel(ClassStarts<T> starts, const double* initial) {
    const ClassStarts<double> wide{nullptr, starts.differences, starts.n, starts.top};
    const int64_t stride = int64_t{gridDim.x} * blockDim.x;
    for (int64_t e = int64_t{blockIdx.x} * blockDim.x + threadIdx.x; e < starts.n; e += stride) {
        const double value = initial != nullptr ? initial[e] : 0.0;
        starts.start[e] = static_cast<T>(start_entry(wide, e, value, ORDER));
    }
}

// The TOP differences advanced by the solution of the class started at ORDER; partial[block][j] =
// sum over the block of |nabla^j E|^2.
template <int TOP, int ORDER, class T>
__global__ void advance_start_kernel(ClassStarts<T> starts, const double* solution, double* partial,
                                     int64_t slots) {
    starts.top = TOP; // a constant: the loops unroll and the sums stay in registers
    double sums[START_SUMS] = {};
    const int64_t stride = int64_t{gridDim.x} * blockDim.x;
    for (int64_t e = int64_t{blockIdx.x} * blockDim.x + threadIdx.x; e < starts.n; e += stride) {
        advance_entry(starts, e, solution[e], ORDER, sums);
    }
    block_sums(sums);
    if (threadIdx.x == 0) {
        for (int j = 0; j < START_SUMS; ++j) {
            partial[int64_t{blockIdx.x} * slots + j] = sums[j];
        }
    }
}

// sums[slot] and host[slot] = sum of partial[block][slot] over `rows` blocks, one block per slot.
__global__ void reduce_kernel(const double* partial, int64_t rows, int64_t slots, double* sums,
                              double* host) {
    double total[1] = {0.0};
    for (int64_t b = threadIdx.x; b < rows; b += blockDim.x) {
        total[0] += partial[b * slots + blockIdx.x];
    }
    block_sums(total);
    if (threadIdx.x == 0) {
        sums[blockIdx.x] = total[0];
        host[blockIdx.x] = total[0];
    }
}

// Sums sw.partial[block][0..count) over `rows` blocks into sw.sums and sw.host[at..].
void launch_reduce(Sweeps& sw, cudaStream_t stream, int64_t rows, int64_t count, int64_t at) {
    reduce_kernel<<<static_cast<unsigned>(count), THREADS, 0, stream>>>(
        sw.partial.get(), rows, sw.slots, sw.sums.get(), sw.host.get() + at);
    check_launch();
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
                   const Coefficients& c, const double* dots, T* w, Sweeps& sw) {
    if constexpr (COUNT < SWEEP_MAX) {
        if (count != COUNT) {
            launch_update<COUNT + 1>(count, stream, vectors, n, c, dots, w, sw);
            return;
        }
    }
    update_kernel<COUNT, T>
        <<<SWEEP_BLOCKS, THREADS, 0, stream>>>(vectors, n, c, dots, w, sw.partial.get(), sw.slots);
}

// w -= sum_i c_i U_i for i < count, or c_i dots_i U_i with dots; the last chunk leaves |w|^2 in
// the partials.
template <class T>
void subtract(Sweeps& sw, cudaStream_t stream, const T* vectors, int64_t count, int64_t n,
              const double* c, const double* dots, T* w) {
    int64_t first = 0;
    do {
        const int chunk = static_cast<int>(std::min<int64_t>(count - first, SWEEP_MAX));
        Coefficients coefficients{};
        std::copy(c + first, c + first + chunk, coefficients.c);
        launch_update<0, T>(chunk, stream, vectors + first * n, n, coefficients,
                            dots != nullptr ? dots + first : nullptr, w, sw);
        check_launch();
        first += chunk;
    } while (first < count);
}

// form_start_kernel<order>, order in [ORDER, START_ORDER].
template <int ORDER, class T>
void launch_form(int32_t order, cudaStream_t stream, const ClassStarts<T>& starts,
                 const double* initial) {
    if constexpr (ORDER < START_ORDER) {
        if (order != ORDER) {
            launch_form<ORDER + 1>(order, stream, starts, initial);
            return;
        }
    }
    form_start_kernel<ORDER, T><<<SWEEP_BLOCKS, THREADS, 0, stream>>>(starts, initial);
}

// advance_start_kernel<TOP, order>, order in [ORDER, TOP].
template <int TOP, int ORDER, class T>
void launch_advance(int32_t order, cudaStream_t stream, const ClassStarts<T>& starts,
                    const double* solution, Sweeps& sw) {
    if constexpr (ORDER < TOP) {
        if (order != ORDER) {
            launch_advance<TOP, ORDER + 1>(order, stream, starts, solution, sw);
            return;
        }
    }
    advance_start_kernel<TOP, ORDER, T>
        <<<SWEEP_BLOCKS, THREADS, 0, stream>>>(starts, solution, sw.partial.get(), sw.slots);
}

} // namespace

void reduce(Sweeps& sw, cudaStream_t stream, int64_t rows, int64_t count) {
    launch_reduce(sw, stream, rows, count, 0);
    check(cudaStreamSynchronize(stream));
}

template <class T>
void form_start(cudaStream_t stream, const ClassStarts<T>& starts, const double* initial,
                int32_t order) {
    launch_form<0>(order, stream, starts, initial);
    check_launch();
}

template <class T>
void advance_start(Sweeps& sw, cudaStream_t stream, const ClassStarts<T>& starts,
                   const double* solution, int32_t order, double* sums) {
    if (starts.top == START_ORDER) {
        launch_advance<START_ORDER, 0>(order, stream, starts, solution, sw);
    } else { // start_cap
        launch_advance<TWO_BEAM_START_ORDER, 0>(order, stream, starts, solution, sw);
    }
    check_launch();
    reduce(sw, stream, SWEEP_BLOCKS, START_SUMS);
    std::copy(sw.host.get(), sw.host.get() + START_SUMS, sums);
}

template <class T>
double orthogonalise(Sweeps& sw, cudaStream_t stream, const T* vectors, int64_t count, int64_t n,
                     const double* squares, T* w, double* h) {
    int64_t first = 0;
    do {
        const int chunk = static_cast<int>(std::min<int64_t>(count - first, SWEEP_MAX));
        launch_dots<0, T>(chunk, stream, vectors + first * n, n, w, sw, first, count);
        check_launch();
        first += chunk;
    } while (first < count);
    launch_reduce(sw, stream, SWEEP_BLOCKS, count + 1, 0);
    subtract(sw, stream, vectors, count, n, squares, sw.sums.get(), w);
    launch_reduce(sw, stream, SWEEP_BLOCKS, 1, count + 1);
    check(cudaStreamSynchronize(stream));
    std::copy(sw.host.get(), sw.host.get() + count + 1, h);
    return std::sqrt(sw.host[count + 1]);
}

template <class T>
double update(Sweeps& sw, cudaStream_t stream, const T* vectors, int64_t count, int64_t n,
              const double* c, T* w) {
    subtract(sw, stream, vectors, count, n, c, nullptr, w);
    reduce(sw, stream, SWEEP_BLOCKS, 1);
    return std::sqrt(sw.host[0]);
}

// The instances solve.cu uses.
template void form_start<double>(cudaStream_t, const ClassStarts<double>&, const double*, int32_t);
template void form_start<float>(cudaStream_t, const ClassStarts<float>&, const double*, int32_t);
template void advance_start<double>(Sweeps&, cudaStream_t, const ClassStarts<double>&,
                                    const double*, int32_t, double*);
template void advance_start<float>(Sweeps&, cudaStream_t, const ClassStarts<float>&, const double*,
                                   int32_t, double*);
template double orthogonalise<double>(Sweeps&, cudaStream_t, const double*, int64_t, int64_t,
                                      const double*, double*, double*);
template double orthogonalise<float>(Sweeps&, cudaStream_t, const float*, int64_t, int64_t,
                                     const double*, float*, double*);
template double update<double>(Sweeps&, cudaStream_t, const double*, int64_t, int64_t,
                               const double*, double*);
template double update<float>(Sweeps&, cudaStream_t, const float*, int64_t, int64_t, const double*,
                              float*);
