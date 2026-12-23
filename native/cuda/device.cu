// CUDA plumbing of _alkalichi_cuda (device.h) and the memory functions of alkalichi/cuda.h.
#include "device.h"

#include <utility>

#include "alkalichi/cuda.h"
#include "export.h"
#include "slab_tables.h"
#include "sweeps.h"

ak_status status_of(cudaError_t result) {
    if (result == cudaSuccess) {
        return AK_OK;
    } else {
        // a handled failure must not stay pending: the next check_launch would report it again
        (void)cudaGetLastError();
        return result == cudaErrorMemoryAllocation ? AK_E_MEMORY : AK_E_DEVICE;
    }
}

void check(cudaError_t result) {
    const ak_status status = status_of(result);
    if (status != AK_OK) {
        throw Failure{status};
    }
}

void check(cufftResult result) {
    if (result == CUFFT_ALLOC_FAILED) {
        throw Failure{AK_E_MEMORY};
    } else if (result != CUFFT_SUCCESS) {
        throw Failure{AK_E_PLAN};
    }
}

void check_launch() { check(cudaGetLastError()); }

unsigned blocks(int64_t count) {
    return static_cast<unsigned>(count > 0 ? (count + THREADS - 1) / THREADS : 1);
}

void DeviceFree::operator()(void* p) const { cudaFree(p); }

void* device_bytes(int64_t bytes) {
    void* p = nullptr;
    check(cudaMalloc(&p, static_cast<std::size_t>(bytes)));
    return p;
}

void PinnedFree::operator()(void* p) const { cudaFreeHost(p); }

void* pinned_bytes(int64_t bytes) {
    void* p = nullptr;
    check(cudaMallocHost(&p, static_cast<std::size_t>(bytes)));
    return p;
}

StageClock::~StageClock() {
    for (cudaEvent_t e : events_) {
        cudaEventDestroy(e);
    }
}

void StageClock::mark(int stage) {
    if (used_ == events_.size()) {
        cudaEvent_t e = nullptr;
        check(cudaEventCreate(&e));
        events_.push_back(e);
        stages_.push_back(stage);
    } else {
        stages_[used_] = stage;
    }
    check(cudaEventRecord(events_[used_], stream_));
    ++used_;
}

void StageClock::add_to(double* stage_ms) {
    if (used_ == 0) {
        return;
    }
    check(cudaEventSynchronize(events_[used_ - 1]));
    for (std::size_t i = 1; i < used_; ++i) {
        float ms = 0.0F;
        check(cudaEventElapsedTime(&ms, events_[i - 1], events_[i]));
        stage_ms[stages_[i - 1]] += ms;
    }
    std::swap(events_[0], events_[used_ - 1]);
    stages_[0] = stages_[used_ - 1];
    used_ = 1;
}

namespace {

// out = the sum of the COUNT terms, over n entries.
template <int COUNT> __global__ void combine_kernel(Terms terms, int64_t n, double* out) {
    const int64_t stride = int64_t{gridDim.x} * blockDim.x;
    for (int64_t e = int64_t{blockIdx.x} * blockDim.x + threadIdx.x; e < n; e += stride) {
        double sum = 0.0;
        for (int k = 0; k < COUNT; ++k) {
            sum += terms.coefficients[k] * terms.arrays[k][e];
        }
        out[e] = sum;
    }
}

// combine_kernel<terms.count>, terms.count in [COUNT, AK_COMBINE_MAX_TERMS].
template <int COUNT> void launch_combine(const Terms& terms, int64_t n, double* out) {
    if constexpr (COUNT < AK_COMBINE_MAX_TERMS) {
        if (terms.count != COUNT) {
            launch_combine<COUNT + 1>(terms, n, out);
            return;
        }
    }
    combine_kernel<COUNT><<<SWEEP_BLOCKS, THREADS>>>(terms, n, out);
}

// The terms of a combine call; throws Failure{AK_E_ARG} for a null array.
Terms combine_terms(const double* const* arrays, const double* coefficients, int32_t count) {
    Terms terms{};
    terms.count = count;
    for (int32_t k = 0; k < count; ++k) {
        if (arrays[k] == nullptr) {
            throw Failure{AK_E_ARG};
        } else {
            terms.arrays[k] = arrays[k];
            terms.coefficients[k] = coefficients[k];
        }
    }
    return terms;
}

} // namespace

extern "C" AK_EXPORT int32_t ak_cuda_abi_version() { return AK_ABI_VERSION; }

extern "C" AK_EXPORT int32_t ak_cuda_device_count() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
}

extern "C" AK_EXPORT ak_status ak_cuda_alloc(int64_t bytes, void** out) {
    if (out == nullptr || bytes < 0) {
        return AK_E_ARG;
    }
    *out = nullptr;
    if (bytes == 0) {
        return AK_OK;
    }
    return status_of(cudaMalloc(out, static_cast<std::size_t>(bytes)));
}

extern "C" AK_EXPORT ak_status ak_cuda_free(void* p) { return status_of(cudaFree(p)); }

extern "C" AK_EXPORT ak_status ak_cuda_copy(void* dst, const void* src, int64_t bytes,
                                            int32_t to_device) {
    if (dst == nullptr || src == nullptr || bytes < 0) {
        return AK_E_ARG;
    }
    const cudaMemcpyKind kind = to_device != 0 ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
    return status_of(cudaMemcpy(dst, src, static_cast<std::size_t>(bytes), kind));
}

extern "C" AK_EXPORT ak_status ak_cuda_copy_runs(double* dst, const double* src, int64_t runs,
                                                 int64_t spacing, int64_t length) {
    if (dst == nullptr || src == nullptr || runs < 0 || length < 0 || length > spacing) {
        return AK_E_ARG;
    }
    const std::size_t width = static_cast<std::size_t>(length) * sizeof(double);
    const std::size_t pitch = static_cast<std::size_t>(spacing) * sizeof(double);
    return status_of(cudaMemcpy2D(dst, width, src, pitch, width, static_cast<std::size_t>(runs),
                                  cudaMemcpyDeviceToHost));
}

extern "C" AK_EXPORT ak_status ak_cuda_combine(double* out, const double* const* arrays,
                                               const double* coefficients, int32_t count,
                                               int64_t n) {
    if (out == nullptr || arrays == nullptr || coefficients == nullptr || count < 1 ||
        count > AK_COMBINE_MAX_TERMS || n < 0) {
        return AK_E_ARG;
    }
    try {
        const Terms terms = combine_terms(arrays, coefficients, count);
        launch_combine<1>(terms, n, out);
        check_launch();
        check(cudaStreamSynchronize(nullptr));
        return AK_OK;
    } catch (const Failure& failure) {
        return failure.status;
    }
}
