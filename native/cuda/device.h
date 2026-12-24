#ifndef ALKALICHI_CUDA_DEVICE_H
#define ALKALICHI_CUDA_DEVICE_H

#include <cuda_runtime.h>
#include <cufft.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "alkalichi/backend.h"

// CUDA plumbing of _alkalichi_cuda: failures as exceptions caught at the C ABI (slab.cu,
// solve.cu), device and pinned buffers, launch sizes.

constexpr int THREADS = 256; // threads per block of every kernel but own_inverses_kernel: 8 warps
constexpr int64_t SHARED_BYTES = 48 * 1024; // shared memory of a block at most (CUDA C++ guide)

// A CUDA or cuFFT failure, thrown by check() and turned into its ak_status at the C ABI.
struct Failure {
    ak_status status;
};

// AK_OK for cudaSuccess, AK_E_MEMORY for cudaErrorMemoryAllocation, AK_E_DEVICE for any other
// error; an error also clears the runtime's pending last error (cudaGetLastError), so that the
// calls after a handled failure start clean.
ak_status status_of(cudaError_t result);
// Throws Failure{status_of(result)} unless it is AK_OK.
void check(cudaError_t result);
// Throws Failure{AK_E_MEMORY} for CUFFT_ALLOC_FAILED, Failure{AK_E_PLAN} for any other error.
void check(cufftResult result);
// check(cudaGetLastError()): a kernel launch failed.
void check_launch();

// Blocks of THREADS covering `count` items, at least 1.
unsigned blocks(int64_t count);

struct DeviceFree {
    void operator()(void* p) const;
};

// Device memory of `count` T, freed with the owner.
template <class T> using Device = std::unique_ptr<T[], DeviceFree>;

void* device_bytes(int64_t bytes);

template <class T> Device<T> device(int64_t count) {
    return Device<T>(static_cast<T*>(device_bytes(count * static_cast<int64_t>(sizeof(T)))));
}

struct PinnedFree {
    void operator()(void* p) const;
};

// Page-locked host memory of `count` T: device-to-host copies that need no staging.
template <class T> using Pinned = std::unique_ptr<T[], PinnedFree>;

void* pinned_bytes(int64_t bytes);

template <class T> Pinned<T> pinned(int64_t count) {
    return Pinned<T>(static_cast<T*>(pinned_bytes(count * static_cast<int64_t>(sizeof(T)))));
}

// count T host or device -> device on `stream` (unified addressing tells which), then waits for
// it: src may be freed on return.
template <class T> void upload(T* dst, const T* src, int64_t count, cudaStream_t stream) {
    check(cudaMemcpyAsync(dst, src, count * sizeof(T), cudaMemcpyDefault, stream));
    check(cudaStreamSynchronize(stream));
}

// A device copy of `count` T in host or device memory.
template <class T> Device<T> device_copy(const T* src, int64_t count, cudaStream_t stream) {
    Device<T> d = device<T>(count);
    upload(d.get(), src, count, stream);
    return d;
}

// GPU ms of consecutive stages on one stream: mark(stage) records an event that ends the previous
// stage and starts `stage`; add_to waits for the last mark, adds every closed interval to its
// stage and keeps the last mark open. Time between marks spent on the host (a synchronisation,
// the Givens rotations) goes to the stage marked before it.
class StageClock {
  public:
    explicit StageClock(cudaStream_t stream) : stream_(stream) {}
    ~StageClock();
    StageClock(const StageClock&) = delete;
    StageClock& operator=(const StageClock&) = delete;
    void mark(int stage);
    void add_to(double* stage_ms);

  private:
    cudaStream_t stream_;
    std::vector<cudaEvent_t> events_; // reused; the first `used_` are recorded
    std::vector<int> stages_;         // stage started by each recorded event
    std::size_t used_ = 0;
};

#endif // ALKALICHI_CUDA_DEVICE_H
