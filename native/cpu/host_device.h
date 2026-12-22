#ifndef ALKALICHI_CPU_HOST_DEVICE_H
#define ALKALICHI_CPU_HOST_DEVICE_H

// Marks the small kernels that both libraries compile: host functions in _alkalichi_cpu, host and
// device functions in _alkalichi_cuda (nvcc defines __CUDACC__). AK_INLINE marks those that must be
// inlined, AK_UNROLL a loop of constant count to unroll whole, AK_TARGET the instruction set of the
// AK_INLINE functions on a CPU: columns_avx2.cpp defines it before any include.
#ifndef AK_TARGET
#define AK_TARGET
#endif
#ifdef __CUDACC__
#define AK_HOST_DEVICE __host__ __device__
#define AK_INLINE __host__ __device__ __forceinline__
#define AK_UNROLL _Pragma("unroll")
#else
#define AK_HOST_DEVICE
#define AK_INLINE inline __attribute__((always_inline)) AK_TARGET
#ifdef __clang__
#define AK_UNROLL _Pragma("clang loop unroll(full)")
#else
#define AK_UNROLL _Pragma("GCC unroll 16")
#endif
#endif

#endif // ALKALICHI_CPU_HOST_DEVICE_H
