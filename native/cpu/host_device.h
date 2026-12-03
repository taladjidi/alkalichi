#ifndef ALKALICHI_CPU_HOST_DEVICE_H
#define ALKALICHI_CPU_HOST_DEVICE_H

// Marks the small kernels that both libraries compile: host functions in _alkalichi_cpu, host and
// device functions in _alkalichi_cuda (nvcc defines __CUDACC__).
#ifdef __CUDACC__
#define AK_HOST_DEVICE __host__ __device__
#else
#define AK_HOST_DEVICE
#endif

#endif // ALKALICHI_CPU_HOST_DEVICE_H
