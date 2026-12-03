#ifndef ALKALICHI_CUDA_H
#define ALKALICHI_CUDA_H

#include <stdint.h>

#include "alkalichi/backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// clang-format off
/* The CUDA library _alkalichi_cuda (native/cuda, built when CMake's ALKALICHI_CUDA is ON) exports
   ak_slab_create, ak_slab_destroy, ak_slab_prepare, ak_slab_interpolation, ak_slab_apply and ak_slab_solve with the
   semantics of backend.h, run on the current CUDA device in float64 (or float32, below), and the functions below. Its
   slab ids are its own: a CPU library id is unknown to it and vice versa.
   Differences from the CPU library:
   - ctx->memory must be AK_DEVICE (else AK_E_DEVICE): y, out, initial and deviation are device
     pointers (ak_cuda_alloc); the intensity (of ak_slab_prepare and ak_slab_problem) and chi may
     be host or device memory (unified addressing tells which); every other array, the report
     included, is host memory.
   - ctx->stream is a cudaStream_t, NULL for the legacy default stream; every call returns once its
     work on that stream is complete. ctx->n_threads: host threads of the node inverses (prepare).
   - The multiplier must be even, m(-k) = m(k), as the rfft2 of a real even kernel: the
     transforms are complex, two real components per field.
   - stage_ms are GPU ms between CUDA events; ak_slab_solve's sweeps stage includes the host's
     Givens rotations between them. sweep_bytes counts the basis kept unnormalised (no scaling
     sweep).
   - The Krylov basis is allocated on the device for the call (cudaMalloc).
   - ak_slab_solve also takes ctx->precision AK_F32 and AK_MIXED (every other call AK_F64 only): the GMRES runs in
     float32 (vectors, operator, C2C transforms; dots summed in float32 per thread over at most n / 163840 terms, in
     float64 beyond; Givens rotations and back substitution in float64 on the host), then delta = M y in float64.
     AK_F32 reports the float32 GMRES's residual. AK_MIXED certifies each class with one float64 true residual of
     delta; while it misses the tolerance, a cold float32 GMRES of A M y_c = r to the same absolute tolerance adds
     M y_c to delta, at most 3 times; a class still above it returns AK_E_CONVERGE (deviation, chi and report filled).
     The float64 residuals are timed as setup and are not operator calls.
   Errors as backend.h, and AK_E_DEVICE for a CUDA runtime error (no device, a failed launch),
   AK_E_PLAN for a cuFFT failure, AK_E_MEMORY when device memory cannot be had. */
int32_t ak_cuda_abi_version(void);  /* AK_ABI_VERSION of the loaded library */
int32_t ak_cuda_device_count(void); /* CUDA devices; 0 without a device or driver */
ak_status ak_cuda_alloc(int64_t bytes, void **out); /* device memory; *out = NULL for 0 bytes */
ak_status ak_cuda_free(void *p);                    /* NULL is a no-op */
ak_status ak_cuda_copy(void *dst, const void *src, int64_t bytes, int32_t to_device); /* blocking; to_device 1: host to device, 0: device to host */
/* ak_combine of backend.h on device arrays: out = sum_k coefficients[k] arrays[k] over n doubles, on the legacy default
   stream, blocking; out may be one of the arrays. AK_E_ARG for a null pointer, count outside [1, AK_COMBINE_MAX_TERMS]
   or n < 0. */
ak_status ak_cuda_combine(double *out, const double *const *arrays /*[count] device*/,
                          const double *coefficients /*[count] host*/, int32_t count, int64_t n);
// clang-format on

#ifdef __cplusplus
}
#endif

#endif /* ALKALICHI_CUDA_H */
