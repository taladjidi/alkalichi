#ifndef ALKALICHI_CUDA_H
#define ALKALICHI_CUDA_H

#include <stdint.h>

#include "alkalichi/backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// clang-format off
/* The CUDA library _alkalichi_cuda (native/cuda, built when CMake's ALKALICHI_CUDA is ON) exports
   ak_slab_create, ak_slab_destroy, ak_slab_set_tables, ak_slab_solve and ak_slab_fine_chi with the semantics of backend.h, run on the current CUDA device in float64 (or float32, below), and the functions below. Its
   slab ids are its own: a CPU library id is unknown to it and vice versa.
   Differences from the CPU library:
   - ctx->memory must be AK_DEVICE (else AK_E_DEVICE): initial and deviation are device
     pointers (ak_cuda_alloc); the intensity (of ak_slab_problem and ak_slab_fine), ak_slab_solve's
     readout and trace tables, and chi may be host or device memory (unified addressing tells which;
     a host table is uploaded on every call); every other array, the report and the fine runs
     included, is host memory.
   - ak_slab_fine_chi reads the fine rows in bands (native/cuda/fine.cu) and ignores ctx->n_threads. It also
     takes ctx->precision AK_F32 and AK_MIXED (both alike): the interpolation and the readout in float32, chi as
     chi_ref(0) plus its change in float32 from node tables formed in float64 and rounded once (as the Metal
     library's, metal.h), within 1e-6 of max |chi - chi_zero| of the CPU library's (tests/test_slab_fine.py).
   - ctx->stream is a cudaStream_t, NULL for the legacy default stream; every call returns once its
     work on that stream is complete. ctx->n_threads: host threads of the node inverses (prepare).
   - With two intensity axes (not AK_DEFECT_WEIGHTS) M is, as the CPU library's ak_slab_solve, the pixel's own inverse
     of its interpolated S in the table cells whose interpolated node inverses are poor (poor_cell, native/cpu/slab_pixel.h).
     The device tests the cells and forms these inverses, in float64, rounded once for the float32 solve: 12 g^2 bytes per
     such pixel, of one class at a time on a plane slab and of every class on a radial one, freed before the readout.
   - The multiplier must be even, m(-k) = m(k), as the rfft2 of a real even kernel: the
     transforms are complex, two real components per field.
   - stage_ms are GPU ms between CUDA events; ak_slab_solve's sweeps stage includes the host's
     Givens rotations between them. sweep_bytes counts the basis kept unnormalised (no scaling
     sweep).
   - The Krylov basis is allocated on the device for the call (cudaMalloc).
   - ak_slab_solve also takes ctx->precision AK_F32 and AK_MIXED (every other call but ak_slab_fine_chi AK_F64 only): the GMRES runs in
     float32 (vectors, operator, transforms; dots summed in float32 per thread over at most n / 163840 terms, in
     float64 beyond; Givens rotations and back substitution in float64 on the host), then delta = M y in float64.
     AK_F32 reports the float32 GMRES's residual; as AK_F64, both interpolate a drive table (S_k - S0) p_th formed in
     float64 (drive_table in native/cpu/slab_tables.h), narrowed to float32. AK_MIXED aims its GMRES 2e-6 (DEVICE_MARGIN) below the tolerance and
     accepts a class when its last float32 residual (formed or by the operator) plus 2e-6 meets the tolerance,
     reporting that sum: accepted on a measured, not rigorous, margin (DEVICE_MARGIN, native/cpu/gmres_control.h;
     benchmarks/profiles/2026-12-05-chi-maps.md, "Device margin at g = 10"). The float64 drive (certificate, AK_F64)
     is still formed from S and S0 and cancels below about 1e-5 of the first table node. Any other class gets
     one float64 true residual r of delta and, while it misses the tolerance (at most 3 times), a cold float32 GMRES
     of A M e = r / |r|, delta += |r| M e, accepted when (its residual + 2e-6 max(1, |M e|)) |r| over the reference
     meets the tolerance (correction_bound, native/cpu/gmres_control.h), else judged by the float64 residual of the
     corrected delta. Where the device accepts
     (no ak_cuda_options.certify) and the margin would aim the GMRES below 1e-6, as at a tolerance under
     3e-6, there is no float32 drive solve: the class's start, formed in
     float64 (0 for a cold class), gets the float64 residual and at most 4 corrections. A class still above the
     tolerance returns AK_E_CONVERGE (deviation, chi and report filled). The float64 residuals are timed as setup and
     are not operator calls; report->checked_classes counts the classes that had one.
   - A slab with a convolution (a radial grid) solves every class at once (native/cuda/radial.h, as the Metal
     library's radial solve): restarted GMRES preconditioned by the coarse block's direct inverse (ak_slab_medium
     block, g p <= 2048, else AK_E_SHAPE; leaf a multiple of 64, else AK_E_SHAPE; restart <= 32, else AK_E_SHAPE),
     in float32 (float64 under AK_F64); every class's residual is formed in float64 (the HODLR product on the
     device) and corrected by a cold GMRES of A M y_c = r while it misses the tolerance, at most 3 times; no margin:
     report->residual is the float64 residual of the deviation returned, checked_classes the float64 residuals
     formed, and a class still above the tolerance returns AK_E_CONVERGE. ak_slab_fine_chi of such a slab is
     AK_E_SHAPE.
   Errors as backend.h, and AK_E_DEVICE for a CUDA runtime error (no device, a failed launch),
   AK_E_PLAN for a cuFFT failure, AK_E_LAPACK for a singular coarse block (cuBLAS), AK_E_MEMORY when device memory
   cannot be had. */
int32_t ak_cuda_abi_version(void);  /* AK_ABI_VERSION of the loaded library */
int32_t ak_cuda_device_count(void); /* CUDA devices; 0 without a device or driver */
ak_status ak_cuda_alloc(int64_t bytes, void **out); /* device memory; *out = NULL for 0 bytes */
ak_status ak_cuda_free(void *p);                    /* NULL is a no-op */
ak_status ak_cuda_copy(void *dst, const void *src, int64_t bytes, int32_t to_device); /* blocking; to_device 1: host to device, 0: device to host */
/* dst[r][e] = src[r spacing + e], r < runs, e < length, device to host, blocking; AK_E_ARG for a null pointer, runs < 0
   or not 0 <= length <= spacing. */
ak_status ak_cuda_copy_runs(double *dst, const double *src, int64_t runs, int64_t spacing, int64_t length);
/* ak_combine of backend.h on device arrays: out = sum_k coefficients[k] arrays[k] over n doubles, on the legacy default
   stream, blocking; out may be one of the arrays. AK_E_ARG for a null pointer, count outside [1, AK_COMBINE_MAX_TERMS]
   or n < 0. */
ak_status ak_cuda_combine(double *out, const double *const *arrays /*[count] device*/,
                          const double *coefficients /*[count] host*/, int32_t count, int64_t n);
/* Process-wide settings of ak_slab_solve, read when a solve starts: certify 1 forms every AK_MIXED class's residual in
   float64 (the rigorous certificate, no device acceptance), 0 (the default) accepts classes on the margin above. */
typedef struct {
  int32_t certify; /* 0 or 1 */
} ak_cuda_options;
ak_status ak_cuda_configure(const ak_cuda_options *options); /* AK_E_ARG for NULL, AK_E_SHAPE for certify not 0 or 1 */
/* coarse[x][y] = fine[factor_x x][factor_y y], fine [factor_x window_x][factor_y window_y] and coarse
   [window_x][window_y] device arrays: the window pixels of a fine intensity (ak_slab_fine), on ctx->stream, blocking.
   ctx->memory AK_DEVICE (else AK_E_DEVICE) and ctx->precision AK_F64 (else AK_E_SHAPE); AK_E_ARG for a null pointer, a window size < 0 or a factor < 1, AK_E_ALIGN off 8 bytes. */
ak_status ak_cuda_restrict(const ak_context *ctx, const double *fine, int64_t window_x, int64_t window_y,
                           int32_t factor_x, int32_t factor_y, double *coarse);
// clang-format on

#ifdef __cplusplus
}
#endif

#endif /* ALKALICHI_CUDA_H */
