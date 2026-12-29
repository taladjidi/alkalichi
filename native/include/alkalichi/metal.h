#ifndef ALKALICHI_METAL_H
#define ALKALICHI_METAL_H

#include <stdint.h>

#include "alkalichi/backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// clang-format off
/* The Metal library _alkalichi_metal (native/metal, built on Apple when CMake's ALKALICHI_METAL is ON, the default there)
   exports ak_slab_create, ak_slab_destroy, ak_slab_set_tables, ak_slab_solve and ak_slab_fine_chi with the semantics of backend.h, run on the system's default Metal device in float32 (each class accepted on the
   device by a measured margin or checked in float64 on the CPU), and the functions below. Its slab ids are its own: a CPU library id is unknown to it and vice versa.
   Differences from the CPU library:
   - ctx->memory must be AK_HOST (else AK_E_DEVICE), ctx->precision AK_F64: every array is host float64 memory; the
     device works on float32 copies in shared-storage buffers. ak_slab_solve and ak_slab_fine_chi also take AK_F32:
     the state (initial and deviation) is then host float32 memory behind the double pointers, every other array as
     with AK_F64, chi complex128 (else AK_E_SHAPE). ctx->n_threads: host threads of the node and pixel inverses, the
     conversions, chi and (unless ak_metal_options.check_threads) the float64 check. ctx->stream is ignored.
   - ak_metal_set_cpu must have been called (else AK_E_PLAN from ak_slab_create): each slab keeps one float64 CPU slab
     (the transport slab of the check), made by ak_slab_create from those entry points and destroyed with it.
   - ak_slab_solve: per class, float32 restarted GMRES on the device (the host control of native/cpu/gmres_control.h,
     Givens and the combination of the dots' float32 chunk sums in float64) to the float32 residual tolerance
     reference x max(accept x inner_scale, 1e-6) (the float32 floor), with the CPU's reference
     tau |m (S - S0) p_th| (backend.h ak_slab_solve) formed in float64 on the host and accept = tolerance - 2e-6
     (the device margin), or the tolerance when the margin is off. The preconditioner M interpolates the node inverses
     (1 - tau S_k)^-1; on two intensity axes, in the table cells at whose midpoint |(1 - tau S) M - 1|_F exceeds 0.3,
     it is each pixel's own (1 - tau S)^-1 (native/cpu/slab_tables.h invert_pixels), formed in float64 on the host per
     class, behind the lane's class before it, and read by the device in float32. Device acceptance (the default, while the
     tolerance exceeds 2e-6): a class whose float32 residual r32 (reference units: the one its GMRES ended on,
     formed from its last Krylov basis or by the operator, with no further device application) has r32 + 2e-6 at
     most the tolerance is accepted with residual r32 + 2e-6. The device's drive interpolates (S_k - S0) p_th
     formed in float64 per node, so a weak beam (S ~ S0) does not cancel it in float32. A class is
     accepted on a measured, not rigorous, margin (DEVICE_MARGIN, native/cpu/gmres_control.h;
     benchmarks/profiles/2026-12-05-chi-maps.md, "Device margin at g = 10"); nothing bounds r64 by r32 + 2e-6 outside
     the measured cases (another medium). A class that is not accepted (one without drive,
     reference 0; all of them with ak_metal_options.host_check or, from no start or with AK_F32, a tolerance at or
     below 2e-6) is checked: the CPU computes r = b - A delta in float64 (one application of a
     CPU transport slab, delta the float32 solution, widened with AK_F64, that the call returns) while the device solves the next
     class. A started class with AK_F64, a tolerance at or below 2e-6 and no host_check takes that residual r of its
     start delta0 instead (of delta = 0 when |r| exceeds the reference), while the device solves the class before it,
     and its solve is the correction below. tau is computed in float32 (sums in float64): about 1e-7 relative from the CPU's; it sets the
     preconditioner and the reference, which takes a 1e-5 relative margin off, so |r| / reference bounds the float64
     residual from above. A class whose |r| / reference exceeds the tolerance gets
     up to AK_METAL_REFINEMENTS correction solves A M e = r / |r| (cold, float32, on the lanes, to the tolerance
     max(0.1 tolerance reference / |r| - 2e-6, 1e-6, without the - 2e-6 with AK_F32 or host_check), delta += |r| M e (in
     float64, then rounded to a float32 state). A correction of float32 residual r32 is accepted with AK_F64 and no
     host_check when (r32 + 2e-6 max(1, |M e|)) |r| / reference is at most the tolerance (its float32 rounding is
     relative to |r| max(1, |M e|): correction_bound, native/cpu/gmres_control.h; measured, not rigorous), without
     another float64 application; else, and always with AK_F32 or host_check, it is checked again as stored.
     report->residual is the largest class residual (float64 |r| / reference, r32 + 2e-6 of a class accepted on the
     device, (r32 + 2e-6 max(1, |M e|)) |r| / reference of an accepted correction): with host_check the solve is
     certified in float64 when it is at most the tolerance. A class still above it after AK_METAL_REFINEMENTS is
     returned with AK_OK and its residual (ak_metal_stats.worst_class names it): the caller raises
     (alkalichi.metal.slab_solve does, at any residual above the tolerance, with no slack).
   - A radial slab (ak_slab_medium convolution; native/metal/radial.h) solves every class at once on the device:
     the preconditioner M of a plane slab (the pixel inverses of every class formed on the host before the solve) and
     the CPU library's coarse block (E^-1 formed in float64 by Accelerate's LAPACK, applied in float32), one command
     buffer per restart cycle, the HODLR product as float32 GEMMs over all classes' columns;
     tau, the drive, the reference and the warm start y0 = M^-1 delta0 in float64 on the host. A class stops on the
     device at a float32 residual of 0.75 tolerance reference or when a cycle no longer gains; then every class is
     checked in float64 on the host (the CPU library's HODLR product, the state as stored), and a class above the
     tolerance gets correction solves as a plane class, up to AK_METAL_REFINEMENTS; it reports the float64 residual.
     The other ak_metal_options do not apply; a radial slab returns AK_E_SHAPE with ak_metal_options.host_check 1.
     It needs leaf % 64 == 0, restart <= 32 and g block <= 2048 (else AK_E_SHAPE); no transport slab is made
     (ak_metal_set_cpu is not needed); ak_slab_fine_chi returns AK_E_SHAPE.
   - report->operator_calls counts the float32 device applications; the float64 ones are ak_metal_stats.checks.
     report->stage_ms: [0] GPU time of the class solves, [1] host time of the class solves beyond the GPU (round trips,
     Givens), [2] the float64 residuals (CPU: the checks and the starts'), [3] the time the device waits for them (the
     longest wait of a lane, for a free slot or a start's residual, and for the last check, summed over the passes), [4] setup (dwell time, prepare, the lanes' drive tables, each class's
     reference, its pixel inverses and its start into the device's float32 buffers; summed over the lanes, and
     from a lane's second class on done while the device solves the class before, so it is work, not wall time),
     [5] chi readout (float64, CPU) after the class solves: a plane slab sums each class's share of chi in class order
     on the check's thread once it and every class before it are final (accepted, or checked within the tolerance),
     behind the device, the corrected ones in their pass, so [5] holds only the classes from the first one still above
     the tolerance after the last correction on (none in a solve that converged).
   - ak_slab_fine_chi (native/metal/fine.cpp): the host brings the deviation of the window's stencil rows and
     columns (Wx + 5 by Wy + 5 box pixels, wrapped) and the fine intensity to float32 (a float32 state is copied); the device interpolates along x
     into a tile of fine rows (bands of at most 32 MB) and reads each fine pixel out in float32 (node lookup with float32
     logarithms), as the change of chi from chi_ref(i) = sum_v (r_i . p_th) / (tr_i . p_th) at the pixel's node i, with
     those node tables formed in float64; the host adds chi_ref(0) in float64 into the complex128 chi. Measured
     2.9e-7 to 3.8e-7 of max |chi - chi_zero| from the CPU library's at 5 W and 0.01 W
     (benchmarks/profiles/2026-12-03-metal-solve.md, "Fine readout"), at factor 1 too: not ak_slab_solve's chi bit
     for bit, as the CPU entry's is. The slab keeps the readout's buffers (about
     n_e (Wx + 5)(Wy + 5) 4 bytes, the 32 MB tile and 12 bytes per fine pixel) until it is destroyed.
   - The multiplier must be even, m(-k) = m(k), as the rfft2 of a real even kernel: the box transforms two populations at once, one in the real part and one in the imaginary part.
   Errors as backend.h, and AK_E_DEVICE for no Metal device or a failed command buffer, AK_E_PLAN for a VkFFT or Metal
   compiler failure, AK_E_MEMORY when a buffer cannot be had; a CPU slab call's status is returned as is. */
#define AK_METAL_REFINEMENTS 3 /* correction solves per class at most */
#define AK_METAL_LANES 4       /* classes in flight on the device at most (ak_metal_options.lanes) */
typedef struct {
  ak_status (*create)(const ak_slab_medium *, ak_slab *);
  ak_status (*destroy)(ak_slab);
  ak_status (*prepare)(ak_slab, const ak_context *, double, const double *);
  ak_status (*apply)(ak_slab, const ak_context *, int32_t, const double *, double *, double *);
} ak_metal_cpu; /* the CPU library's ak_slab_create, _destroy, _prepare and _apply */
typedef struct {
  int32_t overlap;       /* 1 (default): check class v while the device solves v + 1; 0: check after each class */
  int32_t check_threads; /* threads of the float64 check; 0 (default): ctx->n_threads */
  double inner_scale;    /* float32 stopping tolerance / tolerance; 1 by default; > 1 forces refinements (tests) */
  int32_t lanes;         /* classes solved at once, each by its own host thread, 1 to AK_METAL_LANES; 0 (default): by the grid, 4 up to g P = 506341, 3 up to 2026471, else 2, or 1 where the classes start from each other (native/metal/solve.cpp GRID_LANES); that start, taken with no initial or a single one (not with a start that is corrected: AK_F64, tolerance <= 2e-6, no host_check), makes the solution depend on the lanes within the tolerance; each lane holds its own vectors and box (device_mb); at most n_velocity; overlap 0 uses 1 */
  int32_t host_check;    /* 1: check every class in float64 (no device acceptance); 0 (default): accept on the device */
} ak_metal_options;
typedef struct {
  int64_t round_trips;  /* command buffers committed and awaited */
  int64_t checks;       /* float64 CPU operator applications: one per class checked, one per start residual (two when the start is dropped) and one per correction not accepted by its margin */
  int64_t refinements;  /* correction solves of classes that failed their check (not those of a start's residual) */
  double gpu_ms;        /* GPU time, all command buffers */
  double check_ms;      /* CPU time of the float64 residuals */
  double exposed_ms;    /* the device waiting for the float64 residuals: stage_ms [3] */
  double convert_ms;    /* state copies to and from the device's float32 buffers (float64 <-> float32 with AK_F64) */
  double wall_ms;       /* the whole ak_slab_solve */
  double device_mb;     /* shared-storage buffers of the slab and the solve, MB (1e6 bytes) */
  int64_t worst_class;  /* velocity class of report->residual (the first of the largest; a NaN ranks above all) */
} ak_metal_stats;
int32_t ak_metal_abi_version(void);  /* AK_ABI_VERSION of the loaded library */
int32_t ak_metal_device_count(void); /* 1 with a Metal device, else 0 */
ak_status ak_metal_set_cpu(const ak_metal_cpu *cpu); /* process-wide; AK_E_ARG for a null table or entry */
ak_status ak_metal_configure(const ak_metal_options *options); /* process-wide; AK_E_ARG null, AK_E_SHAPE inner_scale < 1, check_threads < 0, lanes outside 0 to AK_METAL_LANES or host_check not 0 or 1 */
ak_status ak_metal_slab_stats(ak_slab slab, ak_metal_stats *out); /* of the slab's last solve; AK_E_PLAN unknown slab */
/* ak_slab_solve from the start sum_k coefficients[k] terms[k] (count in [1, AK_COMBINE_MAX_TERMS], each [V][g][P]
   in the state's precision, as initial), each class's start summed in float64 into the device's float32 buffer as the
   class is solved: the march start with no start array and no pass before the solve. The terms are only read;
   deviation may be one of them (a class's start is formed before its deviation is written). Errors as
   ak_slab_solve, and AK_E_ARG for null terms or coefficients, a null term or count out of range. */
ak_status ak_metal_slab_solve_from(ak_slab slab, const ak_context *ctx, const ak_slab_problem *problem,
                                   const double *const *terms /*[count]*/, const double *coefficients /*[count]*/,
                                   int32_t count, double *deviation, double *chi, ak_slab_report *report);
/* Device buffers for ak_slab_solve_device and ak_slab_fine_chi_device (new symbols only: they changed
   no AK_ABI_VERSION). A caller-owned MTL::Buffer of shared storage on the process's Metal device, retained by
   the library until ak_metal_buffer_release; the caller must not use it afterwards. Contents are host
   visible (shared storage), so the copies are host memcpys and the calls block until the solve
   completes, as ak_slab_solve does. */
typedef struct { void *buffer; /* MTL::Buffer* (metal-cpp), not owned */ } ak_metal_buffer;
ak_status ak_metal_buffer_create(int64_t nbytes, ak_metal_buffer *out); /* StorageModeShared, allocated rounded up to 256 bytes; AK_E_ARG for nbytes <= 0 or a null out */
ak_status ak_metal_buffer_release(ak_metal_buffer *buffer); /* releases and clears the handle; AK_E_ARG for a null, empty or unknown handle */
ak_status ak_metal_buffer_copy_from_host(const ak_metal_buffer *buffer, const void *src, int64_t nbytes);
ak_status ak_metal_buffer_copy_to_host(void *dst, const ak_metal_buffer *buffer, int64_t nbytes);
/* ak_metal_buffer_ptr: the contents address of a created buffer, for problem->intensity /
   fine->intensity of the device calls; NULL for an unknown handle. The address stays valid
   until ak_metal_buffer_release. */
void* ak_metal_buffer_ptr(const ak_metal_buffer* buffer);
/* ak_slab_solve_device: as ak_slab_solve, but initial and deviation are ak_metal_buffer contents
   instead of host pointers, chi is a device buffer, and problem->intensity points at a created
   buffer's contents (ak_metal_buffer_ptr). problem and the other table fields (thermal, readout,
   trace) stay host pointers, as does the report. Plane slabs only (AK_E_SHAPE for a radial slab);
   initial NULL is a cold start. The deviation is the state's precision (AK_F32: float, else
   double); intensity is float64, chi complex128 interleaved, in ak_slab_solve's layouts. Errors
   as ak_slab_solve, and AK_E_ARG for an unknown handle or one too small for its array, AK_E_DEVICE
   for a buffer not a shared buffer of the slab's device. */
ak_status ak_slab_solve_device(ak_slab slab, const ak_context *ctx, const ak_slab_problem *problem,
                               const ak_metal_buffer *initial, ak_metal_buffer *deviation,
                               ak_metal_buffer *chi, ak_slab_report *report);
/* ak_slab_fine_chi_device: as ak_slab_fine_chi, but deviation and chi are ak_metal_buffer contents
   and fine->intensity points at a created buffer's contents. Plane slabs only, and no listed
   slab (AK_E_SHAPE); errors as ak_slab_fine_chi and as ak_slab_solve_device. */
ak_status ak_slab_fine_chi_device(ak_slab slab, const ak_context *ctx, const ak_slab_fine *fine,
                                  const ak_metal_buffer *deviation, ak_metal_buffer *chi);
// clang-format on

#ifdef __cplusplus
}
#endif

#endif /* ALKALICHI_METAL_H */
