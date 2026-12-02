#ifndef ALKALICHI_BACKEND_H
#define ALKALICHI_BACKEND_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// clang-format off
#define AK_ABI_VERSION 4 /* layout of ak_system and ak_context, and the exported symbols (3: ak_cpu_min_rank, 4: ak_cpu_avx2_selected); ak_cpu_abi_version() returns it */
#define AK_TERMS 6      /* theta = (1, Delta, Omega, Gamma_self, Gamma_t, R_SE): steady.py term order */
#define AK_RABI_TERM 2
#define AK_COMPLEX_PARTS 2 /* doubles per complex entry (re, im): every [.][2] array below */
typedef struct {
  int32_t n, nnz;
  const int32_t *row, *col;        /* [nnz] union pattern of the AK_TERMS matrices, row-major sorted; row 0 = trace row (term 0 only) */
  const double *values;            /* [AK_TERMS][nnz] */
  const double *rhs;               /* [AK_TERMS][n]: b(theta) = sum_p theta_p rhs_p */
  const double *readout;           /* [n][2] complex */
  const int32_t *order;            /* [n] elimination order (min degree, live-set sequenced), a permutation of 0..n-1 */
  int32_t n_even, n_odd;           /* n_even + n_odd = n */
  const int32_t *even, *odd;       /* [n_even], [n_odd] state indices, ascending */
  int32_t rank_eo, rank_oe;
  const double *p_e, *q_e;         /* [n_even][rank_eo], [rank_eo][n_odd]: R[even][odd] = p_e q_e (row-major) */
  const double *p_o, *q_o;         /* [n_odd][rank_oe], [rank_oe][n_even]: R[odd][even] = p_o q_o */
} ak_system;
typedef enum { AK_HOST = 0, AK_HOST_PINNED = 1, AK_UNIFIED = 2, AK_DEVICE = 3 } ak_memory;
typedef enum { AK_F64 = 0, AK_F32 = 1 } ak_precision;
typedef enum { AK_OK = 0, AK_E_SHAPE = 1, AK_E_ALIGN = 2, AK_E_MEMORY = 3, AK_E_DEVICE = 4, AK_E_PLAN = 5, AK_E_LAPACK = 6 } ak_status;
typedef struct { void *stream; ak_memory memory; int32_t n_threads; ak_precision precision; double cond_max; } ak_context;
/* status[v] of ak_poles and ak_table, per velocity class (N3):
   AK_CLASS_POLES: mu and gamma valid.
   AK_CLASS_FALLBACK: mu and gamma zero; ak_table takes the N2 LU at every Omega for the class. Set when
     the eigen solve does not converge or its condition exceeds cond_max, and when the reduced system of
     the class is not finite (NaN or inf in theta[v][p], p != AK_RABI_TERM, or an overflow): no LAPACK
     routine sees it; its slope, cubic and LU readout, hence chi, are not finite.
   AK_CLASS_SINGULAR: exact zero pivot in a sector block; every output of the class is NaN. */
typedef enum { AK_CLASS_POLES = 0, AK_CLASS_FALLBACK = 1, AK_CLASS_SINGULAR = 2 } ak_class_status;
typedef int64_t ak_plan;
int32_t ak_cpu_abi_version(void); /* AK_ABI_VERSION of the loaded library (alkalichi/native.py checks it) */
int32_t ak_cpu_avx2_selected(void); /* 1: AVX2 and FMA kernels run; 0: baseline (other CPU, or ALKALICHI_CPU_BASELINE=1) */
ak_status ak_plan_create(const ak_system *sys, ak_plan *out);
ak_status ak_plan_destroy(ak_plan plan);
ak_status ak_direct(ak_plan, const ak_context *, int64_t batch, const double *theta /*[B][6]*/,
                    int32_t n_dir, const double *dtheta /*[n_dir][B][6] or NULL*/,
                    double *readout /*[B][2]*/, double *dreadout /*[n_dir][B][2] or NULL*/);
/* ak_poles and ak_table return AK_E_SHAPE when rank_oe < ak_cpu_min_rank() (native/cpu/checks.h). */
ak_status ak_poles(ak_plan, const ak_context *, int64_t n_velocity, const double *theta /*[V][6]*/,
                   int32_t n_dir, const double *dtheta /*[n_dir][V][6] or NULL*/,
                   double *mu, double *gamma /*[V][rank_oe][2]*/, double *e, double *f /*[n_dir][V][rank_oe][2] or NULL*/,
                   double *slope, double *cubic /*[V][2]*/, double *dslope, double *dcubic /*[n_dir][V][2] or NULL*/,
                   int32_t *status /*[V]*/);
/* N4: NaN or inf in rabi or weight propagates to its lane or class; a status-1 class at Omega = 0 gives NaN. */
ak_status ak_table(ak_plan, const ak_context *, int64_t n_velocity, const double *theta /*[V][6]*/, const double *weight /*[V]*/,
                   int32_t n_dir, const double *dtheta /*[n_dir][V][6] or NULL*/, int64_t n_rabi, const double *rabi /*[N]*/,
                   double *chi /*[N][2]*/, double *dchi /*[n_dir][N][2] or NULL*/, double *slope, double *cubic /*[2]*/,
                   double *dslope, double *dcubic /*[n_dir][2] or NULL*/, int32_t *status /*[V]*/);
// clang-format on

#ifdef __cplusplus
}
#endif

#endif /* ALKALICHI_BACKEND_H */
