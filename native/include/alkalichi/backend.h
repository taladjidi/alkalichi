#ifndef ALKALICHI_BACKEND_H
#define ALKALICHI_BACKEND_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// clang-format off
#define AK_ABI_VERSION 41 /* layout of ak_system, ak_context, ak_slab_medium, ak_slab_fine, ak_rate_contraction and ak_pixel_lookup, and the exported symbols; ak_cpu_abi_version() returns it */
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
typedef enum { AK_HOST = 0, AK_DEVICE = 3 /* 1 and 2 are retired */ } ak_memory;
typedef enum { AK_F64 = 0, AK_F32 = 1, AK_MIXED = 2 /* float32 arithmetic, each class accepted on a measured margin (from a float64 residual of its start where the tolerance is under that margin) or certified in float64: the CUDA slab solve; its fine readout runs in float32 under it */ } ak_precision;
typedef enum { AK_OK = 0, AK_E_SHAPE = 1, AK_E_ALIGN = 2, AK_E_MEMORY = 3, AK_E_DEVICE = 4, AK_E_PLAN = 5, AK_E_LAPACK = 6, AK_E_ARG = 7, AK_E_CONVERGE = 8 /* AK_MIXED: above tolerance after its corrections */ } ak_status;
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
/* Tier-2 plane slab operator (alkalichi/slab.py _preconditioned): out = A M y for one velocity class v,
   A d = d - m G * [(gamma_c + S) d], M = (1 - tau S)^-1 per pixel; S and M interpolated per window pixel between
   table nodes (M from the node inverses, here at every pixel: ak_slab_solve's own differ on two axes), S0 and M0 = (1 - tau S0)^-1 off the window. Box arrays are row-major
   [Bx][By], x the slow axis. A vector is PACKED on the mask: [g][P], P = number of mask pixels, each component the
   mask pixels in row-major box order (one contiguous segment per row). out may alias y.
   Ownership: ak_slab_create and ak_slab_prepare copy what they keep; the caller's arrays may be freed on return.
   Threading: ak_slab_apply runs on min(ctx->n_threads, threads at create) threads, at least 1; the threads at
   create are the pool's (Pool::max_threads, one per CPU of the process's affinity mask on Linux, as
   os.process_cpu_count; one per hardware thread on macOS), one scratch slot each. Calls on one slab
   are serialised by its lock (two threads may call them; one runs at a time); distinct slabs run concurrently.
   Errors: AK_E_ARG null pointer; AK_E_SHAPE sizes, window, mask, nodes or class out of range,
   precision not AK_F64; AK_E_ALIGN pointer not 8-byte aligned; AK_E_DEVICE memory not AK_HOST; AK_E_PLAN unknown slab, apply
   before prepare, or an FFTW plan failed; AK_E_MEMORY allocation failed. An exactly singular 1 - tau S_k gives NaN
   in that node's inverse (no status). */
#define AK_SLAB_STAGES 3 /* stage_ms of ak_slab_apply: pass 1 rows (M, gamma_c + S, r2c), pass 2 column bands (forward, multiplier and inverse in one kernel) or the HODLR product (convolution), pass 3 rows (c2r, M y - conv) */
typedef int64_t ak_slab;
#define AK_SLAB_MAX_LEVELS 16 /* HODLR levels of ak_slab_medium convolution at most: 2^16 leaves */
/* A slab whose unknowns are the pixels of the mask only, the vapour around them eliminated (alkalichi/window.py):
   R_l = G (1 - c_l G)^-1 of the whole cell takes G's place, one per eigenvalue c_l of the dark operator, and the
   components are its eigenvectors'. R_l is a convolution plus, on a box row x and column y,
   sum_(a, b, a', b') wall_x[x][a] wall_y[y][b] C_l[a q + b][a' q + b'] wall_x[x'][a'] wall_y[y'][b'], the wall's part. */
typedef struct {
  int32_t n_levels, n_modes;       /* L >= 1; q >= 1 */
  const int32_t *level;            /* [g] level l in [0, L) of each component */
  const double *multiplier;        /* [L][Bx][By/2+1] the convolutions, unnormalised, as ak_slab_medium multiplier */
  const double *wall_x, *wall_y;   /* [Bx][q], [By][q], 0 off the mask's rows and columns */
  const double *wall_core;         /* [L][q^2][q^2] C_l */
  const double *drive;             /* [n_nodes][n_defect_nodes][V][g] the drive at the table nodes, in place of (S - S0) p_th */
} ak_slab_reduction;
typedef struct {
  int32_t box_x, box_y;            /* Bx, By >= 1: box pixels */
  int32_t window_x, window_y;      /* Wx, Wy >= 1: window pixels */
  int32_t offset_x, offset_y;      /* box index of window pixel [0][0]; the window lies inside the box */
  int32_t n_velocity, n_ground;    /* V >= 1; 1 <= g <= 32 */
  int32_t n_nodes;                 /* table nodes >= 2 (of the fluid intensity I_f with two axes); AK_DEFECT_LISTED: >= 1, the nodes stored */
  int32_t n_defect_nodes;          /* AK_DEFECT_INTERPOLATE: 1 one intensity axis, >= 2 a second axis, the defect intensity I_d (every library);
                                      AK_DEFECT_WEIGHTS: K in [1, AK_SLAB_MAX_TERMS], the terms per node; AK_DEFECT_LISTED: 1 (else AK_E_SHAPE) */
  double rate;                     /* gamma_c, s^-1 */
  const double *mask;              /* [Bx][By] 0 or 1, the 1s of each row contiguous: the cell */
  const double *multiplier;        /* [Bx][By/2+1] G~ on the rfft2 grid, unnormalised: the slab applies 1/(Bx By); not read with convolution */
  const double *nodes;             /* [n_nodes] table intensities I_k, W/m^2: 0 = I_0 < I_1 < ... < I_(n_nodes-1), finite; NULL (not read) for AK_DEFECT_LISTED */
  const double *defect_nodes;      /* [n_defect_nodes] I_d nodes as nodes; NULL (not read) for n_defect_nodes 1, AK_DEFECT_WEIGHTS or AK_DEFECT_LISTED */
  const double *generator;         /* [n_nodes][n_defect_nodes][V][g][g] S at the table nodes, row-major g x g */
  const double *outside;           /* [V][g][g] S0, off the window */
  const double *convolution;       /* G * as a real HODLR matrix over the box pixels in row-major order (alkalichi/hierarchical.py
                                      HierarchicalMatrix; a radial grid's QDHT convolution, slab._slab), N = leaf 2^levels rows:
                                      the diagonal blocks [2^L][leaf][leaf], then per level l = 0 .. L-1 left [2^l][2][h][k_l] and right
                                      [2^l][2][k_l][h], h = N / 2^(l+1), row-major; only rows and columns up to the last mask pixel read.
                                      NULL: the FFT multiplier. Metal and CUDA: leaf a multiple of 64, else AK_E_SHAPE */
  const double *weight;            /* [Bx][By] area weight of tau's two sums (the radius on a radial grid); NULL: 1. With a convolution only on Metal and CUDA */
  int32_t levels, leaf;            /* L in [0, AK_SLAB_MAX_LEVELS], leaf >= 1 of convolution; every mask pixel's box index < N (else AK_E_SHAPE) */
  int32_t ranks[AK_SLAB_MAX_LEVELS]; /* k_l in [0, h] of levels 0 .. L-1 (else AK_E_SHAPE); not read without convolution */
  int32_t block;                   /* p >= 0 (else AK_E_SHAPE): the first p mask pixels (packed order) are ak_slab_solve's coarse block; 0: none.
                                      With p > 0 a convolution is required and the p-th pixel's box index < leaf (else AK_E_SHAPE): the
                                      block's G is the first diagonal block's. Metal and CUDA: g p <= 2048 (else AK_E_SHAPE) */
  int32_t defect_mode;             /* what the second table axis is: AK_DEFECT_INTERPOLATE (0, a zeroed medium's), AK_DEFECT_WEIGHTS
                                      or AK_DEFECT_LISTED (every library); else AK_E_SHAPE */
  int32_t n_base;                  /* AK_DEFECT_WEIGHTS: the first n_base in [1, K] terms are bases, the others slopes (else AK_E_SHAPE);
                                      not read else */
  const ak_slab_reduction *reduction; /* NULL: none. Else (the CPU and CUDA libraries; AK_E_SHAPE on Metal, with a convolution, with
                                      AK_DEFECT_WEIGHTS or AK_DEFECT_LISTED, or for g = 32) R_l takes G's place in the operator, multiplier (G) serves the
                                      dwell time only, and the thermal, readout and trace rows of ak_slab_problem and ak_slab_fine have
                                      g + 1 columns: the last one's deviation is 0 (a population the reduction holds at p_th). Its
                                      ak_slab_set_tables is AK_E_SHAPE */
} ak_slab_medium;
/* The second table axis (ak_slab_medium defect_mode). AK_DEFECT_INTERPOLATE: the defect intensity I_d, looked up per
   pixel on defect_nodes (ak_slab_prepare). AK_DEFECT_WEIGHTS: K terms per node, X[i][k], weighted per pixel by the caller:
   pixel w takes sum_k a_k X[i][k] + b_k X[i+1][k], i its I node (node_lookup of the intensity's axis 0) and the weights
   a_k, b_k its intensity axes 1 + 2k and 2 + 2k ([1 + 2K][Wx][Wy]: I, then a_0, b_0, a_1, b_1, ...), for S, the readout
   and the trace. The drive takes D = (X - S0) p_th of a base term and X p_th of a slope (the caller's base weights
   a_k + b_k, k < n_base, sum to 1 at each pixel, which is not checked); M takes the base terms only, sum_(k < n_base) a_k
   M[i][k] + b_k M[i+1][k], so only the bases are inverted. One term (K = n_base = 1) with a_0 = 1 - t, b_0 = t is the
   one-axis interpolation; the dwell time is that of the intensity (axis 0) as with one axis. A table of mean fields
   linearised per node (closures._transfer_tables: X_i at mu*_i, then dX_i/dd_j) is updated per pixel by its
   weights alone: its tables stay as uploaded.
   AK_DEFECT_LISTED: the nodes have no intensities; the caller lists the four nodes each pixel takes and their weights
   ([8][Wx][Wy]: the node numbers in [0, n_nodes - 1], then the weights, which are to sum to 1, not checked), and pixel w takes
   sum_(j < 4) weight_j X[node_j] of S, of the node inverses, of the drive, of the readout and of the trace. Everything else is
   as with two intensity axes: tau of the drive map, the pixel's own inverse in poor cells (a cell is a distinct set of four
   nodes, its midpoint their mean: a pixel of fewer nodes repeats one of its own at weight 0). Made for a table of which the
   pixels read few nodes (closures.py's trapped two-beam slab): n_nodes changes with ak_slab_set_tables, only the nodes read
   are stored, and the transforms, the convolution and the workspaces stay. */
#define AK_DEFECT_INTERPOLATE 0
#define AK_DEFECT_WEIGHTS 1
#define AK_DEFECT_LISTED 2
#define AK_SLAB_MAX_TERMS 8 /* K of AK_DEFECT_WEIGHTS at most: a transfer of n_levels - 1 = 5 directions (87Rb D2: 2 ground F, 4 excited F) plus its base is 6 */
ak_status ak_slab_create(const ak_slab_medium *medium, ak_slab *out); /* plans the transforms (FFTW_MEASURE; none with convolution) */
ak_status ak_slab_destroy(ak_slab slab);
/* Replaces S at `count` nodes of a slab by generator [count][V][g][g] row-major: nodes are the flat nodes i n_defect + k it
   replaces, the others keep their S (the outside S0, the nodes' intensities, the geometry and the convolution stay). The slab
   then solves as one created with the resulting S, bit for bit. Clears the prepare (the next ak_slab_solve or ak_slab_prepare
   inverts the new nodes) and updates the drive table kept for the next solve. AK_E_PLAN unknown slab, AK_E_ARG null generator
   or nodes, AK_E_ALIGN either off the ABI alignment, AK_E_SHAPE a node outside [0, n_nodes n_defect), a negative count, or a
   reduced slab; the caller's arrays may be freed on return. On a slab of AK_DEFECT_LISTED, NULL nodes: generator is the
   whole table, of `count` >= 1 nodes, and n_nodes = count from then on (the readout and trace of ak_slab_problem with it). Metal and CUDA also refresh their device copies (float32 and
   float64); after AK_E_MEMORY or AK_E_DEVICE these may hold part of the new S: destroy the slab. */
ak_status ak_slab_set_tables(ak_slab slab, const double *generator, const int64_t *nodes, int64_t count);
/* Per slab: dwell time tau (s) and the window's interpolation from the intensity, as pumping.py interpolation_weights:
   pixel w = [Wx][Wy] takes (1 - t) X[i] + t X[i + 1], with c = intensity[w] clamped to [0, I_(n_nodes-1)] (NaN stays
   NaN), i the number of I_1 .. I_(n_nodes-2) at most c, t = c / I_1 for i = 0, else log(c / I_i) / log(I_(i+1) / I_i).
   Special I as interpolation_weights: +inf takes the last node (i = n_nodes-2, t = 1), -inf and -0.0 take I = 0;
   NaN takes i = n_nodes-2 and t = NaN: that pixel's M and S are NaN, the convolution spreads it, and ak_slab_solve
   reports residual NaN (no status: chi_map raises "did not converge").
   Computes the interpolation (on ak_slab_apply's threads) and the node inverses (1 - tau S_k)^-1 of every class once;
   ak_slab_apply reuses them until the next prepare.
   TWO AXES (n_defect_nodes >= 2): the intensity is [2][Wx][Wy], I_f then I_d; each is looked up on its own nodes as
   above, (i, t) on nodes and (k, u) on defect_nodes, and pixel w takes the bilinear (1 - u)((1 - t) X[i][k] + t
   X[i+1][k]) + u((1 - t) X[i][k+1] + t X[i+1][k+1]) of S, of the node inverses and of the readout tables
   (pumping.py interpolate_grid). One axis is the case n_defect_nodes = 1.
   AK_DEFECT_WEIGHTS: the intensity is [1 + 2K][Wx][Wy], I then the term weights (ak_slab_medium defect_mode).
   AK_DEFECT_LISTED: [8][Wx][Wy], four node numbers then their weights; AK_E_SHAPE for a number outside [0, n_nodes - 1]. */
ak_status ak_slab_prepare(ak_slab slab, const ak_context *ctx, double tau, const double *intensity /*[axes][Wx][Wy] W/m^2*/);
ak_status ak_slab_apply(ak_slab slab, const ak_context *ctx, int32_t velocity /*v in [0, V)*/, const double *y /*[g][P]*/,
                        double *out /*[g][P]*/, double *stage_ms /*[AK_SLAB_STAGES] wall ms or NULL*/);
/* Tier-2 plane slab solve (nonlocal_chi.chi_map, method "native"): per class, right-preconditioned restarted GMRES on
   A M y = b, b = m G * [m (S - S0) p_th], (S - S0) on the window, the drive interpolated from the node drives
   D_k = (S_k - S0) p_th formed in float64 (rounding relative to the drive, not to S0 p_th); Krylov dimension `restart`, at most `max_restarts`
   restarts, stopped once |b - A M y| <= tolerance tau |m (S - S0) p_th| (the deviation the drive builds in one dwell
   time; b is never formed, each true residual is one convolution of the drive and the pump). Classical Gram-Schmidt in one pass, from the
   fifth step on over two new vectors at once, A M v_k and A M A M v_k; Givens rotations;
   the Krylov basis is float32, y, the new vectors and every true residual float64. A cycle whose Givens estimate
   meets the tolerance forms its residual from its basis (A M V = V Hbar to the float32 rounding of the basis) and adds
   a bound of that rounding; if the sum meets it too, the class ends with delta = M y per pixel, no operator call and
   the sum as its residual (at least the true one). Else, and after a breakdown, the true
   residual is recomputed (one operator call that also stores delta = M y). tau = <I, G * I> / <I, I>
   on the window and the mask, both sums weighted by the medium's weight; with two axes or listed nodes I is the drive strength |(S - S0) p_th| per pixel over the classes and
   ground states (slab._two_beam_slab_data); the slab is prepared with it (as ak_slab_prepare). Cold start (initial NULL) skips the
   first operator call (A M 0 = 0) of the classes started from zero; warm start y0 = M^-1 delta0 per pixel. On two
   intensity axes (AK_DEFECT_INTERPOLATE) or listed nodes M is the pixel's own (1 - tau S)^-1, S interpolated, in the cells at whose
   midpoint the interpolated node inverses are poor (native/cpu/slab_tables.h invert_pixels), and the interpolated node
   inverses elsewhere; formed per class, in the setup stage. Without a matrix convolution each class starts from its
   initial plus the extrapolated deviation of the classes solved before it (native/cpu/class_starts.h). A slab with a
   coarse block (ak_slab_medium block p > 0) preconditions on the right by M Q, Q v = v + Z (E^-1 Z^T v - Z^T v), Z the g p unit vectors of the block's
   pixels and E = Z^T A M Z, formed per class from the tables and the convolution's first diagonal block (no operator
   call), factored by the library's LU (native/cpu/panel_lu.h:
   Accelerate's dgetrf on macOS where ak_cpu_set_lapack bound it), and solved on its factors in the
   library's own code (Accelerate's dgetrs tripled the pool's next pass); an exactly singular E leaves
   that class without the block. y stays M^-1 delta: each cycle moves it by Q V z. A class without drive gets delta = 0 and
   residual 0. The Krylov basis, y and the two new vectors live in an anonymous private mmap kept with the slab for its next solve (remapped when restart
   or the shapes change, freed by ak_slab_destroy). deviation may alias initial.
   Errors as ak_slab_apply; AK_E_ARG for a null problem array, restart outside [1, AK_SLAB_MAX_RESTART],
   max_restarts < 0, n_readouts < 1 or lanes < 1 (CPU library). Not converging is not an error: report->residual says so, NaN if a class's residual is NaN. */
#define AK_SLAB_MAX_RESTART 4096 /* largest Krylov dimension: the Hessenberg and the CPU library's Relation hold 4 restart^2 doubles per lane (512 MiB) */
#define AK_SLAB_SOLVE_STAGES 6 /* stage_ms of ak_slab_solve: the operator's three passes (as AK_SLAB_STAGES), Gram-Schmidt and vector sweeps with the last delta = M y, setup (dwell time, prepare, right-hand side, warm start), chi readout; with lanes > 1 the classes' stages are summed over the lanes (thread ms, not wall) */
typedef struct {
  const double *intensity;   /* [axes][Wx][Wy] I on the window, W/m^2: the interpolation as ak_slab_prepare ([1 + 2K][Wx][Wy] with AK_DEFECT_WEIGHTS, [8][Wx][Wy] with AK_DEFECT_LISTED) */
  const double *thermal;     /* [g] p_th */
  const double *readout;     /* [n_readouts][n_nodes][n_defect_nodes][V][g] complex, interleaved (re, im) */
  const double *trace;       /* [n_nodes][n_defect_nodes][V][g] */
  double tolerance;          /* relative residual */
  int32_t restart;           /* Krylov dimension in [1, AK_SLAB_MAX_RESTART] */
  int32_t max_restarts;      /* >= 0 */
  int32_t n_readouts;        /* >= 1: chi of each readout table */
  int32_t lanes;             /* >= 1: classes solved at once by the CPU library, each on one pool thread with its own vectors, on a slab with a convolution (at most n_threads and V; else 1): 1 solves them one after another, each step on n_threads. The result is the same at any lanes. Metal and CUDA do not read it */
} ak_slab_problem;
typedef struct {
  double residual;        /* largest |b - A M y| / (tau |m (S - S0) p_th|) over the classes (by the operator, or formed plus its float32 rounding bound; CUDA AK_MIXED: its bound, cuda.h); NaN if any is NaN */
  double tau;             /* dwell time, s */
  int64_t operator_calls; /* A M y over all classes */
  int64_t formed_classes; /* classes that ended on their formed residual, without a closing operator call */
  int64_t checked_classes; /* classes whose residual was formed in float64 (CUDA AK_MIXED, cuda.h); 0 from the CPU and Metal libraries (Metal: ak_metal_stats) */
  int64_t sweep_bytes;    /* bytes the vector sweeps (Gram-Schmidt, residuals, updates) read and write, padding of the component stride included: 4 per basis entry, 8 per float64 one */
  double stage_ms[AK_SLAB_SOLVE_STAGES];
} ak_slab_report;
ak_status ak_slab_solve(ak_slab slab, const ak_context *ctx, const ak_slab_problem *problem,
                        const double *initial /*[V][g][P] delta0 or NULL*/, double *deviation /*[V][g][P]*/,
                        double *chi /*[n_readouts][Wx][Wy] complex interleaved*/, ak_slab_report *report);
/* Fine readout of a coarse slab (nonlocal_chi.chi_map with an intensity fx x fy times finer than the window, chi_maps
   with undersampling): chi of each of the n_readouts tables on the fine window [fx Wx][fy Wy] of the Wx x Wy pixels of
   the slab's window from (first_x, first_y) on. Fine pixel (u, w) lies at coordinates (u / fx, w / fy) of these pixels;
   its deviation is the Lagrange interpolation, along x then along y, of `deviation` (ak_slab_solve's, packed) at those
   of the box points floor(u / fx) - 2 .. + 3 and floor(w / fy) - 2 .. + 3 from them (wrapped modulo Bx and By) that lie
   on the mask: quintic through 6, down to constant through 1 (along x per box column; along y over the columns with a
   tap). Fine pixels outside runs take delta = 0. chi is then read out as ak_slab_solve's, at each fine pixel's
   intensity (node lookup as ak_slab_prepare; on a slab of two intensity axes the rows bilinear in (I_f, I_d) of its
   intensity [2][fx Wx][fy Wy]; on a slab of listed nodes, at the nodes and weights that AK_DEFECT_LISTED lists for each
   fine pixel). On a slab of one intensity axis, factor 1 on both axes over the whole window, with runs the mask's on
   it, gives ak_slab_solve's chi bit for bit. The fine deviation is never stored. Needs no prepare; runs on
   min(ctx->n_threads, threads at create) threads. Errors: AK_E_PLAN unknown slab; AK_E_ARG null pointer, a factor
   < 1 or n_readouts < 1; AK_E_SHAPE precision not AK_F64, a slab with a convolution or AK_DEFECT_WEIGHTS (no fine
   readout of its per-pixel arrays), a listed node outside [0, n_nodes - 1], pixels outside the slab's window, or a run
   outside [0, fy Wy] or reversed; AK_E_ALIGN a double array off 8 bytes; AK_E_DEVICE memory not AK_HOST; AK_E_MEMORY
   allocation failed. */
typedef struct {
  int32_t factor_x, factor_y; /* fx, fy >= 1: fine pixels per window pixel along x and y */
  int32_t n_readouts;         /* >= 1: chi of each readout table */
  int64_t first_x, first_y;   /* first pixel of the slab's window read out, along x and y */
  int64_t window_x, window_y; /* Wx, Wy >= 1: window pixels read out, inside the slab's window */
  const double *intensity;    /* [axes][fx Wx][fy Wy] I on the fine window, W/m^2: axes 2 (I_f, I_d) on a slab of two intensity axes, else 1; a slab of listed nodes: [8][fx Wx][fy Wy] as AK_DEFECT_LISTED */
  const int32_t *runs;        /* [fx Wx][2] the fine mask: columns [start, end) of each fine row inside the cell */
  const double *thermal;      /* [g] p_th */
  const double *readout;      /* [n_readouts][n_nodes][n_defect_nodes][V][g] complex, interleaved (re, im) */
  const double *trace;        /* [n_nodes][n_defect_nodes][V][g] */
} ak_slab_fine;
ak_status ak_slab_fine_chi(ak_slab slab, const ak_context *ctx, const ak_slab_fine *fine,
                           const double *deviation /*[V][g][P]*/, double *chi /*[n_readouts][fx Wx][fy Wy] complex interleaved*/);
#define AK_COMBINE_MAX_TERMS 4 /* capacity of one ak_combine or ak_cuda_combine (cuda.h): a march start sums EXTRAPOLATION_HISTORY + 1 = 3 arrays (alkalichi/slab.py) */
/* out = sum_k coefficients[k] arrays[k] over n doubles, blocking; out may be one of the arrays (each element is read
   before it is written). Runs on the pool's threads in chunks of 2 MiB, the size of one transparent huge page, so a
   freshly allocated out is first touched in parallel, each huge page by at most two threads (out need not be 2
   MiB-aligned: a chunk may straddle two huge pages). AK_E_ARG for a null pointer, count outside
   [1, AK_COMBINE_MAX_TERMS] or n < 0; AK_E_ALIGN for out or an array off 8 bytes; AK_E_MEMORY if a pool thread cannot
   start. */
ak_status ak_combine(double *out, const double *const *arrays /*[count]*/, const double *coefficients /*[count]*/,
                     int32_t count, int64_t n);
#define AK_SPLINE_TERMS 4 /* coefficients of a cubic per interval, highest power first (scipy CubicSpline.c) */
/* Photon fluxes between the n annuli of an infinite cylinder (alkalichi/trapping.py cylinder_operator), summed over
   n_lines lines per annulus at the Gauss-Legendre node and weight on [0, 1]. ln S(s) is a cubic spline of ln s on
   uniform knots, S proportional to s below them and constant above. flux: length-weighted probabilities, emitter
   annulus by absorber annulus, the wall last; length: summed chord length per annulus, m^2. Runs min(n_threads, physical cores)
   pool threads; the result does not depend on their number. AK_E_SHAPE for n or n_lines < 1 or n_knots < 2; AK_E_ARG
   for a null pointer; AK_E_ALIGN for an array off 8 bytes; AK_E_MEMORY if an allocation or a pool thread fails. */
ak_status ak_cylinder_flux(int64_t n, const double *bounds /*[n + 1], m, increasing*/, const double *scale /*[n] > 0*/,
                           int32_t n_lines, const double *node, const double *weight /*[n_lines]*/,
                           int64_t n_knots, const double *knots /*[n_knots], ln m*/,
                           const double *coefficients /*[AK_SPLINE_TERMS][n_knots - 1]*/,
                           double *flux /*[n][n + 1], m^2*/, double *length /*[n]*/, int32_t n_threads);
/* Rows of a trapped slab's table contracted with rate functions, and weighted sums of them (the items of
   alkalichi/native.py RateRows): row[l] = sum_m functions[columns[l]][m] table[c(l)][m];
   out[out_row[p]] = base[base_row[p]] + sum_t weights[p][t] row[rows[p][t]]; other rows of out are not written. The sums
   are float64 whatever the storage; terms of weight 0 may be read, so the table is finite. Runs min(n_threads, physical cores) pool threads; the
   result does not depend on their number. AK_E_ARG for a null pointer (base may be NULL; base_row is needed only with
   base); AK_E_ALIGN for an array off 8 bytes; AK_E_SHAPE for a precision not AK_F64 or AK_F32, n_stored, n_functions,
   n_columns, width, n_terms or n_out < 1, count < 0 (n_base < 0 with base), starts not running from 0 upward without
   decreasing, a column outside [0, n_columns), a row outside [0, starts[n_stored]), base_row outside [0, n_base) or
   out_row outside [0, n_out); AK_E_MEMORY if an allocation or a pool thread fails. */
typedef struct {
  int64_t n_stored, n_functions, n_columns, width, count, n_terms, n_base, n_out;
  const void *table;                  /* [n_stored][n_functions][width] of table_precision */
  const double *functions;            /* [n_columns][n_functions] the rate functions at each column */
  const int64_t *starts, *columns;    /* [n_stored + 1], [starts[n_stored]]: stored node c has the rows starts[c] .. starts[c + 1], row l at column columns[l] */
  const int64_t *rows;                /* [count][n_terms] */
  const double *weights;              /* [count][n_terms] */
  const double *base;                 /* [n_base][width]; NULL: 0 */
  const int64_t *base_row, *out_row;  /* [count]; base_row not read without base; out_row distinct */
  int32_t table_precision, out_precision; /* ak_precision */
  int32_t n_threads;
} ak_rate_contraction;
ak_status ak_contract_rates(const ak_rate_contraction *contraction, void *out /*[n_out][width] of out_precision*/);
#define AK_SIMPLEX_AXES 3
/* The nodes of a trapped slab's tables that sets of pixels read (its window's; its fine readout's), marked in used. On
   each axis a pixel lies in interval i at weight t (node lookup as ak_slab_prepare). On two axes it reads the 4 corners
   of its cell, and listed is NULL. On three it reads the 4 corners of the simplex of its cell that holds it (Kuhn's:
   from the lower corner one step along each axis in the order of decreasing t, equal t in the order of the axes), at
   weights 1 - t_1, t_1 - t_2, t_2 - t_3, t_3, and listed takes what a slab of AK_DEFECT_LISTED does: the used nodes are
   numbered in row-major order. Runs min(n_threads, physical cores) pool threads; the result does not depend on their
   number. AK_E_ARG for a null pointer, or listed not NULL on two axes; AK_E_ALIGN for an array off 8 bytes; AK_E_SHAPE
   for n_axes not 2 or 3, an axis of < 2 nodes, n_sets < 1 or a pixel count < 0; AK_E_MEMORY if an allocation or a pool
   thread fails. */
typedef struct {
  int64_t n_nodes[AK_SIMPLEX_AXES];     /* of the n_axes first axes */
  const double *nodes[AK_SIMPLEX_AXES]; /* 0, then ascending */
  int32_t n_axes, n_sets, n_threads;
  const int64_t *pixels;                /* [n_sets] */
  const double *const *values;          /* [n_sets][n_axes] arrays [pixels[set]]: the pixels' place on each axis */
} ak_pixel_lookup;
ak_status ak_used_nodes(const ak_pixel_lookup *lookup, uint8_t *used /*[n_nodes[0]]...[n_nodes[n_axes - 1]]*/,
                        double *const *listed /*[n_sets] arrays [8][pixels[set]]: node numbers, then weights; or NULL*/);
/* X of A X = B in place of b, by LU with partial pivoting on the calling thread; a [n][n] and b [n_rhs][n]
   column-major, a is overwritten by its factors. A non-finite entry of a gives NaN in all of b, not an error. AK_E_ARG
   for a null pointer; AK_E_ALIGN for an array off 8 bytes; AK_E_SHAPE for n or n_rhs < 1 or n max(n, n_rhs) >
   INT32_MAX; AK_E_LAPACK for an exactly singular a; AK_E_MEMORY if an allocation fails. */
ak_status ak_solve(int32_t n, int32_t n_rhs, double *a, double *b);
// clang-format on

#ifdef __cplusplus
}
#endif

#endif /* ALKALICHI_BACKEND_H */
