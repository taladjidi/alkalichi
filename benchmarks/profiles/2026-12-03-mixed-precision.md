# Mixed precision of the tier-2 slab solve (2026-12-03)

Superseded by f20d9ff (default σ_vc 2.5e-17 m²; the runs here are at σ_vc = σ_SE).

Which float32 scheme keeps the tier-2 slab solve (`alkalichi.nonlocal_chi.chi_map`) as
accurate in $\chi$ as the float64 solve at `SOLVE_TOLERANCE` = 1e-5, and what float64 work it
leaves per slab. Numerics only: no kernel was built or timed here; costs are operator
applications (one per velocity class and Krylov step) and their nominal bytes.

## Method

- A NumPy/SciPy copy of the native algorithm at commit 0ec07e7, with the precision chosen per
  array: packed deviations on the cell's pixels, per-pixel node tables interpolated linearly
  (also the preconditioner's inverse tables), operator
  $A\delta = \delta - m\,G\circledast[(\gamma_c + S)\delta]$ with the right preconditioner
  $M = (1 - \tau S)^{-1}$, restarted GMRES (restart 30) per velocity class with one classical
  Gram-Schmidt pass, Givens rotations, back substitution and residual coefficients on the host in
  float64, the formed residual when the Givens estimate meets the tolerance
  (`native/cpu/slab_solve.cpp`, `native/cpu/hessenberg.h`, `native/cpu/slab_operator.cpp`).
- 5 W Gaussian, $w$ = 2.23 mm, 12.8 mm window, default table: 19 velocity classes, 5 ground
  populations. Windows 64² (box 144², P = 12 645 cell pixels), 128² (288²), 256² (576²,
  P = 202 621), 512² (1125², P = 810 693).
- Marches: 7 slabs, power x0.99 and waist x1.01 per slab, each scheme marching on its own
  solutions with the production quadratic start (slab 0 cold, slabs 3 on are production starts);
  a 200-slab march at 64² (x0.995, x1.002 per slab). Hard plane: a same-charge vortex pair 2 mm
  apart, core 200 µm, amplitude $r/\sqrt{r^2 + r_c^2}$, appearing at slab 3.
- $\chi$ error: $\max|\chi - \chi_\mathrm{ref}| / \max|\chi_\mathrm{ref} - \chi(0)|$ over the
  window, against the float64 march at the same tolerance ("vs f64") and against the "truth",
  the float64 solve to 1e-10. Two solves at 1e-5 differ by their solver error, so vs f64 is an
  upper bound on the precision loss and vs truth is the decision quantity, next to float64's own.
  Vortex: the largest $|\operatorname{Re}\Delta\chi|$ within two cores of either core, divided by
  the core's $\operatorname{Re}\chi$ contrast (core centre against 3 cores away; 0.128 of
  $\max|\operatorname{Re}\delta\chi|$).

## Why float32 stalled at 1.4e-5

The stall (JAX float32 on the RTX 3050: residual 1.4e-5, 1940 calls) is TF32, not float32. XLA
runs float32 `dot_general` (the per-pixel $g \times g$ products, the Gram-Schmidt projections)
on Ampere tensor cores with a 10-bit mantissa unless told otherwise. JAX float32, 128², RTX 3050,
jax 0.12.1:

| `JAX_DEFAULT_MATMUL_PRECISION` | tolerance 1e-5 | tolerance 1e-6 |
|---|---|---|
| default | 682 calls, residual 1.57e-5 (stall) | 1977 calls, 1.54e-5 (stall) |
| highest | 206 calls, 6.2e-6 | 237 calls, 7.2e-7 |

`chi_map` accepts a reported residual up to `RESIDUAL_SLACK` = 10 times the tolerance
(`alkalichi/nonlocal_chi.py:46`), so the stalled solve was accepted. True float32 has a floor two
decades below the tolerance. Error of one application
$AMy^*$ at the converged $y^*$ (float64 solve to 1e-10), relative to $|b|$, 256², cold slab:

| Stage in float32 (rest float64) | class 0 | class 9 | class 18 |
|---|---|---|---|
| preconditioner $My$ | 3.7e-8 | 4.0e-8 | 5.1e-8 |
| pumping $(\gamma_c + S)$ | 2.7e-9 | 4.9e-9 | 2.4e-9 |
| rfft2 | 5.2e-8 | 4.1e-8 | 2.7e-8 |
| multiplier | 3.3e-8 | 2.2e-8 | 1.8e-8 |
| irfft2 | 1.33e-7 | 1.01e-7 | 6.3e-8 |
| subtraction $x - c$ | 3.5e-8 | 3.4e-8 | 3.7e-8 |
| all stages | 1.58e-7 | 1.27e-7 | 9.4e-8 |

The floor is ~1.6e-7 at 256² (1.35e-7 at 64²), carried mostly by the inverse transform, with no
cancellation ($|c|/|b|$ = 0.45-0.99 at the solution). Rewriting the operator (per-pixel product
formed in float64, a population-conserving projection of $Sx$, a Fourier split
$(1 - \gamma\tilde G)\hat x - \tilde G\,\widehat{Sx}$) gives 0.9-1.8e-7: nothing to fix.

Long float32 sums are the other trap. At 512² a Gram-Schmidt dot runs over
5 x 810 693 = 4.05e6 entries: one float32 accumulation (NumPy `sdot`) took a cold slab from 149
to 404 applications. Float32 partial sums over chunks of 8192 with float64 chunk sums, as
`native/cpu/slab_solve.cpp` does, or float64 accumulation, give 149.

## Results at 256²

7-slab march, ranges over the production slabs 3-6 (truth at slabs 4 and 6); slab 0 cold.
Applications summed over the 19 classes. "Gap" is the largest $|r_\mathrm{true} -
r_\mathrm{reported}|$ over classes, $r_\mathrm{true} = |b - A\delta|/|b|$ in float64.

| Scheme | float64 apps | float32 apps | true residual | gap | $\chi$ vs f64 | $\chi$ vs truth |
|---|---|---|---|---|---|---|
| float64 (production) | 37-38 (cold 149) | 0 | 9.75e-6-1.0e-5 | 3e-17 | 0 | 4.27e-6, 9.56e-6 |
| float32, chunked dots | 0 | 37-38 (cold 149) | 9.75e-6-1.0e-5 | 1.9e-8 | 3.5e-7-4.3e-7 | 4.55e-6, 9.83e-6 |
| float32, float32 BLAS dots | 0 | 35-38 (cold 161) | 8.9e-6-9.9e-6 | 2.3e-8 | 7.4e-7-1.0e-6 | 4.36e-6, 1.04e-5 |
| refinement: $r_0$ float64, float32 correction to $\max(\mathrm{atol}/|r|, 10^{-2})$, end on its formed residual | 19 (cold 34) | 16-21 (cold 159) | 9.4e-6-9.8e-6 | 4e-11 | 4.1e-6-7.1e-6 | 7.2e-6, 9.81e-6 |
| the same with $r_0$ in float32 | 0 | 35-40 | 9.4e-6-9.8e-6 | 2.0e-8 | 4.1e-6-7.1e-6 | 7.33e-6, 9.83e-6 |
| certified float32 (below) | 19 | 36-38 (cold 149) | 9.4e-6-9.9e-6 | 0 | 3.1e-7-4.5e-7 | 8.31e-6, 9.7e-6 |
| float64, history stored float32 | 37-38 | 0 | as float64 | 2e-17 | 2.5e-8-6.8e-8 | 4.27e-6, 9.55e-6 |

- At 1e-5 the $\chi$ error is the tolerance's: the extrapolated start lands near atol, the solve
  stops just under it, and float64 itself is 4-10e-6 from the truth. Float32 with chunked dots
  moves $\chi$ by at most 4.3e-7 (10 % of float64's own error at worst).
- The refinement schemes stop earlier (one inner step meets $\max(\mathrm{atol}/|r|, 10^{-2})$),
  so they differ from float64 by the solver error, not the precision; they save no applications
  over plain float32 and keep a float64 $r_0$ for nothing ($r_0$ in float32 gives the same).
- Float32 history (float64 arithmetic) and float32 preconditioner inverses or tables change no
  count at 64² and 256²; the formed residual with a float32 basis is within 2.2e-8 (chunked dots)
  / 6.1e-8 (BLAS dots) of the float64 true residual over all 491 slab-and-scheme rows measured
  (64²-512², cold, warm, vortex, 200 slabs).
- Vortex pair at 256² (slabs 3-5, near-cold starts, 133-148 applications): float32 with chunked
  dots moves the core's $\operatorname{Re}\chi$ by 1.3-1.9e-6 of the core contrast against
  float64's own 1.5-2.3e-4 from the truth; with BLAS dots 0.6-1.3e-5.
- 512² (slabs 0-3): float32 BLAS dots: the same counts as float64 on warm slabs (35 at slab 3,
  $\chi$ vs f64 1.0e-6), 404 against 149 cold (see above).

## No accumulation over 200 slabs

64², 200 slabs (beam power x0.37, waist x1.49 over the run), truth every 5th slab:

| Slabs | apps float64 / float32 / float64 + float32 history (means) | $\chi$ vs truth float64 | float32 | float64 + float32 history |
|---|---|---|---|---|
| 3-49 | 45.4 / 46.4 / 46.0 | 3.4e-6-8.3e-6 | 4.2e-6-1.21e-5 | 3.8e-6-1.19e-5 |
| 50-99 | 51.4 / 62.5 / 55.7 | 4.1e-6-1.15e-5 | 2.4e-6-7.2e-6 | 2.9e-6-9.7e-6 |
| 100-149 | 51.3 / 65.9 / 63.7 | 3.5e-6-9.3e-6 | 2.6e-6-6.5e-6 | 2.3e-6-6.8e-6 |
| 150-199 | 61.1 / 65.2 / 64.7 | 2.3e-6-7.4e-6 | 2.2e-6-7.6e-6 | 2.3e-6-5.8e-6 |

Each slab is solved to atol from its start, so a start error is removed, not carried: the
float32 error stays in float64's band and ends lower than it starts. Float32 and float64 drift
apart by up to 1.7e-5 because the two marches stop at different points inside the tolerance;
float64 with float32 history drifts as much (1.5e-5). The 2-29 % more applications of the float32
march come with that drift (float64 with float32 history: 1-24 %; the same $r_0$, 3.0-4.0e-5),
not with a float32 floor. The beam is prescribed here: the feedback of $\chi$ on the field in an
NLSE march is not modelled (a 1e-5 error enters the field the same way at float64 and 1e-5).

## Certified float32 solve

Float32 on the device for everything, $r_0$ included, GMRES to $S \cdot \mathrm{atol}$ on its
formed residual; then the host computes one float64 true residual per class; a class above atol
gets a float32 correction pass from that float64 residual and a new check. A float32 $r_0$ already
below atol is checked in float64 before it is accepted.

$S = 1$, chunked dots, 7-slab marches (6 for 64² and the vortex pair):

| Window | float64 checks per slab | refinement passes | float32 apps per slab (float64 solve) | true residual | $\chi$ vs f64 | $\chi$ vs truth (float64's) |
|---|---|---|---|---|---|---|
| 64² | 19 | 0 of 114 class solves | 149, 100, 57, 38, 40, 40 (the same) | 5.7e-6-9.9e-6 | 1.4e-7-2.7e-7 | |
| 128² | 19 | 0 of 133 | 149, 100, 57, 37, 40, 40, 37 (149, 100, 57, 36, 40, 40, 38) | 5.7e-6-9.9e-6 | 1.9e-7-3.8e-7 | 7.78e-6 (7.56e-6), 9.29e-6 (9.34e-6) |
| 256² | 19 | 0 of 133 | 149, 100, 57, 38, 38, 36, 38 (149, 100, 57, 38, 37, 37, 38) | 5.7e-6-9.9e-6 | 2.5e-7-4.5e-7 | 8.31e-6 (8.21e-6), 9.7e-6 (9.56e-6) |
| 512² | 19 | 0 of 133 | 149, 100, 57, 35, 40, 38, 37 (149, 100, 57, 35, 40, 38, 36) | 5.8e-6-9.9e-6 | 2.3e-7-7.3e-7 | |
| 256², vortex pair (slabs 3-5) | 19 | 0 of 57 | 133-148 (the same) | 9.9e-6-1.0e-5 | 2.0e-7-2.3e-7; core 1.2e-6-1.6e-6 of its contrast | core 1.53e-4-2.28e-4 (1.53e-4-2.27e-4) |
| 64², 200 slabs (prescribed beam as above) | 19 | 1 of 3800 (slab 144, one class, one pass) | means 46-66 (45-61) | $\le 1.0\times10^{-5}$ | up to 2.2e-5 (march drift, as float32 above) | |

- All but one of 4370 class solves passed the first float64 check: the float32 formed residual is the float64 one to
  2.2e-8, so a check can fail only for a class that stops within 2.2e-8 of atol.
- $S = 0.5$ (inner solve to half the tolerance) also needs no pass and costs 0-11 % more float32
  applications (64², 128², 256²): no use.
- Float64 work left: one application per class and slab, 19 per slab whatever the start; float32
  work: the float64 solve's own count.

Nominal bytes of one application (`stage_bytes` in `benchmarks/bench_slab_stages.py`; float32
halves every real and complex):

| Window | float64 | float32 | float64 slab, warm (cold) | certified float32 slab, warm: float64 + float32 (cold) |
|---|---|---|---|---|
| 256² | 80.5 MB | 40.5 MB | 3.0 GB (12.0 GB) | 1.53 GB + 1.5 GB (1.53 GB + 6.0 GB) |
| 512² | 311 MB | 157 MB | 10.9-12.4 GB (46 GB) | 5.9 GB + 5.5-6.3 GB (5.9 GB + 23 GB) |

## Recommendation

One scheme for both GPUs, none for the CPU.

**Metal and CUDA: certified float32.**
- Device, float32: the operator (tables, preconditioner, pumping, rfft2, multiplier, irfft2),
  $r_0 = b - A\delta_0$, the Arnoldi basis, the deviation and its history. Dots and norms in
  float32 partial sums of at most 8192 entries, combined in float64 (the native CPU's
  `SWEEP_CHUNK`). No TF32 or other reduced-mantissa matrix unit; in JAX,
  `jax_default_matmul_precision = "highest"`.
- Host, float64: Givens rotations, back substitution, residual coefficients (as now).
- Stopping rule per class $v$: GMRES stops when its formed residual
  $\rho_v = \lVert r_0 - V_{k+1}\bar H_k y_k\rVert \le \mathrm{tol}\,\lVert b_v\rVert$; then one float64
  true residual $r_v = b_v - A\,\delta_v$ (float64 operator, $\delta_v$ promoted). If
  $\lVert r_v\rVert \le \mathrm{tol}\,\lVert b_v\rVert$ the class is done. Otherwise solve
  $AMe = r_v/\lVert r_v\rVert$ in float32 to $\mathrm{tol}\,\lVert b_v\rVert/\lVert r_v\rVert$, set
  $\delta_v \mathrel{+}= \lVert r_v\rVert\,Me$, and check again; after 3 passes raise as
  `_converged` does. A float32 $r_0$ already below the tolerance still gets the float64 check.
- `SlabState.residual`: $\max_v \lVert r_v\rVert / \lVert b_v\rVert$ of the float64 checks, so a
  true float64 residual, never a float32 estimate.
- Cost per slab: 19 float64 applications (one per class; Metal: on the CPU; CUDA: on the device,
  where float64 runs at 1/64 of float32) and the float64 solve's count of float32 applications.
  Measured: 1 refinement pass in 4370 class solves at 64²-512² (570 on the short marches and the
  vortex plane, 3800 on the 200-slab march).
- Alternative if the float64 check on the Mac CPU dominates a Metal slab (19 CPU applications
  against ~38 of a CPU-only warm slab): stop on $\rho_v \le \mathrm{tol}\,\lVert b_v\rVert - 2\times10^{-7}\lVert b_v\rVert$
  (the margin is 9x the largest gap measured with chunked dots, 3x with BLAS dots) and check one
  class per slab in float64, in turn. Not certified per slab; no float64 work beyond 1 application.

**CPU: keep float64.** Certified float32 moves the same bytes as the float64 solve on a warm slab
(256²: 1.53 GB float64 + 1.5 GB float32 against 3.0 GB) and gains only on cold slabs; without
certification the gain is at most 2x on bandwidth, and the float64 solve stays the reference of
every test at 1e-10.

Tests that pin the scheme (to add with the kernels):
- Every class's float64 true residual $\le$ `SOLVE_TOLERANCE` and `SlabState.residual` equal to
  its maximum (definition), 64² cold slab and a 4-slab march.
- $\chi$ of the certified float32 slab against the float64 native slab at the same tolerance,
  cold slab and a 4-slab march: $\le 2\times10^{-6}$ of $\max|\delta\chi|$ (measured
  $\le 7.3\times10^{-7}$ on the 7-slab marches at 64²-512²; long marches drift apart inside the
  tolerance, see above).
- Floor (catches TF32 and long float32 sums): a cold 128² float32 solve at tolerance 1e-6 reaches
  a float64 true residual $\le 1.1\times10^{-6}$ in at most 1.3x the float64 count (measured 215
  against 181, true 1.02e-6; TF32 stalls at 1.5e-5, a single float32 dot sum takes 2.7x at 512²).
- The tier-2 limits of `docs/reference/tier2-accuracy.md` (no transport against tier 1, dark
  cell) at tolerance 1e-6 in float32: agreement to ~1e-6 instead of 1e-10 (bound not measured).

## Not measured

- No float32 kernel was built or timed (CPU, CUDA or Metal); speed-ups are byte counts.
- The operator floor at 512² (expected to grow like the FFT's, $\log n$); the vortex pair at
  128² and 512²; the field feedback of a real NLSE march; tolerances other than 1e-5 except one
  cold slab at 1e-6 (64², 128²).
- Why the 200-slab float32 march needs 2-29 % more applications than float64 (float64 arithmetic
  with float32 history needs 1-24 % more): keeping the history in float64 is the experiment to run
  before the device stores it in float32.
- $\chi$ against the truth on the 200-slab certified march (only against float64).
