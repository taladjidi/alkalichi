# Tier-2 plane solve on the Mac CPU: the profile's levers, 2026-12-03

Superseded by f20d9ff (default σ_vc 2.5e-17 m²; the runs here are at σ_vc = σ_SE) and 03ce25a, b1bfd48, ac65898 (float32 Krylov basis, operator reuse, padded stride).

The levers of `2026-12-03-tier2-mac.md` ("Levers, ranked by ceiling") as landed in the native CPU
solve, one commit each, with the bench before and after every one and the accuracy of the two that
change results. The box profile (`2026-12-03-tier2-box.md`) added the recycled-start form of
lever 3 and the x86 check of lever 5.

## Configuration

- Mac: MacBook Pro M3 Max, 12 P + 4 E, 48 GB; 16 threads; triad 172 GB/s (`benchmarks/README.md`).
- Box: x86-64 Linux, 8 cores, 8 threads (the box profile's choice), g++, the library's SSE2
  baseline.
- Base 65697c3; `bench_slab_march.py --window W --tolerance 1e-5` at W = 128, 256, 512: V = 19,
  g = 5, restart 30, quadratic start, median of 9 reruns (slabs 3–5 × 3), min–max in brackets.
- Load average (1 min) is given per run: other sessions' jobs ran outside the queue on both
  machines, so a lever's gain is read against the run before it, and only beyond the spread.
- chi between two processes differs by about 6e-16 relative even on one build (FFTW MEASURE plans
  differ run to run): "bitwise" levers are checked within a process (tests) and at that floor.

## Commands

```bash
uv run python benchmarks/bench_slab_march.py --window 512 --tolerance 1e-5   # also 128, 256
```

## Levers and their order

| # | Commit | Lever (profile index) | Results |
|---|---|---|---|
| 01 | `perf(slab): fuse each class's right-hand side into its residual pass` | fuse b into r0 (1) | stopping reference changes |
| 02 | `perf(slab): g = 5 pixel products in 128-bit vectors` | NEON / SSE2 pixel (4) | rounding |
| 03 | `perf(slab): unroll the warm start's rows at G = 5 and 8` | warm_row<5> (6) | rounding |
| 04 | `perf(ballistic): size the box by FFT cost, so 1118 points take 1152` | even box (3) | chi changes (padding) |
| 05 | `perf(slab): keep the Krylov vectors mapped with the slab between solves` | basis kept (7) | bitwise |
| 06 (not landed) | `perf(chi_map): form native starts in buffers a march dropped` | combine reuse (5) | bitwise |

The commits are ordered by ceiling; they were measured in the order 01, 03, 04, 02 (each on the
one before), 05 on 01 + 03 + 04, 06 on top of all. Any one of them can be dropped (variants of 06
for dropping 04 or 05, of 02–06 for dropping 01).

## Mac bench, ms per march slab

| State | 128² | 256² | 512² | load at 512² | sweeps at 512², GB/s |
|---|---|---|---|---|---|
| base | 26.3 (24.0–27.0) | 100.9 (99.2–112.2) | 463.9 (417.9–479.5) | 10–13 | 155 (90 %) |
| + 01 fused rhs | 20.5 (19.1–21.1) | 77.7 (74.3–84.8) | 321.0 (309.3–362.1) | 13–17 | 156 (91 %) |
| + 03 warm_row | 18.9 (18.4–28.8) | 74.0 (70.5–76.7) | 302.3 (293.0–342.3) | 14–15 | 155 (90 %) |
| + 04 box 1152 | 18.6 (17.9–20.2) | 74.0 (71.2–81.2) | 290.0 (283.7–317.3) | 18–24 | 155 (90 %) |
| + 02 vectors | 18.2 (17.0–18.8) | 70.7 (67.9–74.4) | 284.9 (269.7–315.0) | 9–25 | 152 (89 %) |
| + 05 basis kept (on + 04) | 17.2 (16.4–27.6) | 67.5 (64.1–74.7) | 276.9 (268.7–311.2) | 15 | 156 (91 %) |
| all (01–05; 06 does not act in this bench) | 16.0 (15.7–26.6) | 63.2 (62.3–72.9) | 283.3 (265.1–306.2) | 7–10 | 153 (89 %) |

Bandwidth share: the sweeps' DRAM bytes (`sweep_gb`) over their time against the 172 GB/s triad.
At 128² and 256² the Krylov vectors stay in the caches and the same ratio reads 167–228 GB/s.

Per stage at 512², ms: 01 removes the right-hand sides (setup 148 → 48) and the norms of b and the
residual sweep (sweeps 74 → 54); 03 the run-time-g warm start (setup 48 → 29); 04 the odd-length
row transforms (rows 74 → 65, update 56 → 52); 02 the pump in the fill (rows 65 → 55); 05 the
first-touch faults of the 1 GiB basis (update 52 → 45, setup 29 → 26).

Base to the last row: −39 % at 128², −37 % at 256², −39 % at 512². The base ran at load 10–13 and
the last row at 7–10 (the 05 row at 15; their 512² difference is within the spread), so read the
percentages as optimistic by the load difference.

Lever 06 acts outside `ak_slab_solve`, in `chi_map`'s start, so `bench_slab_march.py` (which times
the solve) does not see it. A 12-slab `chi_map` march with the native method, in one process,
reps alternating the recycled starts and new arrays (`START_BUFFERS` set to 0, the base
behaviour), 3 reps each, median of slabs 7–12 (18 slabs each), Mac:

| | 256² | 512² | load |
|---|---|---|---|
| new arrays (base) | 73.3 (69.7–81.7) | 315.5 (290.8–342.4) | 6–11 |
| recycled starts | 73.3 (70.0–82.7) | 314.0 (289.1–331.1) | 6–11 |

Box, same driver (3 reps each at 256², 2 reps of a 10-slab march at 512², 8 threads):

| | 256² | 512² | load |
|---|---|---|---|
| new arrays (base) | 402.9 (393.4–448.0) | 1800.7 (1634.7–1964.2) | 6–8 |
| recycled starts | 390.1 (377.0–415.8) | 1624.1 (1537.2–1725.3) | 6–8 |

On the Mac the first touch of a new start is cheap enough that the lever is under 1 % (−0.5 %
at 512²); on the box it removes −3 % at 256² and −10 % at 512², the start and `munmap` costs
the box profile measured, though the box ranges of the two rows overlap (8 slabs each).

Lever 06 is NOT landed: it gains nothing on the Mac, its box gain is not resolved from the load,
it keeps up to `EXTRAPOLATION_HISTORY` + 2 start buffers with the medium until the medium is
dropped, and its free-buffer check has no lock (two threads marching one medium). The patch is
kept out of the tree; land it with a lock and a measured memory cost if the box CPU matters.

## Box bench (x86-64, 8 threads), ms per march slab

| State | 128² | 256² | 512² | load |
|---|---|---|---|---|
| base | 135.9 (127.5–161.2) | 577.5 (566.3–649.4) | 2753 (2551–2811) | 4–7.6 |
| + 01, 03, 04 | 99.1 (96.9–104.0) | 451.0 (436.0–466.3) | 1960 (1932–2171) | 6.5–7.9 |
| + 02 vectors | 110.2 (107.1–119.2) | 465.1 (445.6–477.9) | 1655 (1581–2040) | 6.9–7.6 |
| all, 01–06 (06 not landed) | 95.1 (92.8–98.5) | 426.3 (423.6–448.5) | 1968 (1687–2091) | 6.1–8.2 |

Lever 02 on x86: GNU vectors of two doubles compile to packed SSE2 (`mulpd` 320 → 478, `mulsd`
595 → 384 in `slab_operator.cpp`). A one-thread micro-benchmark of the pump's pixel work (P =
810 693) gives 11.7 / 11.8 ms scalar against 11.0 / 11.0 ms vector (×1.06–1.07), bitwise equal.
In the bench the box ran at load 6–8 on its 8 cores: stages lever 02 does not touch moved by
up to 30 % between runs (columns 16.6 → 20.0 ms at 128²), and the 512² rows pass is bimodal
(500–890 ms). The rows pass, which holds the pump, went 44.0 → 43.0 ms (128²) and 175.0 → 168.7
(256²). The lever is kept on x86 without dispatch: SSE2 is the x86-64 baseline the library
already targets, and the packed form is no slower anywhere it was measured. An AVX2 path would
need runtime dispatch and is not done.

## Lever 01: the stopping reference

The right-hand side b = G * [m (S − S0) p_th] took one convolution per class, as much as the r0
call. The fused residual is r = G * [m (S − S0) p_th + Q M y] − M y: one convolution, b never
formed. GMRES needs a reference for its relative test that does not need b: a class stops at

  |b − A M y| ≤ tolerance · τ |m (S − S0) p_th|,

the deviation the drive alone builds in one dwell time τ (its norm is summed in the fill, which
forms the drive anyway). The CPU, CUDA and JAX solves stop on this test and report the residual
relative to it. A first variant, the norm of the start's Picard iterate, tightened the test on
warm starts (71 calls to re-solve a converged state instead of 19) and was dropped.

Accuracy at tolerance 1e-5 against a cold 1e-10 solve, max|chi − truth| / max|truth − chi_zero|
per slab (scripts of the record), base → 01, with operator calls:

| March | chi error (e-6), base → 01 | calls, base → 01 |
|---|---|---|
| bench working point, slabs 1–6 | 2.93 → 2.93, 6.97 → 6.05, 2.50 → 2.48, 8.00 → 7.36, 4.37 → 2.73, 6.23 → 5.31 | 149 → 150, 100 → 104, 57 → 57, 35 → 35, 40 → 40, 38 → 36 |
| vortex planes 0–7 (e-5) | 4.30 → 4.30, 4.47 → 4.50, 5.85 → 5.67, 22.1 → 22.2, 4.08 → 4.07, 15.9 → 15.9, 5.31 → 2.83, 2.14 → 2.10 | 215 → 217, 123 → 130, 100 → 101, 74 → 74, 84 → 85, 83 → 84, 88 → 90, 89 → 89 |

The error band holds (max 8.0e-6 → 7.4e-6 on the bench march, 2.21e-4 → 2.22e-4 on the vortex
planes) for 0 to 7 more calls (at most +5.7 %).

## Lever 04: the box size

`_fast_size` (`ballistic.py`) picks the 5-smooth n in [n_min, 2 n_min] of least n² (2.05 log₂ n +
8.5 [n odd]), the FFTW cost per point measured in the Mac profile (odd lengths about 1.4 times dearer at these sizes):
1118 → 1152 at 512² (was 1125); 576 and 288 unchanged at 256² and 128². `plane_grid` applies it
for every method. chi of a cold 1e-10 solve, max|chi − chi_1536| / max|chi_1536 − chi_zero|:

| Case | 1125 | 1152 | 1200 | 1152 against 1125 |
|---|---|---|---|---|
| bench Gaussian | 1.89e-4 | 1.56e-4 | 1.11e-4 | 3.24e-5 |
| vortex plane 0 | 1.93e-4 | 1.60e-4 | 1.14e-4 | 3.31e-5 |

The larger box moves chi towards the 1536 box, by less than the 1125 box's own error.

## Memory

05 keeps (restart + 2) g P float64 with the medium between calls (0.97 GiB at 512²) instead of
mapping and faulting them in per solve.

## Not landed

- Pool spin 20 → 200 µs (fewer wake-ups): 19.5 / 74.2 / 290.1 ms against 18.6 / 74.0 / 290.0, no
  gain.
- Band gather/scatter removal: strided FFTW plans over the whole spectrum, speed per box size and
  rounding unmeasured; no clear design within the session.
- FFTW_PATIENT with wisdom (≈ 5 ms): needs wisdom on disk per machine and FFTW build, with a lock
  and invalidation; a decision for the package.
- Not redone: concurrent classes, 12 threads, r2c, FFTW threads (the Mac profile's "not levers").

## What CUDA must mirror

- 01: the stopping test is already shared (CUDA forms the drive norm in `build_rhs`); CUDA still
  forms b with one convolution per class, which goes when its r0 becomes one convolution of
  d + Q M y.
- 04: nothing; the box rule is in `ballistic.py`.
- 02, 03, 05: CPU only.
