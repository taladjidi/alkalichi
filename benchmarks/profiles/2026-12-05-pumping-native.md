# Two-beam pumping table: native per-item kernel and the reflection-reduced table, 2026-12-05

Step 2 of the pumping-table work (step 1: 2026-12-05-pumping-table.md). The per-item stage of
`alkalichi/elimination.py` (S_O factor, D^-1 C, B D^-1, K, generator, rows, Omega = 0 slope)
moves to a batched C++ kernel (`native/cpu/pumping.cpp`, one FFI call per block), and
`fast_split(reduce=True)` drops the -1 reflection block, whose 8 slow coordinates no row and
no thermal part reach. Base f47f7ff; "after" is the patch.

## Configuration

- Table: `build_two_beam_table(423.15, -8e9, 2e9, points_per_decade=4)` (the docs page):
  18 fluid x 28 defect = 504 pairs (459 interior, 45 edge), 17 Doppler classes: 7803
  interior and 765 edge items. Blocks: before (k, n_E, n_O) = (10, 150, 96) and (8, 152, 96);
  after (10, 150, 96) alone.
- Mac: MacBook Pro M3 Max, 16 cores (12 P + 4 E), CPU JAX 0.12.1, Accelerate. The kernel runs
  16 threads (hw.physicalcpu). Load average 3.5-5 from other sessions (given per run).
- Box: Ryzen 3 4100 (Zen 2, 4 cores / 8 threads, 512 KiB L2 per core, 4 MiB L3), CPU JAX,
  XLA_PYTHON_CLIENT_PREALLOCATE=false. The kernel runs 4 threads (distinct core_id). The
  library is built for baseline x86-64 (SSE2, no FMA): no AVX2 dispatch for this kernel.
- Every run went through `ts`/`tsp`. Script: stages.py (before) and stages_after.py (after),
  each stage timed with block_until_ready, minimum of 3 repeats after one warm build.

## Whole build (warm minimum of 3; cold = first call in a fresh process)

| Machine | Before cold | Before warm | After cold | After warm | Warm ratio |
|---|---|---|---|---|---|
| Mac (load 3.8 / 4.8) | 2.294 s | 0.767 s | 1.022 s | 0.513 s | 1.5x |
| Box (load 2.2 / 2.6) | 10.899 s | 4.281 s | 6.004 s | 2.058 s | 2.1x |

Cold drops by more than warm: the native path compiles no node_map (two jitted shapes before).

## Stages (ms, minimum of 3)

| Stage | Mac before | Mac after | Box before | Box after |
|---|---|---|---|---|
| basis | 27.00 | 27.01 | 57.36 | 55.47 |
| superoperators | 336.74 | 340.08 | 1327.85 | 1357.07 |
| fast_split | 43.42 | 32.74 | 181.00 | 131.34 |
| all_class_factors (JAX) | 7.50 | 5.89 | 60.39 | 28.84 |
| edge nodes (765 items) | 47.50 | 12.30 | 353.11 | 78.98 |
| interior nodes (7803 items) | 299.00 | 87.06 | 2228.94 | 353.05 |
| of which kernel, edge | - | 10.89 | - | 46.42 |
| of which kernel, interior | - | 82.34 | - | 339.47 |
| of which pack_factors | - | 0.87 | - | 3.42 |
| sum of stages | 762 | 506 | 4211 | 2007 |

(detunings, rates, velocity_points and ground_block_indices are below 1 ms each.)

The per-item stage goes from 347 to 99 ms on the Mac (3.5x) and from 2582 to 432 ms on the
box (6.0x). build_superoperators is now the largest stage: 67 % of the warm build on both
machines; it is the next lever.

## Roofline of the kernel

FLOP per interior item, closed form with n = n_O = 96, k = 10, L = 2 lines, P = 3 line pairs,
2R = 6 real rows, summed over the steps of pumping.cpp's pumping_item (the dominant terms are
the LU 2n^3/3 = 0.59 M and the four n x n by n x k products and solves, 2n^2 k = 0.18 M each,
then 2 x 2Pn^2 = 0.11 M for the weighted sums of n and q): 1.382 MFLOP per item and block, 10.79 GFLOP for the 7803 interior items (before: two blocks, 2.613 MFLOP, 20.39 GFLOP).

| Machine | Kernel, interior | Rate | Peak | Share |
|---|---|---|---|---|
| Mac, 16 threads | 82.34 ms | 131 GFLOP/s | ~780 on the P cores (12 x 16 FLOP/cycle x 4.05 GHz) | 17 % |
| Box, 4 threads | 339.47 ms | 31.8 GFLOP/s | 262.8 (AVX2 FMA); 65.7 at the SSE2 build's 4 FLOP/cycle | 12 %; 48 % |
| Before, Mac (JAX, 2 blocks) | 299 ms | 68 GFLOP/s | | |
| Before, box (JAX, 2 blocks) | 2229 ms | 9.1 GFLOP/s | | 3.5 % |

Bytes: one class's factors are 73 604 doubles = 589 KB (d_oo, then n and q, 3 each of
96 x 96, are 88 % of it); each item reads them once, 2.3 FLOP per byte. Chunks of 8
consecutive nodes of one class run on one thread (ITEMS_PER_CHUNK), so the factors stay in
L2 on the Mac (16 MB per P cluster); on the box they exceed the 512 KiB L2 and stream from
L3: 7803 x 589 KB / 0.339 s = 13.5 GB/s, far below L3 bandwidth. The kernel is compute-bound,
latency-bound inside the 96 x 96 pivoted LU (step 1's probe: a tuned 96 x 96 LU runs near the
dgetrf rate, 10 GFLOP/s per box core, which 31.8 / 4 = 7.9 approaches).

AVX2 dispatch (added 2026-12-12: PumpingJobAvx2 in native/cpu/pumping.cpp, the items compiled
for AVX2 and FMA) gains 13 to 17 % on the box, not the 4x of the vector width, the kernel
being latency-bound: the two-beam table of the radial fit (32 nodes per decade, fluid to
3e6 and defect to 3e8 W/m^2, 4 threads, second build of a process) takes 31.6 s against
36.4 s with ALKALICHI_CPU_BASELINE=1 (load 4-5), and 33.5 against 40.3 s in an earlier run
(load 5-6). The generator moves by 8.0e-13 of its largest entry, the rows by 6.3e-14.

Threads on the box (same build, Pool::max_threads() = 8 in place of physical_cores() = 4,
one run): kernel interior 314.62 ms against 339.47 ms at 4 threads, edge 43.75 against
46.42 ms; whole warm build 2.288 against 2.058 s. The 8-thread run had load 6.9-8.6 from
jobs outside the queue against 2.6-3.1 for the 4-thread one, so the 7 % kernel gain under
more load does not bound the idle gain; the kernel is 0.36 s of a 2.1 s build either way. The
patch keeps one thread per physical core (the plan in HANDOFF.md); repeat both on an idle
box before revisiting.

## Parity

- native vs JAX node_map, two-beam, RABI = (0, 1e6, 1e8, 1e10) rad/s on both lines (16
  pairs, edges included), 3 classes (-2e10, 0, 3e9 rad/s): 4.0e-13 (generator) and 4.7e-14
  (rows) of max |JAX|.
- native and JAX vs the dense `_two_beam_class` (jvp slope on edges), projected on the kept
  coordinates (generator (G orbit)[reps], rows r orbit): worst 1.5e-12 of max |dense|, both
  reduce settings; SPLIT_RTOL is 1e-11 (tests/test_elimination.py).
- Omega = 0 slope as a limit: readout / Omega at Omega = 1e2 ... 1e6 rad/s minus the slope
  is 2.3e-14, 2.3e-12, 2.3e-10, 2.3e-8, 2.3e-6 of max |slope|: exactly Omega^2 (the
  coherence is odd in Omega). The test checks the ratio 100 between 1e5 and 1e4 within 1 %.

## Tier 1 (two_beam_chi) without _concurrent_nodes

*Removed in the 2026-12-09 debloat: `alkalichi/two_beam_chi.py`, `tests/test_two_beam_chi.py` and
the `threadpoolctl` dependency. The record below is kept as measured.*

`build_two_beam_chi_table(423.15, 2.23e-3, -8e9, 2e9)` (tier 1, 6 nodes per decade) ran its
direct solves (edges with "poles", every node with "direct") in 8 thread chunks through
`_concurrent_nodes` (threadpool_limits(1) on BLAS). With it gone they run in one jitted
lax.map. Script tier1.py, warm minimum of 2 after one cold build, before (f47f7ff) then after
in one queue job.

| Machine | Method | Before | After | Ratio |
|---|---|---|---|---|
| Mac (load 3.5-5, 19 at the end of "before direct") | poles (default) | 9.86 s | 13.44 s | 1.4x slower |
| Mac | direct | 18.30 s | 78.09 s | 4.3x slower |
| Box (load 8-12 outside the queue) | poles | 49.5 s | 104.6 s | 2.1x slower |
| Box | direct | 123.2 s | 1089.8 s | 8.8x slower |

The pumping table no longer needs the threads; tier 1 does. Moving the 8-chunk thread map
into two_beam_chi (`_concurrent_direct`, threadpool_limits(1) kept, threadpoolctl kept as a
dependency) restores it on the Mac: poles 9.90 s, direct 17.80 s (warm minimum, load 8-21
from other sessions); tests/test_two_beam_chi.py passes (13). Not measured on the box.
