# One warm slab of the radial two-beam march on Metal: deep profile (2026-12-12)

What one warm `slab_solve` of the fit's radial pair march spends, on the M3 Max, at tree
38cbf03: Python, the library's host stages, each GPU kernel against the roofline, the round
trips, the float64 check, and what lockstep costs. Nothing is optimised here; the levers at the
end are ranked by ceiling only. Raw output, trimmed:
[2026-12-12-radial-metal-profile.log](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-12-radial-metal-profile.log) (summaries over all
199 warm solves, closed forms, late-slab attribution),
[-stock](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-12-radial-metal-profile-stock.log), [-instr](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-12-radial-metal-profile-instr.log)
and [-passes](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-12-radial-metal-profile-passes.log) (every slab line; the library's `prof`
lines of slabs 3, 100 and 190 only).

## Configuration

- Machine: MacBook Pro M3 Max, 12 P + 4 E cores, 40-core GPU, 48 GB, macOS 27.2. GPU ceilings
  394 GB/s and 12.10 TFLOP/s float32
  ([2026-12-03-metal-kernels.md](2026-12-03-metal-kernels.md)); CPU float64 FMA 52.8–59.8 GFLOP/s
  a thread, 628–681 on 12 threads, triad 172 GB/s on 16
  ([2026-12-03-tier2-mac.md](2026-12-03-tier2-mac.md), `benchmarks/README.md` "Machines").
- Tree 38cbf03, `chi_maps(..., method="metal")` through the swimmer fit's `radial.march`. The
  march is the default-beam pair of
  [2026-12-11-radial-native.md](2026-12-11-radial-native.md), last section: 200 slabs of 1 mm,
  2048 nodes (P = 1858 in the cell), 19 classes × 10 ground states, table 145 × 241,
  tolerance 1e-5, restart 15, 689 operator calls a slab at the warm median. Host passes and the
  float64 check run on 10 threads (`RADIAL_THREADS`, `alkalichi/nonlocal_chi.py:56`).
- Solve geometry (`prof radial`, `prof hodlr` lines): HODLR leaf 512, 2 levels, ranks 30 and 29
  padded to 64 rows on the GPU (`GEMM_ROWS`, `native/metal/radial.cpp:31`); coarse block 29
  pixels (z = 290); 190 field columns padded to 192.
- Load: each run alone in the job queue; 1-minute load at the end of the runs 2.7 (stock1), 6.5
  (stock2), 9.5 (instr1), 4.0 (instr2), 3.7 (passes2), from other sessions' CPU work.

## Method

1. A Python driver wraps `radial.propagate`, `chi_maps`, `metal.slab_solve` and its ctypes call
   with `perf_counter` timers, per slab. "Loop" runs from the start of one slab's half
   propagate to the next one's.
2. An instrumented build (scratch copy, not landed): timers around every sub-stage of
   `ak_metal_slab_solve_from` (setup, `invert_blocks` with thread-summed `dgetrf` / `dgetri`,
   `warm_start`, `run_cycles`, `check_classes` and its HODLR send and receive phases, `correct`,
   `read_chi`), and per GMRES cycle: encode, commit, `GPUStartTime` / `GPUEndTime`, the host
   wait on either side, the number of active classes. It prints one `prof solve` line a solve
   and one `prof cycle` line a cycle (`AK_PROF=1`).
3. A pass mode of the same build (`AK_PROF_PASSES=1`): one compute encoder per dispatch with
   stage-boundary counter samples, giving each dispatch's GPU time. The encoder split costs
   GPU time (26.74 against 24.75 ms a warm solve) and the passes overlap (pass sum / span 1.12),
   so pass mode gives shares and per-dispatch times; the slab totals come from step 2. The pass
   span equals `GPUEndTime − GPUStartTime` within 0.0001 ms over 1066 cycles.
4. Closed forms of flops and bytes per dispatch from the kernel grids (`closed.py` output in the
   main log).

Medians are over warm slabs 2–200 and three windows: 3–20 (early), 91–110 (the costliest) and
181–200 ("late"). Instrumentation overhead: the instrumented build's warm median `slab_solve`,
36.47 and 37.43 ms, sits inside the stock spread of 36.87 and 37.58 ms (and 37.3 and 37.5 ms in
radial-native's last section). The stock warm median `slab_solve` per run:

| Run | Build | Load | March | Warm `slab_solve` | Loop |
|---|---|---|---|---|---|
| stock1 | stock | 2.7 | 9.90 s | 36.87 ms | 44.42 ms |
| stock2 | stock | 6.5 | 10.05 s | 37.58 ms | 45.30 ms |
| instr1 | `AK_PROF` | 9.5 | 9.99 s | 37.43 ms | 45.20 ms |
| instr2 | `AK_PROF` | 4.0 | 9.54 s | 36.47 ms | 43.97 ms |
| passes2 | `AK_PROF_PASSES` | 3.7 | 10.67 s | 41.23 ms | 48.80 ms |

## Stages of a march slab

instr2 medians, ms. The library is 82 % of the late loop, propagation (MLX on the same GPU)
18 %, Python 1 %.

| Stage | 2–200 | 3–20 | 91–110 | 181–200 |
|---|---|---|---|---|
| loop | 43.97 | 27.15 | 58.98 | 41.17 |
| propagate (half + full, MLX) | 7.25 | 7.62 | 7.25 | 7.24 |
| `chi_maps` | 36.72 | 19.61 | 51.48 | 33.82 |
| `slab_solve` | 36.47 | 19.42 | 51.20 | 33.60 |
| library entry | 36.30 | 19.28 | 51.02 | 33.44 |
| operator calls | 689 | 243 | 995.5 | 632.5 |

Python around the call (the driver's rows of the late window): `chi_maps` rest 0.17,
`slab_solve` before and after the call 0.08, `solved_chi` rest 0.05, loop rest 0.01 ms; ctypes
call to library entry ≈ 0.08 ms. About 0.4 ms a slab in all.

### Inside the solve

| Sub-stage (ms) | 2–200 | 3–20 | 91–110 | 181–200 |
|---|---|---|---|---|
| setup | 5.36 | 5.31 | 5.30 | 5.24 |
| · `invert_blocks` (E⁻¹, LAPACK, 19 blocks of 290) | 2.69 | 2.69 | 2.60 | 2.71 |
| · `warm_start` (float64 per pixel) | 1.18 | 1.18 | 1.15 | 1.18 |
| · `finish_prepare` (window inverses; float32 copy 0.13–0.17) | 0.80 | 0.75 | 0.81 | 0.66 |
| · strength, form_start, dwell, fill, lookup | 0.70 | 0.69 | 0.71 | 0.66 |
| `run_cycles` | 26.98 | 9.85 | 41.66 | 24.17 |
| · GPU (`GPUEnd − GPUStart`, summed) | 24.75 | 8.30 | 38.46 | 21.93 |
| · commit to `GPUStart`, summed | 1.23 | 1.06 | 1.51 | 1.03 |
| · · of which the first cycle | 0.61 | 0.63 | 0.60 | 0.56 |
| · `GPUEnd` to return, summed | 0.90 | 0.34 | 1.20 | 0.84 |
| · encode + batch | 0.28 | 0.10 | 0.38 | 0.27 |
| · host between cycles | 0.001 | 0.001 | 0.001 | 0.001 |
| widen | 0.11 | 0.09 | 0.12 | 0.11 |
| float64 check (`certify`) | 3.40 | 3.35 | 3.49 | 3.32 |
| · pump (thread use 0.92) | 0.38 | 0.39 | 0.38 | 0.35 |
| · HODLR sends (thread use 0.98) | 0.40 | 0.39 | 0.40 | 0.39 |
| · HODLR receives (thread use 0.99) | 2.48 | 2.43 | 2.56 | 2.43 |
| · class residuals, buffers | 0.13 | 0.13 | 0.14 | 0.14 |
| corrections (float32 refinement solves) | 0 | 0 | 0 | 0 |
| `read_chi` | 0.63 | 0.63 | 0.64 | 0.61 |
| unattributed | 0.01 | 0.02 | 0.01 | 0.01 |
| GPU busy fraction of the entry | 0.68 | 0.43 | 0.75 | 0.66 |
| round trips (cycles) | 5 | 2 | 8 | 5 |

- No solve of the 199 needed a correction: the float64 check (19 classes every slab) passed
  first time, so its cost is the check itself.
- A late slab spends 11.5 ms of its 33.4 ms with the GPU idle: setup 5.2, check 3.3, round
  trips 1.9, readout 0.6.
- `invert_blocks`: 19 tasks on 10 threads, thread use 0.845 (19/20 = 0.95 at best); thread-summed
  `dgetrf` 8.90 ms, `dgetri` 12.02 ms, block assembly 1.78 ms.
- Per cycle (slab 190 in the -instr log): encode 0.04–0.05 ms of 128 dispatches; commit to
  `GPUStart` 0.55 ms for the first cycle, 0.11–0.12 ms after; `GPUEnd` to return 0.12–0.20 ms.
  Its five cycles had 19, 19, 11, 6 and 1 classes active and took 6.67, 6.10, 5.48, 4.12 and
  0.71 ms of GPU.

## GPU passes

A cycle is one command buffer: 15 Arnoldi steps of 8 dispatches (`radial_block`,
`radial_pixels`, send0, send1, diag, recv0, recv1 GEMMs, `radial_arnoldi`), then `radial_update`,
the residual operator (pixels + 5 GEMMs) and `radial_residual`: 128 dispatches, 135 in cycle 0
(the initial residual). A late slab of 5 cycles has 5 × 128 + 7 = 647. Every step is encoded
for every class; classes that are done return at once.

Per dispatch in cycle 0 (all 19 classes active, all 15 steps run; median of 199 slabs, pass
mode), and the late-slab share of the pass sum (a dispatch with its residual-pass twin):

| Dispatch | µs, cycle 0 | Groups | Late share | ms a late slab | % of the entry |
|---|---|---|---|---|---|
| `radial_arnoldi` (Gram–Schmidt, rotations) | 111.7 | 19 × 1024 threads | 0.218 | 4.78 | 14.3 |
| `radial_block` (E⁻¹ on the coarse block) | 96.2 | 19 | 0.200 | 4.39 | 13.1 |
| send0 GEMM (K 1024) | 68.4 | 6 × 1 × 2 = 12 | 0.170 | 3.73 | 11.2 |
| diag GEMM (K 512) | 62.7 | 6 × 8 × 4 = 192 | 0.146 | 3.20 | 9.6 |
| send1 GEMM (K 512) | 32.4 | 6 × 1 × 4 = 24 | 0.085 | 1.86 | 5.6 |
| `radial_pixels` | 35.9 | P × V threads | 0.070 | 1.54 | 4.6 |
| recv1 GEMM (K 64) | 13.4 | 6 × 8 × 4 | 0.036 | 0.79 | 2.4 |
| recv0 GEMM (K 64) | 12.3 | 6 × 16 × 2 | 0.035 | 0.77 | 2.3 |
| `radial_update` | 206.3 (once a cycle) | 19 | 0.031 | 0.68 | 2.0 |
| `radial_residual` | 26.2 | 19 | 0.006 | 0.13 | 0.4 |

"ms a late slab" is the share times instr2's 21.93 ms of GPU. A full step costs 0.370 ms at
k = 0 and 0.524 ms at k = 14 (the Gram–Schmidt pass grows with k). With one class left, a step
that runs it costs 263 µs and an empty step 35 µs (pass mode).

Storage: every buffer is `MTL::ResourceStorageModeShared` (`native/metal/slab.cpp:350-352`);
there is no blit and no host copy of the states, so no transfer time to attribute.

## Kernels against the roofline

Cycle-0 times per dispatch with all 19 classes active; closed forms in the main log.

| Kernel | Work | Bytes | Rate | Verdict |
|---|---|---|---|---|
| diag GEMM | 201.3 M FMA | 7.34 MB | 6.42 TFLOP/s, 53 % of 12.10 | compute, the only kernel near a roofline |
| send0 GEMM | 25.2 M FMA | 2.20 MB | 0.74 TFLOP/s (6 %), 32 GB/s (8 %) | latency: 12 groups each run K = 1024 serially, on 40 cores |
| send1 GEMM | 25.2 M FMA | 2.29 MB | 1.55 TFLOP/s (13 %), 71 GB/s (18 %) | latency: 24 groups, K = 512 |
| recv0 / recv1 GEMM | 25.2 M FMA each | 3.77 / 3.87 MB | 306 / 289 GB/s (78 / 73 %) | bandwidth (field and conv read and written); below 3 % of the slab |
| `radial_arnoldi` | 15 steps: 657 MB logical, 233 MB compulsory | | 392 GB/s logical (99 %), 139 GB/s compulsory (35 %) | occupancy: one group per class, 19 of 40 cores; the repeated reads hit cache |
| `radial_block` | 1.6 M FMA | 6.39 MB (E⁻¹) | 66 GB/s (17 %) | latency: 19 groups, 290 of 1024 threads busy, a serial loop of 290 |
| `radial_pixels` | 56.5 MFLOP | ≤ 113 MB of table corners | 1.57 TFLOP/s (13 %) | neither: corners shared in cache (113 MB in 35.9 µs would be 3.1 TB/s) |
| `radial_update` | | 30.4 MB | 147 GB/s (37 %) | occupancy, as `radial_arnoldi`; 2 % of the slab |

The five GEMMs of a step are 302 M FMA (604 MFLOP): 49.9 µs at the flop peak, 189.2 µs
measured. The padded ranks (64 rows for 30 and 29) make 0.47 and 0.45 of the send and receive
flops useful.

Host steps above 3 % of the late entry:

| Host step | ms | Work | Rate | Verdict |
|---|---|---|---|---|
| `invert_blocks` | 2.71 | `dgetrf` 309 MFLOP, `dgetri` 618 MFLOP | 34.7 and 51.4 GFLOP/s a thread (peak 52.8–59.8); 345 GFLOP/s on 10 threads | per-thread compute near the peak (`dgetri`); thread use 0.845 |
| check: HODLR receives | 2.43 | 190.0 M FMA | 153 GFLOP/s on 10 threads, 26–29 % of 10 × 52.8–59.8 | neither roofline: factors re-read once per column block of 12 (16 blocks, 142 MB at 49 GB/s, 29 % of 172 GB/s; 14.5 MB compulsory) |
| check: sends | 0.39 | 20.8 M FMA | 105 GFLOP/s, 18–20 % | as receives (1.2 % of the slab) |
| `warm_start` | 1.18 | | | not analysed (3.5 % of the slab): per-pixel float64 LU of each class, 19 tasks on 10 threads |

The check's thread use is 0.98–0.99 of 10 threads: it is not starved of threads, it runs each
thread at a quarter of its FMA rate.

## Calls, cycles and lockstep

Per class, along the cell (instr2 medians of the per-slab max and median):

| Window | Calls a slab | Per-class calls, max / median | Per-class cycles, max / median | Round trips |
|---|---|---|---|---|
| 3–20 | 243 | 24.5 / 12 | 2 / 1 | 2 |
| 91–110 | 995.5 | 118.5 / 46.5 | 8 / 4 | 8 |
| 181–200 | 632.5 | 61.5 / 30 | 5 / 2 | 5 |

Example, slab 190: calls by class 64, 32, 26, 54, 48, 41, 35, 41, 44, 27, 45, 19, 40, 24, 48, 30,
25, 54, 32; cycles 4, 2, 2, 5, 3, 4, 4, 4, 3, 2, 3, 2, 3, 2, 3, 2, 2, 4, 2. The slowest class sets
the number of cycles; the others idle in lockstep.

GPU time by the number of active classes in the cycle (all warm slabs, 1066 cycles):

| Active classes | Cycles | GPU median a cycle | GPU sum |
|---|---|---|---|
| 19 | 248 | 6.58 ms | 1605 ms |
| 10–18 | 215 | 5.64 ms | 1210 ms |
| 2–9 | 443 | 4.68 ms | 1751 ms |
| 1 | 160 | 0.83 ms | 304 ms |

42 % of the GPU time is in cycles with at most 9 classes active. A cycle with 19 classes costs
21.1 µs a class call (cycle 0); a lone class running all its steps costs 261 µs a call, 12×.
Cost of lockstep, as GPU time if every class call cost its slab's cycle-0 rate ("packed"):

| Window | GPU | Packed | Difference |
|---|---|---|---|
| 3–20 | 8.30 ms | 6.34 ms | 1.69 ms |
| 91–110 | 38.46 ms | 20.56 ms | 18.17 ms |
| 181–200 | 21.93 ms | 13.35 ms | 8.55 ms |

Empty steps (no class in them): 8 a slab early, 14 mid and late, 35 µs each.

## Memory

Closed forms (float32, shared storage, main log): Krylov basis 22.6 MB (19 × 16 vectors of
18 580), x, y and drive 4.2 MB, field and conv 3.1 MB, HODLR factors 6.3 MB, sends 0.3 MB,
E⁻¹ 6.4 MB: 43.0 MB for the solve. The float32 generator and its window inverses, sized as the
145 × 241 × 19 × 10 × 10 table, are 531 MB. Process memory was not measured.

## Comparison

CUDA on the RTX 3050: warm median 119.5 ms at 710 calls a slab on the fit-beam pair
([2026-12-12-radial-cuda.md](2026-12-12-radial-cuda.md)); the M3 Max here: 36.5–37.6 ms at 689
(default-beam pair).

## Levers, ranked by ceiling on a late slab

Ceiling: time saved on a late slab (entry 33.44 ms, loop 41.17 ms) if the lever worked
perfectly. The ceilings overlap (levers 1 and 2 both shrink the GPU time, lever 3 hides behind
it). The float64 check of every class stays in every lever; "float32" says what changes in the
device arithmetic, which can only move iteration counts, since every class is still certified
in float64.

| # | Lever | Ceiling | Change needed | float32 consequence |
|---|---|---|---|---|
| 1 | Lockstep and occupancy | 8.55 ms late (18.17 mid, 1.69 early) | GEMM and pixel grids over the active classes' columns only; `radial_arnoldi`, `radial_block` and `radial_update` split over several groups a class, so a lone class fills the GPU | compaction: bitwise; split reductions: summation order, so iteration counts may move |
| 2 | Send GEMMs to diag's rate (split-K, more groups) | 4.72 ms | send0 and send1 run 12 and 24 groups with K = 1024 and 512; a split-K grid with a reduction pass | summation order of the HODLR sends |
| 2b | 32-row rank tiles | up to 3.58 ms (flops of send and receive halve; overlaps 2) | `GEMM_ROWS` tiling for ranks 30 and 29 | bitwise (padding rows are zeros) |
| 3 | Overlap the float64 check with the GPU | 3.32 ms | check each class when it finishes (late: median class done after 2 of 5 cycles) instead of after the last cycle; or block the receives over all 190 columns (factors read once, 142 → 14.5 MB) | none: the check is unchanged |
| 4 | `invert_blocks` | 2.71 ms | reuse the previous slab's E⁻¹ as the preconditioner, or form it on the GPU in float32, or overlap it with `warm_start` | preconditioner only: iteration counts |
| 5 | Round trips | 1.87 ms (first cycle 0.56) | encode two cycles a command buffer (done classes already return), or wait on a shared event | none |
| 6 | `warm_start` | 1.18 ms | per-pixel parallelism or the GPU; it runs 19 class tasks on 10 threads | start only (if moved to float32): iteration counts |
| 7 | Empty steps | 0.49 ms | stop the cycle's later dispatches when no class is left in a step | none |
| — | Propagation (MLX) | 7.24 ms, outside the library | not profiled here | — |

## Not measured

- Hardware counters (occupancy, cache hit rates, ALU use): no Xcode GPU trace or Instruments
  counters; the verdicts rest on closed forms and timings.
- `warm_start` and `read_chi` against the roofline; `radial_pixels`' real table traffic.
- The propagation's internals (MLX), and Python profiling of the fit itself.
- Process memory (RSS) and GPU allocation.
- Which cores run the 10 host threads; GPU clock under this load.
- Correction solves: none occurred in these 199 solves.
- The cold slabs 0 and 1 (no `prof` line), and the fit-beam and fluid-alone marches.

## Reproduce

```bash
git worktree add ../wt/prof 38cbf03 && cd ../wt/prof
SKBUILD_INSTALL_STRIP=false uv sync
ts -L prof-metal-stock -nf -- run.sh "$PWD" stock1             # stock build first
git apply instrument.patch && SKBUILD_INSTALL_STRIP=false uv sync   # after the stock job ends
ts -L prof-metal-instr -nf -- run.sh "$PWD" instr2 AK_PROF=1
ts -L prof-metal-passes -nf -- run.sh "$PWD" passes2 AK_PROF=1 AK_PROF_PASSES=1
python analyze.py .; python closed.py; python late.py
```

`run.sh` runs the driver (`prof.py`) once, a 200-slab march, about 10 s. The driver, the
instrumentation and the three summary scripts are throwaway probes of this record (session
scratch), not part of the repository.
