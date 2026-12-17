# The radial two-beam march on CUDA: profile of a warm slab (2026-12-12)

A profile of one warm slab solve of the fit's coupled two-beam radial march on the box GPU,
`chi_maps(..., method="cuda")`, before any optimisation. It splits a slab into stages and
sub-stages, follows one late slab on the GPU timeline, places each kernel against the roofline
and ranks the levers by the time they could remove. The stage totals and the float64 check's
accuracy are in [2026-12-12-radial-cuda.md](2026-12-12-radial-cuda.md); this record does not
repeat them.

## Configuration

- Tree: 38cbf03, built with `ALKALICHI_CUDA=1 CUDACXX=/usr/local/cuda/bin/nvcc CUDAHOSTCXX=g++-15`
  (CUDA 13.3; Nsight Systems 2026.1.3, Nsight Compute 2026.2.1).
- Machine: RTX 3050 8 GB (20 SMs; 9.1 TFLOPS float32, 0.14 TFLOPS float64, 224 GB/s, as in
  [2026-12-12-radial-cuda.md](2026-12-12-radial-cuda.md)) and Ryzen 3 4100; every run alone in the
  box's job queue. One-minute load average at each run's start and end (the `load` fields of
  the logs): stock 4.75 to 3.50, instrumented 3.54 to 2.62 (no sync) and 2.49 to 2.18 (sync),
  nsys 4.04 to 2.91, ncu 1.47 to 1.67, memory run 1.51 to 1.55.
- The fit-beam pair march of that record: 200 slabs of 1 mm, waist 1.6 mm, order 1.15; 2048
  nodes, 1858 in the cell, leaf 512, two HODLR levels of ranks 30 and 29 padded to 64, 192
  columns (19 classes x 10 populations); coarse block z = 290 per class; table 145 x 241;
  tolerance 1e-5, restart 15; float32 GMRES with the device float64 check.
- "Warm" is the median over slabs 3-20 (early), 90-110 (the peak of the calls) and 180-200
  (late); slab 0 is the cold start.

## Method

- Wall split: a one-off driver (not in the repository) marches the pair and times, per slab,
  the propagation, `solved_chi`, `chi_maps`, the library call and the Python layers around it,
  with the library's `stage_ms` and operator calls. The slab wall is the time between two
  consecutive `solved_chi` starts. Log: [wall](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-12-radial-cuda-profile-wall.log).
- Sub-stages: an instrumented build (not in the repository) puts a mark between every step of
  `solve()`: host milliseconds between marks, each after a `cudaStreamSynchronize` when
  `ALKALICHI_PROF_SYNC` is set, plus NVTX ranges; the same build reports the classes active at
  each lockstep cycle and every class's calls and cycles. Log:
  [substages](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-12-radial-cuda-profile-substages.log).
- Timeline: `nsys --trace=cuda,nvtx,osrt` over all 200 slabs on the instrumented build without
  syncs; the sqlite export is cut per slab by the driver's NVTX range "slab i" (kernels by
  name and grid, copies, API calls, GPU busy and idle, kernels per lockstep cycle). Log:
  [nsys](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-12-radial-cuda-profile-nsys.log), with `nsys stats` of the whole run.
- Kernels: `ncu --clock-control none`, sections SpeedOfLight, Occupancy, LaunchStats,
  MemoryWorkloadAnalysis, on every kernel of slab 4 (519 launches, a warm two-cycle slab),
  metrics weighted by duration so that the near-empty launches of finished classes weigh
  little. Closed forms of flops and bytes in the same log: [ncu](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-12-radial-cuda-profile-ncu.log).
- Device memory: `nvidia-smi` every 50 ms over a 20-slab stock run (end of the nsys log).

Distortion: the slab wall medians are 74.60 / 156.66 / 113.91 ms stock, 73.94 / 158.20 / 113.95
instrumented without sync, 74.58 / 156.89 / 114.02 with syncs and 74.52 / 157.80 / 114.40 under
nsys: within 1 %. Over slabs 3-200 the library's median is 112.77 ms stock, 112.37 and 112.31
instrumented (712 calls). The earlier record's 119.5 ms (710 calls) was measured with a CPU
reference solve between slabs; this run has none.

## Whole slab

| ms (median) | 3-20 | 90-110 | 180-200 |
|---|---|---|---|
| slab wall | 74.60 | 156.66 | 113.91 |
| propagation (`radial.propagate`, 10 + 20 Strang substeps) | 11.04 | 10.84 | 10.83 |
| Python in `chi_maps` outside the library | 1.07 | 1.02 | 1.02 |
| of which `_device_initial` (`cuda.combine` 0.42-0.43) | 0.48 | 0.47 | 0.47 |
| library `_solve_slab` | 62.02 | 144.45 | 101.71 |
| pump (GMRES) | 24.68 | 107.38 | 65.52 |
| float64 check | 5.28 | 5.24 | 5.23 |
| setup | 31.20 | 30.95 | 30.45 |
| readout | 0.72 | 0.71 | 0.71 |
| library minus its stages | 0.05 | 0.05 | 0.05 |
| outside `solved_chi` and the propagation | 0.26 | 0.28 | 0.27 |
| operator calls | 253.5 | 989 | 654 |

The library is 83-92 % of a slab and the pump alone sets the slope along the cell; setup,
check and propagation are flat (about 47 ms together). The "about 34 ms outside" of the earlier
20-slab runs was `_stacked_readout` stacking the 212 MB readout on every slab: slab 0 still pays
it (28.4 ms), and since 80465cf the warm slabs read it from the cache (0.0014 ms).

## Sub-stages

Sync build, medians over slabs 90-110 (ms):

| Stage | Sub-stage | ms |
|---|---|---|
| setup 31.0 | coarse block: form (float64 kernel) | 3.28 |
| | coarse block: cuBLAS getrf, float64, 19 batched | 4.84 |
| | coarse block: cuBLAS getri, float64 | 15.71 |
| | coarse block: narrow to float32 | 0.10 |
| | node inverses on host threads (426 window nodes) | 1.49 |
| | scatter (pack, 6.6 MB upload, scatter kernel) | 2.46 |
| | warm start (19 launches) | 2.44 |
| | dwell time on the host | 0.33 |
| | lookup, strength, dwell copy, index, window nodes, outside, tables, drives, start states | 0.40 |
| pump 107.4 | the cycles' launches and the sync at each cycle's end | 107.31 |
| | phase reads, states, widen | 0.07 |
| check 5.27 | HODLR product in float64 | 4.64 |
| | pump, residual, upload, norms | 0.63 |
| readout 0.71 | chi kernel, copy | 0.71 |

Lockstep cycles at the peak: 8 per slab (129 operator passes), 0.88 ms per pass; 40 % of the
class-passes do work (calls / (passes x 19) = 0.402), the rest are launches the finished
classes skip.

## Timeline of slab 100

Slab 100 (850 calls, 6 cycles; active classes per cycle 19, 18, 12, 9, 5, 1): NVTX span
138.28 ms, 903 kernel launches, 130.07 ms of kernels; GPU busy 131.17 ms (94.9 %). Idle 7.11 ms:
0.43 ms before the first and after the last operation, 5.51 ms in the gaps over 100 us (the
largest 2.39 and 0.93 ms; setup's host work spans them: node inverses 1.41 ms and scatter
2.49 ms of host time in this slab) and 1.17 ms in the other 900-odd gaps (median 0.6 us).

| Step | Launches | GPU ms | Share of the span |
|---|---|---|---|
| pump: 6 cycles of 128 launches (+7 for the first residual) | 775 | 87.85 | 63.5 % |
| setup: getri, getrf, form block, narrow | 4 | 23.89 | 17.3 % |
| setup: warm start, drive, lookup, strength, scatter | 23 | 2.68 | 1.9 % |
| propagation: cuBLAS complex64 gemv, cupy add and multiply | 90 | 9.57 | 6.9 % |
| check: float64 HODLR (5 GEMMs), pump, residual, widen | 8 | 5.24 | 3.8 % |
| readout: chi kernel | 2 | 0.66 | 0.5 % |
| start: combine | 1 | 0.19 | 0.1 % |
| copies: host to device 8 pageable (6.6 MB) and 6 pinned (0.2 MB); 16 back, 0.24 MB; 1 memset | 31 | 1.11 | 0.8 % |

Per cycle the kernels take 22.44, 19.36, 16.33, 15.06, 12.85 and 1.80 ms; the host enqueues a
cycle in 0.55-0.60 ms, so the GPU never waits for launches. Cycle 0 (19 classes, 17 passes):
GEMMs 8.75, Arnoldi 6.35, pixels 5.96, coarse block apply 0.94, update 0.25, residual 0.18 ms.
API time is waits: `cudaMemcpy2DAsync` 85.1 ms (the phase reads at each cycle's end),
`cudaMemcpyAsync` 24.9 ms (waiting on getri and the check), `cudaLaunchKernel` 3.1 ms for 843
launches.

## Kernels against the roofline

Slab 100 times from nsys; ncu from slab 4 (duration-weighted %); closed forms in the ncu log.

| Kernel (grid) | Slab 100 ms (launches) | Closed form | Measured | ncu | Verdict |
|---|---|---|---|---|---|
| Arnoldi, one block per class (19) | 27.35 (90) | 4n(2k+12) B per class-step, n = 18 580: 1.48 GB, 6.6 ms | 4.1x the roof | DRAM 33 %, SM 3.9 %, occupancy 16.6 %, 0.16 waves | latency: one SM per class |
| HODLR GEMM f32, diagonal and level-2 receive (6,8,4) | 14.46 (194) | diagonal 403 MFLOP, 7.3 MB: 44 us | 191 us = 2.1 TFLOPS (23 %) | SM 46 %, L1 47 %, DRAM 24 %, occupancy 46 % of 67 % (64 registers), 1.2 waves | latency: shared-memory tile, one wave and a tail |
| HODLR GEMM f32, level-1 send (6,1,2) | 13.85 (97) | 50 MFLOP, 2.2 MB: 10 us | 165 us whatever the active classes | SM 5.5 %, DRAM 6.2 %, occupancy 8 %, 0.07 waves | latency: 12 blocks walk k = 1024 |
| HODLR GEMM f32, level-2 send (6,1,4) | 7.01 (97) | 50 MFLOP, 2.3 MB: 10 us | 85 us | SM 10.6 %, DRAM 11.4 %, 0.15 waves | latency: 24 blocks walk k = 512 |
| pixels (8,19) | 16.83 (97) | vectors 0.30 MB per class-pass; node tables re-read | 2.26 MB per class-pass from DRAM | DRAM 51 %, L1 hit 80 %, SM 20 %, occupancy 68 % | memory: half the DRAM peak |
| cuBLAS getri, float64 (19) | 15.71 (1) | 618 MFLOP: 4.4 ms at the f64 peak | 39 GFLOP/s (28 %) | SM 50 %, DRAM 17 %, occupancy 8 % | float64 pipe, one block per matrix |
| cuBLAS complex64 gemv (512,1,2), propagation | 9.49 (30) | 67.1 MB: 300 us | 316.5 us = 212 GB/s | DRAM 96.4 % | bandwidth, at the roof |
| cuBLAS getrf, float64 (19) | 4.82 (1) | 309 MFLOP: 2.2 ms | 64 GFLOP/s (46 %) | SM 54 %, occupancy 8 % | float64 pipe |
| HODLR GEMM f64, check (5 grids) | 4.64 (5) | 604 MFLOP: 4.3 ms | 0.13 TFLOPS | SM 94 % (diagonal) | float64 compute, at the roof |
| coarse block apply (19) | 4.22 (90) | E^-1 336 kB per class-step: 258 MB, 1.15 ms | 3.7x the roof | DRAM 38 %, 0.16 waves | latency: one SM per class |
| form block, float64 (290,19) | 3.27 (1) | | | SM 84 % | float64 compute |
| warm start (8), x19 | 2.42 (19) | | 127 us each | DRAM 25 %, SM 24 %, 0.10 waves | latency: 8 blocks per launch |

The float32 HODLR pass is 604 MFLOP and about 19 MB: 66 us at the float32 peak, 84 us at the
bandwidth. With every class active, a pass takes 515 us of GEMMs (cycle 0 above), six times
that. The two send GEMMs alone cost 250 us a pass however many classes remain.

## Copies

Slab 100: 14 host-to-device copies, 6.8 MB (8 from pageable memory, 6.6 MB, at 6.6 GB/s; 6
pinned, 0.2 MB), 16 device-to-host into pageable memory, 0.24 MB (the phases after each cycle,
the norms, chi), one 3.1 MB memset: 1.11 ms of copy engine time, 0.8 % of the slab. The
pageable uploads are setup's scatter; their host side is inside its 2.46 ms. Over the 200
slabs: 2.6 GB host to device (the largest copy 531 MB, at the start), 48.6 MB back.

## Device memory

Peak `memory.used` 2586 MiB of 8192 over a 20-slab run (221 MiB before it): the CUDA context,
cupy's pool for the propagation and the library's tables and workspace together (the readout
and trace tables are 212 and 53 MB, [2026-12-12-radial-cuda.md](2026-12-12-radial-cuda.md)).
Not split per buffer; 5606 MiB stay free.

## Calls and cycles along the cell

| Slabs | Calls | Lockstep cycles | Slowest class | Mean class |
|---|---|---|---|---|
| 3-20 | 253.5 | 2 | 25 | 13.3 |
| 90-110 | 989 | 8 | 103 | 52.1 |
| 180-200 | 654 | 5 | 61 | 34.4 |

Median calls per 10 slabs: 280, 249, 256, 257, 315, 404, 773, 861, 951, 987, 989, 953, 884,
881, 774, 742, 703, 727, 689, 650, 520; lockstep cycles 2 to 10.5. Each class's median calls
and cycles per range are in the substages log; at the peak the classes take 27 to 66 calls
(2 to 5 cycles) and the slowest sets the lockstep's 8.

The lockstep costs less than its idle class-passes suggest, since finished classes return at
once: at 69.5 us per class-pass (cycle 0 of slab 100), slab 100's 850 calls would take 59.1 ms;
the pump took 87.85 ms. The 28.8 ms between is the per-pass cost that does not shrink as
classes finish: the send GEMMs and the one-block-per-class kernels, levers 2, 3 and 6 below.

## Levers ranked by ceiling

Ceilings on slab 100 (138.3 ms span); each is the kernel time above its roof or the idle time
it would remove. They overlap little except levers 2, 3 and 6 with the lockstep (above).

| # | Lever | Ceiling | What changes | float32 / float64 consequence |
|---|---|---|---|---|
| 1 | Coarse block in float32 (form, getrf, getri) or kept as LU factors (no getri) | 23.7 ms (17 %): getri 15.71 + getrf 4.82 + form 3.27, minus 0.1 ms at the float32 peak; LU without getri: 15.7 ms less the triangular solves per Arnoldi step (not measured) | `form_block_kernel`, the cuBLAS batch and `block_kernel`/`update_kernel` | the inverse only preconditions: its float32 error (about cond(E) x 6e-8) may cost calls, not accuracy; the float64 check is unchanged |
| 2 | Arnoldi over many blocks per class (split the vectors, reduce the dots in a second pass) | 20.7 ms (15 %): 27.35 to the 6.6 ms bandwidth roof | `arnoldi_kernel` | same classical Gram-Schmidt in float32, sums reordered |
| 3 | Send GEMMs over more blocks (split-K over k = 1024 and 512, or a batched cuBLAS SGEMM) | 19 ms (14 %): 20.86 ms for 97 passes to 2 x 10 us a pass | `gemm_kernel` for the send levels | sums reordered in float32 |
| 4 | Pixels at the DRAM roof (coalesced field rows; node matrices blended once per slab) | 8.2 ms (6 %) with today's bytes; more with fewer table bytes | `pixels_kernel` and its tables | none; a float16 table would change the operator |
| 5 | Diagonal GEMM at 70 % of the float32 peak (larger tiles, double buffering or cuBLAS) | 7.2 ms (5 %): the (6,8,4) grid's 14.46 ms less 97 level-2 receives at 37.7 us leave 10.8 ms of diagonal at 2.1 TFLOPS; at 70 %, 3.5 ms | `gemm_kernel` diagonal | none in float32; TF32 tensor cores (4x more) round to 10 bits, the kind of inexact Krylov the tier-2 record saw stall ([2026-12-03-tier2-box.md](2026-12-03-tier2-box.md), GPU levers) |
| 6 | Host work of setup off the GPU's path (node inverses on the GPU, or during the previous slab's propagation) | 5.5 ms (4 %): the 8 idle gaps over 100 us | `finish_prepare`, `scatter_window` | none (same float64 inverses) |
| 7 | Coarse block apply and update over many blocks | 4 ms (3 %): 4.22 + 1.22 ms against the apply's 1.15 ms roof and an update of similar bytes | `block_kernel`, `update_kernel` | none |
| 8 | Warm start in one launch over (8, 19) | 2.3 ms (1.7 %) | `warm_start` | none |
| 9 | CUDA graphs or fewer launches | 1.2 ms (0.8 %): the gaps under 100 us | the cycle's 128 launches | none |
| 10 | Float64 check HODLR | 0 at native float64: at the roof (SM 94 %) | | only emulated double (float-float) would go faster, which changes the check; not proposed |
| 11 | Propagation gemv | 0 at 212 GB/s (96 %) | | only fewer bytes (complex32 matrices, or the transform's structure); the first changes the propagation's accuracy, outside the solver |

Levers 1 to 9 together bound a late slab at about 47 ms of 138 (the M3 Max: 37.4 ms,
[2026-12-12-radial-cuda.md](2026-12-12-radial-cuda.md)); levers 2, 3 and 7 also cut the
lockstep's fixed cost per pass, which is what grows with the cycles along the cell.

## Not measured

- No lever was prototyped: every ceiling is a kernel's time against its roof or an idle gap.
- ncu ran on slab 4 (two cycles); its percentages are applied to slab 100's kernels by name.
  The Arnoldi closed form takes a mean Krylov index of 7.
- The float32 or stale coarse block's effect on operator calls, and the cost of triangular
  solves in place of E^-1.
- The host side by perf (node inverses, Python), and the osrt trace beyond the gaps.
- Device memory per buffer; clocks and power (ncu ran with `--clock-control none`).

## Reproduce

The driver and the instrumentation are one-off and not in the repository. On the box, from a
checkout of 38cbf03 built with CUDA (`uv sync` with the environment above), with the driver
saved as `prof_radial_cuda.py` (the beam from `WAIST`, `ORDER`):

```bash
export ALKALICHI_CUDA=1 CUDACXX=/usr/local/cuda/bin/nvcc CUDAHOSTCXX=g++-15 \
  XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cpu WAIST=1.6e-3 ORDER=1.15
# Wall split and stage_ms per slab (stock or instrumented library; ALKALICHI_PROF=file adds
# the sub-stage line per slab, ALKALICHI_PROF_SYNC=1 a sync at every mark)
uv run --no-sync --with cupy-cuda13x python prof_radial_cuda.py 200
# Timeline of the whole march, then the sqlite cut per slab
nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none -o nsys200 \
  uv run --no-sync --with cupy-cuda13x python prof_radial_cuda.py 200
nsys export --type sqlite -o nsys200.sqlite nsys200.nsys-rep
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_api_sum,nvtx_sum \
  --format csv -o nsys200_stats nsys200.sqlite
# Every kernel of slab 4 (about 200 s)
ncu --clock-control none --section SpeedOfLight --section Occupancy --section LaunchStats \
  --section MemoryWorkloadAnalysis --nvtx --nvtx-include "slab 4/" -o ncu4 \
  uv run --no-sync --with cupy-cuda13x python prof_radial_cuda.py 5
LC_ALL=C ncu -i ncu4.ncu-rep --csv --page details > ncu4.csv
```

nsys on this box kept running after the march ended (its launcher defunct); stopping the
`nsys profile` process wrote the report.
