# Radiation-trapping closure: final profile with hardware counters (2026-12-28)

The four backends after the work that followed the [baseline](2026-12-26-trapping-baseline.md). On the M3 Max an evaluation of the closure takes 15.6 ms instead of 60 on a radial grid with `native`, 53 instead of 380 near resonance, and 74 instead of 196 on a 512² plane with `metal`. On the box, 83 ms instead of 420 on a radial grid with `native`, and 178 instead of 942 on the plane with `cuda`.

- **What is left is the slab solve:** 65 to 98 % of an evaluation, in every case on every backend. The tables, 66 to 78 % of a radial evaluation at the baseline, are 10 to 31 % on the M3 Max.
- **On trapped radial grids the CPU of the Mac beats its GPU:** 15.6 ms against 29.4, and 53 against 64 near resonance. Dispatches of a few µs cannot load a GPU. On the box the GPU is ahead by a sixth.
- **Near resonance on a plane the operator calls dominate:** 570 to 690 a solve on the GPUs, against 56 to 88 at the working point.

## Configuration

- Cases, mesh, beams, warm-slab protocol and stage timers are those of the baseline page, with one more case: `nearplane512`, 512² over 25.4 mm with the vapour and beam of `near`.
- Mac: 22c7a8c (1002967 changes there only the first class of a cold slab), M3 Max, 16 threads, macOS, one job at a time (`ts`). Box: 1002967, Ryzen 3 4100 (4 cores, 8 threads) and RTX 3050, one job at a time (`tsp`).
- Stages are exclusive. Means over the warm slabs, 13 for `radial` and `near`, 10 for `plane512`, 3 for `nearplane512` on the Mac; 5 on the box, 2 for `nearplane512` with `native`.

## Times

ms an evaluation, nothing instrumented:

| Case | baseline (d218e2e) | now | ms a warm slab, baseline | now |
|---|---|---|---|---|
| M3 Max, radial, `native` | 62.1 / 59.2 | 15.6 | 230 / 218 | 50 |
| M3 Max, radial, `metal` | 77.2 / 77.0 | 29.4 | 269 / 261 | 86 |
| M3 Max, near, `native` | 388 / 373 | 52.6 | 2716 / 2605 | 190 |
| M3 Max, near, `metal` | – | 63.5 | – | 152 |
| M3 Max, plane512, `native` | 234 / 234 | 144.5 | 735 / 733 | 549 |
| M3 Max, plane512, `metal` | 196 / 197 | 73.8 | 588 / 782 | 192 |
| M3 Max, nearplane512, `metal` | – | 584 | – | 1169 |
| Ryzen, radial, `native` | 416 to 421 | 85 / 82 | – | 237 / 229 |
| Ryzen, near, `native` | – | 223 / 221 | – | 625 / 617 |
| Ryzen, plane512, `native` | 1359 | 583 (5dbd2cc) | – | 1651 |
| Ryzen, nearplane512, `native` | – | 5090 (5dbd2cc, under counters) | – | 10180 |
| RTX 3050, radial, `cuda` | 419 | 70 | – | 196 |
| RTX 3050, plane512, `cuda` | 942 | 178 | – | 428 |
| RTX 3050, nearplane512, `cuda` | – | 1637 | – | 3602 |

The baseline gives medians of a slab, this page means (medians for the Ryzen planes). Without trapping a warm slab takes 11 ms on plane512 and 106 ms on nearplane512 with `metal`.

## CPU, M3 Max

ms an evaluation from the timers; the other columns from `xctrace` CPU Counters in 1 ms bins, each bin given to the stage that fills 98 % of it, for `near`. `nearplane512` was timed under the recorder only (1763 ms an evaluation, 1735 in `slab_solve`).

| Stage | radial | near | plane512 | cores | useful slots | slots waiting on memory | L1 refill, GB/s |
|---|---|---|---|---|---|---|---|
| `slab_solve` | 11.3 | 34.2 | 134.4 | 8.4 | 50 % | 16 % | 547 |
| `contract_rates` | 1.7 | 8.9 | 1.2 | 8.5 | 40 % | 45 % | 424 |
| `slab_set_tables` | 0.2 | 4.3 | < 0.6 | 0.9 | 23 % | 56 % | 83 |
| `trapped_slice` | 0.4 | 3.1 | < 0.6 | 0.9 | 33 % | 16 % | 138 |
| `_photon_operators` | 0.8 | 0.8 | 3.3 | – | – | – | – |
| whole evaluation | 15.6 | 52.6 | 144.5 | | | | |

- `slab_solve` runs 8.1 (radial) to 10.1 cores (nearplane512) and is not limited by memory: 13 to 24 % of the slots wait on it, 44 to 53 % do useful work.
- `slab_set_tables` and `trapped_slice` run on one core. Together they are 14 % of an evaluation near resonance and 4 % on the radial grid.

## CPU, Ryzen 3 4100

`near`, `native`, from `perf_event_open` in the process, no counter multiplexed, before and after e1c21db:

| Stage | ms before | ms after | time in the kernel | cores | IPC | GFLOP/s |
|---|---|---|---|---|---|---|
| `slab_solve` | 174 | 177 | 0 % | 7.5 | 1.8 | 49 |
| `contract_rates` | 75 | 33 | 60 % → 5 % | 3.7 | 2.3 | 30 |
| `trapped_slice` | 17 | 5.2 | 81 % → 29 % | 1.0 | 1.2 | 0.1 |
| `slab_set_tables` | 6.6 | 6.8 | 3 % | 1.0 | 1.4 | 0.7 |

- **Huge pages.** NumPy asks Linux for 2 MB pages, and the kernel zeroed them around the few nodes that a trapped slab writes in its tables. The two tables now take 4 KiB pages: near resonance 285 → 222 ms an evaluation (two rounds each), radial 88.5 → 83.
- **The solve** loads 9.9 (radial) to 15.5 GB/s (near). User cycles (`perf record`): the ground-state matrix products take 57 to 59 % on radial grids; on the plane the FFT, the block preconditioner (12 %) and the pumping (9 %) share it.

## GPU, M3 Max

One lane, so that dispatches do not overlap; counters fitted over the last 400 ms of a warm march.

| Kernel | share, plane512 | share, nearplane512 | float32 units | read / write, GB/s | highest limiter |
|---|---|---|---|---|---|
| `update` | 29 % | 32 % | 2 % | 268 / 3 | last-level cache and MMU, 15 % |
| `dots` | 24 % | 27 % | 1 % | 277 / 85 | MMU, 52 % |
| FFT columns | 22 % | 20 % | 48 % | 88 / 134 | launch, 90 % |
| FFT rows | 11 % | 10 % | 35 to 40 % | 21 to 129 / 92 to 117 | launch, 63 to 66 % |
| `pump` | 9 % | 8 % | 24 % | 91 / 12 | instruction throughput, 67 % |
| `drain` | 3 % | 3 % | 7 % | 261 / 283 | launch, 43 % |

The last three columns are those of `nearplane512` (fit r² 0.56 to 0.97). The Krylov vectors (`update`, `dots`) are now half of the shader time: they move memory and compute almost nothing.

On the radial grid `gemm` takes 56 % of the shader time, `arnoldi` 22 % and `block` 16 %, in dispatches too short for the counters, as at the baseline.

The GPU runs a dispatch 49 % of the recording on `radial`, 60 % on `plane512` and 76 % on `nearplane512`.

## GPU, RTX 3050

`nsys`, last warm slab solve of a run:

| | solve, ms | kernels, ms | launches | copies, ms | largest kernels |
|---|---|---|---|---|---|
| radial | 51.8 | 47.7 | 1310 | 0.6 | `gemm` 26.1, `arnoldi` 11.0, `gemm` float64 4.7 |
| plane512 | 105 | 89.4 | 296 | 4.1 | FFT float64 41.2, chi 11.6, FFT float32 12.4, `pump` 3.8 |
| nearplane512 | 1263 | 1202 | 4301 | 12.1 | FFT float64 523, FFT float32 192, chi 161, `pump` 49 |

`ncu` (`--clock-control none`) on the same launches, weighted by duration, SM and memory in percent of their peak:

| Kernel | launches | ms | median, µs | SM | memory | occupancy |
|---|---|---|---|---|---|---|
| radial, `gemm<float>` | 785 | 30.2 | 3.9 | 12 % | 12 % | 14 % |
| radial, `arnoldi<float>` | 150 | 11.8 | 2.1 | 3 % | 16 % | 17 % |
| radial, `gemm<double>` | 10 | 5.1 | 345 | 55 % | 5 % | 16 % |
| plane512, FFT columns, float64 | 7 | 30.0 | 4760 | 84 % | 8 % | 32 % |
| plane512, chi, float64 | 4 | 12.2 | 3140 | 90 % | 9 % | 49 % |
| plane512, FFT rows, float64 | 14 | 14.3 | 1150 | 81 % | 15 % | 31 % |
| plane512, FFT columns, float32 | 22 | 6.9 | 314 | 50 % | 59 % | 47 % |
| plane512, FFT rows, float32 | 44 | 6.1 | 105 and 173 | 23 to 38 % | 50 to 80 % | 45 % |
| plane512, `pump<5, float>` | 22 | 4.0 | 183 | 44 % | 48 % | 70 % |

- **One float64 residual a class instead of two** (1002967): plane512 211 → 178 ms an evaluation, nearplane512 2031 → 1637. The float64 FFT columns went from 13 launches to 7.
- **The float64 that is left** on plane512 is 15 % of the launches and 66 % of the kernel time (43 of 296, 63 of 95 ms under `ncu`): a float64 pass of FFT columns takes 4.4 ms, a float32 one 0.30.

## Acceptance of the float32 corrections

A class is accepted on its float32 residual plus a margin of 2e-6. Against the float64 residual of the same solution:

| Backend | corrections | largest difference | above their bound |
|---|---|---|---|
| `metal`, trapped 128² and 512² | 15,344 | 7.3e-7 | 0 |
| `cuda`, plane512 and nearplane512 | 3,750 | 5.8e-7 | 0 |

## What is left

1. **Excitation transfer.** It gained nothing: 512² with `metal` takes 279 ms a slab against 293. Its two solves take 217 ms, of which the GPU waits 118 for the float64 residuals that the CPU computes. A slab tolerance of 0.3 instead of 0.1 of the solver's lets the GPU accept most classes: 202 ms against 250, with a largest error on chi of 1.5e-5 against 1.4e-5 after the third slab (1.2e-5 without transfer; march of 30 slabs losing 1 % each). On radial grids the same change gains 5 to 11 % and doubles or triples the error, so it is worth it on planes only. Not measured: a plane near resonance, and CUDA.
2. **Operator calls near resonance on a plane**: they set the time on every backend, and making the kernels faster does not reduce them.
3. **The remaining float64 residual on CUDA**: pairs of float32 numbers could replace it. Not tried.
4. **Choosing the backend.** For trapped radial grids on a Mac, `native` is the fast one.
