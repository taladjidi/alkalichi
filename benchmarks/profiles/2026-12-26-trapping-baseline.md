# Radiation-trapping closure: baseline with hardware counters (2026-12-26)

Where a slab with radiation trapping spends its time, before any change. A warm radial slab takes 218 to 230 ms on the M3 Max, against 2.2 ms for the same slab without trapping and excitation loss (near resonance 2.6 to 2.7 s against 12 ms, 512² plane 734 ms against 61).

- **Radial grids: the tables, not the solve.** Rebuilding, contracting and copying the trapped tables is 66 % of an evaluation on the M3 Max (78 % near resonance) and 72 % on the Ryzen.
- **Planes: the slab solve and the averages on the photon nodes.** On 512², `slab_solve` is 63 % and `_node_values` 25 % on the M3 Max, 44 % and 41 % on the Ryzen.
- **The GPUs do not help on radial grids and little on planes.** Both of these costs stay on the CPU, and on radial grids the Metal solve is itself slower (35 ms an evaluation against 16, both under a recorder). Radial: 77 ms an evaluation with Metal against 59 to 62 with `native`, 419 with CUDA against 416 to 421. Plane: 196 against 234, and 942 against 1359.
- **A Jacobian refresh** at 256 photon nodes costs 20 s: both cylinder operators (40 ms) are rebuilt for each of the 512 unknowns.

## Configuration

- d218e2e, 87Rb D2, default mesh (10 velocity classes in `radial`, 79 in `near`, 6 in `working` and `plane512`) and tolerance (1e-5), `intensity_max` 1e7 W/m² (not the default), trapped table of 58 intensities (8 a decade) × 21 × 21 Chebyshev nodes, refined to 450 intensities on 65 radii; 64 photon nodes for each hyperfine level unless stated; excitation loss on.
- `radial`: 2048 nodes, 150 °C, −2 GHz from F2_F3p, a 5 W beam of 1 mm radius with an edge of 25 µm. `working`: 150 °C, −2.5 GHz, 5 W, waist 2.23 mm. `near`: 120 °C, −0.5 GHz, 0.5 W, waist 2.23 mm. `plane512`: 512² over 25.4 mm, beam of `working`.
- Warm slabs: the power swings by 10 %, each slab starts from the one before, and the first two are left out (4 slabs remain for `near` and 256 photon nodes, 5 for the plane, 14 or more for the other `native` cases on the Mac). Times are per evaluation of the closure; a slab takes 2 to 17 of them, so compare versions on ms an evaluation and on the number of evaluations.
- Stages are exclusive: a stage's time leaves out the stages it calls, and JAX results are waited for at its end.
- Apple M3 Max, 16 threads, Accelerate; Ryzen 3 4100, 4 cores, 8 threads, RTX 3050, OpenBLAS. One job at a time through each machine's queue, but the machines were not idle: load average over one minute at the start of a run 5.9 to 10.9 on the Mac, 2.7 to 7 on the Ryzen. The two rounds agree within 5 % in ms an evaluation.

## Reference times

M3 Max, nothing instrumented, two rounds:

| Case | ms an evaluation | median ms a warm slab |
|---|---|---|
| radial, `native` | 62.1 / 59.2 | 230 / 218 |
| radial, `native`, 256 photon nodes | 197 / 196 | 793 / 789 |
| radial, `metal` | 77.2 / 77.0 | 269 / 261 |
| radial, `native`, cold start (2 slabs, the compiling one left out) | 85 / 84 | 1691 / 1683 |
| working, `native` | 45.8 / 44.9 | 162 / 158 |
| near, `native` | 388 / 373 | 2716 / 2605 |
| plane512, `native` | 234 / 234 | 735 / 733 |
| plane512, `metal` | 196 / 197 | 588 / 782 |

Ryzen 3 4100 and RTX 3050, ms an evaluation: radial 416 to 421 `native`, 419 `cuda`; plane512 1359 `native`, 942 `cuda`.

Finer tables (M3 Max, radial, `native`): 96 ms an evaluation at 32 intensities a decade, 139 at 64; at 64 the table stages are 88 %.

## CPU, M3 Max

ms an evaluation from timers around the stages; the other columns from `xctrace` CPU Counters in 1 ms bins, each bin given to the stage that fills 98 % of it (cores at 4.05 GHz). The recorder adds 8 to 14 % (radial), 10 to 15 % (near), 27 % (plane). Check: `slab_set_tables`, which has one thread, reads 0.91 to 0.99 core.

| Stage | radial | near | plane512 | cores | slots waiting on memory |
|---|---|---|---|---|---|
| `_contracted` | 18.8 | 148 | 12.2 | 5.3 | 45 % |
| `slab_solve` | 16.0 | 73 | 186 | 7.1 | 23 % |
| `trapped_slice` | 11.1 | 48 | 8.9 | 2.0 | 32 % |
| `slab_set_tables` | 8.0 | 98 | 7.1 | 0.9 | 30 % |
| `_contracted_rows` | 6.9 | 41 | 5.0 | 3.9 | 22 % |
| `_photon_operators` | 3.4 | 7.8 | 1.5 | 5.0 | – |
| `_node_values` | 1.9 | 10 | 74 | 3.1 | 45 % |
| whole evaluation | 67.4 | 429 | 297 | | |

The last two columns are those of `radial`. The first, third, fourth and fifth rows handle the tables.

## CPU, Ryzen 3 4100

ms an evaluation, from `perf_event_open` in the process, no counter multiplexed. The counters add 3 to 9 % (radial) and 4 to 17 % (plane). "DRAM fills" are the cache lines that user code loads from memory: write-backs and the kernel's own traffic are not in them. The triad of this machine reaches about 22 GB/s, reads and writes together.

| Stage | radial | plane512 | cores | IPC | GFLOP/s | DRAM fills, GB/s |
|---|---|---|---|---|---|---|
| `_contracted` | 183 | 76 | 5.0 | 0.58 | 9.4 | 5.3 |
| `slab_solve` | 89 | 631 | 7.0 | 1.47 | 29 | 13.6 |
| `trapped_slice` | 80 | 75 | 3.9 | 0.41 | 0.55 | 8.0 |
| `_contracted_rows` | 29 | 19 | 6.0 | 0.59 | 22 | 11.8 |
| `slab_set_tables` | 29 | 17 | 1.2 | 0.53 | 0 | 8.4 |
| `_photon_operators` | 6.3 | 5.9 | 4.0 | 1.47 | 7.2 | 0.4 |
| `_node_values` | 5.1 | 591 | 2.9 | 0.62 | 2.2 | 6.8 |
| whole evaluation | 442 | 1438 | | | | |

The last four columns are those of `radial`.

- **Fresh memory.** A radial evaluation maps 0.7 GB of new 4 KiB pages (170,000 faults): 30 % of the CPU time of `_contracted` and 40 % of `trapped_slice` is spent in the kernel. On the plane, `_node_values` maps 1.3 GB and spends 66 % there.
- **Memory traffic.** The table stages load 5 to 12 GB/s. On the plane `_node_values` loads 3.5 GB/s, and the solve 11.9 GB/s at 36.8 GFLOP/s. The writes are not counted, so this does not rule out a memory limit: `trapped_slice` waits on a full store queue for 31 % of its cycles.
- **Idle BLAS threads.** 48 % of the user cycles of a radial slab are in the idle loop of the OpenBLAS threads of numpy and scipy (`blas_thread_server`). With `OPENBLAS_NUM_THREADS=1` a radial evaluation takes 354 / 360 ms against 392 / 443 (two alternating rounds), plane512 1361 / 1348 against 1402 / 1367. The cores and IPC above include these threads.

## GPU, M3 Max

Metal counters over the last 400 ms of a warm march, no other process above 2 % of the GPU time.

- **radial:** the GPU is busy 59 % of the time and barely loaded: float32 units at 11 % at most, reads of 52 GB/s at most against a triad of 394. Matrix products take 57 % of the shader time, `arnoldi` 21 %, `block` 15 %. The median dispatch of a kernel lasts 2 to 68 µs (90th percentile up to 141), against a sampling interval of 28 to 50 µs, and the fits are poor (r² mostly 0.1 to 0.5): these counters are an indication only.
- **plane512**, one lane so that dispatches do not overlap: busy 34 % of the time; the slab solve takes 136 of 238 ms.

| Kernel (plane512) | share of shader time | float32 units | read / write, GB/s | highest limiter |
|---|---|---|---|---|
| FFT columns | 31 % | 51 % | 86 / 110 | launch, 90 % |
| `update` | 20 % | 2 % | 249 / 6 | MMU, 18 % |
| FFT rows | 16 % | 38 to 47 % | 51 to 156 / 89 to 118 | launch, 67 to 70 % |
| `dots` | 12 % | 2 % | 303 / 86 | MMU, 55 % |
| `pump` | 12 % | 26 % | 93 / 12 | instruction throughput, 70 % |

## GPU, RTX 3050

`nsys` over a whole run with its cold start, ms an evaluation:

| | wall | kernels | copies | largest kernels |
|---|---|---|---|---|
| radial | 551 | 58.7 | 20.8 (136 MB to the device) | `gemm` 36.9, `arnoldi` 15.4, `pixels` 2.4 |
| plane512 | 1102 | 192 | 24.6 (86 MB to the device, 55 MB back) | FFT columns 77.6, FFT rows 46.5, `update` 13.7, `pump` 12.0, `dots` 9.9 |

On plane512, `_node_values` takes 546 ms of an evaluation (57 %), on the CPU, and the slab solve 195 ms, of which 113 are its setup.

`ncu` (`--clock-control none`) on the launches of one warm evaluation, weighted by duration. SM and memory are ncu's throughputs in percent of their peak:

| Kernel, radial (1477 launches, 57.1 ms) | launches | ms | median, µs | SM | memory | occupancy |
|---|---|---|---|---|---|---|
| `gemm<float>` | 885 | 32.5 | 3.9 | 12 % | 12 % | 14 % |
| `arnoldi<float>` | 168 | 10.1 | 2.1 | 3 % | 15 % | 17 % |
| `gemm<double>` | 15 | 7.7 | 344 | 55 % | 5 % | 16 % |
| `pixels<5, float>` | 177 | 2.6 | 2.4 | 19 % | 25 % | 44 % |

| Kernel, plane512 (826 launches, 188.8 ms) | launches | ms | median, µs | SM | memory | occupancy |
|---|---|---|---|---|---|---|
| FFT columns, float64 | 11 | 49.2 | 4750 | 84 % | 8 % | 32 % |
| FFT columns, float32 | 77 | 24.2 | 314 | 50 % | 60 % | 47 % |
| FFT rows, float64 | 22 | 23.7 | 1150 | 81 % | 15 % | 31 % |
| FFT rows, float32 | 154 | 21.4 | 106 and 172 | 23 to 38 % | 49 to 80 % | 45 % |
| `pump<5, float>` | 71 | 12.9 | 184 | 44 % | 48 % | 70 % |
| `drain<float>` | 71 | 5.0 | 71 | 12 % | 92 % | 87 % |

- **radial:** the kernels are too small to load the GPU. Making them faster would not help much either: they run for 57 of the 419 ms of an evaluation.
- **plane512:** the kernels are well loaded. The float64 FFT passes, those of the float64 residuals, take 73 of the 189 ms, at 80 to 84 % of the peak SM throughput.

## What to change first

1. **The tables.** The pixels of a slab interpolate from 1.3 to 3.0 % of the refined table (of its 29,250 nodes, `radial` 372, `near` 735, `working` 861, `plane512` 865, counted with the slab's lookup rule), and every evaluation rebuilds, contracts and copies all of it. This is the largest cost on radial grids with `native`, `metal` and `cuda`.
2. **`_node_values` on planes:** 25 % of an evaluation on the M3 Max, 41 % on the Ryzen and 57 % with CUDA. On the Ryzen 66 % of its CPU time is in the kernel, while it maps 1.3 GB of fresh pages.
3. **The Jacobian refresh:** both operators rebuilt whole for each unknown.
4. **Idle BLAS threads on Linux:** `OPENBLAS_NUM_THREADS=1` is the workaround today.
