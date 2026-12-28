# Benchmarks

Timing and precision scripts for the χ(I) table. Every result below names its
configuration; rerun a script before quoting a number, and time under the machine's
timing lock so two runs never share the cores. The tier-2 times were measured at
σ_vc = σ_SE or 2.5e-17 m², as each section says; only
[defaults](profiles/2026-12-23-defaults.md), the profiles of 2026-12-22 and the 2026-12-16 section of
[krylov-f32](profiles/2026-12-05-krylov-f32.md) are at the default
from 2026-12-16, 1.0e-18 m².

| Script | Measures |
|---|---|
| `bench_table.py` | wall time of `build_chi_table`, tracing and compilation included, as one JSON line |
| `bench_trapped_table.py` | wall time of `build_trapped_table`, first call and repeats, and the process's peak memory, as one JSON line |
| `bench_stages.py` | native pole setup (`ak_poles`) and `ak_table` apart, setup GFLOP/s from a closed form, as one JSON line |
| `bench_slab_stages.py` | one tier-2 slab cold and warm, its stages on one velocity class (ms, GFLOP/s, GB/s) and memory peaks, as one JSON line |
| `prof_cuda_slab.py` | one cold and one warm CUDA slab solve for `ncu` per-kernel profiling: wall s, operator calls, residual and stage ms, one JSON line per solve |
| `bench_slab_march.py` | operator calls and wall time of tier-2 march slabs cold and from each initial guess `chi_map` builds, as one JSON line |
| `bench_slab_gmres.py` | operator calls per velocity class of one cold tier-2 slab under the JAX GMRES, per preconditioner, as one JSON line |
| `bench_slab_native.py` | native slab operator `ak_slab_apply` of one class, ms and GB/s per pass, against the JAX matvec, as one JSON line |
| `bench_slab_fine.py` | cost of `chi_map` on an intensity finer than the window: the coarse solve and the fine readout, as one JSON line |
| `bench_reference.py` | wall time and χ(r) of one tier-3 slab (`relax_slab`) beside tier 2's `chi_map`, configuration as JSON |
| `bench_reference_beams.py` | wall time and χ(r) of both beams of one two-beam tier-3 slab (fluid D2 + defect D1, small cell) beside tier 2's `chi_maps`, configuration as JSON |
| `bench_two_beam.py` | wall time of batched steady-state solves, one beam and two beams, by sector size N, one JSON line per configuration |
| `bench_trajectory.py` | tier 3's internal evolution (`trajectory.advance`): atom-steps/s and step error, as one JSON line |
| `bench_transport.py` | tier 3's atom transport (`transport.advance`): atom-steps/s, as one JSON line |
| `precision.py` | "mixed" against "float64" on the direct method: max \|δχ\|, max relative error, χ(0) and phase error |
| `peak.c` | CPU f64 FMA peak and STREAM triad bandwidth, pthreads |
| `gpupeak.cu` | GPU f64 and f32 FMA peak and triad bandwidth |
| `pixel_product.cpp` | the two-axis pixel product (`matvec_bilinear`, g = 10) single-threaded: production loop against unrolled, local accumulators, vector registers (4 + 4 + 2 doubles) and pairs, by table size and access pattern, ns per pixel and GFLOP/s as JSON lines |

```sh
uv run python benchmarks/bench_table.py --devices 16
uv run python benchmarks/bench_table.py --backend cuda
uv run python benchmarks/bench_trapped_table.py --detuning=-0.25e9
uv run python benchmarks/precision.py --devices 16
uv run python benchmarks/bench_stages.py --detuning=0 --threads 16 --peak-gflops 700
clang -O3 -march=native -pthread -o peak benchmarks/peak.c && ./peak 16
nvcc -ccbin g++-15 -O3 -arch=sm_86 -o gpupeak benchmarks/gpupeak.cu && ./gpupeak  # CUDA 13.3 rejects gcc 16
c++ -std=c++20 -O3 -fno-math-errno -ffp-contract=fast -Inative/cpu -Inative/include -o pixel_product benchmarks/pixel_product.cpp && ./pixel_product  # the package's flags (add -mcpu=apple-m1 on the Mac)
c++ -std=c++20 -O3 -fno-math-errno -ffp-contract=fast -mavx2 -mfma -Inative/cpu -Inative/include -o pixel_product_avx2 benchmarks/pixel_product.cpp && ./pixel_product_avx2  # x86_64: AVX2 + FMA
```

## Machines

| Name | Hardware | Software |
|---|---|---|
| Mac | Apple M3 Max, 12 P + 4 E cores, 48 GB | macOS 27.2.1, jax 0.12.1, 0.12.2 from 2026-12-21, LAPACK from scipy (Accelerate) |
| box CPU | AMD Ryzen 3 4100 (Zen 2, AVX2), 4 cores / 8 threads, L3 4 MiB | jax 0.12.1, 0.12.2 from 2026-12-21, scipy-openblas 0.3.31.dev (DYNAMIC_ARCH) |
| box GPU | NVIDIA RTX 3050 (sm_86, 20 SMs, 8 GB) | driver 620.70.10, CUDA 13.3, jax 0.12.1, 0.12.2 from 2026-12-21 |

Peaks (`peak.c`, `gpupeak.cu`), 2026-12-03, `peak.c` as fixed that day, three runs per row
through each machine's job queue: Mac (Apple clang 21.0.0, load average 3.7–4.0 at the start)
f64 52.8–59.8 GFLOP/s on 1 thread, 628–681 on 12, 694–709 on 16, triad 172 GB/s on 16; box CPU
(clang 22.1.8 `-O3 -march=native`, queue empty, load average 1.5–1.7) f64 65.1 GFLOP/s on 1
thread, 243–260 on 4, 250–261 on 8, triad 21.4–22.1 GB/s on 8; box GPU (nvcc with
g++ 15 as host, queue empty, GPU idle) f64 128–129 GFLOP/s, f32 8104–8106 GFLOP/s, triad
206 GB/s. All 8 FMA chains of `gpupeak.cu` are emitted (`cuobjdump -sass` counts 40 FMA per
kernel, the loop unrolled 5 times), so it has no dropped chain like `peak.c` had; the 130 and
8195 GFLOP/s of an earlier run, used in the sections below, are within 1.2 % of these.

The box ceiling is 262.8 GFLOP/s: 4 cores × 4.107 GHz (`lscpu` maximum; the 1-thread run gives
65.1 / 16 = 4.07 GHz) × 16 flop per cycle (2 FMA pipes × 4 f64 lanes × 2). SMT adds no FMA
pipe, so 8 threads give what 4 do. Until 2026-12-03 `peak.c` started its first accumulator at
0, where `acc + acc * c` keeps it, so the compiler dropped that FMA (11 of the 12 counted were
emitted: 11 `vfmadd` on the box, 22 `fmla` on the Mac) and every peak was 12/11 too high: Mac
557–773 on 16 threads and 58.9 on 1, box 259–284 on 8 (above the ceiling) and 54.9 on 1. The
old box 1-thread run was also slowed by something else (load not recorded): 54.9 × 11/12 = 50.3
against 65.1 today, which is 99 % of the one-core ceiling of 65.7. The fractions of peak in
"Native stages" below are computed against the fixed peaks of this section.

## End-to-end, `bench_table.py`

The owner's cell: Rb87 D2 Zeeman basis (106 × 106 real Liouvillian), T = 423.15 K, w = 2.23 mm,
3073 intensities (512 per decade). Before = commit a50081f; after = this change, defaults
unless stated.

| Machine | Configuration | n_velocity | Wall (s) |
|---|---|---|---|
| Mac | before, −2 GHz | 1061 | 135.68 |
| Mac | after, −2 GHz, 1 device | 21 | 3.79 |
| Mac | after, −2 GHz, 8 devices | 21 | 1.137 |
| Mac | after, −2 GHz, 16 devices | 21 | 1.017 |
| Mac | after, 0 GHz, 16 devices | 1689 | 31.34 |
| box GPU | before, −2 GHz | 1061 | 63.11 |
| box GPU | after, −2 GHz ("mixed", batch 64) | 21 | 5.65 |
| box GPU | after, −2 GHz, `solver="float64"` (batch 64) | 21 | 5.27 |
| box GPU | after, 0 GHz ("mixed", batch 1) | 1689 | 85.35 |
| box GPU | after, 0 GHz, `solver="float64"` (batch 1) | 1689 | 101.24 |
| box CPU | after, −2 GHz, 1 device | 21 | 6.69 |
| box CPU | after, −2 GHz, 8 devices | 21 | 3.62 |
| Mac | 2026-12-02, −2 GHz, 16 devices, `--method direct` (option removed 2026-12-09) | 23 | 0.83 (repeat 0.59) |
| Mac | 2026-12-02, −2 GHz, 16 devices, `--method poles` (default; option removed 2026-12-09) | 23 | 0.25 (repeat 0.001) |

Mac 16 devices: 133× against before. The 2026-12-02 rows ran with `--repeats 2` on a
loaded machine (load average about 10); the repeat reuses the compiled code and, for
"poles", the cached native plan (`native.plan`). Box GPU: 11.2×. Analysis and the solve-only
measurements: `notes/design/performance.md`.

## Native stages, `bench_stages.py`

The owner's cell as above, Schur path, float64, 3073 intensities: sectors ne 29, no 24, ranks
ke = k 17; 1701 classes at 0 GHz, 23 at −2 GHz. Setup = one `ak_poles` call, table = one
`ak_table` call, eval = table − setup; best of `--repeats` warm calls. `setup_flops` was
241822 flop per class (closed form of b854abe; its perf count has no recorded command and the
code it counted is gone: "Flop count" below has today's).
Before = b854abe; after = the interleaved `small_getrs` and the AVX2 Ω evaluation
(`ALKALICHI_CPU_BASELINE=1` times the baseline evaluation on the same build). Mac: Apple clang
21.0.0, `-O3 -fno-math-errno -ffp-contract=fast -mcpu=apple-m1`. Box: GCC 16.2.1, same flags
without `-mcpu`. eval.cpp and eval_avx2.cpp add the CMakeLists.txt fast-math flags. Peak: the fixed
`peak.c` at the same thread count ("Machines": Mac 1 thread 52.8–59.8, 16 threads 694–709; box
1 thread 65.1, 8 threads 250–261 GFLOP/s), measured on 2026-12-03, not alongside the rows.

| Machine | Configuration | Threads | Setup (ms) | Table (ms) | Setup GFLOP/s (of peak) |
|---|---|---|---|---|---|
| Mac | 0 GHz, before | 1 | 72.7 | 121.9 | 5.7 (9.5–10.8 %) |
| Mac | 0 GHz, after | 1 | 65.6 | 114.3 | 6.3 (10.5–11.9 %) |
| Mac | 0 GHz, before | 16 | 5.87 | 9.94 | 70 (9.9–10.1 %) |
| Mac | 0 GHz, after | 16 | 5.23 | 9.31 | 79 (11.1–11.4 %) |
| box CPU | 0 GHz, before | 1 | 126.8 | 256.7 | 3.2 (4.9 %) |
| box CPU | 0 GHz, after | 1 | 119.7 | 175.4 | 3.4 (5.2 %) |
| box CPU | 0 GHz, after, baseline eval | 1 | — | 252.0 | — |
| box CPU | 0 GHz, before | 8 | 26.0 | 54.1 | 15.8 (6.1–6.3 %) |
| box CPU | 0 GHz, after | 8 | 26.7 | 42.0 | 15.4 (5.9–6.2 %) |
| box CPU | 0 GHz, after, baseline eval | 8 | — | 63.7 | — |
| box CPU | −2 GHz, before | 1 | 1.76 | 3.51 | 3.2 |
| box CPU | −2 GHz, after | 1 | 1.69 | 2.41 | 3.3 |
| box CPU | −2 GHz, before | 8 | 0.442 | 0.816 | 12.6 |
| box CPU | −2 GHz, after | 8 | 0.448 | 0.642 | 12.4 |

All rows are to be re-run: both machines were loaded (Mac load average 6–7, box 8 from
another user's job). Mac rows: `--repeats 10`, best of three alternated runs per row. Box rows:
the same two calls from a scratch timer, best of 10 (0 GHz) or 50 (−2 GHz) calls, min over three
alternated rounds; re-run with `bench_stages.py --threads 1|8`. The setup reaches 5–12 % of peak.

Mac re-run of 2026-12-03 (working tree of f48f021, `bench_stages.py --detuning=0|-2.5e9
--threads 1|16`, `--repeats 20`, one run per row, alone in the machine's job queue; the load
average was not recorded), setup / table: 0 GHz 67.2 / 116.4 ms at 1 thread (6.1 GFLOP/s) and
5.35 / 9.48 ms at 16 (77 GFLOP/s); −2.5 GHz (19 classes) 0.75 / 1.31 ms at 1 thread and
0.13 / 0.21 ms at 16. The 0 GHz figures are within 3 % of the "after" rows.

Schur step without LAPACK (2026-12-03, Mac, alone in the job queue, load average 2–3).
`native/cpu/schur.h` (now `schur.cpp`) ports dgehd2 and dlahqr and carries the three rows
[q, Re t, Im t] instead of a k x k Z; the residues then use real arithmetic and one reciprocal
per pair instead of two `__divdc3` divisions. `bench_stages.py --detuning=0`, `--repeats 20`,
best of two alternated runs; setup_flops is 243352 per class after ("Flop count" below) and was 241822 before:

| Configuration | Threads | Setup (ms) | Table (ms) | Setup GFLOP/s (of peak) |
|---|---|---|---|---|
| e3db3b7 | 1 | 65.8 | 114.4 | 6.2 (10.4–11.7 %) |
| schur.h and residues | 1 | 48.4 | 97.9 | 8.5 (14.2–16.1 %) |
| e3db3b7 | 16 | 5.35 | 9.43 | 77 (10.9–11.1 %) |
| schur.h and residues | 16 | 3.90 | 7.97 | 106 (15.0–15.3 %) |

On the box (Ryzen 3 4100, gcc 15, `--detuning=0 --repeats 20`, load 1 to 3, 2026-12-03) the
same change takes the setup from 119.8 to 78.1 ms at 1 thread and from 24.0 to 15.5 ms at 8
(−35 %), and the table from 174.7 to 133.1 ms and from 36.4 to 27.7 ms.

At −2.5 GHz (19 classes, best of 200 calls) the setup went from 0.745 to 0.519 ms at 1
thread and from 0.095 to 0.075 ms at 16. The schur.h step alone (without the residue
change) gave 53.7 / 103.1 ms at 1 thread and 4.39 / 8.47 ms at 16.

### Flop count

`setup_flops` (QR_FLOP 12, PAIR_FLOP 20) is 243352 flop per class at 8a60b7d. A hardware count
of the same code: 2026-12-03, box (Ryzen 3 4100, Linux perf, `fp_ret_sse_avx_ops.all`, which
counts an FMA as 2 flop), 8a60b7d, AVX2 kernels (`avx2_selected` true, `ALKALICHI_CPU_BASELINE`
unset), 1 thread, queue empty, load average 0.6–0.8. Two runs that differ by 100 `ak_poles`
calls, so the import, the plan and the warm-ups cancel:

```bash
for r in 20 120; do
  perf stat -x, -e fp_ret_sse_avx_ops.all uv run --no-sync python benchmarks/bench_stages.py \
    --detuning=0 --threads 1 --repeats $r --setup-only
done
```

(count at 120 − count at 20) / (100 × classes): 242653 flop per class at 0 GHz (1701 classes)
and 245121 at `--detuning=-2.5e9` (19 classes); two rounds of each agreed to 1e-9. The closed
form before (QR_FLOP 10, 231214) was 4.9 % and 6.0 % low; the Hessenberg and Schur steps are
iterative and QR_FLOP 12 absorbs their error: 0.3 % above and 0.7 % below.

## Tier-2 slab stages, `bench_slab_stages.py`

2026-12-02, commit 76843cf plus this script, float64, −2.5 GHz, 5 W, 150 °C, 19 velocity classes
of 8 ground states (before the table kept 5, `--full-table` today; the reduced table is in
"Reflection-reduced table" below), GMRES restart 30, tolerance 1e-6. Plane windows keep 12.8 mm a side (pixel
100, 50, 25 µm); the box covers the cell. One solve takes 236 operator applications cold and 149
warm on every plane size (234 and 147 radial). Mac times are best of 3 with another job running
at times; box times were taken under the timing lock. The boxes are those of 76843cf: a 512²
window of 25 µm took 1125², and takes 1152² since 5f1d1cf (box sized by FFT cost).

```bash
uv run python benchmarks/bench_slab_stages.py --window 256 --pixel 50e-6
uv run python benchmarks/bench_slab_stages.py --radial 2048 --backend cuda
uv run python benchmarks/bench_slab_stages.py --window 512 --pixel 25e-6 --method native
```

"Solver share" is the solve minus its counted operator applications and window inverses, over
the solve: Gram-Schmidt passes, basis column reads and writes, Givens updates and the loop.

| Machine | Grid (box) | Cold, s | Warm, s | Solver share, cold |
|---|---|---|---|---|
| Mac | 128² (288²) | 3.39 | 1.94 | 80 % |
| Mac | 256² (576²) | 12.99 | 7.41 | 82 % |
| Mac | 512² (1125²) | 46.71 | 26.94 | 80 % |
| Mac native | 128² (288²) | 0.349 | 0.195 | 33 % |
| Mac native | 256² (576²) | 1.289 | 0.767 | 34 % |
| Mac native | 512² (1125²) | 4.981 | 2.946 | 32 % |
| Mac | radial 2048, dense | 0.40 | 0.25 | 21 % |
| Mac | radial 2048, hierarchical | 0.158 | 0.099 | |
| box CPU | 128² (288²) | 14.76 | 8.45 | 81 % |
| box CPU | 256² (576²) | 57.82 | 40.44 | 74 % |
| box CPU | radial 2048, dense | 3.24 | 2.03 | 7 % |
| box CPU | radial 2048, hierarchical | 0.514 | 0.326 | |
| box GPU | 128² (288²) | 1.112 | 0.667 | 45 % |
| box GPU | 256² (576²) | 4.844 | 2.892 | 45 % |
| box GPU | radial 2048, dense | 0.313 | 0.189 | 3 % |
| box GPU | radial 2048, hierarchical | 0.121 | 0.069 | |

Native rows: `--method native` (`chi_map`'s default on a plane window and on a radial grid), 16 threads, best of 3 (2 at
512²), load average 13.5-18 from a JAX 512² march on the same Mac; the JAX solve timed beside them
took 4.80 / 2.64 s at 128² (load 15). The native solve takes 198 operator calls cold and 131 warm
(it skips the zero initial residual and keeps M y from the last residual call); "solver share" there
is the vector sweeps over the solve. Rates at 512² cold: operator 32 GB/s, sweeps 105 GB/s, whole
solve 53 GB/s (28 % of 187). Peak RSS 3.25 GiB after the cold solve with two deviations held, against
2.59 GiB closed form plus 0.92 GiB per extra deviation: the Krylov mapping only touches the vectors
the deepest Arnoldi cycle reaches.

### Reflection-reduced table

2026-12-02, e6518ff plus the m → −m reduction, `--method native`, 16 threads, best of 3, same
working point and windows as above. "g" is the populations per class: 5 by default, 8 with
`--full-table`. The Mac was loaded (load average 27–34 on 16 cores, from other jobs), so the
seconds are upper bounds and the 128² pair is inside the noise; the calls and the closed-form
memory are not affected.

```bash
uv run python benchmarks/bench_slab_stages.py --window 256 --pixel 50e-6 --method native [--full-table]
```

| Machine | Grid (box) | g | Cold, s | Cold calls | Warm, s | Warm calls | Memory closed form, GiB | Load average (1 min) |
|---|---|---|---|---|---|---|---|---|
| Mac native | 128² (288²) | 5 | 1.061 | 200 | 0.708 | 131 | 0.102 | 27.1 |
| Mac native | 128² (288²) | 8 | 1.235 | 198 | 0.557 | 131 | 0.163 | 27.1 |
| Mac native | 256² (576²) | 5 | 1.936 | 200 | 1.186 | 131 | 0.406 | 29.2 |
| Mac native | 256² (576²) | 8 | 2.558 | 198 | 1.502 | 131 | 0.650 | 33.2 |
| Box native, 8 threads | 128² (288²) | 5 | 0.489 | 200 | 0.295 | 131 | 0.102 | 1.9 |
| Box native, 8 threads | 128² (288²) | 8 | 0.816 | 198 | 0.517 | 131 | 0.162 | 3.1 |
| Box native, 8 threads | 256² (576²) | 5 | 2.174 | 200 | 1.383 | 131 | 0.406 | 4.0 |
| Box native, 8 threads | 256² (576²) | 8 | 3.457 | 198 | 2.236 | 131 | 0.649 | 5.6 |
| Box native, 8 threads | 512² (1125²) | 5 | 9.859 | 200 | 6.307 | 131 | 1.619 | 6.4 |
| Box native, 8 threads | 512² (1125²) | 8 | 15.64 | 198 | 10.27 | 131 | 2.590 | 7.9 |

The reduction leaves the iteration count as it was (±2 calls) and cuts the per-call bytes and the
memory to about 5/8. The box rows (Ryzen 3 4100, 2026-12-03, d6372c6, `--threads 8 --ceiling 22.5`,
under the timing lock) are the measurement on a machine no other timing shares:
1.59 to 1.67 times faster cold and 1.62 to 1.75 times warm. At 512² cold the reduced solve spends
3.36 s in the vector sweeps, 2.42 s in the column transforms, 1.82 s in the row transforms, 1.55 s in
the update pass and 0.50 s in the setup, and moves its bytes at 76 % of the 22.5 GB/s ceiling (75 %
with 8 populations): the box solve is bandwidth-bound. The operator alone
(`bench_slab_native.py --window 512 --threads 8 --no-jax`) takes 31.0 ms per call with 5
populations (rows 9.7, columns 12.9, update 8.4 ms; 45 % of the ceiling) against 73.5 ms with 8
(14.3, 19.3, 39.9 ms; 30 %). Still to run: 512² on a quiet Mac
(`--window 512 --pixel 25e-6 --method native`, with and without `--full-table`).

The box GPU cannot allocate the 512² solve (XLA asks for 7.57 GiB of 8), in float32 either. In
float32 the true residual stalls at 1.4e-5, above the 1e-6 target, so the solve runs through its
restarts (1940 operator applications at 128²); χ still agrees with float64 to 1.9e-6 of the
largest index change.

Stages on one velocity class, standalone and cache-hot (upper bounds on the rates in the solve).
The flop counts are nominal; these rows were recorded with the inverse charged 2 flops per g³
(it is 8/3: multiply its GFLOP/s by 1.33).

| Machine | Grid | Stage | ms | GFLOP/s | GB/s |
|---|---|---|---|---|---|
| Mac | 512² | window inverses | 115.6 | 2.3 | |
| Mac | 512² | convolution | 10.13 | | |
| Mac | 512² | pixel products | 11.45 | | |
| Mac | 512² | operator | 30.8 | 50 | 43.5 |
| Mac | 512² | Gram-Schmidt pass, 31 columns | 111 | | 46.7 |
| Mac | radial 2048, dense | convolution | 1.123 | 106 | |
| box GPU | 256² | operator | 10.86 | | |
| box GPU | 256² | Gram-Schmidt pass, 31 columns | 9.92 | | 137 |
| box GPU | 128² | window inverses | 1.22 | | |
| box GPU | 128² | Gram-Schmidt pass, 31 columns | 2.2 | | 154.5 |

Peaks (process high-water marks): Mac 9.3 GiB at 256² and 16–21 GiB at 512²; box GPU device
1.2 GiB at 128² and 4.93 GiB at 256².

### Radial convolution

2026-12-02, float64. The "dense" rows above are the two QDHT products of commit b265827; since
then the transform, the multiplier and the inverse transform are one matrix in hierarchical
low-rank form (`alkalichi/hierarchical.py`: leaf 512, relative Frobenius error 1e-12,
off-diagonal ranks 25 to 33). The solve takes the same 234 operator applications cold and 147
warm. One convolution of the 8 fields of a velocity class at 2048 nodes, in the solve's
benchmark: Mac 1.12 → 0.23 ms, box CPU 12.0 → 0.62 ms, box GPU 1.14 → 0.32 ms. The solver share
of the hierarchical rows was not recomputed: the flop count of the stage changed with the form.

One convolution of 8 fields on the Mac, against the same matrix kept dense:

| Nodes | Two dense products, ms | One dense matrix, ms | Hierarchical, ms | Error against the dense QDHT |
|---|---|---|---|---|
| 1024 | 0.306 | 0.101 | 0.110 | 3.5e-13 to 3.4e-12 over the three sizes |
| 2048 | 1.018 | 0.444 | 0.168 | |
| 4096 | 4.83 | 1.82 | 0.379 | |

At 2048 nodes the factors hold 9.9 MiB against 32 MiB for the dense matrix. Ruled out, with the
same 8 fields at 2048 nodes: the asymptotic-expansion fast transform of
[Townsend 2015](https://arxiv.org/abs/1501.01652) (at least 15 ms), a butterfly factorisation of
the transform itself (ranks 64 to 110, about 1.5×), the projection-slice route through Abel and
Fourier transforms, and FFTLog (it changes the grid and is no faster at this size).

## Tier-2 march, initial guess

At σ_vc = 2.5e-17 m² (the default from 2026-12-04 to 2026-12-16; the rows below are σ_SE) see `benchmarks/profiles/2026-12-04-sigma-vc.md`.

`chi_map` starts each slab from one, two or three (at most two with two beams) of the last
solutions extrapolated one slab ahead, plain or scaled by the intensity sums: the choice that
would have come closest to the slab just solved, on a sample of its entries; the first slabs take
the highest order held. `bench_slab_march.py` marches a Gaussian beam whose power is
multiplied by 0.99 and whose waist by 1.01 per slab, and solves every slab whose state holds
two earlier deviations cold and from the start `chi_map` builds with 0, 1 and 2 of them, the
state's choice dropped, so these starts are the plain polynomials.

```bash
uv run python benchmarks/bench_slab_march.py --window 256 --tolerance 1e-6
```

2026-12-02, commit e6518ff plus the extrapolation, native solve, float64, −2.5 GHz, 5 W,
150 °C, waist 2.23 mm, 19 velocity classes of 8 ground states (`--full-table`), GMRES restart 30, tolerance
1e-6, window side 12.8 mm, Mac M3 Max, 16 threads, load average 27–29 (another march running:
the operator calls are the robust number, the seconds are upper bounds). Slabs 4–6 of 6,
one solve each:

| Window (box) | Cold | Last deviation | Linear | Quadratic |
|---|---|---|---|---|
| 128² × 100 µm (288²) | 193–196 calls, 1.22–1.46 s | 149–150, 0.76–1.22 s | 95–96, 0.66–0.76 s | 71–76, 0.59–0.62 s |
| 256² × 50 µm (576²) | 195–196 calls, 0.91–2.80 s | 149–150, 0.61–1.80 s | 95–96, 0.41–1.20 s | 60–76, 0.31–0.93 s |

Forming the quadratic start took 0.008–0.013 s at 128² and 0.015–0.051 s at 256².

2026-12-03, f811ef6, box (Ryzen 3 4100, `--threads 8`, under the timing lock, load average
3.7–7.8), same working point, slabs 4–6 of 6, one solve each; "g" is the populations per class
(8 with `--full-table`). The last column is the time `chi_map` takes to form the quadratic start
(NumPy, one thread), which the solve times leave out:

```bash
uv run python benchmarks/bench_slab_march.py --window 512 --threads 8 --tolerance 1e-6 [--full-table]
```

| Window (box) | g | Cold | Last deviation | Linear | Quadratic | Forming the quadratic start |
|---|---|---|---|---|---|---|
| 128² × 100 µm (288²) | 5 | 196–197 calls, 0.47–0.48 s | 151, 0.34 s | 95–98, 0.22 s | 71–76, 0.17–0.18 s | 0.03 s |
| 256² × 50 µm (576²) | 5 | 196–197, 2.15–2.36 s | 151, 1.62–1.72 s | 95–98, 1.07–1.11 s | 67–76, 0.78–0.86 s | 0.11–0.13 s |
| 512² × 25 µm (1125²) | 5 | 196–197, 9.56–10.09 s | 151, 7.15–7.41 s | 95–98, 4.66–4.82 s | 61–68, 3.29–3.65 s | 0.55–2.53 s |
| 512² × 25 µm (1125²) | 8 | 195–196, 15.55–17.36 s | 149–150, 11.53–11.69 s | 95–96, 7.50–7.92 s | 60–67, 5.36–5.81 s | 1.52–4.66 s |

On the box the quadratic start more than halves the solve of a march slab (3.3 s against 7.2 s at
512² with 5 populations), but forming it is not free there: 0.55 s at best at 512² (three 0.57 GiB
deviations combined through NumPy temporaries on one thread, in freshly mapped memory; the first
measured slab took 2.5 s), against 0.11 s on the Mac with 8 populations.

`chi_map(method="native")` now forms the start with `ak_combine` (`native.combine`): one pass
on the pool's threads, in tasks of one 2 MiB huge page, into a new array that the solve then
overwrites. With 64 KiB tasks (the vector sweeps') the threads faulted each huge page of the
new array together and each zeroed its own copy: slower than NumPy above 32 MiB (0.094 s against
0.071 s for 128 MB, 0.032 s with 2 MiB tasks). 2026-12-03, box, `--threads 8`, under the timing
lock, g = 5, slabs 4–6 of 6; before is 50af974 (NumPy), after is 50af974 plus `ak_combine`.
The operator calls of every solve are unchanged:

| Window (box) | g | Quadratic start, before / after | Linear start, before / after | Load average, before / after |
|---|---|---|---|---|
| 128² × 100 µm (288²) | 5 | 0.029–0.030 / 0.0096–0.0102 s | 0.018 / 0.0083–0.0084 s | 2.3 / 2.6 |
| 256² × 50 µm (576²) | 5 | 0.112–0.113 / 0.038–0.040 s | 0.069 / 0.033–0.037 s | 4.3 / 3.9 |
| 512² × 25 µm (1125²) | 5 | 0.55–2.53 (f811ef6) / 0.15–0.32 s | not recorded / 0.13–0.35 s | not recorded / 7.4 |
| 512² × 25 µm (1125²) | 8 | 1.52–4.66 (f811ef6) / 0.25–0.54 s | not recorded / 0.21–0.49 s | not recorded / 8.1 |

A vortex-pair march at the same working point (512² × 25 µm, six consecutive 1 mm slabs at
z ≈ 4.5 cm; its input field is not in the repo) gave the same picture: 226–235 operator calls
cold, 160–162 from the last deviation, 114–116 linear and 75–84 quadratic, with 0.11 s to form
the quadratic start against about 3 s for the solve. 75 calls is about 4 per velocity class
(initial residual, 2 Arnoldi steps, true residual), so a higher order would mostly amplify the
solves' residual noise.

2026-12-03, 70c0e8d before, plus the formed residual after: a cycle whose Givens estimate meets
the tolerance forms its residual from its Krylov basis (in the sweep that updates y), and when
that meets the tolerance too the class ends with delta = M y per pixel instead of one more
operator call. Every row saves 19 calls, one per velocity class; the reported residual agrees
with the operator's to 4.4e-17 (`tests/test_slab_solve_native.py`). 256² × 50 µm (576²), g = 5,
slabs 4–6 of 6, one solve each; the Mac at 16 threads under load 5–10 (another job running), the
box under the timing lock at load 3.5–5.2:

| Machine | Cold | Last deviation | Linear | Quadratic |
|---|---|---|---|---|
| Mac, before | 196–197 calls, 0.51–0.56 s | 151, 0.35–0.40 s | 95–98, 0.22–0.26 s | 67–76, 0.16–0.20 s |
| Mac, after | 177–178, 0.52–0.58 s | 132, 0.35–0.38 s | 76–79, 0.21–0.25 s | 48–57, 0.15–0.17 s |
| Box CPU, 8 threads, before | 196–197, 2.11–2.13 s | 151, 1.58–1.62 s | 95–98, 1.02–1.06 s | 67–76, 0.77–0.85 s |
| Box CPU, 8 threads, after | 177–178, 2.06–2.07 s | 132, 1.51–1.53 s | 76–79, 0.94–0.97 s | 48–57, 0.68–0.76 s |
| Box GPU, before | 196–197, 0.89 s | 151, 0.68 s | 95–98, 0.44–0.46 s | 67–76, 0.33–0.37 s |
| Box GPU, after | 177–178, 0.83–0.84 s | 132, 0.62 s | 76–79, 0.38–0.39 s | 48–57, 0.27–0.31 s |

512² × 25 µm (1125²), 2026-12-03, slabs 4–6 of 6, one solve each; before is 70c0e8d, after is
70c0e8d plus the formed residual. Box under the timing lock (CPU `--threads 8`, load average
3.4–8.7 from the runs themselves); Mac M3 Max, 16 threads, load average 2–15 before and 4–15 after
(the after rows ran beside another job: their upper ends are upper bounds). "g" is the
populations per class (8 with `--full-table`):

| Machine | g | Cold | Last deviation | Linear | Quadratic |
|---|---|---|---|---|---|
| Mac, before | 5 | 196–197 calls, 3.17–3.53 s | 151, 2.16–2.27 s | 95–98, 1.42–1.44 s | 61–68, 0.94–1.03 s |
| Mac, after | 5 | 177–178, 2.28–3.06 s | 132, 1.70–2.07 s | 76–79, 1.04–1.31 s | 42–49, 0.67–0.84 s |
| Mac, before | 8 | 195–196, 5.33–5.57 s | 149–150, 3.80–3.84 s | 95–96, 2.43–2.48 s | 60–67, 1.60–1.76 s |
| Mac, after | 8 | 176–177, 4.37–5.48 s | 130–131, 3.37–3.82 s | 76–77, 2.07–2.37 s | 41–48, 1.01–1.92 s |
| Box CPU, before | 5 | 196–197, 9.84–10.39 s | 151, 7.35–7.37 s | 95–98, 4.84–5.06 s | 61–68, 3.42–3.75 s |
| Box CPU, after | 5 | 177–178, 9.36–9.76 s | 132, 6.84–6.85 s | 76–79, 4.28–4.33 s | 42–49, 2.86–3.10 s |
| Box CPU, before | 8 | 195–196, 15.48–17.00 s | 149–150, 11.62–11.74 s | 95–96, 7.65–7.75 s | 60–67, 5.27–5.77 s |
| Box CPU, after | 8 | 176–177, 16.34–16.89 s | 130–131, 11.80–11.99 s | 76–77, 7.49–7.67 s | 41–48, 4.96–5.37 s |
| Box GPU, before | 5 | 196–197, 3.82–3.84 s | 151, 2.92–2.93 s | 95–98, 1.93–1.97 s | 61–68, 1.34–1.46 s |
| Box GPU, after | 5 | 177–178, 3.57–3.59 s | 132, 2.66–2.67 s | 76–79, 1.66–1.71 s | 42–49, 1.07–1.19 s |
| Box GPU, before | 8 | 195–196, 5.46–5.49 s | 149–150, 4.22–4.25 s | 95–96, 2.83–2.85 s | 60–67, 1.97–2.14 s |
| Box GPU, after | 8 | 176–177, 5.12–5.15 s | 130–131, 3.86–3.89 s | 76–77, 2.46–2.48 s | 41–48, 1.59–1.76 s |

A march slab (quadratic start) loses 19 of its 61–68 calls, about 29 %, and 15–20 % of its
seconds on the box at g = 5 (CPU and GPU): the sweep that forms the residual and the pixel pass
for delta remain. At g = 8 the box CPU's cold and last-deviation rows are within the load's
noise.

### Solve tolerance

`SOLVE_TOLERANCE` went from 1e-6 to 1e-5 on 2026-12-03 (f48f021); every row recorded
before that date, here and under "CUDA slab solve", is at 1e-6, and so is every
`bench_slab_stages.py` row in this file (all predate f48f021). `bench_slab_march.py
--tolerance 1e-6` reproduces those of the march and `bench_slab_stages.py --tolerance 1e-6`
those of the slab stages; both default to `SOLVE_TOLERANCE` and record the tolerance in
their JSON line (`bench_slab_stages.py` since 2026-12-03).

2026-12-03, commit f48f021 (box) and f48f021 plus the review fixes of the same day (Mac; no
solver change), `bench_slab_march.py --window 256|512 --tolerance 1e-6|1e-5 [--threads 8]
[--method cuda]`, working point as above, default table (g = 5), slabs 4–6 of 6, one solve
each. Box under the timing lock, load average 1.4–7.6 (each CPU run's own 8 threads
included); Mac M3 Max, 16 threads, through the job queue, load average 17–23 (the run's own
16 threads and the tail of a job that had just ended: the seconds are upper bounds).

| Machine, window | Tolerance | Cold | Last deviation | Linear | Quadratic |
|---|---|---|---|---|---|
| Mac, 256² | 1e-6 | 177–178 calls, 0.46 s | 132, 0.30–0.31 s | 76–79, 0.17–0.21 s | 48–57, 0.12–0.14 s |
| Mac, 256² | 1e-5 | 147–148, 0.37–0.38 s | 99, 0.23–0.25 s | 57, 0.14–0.16 s | 37–38, 0.10–0.11 s |
| Mac, 512² | 1e-6 | 177–178, 1.89–1.94 s | 132, 1.28–1.30 s | 76–79, 0.76–0.83 s | 42–49, 0.47–0.53 s |
| Mac, 512² | 1e-5 | 147–148, 1.51–1.57 s | 99–100, 0.96–0.98 s | 57, 0.59–0.64 s | 35–40, 0.42–0.46 s |
| Box CPU, 256² | 1e-6 | 177–178, 2.07–2.24 s | 132, 1.51–1.64 s | 76–79, 0.96–1.02 s | 48–57, 0.70–0.76 s |
| Box CPU, 256² | 1e-5 | 147–148, 1.83–2.02 s | 99, 1.33–1.43 s | 57, 0.85–0.91 s | 37–38, 0.64–0.68 s |
| Box CPU, 512² | 1e-6 | 177–178, 9.47–9.67 s | 132, 6.93–6.94 s | 76–79, 4.29–4.46 s | 42–49, 2.82–3.11 s |
| Box CPU, 512² | 1e-5 | 147–148, 7.82–8.40 s | 99–100, 5.37–5.41 s | 57, 3.46–3.47 s | 35–40, 2.51–2.74 s |
| Box GPU, 256² | 1e-6 | 177–178, 0.83 s | 132, 0.62 s | 76–79, 0.38–0.39 s | 48–57, 0.27–0.31 s |
| Box GPU, 256² | 1e-5 | 147–148, 0.69–0.70 s | 99, 0.48 s | 57, 0.31 s | 37–38, 0.23 s |
| Box GPU, 512² | 1e-6 | 177–178, 3.58–3.60 s | 132, 2.66 s | 76–79, 1.65–1.70 s | 42–49, 1.07–1.19 s |
| Box GPU, 512² | 1e-5 | 147–148, 2.99–3.01 s | 99–100, 2.06–2.08 s | 57, 1.32 s | 35–40, 0.94–1.04 s |

At 1e-5 the quadratic start of the 256² march sits on two calls per velocity class (38: the
first residual and one Arnoldi step).

A vortex-pair march at the working point (512² × 25 µm, pair separation 200 µm, 200 slabs
of 1 mm over 20 cm, `method="native"`; its input field and script are not in the repo),
2026-12-03, commit 9752f48, Mac M3 Max, 16 threads, under intermittent load (load average
7–10 from another job: the seconds are upper bounds). Shifts are of the exit plane against
the first row of each block:

| Tolerance, slab | March | Exit vortices moved by | Transmission changed by (relative) |
|---|---|---|---|
| 1e-6, 1 mm | 293.3 s | | |
| 1e-5, 1 mm | 228.1 s (−22 %) | 2.5 nm | 8.0e-7 |
| 1e-4, 1 mm | 199.7 s (−32 %) | 12 nm | 2.8e-6 |
| 1e-5, 1 mm | 228.1 s | | |
| 1e-5, 2 mm | 133.5 s | 83 nm | 1.8e-4 |
| 1e-5, 4 mm | 82.1 s | 1.3 µm | 8.5e-4 |

### Node lookup in the library

Until 2026-12-03 every slab computed the table node and weight of each pixel in Python
(`interpolation_weights`, eager JAX, then two `np.asarray`). The library now does it in
`ak_slab_prepare` and `ak_slab_solve` from the nodes given at `ak_slab_create` (ABI 8),
threaded on the CPU and as a kernel on the GPU. Python time per slab outside the compiled
solve, and the whole `slab_prepare` call (lookup and the 62 table inverses), M3 Max,
16 threads, best of 20, a 62-node table (0 and 61 nodes over 1 to 10⁶ W/m²), uniform
random intensity in [0, 10⁶] W/m², alone in the job queue, one-off script (not in the
repository), patch on e3db3b7:

| Window | Python before | Python after | `slab_prepare` |
|---|---|---|---|
| 256² | 1.03 ms | 0.004 ms | 0.08 ms |
| 512² | 3.13 ms | 0.004 ms | 0.32 ms |

The Python time before was about 1 % of a quadratic-start slab (0.10 s at 256², table above). The node index
is the same on every pixel; the weight differs by at most 2.2 × 10⁻¹⁶ (the library's `log`
is not XLA's), and $\chi$ of the 5 W test media by 9 × 10⁻¹⁶ of $\max|\delta\chi|$ at
128². The GPU lookup is not timed.

## CUDA slab solve

`chi_map(..., method="cuda")` runs the native slab solve (`ak_slab_solve`: the same operator,
GMRES restart 30, classical Gram-Schmidt, float64) on the GPU (`native/cuda`,
`alkalichi.cuda`). Built with `ALKALICHI_CUDA=1` (`docs/how-to/nonlocal-slab.md`). Same
operator calls as the CPU solve on every row below.

2026-12-03, commit f811ef6 plus the CUDA patch, box GPU (RTX 3050 8 GB, driver 620.70.10,
CUDA 13.3, host compiler g++ 15.3) against the box CPU at 8 threads on the same commit, every
run under the timing lock, load average 2–8 (each CPU run's own 8 threads included). Working
point as "Tier-2 slab stages": −2.5 GHz, 5 W, 150 °C, 19 velocity classes, tolerance 1e-6,
window side 12.8 mm. g is the ground populations kept: 5 on the default reduced table, 8 with
`--full-table`. Cold and warm (0.99 of the power, from the cold state) are best of 3
(`bench_slab_stages.py`); the march is the quadratic start (a record from before 2026-12-12) of slabs 4–6 of a drifting
Gaussian, one solve each (`bench_slab_march.py`, as "Tier-2 march, initial guess").

```bash
uv run --no-sync python benchmarks/bench_slab_stages.py --window 512 --pixel 25e-6 --method cuda [--full-table]
uv run --no-sync python benchmarks/bench_slab_stages.py --window 512 --pixel 25e-6 --method native --threads 8 [--full-table]
uv run --no-sync python benchmarks/bench_slab_march.py --window 512 --method cuda --tolerance 1e-6 [--full-table]
uv run --no-sync python benchmarks/bench_slab_march.py --window 512 --method native --threads 8 --tolerance 1e-6 [--full-table]
```

| Window (box), g | CUDA cold / warm / march | CPU 8 threads cold / warm / march | Speed-up cold / warm / march |
|---|---|---|---|
| 128² × 100 µm (288²), 5 | 0.230 / 0.148 / 0.087–0.093 s | 0.502 / 0.340 / 0.171–0.181 s | 2.2 / 2.3 / 1.9–2.0 |
| 256² × 50 µm (576²), 5 | 0.908 / 0.592 / 0.331–0.369 s | 2.30 / 1.44 / 0.782–0.859 s | 2.5 / 2.4 / 2.3–2.4 |
| 512² × 25 µm (1125²), 5 | 3.90 / 2.55 / 1.34–1.46 s | 9.88 / 6.27 / 3.29–3.55 s | 2.5 / 2.5 / 2.4–2.5 |
| 128² × 100 µm (288²), 8 | 0.318 / 0.212 / 0.127–0.134 s | 0.905 / 0.574 / 0.308–0.321 s | 2.8 / 2.7 / 2.4 |
| 256² × 50 µm (576²), 8 | 1.28 / 0.859 / 0.452–0.538 s | 3.47 / 2.24 / 1.17–1.39 s | 2.7 / 2.6 / 2.6 |
| 512² × 25 µm (1125²), 8 | 5.53 / 3.74 / 1.97–2.14 s | 15.9 / 10.3 / 5.24–5.68 s | 2.9 / 2.8 / 2.7 |

Operator calls: 196–200 cold, 131 warm, 60–76 march. Forming the quadratic start takes
0.05 s (g = 5) and 0.10–0.14 s (g = 8) on the GPU at 512², against 0.51–0.98 s and
0.72–3.2 s on the CPU with NumPy (before `ak_combine`, "Tier-2 march, initial guess").

Stages of the 512² cold solve (GPU ms, `stage_ms` of `--method cuda`), against the box GPU
peaks (130 GFLOP/s f64, 206 GB/s triad, "Machines"):

| Stage | g = 5 | g = 8 | Per call at g = 8 | Roofline share |
|---|---|---|---|---|
| pump (M y, (γ + S) x, into the box) | 268 ms | 597 ms | 3.0 ms | g × g products per pixel, flops not counted |
| convolve (Z2Z forward, multiplier, inverse; ⌈g/2⌉ complex fields) | 2720 ms | 3603 ms | 18.2 ms | 56 GFLOP/s nominal (2.5 N log₂ N per real field and direction), 43 % |
| drain (x − conv on the cell) | 108 ms | 160 ms | 0.81 ms | 3 g P float64 moved: 180 / 193 GB/s, 87 / 94 % |
| sweeps (Gram-Schmidt, updates) | 473 ms | 722 ms | | 192 / 198 GB/s, 93 / 96 % |
| setup (dwell time, prepare, right-hand side, start) | 299 ms | 412 ms | | |
| readout | 6 ms | 8 ms | | |

The FFT is 70 % of the solve at g = 5 and 65 % at g = 8; at g = 5 the third complex field
carries one population, so the convolution costs 3/4 of g = 8 for 5/8 of the work.

Device memory at 512² × 25 µm (MiB, polled with cudaMemGetInfo above the use before the slab;
closed forms from `bench_slab_stages.py` and the `chi_map` docstring, P = 810 693, a vector of
g P float64 is 30.9 MiB at g = 5 and 49.5 MiB at g = 8):

| | g = 5 | g = 8 | Closed form |
|---|---|---|---|
| slab (tables, box, cuFFT plan) | 142 | 186 | |
| cold solve | 1652 | 2640 | (V + 34) g P: 1639 / 2622 |
| warm solve, input held | 2242 | 3582 | (2 V + 34) g P: 2227 / 3563 |
| `chi_map` march step (3 held deviations, start overwritten by the solution) | 3550–3560 | 5652–5682 | (4 V + 34) g P + slab: 3544 / 5629 |

On the 8 GB card (7.2 to 7.3 GiB free when idle) the full table at 512² leaves about 1.7 GiB:
one more deviation kept beside the march (0.92 GiB) fits, a second one or a larger window runs
out of memory, which raises
`RuntimeError` naming the remedies.

### Device acceptance (float32, `solver="mixed"`)

The default CUDA solve runs GMRES in float32 and accepts a velocity class on the GPU when its
last float32 residual (formed from the Krylov basis, or by the float32 operator) plus a margin
meets the tolerance; any other class is certified as before (one float64 residual of the
solution, float32 corrections). `cuda.configure(certify=True)` certifies every class.

2026-12-04, commit 7c1d3d5 plus the device-acceptance patch, box GPU (RTX 3050, driver
620.70.10, CUDA 13.3, cuFFT 12.3), each run alone in the queue, load average 1.4–2.3. Same
working point and march as above but tolerance 1e-5 (the default), g = 5, 5 W; one run of
slabs 4–6 each, ms per slab (operator calls); "certified" is 7c1d3d5, whose calls and
residuals `--certify` on the patch repeats to the digits, within 0.4 % of its time. The margin
was 1e-6; it is 2e-6 since 12fe427 (profiles/2026-12-05-chi-maps.md, "Device margin at g = 10").

```bash
uv run --no-sync python benchmarks/bench_slab_march.py --window 512 --method cuda --tolerance 1e-5 [--certify]
```

| Window | Start | Certified | Device | Gain |
|---|---|---|---|---|
| 128² | cold | 78.1–81.3 (148–149) | 62.9–64.1 (149) | 20 % |
| 128² | quadratic | 33.1–34.3 (37–40) | 17.8–18.7 (38–40) | 45 % |
| 256² | cold | 235–236 (148–149) | 168–170 (149) | 28 % |
| 256² | quadratic | 113–115 (36–38) | 47.8–49.1 (38–39) | 57 % |
| 512² | cold | 928–929 (148–149) | 666–673 (149) | 28 % |
| 512² | quadratic | 432–446 (35–39) | 174–188 (36–40) | 58 % |

The float64 residual of a class costs a float64 operator (timed as setup): setup falls from
299 to 36 ms at 512² (21.6 to 5.4 ms at 128²); no class was certified at 5 W. The box CPU
(`--method native --threads 8`, same commit, load average to 8.2 with its own threads) takes
1.85–2.08 s for the 512² quadratic start and 7.30–7.55 s cold.

Superseded by the drive table below ("Drive table"); the record of 7c1d3d5 follows.

The margin of class c was max(1e-6, 0.4 ε a_c), ε = 2⁻²³ the float32 epsilon and
a_c = √(Wx Wy) ‖ |S0| |p_th| ‖ / |(S − S0) p_th| (`drive_scale` over the drive's norm): the
float32 drive (S − S0) p_th cancels by a_c (S0 p_th is 0, so the scale is the entrywise
product, 3.58e4 for every class of this medium; a_c does not depend on the window).
Measured |r32 − r64| (r32 the GMRES's last residual, r64 the float64 residual of the solution
it returns), Gaussian and LG01 vortex beams, 128², 256² and 512², cold and a warm march of 6
slabs, GMRES aiming at the tolerance, on a diagnostic build of 7c1d3d5 (every class certified);
"eligible" is a margin of at most 9e-6 (the GMRES would otherwise aim below 1e-6), "accepted"
also has r32 + margin ≤ 1e-5:

| Power | Classes | max a_c | max abs(r32 − r64) | max abs(r32 − r64) / (ε a_c), a_c ≥ 30 | r32 + 1e-6 < r64 | Eligible | Accepted | Accepted, r64 > 1e-5 | min margin / abs(r32 − r64) |
|---|---|---|---|---|---|---|---|---|---|
| 5 W | 1254 | 8.73 | 5.34e-8 | | 0 | 1254 | 1254 | 0 | 18.7 |
| 1 W | 1254 | 43.3 | 1.36e-7 | 0.031 | 0 | 1254 | 1253 | 0 | 9.36 |
| 0.2 W | 1254 | 216 | 9.05e-7 | 0.040 | 0 | 1215 | 1092 | 0 | 7.87 |
| 0.05 W | 1254 | 865 | 4.77e-6 | 0.053 | 300 | 660 | 568 | 0 | 7.57 |
| 0.01 W | 1254 | 4.32e3 | 2.41e-5 | 0.058 | 797 | 297 | 274 | 0 | 6.95 |

Below a_c = 30 the error has a floor, 1.54e-7 at most over 3345 classes; above, it grows as
0.058 ε a_c at most. A fixed margin of 1e-6 does not bound 1097 classes of 0.05 and 0.01 W
(r64 above r32 + 1e-6); with max(1e-6, 0.4 ε a_c) the margin is at least 6.95 times
|r32 − r64| on every class: measured, not a rigorous bound. A class with a_c above 189 (margin
above 9e-6 at tolerance 1e-5) is certified without trying. 1 W reaches a_c = 43 (margin
2.1e-6), 5 W 8.7 (margin 1e-6).

Path taken on the patch (`checked_classes`, same beams, windows and marches, 10 solves of 19
classes per power and start): none certified at 1 W and 5 W; 6 of 190 at 0.2 W, 90 at 0.05 W,
145 at 0.01 W, the same at every window; every reported residual at most 1e-5.

χ error, max |χ − χ_ref| / max |χ_ref − χ(0)| over cold and a warm march of 3 slabs, χ_ref a
float64 solve at 1e-8 (`solver="float64"`), Gaussian and vortex beams:

| Window | Power | Start | Certified (7c1d3d5) | Device (patch) |
|---|---|---|---|---|
| 128² | 5 W | cold | 1.5e-05 | 1.5e-05 |
| 128² | 5 W | warm | 1.3e-05 | 1.2e-05 |
| 128² | 1 W | cold | 9.9e-06 | 9.2e-06 |
| 128² | 1 W | warm | 5.9e-06 | 3.7e-06 |
| 128² | 0.2 W | cold | 1.4e-06 | 1.4e-06 |
| 128² | 0.2 W | warm | 4.7e-06 | 1.7e-06 |
| 128² | 0.05 W | cold | 1.5e-06 | 1.3e-06 |
| 128² | 0.05 W | warm | 2.2e-06 | 9.2e-07 |
| 128² | 0.01 W | cold | 7.5e-07 | 7.5e-07 |
| 128² | 0.01 W | warm | 2.4e-06 | 2.4e-06 |
| 256² | 5 W | cold | 1.5e-05 | 1.5e-05 |
| 256² | 5 W | warm | 1.2e-05 | 1.2e-05 |
| 256² | 1 W | cold | 1e-05 | 9.3e-06 |
| 256² | 1 W | warm | 6.1e-06 | 3.7e-06 |
| 256² | 0.2 W | cold | 1.5e-06 | 1.5e-06 |
| 256² | 0.2 W | warm | 4.7e-06 | 1.7e-06 |
| 256² | 0.05 W | cold | 1.7e-06 | 1.5e-06 |
| 256² | 0.05 W | warm | 3e-06 | 9.7e-07 |
| 256² | 0.01 W | cold | 8.6e-07 | 8.6e-07 |
| 256² | 0.01 W | warm | 2.2e-06 | 2.2e-06 |

Device acceptance does not move χ away from the reference: the error is set by the tolerance.
Against a float64 solve at the same tolerance 1e-5 (128² and 256²) the certified solve agrees
to 1.6e-6 at most, mostly by stopping each class on the same Krylov step; the patch differs by up
to 1.3e-5 (all windows; 512², 0.05 W, warm): aiming up to the margin lower moves a class's stop by
a step.

#### Drive table

The float32 drive formed as ((1 − t) S_i + t S_(i+1) − S0) p_th cancelled where S ≈ S0, so a
weak beam's classes took the float64 check through the a_c margin above. As on Metal (c59d947),
the GPU now interpolates (1 − t) D_i + t D_(i+1), D_k = (S_k − S0) p_th formed in float64 on
the host once per solve (`drive_table` in `native/cuda/solve.cu`), and the margin is 1e-6 (2e-6
since 12fe427) for every class (`DRIVE_ERROR` and `drive_scale` removed).
Since the float64 drive table (2026-12-10) `drive_table` lives in `native/cpu/slab_tables.h` and
every method reads it, the float64 solves included. It costs nothing a march can see: summed over
the three started slabs of `bench_slab_march.py --window 256 --tolerance 1e-6 --full-table`, e13af42
against a96a920, two interleaved rounds on the M3 Max (16 threads, nothing else in the queue):

| s, base → patched | cold | previous | linear | quadratic |
|---|---|---|---|---|
| native | 8.21, 8.21 → 8.26, 8.21 | 4.54, 4.56 → 4.57, 4.60 | 2.00, 2.01 → 2.03, 2.01 | 1.15, 1.17 → 1.18, 1.16 |
| `--method metal` | 1.83, 1.81 → 1.82, 1.81 | 1.09, 1.08 → 1.08, 1.08 | 0.64, 0.64 → 0.64, 0.63 | 0.51, 0.51 → 0.50, 0.51 |

Operator calls are the same on the CPU (1603, 1061, 533, 329) and within 4 on Metal; the CPU's
setup stage, which now forms the table, takes 61 to 62 ms against 55 to 57 ms over the three slabs.

2026-12-04, c56d256 against c56d256 plus the patch in the same queue session, box GPU (RTX 3050,
driver 620.70.10, CUDA 13.3, cuFFT 12.3), load average 1.8–5.3 (other sessions share the box).
Quadratic start, slabs 3–5 of `bench_slab_march.py`, base and patch interleaved per power;
median ms per slab (calls per slab; most classes checked on one slab):

```bash
uv run --no-sync python benchmarks/bench_slab_march.py --window 512 --method cuda --power 0.01
```

| Window | Power | c56d256 | Patch |
|---|---|---|---|
| 256² | 5 W | 48.3 (38–39; 0) | 48.5 (38–39; 0) |
| 256² | 0.05 W | 77.2 (38–40; 8) | 48.3 (37–38; 0) |
| 256² | 0.01 W | 125.4 (42–44; 14) | 48.6 (37–38; 0) |
| 256² | 1e-3 W | 229.4 (115–119; 17) | 48.5 (38; 0) |
| 256² | 1e-4 W | 319.3 (194–196; 18) | 48.5 (38; 0) |
| 512² | 5 W | 183.7 (36–40; 0) | 184.7 (36–40; 0) |
| 512² | 0.05 W | 287.5 (35–39; 8) | 176.8 (35–38; 0) |
| 512² | 0.01 W | 484.5 (42–44; 14) | 181.3 (37–38; 0) |
| 512² | 1e-3 W | 901.5 (115–117; 17) | 181.0 (38; 0) |
| 512² | 1e-4 W | 1254 (193–194; 18) | 180.6 (38; 0) |

|r32 − r64| on a diagnostic build of the patch (every class certified, r32 and r64 printed),
Gaussian, LG01 vortex and speckled beams of 5, 1, 0.2, 0.05, 0.01, 1e-3 and 1e-4 W, cold and a
6-slab warm march, GMRES aiming 1e-6 below the tolerance:

| Window | Classes | max abs(r32 − r64) | 1e-6 / max | Accepted, r64 > 1e-5 | max r64 |
|---|---|---|---|---|---|
| 32² | 4389 | 5.53e-8 | 18.1 | 0 | 9.01e-6 |
| 256² | 4389 | 1.96e-7 | 5.1 | 0 | 9.01e-6 |
| 512² | 2472 | 1.44e-7 | 6.9 | 0 | 9.00e-6 |

The largest gap does not grow as the power falls (256²: 6.5e-8 at 5 W, 1.4e-7 at 1 W,
1.9e-7 from 0.2 W down). On uniform beams of the tests' table (23 classes, 32² and 128²) it is
at most 3.1e-7 from 1e-5 to 1 times the first table node. Fainter, the float64 side is the
one off: the float64 drive formed from S and S0 (native, jax, `solver="float64"`, the
certificate) cancels by up to 2.7e-5 of itself at 1e-6 (3.3e-2 at 1e-9), while the table's
drive does not, so r64 there measures the reference, not the device.

χ against `"native"` (8 threads), max |χ − χ_native| / max |χ_native − χ(0)| over 4-slab
marches at 256² of the three beams: 1.0e-5 at 5 W for both (speckled, slab 3; set by the
tolerance), at most 6.9e-7 at 0.01 W (9.4e-7 on c56d256) and 5.4e-7 at 1e-4 W (3.7e-6).
NLSE's faint case (Rb87 D2, 423.15 K, −2 GHz, `build_pumping_table(intensity_min=1e3,
intensity_max=1e5, points_per_decade=1, n_velocity=3)`, 32 × 16 px of 125 µm, wall-less,
Gaussian of waist 0.7 mm and peak 1e-3 W/m², 4 slabs of 1 mm): `"cuda"` differs from
`"native"` by 3.5e-7 to 6.5e-7 of the light-induced change (2.7e-7 to 8.6e-7 on c56d256),
no class checked, |r32 − r64| ≤ 2.0e-7.

## Tier-2 GMRES preconditioner, `bench_slab_gmres.py`

At σ_vc = 2.5e-17 m² (the default from 2026-12-04 to 2026-12-16; the rows below are σ_SE) see `benchmarks/profiles/2026-12-04-sigma-vc.md`; since 2026-12-04 the bench no longer measures τ = 0, which runs every restart and measures nothing.

Operator calls per velocity class of one cold slab under `chi_map`'s JAX GMRES (each class its
own GMRES, restart 30), with the right preconditioner M = (1 − τS)⁻¹ at τ = the dwell time
(`chi_map`'s), τ = 1/γ_c, and τ = 0 (none). The calls include the initial residual and the
final true residual. 2026-12-03, 8a60b7d, Mac M3 Max, JAX float64, through the job queue
(load average 3.4–4.6, counts only), 150 °C, −2.5 GHz, 19 classes, g = 5, window side 12 mm.
The 64² × 187.5 µm (box 160²) and 128² × 93.75 µm (box 300²) windows give the same counts
with a preconditioner (ranges below cover both).

```bash
uv run python benchmarks/bench_slab_gmres.py --window 64 --pixel 187.5e-6 --power 0.5|5 --tolerance 1e-5|1e-6
uv run python benchmarks/bench_slab_gmres.py --radial 2048 --waist 1e-4 --power 0.56 --tolerance 1e-5|1e-6
```

| Beam | Tolerance | Dwell τ (default) | 1/γ_c | None |
|---|---|---|---|---|
| w = 2.23 mm, 0.5 W | 1e-5 | 9–12 calls, 182 in all | 9–13, 190 | 11–295, 637–642; true residual 4.5e-4–5.8e-4 |
| w = 2.23 mm, 5 W | 1e-5 | 10–16, 206 | 11–17, 231 | 13–427, 1392–1466; 9.9e-4–1.4e-3 |
| w = 2.23 mm, 0.5 W | 1e-6 | 10–14, 204 | 10–16, 219 | 12–306, 676–681; 3.2e-5–3.4e-5 |
| w = 2.23 mm, 5 W | 1e-6 | 11–19, 237 | 13–22, 277 | 14–443, 1415–1481; 8.5e-5–1.2e-4 |
| w₀ = 0.1 mm, 0.56 W, radial 2048 | 1e-5 | 10–20, 225 | 16–101, 606 | 10–162, 487; 6.5e-5 |
| w₀ = 0.1 mm, 0.56 W, radial 2048 | 1e-6 | 11–23, 259 | 19–87, 714 | 12–168, 424; 1.9e-5 |

τ is 5.7 µs (dwell) at w = 2.23 mm, 0.51 µs at w₀ = 0.1 mm, and 1/γ_c = 10.6 µs. Without a
preconditioner GMRES stops on its own residual estimate while the true residual is 6 to 140
times the tolerance: the counts in that column are not converged solves.

## Tier 3, `bench_trajectory.py` and `bench_transport.py`

Recovered on 2026-12-03 from the runs behind two earlier figures (4.4e3 atom-steps/s for the
internal evolution at 10⁴ atoms, production basis, h = 1e-7 s; 1.17e6 atom-steps/s for the
transport at 10⁵ atoms, 1 µs steps; their commit and load were not recorded). Fresh rows:
8a60b7d, Mac M3 Max, JAX 0.12.1 on the CPU, through the job queue, load average 5.1–5.7 (the
runs' own threads and the tail of the job before).

```bash
uv run python benchmarks/bench_trajectory.py --atoms 10000 --basis sector --step 1e-7
uv run python benchmarks/bench_transport.py --atoms 100000 --step 1e-6 --steps 50
```

| Script | Configuration | Rate | Notes |
|---|---|---|---|
| `bench_trajectory.py` | 10⁴ atoms, sector basis (106 unknowns), h = 1e-7 s, −2 GHz, 5 W peak, best of 3 | 5.0e3 atom-steps/s (1.99 s per step) | 11 squarings; 4.5e7 flop per atom-step nominal, 226 GFLOP/s; max \|δx\| 6.1e-13 against the eigendecomposition |
| `bench_transport.py` | 10⁵ atoms, 1 µs steps × 50, slab 1 mm, threefry2x32 | 1.29e6 atom-steps/s (77.6 ms per step) | the rate and the widest record, 5 events, are of 2026-12-03 (4a1aae6), with 4 slots and before the default velocity-changing cross-section of f20d9ff; not re-timed since. At 2.5e-17 m², the default from 2026-12-04 to 2026-12-16, the 10⁵-atom row of the [capacity profile](profiles/2026-12-09-event-capacity.md) (50 steps of 1 µs, slab 1 mm) has a widest record of 16 events and takes 220 ms per step with 8 slots, 282 ms with 4. At the default 1.0e-18 m² the widest record of that row is 8 events and no step is replayed (2026-12-16; not re-timed) |

## Pixel product, `pixel_product.cpp`

The two g = 10 products of one pixel and class (M y, then S x) on one thread, every variant
behind a non-inlined call as `precondition` and `pump` are in `slab_operator.cpp`; all variants
agree with an `interpolate`-based reference to 4.2e-17. 2026-12-08, minimum of 20 interleaved
rounds over a 256² window, Gaussian-beam node pattern, two tables of 42² nodes (2.69 MiB), each
run alone through its machine's job queue. Mac: Apple clang 21.0.0, `-O3 -fno-math-errno
-ffp-contract=fast -mcpu=apple-m1`. Box: GCC 16.2.1, the same flags without `-mcpu`, then with
`-mavx2 -mfma`; two runs each, within 1 % on this row (7 % at worst, random pattern).

| ns per pixel | `runtime` (production) | `unrolled` | `local` | `vector` (4 + 4 + 2) | `pairs` |
|---|---|---|---|---|---|
| Mac, NEON | 69.9 | 94.7 | 86.3 | 51.3 (−27 %) | 51.2 (−27 %) |
| box, SSE2 (the package's build) | 143.1 | 117.5 | 102.3 (−29 %) | 871.2 | 143.1 |
| box, AVX2 + FMA | 101.4 | 72.7 | 70.3 | 64.0 (−37 %; −55 % against SSE2 `runtime`) | 121.1 |

- No single source form wins everywhere: registers of doubles on the Mac, a fixed g = 10 with
  local accumulators in the SSE2 build, 4-double registers under AVX2 (GCC lowers them to scalar
  code without AVX: 6× slower).
- The accumulators' store and reload through `out` costs 13 % in the SSE2 build (`unrolled`
  against `local`), 3 % under AVX2.
- The tables' size is not the limit with a beam-like pattern: 25 KiB to 2.69 MiB change
  `runtime` by 1 % on the box and 10 % on the Mac. Random nodes at 25 MiB cost 2.9× (Mac) to
  4.8× (box) and shrink the gains (Mac −11 %, box SSE2 −4 %).
- This bounds the kernel alone, on one thread: the slab's gain is still to measure.

## Profile records

Dated records of the perf pass, each with its configuration, commands and raw numbers. The
tables above give each figure with its commit; these records keep how they were reached, and
each states at its top the later commit that landed or superseded it.

| Record | Subject |
|---|---|
| [tier2-mac](profiles/2026-12-03-tier2-mac.md) | plane solve on the Mac CPU, baseline profile |
| [tier2-box](profiles/2026-12-03-tier2-box.md) | plane solve on the box (CPU and CUDA), baseline profile |
| [package-and-nlse](profiles/2026-12-03-package-and-nlse.md) | the package outside the slab solve, and `chi_map` inside NLSE |
| [setup-cost](profiles/2026-12-03-setup-cost.md) | imports, pumping table and medium of a tier-2 process |
| [cpu-levers](profiles/2026-12-03-cpu-levers.md) | the CPU levers the profile gave, kept and dropped |
| [mixed-precision](profiles/2026-12-03-mixed-precision.md) | float32 solve under a float64 residual |
| [metal-kernels](profiles/2026-12-03-metal-kernels.md) | Metal float32 kernels against the roofline |
| [metal-solve](profiles/2026-12-03-metal-solve.md) | Metal slab solve and its device acceptance |
| [march-growth](profiles/2026-12-03-march-growth.md) | why the calls per slab grow along z, and the power-scaled start |
| [coarse-readout](profiles/2026-12-03-coarse-readout.md) | coarse populations with a fine readout: accuracy and cost |
| [sigma-vc](profiles/2026-12-04-sigma-vc.md) | the solve at σ_vc = 2.5e-17 m² (the default from 2026-12-04 to 2026-12-16): tolerance, cost and accuracy ([cold](profiles/2026-12-04-sigma-vc-cold.py) and [tolerance](profiles/2026-12-04-sigma-vc-tolerance.py) scripts, [256² march log](profiles/2026-12-04-sigma-vc-march256.jsonl)) |
| [chi-maps](profiles/2026-12-05-chi-maps.md) | two-beam `chi_maps` on the CPU, Metal and CUDA, and the device margin at g = 10 ([script](profiles/2026-12-05-chi-maps.py), [timers patch](profiles/2026-12-05-chi-maps-timers.patch)) |
| [operator-reuse](profiles/2026-12-05-operator-reuse.md) | pass 3 of the slab operator reuses pass 1's M y |
| [krylov-f32](profiles/2026-12-05-krylov-f32.md) | float32 Krylov basis and the Krylov dimension for two beams (15, then 30 from 2026-12-16, and 15 again with Metal on plane grids from 2026-12-23) |
| [pumping-table](profiles/2026-12-05-pumping-table.md) | two-beam pumping table: profile and the structure of the fast block |
| [pumping-native](profiles/2026-12-05-pumping-native.md) | two-beam pumping table: native per-item kernel and the reflection-reduced table |
| [box-slab](profiles/2026-12-08-box-slab.md) | slab times on the box at σ_vc = 2.5e-17 m², one beam and two ([raw](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-08-box-slab.log), [certify](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-08-box-slab-certify.log)) |
| [mac-slab](profiles/2026-12-09-mac-slab.md) | slab times on the M3 Max at σ_vc = 2.5e-17 m², one beam and two ([raw](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-09-mac-slab.log)) |
| [radial-native](profiles/2026-12-11-radial-native.md) | radial two-beam slab solve on the CPU and Metal, and the fit's pair march |
| [radial-cuda](profiles/2026-12-12-radial-cuda.md) | radial two-beam slab solve on CUDA |
| [radial-cuda-profile](profiles/2026-12-12-radial-cuda-profile.md) | one warm radial slab on CUDA: stages, the GPU timeline, each kernel against the roofline, levers by ceiling ([wall](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-12-radial-cuda-profile-wall.log), [nsys](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-12-radial-cuda-profile-nsys.log), [ncu](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-12-radial-cuda-profile-ncu.log)) |
| [radial-metal-profile](profiles/2026-12-12-radial-metal-profile.md) | one warm radial slab on Metal: host stages, each kernel against the roofline, levers by ceiling ([raw](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-12-radial-metal-profile.log)) |
| [plane-metal-profile](profiles/2026-12-12-plane-metal-profile.md) | the fit's plane two-beam cell on Metal, 768²: stages, each dispatch kind against the roofline, why the calls double, a non-deterministic run, levers by ceiling ([raw](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-12-plane-metal-profile.log)) |
| [trapped-table](profiles/2026-12-22-trapped-table.md) | table with radiation trapping: one split and one elimination for every rate pair |
| [cuda-convolution](profiles/2026-12-22-cuda-convolution.md) | CUDA plane solve: pruned transform against cuFFT |
| [cuda-setup](profiles/2026-12-22-cuda-setup.md) | CUDA plane solve: setup stage in float32 |
| [metal-convolution](profiles/2026-12-22-metal-convolution.md) | Metal plane solve: pruned transform against VkFFT |
| [metal-class-starts](profiles/2026-12-22-metal-class-starts.md) | Metal plane solve: velocity classes started from the ones before them |
| [window-only](profiles/2026-12-22-window-only.md) | plane solve on the window alone, `"native"` and `"cuda"`: timings, size rule, errors |
| [cpu-convolution](profiles/2026-12-22-cpu-convolution.md) | CPU plane solve: one pruned kernel per column band against FFTW |
| [velocity-cutoff](profiles/2026-12-22-velocity-cutoff.md) | velocity cutoff 5 instead of 6: class counts, errors and timings |
| [cylinder-operator](profiles/2026-12-22-cylinder-operator.md) | photon collision probabilities of the trapped closure: native kernel against NumPy |
| [wall-setup](profiles/2026-12-23-wall-setup.md) | plane solve on the window alone: the once-per-medium wall setup folded by mirror symmetry |
| [defaults](profiles/2026-12-23-defaults.md) | every default timed before and after the changes of 21 and 22 December 2026: table builds, first and march slabs, on both machines |
| [closure-method](profiles/2026-12-23-closure-method.md) | `"metal"` against `"native"` for a trapped medium and for the excitation transfer, by box ([script](profiles/2026-12-23-closure-method.py)) |
| [kernel-counters](profiles/2026-12-23-kernel-counters.md) | hardware counters of the Metal and CPU slab kernels against the ceilings, CPU stacks, warm starts, restart 15 against 30, levers ranked |
| [start-pick](profiles/2026-12-23-start-pick.md) | march start: order and scaling picked slab by slab from the measured miss, timings on both machines, error of χ, sample size |
| [cpu-sweeps](profiles/2026-12-23-cpu-sweeps.md) | CPU Krylov sweeps: pool tasks of 16384 doubles and two Arnoldi steps per basis read, timings on both machines, trapped light, rounding bound |
| [trapping-baseline](profiles/2026-12-26-trapping-baseline.md) | radiation-trapping closure before any speedup: stages with hardware counters on both CPUs, kernels on both GPUs |
| [trapping-final](profiles/2026-12-28-trapping-final.md) | the same closure after the speedups, plus a 512² plane near resonance: counters on both CPUs and both GPUs, what is left |
