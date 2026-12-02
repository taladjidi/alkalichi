# Benchmarks

Timing and precision scripts for the χ(I) table. Every result below names its
configuration; rerun a script before quoting a number, and time under the machine's
timing lock so two runs never share the cores.

| Script | Measures |
|---|---|
| `bench_table.py` | wall time of `build_chi_table`, tracing and compilation included, as one JSON line |
| `bench_slab.py` | wall time and peak RSS of one tier-2 slab (`chi_map`), as one JSON line |
| `precision.py` | "mixed" against "float64": max \|δχ\|, max relative error, χ(0) and phase error |
| `peak.c` | CPU f64 FMA peak and STREAM triad bandwidth, pthreads |
| `gpupeak.cu` | GPU f64 and f32 FMA peak and triad bandwidth |

```sh
uv run python benchmarks/bench_table.py --devices 16
uv run python benchmarks/bench_table.py --backend cuda
uv run python benchmarks/precision.py --devices 16
uv run python benchmarks/bench_slab.py --window 128
clang -O3 -march=native -pthread -o peak benchmarks/peak.c && ./peak 16
nvcc -O3 -arch=sm_86 -o gpupeak benchmarks/gpupeak.cu && ./gpupeak
```

## Machines

| Name | Hardware | Software |
|---|---|---|
| Mac | Apple M3 Max, 12 P + 4 E cores, 48 GB | macOS 27.2.1, jax 0.12.1, LAPACK from scipy (Accelerate) |
| box CPU | AMD Ryzen 3 4100 (Zen 2, AVX2), 4 cores / 8 threads, L3 4 MiB | jax 0.12.1, scipy-openblas 0.3.31.dev (DYNAMIC_ARCH) |
| box GPU | NVIDIA RTX 3050 (sm_86, 20 SMs, 8 GB) | driver 620.70.10, CUDA 13.3, jax 0.12.1 |

Peaks (`peak.c`, `gpupeak.cu`): Mac f64 557–773 GFLOP/s on 16 threads (two runs), triad
163–187 GB/s; box CPU f64 259–284 GFLOP/s on 8 threads, triad 21.8–22.5 GB/s; box GPU
f64 130 GFLOP/s, f32 8195 GFLOP/s, triad 206 GB/s.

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
| Mac | 2026-12-02, −2 GHz, 16 devices, `--method direct` | 23 | 0.83 (repeat 0.59) |
| Mac | 2026-12-02, −2 GHz, 16 devices, `--method poles` (default) | 23 | 0.25 (repeat 0.001) |

Mac 16 devices: 133× against before. The 2026-12-02 rows ran with `--repeats 2` on a
loaded machine (load average about 10); the repeat reuses the compiled code and, for
"poles", the cached native plan (`native.plan`). Box GPU: 11.2×. Analysis and the solve-only
measurements: `notes/design/performance.md`.

## Tier-2 slab, `bench_slab.py`

One `chi_map` call at the owner cell (150 °C, −2 GHz, 5 W, waist 2.23 mm), 100 µm pixels,
default pumping table (23 velocity classes), padded box 288², GMRES tolerance 1e-6, float64,
Mac CPU. "Joint" is one GMRES over all classes (before 2026-12-02), "per class" one GMRES
per class under `jax.lax.map`. Seconds are the calls after the first (no compilation). The
machine was loaded during both runs (load average 9–13), so the times are upper bounds;
the memory is not affected.

| Window | Solve | s per slab | Peak RSS, GB | Residual |
|---|---|---|---|---|
| 128² | joint | 6.9 | 10.4 | 8.9e-7 |
| 128² | per class | 4.2–5.1 | 2.1 | 6.1e-7 |
| 192² | joint | 7.9 | 13.9 | 8.9e-7 |
| 192² | per class | 4.9–6.2 | 3.2 | 6.1e-7 |

χ at the window centre agrees between the two solves to 7e-7 relative, inside the tolerance.
