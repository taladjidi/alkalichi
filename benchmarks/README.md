# Benchmarks

Timing and precision scripts for the χ(I) table. Every result below names its
configuration; rerun a script before quoting a number, and time under the machine's
timing lock so two runs never share the cores.

| Script | Measures |
|---|---|
| `bench_table.py` | wall time of `build_chi_table`, tracing and compilation included, as one JSON line |
| `precision.py` | "mixed" against "float64": max \|δχ\|, max relative error, χ(0) and phase error |
| `peak.c` | CPU f64 FMA peak and STREAM triad bandwidth, pthreads |
| `gpupeak.cu` | GPU f64 and f32 FMA peak and triad bandwidth |

```sh
uv run python benchmarks/bench_table.py --devices 16
uv run python benchmarks/bench_table.py --backend cuda
uv run python benchmarks/precision.py --devices 16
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

Mac 16 devices: 133× against before. Box GPU: 11.2×. Analysis and the solve-only
measurements: `notes/design/performance.md`.
