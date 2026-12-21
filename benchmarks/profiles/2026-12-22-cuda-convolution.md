# The CUDA plane slab's convolution: cuFFT against the fused, pruned transform (2026-12-22)

The box of a plane slab is mostly dark: at 256² × 50 µm, 508 of its 1080 rows hold a pixel of the
cell. cuFFT transforms them all, and the multiplier is a pass of its own. `native/cuda/lit_fft.cu`
transforms the rows that hold a pixel, then does each column's forward transform, multiplier and
inverse in one kernel, and brings back the same rows. The pixel kernels run over the cell's
pixels instead of the box's.

## Configuration

- Before: 8efa01a. After: the same tree plus this change. Both in one queue slot, 2026-12-21.
- `benchmarks/bench_slab_stages.py --method cuda`, windows 256² × 50 µm (box 1080²) and 512² × 25 µm
  (box 2160²); 87Rb, 150 °C, −2.5 GHz, 5 W, waist 2.23 mm; 19 classes × 5 populations, tolerance 1e-5,
  restart 30. "Warm" starts from the previous slab's state.
- Machine: RTX 3050 8 GB, load average 2.7 to 4.0 (other sessions share the box).

## Result

| Window | Solve | Calls | Before | After | Pump | Convolve | Drain | Sweeps | Setup |
|---|---|---|---|---|---|---|---|---|---|
| 256² | cold | 199 | 725 ms | 253 ms | 45.8 → 16.4 | 493.7 → 111.4 | 18.0 → 14.1 | 83.3 → 83.0 | 81.3 → 24.2 |
| 256² | warm | 93 | 325 ms | 113 ms | 21.6 → 7.8 | 230.7 → 52.1 | 13.0 → 9.3 | 25.3 → 25.0 | 32.5 → 15.2 |
| 512² | cold | 199 | 2489 ms | 1067 ms | 181 → 60 | 1627 → 542 | 69 → 54 | 304 → 304 | 297 → 97 |
| 512² | warm | 93 | 1123 ms | 465 ms | 85 → 28 | 760 → 253 | 50 → 35 | 86 → 85 | 131 → 52 |

Setup holds one convolution per class (the first residual), so it falls with it. The slab takes
112 MiB instead of 210 at 256² and 408 instead of 634 at 512²; the solve's peak does not change.

The convolution alone, 3 complex fields: 1080² float32 2.48 → 0.565 ms, float64 12.7 → 6.52 ms;
2160² float32 8.17 → 2.70 ms, float64 65.4 → 28.2 ms.

## Accuracy

- Against cuFFT, one convolution: at most 3.1e-7 of the largest value in float32, 6.9e-16 in float64.
- float64 residual minus float32 residual over the classes at 256²: at most 6.29e-8 (5.95e-8 with cuFFT), 32 times below
  `DEVICE_MARGIN` (2e-6), which stays.
- `tests/test_slab_cuda.py` checks χ against the CPU library on boxes that take every radix, on odd sides, and on two
  boxes with a prime factor above 5, which stay on cuFFT.
