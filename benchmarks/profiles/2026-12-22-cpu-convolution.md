# The CPU plane slab's convolution: FFTW against one kernel per column band (2026-12-22)

The CPU counterpart of the pruned transforms of the [CUDA](2026-12-22-cuda-convolution.md) and
[Metal](2026-12-22-metal-convolution.md) solves. The rows stay on FFTW. On the columns,
`native/cpu/columns.cpp` does the forward transform, the multiplier and the inverse of eight
columns at once, depth first, in one kernel: it reads and writes only the box rows between the
first and the last lit one, and skips the digit reversal by keeping the multiplier in the
transform's own order. The spectrum keeps those rows only.

The butterflies are those of the CUDA kernel, in one header (`native/cpu/butterflies.h`). A
side is split over the radices of `native/cpu/lit_plan.h`, the largest first: 540 = 15·12·3,
1080 = 15·12·6, 2160 = 16·15·9. A prime factor above 5 (a box without a wall is the window, of any
size) is left to an FFTW plan inside the kernel. On x86 the library stays baseline and the AVX2
kernels are picked at run time, as for the LU.

## Configuration

- Before: 6a523fa. After: the same tree plus this change. Three rounds, the two trees interleaved, in one queue slot,
  2026-12-22; medians over nine solves (three slabs per round).
- `benchmarks/bench_slab_march.py --method native`, windows of 12.8 mm: 128² (box 540²), 256² (1080²), 512² (2160²);
  87Rb, 150 °C, −2.5 GHz, 5 W, waist 2.23 mm; 6 classes × 5 populations, tolerance 1e-5, restart 30, float64 operator.
- M3 Max, 16 threads, load average 15 to 20 (this benchmark and other sessions).

## Result

Solve and, inside it, the columns' stage, ms, before → after:

| Window | Start | Calls | Solve | Columns |
|---|---|---|---|---|
| 128² | cold | 48 | 54.4 → 43.4 | 23.1 → 13.5 |
| 128² | previous slab | 30 | 35.3 → 25.4 | 14.4 → 8.4 |
| 128² | linear | 16 | 22.5 → 15.6 | 8.1 → 4.5 |
| 128² | quadratic | 13 | 16.5 → 11.5 | 6.3 → 3.6 |
| 256² | cold | 48 | 228.9 → 163.3 | 105.0 → 52.8 |
| 256² | previous slab | 30 | 137.0 → 94.0 | 64.8 → 33.1 |
| 256² | linear | 16 | 76.8 → 53.4 | 33.9 → 17.4 |
| 256² | quadratic | 13 | 63.4 → 44.4 | 27.6 → 14.3 |
| 512² | cold | 48 | 993.5 → 657.6 | 519.5 → 239.3 |
| 512² | previous slab | 30 | 595.5 → 393.2 | 326.9 → 150.8 |
| 512² | linear | 16 | 329.2 → 219.5 | 168.7 → 79.2 |
| 512² | quadratic | 13 | 263.7 → 183.1 | 139.8 → 68.0 |

The same on the box (Ryzen 3 4100, 8 threads, AVX2, load average 4 to 10), whose memory is slower:

| Window | Start | Solve | Columns |
|---|---|---|---|
| 128² | cold | 233.5 → 143.0 | 105.7 → 42.3 |
| 128² | linear | 79.6 → 53.8 | 34.0 → 14.0 |
| 128² | quadratic | 65.3 → 42.3 | 28.0 → 12.2 |
| 256² | cold | 1051 → 656 | 470 → 202 |
| 256² | linear | 376 → 242 | 152 → 68 |
| 256² | quadratic | 324 → 208 | 132 → 55 |
| 512² | cold | 6301 → 2775 | 3865 → 947 |
| 512² | linear | 2123 → 987 | 1205 → 299 |
| 512² | quadratic | 1772 → 906 | 1006 → 263 |

The calls are the same before and after. Each start takes the state of the slabs before it (none, the last one, or
an extrapolation from two or three).

Peak memory of the process, MiB: 569 → 542 at 128², 757 → 701 at 256², 2016 → 1896 at 512²; on the box 459 → 458, 724 → 693, 1882 → 1787.

The first call on a medium also creates its slab. One run, not a median: 368 → 105 ms to create at 512² and 184 → 52 at
256², since FFTW has only the rows left to plan; the first solve then takes 1096 → 754 ms and 256 → 195 ms.

## One field's columns, one thread

Forward, multiplier and inverse of all the columns of one real field, median of 25 calls (Mac) and 15 (box), ms;
machines not idle (load 8 of 16 and 4.5 of 8).

| Box, lit rows | M3 Max (NEON) | Ryzen 3 4100, AVX2 | Ryzen 3 4100, baseline (SSE2) |
|---|---|---|---|
| 540, 254 | 0.44 | 0.50 | 1.09 |
| 1080, 508 | 1.97 | 2.37 | 4.75 |
| 2160, 1016 | 9.35 | not measured | not measured |

Sides with a large prime cost more: 15.9 ms at 1021 with every row lit, M3 Max.

## Accuracy

Largest error of one kernel call over its largest output, against the direct sum in double: 1.7e-15 on M3 Max (every
side from 1 to 260, and 375, 540, 625, 1080, with one row, half of the rows, one more, and all of
them lit); 5.4e-16 on the box, AVX2 and baseline (sides to 40, and 125, 210, 504, 540).
`tests/test_slab_native.py` compares the whole operator's convolution with the closed form
of a periodic Gaussian kernel, on 143 sides and four masks: at most 5.9e-16 of the largest value on M3 Max (142 of the
sides, three of the masks) and 5.1e-16 on the box, for a tolerance of 1e-14.

χ moves by up to 6.6e-9 of its contrast cold and 9.2e-10 warm at 512² (M3 Max; 7.2e-9 and 1.0e-9 on the box, AVX2), and
less on smaller boxes. This is the solver's path, not the convolution: its Krylov vectors are float32, and scaling the input by
1 + 1e-15 moves χ by at least as much, differences under 4e-15 aside (2.7e-9 against 8.9e-10 at 512² with a tolerance of 1e-8; 2.4e-12 against 4e-14 at
1e-11). The CUDA solve, whose butterflies moved to the shared header, gives the same bits as before.
