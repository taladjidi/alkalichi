# A velocity class started from the classes before it (2026-12-22)

The plane slab solves one GMRES per velocity class. Each class now starts from its own start (zero, or the previous
slab's deviation) plus the correction the classes before it needed, extrapolated in the class index
(`native/cpu/class_starts.h`): up to order 2 with one beam, order 1 with two. Methods "native" and "cuda", plane grids.

## Configuration

- Before: `START_ORDER` 0, the solve of 01e3a96. After: this change.
- 87Rb, 150 °C, 5 W, waist 2.23 mm, 128² × 100 µm, tolerance 1e-5, restart 30, three marched slabs, the first from zero.
- "Structure": a random intensity modulation of that depth on the beam, partly redrawn from slab to slab; "smooth" has none.
- Machine: M3 Max, 16 threads, method "native". A probe build took the order cap from the environment, so both columns
  come from one library.

## Result

Operator calls (time) on slabs 1, 2 and 3.

| Case | Before | After |
|---|---|---|
| −2.5 GHz, 19 classes, smooth | 195, 114, 57 (0.23, 0.15, 0.07 s) | 136, 74, 45 (0.16, 0.09, 0.06 s) |
| −2.5 GHz, 19 classes, 50 % structure | 315, 197, 219 (0.40, 0.21, 0.25 s) | 181, 123, 136 (0.23, 0.13, 0.15 s) |
| −1 GHz, 99 classes, smooth | 1254, 647, 331 (1.57, 0.72, 0.48 s) | 731, 399, 290 (0.83, 0.45, 0.36 s) |
| −1 GHz, 99 classes, 50 % structure | 2164, 1314, 1444 (2.99, 1.58, 1.78 s) | 958, 640, 735 (1.11, 0.69, 0.91 s) |
| Two beams −2.5/−2.0 GHz, 829 classes, smooth | 25954 (not converged), 7518, 6735 (117, 30, 28 s) | 6160, 1968, 1800 (17.0, 6.6, 4.9 s) |

## Accuracy

The largest error of χ over the largest |χ|, against a solve at residual 1e-9 (two beams: 8e-7): 1e-6 to 9e-6 before and
5e-7 to 1e-5 after at −2.5 GHz; at most 4.6e-6 before and 4.1e-6 after with two beams. At −1 GHz it is 1e-5 to 2.4e-5
before and 8e-6 to 1.4e-5 after on the smooth beam, 1.2e-4 before and 1.3e-4 after with 50 % structure: the tolerance
bounds the residual, not χ.

## CUDA

RTX 3050, method "cuda" (float32 GMRES, accepted on the device), `benchmarks/bench_slab_march.py --slabs 5`, −2.5 GHz, 19 classes, smooth
beam, tolerance 1e-5, restart 30: the third slab, from zero, from the previous slab, and from the linear extrapolation of the last two. "Setup" is the
stage that prepares each class (drive, start, preconditioned start).

| Side | Start | Calls | Time (ms) | Setup (ms) |
|---|---|---|---|---|
| 128 | zero | 197 → 140 | 95 → 68 | 9.4 → 10.9 |
| 128 | previous | 115 → 80 | 50 → 43 | 7.0 → 11.2 |
| 128 | linear | 58 → 46 | 28.4 → 29.5 | 6.9 → 11.0 |
| 256 | zero | 197 → 140 | 250 → 177 | 24 → 26 |
| 256 | previous | 115 → 80 | 138 → 114 | 17 → 29 |
| 256 | linear | 58 → 46 | 79 → 80 | 16 → 29 |
| 512 | zero | 197 → 140 | 1052 → 734 | 95 → 88 |
| 512 | previous | 115 → 80 | 565 → 457 | 55 → 95 |
| 512 | linear | 58 → 46 | 312 → 312 | 51 → 95 |

A marched slab with the linear start gains no time there: forming the start and its differences in float64 costs what the 20 % fewer calls save.

## Limits

- Order 3 saves calls on the first slab only, and order 2 costs more than order 1 on marched slabs with two beams.
- Memory: one float64 and two float32 vectors of a class, 16 bytes per ground population and pixel (12 with two beams).
