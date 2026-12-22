# The CUDA plane slab's setup stage in float32 (2026-12-22)

The setup stage prepares each velocity class: its drive, its start (`class_starts.h`) and the preconditioned start
y₀ = M⁻¹δ₀. It ran in float64 over one pass per quantity, and took 30 % of a marched slab. Now, in the float32 solve:

- the class starts and their differences are float32, and one kernel per order holds the sums in registers;
- the drive's norms of all classes come from one kernel;
- y₀ = M⁻¹δ₀ keeps its formula, an LU per pixel of the interpolated M, in float32 (`slab_pixel.h` `unprecondition`, also
  the radial solve's);
- the extrapolation of the marched start (`ak_cuda_combine`) is one kernel per number of terms.

The float64 solve computes as before. On the Mac the CPU and Metal libraries compile to the same machine code as before.

## Configuration

- Three variants: *before*; *two-term*, this change with y₀ = (1 − τS)δ₀ + (1 − τS)(δ₀ − M(1 − τS)δ₀), without an LU
  (rejected, see below); *LU*, this change. `ABI_VERSION` is the same in all.
- Tables headed "first runs": before = 8c3d367, and two-term on that tree. The others: all three on c951cef, interleaved, 3 rounds.
- `benchmarks/bench_slab_march.py --slabs 5 --method cuda`, 12.8 mm windows; 87Rb, 150 °C, −2.5 GHz, 5 W, waist 2.23 mm;
  tolerance 1e-5, restart 30; third slab, median of 3 interleaved rounds. 6 classes is the default mesh, 19 the uniform one.
- "Linear" is the start from the last two slabs, "quadratic" from the last three, the one-beam default since a46f6ad.
- Machine: RTX 3050 8 GB, one job at a time.

## Marched slabs

On c951cef, 6 classes, solve (setup stage) in ms. Calls are equal: 50 from zero, 17 linear, 14 quadratic.

| Side | Start | Before | Two-term | LU |
|---|---|---|---|---|
| 128 | zero | 25.6 (5.0) | 26.2 (4.4) | 26.1 (4.4) |
| 128 | linear | 12.1 (4.9) | 11.8 (4.3) | 11.8 (4.3) |
| 128 | quadratic | 11.1 (5.0) | 10.8 (4.3) | 10.6 (4.2) |
| 256 | zero | 67.6 (11.5) | 64.9 (8.9) | 65.0 (9.0) |
| 256 | linear | 31.6 (11.6) | 28.7 (8.6) | 28.8 (8.9) |
| 256 | quadratic | 29.1 (12.0) | 25.3 (8.3) | 25.6 (8.6) |
| 512 | zero | 280 (42.8) | 268 (31.9) | 269 (32.7) |
| 512 | linear | 122 (38.7) | 113 (30.6) | 114 (31.7) |
| 512 | quadratic | 111 (40.4) | 100 (30.1) | 102 (31.1) |

First runs: solve time, its setup stage, and the extrapolation before it (not in the solve time), in ms, before → two-term.
Calls are equal.

| Classes | Side | Start | Calls | Solve | Setup | Extrapolation |
|---|---|---|---|---|---|---|
| 6 | 128 | zero | 50 | 26.6 → 25.7 | 5.1 → 4.2 | |
| 6 | 128 | linear | 16 | 11.8 → 11.0 | 4.8 → 4.0 | 1.1 → 0.5 |
| 6 | 256 | zero | 50 | 68.0 → 64.6 | 11.8 → 8.8 | |
| 6 | 256 | linear | 16 | 31.0 → 27.2 | 11.8 → 8.3 | 4.2 → 1.9 |
| 6 | 512 | zero | 50 | 281 → 269 | 42.7 → 31.8 | |
| 6 | 512 | linear | 16 | 117 → 107 | 38.2 → 28.6 | 15.2 → 5.5 |
| 19 | 128 | zero | 140 | 65.0 → 62.4 | 10.2 → 7.3 | |
| 19 | 128 | linear | 49 | 28.4 → 26.0 | 10.2 → 7.8 | 3.2 → 1.5 |
| 19 | 256 | zero | 140 | 178 → 168 | 27.4 → 17.8 | |
| 19 | 256 | linear | 49 | 81.8 → 72.5 | 27.6 → 18.6 | 10.8 → 3.8 |
| 19 | 512 | zero | 140 | 735 → 698 | 91.2 → 53.2 | |
| 19 | 512 | linear | 49 | 325 → 288 | 96.7 → 58.5 | 41.5 → 12.7 |

First runs: kernel time over the last marched slab at 512² (nsys), ms, before → two-term. Only the y₀ column (and the total)
differs with the LU, which was not profiled: its whole setup stage is 1.0 ms longer at 512².

| Classes | All | Differences | Extrapolation | y₀ | Start | Drive norms |
|---|---|---|---|---|---|---|
| 6 | 103 → 81 | 12.0 → 7.9 | 12.9 → 3.4 | 9.1 → 1.9 | 2.1 → 1.6 | 1.1 (after) |
| 19 | 303 → 229 | 45.4 → 28.4 | 39.2 → 10.9 | 29.0 → 6.0 | 6.4 → 4.9 | 3.4 (after) |

Peak device memory does not grow (512², 19 classes: 2768 → 2752 MiB, two-term).

## Why the LU stays

The two-term y₀ is M⁻¹δ₀ up to the square of M's interpolation error, so it depends on the table's nodes per decade. A
slab started from its own solution should cost one call per class. It does with the LU, not with the two-term start:

| Table | Classes | Before | Two-term | LU |
|---|---|---|---|---|
| one beam, 64 per decade, 64² | 10 | 10 | 10 | 10 |
| one beam, 64 per decade, 64² | 19 | 19 | 19 | 19 |
| two beams, 8 per decade, 10 µm pitch | 5 | 5 | 15 | 5 |
| two beams, 8 per decade, 25 µm pitch | 5 | 5 | 18 | 5 |
| two beams, 8 per decade, 100 µm pitch | 5 | 5 | 19 | 5 |
| two beams, the tests' small table | 3 | 3 | 42 | 3 |
| excitation transfer, 1 per decade (tests) | 13 | 13 | 202 | 13 |

`tests/test_slab_cuda.py` `test_own_state_costs_one_call_per_class` fails on the two-term start (16 calls for 5 classes).

Other solves, solve time in ms (calls), before / two-term / LU; "marched" is the third slab after the cold one, each 1 % weaker,
"own" a restart from the last solution:

| Case | Cold | Marched | Own |
|---|---|---|---|
| two beams, 128² × 100 µm | 157 (287) / 155 (287) / 157 (287) | 21.1 (38) / 17.6 (39) / 19.1 (38) | 11.0 / 11.4 / 9.1 |
| two beams, 128² × 25 µm | 405 (760) / 403 (761) / 403 (760) | 33.9 (66) / 32.0 (71) / 31.7 (67) | 11.6 / 10.7 / 8.7 |
| two beams, 128² × 10 µm | 403 (763) / 397 (760) / 400 (764) | 48.8 (91) / 45.3 (93) / 47.3 (93) | 11.3 / 10.1 / 8.7 |
| two beams, 512 radial nodes | 9.1 (126) / 9.6 (126) / 9.6 (126) | 2.5 (18) / 2.8 (23) / 2.5 (18) | 2.1 / 2.5 / 2.1 |
| one beam, trapping, 256² × 100 µm | 684 (646) / 622 (707) / 612 (672) | 126 (98) / 146 (147) / 140 (133) | 391 (326) / 448 (467) / 435 (436) |

With trapping the solves of a slab run at 1e-7, where the rounding of a float32 y₀ costs calls: from the slab's own solution they
take 34 % more calls and 11 % more time than before. Summed over the cold slab and the three marched ones they take 1354 ms
against 1506.

## Accuracy

Largest error of χ over the largest light-induced change, against "native" at tolerance 1e-9, before → LU; marched slabs start
from the quadratic extrapolation:

| Side | Tolerance | From zero | Marched |
|---|---|---|---|
| 128 | 1e-5 | 1.38e-6 → 1.37e-6 | 6.95e-6 → 6.88e-6 |
| 128 | 1e-7 | 4.77e-8 → 4.75e-8 | 1.15e-7 → 1.12e-7 |
| 128 | 1e-9 | 8.94e-10 → 9.42e-10 | 1.38e-9 → 1.10e-9 |
| 256 | 1e-5 | 1.37e-6 → 1.37e-6 | 7.32e-6 → 7.34e-6 |
| 256 | 1e-7 | 4.80e-8 → 5.05e-8 | 1.16e-7 → 1.17e-7 |
| 256 | 1e-9 | 1.26e-9 → 1.63e-9 | 1.53e-9 → 1.58e-9 |

## Not gained

- Without the class differences (order 0) a marched slab with 6 classes takes the same time (18 calls instead of 16), but a cold one
  28 % more at 512² (345 against 269 ms).
- The kernel that advances the differences still takes 4 times its bandwidth floor (1.6 ms per class at 512²).
