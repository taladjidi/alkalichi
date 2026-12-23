# March start: order and scaling picked from the measured miss (2026-12-23)

`chi_map` and `chi_maps` start each marched slab from an extrapolation of the solutions before it. Until now the order was fixed (quadratic
with one beam, linear with two, [start-order](2026-12-22-start-order.md)) and a threshold on the intensity sums said when to scale it.
Now each solved slab says which start would have predicted it best, and the next slab uses that one (`_best_start` in `alkalichi/slab.py`,
`SlabState.start_rule`). The candidates are orders 1 to 3 plain (at most 2 with two beams), and orders 2 and 3 scaled by the intensity sums.
The miss is measured on 4112 entries of the deviations: 257 evenly spaced runs of 16.

Marches take 0.86 to 0.89 of the time on average. At −2.5 GHz, 150 °C the plane marches are unchanged within 3 %; at 120 °C, −1.5 GHz they take 0.41 to 0.48.
Where the gain is largest χ is also less accurate at the same tolerance (see "Error of χ").

## Configuration

- "Before" is 4b264ab; "after" is the same commit with the pick.
- One beam: 87Rb D2, detuning from F2_F3p, waist 2.23 mm, 3 % rms intensity noise above 100 µm, 256² over 12.8 mm, 60 slabs of 1 mm or
  50 of 4 mm; 6 velocity classes at −2.5 GHz, 42 to 79 in the other cases.
- Two beams: −3.64/+2.50 GHz, 150 °C, 5 W and 0.14 W, defect waist 1 mm (60 slabs of 1 mm) or 0.2 mm (50 of 4 mm).
- Radial: 1024 nodes, the azimuthal mean of the one-beam march. Trapped: the first 20 slabs of the 4 mm march, on a window holding the cell.
- The intensities were recorded once with the "before" build (split step with the slab's own χ), so both builds solve the same slabs.
- Default tolerance (1e-5) and mesh. Time is that of the whole `chi_map` call (start, solve, readout, pick), summed from the second slab on.
- Apple M3 Max for `"metal"` and `"native"`, RTX 3050 for `"cuda"`, one job at a time. Mean of three rounds before and two after. Rounds agree within 6 %,
  but for the trapped march: 36 % on the CPU, 18 % on CUDA.

## Timings

Each cell: operator calls after / before; seconds before → after, **ratio of the times**.

| March | `"metal"` | `"native"` | `"cuda"` |
|---|---|---|---|
| one beam, 150 °C, −2.5 GHz, 5 W, 1 mm | 1.01; 0.595 → 0.596, **1.00** | 1.02; 1.2 → 1.23, **1.02** | 1.03; 0.97 → 0.998, **1.03** |
| the same, 1 W | 0.99; 0.488 → 0.489, **1.00** | 1.00; 0.956 → 0.938, **0.98** | 1.00; 0.83 → 0.847, **1.02** |
| the same, 5 W, 4 mm slabs | 1.04; 0.743 → 0.758, **1.02** | 1.00; 1.31 → 1.31, **1.00** | 1.01; 0.944 → 0.963, **1.02** |
| 150 °C, −1.5 GHz, 5 W | 0.87; 9.24 → 7.65, **0.83** | 0.93; 21.4 → 19.9, **0.93** | – |
| 120 °C, −1.5 GHz, 5 W | 0.42; 6.34 → 2.79, **0.44** | 0.39; 40.2 → 16.3, **0.41** | 0.38; 18 → 8.64, **0.48** |
| 120 °C, −1.0 GHz, 5 W | 0.58; 11.4 → 6.55, **0.57** | – | 0.52; 31.9 → 18.6, **0.58** |
| the same, 4 mm slabs | 0.96; 21.5 → 20.4, **0.95** | 0.89; 104 → 92.3, **0.89** | – |
| 120 °C, −0.5 GHz, 5 W | 0.87; 14.2 → 12.2, **0.86** | – | – |
| the same, 1 W | 0.98; 15.2 → 14.9, **0.98** | – | 0.98; 44.6 → 43.4, **0.97** |
| two beams, 1 mm slabs | 0.98; 6.04 → 5.97, **0.99** | 0.99; 25.5 → 25.1, **0.99** | 0.99; 11.8 → 11.7, **0.99** |
| two beams, 4 mm slabs, narrow defect | 1.00; 10.5 → 10.4, **0.99** | 1.00; 38.2 → 38.2, **1.00** | 1.00; 16.7 → 16.8, **1.00** |
| radial, 150 °C, −2.5 GHz, 5 W | 0.98; 0.123 → 0.128, **1.05** | 0.99; 0.0395 → 0.0445, **1.13** | 0.98; 0.188 → 0.202, **1.07** |
| radial, 120 °C, −1.0 GHz, 5 W | 0.46; 0.385 → 0.348, **0.90** | 0.39; 0.394 → 0.2, **0.51** | 0.46; 0.746 → 0.633, **0.85** |
| trapped, 150 °C, −2.5 GHz, 5 W, 4 mm | 0.98; 14.2 → 14.2, **1.00** | 0.71; 17.9 → 17.7, **0.99** | 1.05; 70 → 76.2, **1.09** |
| geometric mean | 0.83; **0.88** | 0.81; **0.86** | 0.81; **0.89** |

The radial march at −2.5 GHz loses 5 to 13 %: its slabs take 0.7 to 3 ms and the pick adds about 0.1 to 0.2 ms. The trapped marches are within their own spread.

## Error of χ

Largest error of the last slab's χ over the contrast, against a cold `"native"` solve at a tolerance of 1e-9. "Cold" is a `"native"` solve without a start, at the default tolerance.

| March | `"metal"` before → after | `"native"` before → after | Cold |
|---|---|---|---|
| 150 °C, −2.5 GHz, 5 W | 9.6e-6 → 9.4e-6 | 1.4e-6 → 1.4e-6 | 1.9e-6 |
| 120 °C, −1.5 GHz, 5 W | 2.3e-5 → 7.2e-5 | 2.0e-5 → 8.8e-5 | 1.0e-4 |
| 120 °C, −1.0 GHz, 5 W | 3.3e-5 → 1.1e-4 | – | 1.1e-4 |
| 120 °C, −0.5 GHz, 1 W | 1.2e-4 → 1.8e-4 | – | 7.3e-5 |
| 120 °C, −0.5 GHz, 5 W | 1.1e-3 → 9.3e-4 | – | 4.2e-4 |
| radial, 120 °C, −1.0 GHz, 5 W | 1.6e-5 → 9.0e-5 | 2.5e-5 → 1.3e-4 | 4.0e-5 |

A closer start stops after fewer iterations at the same residual, and leaves more error in χ. The gain is not only that: at a tighter tolerance, chosen so that the
error is the one of before (largest of three slabs), the march is still faster but for the radial one on Metal.

| March | Method | Before, 1e-5 | After, tighter tolerance | Time ratio | At 1e-5 |
|---|---|---|---|---|---|
| 120 °C, −1.5 GHz, 5 W | metal | 6.30 s, 3.3e-5 | 5e-6: 3.43 s, 3.1e-5 | 0.54 | 0.44 |
| 120 °C, −1.5 GHz, 5 W | native | 39.6 s, 2.6e-5 | 2.5e-6: 20.9 s, 2.1e-5 | 0.53 | 0.41 |
| radial, 120 °C, −1.0 GHz, 5 W | metal | 0.38 s, 2.6e-5 | 2.5e-6: 0.41 s, 1.8e-5 | 1.08 | 0.92 |
| radial, 120 °C, −1.0 GHz, 5 W | native | 0.39 s, 3.0e-5 | 2.5e-6: 0.24 s, 2.1e-5 | 0.62 | 0.51 |

One round each. On the radial Metal march, 5e-6 gives 3.0e-5 in 0.38 s: the time of before.

## Size of the sample

The first version read 1 entry in 64. That cost 0.7 to 10 ms a slab on the plane marches and made the −2.5 GHz marches 10 to 16 % slower on Metal. Most of it was
the arithmetic on the samples (0.62 of 1.0 ms at 6 classes, 7.4 of 8.6 ms at 79); one Gram matrix for all candidates was no faster.
A fixed sample picks as well. Ten Metal marches (nine plane, one radial), relative to 1 entry in 64:

| Sample | Calls, mean | Calls, range | Time, mean | Pick, ms a slab (plane) |
|---|---|---|---|---|
| 1 entry in 64, in 257 runs | 1.000 | 1.000 to 1.000 | 1.000 | 0.71 to 10.10 |
| 257 × 64 | 1.006 | 0.989 to 1.025 | 0.962 | 0.21 to 0.28 |
| **257 × 16** | 0.992 | 0.926 to 1.027 | 0.944 | 0.12 to 0.17 |
| 1021 × 16 | 0.991 | 0.956 to 1.012 | 0.953 | 0.23 to 0.30 |
| 1021 × 4 | 0.993 | 0.933 to 1.055 | 0.948 | 0.12 to 0.17 |
| 4093 × 4 | 0.989 | 0.951 to 1.014 | 0.957 | 0.30 to 0.36 |

One round each, on a probe that keeps the earlier slabs' samples; the package reads them again at each slab, and the timings above include that.
The probe also adds 0.4 ms a slab to every row, and up to 1.6 ms to the first, so the times rank the sizes and are not the gain itself.

## Not measured

Grids other than 256² and 1024 nodes, `"jax"` marches, and marches with the excitation transfer.
