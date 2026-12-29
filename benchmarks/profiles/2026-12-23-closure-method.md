# Metal or the CPU for a trapped medium and for the excitation transfer (2026-12-23)

`chi_map` closes a trapped medium, and one with the excitation transfer, by slab solves tighter than
`metal.DEVICE_MARGIN` (2e-6): the state is then float64 and every class is checked in float64 on the CPU. The box from
which `method=None` picks `"metal"` (`METAL_MIN_BOX_PIXELS`, 288²) was timed on plain solves above that margin. These are the closures' own timings.

## Configuration

- alkalichi 15eac4a, M3 Max, 16 threads, load average 2 to 10, alone in the job queue.
- 87Rb D2, 150 °C, −2.5 GHz from F2_F3p, 5 W, waist 2.23 mm, `default_transport`, tolerance 1e-5, 6 velocity classes, a window as wide as the cell. Transfer rates: `collision_rates(production_basis(), "D2", 423.15, 2.23e-3, transfer=True)`.
- A cold slab, then three warm ones, 3 % less power each; two rounds, the methods in alternate order. Seconds of round 1 / round 2.
- Script: `2026-12-23-closure-method.py`, run without arguments (160 and 272 pixels a side: boxes 360² and 576²), then with `384 512` (800² and 1080²).

## Trapped medium (`build_trapped_table`)

| Box | Method | Slab 0 (cold) | Slab 1 | Slab 2 | Slab 3 |
|---|---|---|---|---|---|
| 360² | native | 2.19 / 1.05 | 0.43 / 0.44 | 0.233 / 0.234 | **0.191 / 0.194** |
| 360² | metal | 1.44 / 1.17 | 0.55 / 0.55 | 0.315 / 0.322 | 0.308 / 0.317 |
| 576² | native | 2.22 / 2.04 | 1.00 / 1.00 | 0.446 / 0.441 | **0.367 / 0.367** |
| 576² | metal | 1.85 / 1.82 | 0.92 / 0.94 | 0.393 / 0.402 | 0.382 / 0.398 |
| 800² | native | 4.82 / 3.64 | 1.84 / 1.67 | 0.773 / 0.787 | 0.652 / 0.657 |
| 800² | metal | 2.82 / 2.59 | 1.33 / 1.36 | 0.706 / 0.705 | **0.441 / 0.424** |
| 1080² | native | 6.15 / 5.88 | 2.62 / 2.66 | 1.233 / 1.227 | 1.058 / 1.078 |
| 1080² | metal | 3.84 / 3.68 | 1.94 / 1.91 | 0.995 / 1.018 | **0.626 / 0.618** |

Mean of the three warm slabs, both rounds: the CPU is 1.37 times faster at 360²; Metal is 1.05 times faster at 576², 1.28 at 800² and 1.39 at 1080². The gap widens along the march: on slab 3 the CPU is 1.6 times faster at 360², and Metal 1.5 to 1.7 times from 800².
`method=None` therefore picks `"metal"` for a trapped medium from 576² (`TRAPPED_METAL_MIN_BOX_PIXELS`).
(Since 2026-12-29 a plane closes its rates on a radial grid and picks `"metal"` from the general 288², `METAL_MIN_BOX_PIXELS`.)

### Again on 2026-12-26, native ABI 39

The library contracts the table and factors with its own LU, the closure runs to 3e-5 in ln R and the slab solves to 3e-7
(1e-5 and 1e-7 above). Same configuration, arguments `160 208 272 384`.

| Box | Method | Slab 0 (cold) | Slab 1 | Slab 2 | Slab 3 |
|---|---|---|---|---|---|
| 360² | native | 0.680 / 0.473 | 0.169 / 0.166 | 0.057 / 0.057 | **0.065 / 0.066** |
| 360² | metal | 0.788 / 0.546 | 0.225 / 0.226 | 0.101 / 0.103 | 0.077 / 0.091 |
| 432² | native | 0.733 / 0.674 | 0.249 / 0.249 | 0.083 / 0.083 | **0.082 / 0.081** |
| 432² | metal | 0.685 / 0.651 | 0.290 / 0.290 | 0.089 / 0.090 | 0.091 / 0.092 |
| 576² | native | 1.125 / 1.053 | 0.440 / 0.445 | 0.162 / 0.161 | 0.127 / 0.127 |
| 576² | metal | 0.818 / 0.787 | 0.358 / 0.359 | 0.111 / 0.114 | **0.110 / 0.111** |
| 800² | native | 2.043 / 2.034 | 0.856 / 0.887 | 0.255 / 0.264 | 0.267 / 0.271 |
| 800² | metal | 1.334 / 1.157 | 0.554 / 0.560 | 0.180 / 0.179 | **0.177 / 0.176** |

Mean of the three warm slabs, both rounds: the CPU is 1.41 times faster at 360² and 1.14 at 432²; Metal is 1.26 times
faster at 576² and 1.54 at 800². The threshold stays at 576².

## Excitation transfer (`collision_rates(..., transfer=True)`)

| Box | Method | Slab 0 (cold) | Slab 1 | Slab 2 | Slab 3 |
|---|---|---|---|---|---|
| 360² | native | 0.460 / 0.130 | 0.069 / 0.070 | 0.031 / 0.030 | 0.029 / 0.033 |
| 360² | metal | 0.118 / 0.113 | 0.066 / 0.071 | 0.034 / 0.035 | 0.032 / 0.032 |
| 576² | native | 0.649 / 0.339 | 0.174 / 0.174 | 0.076 / 0.076 | 0.070 / 0.075 |
| 576² | metal | 0.234 / 0.225 | 0.131 / 0.131 | 0.064 / 0.064 | 0.063 / 0.064 |
| 800² | native | 1.126 / 0.781 | 0.420 / 0.409 | 0.176 / 0.179 | 0.162 / 0.162 |
| 800² | metal | 0.483 / 0.455 | 0.283 / 0.285 | 0.138 / 0.138 | 0.137 / 0.137 |
| 1080² | native | 1.881 / 1.576 | 0.819 / 0.819 | 0.357 / 0.369 | 0.345 / 0.335 |
| 1080² | metal | 0.969 / 0.974 | 0.601 / 0.612 | 0.286 / 0.310 | 0.280 / 0.297 |

A tie at 360², Metal ahead above it: the general threshold stands.

χ of the two methods differs by at most 6.8e-6 of the light-induced change on the last slab, over all rows. Boxes under 360² were not
timed: a window as wide as the cell on 137 pixels (box 288²) leaves annuli of the default photon mesh empty.
