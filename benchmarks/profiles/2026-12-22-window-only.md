# Plane slab solved on its window alone, `"native"` and `"cuda"` (2026-12-22)

Off the beam's window the vapour is dark, so its populations follow from those on the window
({mod}`alkalichi.window`), and the solve keeps the window's pixels only: 17 689 instead of 50 613 at 128²,
267 289 instead of 810 693 at 512². A setup, once per medium, forms the flights that meet the wall.

M3 Max (`"native"`, 16 threads) and RTX 3050 8 GB (`"cuda"`, mixed precision). Unless stated: tolerance 1e-5, 12.8 mm window
in the 12.7 mm radius cell, 87Rb at 150 °C, −2.5 GHz, 5 W, waist 2.23 mm; two beams at −2.5 and +2 GHz, the second 90 mW,
waist 0.5 mm, 1 mm off the axis. A march loses 1 % of the power and widens by 1 % a slab. Before: 9791863.
Cold: the best of three solves. Marched: the median of slabs 3 to 8, 3 to 5 with two beams. The native two-beam rows at 128² and 192²: the best of two
solves, and the mean of two marches' medians. Repaid: slabs of the march whose gain equals what the setup costs more than
before. The same code timed twice differs by up to 6 % on the Mac.

## One beam

| Method | Window | Detuning | Cold, ms | Marched, ms | Repaid |
|---|---|---|---|---|---|
| native | 144² | −2.5 GHz | 45 → 27 | 14.5 → 12.4 | 72 |
| | 192² | −2.5 GHz | 84 → 41 | 25 → 14 | 9 |
| | 256² | −2.5 GHz | 156 → 58 | 46 → 21 | 5 |
| | 512² | −2.5 GHz | 680 → 205 | 184 → 63 | 2 |
| | 128² | −1 GHz | 555 → 549 | 260 → 236 | 3 |
| | 256² | −1 GHz | 2334 → 905 | 934 → 406 | 1 |
| | 512² | −1 GHz | 8919 → 3031 | 3813 → 1281 | 1 |
| cuda | 192² | −2.5 GHz | 42.9 → 26.6 | 17.3 → 10.5 | 79 |
| | 256² | −2.5 GHz | 67.0 → 35.1 | 28.2 → 14.5 | 44 |
| | 512² | −2.5 GHz | 266 → 85 | 103 → 36 | 13 |
| | 128² | −1 GHz | 299 → 243 | 132 → 96 | 14 |
| | 256² | −1 GHz | 828 → 415 | 396 → 184 | 3 |

−2.5 GHz has 6 velocity classes, −1 GHz 92. At tolerance 3e-5, 192² on `"cuda"` is repaid in 109 slabs (16.5 → 10.1 ms).

Stages of a cold `"cuda"` slab, ms (pump, convolution, drain, sweeps, setup, readout), 50 → 52 calls:
at 256² 4.3, 29.6, 4.4, 17.9, 9.3, 0.7 → 2.8, 12.5, 1.5, 10.5, 4.7, 1.7;
at 512² 15.3, 136.8, 16.3, 61.9, 30.1, 4.2 → 8.6, 36.4, 4.7, 19.4, 10.8, 3.6.

## Two beams

| Method | Window | Classes | Temperature, tolerance | Cold, ms | Marched, ms | Repaid |
|---|---|---|---|---|---|---|
| native | 128² | 9 | 150 °C, 1e-5 | 578 → 443 | 170 → 157 | 1 |
| | 192² | 9 | 150 °C, 1e-5 | 1305 → 807 | 448 → 335 | 1 |
| | 128² | 9 | 170 °C, 1e-5 | 348 → 271 | 98 → 91 | 9 |
| | 192² | 9 | 170 °C, 1e-5 | 773 → 506 | 237 → 183 | 1 |
| | 256² | 9 | 150 °C, 1e-5 | 2399 → 1330 | 887 → 682 | 1 |
| | 256² | 9 | 150 °C, 3e-5 | 1755 → 980 | 451 → 400 | 3 |
| | 256² | 9 | 170 °C, 3e-5 | 1062 → 627 | 277 → 208 | 2 |
| | 256² | 15 | 150 °C, 1e-5 | 3548 → 1929 | 1545 → 1071 | 1 |
| cuda | 128² | 15 | 170 °C, 1e-5 | 249 → 225 | 85 → 70 | 38 |
| | 128² | 15 | 150 °C, 3e-5 | 306 → 254 | 80.7 → 79.2 | 383 |
| | 160² | 9 | 150 °C, 1e-5 | 407 → 297 | 146 → 117 | 18 |
| | 160² | 9 | 170 °C, 3e-5 | 180 → 137 | 58 → 43 | 40 |
| | 96² | 49 | 150 °C, 1e-5 | 707 → 710 | 177 → 151 | 25 |
| | 128² | 49 | 150 °C, 1e-5 | 985 → 876 | 279 → 231 | 13 |
| | 256² | 49 | 150 °C, 1e-5 | 3168 → 1818 | 1192 → 734 | 2 |
| | 128² | 249 | 150 °C, 1e-5 | 2869 → 2814 | 878 → 618 | 5 |

`"native"` keeps the whole cell above a tolerance of 1e-5 with two beams (`TWO_BEAM_WINDOW_SIZES`), so its rows at 3e-5 are
the window forced: at 128² and 150 °C it marches 95 → 109 ms, at 192² 225 → 243 ms.

Two cases above the size rule are not repaid by a march of 100 slabs, both on `"cuda"` at 3e-5 and neither slower: one beam at
192² (109 slabs) and 15 classes at 128² and 150 °C (383). The solve takes 1.3 to 1.8 times the calls, each on a third of the pixels.

## Setup

What the first slab of a medium costs more than before: on the Mac 0.10, 0.12, 0.12, 0.14 and 0.25 s at 64², 128², 192², 256² and
512² with one beam, 0.12 to 0.16 s with two; for `"cuda"` 0.5 to 0.7 s with one beam, 0.84 s at 512², and 0.5 to 1.4 s with two
beams (9 to 249 classes). A window refused by the estimate costs the first slab as much, and later ones 0.01 ms.

## Which slabs

By size and tolerance, never by a timing, so that a slab is always solved the same way. `WINDOW_SIZES` and `TWO_BEAM_WINDOW_SIZES` hold, per
method, the least unknowns of the whole cell (classes × levels × pixels), the least pixels in the cell and the loosest tolerance.

| Method | Beams | Unknowns | Cell pixels | Tolerance up to | From, in the 12.8 mm window |
|---|---|---|---|---|---|
| native | 1 | 1.9e6 | 50 000 | | 144² at −2.5 GHz, 128² at −1 GHz |
| native | 2 | | 50 000 | 1e-5 | 128² |
| cuda | 1 | 3.4e6 | | | 192² at −2.5 GHz, 96² at −1 GHz |
| cuda | 2 | 7e6 | | | 128² with 15 classes, 160² with 9 |

Below them the window was slower or not repaid, solved there on purpose:

- native, one beam, 96² (28 500 cell pixels): 7.3 → 9.8 ms marched at −2.5 GHz;
- native, two beams: 112 → 146 ms marched at 96²;
- cuda, two beams, 64² with 49 classes, tolerance 2e-5: 345 → 415 ms cold.

The whole cell is also solved below a tolerance of 2e-6, and where the estimated error is above 0.6 of the tolerance: a
14.4 mm window at 2e-5, or 12.8 mm at 100 °C and 1e-5.

A tolerance of 4e-6 turns the device's own acceptance off in the window, which is solved to 0.6 of it, 0.5 with two beams. The window
stays the faster (6 mm window, 64², 170 °C, `"cuda"`, marched): one beam at −1 GHz 143 → 76 ms, two beams 75 → 38 ms
(9 classes), 115 → 54 ms (15), 245 → 115 ms (49).

## Error

**Of the reduction** (`WindowSlab.error`, refused above 0.6 of the tolerance). Against χ of the whole cell, both solved far below it, in
60 cases (70 to 170 °C, velocity-changing cross-section × 0.1, 1 and 10, light over the whole window and in its corner): never
under the measured error, at most 0.55 of it used, 0.32 where the error is above 5e-7. The core on 48 pixels per
radius is estimated by its change from 32; against 128 pixels its error is 0.46 to 1.15 of that change.
At 150 °C the estimate is 6.9e-6, 5.2e-6, 4.1e-6, 4.5e-6 and 3.6e-6 at 64², 128², 192², 256² and 512².

**Of the slab.** Largest |χ − χ_ref| over max |χ_ref − χ(0)|, χ_ref the whole cell in float64 at 1e-9; cold / 4th slab, before → after.

| Case | native | cuda |
|---|---|---|
| one beam, 256², −2.5 GHz | 1.5e-6 / 6.0e-6 → 1.1e-6 / 1.9e-6 | 1.5e-6 / 7.2e-6 → 1.2e-6 / 1.9e-6 |
| one beam, 128², −1 GHz | 1.7e-5 / 1.4e-5 → 3.1e-6 / 3.2e-6 | 7.7e-6 / 7.4e-6 → 2.6e-6 / 5.7e-6 |

One beam is solved to 0.6 of the tolerance (`WINDOW_SHARE`), two to 0.5 (`TWO_BEAM_WINDOW_SHARE`): at equal residuals the window's
χ is the further off of the two. With two beams at 0.6, native, 128², 170 °C, a cold slab is 1.02 tolerances off where the whole
cell is 0.82; at 0.5 it is 0.89. Two beams, 9 classes, three pairs of powers and waists (5 W with 0.1 W or 1 W, 0.5 W with 90 mW) at 150, 160 and
170 °C, solved to 0.5, worst error in tolerances. Within the size and tolerance rule every slab is within the tolerance or nearer
χ_ref than the whole cell's; forced on the window at 3e-5, one of 18 native slabs is neither (1.04 against 1.01):

| | Tolerance | Whole cell, cold / 4th slab | Window, cold / 4th slab |
|---|---|---|---|
| native, 128² | 1e-5 | 1.05 / 1.99 | 0.89 / 1.29 |
| native, 192² | 1e-5 | 1.32 / 1.83 | 0.94 / 1.38 |
| native, 256² | 1e-5 | 1.42 / 1.84 | 1.12 / 1.31 |
| | 3e-5, forced | 1.07 / 2.11 | 0.81 / 1.04 |
| cuda, 192² | 1e-5 | 1.12 / 1.63 | 0.65 / 0.77 |
| | 3e-5 | 1.09 / 1.78 | 0.76 / 0.89 |

**Largest change of χ** from the whole cell's solve at 1e-5, which holds the errors of both: one beam 1.8e-5 `"native"` (128²,
−1 GHz, cold) and 9.0e-6 `"cuda"`; two beams of 9 classes (the three pairs above) 2.4e-5
`"native"` (128²; 2.2e-5 at 192² and 256²) and 2.0e-5 `"cuda"` (192² and 256²), both on the 4th slab.

## Memory

Peak resident memory of a 512² march at −1 GHz on the Mac: 12.95 → 4.25 GB. A one-beam slab on the device: 448 → 100 MiB at 256²,
1726 → 362 MiB at 512². Two beams with 249 classes at 128²: device peak 4384 → 2030 MiB; at 256² the whole cell runs out of the
8 GB after one slab and the window does not.
