# Metal: a velocity class started from the classes before it (2026-12-22)

The CPU and CUDA libraries start each velocity class from its own start plus the correction the classes before it needed
(`native/cpu/class_starts.h`, [2026-12-22-class-starts](2026-12-22-class-starts.md)). Method "metal" now does it too, on plane grids, where the slab
itself starts from zero or from the previous slab's deviation alone: the first two slabs of a march. From an extrapolated
start (`EXTRAPOLATED_TERMS` = 2 terms or more, `native/metal/solve.cpp`) every class starts from its own start as before.

Metal solves several classes at once, on lanes. With class starts a lane takes consecutive classes, and its first class
starts from no other; without them the classes go to the lanes in turn, as before. From 512² the chained solve takes one lane
(`LARGE_GRID_CHAINED_LANES`) instead of two.

## Configuration

- Before: c951cef. After: this change.
- 87Rb D2, 150 °C, 5 W, waist 2.23 mm, a 12.8 mm window, tolerance 1e-5, restart 30, method "metal", default lanes. Four marched slabs, the power × 0.99
  and the waist × 1.01 from each to the next. The slabs start from zero, the previous deviation, two terms and three terms.
- 6 classes: the default mesh at −2.5 GHz. 99 classes: the default mesh at −1 GHz.
- Two beams: 128², the fluid beam as above and the defect beam a tenth of it, start orders up to two terms. 5 classes: the default mesh at
  −3.64/+2.5 GHz (8 repeats). 829 classes: −2.5/−2.0 GHz (1 repeat).
- "Fit cell": two beams at −3.6423/+2.5036 GHz, 145.8 °C, no wall, a 0.14 W defect beam of 1 mm waist (10 repeats).
- "Structure": a random intensity modulation of that depth on the beam; "smooth" has none.
- Machine: M3 Max, shared (load 5 to 24). The minimum over the repeats (12, 10 and 6 at 128², 256² and 512² with 6 classes; 5, 3 and 1 with 99, 2 with structure); two
  passes, before and after alternated, agree.

## Result

Time of `metal.slab_solve` in ms (operator calls), slabs 1 and 2, the ones that change.

| Case | Before, slab 1 | After, slab 1 | Before, slab 2 | After, slab 2 |
|---|---|---|---|---|
| 128², 6 classes, smooth | 11.2 (61) | 10.2 (58) | 5.9 (36) | 6.2 (36) |
| 256², 6 classes, smooth | 30.7 (61) | 27.9 (56) | 16.1 (36) | 16.5 (36) |
| 512², 6 classes, smooth | 153 (61) | 122 (50) | 75 (36) | 74 (30) |
| 256², 6 classes, 50 % structure | 56.8 (101) | 48.8 (89) | 21.6 (47) | 21.5 (47) |
| 256², 99 classes, smooth | 650 (1281) | 370 (785) | 277 (662) | 214 (436) |
| 256², 99 classes, 50 % structure | 1489 (2345) | 517 (1040) | 365 (846) | 248 (517) |
| 128², 99 classes, smooth | 208 (1280) | 114 (789) | 84 (662) | 67 (444) |
| 512², 99 classes, smooth | 3296 (1279) | 1823 (766) | 1585 (662) | 1057 (427) |
| 128², two beams, 5 classes, fit cell | 35.4 (171) | 36.5 (164) | 9.7 (63) | 11.4 (64) |
| 128², two beams, 5 classes | 65 (165) | 60 (160) | 14.5 (54) | 15.3 (55) |
| 128², two beams, 829 classes | 11032 (28928) | 4768 (11949) | 5190 (14388)* | 4664 (10476)* |

\* Class 10 of this mesh keeps a residual of 1.8e-4, before and after, so the solve raises; the time is taken with the certificate check off.
Its Doppler weight is 1e-17, and the error of χ on that slab is 2.4e-6 before and 6.1e-6 after.

Slabs 3 and 4 are left on the old path because class starts cost time there. In a probe build that kept them on, with 99 classes at 256², smooth, they took 162 and
150 ms against 151 and 122, with calls 316 and 299 against 359 and 275; with 50 % structure 189 and 200 ms against 187 and 131. What is left
of the error after an extrapolated start is noise from class to class, and forming the differences and taking the classes in blocks costs
time. Two beams with 829 classes are the exception: class starts would take slabs 3 and 4 from 5355 and 4455 ms to 4745 and 3549. The rule leaves
that out.

Slabs 3 and 4 of the final code, on the old path but from the new solutions of slabs 1 and 2, in ms (calls):

| Case | Before, slab 3 | After, slab 3 | Before, slab 4 | After, slab 4 | Four slabs, before → after |
|---|---|---|---|---|---|
| 256², 6 classes, smooth | 9.1 (18) | 9.1 (18) | 7.6 (12) | 7.2 (12) | 63 → 60 |
| 512², 6 classes, smooth | 43.8 (18) | 44.6 (18) | 33.9 (12) | 34.9 (12) | 304 → 276 |
| 128², 99 classes, smooth | 46.9 (360) | 51.0 (389) | 37.9 (273) | 35.6 (253) | 377 → 268 |
| 256², 99 classes, smooth | 152 (359) | 166 (392) | 124 (275) | 118 (259) | 1197 → 864 |
| 512², 99 classes, smooth | 905 (359) | 986 (393) | 718 (272) | 667 (254) | 6504 → 4534 |
| 256², 99 classes, 50 % structure | 189 (452) | 219 (514) | 137 (295) | 147 (318) | 2196 → 1146 |
| 128², two beams, 5 classes, fit cell | 9.3 (62) | 8.3 (59) | 9.9 (65) | 9.6 (64) | 64 → 66 |

With 99 classes slab 3 takes 9 to 16 % longer, with as many more calls: its start extrapolates two solutions whose errors now differ.

With 99 classes at 512² one lane also beats two: 1823 against 2023 ms from zero, 1057 against 1142 ms from the previous deviation.

One lane or two at 512², 6 classes: 122 against 153 ms from zero, 74 against 74 ms from the previous deviation. At 128² and 256² one lane is slower
(15.4 against 10.2 ms and 31.3 against 27.9 ms from zero).

## Accuracy

The largest error of χ over the largest |χ|, against native float64 at 1e-9, slabs 1 and 2: with 6 classes 1.0e-6 to 7.4e-6 before and 6e-7 to 9.2e-6 after;
with 99 classes 7.7e-6 and 2.0e-5 before, 9.5e-6 and 1.2e-5 after on the smooth beam, 1.1e-4 and 1.7e-4 before, 6.4e-5 and 2.5e-5 after with 50 %
structure. The tolerance bounds the residual, not χ.

On one lane Metal takes the calls of "native" exactly (180 at 1e-5 and 235 at 1e-6 on the 23-class test medium with every class checked in float64), and χ agrees to
1.5e-7.

## Limits

- On more than one lane the solution of a chained solve depends on the lane count, within the tolerance. From an extrapolated start it does not.
- Memory: one more start and two float32 differences of a class (one with two beams) per lane, 12 bytes per ground population and pixel (8 with two beams), allocated for every
  solve, also from an extrapolated start: about 97 MB at 512² on two lanes.
