# Setup of the window solve: the wall core folded by mirror symmetry (2026-12-23)

The first slab of a medium solved on its window forms the flights that meet the wall ({mod}`alkalichi.window`,
[window-only](2026-12-22-window-only.md) "Setup"). On the RTX 3050 box this setup, on the CPU, took 0.6 s of the first slab's 0.73 s at 256².
Three changes, before (983ba9d) and after:

- Where the cell and the window with its margin are their own mirror images (a pixel on the cell's centre), a source and its images serve one Lanczos run: up to four
  parities, so a quarter of the runs (`_folds`, `_folded`). Off centre along one axis, half of them.
- The coarse mask of the cell is formed once.
- The kernels are even, so they are transformed on a quadrant (`_even_transform`).

87Rb D2, 150 °C, one beam of 5 W, waist 2.23 mm, −2.5 GHz (6 classes) unless stated; 12.8 mm window in the 12.7 mm radius cell;
tolerance 1e-5. Times of whole calls, through each machine's job queue.

## First slab

`"native"` on the M3 Max (16 threads): medians of 7 media, two interleaved rounds per code. `"cuda"` on the RTX 3050 with a Ryzen 3 4100 (8 threads):
medians of 4 media, one round per code, and another round of the new code gave up to 26 % more. The two beams: −3.6423 GHz, and 0.14 W, waist 1 mm, at +2.5036 GHz.

| Method | Window | Case | First slab | of which wall setup | Cold slab, setup done |
|---|---|---|---|---|---|
| native | 192² | −2.5 GHz | 148–149 → 116 ms | 105–106 → 73–74 ms | 37 → 36 ms |
| native | 256² | −2.5 GHz | 182–184 → 142 ms | 120–121 → 80 ms | 56 → 55 ms |
| native | 512² | −2.5 GHz | 433–434 → 328–329 ms | 228 → 124 ms | 184–185 → 184–185 ms |
| cuda | 256² | −2.5 GHz | 730 → 380 ms | 598 → 314 ms | 34 → 34 ms |
| cuda | 512² | −2.5 GHz | 1151 → 760 ms | 1005 → 614 ms | 86 → 86 ms |
| cuda | 256² | −1 GHz | 1062 → 785 ms | 600 → 303 ms | 419 → 418 ms |
| cuda | 512² | −1 GHz | 2197 → 1777 ms | 1018 → 585 ms | 1113 → 1119 ms |
| cuda | 256² | two beams | 923 → 610 ms | 650 → 339 ms | 223 → 224 ms |

At 128² one beam is solved on the whole cell and has no wall setup.

## Same result

The setup alone (`with_wall`) on the box, medians of 5. Change: of the core, over its largest element. The folded
sources need a tighter stop (`CORE_RTOL` 2.5e-7, from 1e-6) to leave no more error in χ than before, and the cores differ by what each
run leaves; run to a tight tolerance they agree to 0.7 to 2.1e-9. The multipliers agree to 3.3e-16. Error: the estimate `with_wall` returns, which must stay below its bound of 6e-6
for the window to be used.

| Window | Setup | Change of the core | Error, before → after |
|---|---|---|---|
| 256², centred on a pixel | 603 → 350 ms | 9.8e-5 | 4.5e-6 → 4.5e-6 |
| 256², centred between two pixels along x | 579 → 397 ms | 9.2e-5 | 4.4e-6 → 4.7e-6 |
| 256 × 192 | 574 → 313 ms | 1.6e-4 | 3.0e-6 → 2.4e-6 |
| 512² | 1243 → 635 ms | 1.0e-4 | 3.5e-6 → 3.3e-6 |
| 128², 6 mm | 542 → 296 ms | 3.3e-4 | 2.3e-6 → 6.0e-7 |
| 256², off centre along one axis | 569 → 406 ms | – | 1.12e-5 → 1.13e-5 (refused by both) |
