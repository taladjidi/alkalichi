# Plane medium build: the windowed kernel on one quadrant (2026-12-22)

`nonlocal_medium` on a `PlaneGrid` spends 95 to 96 % of its time in the ballistic multiplier
(`ballistic._cell_multiplier`): the long-flight kernel is evaluated on every pixel of the box, nine
times for the periodic images, although it vanishes beyond twice the cell radius plus a taper. It
is now evaluated on the quadrant x, y ≥ 0, only on the pixels within reach, for the four images that
can reach it, and mirrored. The short-flight part is computed on the rows kx ≥ 0 and mirrored too.

## Configuration

- Before: `ballistic.py` of ad38258. After: ad38258 plus this change.
- 87Rb D2, 150 °C, −2.5 GHz from F2_F3p, `default_transport` (cell radius 12.7 mm), float64.
- Apple M3 Max through the timing queue, load average 4.4 at the end; best of 5 calls in one process.

## Result

| Window | Box | Multiplier before | after | Medium before | after |
|---|---|---|---|---|---|
| 128², 12.8 mm | 540² | 25.7 ms | 6.3 ms | 27.0 ms | 7.5 ms |
| 256², 12.8 mm | 1080² | 96.4 ms | 20.0 ms | 100.4 ms | 24.4 ms |
| 512², 12.8 mm | 2160² | 382.8 ms | 82.5 ms | 396.9 ms | 96.6 ms |
| 255 × 201, 12.8 mm | 1080 × 864 | 77.7 ms | 16.5 ms | 81.1 ms | 19.8 ms |
| 300², 25.6 mm | 640² | 35.1 ms | 8.2 ms | 36.8 ms | 9.9 ms |

A medium is built once per march, so this is a fixed cost. For scale, a cold 256² slab takes 73 ms
on Metal and a warm one 8.6 ms (6 velocity classes, tolerance 1e-5, same machine).

## Accuracy

Largest difference between the two multipliers over the largest multiplier: 4.0e-17 to 1.6e-16 on
the five windows, 7.9e-17 on a box with an odd side (405 × 375). The multiplier stays even in kx to
the bit, which the CUDA and Metal slabs require.
