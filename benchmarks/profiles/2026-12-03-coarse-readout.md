# Coarse populations, fine readout: accuracy and cost, 2026-12-03

`chi_map` with an intensity `f` times finer than the window (the populations solved on the window,
interpolated and read out on the fine grid in one pass, `ak_slab_fine_chi`): how far it is from
the solve on the fine grid, and what it costs against that solve.

## Configuration

- Machine: MacBook Pro M3 Max, 12 P + 4 E cores, 48 GB. Ceilings from `benchmarks/README.md`
  "Machines": f64 FMA 52.8 GFLOP/s on 1 thread, 628 on 12; triad 172 GB/s on 16 threads.
- Commit f143dff with the coarse-readout change for the 1024² cost rows and the memory split
  (re-measured 2026-12-03); commit 0ec07e7 with the change for everything else, each table naming
  its commit. Native library, float64, build flags of
  `CMakeLists.txt:28-39` (`cmake -DCMAKE_BUILD_TYPE=Release`).
- Cost: `benchmarks/bench_slab_fine.py`, 150 °C, −2 GHz (V = 23 velocity classes, g = 5,
  n_e = 115), 5 W Gaussian beam of waist 2.23 mm, tolerance 1e-5 (`SOLVE_TOLERANCE`), cold
  solve then a warm one on the intensity ×0.9 (`WARM_FACTOR`). Readout: best of 3. Load average (1 min)
  4.4–13.3 at 0ec07e7 and 4.1–12.1 at f143dff: other sessions' jobs ran outside the task-spooler
  queue, so the wall times carry about ±5 %.
- Accuracy: 150 °C, −2.5 GHz, 512² × 25 µm fine window (12.8 mm), tolerance 1e-5; the reference is
  `chi_map` on the fine grid. Error: max over the lit pixels (I > 10⁻³ I_max) of
  |χ − χ_ref| / max |χ_ref − χ(0)|, rms in brackets.

## Choices measured (0ec07e7)

Restriction of the intensity to the window (point sampling, block average, tent, Fourier crop)
and interpolant of the deviation (cubic Lagrange, Catmull–Rom, prefiltered cubic B-spline,
quintic Lagrange, Fourier, linear). "Fine solve sampled" interpolates the fine solve's own deviation
at the window pixels: the floor of the interpolant alone.

| plane | row | f | cubic Lagrange | cubic B-spline | quintic Lagrange |
|---|---|---|---|---|---|
| vortex pair, 4 cm | fine solve sampled | 2 | 8.2e-3 | 6.6e-3 | 7.1e-3 |
| | point | 2 | 9.8e-3 (7.3e-5) | 8.4e-3 (6.9e-5) | 8.8e-3 (6.9e-5) |
| | point | 4 | 1.8e-2 (2.4e-4) | 1.6e-2 (2.4e-4) | 1.8e-2 (2.4e-4) |
| | point | 8 | 3.3e-2 (5.2e-4) | 3.4e-2 (5.9e-4) | 3.4e-2 (5.5e-4) |
| vortex pair, 12 cm | fine solve sampled | 2 | 7.0e-4 | 1.8e-4 | 2.8e-4 |
| | point | 2 | 6.9e-4 (3.2e-5) | 2.0e-4 (2.0e-5) | 3.0e-4 (2.2e-5) |
| | point | 4 | 5.5e-3 (2.4e-4) | 3.9e-3 (1.9e-4) | 3.8e-3 (2.0e-4) |
| | point | 8 | 6.3e-2 (2.4e-3) | 6.0e-2 (2.3e-3) | 6.1e-2 (2.4e-3) |

The block-centred average loses to point sampling everywhere but the 4 cm plane at f = 8
(1.9e-2): at 12 cm 2.6e-3 against 3.0e-4 (f = 2) and 9.2e-3 against 3.8e-3 (f = 4), and next to
the wall 1.5e-4 against 1.1e-5 (f = 4). On the 4 cm plane the error sits at the rim of the
cores (I/I_max 0.13–0.16) for every interpolant, and the interpolant alone reaches 85 % of it: the
limit there is the sampling of the core by the window, not the kernel. Kept: point sampling and
quintic Lagrange through the stencil pixels inside the cell. The prefiltered B-spline is
1.5× better only at 12 cm, f = 2, and would need a prefiltered copy of the deviation (0.6 GB at a
512² window) and a mask-aware prefilter at the wall.

## Accuracy of the kept scheme (0ec07e7)

| field | f = 2 | f = 4 | f = 8 |
|---|---|---|---|
| Gaussian 5 W | 1.8e-5 | 1.8e-5 | 1.8e-5 |
| beam two waists from the wall, every pixel | 5.0e-5 | 3.1e-4 | 8.7e-4 |
| vortex pair, 4 cm | 8.8e-3 | 1.8e-2 | 3.4e-2 |
| vortex pair, 12 cm | 3.0e-4 | 3.8e-3 | 6.1e-2 |
| Gaussian, 1024² × 12.5 µm, −2 GHz (0ec07e7; f143dff: 3.7e-5 at f = 2, see Cost) | 3.3e-6 | 3.7e-5 | 3.7e-5 |

Next to the wall the worst pixel is the last fine pixel inside it (r = 12.699 mm), where the
stencil extrapolates one-sidedly; reading the taps off the cell as 0 instead gave 3.4e-2 to 6.1e-2.

The 20 cm march of the vortex pair (`.agent/operating/vortex_precession.py`: 200 µm apart, cores
50 µm, 1 mm slabs, tolerance 1e-6, 512² × 25 µm fine window, f = 2) ends with the pair at:

| run | angle | separation |
|---|---|---|
| fine grid | +51.04° | 438.5 µm |
| f = 2, point sampling, quintic (kept) | +50.42° | 438.6 µm |
| f = 2, block-centred average, quintic | +50.69° | 438.6 µm |
| f = 2, block average and scipy cubic zoom (the 2026-12-02 throwaway) | +51.08° | 440.0 µm |

The 50 µm cores are one window pixel wide at f = 2. The block average halves the angle error but
is 9× worse on the static 12 cm plane. The angle residual of the kept scheme, −0.6° over 20 cm,
is not settled. The march takes 43.6 s.

## Cost

| commit | fine window | f | window | solve cold s (operator calls) | solve warm s (calls) | warm call s | readout ms, 8 / 12 / 16 threads | roofline share, 12 threads | peak RSS GB |
|---|---|---|---|---|---|---|---|---|---|
| f143dff | 1024² × 12.5 µm | 2 | 512² | 2.11–2.14 (191) | 1.12 (135) | 1.14–1.17 | 42.9 / 28.7–29.1 / 25.4 | 0.24 | 3.99 |
| f143dff | 1024² × 12.5 µm | 4 | 256² | 0.63 (191) | 0.30 (135) | 0.32 | 36.9 / 25.2 / 22.8 | 0.25 | 1.35 |
| f143dff | 1024² × 12.5 µm | 8 | 128² | 0.19 (191) | 0.064 (135) | 0.086 | 33.5 / 22.7 / 20.2 | 0.26 | 0.68 |
| f143dff | same grid 1024² × 12.5 µm | 1 | 1024² | 7.42 (191) | | 4.44 | | | 8.69 |
| 0ec07e7 | 1024² × 12.5 µm | 2 | 512² | 2.05 (189) | 1.34 (134) | 1.37 | 42.9 / 29.2 / 26.0 | 0.23 | 3.78 |
| 0ec07e7 | 1024² × 12.5 µm | 4 | 256² | 0.62 (189) | 0.35 (134) | 0.36 | 37.2 / 25.3 / 22.8 | 0.25 | 1.30 |
| 0ec07e7 | 1024² × 12.5 µm | 8 | 128² | 0.21 (189) | 0.081 (134) | 0.10 | 33.6 / 22.5 / 20.2 | 0.26 | 0.66 |
| 0ec07e7 | 2048² × 6.25 µm | 2 | 1024² | 8.09 (189) | 5.22 (134) | 5.27 | 173 / 119 / 110 | 0.23 | 14.0 |
| 0ec07e7 | 2048² × 6.25 µm | 4 | 512² | 2.08 (189) | 1.37 (134) | 1.46 | 149 / 101 / 91.2 | 0.25 | 3.98 |
| 0ec07e7 | 2048² × 6.25 µm | 8 | 256² | 0.64 (189) | 0.35 (134) | 0.44 | 136 / 91.4 / 81.9 | 0.26 | 1.47 |
| 0ec07e7 | same grid 1024² × 12.5 µm | 1 | 1024² | 7.70–7.79 (189) | | 5.15–5.21 | | | 7.92 |

The 2048² rows were not re-measured on f143dff (shared queue). The same-grid rows are the solve on
the 1024² window: cold call 7.8 s at f143dff. Warm call 3.9×, 14× and 52× faster at f = 2, 4 and 8
on f143dff (3.8×, 14× and 51× at 0ec07e7). At f143dff the fine readout of f = 2 differs from the
same-grid χ by 3.7e-5 (3.3e-6 at 0ec07e7), the size of the f = 4 and f = 8 errors: not
investigated; both solves stop at tolerance 1e-5 against the new reference of f143dff.

The solve also reads χ out on the window (`stage_ms[5]`), which the fine mode discards:
4.6–4.8, 1.1 and 0.34 ms of the warm solve at f = 2, 4 and 8 (f143dff), 0.4 % of the warm call.
`ak_slab_solve` has no flag to skip it (`chi` must not be null, `native/cpu/slab_tables.cpp:180`),
so it stays. The warm call is the coarse solve plus the fine readout. The readout
is 2 %, 7 % and 21–22 % of it at f = 2, 4 and 8, on both fine sizes: at f = 8 the readout is the
next cost after the solve. Same-grid 2048² × 6.25 µm is not measured: 13.0 M cell pixels, 11.9 GB per deviation
(π R² / pixel², × 115 × 8 B), about 30 GB at a warm call by the split below: not run on a
shared 48 GB machine.

Roofline share: nominal flops / (12 × 52.8 GFLOP/s) / wall. The pass is bound by flops, not
bandwidth: its bytes over the triad are 4–5 times shorter. Per million fine pixels on 12 threads,
about 12.4–14.3 ms is the χ readout itself (`chi_pixel`, the same per-pixel work as the readout
stage of the same-grid solve, `stage_ms[5]`). The rest is the interpolation: about 10 ms at f = 8 and
15 ms at f = 2, where the pass along x is shared by only 2 fine columns. The quintic stencil costs
13 % more than the cubic at f = 2 (29.2 against 25.8 ms).

## Peak memory of a same-grid 1024² × 12.5 µm solve

Peak RSS after each step (`ru_maxrss`) and resident size, box 2250², P = 3 242 952 cell pixels, V = 23, g = 5:

| point | f143dff peak GB | f143dff resident after GB | 0ec07e7 peak GB | 0ec07e7 resident after GB |
|---|---|---|---|---|
| import | 0.18 | 0.18 | 0.20 | 0.20 |
| pumping table | 0.39 | 0.39 | 0.41 | 0.39 |
| medium (plan, multiplier 0.02, weights 0.04, mask 0.04) | 0.67 | 0.67 | 0.68 | 0.68 |
| cold solve | 5.70 | 5.70 | 5.83 | 3.89 |
| warm solve | 8.69 | 8.69 | 7.92 | 6.88 |

One deviation (V g P doubles) is 2.98 GB; the Krylov basis (33 g P) is 4.28 GB mapped. At
f143dff the basis stays mapped with the slab between solves, so the pages the cold solve touched
stay resident: 5.70 − 0.67 − 2.98 = 2.05 GB after the cold solve, and the warm solve adds no
basis pages (8.69 − 0.67 − 2 × 2.98 = 2.06 GB). Cold: the medium, one deviation and the touched
basis. Warm: the medium, two deviations (the state's, and the start overwritten by the solution)
and the same 2.05 GB of basis. At 0ec07e7 the basis was unmapped after each solve (resident drops
by it), about 2.2 GB touched cold and 1.3 GB warm. Later in a march the state keeps three
deviations, so the peak grows to about 4 × 2.98 + 0.67 + 2.05 ≈ 14.6 GB at f143dff (closed
form, not measured).

## Not done

- No optimisation of the pass beyond the tile along x. Two candidates, worth at most the
  interpolation's share of the readout:
  - weights cached per fraction (30 divisions per pixel and axis today);
  - the x pass looped along the packed pixels instead of across the 115 rows of the
    deviation.
  `chi_pixel` is shared with the same-grid readout and the CUDA solve. It was left untouched so
  that same-shape calls stay identical.
- The CUDA kernel: `method="cuda"` raises `ValueError` with a fine intensity.
