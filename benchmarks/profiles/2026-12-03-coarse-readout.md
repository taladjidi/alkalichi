# Coarse populations, fine readout: accuracy and cost, 2026-12-03

Superseded by f20d9ff (default σ_vc 2.5e-17 m²; the runs here are at σ_vc = σ_SE).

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
  solve then a warm one on the intensity ×0.9 (`WARM_FACTOR`; 0.99 since the debloat pass, imported from `bench_slab_stages.py`). Readout: best of 3. Load average (1 min)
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

## CUDA readout (2026-12-04)

`chi_map(..., method="cuda")` with a fine intensity: the window solved on the GPU, then the same
pass on the GPU (`ak_slab_fine_chi` of the CUDA library, `native/cuda/fine.cu`), float64, in bands
of fine rows (64 MiB of scratch, `FINE_BAND_BYTES`).

- Machine: box GPU (RTX 3050 8 GB, driver 620.70.10, CUDA 13.3, host compiler g++ 15) and box CPU
  (Ryzen 3 4100, 8 threads) for `method="native"`; ceilings from `benchmarks/README.md`
  "Machines": f64 128 GFLOP/s and triad 206 GB/s (GPU), 243 GFLOP/s on 4 threads (CPU).
- Commit 7c1d3d5 with the CUDA fine-readout change, every run through the box's job queue (load
  average 1.0–3.3 at the start).
- `benchmarks/bench_slab_fine.py --threads 8 --detuning=-2.5e9 --method cuda` (and `native`):
  150 °C, −2.5 GHz (V = 19, g = 5, n_e = 95), 5 W Gaussian of waist 2.23 mm, tolerance 1e-5,
  warm call on the intensity ×0.9 (0.99 since the debloat pass) from the cold state, one call each; readout best of 3. "host":
  NumPy intensity in, host χ out; "device": a `DeviceArray` intensity in, a `DeviceArray` χ out.

| fine window | f | window | GPU readout ms host / device (bound) | CPU readout ms, 8 threads | warm call s: cuda host / device | warm call s: native | speed-up warm, host / device |
|---|---|---|---|---|---|---|---|
| 1024² × 12.5 µm | 2 | 512² | 56.9 / 51.4 (27.8) | 106 / 97.2 | 0.791 / 0.768 | 5.08 | 6.4 / 6.6 |
| 1024² × 12.5 µm | 4 | 256² | 51.3 / 46.1 (25.1) | 87.2 / 87.1 | 0.256 / 0.229 | 1.23 | 4.8 / 5.4 |
| 2048² × 6.25 µm | 4 | 512² | 209 / 181 (100) | 396 / 387 | 1.12 / 0.900 | 5.31 | 4.8 / 5.9 |
| 2048² × 6.25 µm | 8 | 256² | 189 / 161 (95.1) | 355 / 362 | 0.605 / 0.344 | 1.52 | 2.5 / 4.4 |

CPU readout: the `--method cuda` run / the `--method native` run. Bound: max(flops / 128 GFLOP/s,
bytes / 206 GB/s), the flops in every row. Error of the GPU readout against the CPU's in the same
run: 1.5e-15 (1024²) and 2.0e-15 (2048²). The warm host call is one call: a second measurement
at 2048² f = 8 gave 0.436–0.438 s (below).

Again at bf10c9a (the CUDA solve with its device acceptance; same command, `--method cuda` only,
one call each, load 2.1–4.9, 2026-12-04):

| fine window | f | window | GPU readout ms host / device | CPU readout ms, 8 threads | warm call s: cuda host / device |
|---|---|---|---|---|---|
| 1024² × 12.5 µm | 2 | 512² | 56.7 / 51.3 | 92.5 | 0.530 / 0.505 |
| 1024² × 12.5 µm | 4 | 256² | 52.1 / 46.7 | 89.4 | 0.184 / 0.164 |
| 2048² × 6.25 µm | 4 | 512² | 212 / 182 | 397 | 0.727 / 0.637 |
| 2048² × 6.25 µm | 8 | 256² | 193 / 164 | 364 | 0.362 / 0.281 |

The readout is unchanged and the warm call is 1.4 to 1.7 times faster than at 7c1d3d5: the gain is
the solve's. The readout is now 11 to 53 % of the warm host call (57 of 530 ms, 193 of 362 ms).
The native warm call was not re-run (the CPU solve is unchanged since 7c1d3d5).

The readout is bound by the f64 flops on the GPU (nominal flops of `_nominal`, 3.2–12.9 GFLOP,
against 0.18–0.72 GB moved); it runs at 61–75 GFLOP/s, 48–59 % of the 128 GFLOP/s ceiling, against
32–37 GFLOP/s (13–31 % of 243) for the CPU pass on 8 threads: 1.7–1.9× faster host to host,
1.9–2.2× device to device. A host
intensity costs the copies over PCIe and the JAX copy of χ: at 2048² f = 8, a warm call took
0.438 s host and 0.347 s device (`cProfile`: 194 ms in `cuda.slab_fine_chi` against 161 ms
device to device, and 55 ms in `jnp.asarray` of the 64 MiB χ).

Error: χ of the CUDA readout against the CPU readout of the same deviation, max |Δχ| /
max |χ − χ(0)|: 1.5e-15 (1024²) and 2.0e-15 (2048²) on the bench; 6.3e-16 to 1.3e-15 over the
tests' windows (`tests/test_slab_fine.py`, centred and at the wall, f up to (8, 64) over two
bands, −2 GHz). Against `method="jax"` on those windows the CUDA χ is 1.2e-6 (centred) and
3.6e-6 to 4.0e-6 (at the wall) off, as the CPU's (1.2e-6, 3.6e-6 to 4.0e-6): the solves', not the readout's.

Device memory (MiB above the use before the slab, polled with cudaMemGetInfo every 0.5 ms as
`bench_slab_stages.py`):

| fine window, f | cell pixels P | cold call peak (slab included) | held after it | readout peak above held | warm call peak |
|---|---|---|---|---|---|
| 1024² × 12.5 µm, 2 | 810 738 | 1322 | 794 | 64 | 1912 |
| 1024² × 12.5 µm, 4 | 202 671 | 334 | 202 | 66 | 484 |
| 2048² × 6.25 µm, 2 | 3 242 933 | 5164 | 3046 | 66 | out of memory |
| 2048² × 6.25 µm, 4 | 810 705 | 1322 | 794 | 66 | 1912 |
| 2048² × 6.25 µm, 4, device intensity | 810 705 | 1360 | 890 | 130 | 2046 |
| 2048² × 6.25 µm, 8 | 202 669 | 334 | 202 | 66 | 484 |

The readout adds its 64 MiB band of scratch, plus the χ it returns on the device (64 MiB at 2048²,
16 B a pixel) for a device intensity; the held 890 − 794 = 96 MiB of that row are the 32 MiB
intensity and the 64 MiB χ. The fine window does not enter the scratch, so the limit is the
solve's: at 2048² with f = 2 (window 1024²) the cold call fits in 5.2 GiB, and the warm call
from its state runs out of the 8 GB in `ak_slab_solve` (`RuntimeError` naming the remedies). Its
closed form, (2 V + 34) g P float64 = 8907 MiB (`benchmarks/README.md`, "CUDA slab solve"), is
above the card's 8 GB; the measured peaks sit below their closed forms (1912 MiB warm at 512²
against 2227), but not enough. Starting the warm call without the history was not tried.

A float32 readout was measured, not built: the JAX readout (`_chi`) in complex64 on the fine
deviation of a tolerance-1e-9 solve (512² × 25 µm, f = 4, −2.5 GHz, M3 Max) is 8.8e-7 off the
float64 one, against 2.9e-6 for the effect of tolerance 1e-5 on χ (vs 1e-9) and 7.7e-7 for 1e-6.
It is not well below the solve's error, so the readout stayed float64 here. It was then built
as the Metal library's scheme (χ − χ_ref(0) in float32 from tables rounded once), 2.5e-7 to
2.7e-7 off: section "Float32 CUDA readout" below.

## Float32 CUDA readout (2026-12-04)

`ak_slab_fine_chi` of the CUDA library under `ctx->precision` AK_F32 or AK_MIXED (ABI 20), the
default of `chi_map(..., method="cuda")` (the solver "mixed" or "float32" of the global
precision); the float64 pass above stays under the solver "float64"
(`cuda.slab_fine_chi(..., solver="float64")`). Per band of fine rows: `rows32_kernel` takes the x
pass of the float64 deviation into a float32 tile (Lagrange weights tabulated on the host per
fraction and tap pattern, in float64, rounded once); `chi32_kernel<G>` takes the node lookup in
float32, the y pass from the tile and the readout per class as `native/metal/slab.metal`
`fine_chi`: (dN D0 − N0 dD) / (D0 (D0 + dD)) from the node tables `entry`, `klass`, `step` and
`offset`, formed in float64 on the host and rounded once, then χ_ref(0) + the float32 sum in
float64. No global band of deviations; the stored deviation stays float64.

- Machine and command as above (box RTX 3050, `bench_slab_fine.py --threads 8
  --detuning=-2.5e9 --method cuda`, readout best of 3, warm call one call), before
  (`transit8a_merge`, bf10c9a) and after (bf10c9a + this change) in the same queue job, load
  average 3.3–6.3 (the bench's own CPU readout and solves on 8 threads).

| fine window | f | readout ms host / device, before | after (float32) | speed-up host / device | error vs CPU | warm call s host / device, before | after |
|---|---|---|---|---|---|---|---|
| 1024² × 12.5 µm | 2 | 56.5 / 51.2 | 14.3 / 11.4 | 4.0 / 4.5 | 2.5e-7 | 0.528 / 0.505 | 0.481 / 0.466 |
| 1024² × 12.5 µm | 4 | 51.7 / 46.6 | 10.9 / 8.3 | 4.7 / 5.6 | 2.5e-7 | 0.183 / 0.163 | 0.139 / 0.125 |
| 2048² × 6.25 µm | 4 | 210 / 181 | 43.4 / 24.7 | 4.8 / 7.3 | 2.7e-7 | 0.718 / 0.636 | 0.551 / 0.480 |
| 2048² × 6.25 µm | 8 | 191 / 164 | 36.0 / 18.1 | 5.3 / 9.0 | 2.7e-7 | 0.359 / 0.280 | 0.203 / 0.135 |

Error: max |χ_cuda − χ_cpu| / max |χ_cpu − χ(0)| on the bench's solved deviation. The float64
readout of the after tree in the same runs: 51.8–209.5 / 46.6–181.4 ms, 1.5e-15 to 2.0e-15. Over
the windows of `tests/test_slab_fine.py` (−2 GHz, n_e 115; Gaussian, vortex and speckled at 5 W
centred, Gaussian at 0.01 W centred and at the wall, Gaussian at 5 W at the wall; f (2, 2),
(3, 1), (1, 4) and (8, 64) over two bands): float32 1.1e-7 to 3.8e-7 (worst vortex, (8, 64)),
float64 6.1e-16 to 1.6e-15 at 5 W and 5.7e-14 to 1.2e-13 at 0.01 W (rounding against a smaller
max |χ − χ(0)|).

Per-kernel profile (`nsys -t cuda`, constant deviation as `--readout-only`, ms per call):

| fine window, f | before: bands, fine_chi_kernel, tile_kernel | after: bands, chi32_kernel, rows32_kernel | χ device to host (host intensity), after |
|---|---|---|---|
| 1024², 2 | 19, 39.7, 8.8 | 4, 3.4, 5.4 | 2.8 |
| 1024², 4 | 16, 41.4, 5.2 | 2, 3.2, 2.4 | 2.9 |
| 2048², 4 | 63, 157.2, 19.9 | 8, 11.4, 10.0 | 12.6 |
| 2048², 8 | 56, 153.5, 9.1 | 5, 10.3, 4.6 | 12.9 |

The float32 pass runs at 8–27 % of its bound (max(flops / 8104 GFLOP/s, bytes / 206 GB/s),
benchmarks/README.md:46-47: 0.87–3.5 ms, bound by the bytes but at 2048² f = 8). What is left:
the x pass reads the float64 deviation once per fine row (6 f times in all) and the float32 tile
goes through DRAM; a host intensity adds its copies and χ's over PCIe (12.6 ms of 43 ms at
2048², f = 4).

Device memory, peak above the use held before the call (cudaMemGetInfo polled as above, constant
deviation): float32 70 MiB with a host intensity at every configuration (66–68 MiB float64), 86
(1024²) and 134 MiB (2048²) with a device intensity, χ included (82–84 and 130–132 MiB
float64): the same 64 MiB band budget, plus under 1 MiB of float32 tables.

## Not done

- The float32 CUDA readout's x pass with one thread per coarse row and fraction set (the f fine
  rows of one coarse row share their taps) and a fused x and y pass in shared memory: worth at
  most the 4.6–10 ms of `rows32_kernel` and the tile traffic, against the 2× gate met without
  them.

- No optimisation of the pass beyond the tile along x. Two candidates, worth at most the
  interpolation's share of the readout:
  - weights cached per fraction (30 divisions per pixel and axis today);
  - the x pass looped along the packed pixels instead of across the 115 rows of the
    deviation.
  `chi_pixel` is shared with the same-grid readout and the CUDA solve. It was left untouched so
  that same-shape calls stay identical.
