# Hardware counters of the Metal and CPU slab kernels (2026-12-23)

Where a warm slab's time goes, kernel by kernel, and what bounds each kernel.

## Configuration

- alkalichi 15eac4a, M3 Max, 16 threads, alone in the job queue. Native libraries built with their symbols.
- 87Rb D2, 5 W, waist 2.23 mm, windows of 256² × 50 µm (box 1080²) and 512² × 25 µm (box 2160²), tolerance 1e-5.
- `one`: one beam, 150 °C, −2.5 GHz from F2_F3p, 6 classes × 5 populations. `near`: one beam, 393 K, −0.5 GHz.
  `two`: two beams, 150 °C. The number is the window's side.
- A steady march: the power swings by 10 % over 63 slabs, at most 1 % a slab, so every slab is a warm one.
- GPU: Xcode's Metal counters (`xctrace`), a window of 50 ms, one lane (one command buffer at a time) so that each kernel is alone.
  The counters are exported one sampling period late (27.8 µs for the limiters, 50 µs for the bandwidths); they are shifted back,
  then fitted per kernel by non-negative least squares over the whole command buffers.
- CPU: `xctrace` CPU counters, 1 s per mode, on `method="native"`.
- Ceilings: GPU 394 GB/s (triad) and 12.10 TFLOP/s in float32; CPU 172 GB/s (triad) and 694 to 709 GFLOP/s in float64.

## GPU time by kernel

Share of the shader time, and median time of one dispatch. Two values are two separate recordings.

| Kernel | one512 | one256 | near256 | two256 | two512 |
|---|---|---|---|---|---|
| `columns` | 37.1 / 37.4 %, 560 µs | 38.3 / 38.6 %, 108 µs | 36.3 %, 92 µs | 5.3 %, 14 µs | 4.0 %, 46 µs |
| `update` | 13.4 / 13.3 %, 148 / 156 µs | 13.8 / 13.5 %, 34 µs | 15.1 %, 33 µs | 45.8 %, 94 µs | 33.8 %, 271 µs |
| `dots` | 5.4 / 5.5 %, 143 µs | 6.3 / 5.9 %, 26 / 25 µs | 8.0 %, 26 µs | 20.8 %, 34 µs | 33.1 %, 224 µs |
| `rows_back` | 10.2 / 9.9 %, 148 / 141 µs | 11.0 / 11.1 %, 31 µs | 10.2 %, 26 µs | 2.5 %, 6 µs | 1.4 %, 16 µs |
| `rows_forward` | 10.0 / 10.1 %, 141 µs | 8.9 / 9.0 %, 24 / 25 µs | 8.0 %, 21 µs | 2.7 %, 7 µs | 3.4 %, 37 µs |
| `coefficients` | 5.8 / 5.8 %, 153 µs | 8.9 / 9.0 %, 43 µs | 9.3 %, 39 µs | 9.3 %, 27 µs | 8.7 %, 111 µs |
| `drain` | 7.7 / 7.7 %, 131 µs | 4.2 / 4.2 %, 12.5 µs | 4.5 %, 12 µs | 1.3 %, 3 µs | 3.9 %, 45 µs |
| `pump` | 6.3 / 6.4 %, 125 µs | 4.5 / 4.5 %, 16 µs | 4.4 %, 14 µs | 10.8 %, 31 µs | 9.7 %, 113 µs |
| `warm` | 1.9 % | 2.4 % | 2.9 % | 1.0 % | 0.6 % |

The two recordings agree within 0.5 points of share and about 5 % of the medians.

## GPU against the ceilings

Bytes each kernel must move, by its design, over its median time, in GB/s. Above 394 the caches serve part of them.

| Kernel | one512 | one256 | near256 | two256 | two512 |
|---|---|---|---|---|---|
| `columns` | 286 | 378 | 420 | 470 | 579 |
| `update` | 454 | 534 | 552 | 313 | 623 |
| `dots` | 293 | 399 | 403 | 542 | 400 |
| `rows_back` / `rows_forward` | 465 / 474 | 588 / 730 | 671 / 852 | 795 / 732 | 1298 / 549 |
| `drain` | 481 | 1197 | 1216 | 2498 | 760 |
| `pump` | 475 | 929 | 1041 | 297 | 314 |

| Kernel | What the counters show | Bound by |
|---|---|---|
| `columns` | instruction throughput limiter 84 to 85 %, float32 units 33 % busy at 512², 47 to 49 % at 256²; last-level cache limiter 74 % at 512² | instructions |
| `rows_back`, `rows_forward` | instruction limiter 60 to 67 %, float32 units 25 to 44 % | instructions, then memory |
| `update`, `dots` | float32 units about 1 %; L1 misses 47 to 65 % (`update`), 70 to 78 % (`dots`, one beam), 95 to 100 % (`dots`, two beams); two512 reads 348 and 323 GB/s, 88 and 82 % of the triad | memory |
| `coefficients` | ALU under 0.5 %, occupancy 0 to 2 %, the same time for 1 to 8 coefficients | a serial compensated sum |
| `pump` | two beams: instruction limiter 64 to 74 %, float32 units 27 to 38 % | instructions with two beams |

The bandwidth counters are the least reliable (fit r² down to 0.34 at 256²; `coefficients` reads 81 GB/s in one 512² recording and 3.6 in the other).

## A warm slab on Metal

Medians after slab 3. With the default lanes the GPU ms add up lanes that overlap.

| Case | One lane: slab / GPU ms | Default lanes: slab / GPU ms | Operator calls |
|---|---|---|---|
| one256 | 14.4, 14.2 / 8.5, 8.4 | 11.7 / 15.9 | 23 |
| one512 | 58.3, 58.0 / 47.8, 47.4 | 60.4 / 97.1 | 24 |
| near256 | 348 / 244 | 275 / 453 | 638, 647 |
| two256 | 57.0 / 37.9 | not recorded | 117 |
| two512 | 337 / 290 | 303 / 468 | 238, 239 |

Recording: the times per round trip agree between recorded and unrecorded runs; while the recorder is attached, 256² slabs take about
10 % more GPU time and 15 to 20 % more wall time. Part of the one256 windows (89 and 35 ms over the runs) ran in the GPU's "Medium" performance state.

## CPU counters

| Case | ms a slab, calls | SIMD operations per cycle | Gop/s | L1D load / store misses |
|---|---|---|---|---|
| one256 | 29.6, 21 | 1.44 | 49 | 6.6 / 6.8 % |
| one512 | 86.0, 21 | 1.52 | 67 | 7.2 / 7.8 % |
| two256 | 282, 138 | 1.13 | 51 | 7.6 / 7.3 % |
| near256 | 979, 317 | 1.71 | 81 | 7.6 / 10.9 % |
| radial1024 | 0.79, 23 | 1.75 | 30 | 10.3 / 21.6 % |
| trapped256 | 309, 156 | 1.60 | 46 | 9.9 / 15.8 % |
| trapped table, near resonance | 1557 | 1.10 | 38 | 1.7 / 2.3 % |
| two-beam table | 7685 | 1.67 | 59 | 6.4 / 6.3 % |

At most 4 flops per SIMD operation (a float64 pair, fused): near256 does at most 324 GFLOP/s, about 46 % of the peak. The ms were taken
with the counters attached for part of the run.

## CPU time by function

Stack samples (`sample`, 8 s at 1 ms, the steady march on `method="native"`, 16 threads). Share of the busy samples, in %; "working threads" are the
busy ones less those that poll for work in the pool.

| Work | one256 | one512 | near256 | two256 | trapped256 | radial1024 |
|---|---|---|---|---|---|---|
| Threads busy / working, of 16 | 11.2 / 8.8 | 13.5 / 12.6 | 15.0 / 13.9 | 14.9 / 13.4 | 8.6 / 7.3 | 4.9 / 4.0 |
| Polling for work in the pool | 21.5 | 6.3 | 7.5 | 9.9 | 15.2 | 18.5 |
| Columns: FFT and product | 20.4 | 24.0 | 36.6 | 6.5 | 21.1 | |
| Rows: FFT (FFTW) | 12.4 | 12.6 | 19.0 | 6.5 | 13.5 | |
| Pumping, preconditioner and start at the pixels | 21.5 | 21.6 | 20.1 | 34.2 | 23.6 | 12.2 |
| Wall projection (`project_row`) | 10.0 | 14.7 | 0.0 | 0.0 | 0.1 | 0.7 |
| Wall expansion (`expand_row`) | 5.5 | 4.5 | 0.1 | 0.1 | 0.2 | 0.7 |
| Krylov sweeps | 4.2 | 13.1 | 14.3 | 40.0 | 3.4 | 2.5 |
| Radial matrix products | | | | | | 60.9 |
| χ read-out | 1.6 | 1.3 | 0.5 | 1.1 | 0.9 | 0.9 |
| JAX and memory copies | 0.5 | 0.6 | 0.8 | 0.6 | 12.2 | 0.2 |
| Rest | 2.4 | 1.2 | 0.9 | 1.0 | 9.4 | 3.5 |

- `project_row` sums `mode[j] * f[j]` in source order, so the compiler may not reorder it: the machine code multiplies in pairs but adds one value
  after the other, eight dependent additions for eight entries.
  Done since the profile: it calls the solver's `dot`, eight partial sums. Warm slab −5 % at one256 (20.2 → 19.1 ms) and −10 % at one512
  (65.6 → 59.2 ms), first slab −1.5 and −5 % (181 → 178 ms, 402 → 381 ms), same operator calls, χ within 7e-12 of its maximum. Medians of 6
  alternated runs of 40 slabs, power swing as above, 9cb843c against the patch, 16 threads.
- Tables: the dense LU kernels take 58 % (trapped, near resonance) and 71 % (two beams) of the busy samples, the Schur step 17 and 6 %, the
  assembly of the terms 10 and 15 %; 10.6 and 14.5 threads are busy.

## Warm start: which combination of the slabs before

A solve starts from a combination of the solutions held from the slabs before: quadratic with one beam and linear with two by default.
`last` is the solution before, `fit line n` a least-squares line through the last n.

Operator calls over whole NLSE marches (seconds in the solves). 5 W, waist 2.23 mm, 3 % intensity noise on the input, 512² solver with the medium on
256², a 20 cm cell; the vortex is the two-beam gallery example `vortex_shedding.py` at one tilt. Default lanes. Bold is today's default.

| March, slab length | last | linear | quadratic | fit line 3 | fit line 4 |
|---|---|---|---|---|---|
| 150 °C, −2.5 GHz, 1 mm | 7142 (3.4) | 3900 (2.0) | **3280 (1.8)** | | 4671 (2.3) |
| 393 K, −0.5 GHz, 1 mm | 107158 (51.8) | 123073 (58.6) | **143397 (64.9)** | | 137488 (64.5) |
| 393 K, −0.5 GHz, 2 mm | | 76300 (35.4) | **80583 (39.0)** | | 83004 (38.6) |
| two beams, vortex, 0.5 mm | 50345 (66.8) | **41070 (47.9)** | | 45341 (54.5) | 48779 (54.3) |

The 1 mm march at −0.5 GHz amplifies small differences: run twice it repeats to the bit, and a 1e-6 relative change of the input
intensity becomes 1e-4 after 40 slabs, 1e-2 after 150 and 4e-2 after 200. Another start changes χ by about the solver tolerance; the march
amplifies that too, and the output fields of two starts differ by 29 to 55 % there (3e-4 at −2.5 GHz, 2e-4 for the vortex). The starts are therefore
compared on one march, the intensities of the default one solved again with each (393 K, −0.5 GHz, 1 mm, 200 slabs):

| Start | Calls | Solves (s) | χ of the last slab, relative distance from the default's |
|---|---|---|---|
| quadratic (default) | 143397 | 63.8 | |
| linear | 122326 | 53.2 | 6.2e-6 |
| fit line 4 | 136715 | 59.9 | 7.3e-6 |
| last | 107011 | 49.0 | 7.8e-6 |

What limits the extrapolation is the solver error of the solutions it combines. A beam of fixed shape whose power swings, `"native"`,
calls a slab to reach 1e-5, from solutions held at 1e-9 and from solutions held at the default 1e-5:

| Case | Held at | last | linear | quadratic | fit line 4 | fit parabola 4 |
|---|---|---|---|---|---|---|
| near256 | 1e-9 | 178 | 129 | 81 | 167 | 82 |
| near256 | 1e-5 | 196 | 190 | 289 | 221 | 225 |
| two256 | 1e-9 | 21 | 16 | 6 | 20 | 7 |
| two256 | 1e-5 | 30 | 124 | 222 | 99 | 164 |

From accurate solutions the calls fall with the order; from the default ones the errors, multiplied by the coefficients (rms 1, 2.2 and
4.4 for last, linear and quadratic), take the gain back.

True error of χ along that march, against `"native"` solves at 1e-9 of the same intensities, relative to the light-induced change of χ, rms (largest):

| Slab | quadratic (default) | linear | last |
|---|---|---|---|
| 0 | 3.1e-05 (2.6e-04) | 3.1e-05 (2.6e-04) | 3.1e-05 (2.6e-04) |
| 3 | 2.6e-05 (2.5e-04) | 2.6e-05 (2.5e-04) | 2.8e-05 (2.6e-04) |
| 5 | 2.3e-05 (2.8e-04) | 2.7e-05 (3.2e-04) | 2.3e-05 (2.3e-04) |
| 8 | 1.9e-05 (2.5e-04) | 2.1e-05 (3.0e-04) | 2.4e-05 (1.9e-04) |
| 10 | 1.8e-05 (2.9e-04) | 1.7e-05 (3.0e-04) | 2.7e-05 (2.4e-04) |
| 20 | 2.3e-05 (4.2e-04) | 1.4e-05 (3.5e-04) | 1.9e-05 (1.7e-04) |
| 50 | 1.5e-05 (9.9e-04) | 2.4e-05 (7.4e-04) | 2.0e-05 (6.8e-04) |
| 100 | 1.1e-05 (5.2e-04) | 1.4e-05 (5.2e-04) | 1.8e-05 (6.2e-04) |
| 150 | 8.2e-06 (3.5e-04) | 8.7e-06 (3.4e-04) | 9.5e-06 (3.8e-04) |
| 199 | 4.5e-06 (1.7e-04) | 4.3e-06 (2.0e-04) | 6.1e-06 (2.8e-04) |

The three starts leave errors of the same size: rms 4e-6 to 3e-5, up to 1e-3 at single pixels.

## Restart 15 against 30 on Metal

At a restart of 15 or less the Metal solve takes pipelined Arnoldi steps, which read the Krylov basis once a step; at 30 it takes classical ones,
which read it twice and need `coefficients`. Default lanes, two alternated rounds (their mean here; the warm ms of two rounds differ by 5 % at most).
Marches of 16 slabs, medians from slab 4; the error is that of the last slab against `"native"` at 1e-9, largest over the contrast.
σ_vc is the default 1.0e-18 m² unless given.

| Case | Warm slab, 30 → 15 | GPU ms | Calls | First slab, ms | Error |
|---|---|---|---|---|---|
| two256 | 28.1 → 23.1 ms (−18 %) | 37.0 → 27.8 | 90 → 114 | 74 → 48 | 3.3e-6 → 4.2e-6 |
| two512 | 157.9 → 129.3 ms (−18 %) | 246.6 → 182.4 | 126 → 179 | 199 → 132 | 1.0e-5 → 6.6e-6 |
| two256, σ_vc 2.5e-17 | 13.2 → 12.4 ms (−5 %) | 15.5 → 13.3 | 48 → 58 | 87 → 52 | 2.7e-6 → 2.7e-6 |
| two512, σ_vc 2.5e-17 | 53.2 → 48.1 ms (−9 %) | 72.4 → 59.7 | 55 → 66 | 292 → 180 | 2.9e-6 → 2.6e-6 |
| near256 | 103.7 → 140.4 ms (+35 %) | 166 → 225 | 243 → 401 | 389 → 369 | 8.3e-5 → 1.6e-4 |
| one256 | 8.7 → 11.5 ms (+32 %) | 10.8 → 15.4 | 15 → 27 | 61 → 44 | 4.9e-6 → 5.4e-6 |
| one512 | 38.9 → 57.1 ms (+47 %) | 59.3 → 91.9 | 13 → 25 | 179 → 152 | 6.7e-6 → 6.9e-6 |

The first slab of two256 at 30 is the second round's (117 ms in the first, which also compiled the pipelines).
Further along the march (slabs 12 to 31, default σ_vc) the calls grow and the gain is 34.9 → 28.6 ms (−18 %) for two256 and 233.3 → 206.9 ms (−11 %) for two512.
No solve needed a float64 check.

Lanes, same slabs 12 to 31, one512: 43.3 ms on one lane, 43.7 on two, 43.6 on three; the default, also three lanes but timed first and last, 46.0: no lever.

### The walled cell and a radial grid

The same beams in the cell of default radius, and on the radial grid of `2026-12-23-defaults.py`; three alternated rounds of 16 slabs, medians.

| Two beams | Warm slab, 30 → 15 | Calls | First slab, ms | Error |
|---|---|---|---|---|
| 256², wall | 87.7 → 78.4 ms (−11 %) | 86 → 106 | 231 → 167 | 3.5e-6 → 3.8e-6 |
| 512², wall | 600 → 570 ms (−5 %) | 118 → 161 | 708 → 519 | 9.5e-6 → 5.9e-6 |
| radial | 4.61 → 6.05 ms (+31 %) | 124 → 159 | 13.2 → 13.3 | 2.6e-6 → 2.8e-6 |

The radial solver has no pipelined steps to gain from, so it stays at 30.

### The defaults, timed again

`2026-12-23-defaults.py` with `"metal"`, two rounds with the change in the tree (parent d9c3635), against the "after" columns of [defaults](2026-12-23-defaults.md) (fad97c1):

| Two beams, no wall | March slab, fad97c1 | now | First slab, fad97c1 | now |
|---|---|---|---|---|
| 128² | 9.9–10.2 ms | 8.1–8.2 ms | 43.3–43.4 ms | 26.2–26.7 ms |
| 256² | 28.8–29.4 ms | 21.5–21.6 ms | 82.0–82.2 ms | 51.3–52.5 ms |
| 512² | 131–132 ms | 103 ms | 203–206 ms | 137 ms |

Not all of it is the restart: one beam on Metal, which the change does not touch, took 3.1, 7.4–7.5 and 34.5–34.9 ms a march slab in the same rounds against 3.3–3.5, 8.0–8.3 and 38.4–39.8 ms.

### Strong defects

In December restart 15 stalled on a strong 15 µm defect ([krylov-f32](2026-12-05-krylov-f32.md), last section). At d9c3635 it no longer does; which change since then
cured it was not looked for. 108 cold `chi_maps` on Metal at tolerance 1e-5, 40 restarts, a defect in a uniform fluid of 1e6 W/m² without a wall: detunings −8/+2,
−3.64/+2.5 and −2.5/+2 GHz, 128² and 256² pixels of 3.7 µm, σ_vc 1.0e-18, 2.05e-18 and 2.5e-17 m², waists 7.5, 15 and 45 µm, peaks 1e7 and 3e7 W/m². All converge at
both lengths, in 40.4 s at 30 and 27.0 s at 15 (0.53 to 0.93 of the time at 30, median 0.67).

At 15, 19 of the 108 stopped at the 40 restarts and ended on float64 checks and corrections: 40 restarts of 15 are half the steps of 40 of 30. With 80, on 24 of the cases
(−8/+2 and −3.64/+2.5 GHz, both sizes, σ_vc 1.0e-18 and 2.05e-18 m², the three waists, 1e7 W/m²), one run each:

| Tolerance | 30, 40 restarts | 15, 40 restarts | 15, 80 restarts |
|---|---|---|---|
| 1e-5 | 12.7 s, none checked | 8.2 s, 10 checked | 7.5 s, none checked |
| 3e-6 | 21.1 s, none checked | 13.7 s, 12 checked | 12.3 s, 4 checked |

All of them converge; the 15 µm defect at −8/+2 GHz, 128² and σ_vc 1.0e-18 m² takes 0.44 s at 15 with 80 restarts against 0.70 s at 30. Not measured: other temperatures, 512² strong defects, a warm march on a strong defect.

A third version, 15 pipelined steps then classical ones up to 30, was slower than plain 15 (two256 23.5 ms against 23.0, two512 134.7 against 127.5) and was dropped.

## Levers, ranked

Measured gains first, then ceilings: the share of the time a lever could remove at most.

| # | Lever | Number | Kind | What it needs |
|---|---|---|---|---|
| 1 | Two beams on Metal: pipelined steps at restart 15 | warm slab −11 to −18 %, −5 to −9 % at σ_vc 2.5e-17; first slab −34 to −40 % | measured | done, on plane grids, with 80 restarts |
| 2 | Near resonance: start from the slab before (`last`) | −25 % calls, −23 % solve time against quadratic; linear −15 % and −17 %; same error | measured | a rule that picks the start: quadratic stays best at −2.5 GHz, linear for two beams |
| 3 | Two beams on the CPU: one basis read a step | Krylov sweeps 40 % of the busy samples | ceiling | done otherwise: two steps a read and longer pool tasks, warm slab −15 to −24 % ([cpu-sweeps](2026-12-23-cpu-sweeps.md)) |
| 4 | One beam on the CPU: vectorised sums in `project_row` | warm slab −5 % (256²) and −10 % (512²) | measured | done |
| 5 | Metal: a parallel sum in `coefficients` | GPU time of a warm slab −5 to −8 % with one lane; the slab time on default lanes moves less than its noise | measured | done ([below](#levers-5-and-6-2026-12-24)) |
| 6 | CPU, small grids: threads that wait | warm slab at 256², one beam: −19 % (wall part in parallel), then −15 to −25 % (no efficiency cores) | measured | done ([below](#levers-5-and-6-2026-12-24)) |

Large but without a lever yet: `columns` on Metal (36 to 39 % with one beam, bound by instructions) and the dense LU kernels of the tables (58 and 71 % of the busy samples).

## Levers 5 and 6 (2026-12-24)

Same march and machine as above, medians of the warm slabs, two alternated rounds, the operator calls equal within the march's own spread. Rounds are given apart where they differ: the machine drifts by up to 10 % between them.

**Metal, `coefficients`, `start_scale`, `next_order`** (5074c02 → 6dbc3ac). One thread read the partial sums, one cache line after another. The 32 lanes of a SIMD group now sum every 32nd term each, compensated, and add their sums pairwise.

| Case | GPU ms, one lane | Slab ms, default lanes |
|---|---|---|
| one256 | 7.39, 7.40 → 6.85, 6.81 | 12.8, 11.4 → 12.9, 10.9 |
| near256 | 95.7, 97.6 → 91.3, 91.0 | 123.6, 114.5 → 113.5, 116.8 |
| one512 | 35.7, 36.1 → 34.3, 34.0 | 48.3, 46.3 → 45.9, 44.9 |

Accuracy: against float64 sums of 1 to 640 terms the kernels are within 1e-7. A 128² solve sums 36 chunks, so `test_float32_floor_at_tolerance_1e6` covers more than one term a lane (a sum cut to one term a lane fails it).

**CPU, the wall part** (5074c02 → ed1e7c4). A trace of the pool showed `wall_component` alone on the calling thread between two passes: 4.8 of the 21.7 ms of a one256 slab. It now runs beside the column bands.

**CPU, the efficiency cores** (ed1e7c4 → 7e189e9). Waking all 16 threads took 17 to 34 µs a pass, 12 threads mostly 1 to 2 µs. Plane slabs of fewer than 512² solved pixels now leave the 4 efficiency cores out. "Solved pixels" counts the window or the whole cell, whichever is solved.

| Case | Solved pixels | Wall part, 16 threads, ms (mean) | Efficiency cores left out, ms (rounds) |
|---|---|---|---|
| one128 | 50 613 | not reduced | 18.4, 14.4 → 12.9, 12.0 |
| one256 | 68 121 | 21.2 → 17.2 | 20.0, 15.7 → 15.0, 13.4 |
| trapped256 | 51 101 | not timed | 290, 292 → 254, 261 |
| two256 | 65 536 | not timed | 184, 161 → 170, 156 |
| near256 | 202 621 | 584 → 570 | 671, 566 → 625, 579 |
| one512 | 267 289 | 59.2 → 52.5 | not capped |
| two512 | 262 144 | not timed | not capped: 1134 ms on 16 threads, 1189 on 12 |

Table builds take as long on 12 threads as on 16 (trapped 128 to 136 ms, two beams 7.3 to 7.9 s), so `native.N_THREADS` stays one per CPU.

**The defaults, timed again** (`2026-12-23-defaults.py`, M3 Max, two alternated rounds, 5074c02 → 7e189e9): whole `chi_map` and `chi_maps` calls, a march slab the median of slabs 5 to 10.

| Slab | Method | March slab, ms | First slab, ms |
|---|---|---|---|
| one beam, 128² | native | 10.2, 11.7 → 9.3, 8.7 | 39.8, 44.8 → 39.6, 33.6 |
| one beam, 256² | native | 16.1, 17.1 → 11.7, 11.5 | 156, 144 → 126, 140 |
| one beam, 512² | native | 47.7, 45.2 → 39.9, 39.7 | 310, 316 → 283, 281 |
| two beams, 128² | native | 23.5, 24.4 → 23.5, 20.9 | 48.7, 54.5 → 44.6, 44.7 |
| two beams, 256² | native | 111, 113 → 113, 114 | 176, 181 → 177, 176 |
| two beams, 512² | native | 516, 529 → 519, 515 | 705, 663 → 686, 663 |
| one beam, 128² | metal | 3.15, 3.42 → 3.17, 3.03 | 24.0, 24.3 → 23.3, 23.2 |
| one beam, 256² | metal | 7.83, 7.71 → 7.85, 7.83 | 67.4, 65.8 → 71.0, 66.0 |
| one beam, 512² | metal | 36.7, 39.2 → 35.0, 34.4 | 213, 212 → 193, 196 |
| two beams, 128² | metal | 8.19, 8.29 → 8.44, 8.10 | 26.1, 26.2 → 27.4, 26.5 |
| two beams, 256² | metal | 23.9, 23.8 → 24.2, 23.6 | 53.0, 53.9 → 55.1, 53.1 |
| two beams, 512² | metal | 107, 107 → 106, 106 | 148, 145 → 140, 142 |

The CPU gains with one beam (−30 % at 256², −14 % at 512²), not with two at 256² and 512². Metal gains at 512² only: −9 % with one beam, 1 % with two.

**The Ryzen 3 4100** (same script with `"native"`, 8 threads, Linux 7.3.10, 5074c02 → 1ffc374, whose code is 7e189e9's). There are no efficiency cores to leave out, so only the wall part can gain. Four alternated rounds; one run of each build was disturbed (42.7 and 43.0 ms at 128² with one beam, a slab the change does not reach, against 37.3 to 38.9 ms in the others) and is left out.

| Slab | March slab, ms | First slab, ms |
|---|---|---|
| one beam, 128² | 37.3, 37.6, 37.4 → 37.7, 38.9, 37.4 | 141, 142, 142 → 143, 146, 141 |
| one beam, 256² | 54.4, 54.5, 54.4 → 45.0, 45.3, 45.9 | 520, 513, 518 → 486, 481, 483 |
| one beam, 512² | 198, 197, 199 → 181, 177, 179 | 1183, 1179, 1168 → 1099, 1092, 1095 |
| two beams, 128² | 81.3, 90.2, 90.1 → 89.0, 90.8, 90.5 | 176, 185, 184 → 182, 185, 186 |
| two beams, 256² | 551, 575, 574 → 571, 559, 559 | 793, 830, 840 → 827, 831, 794 |
| two beams, 512² | 2685, 2683, 2699 → 2695, 2701, 2686 | 3390, 3364, 3388 → 3383, 3397, 3401 |

With one beam a march slab gains 17 % at 256² and 10 % at 512², a first slab 7 % at both. Two beams, with no wall, do not change.

**The RTX 3050** (same script with `"cuda"`, its host the Ryzen, driver 620.70.10, fad97c1 → e8502ac, whose code is 7e189e9's). Three alternated rounds.

| Slab | March slab, ms | First slab, ms |
|---|---|---|
| one beam, 128² | 9.91, 9.85, 9.85 → 9.95, 9.94, 9.96 | 30.8, 30.5, 30.6 → 30.7, 30.7, 30.5 |
| one beam, 256² | 13.5, 13.4, 13.4 → 13.4, 13.5, 13.4 | 577, 574, 572 → 328, 323, 332 |
| one beam, 512² | 34.2, 34.2, 34.3 → 33.9, 34.0, 34.4 | 1040, 1047, 1045 → 601, 586, 607 |
| two beams, 128² | 28.6, 28.4, 28.4 → 28.6, 28.6, 28.5 | 75.2, 74.8, 74.7 → 75.4, 75.0, 75.1 |
| two beams, 256² | 95.6, 95.6, 95.6 → 95.8, 96.0, 95.7 | 148, 148, 148 → 148, 148, 148 |
| two beams, 512² | 369, 369, 369 → 365, 365, 366 | 447, 446, 448 → 446, 445, 447 |

The first slab with one beam gains 43 % at 256² and 512²: the wall setup folded by mirror symmetry (`2026-12-23-wall-setup.md`). March slabs move by 1 % at most. The box had a new kernel and driver since the older `"cuda"` timings, so only the two sides of this table compare.
