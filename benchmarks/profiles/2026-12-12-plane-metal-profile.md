# The warm plane two-beam slab on Metal: deep profile of a full cell (2026-12-12)

What the warm plane two-beam `slab_solve` of the fit's NLSE march spends on the M3 Max, at tree
1b8dc2d: Python, the library's host stages, each GPU dispatch kind against the roofline, the round
trips and lanes, why the operator calls double after the first 50 slabs, the exit slabs, and a
non-deterministic run that ended on the CPU. Nothing is optimised here: the levers at the end are
measured as variants of the replay or bounded by closed forms. Raw output, trimmed:
[2026-12-12-plane-metal-profile.log](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-12-plane-metal-profile.log) (every run's summary, the
per-window analysis, the closed forms, the coarse-grid error),
[-stock](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-12-plane-metal-profile-stock.log) (every slab line of stock1 and of the linear-start
variant), [-instr](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-12-plane-metal-profile-instr.log) (every `prof solve` line; class lines of
slabs 30, 200, 380, and of the exit slabs in both instrumented runs) and
[-passes](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-12-plane-metal-profile-passes.log) (the `prof passes` lines of the window slabs, one
and two lanes).

## Configuration

- Machine: MacBook Pro M3 Max, 40-core GPU, 48 GB. GPU ceilings 394 GB/s and 12.10 TFLOP/s float32
  ([2026-12-03-metal-kernels.md](2026-12-03-metal-kernels.md)).
- Tree 1b8dc2d, `chi_maps(..., method="metal")` as the fit's NLSE march calls it: one cell of 401
  calls (z = 0, the first slab middle, 399 more), 768 × 768 plane grid (P = 589 824 pixels, all in
  the cell), 17 velocity classes × 10 ground states (n = 5 898 240 floats, 23.6 MB, a class vector),
  table 145 × 241 nodes, tolerance 1e-5 (`SOLVE_TOLERANCE`, `alkalichi/nonlocal_chi.py:60`), restart
  15 (`:62`), 40 restarts at most (`MAX_RESTARTS`, `:63`), quadratic warm start
  (`EXTRAPOLATION_HISTORY = 2`, `:108`). Two lanes (the grid's default: g P = 5.9 M is above the
  3-lane limit 2 026 471). 1666 MB on the device.
- The fit's own number for this cell is 494 s a tilt; the recording below spent 481 s in `chi_maps`
  solves, the replays 466–474 s.
- Load: each run alone in the job queue (other sessions' CPU jobs ran beside some); 1-minute load at
  the end of the runs 2.8–5.6.

## Method

1. **Record.** The fit's march ran once with a recorder around `chi_maps`: each call's two
   intensities (fluid and defect, 768², float64), its operator calls and wall time. 401 calls,
   187 747 operator calls, no CPU fallback.
2. **Replay.** A driver feeds the recorded intensities to `chi_maps` in order, with the march's warm
   start chain (each slab's start from its own earlier solutions, as in the fit), and checks every
   slab against the recording: the same operator calls and each chi map's complex sum within 1e-9
   relative. It times `chi_maps`, `metal.slab_solve` and the ctypes call per slab. A Metal
   `RuntimeError` hands that slab and every later one to `"native"`, as the fit does
   (NLSE `callbacks.py:800-802`).
3. **Instrumented build** (scratch copy, not landed), `AK_PROF=1`: per solve one `prof solve` line
   (setup sub-stages, lanes, refine, harvest, `read_chi`; lane timers summed over the two lane
   threads; the checker thread's idle and work), one `prof class` line per class (lane, calls,
   trips, float32 residual, formed, accepted on the device) and one `prof trip` line per command
   buffer (kind, step, commit, `GPUStartTime`, `GPUEndTime`, when the host saw it). Trip kinds:
   W warm start, C cold start, k Arnoldi step k, f restart (forms the update), r the residual after a
   restart, F finish (forms the update and the residual). A class costs 1 + steps + restarts calls.
4. **Pass mode**, `AK_PROF_PASSES=1`: one compute encoder per dispatch with stage-boundary
   timestamps, giving each dispatch's GPU time; VkFFT's transforms are timed whole. Run with one lane
   (passesl1: no dispatch shares the GPU) and two (passes1).
5. **Closed forms** of bytes and flops per dispatch kind (`closed.py`), and **variants** of the
   replay that change one constant (`variant.py`, stock build): their check fails by design, since
   they take another iteration path; each still runs every slab to the tolerance and certifies it.

Windows: early 3–20 and 21–39, mid 191–210 (the "slab" of the lever table), late 361–390, exit
392–400. Medians unless said otherwise.

| Run | Build | Load | Replay | Warm median `slab_solve` | Solve sum | Check |
|---|---|---|---|---|---|---|
| stock1 | stock | 3.6 | 474.4 s | 1169.71 ms | 469.77 s | passed |
| stock2 | stock | 5.8 | 469.3 s | 1163.63 ms | 465.74 s | passed |
| instr1 | `AK_PROF` | 4.7 | 489.7 s | 1198.38 ms | 479.69 s | 8 mismatches, slabs 394–400 |
| instr2 | `AK_PROF` | 4.6 | 478.0 s | 1188.47 ms | 473.64 s | passed |
| passes1 | `AK_PROF_PASSES` | 5.1 | 478.0 s | 1174.97 ms | 473.19 s | passed |
| passesl1 | `AK_PROF_PASSES`, 1 lane | 2.8 | 547.4 s | 1358.37 ms | 542.94 s | passed |

Overhead: instr2 and passes1 are 0.7–1.7 % above the stock sums (and 0.4–2.1 % on the warm
median); the stock runs differ by 0.9 % between themselves. instr1 is discussed in
[Non-determinism](#non-determinism).

## Stages of a slab

Stock1's slab lines and instr2's `prof solve` lines (ms):

| Window | Calls | `slab_solve` | Entry | Setup | Lanes | Refine | `read_chi` | Python around |
|---|---|---|---|---|---|---|---|---|
| 3–20 | 186 | 512.0 | 504.7 | 11.6 | 438.4 | 0 | 53.9 | 3.2 |
| 21–39 | 274 | 741.0 | 737.0 | 11.7 | 671.5 | 0 | 54.0 | 3.2 |
| 191–210 | 542 | 1325.3 | 1357.6 | 11.4 | 1291.8 | 0 | 53.8 | 5.9 |
| 361–390 | 424 | 1066.1 | 1035.9 | 11.3 | 970.6 | 0 | 53.5 | 5.6 |
| 392–400 | 1281 | 3230.7 | 3221.0 | 11.4 | 3136.2 | 18.8 | 53.4 | 6.1 |

- The slab is the lanes stage: setup (strength 6.9, dwell 2.5, the window inverses 1.1, lookup 0.8)
  and `read_chi` (the host's conversion of the 17 classes to chi) are flat, 65 ms together. Python
  around the call (`chi_maps` − ctypes) is 3–6 ms. The wall per operator call is 2.4–2.8 ms; across
  the recording's slabs calls and seconds correlate at 0.997.
- Inside the lanes (summed over both lane threads): forming the starts 28 ms, the reference norms
  11 ms, encoding 2–5 ms, committing 1–4 ms; the rest is the spin on the GPU. The checker thread idles
  1276 ms of a mid solve (it widens 17 classes in 16 ms and checks none in float64).
- Round trips: commit to `GPUStartTime` 0.10 ms, `GPUEndTime` to the host seeing it 0.05 ms, host gap
  between a lane's trips 0.01 ms. With the other lane's work filling these, the GPU is busy (the
  union of both lanes' command buffers) 1258 of the 1292 ms of a mid lanes stage: 28 ms idle (2 %),
  13–25 ms in the other windows but the exit (158 ms). The solve is GPU-bound.

## GPU passes

One lane, pass mode (passesl1), mid window, ms a solve:

| Kind | ms | Share | µs a dispatch | Dispatches |
|---|---|---|---|---|
| update | 314.3 | 23.2 % | 538.6 | 583.5 |
| dots | 272.1 | 20.1 % | 387.1 | 703 |
| pump | 189.8 | 14.0 % | 349.9 | 542.5 |
| fft_fwd | 130.0 | 9.6 % | 231.8 | 560.5 |
| coeffs | 126.0 | 9.3 % | 251.1 | 501.5 |
| fft_inv | 96.6 | 7.1 % | 172.3 | 560.5 |
| drain | 90.1 | 6.7 % | 166.2 | 542.5 |
| multiply | 42.1 | 3.1 % | 75.2 | 560.5 |
| warm, assign, precondition, drive, others | 75.4 | 5.6 % | | 17 each |
| sum | 1353.0 | | | |

- Orthogonalisation (update, dots, coeffs, assign) is 53.9 % of the GPU time at mid, 43.5 % early
  (3–20), 58.3 % at the exit; the operator (pump, the two transforms, multiply, drain) 40.5 %; the
  per-class start 5.6 % (14 % early, when solves are short).
- Two lanes (passes1): the same kinds, each dispatch 1.63× longer at mid (1.58–1.68× in the other
  windows, 1.28× at the exit), since the lanes share the GPU. The lanes stage is 1283 ms with two
  lanes against 1495 ms with one: two lanes buy 1.16× (1.09× early).

## Kernels against the roofline

`closed.py`, a mid solve on one lane. Per step k the new vector is orthogonalised against k + 1
basis vectors: 7.47 on average at mid (from the trip lines), in ⌈(k + 1)/8⌉ `dots` dispatches
(`DOT_BLOCK`, `native/metal/slab.h:28`), then one `update`; each restart or finish forms the update
from 12.3 vectors on average.

| Kind | Bytes a solve | Measured | Rate | Floor | Above floor |
|---|---|---|---|---|---|
| dots | 112.1 GB | 272.1 ms | 412 GB/s | 284.6 ms | none |
| update | 135.0 GB | 314.3 ms | 430 GB/s | 342.6 ms | none |
| pump | 38.4 GB, 0.51 TFLOP | 189.8 ms | 203 GB/s, 2.7 TFLOP/s | 97.5 ms | 92.3 ms |
| drain | 38.4 GB | 90.1 ms | 426 GB/s | 97.5 ms | none |
| fft_fwd | 26.5 GB one pass | 130.0 ms | 204 GB/s | 67.2 ms (two passes 134.4) | 62.7 ms (none) |
| fft_inv | 26.5 GB one pass | 96.6 ms | 274 GB/s | 67.2 ms (two passes 134.4) | 29.4 ms (none) |
| multiply | 27.2 GB | 42.1 ms | 645 GB/s | 69.0 ms | none |
| coeffs | 21.5 kB a dispatch | 126.0 ms | | ~0 | 126 ms |

- Four kinds run above 394 GB/s (`multiply` at 645 GB/s), so the measured bandwidth is not a lower
  bound on their time. A likely reason is operands still in the GPU's cache (the vector just
  written, the spectrum); not measured, there are no hardware counters here. The floors are
  therefore estimates, and the ceilings of levers 4 and 5 are not upper bounds.
- `pump` (two bilinear 10 × 10 matvecs a pixel, `native/metal/slab.metal:59-78`, `:144-158`) runs at
  half its streaming floor; its flops (0.51 TFLOP a solve, 2.7 TFLOP/s) need 42 ms at the peak, under the 97.5 ms
  streaming floor. That floor counts the vectors' traffic only, not the reads of the bilinear tables.
- The transforms are VkFFT 2-D, one pass an axis: `fft_fwd` (130.0 ms) sits at the two-pass figure
  of 134.4 ms, `fft_inv` (96.6 ms) under it.
- `coeffs` (`slab.metal:463-488`) is latency: one thread per coefficient sums 720 group partials in
  order, compensated, 251 µs a dispatch for 21.5 kB of input.
- Streaming floor of a mid solve (single-pass transforms): 1026 ms, for the seven streaming kinds,
  which measure 1135 ms on one lane: 1.11× like for like. With `coeffs` (126 ms), `assign` (17 ms)
  and `start` (75 ms), which have no streaming floor, the one-lane pass time is 1353 ms. The
  two-lane stage takes 1283 ms, less than that one-lane pass work: the lanes already hide part of
  the latency, so the one-lane figures do not bound what a faster `coeffs` returns on two lanes.

## Calls, cycles and lanes: why the calls double

| Window | Calls a slab | Calls a class | Classes done in one cycle | Cycles, max | Defect peak | Defect miss, constant / linear / quadratic |
|---|---|---|---|---|---|---|
| 3–20 | 186 | 11 | 98 % | 2 | 2.4e6 W/m² | 5.1e-3 / 1.7e-4 / 1.7e-5 |
| 21–39 | 274 | 16 | 75 % | 2 | 2.1e6 | 5.0e-3 / 2.0e-4 / 2.2e-5 |
| 191–210 | 542 | 32 | 3 % | 4 | 3.2e7 | 1.2e-1 / 1.7e-2 / 6.5e-3 |
| 361–390 | 424 | 25 | 25 % | 19 | 5.7e6 | 8.9e-2 / 1.9e-2 / 3.4e-3 |
| 392–400 | 1281 | 27 | 14 % | 41 | 1.9e7 | 6.2e-2 / 1.9e-2 / 5.3e-3 |

(Defect miss: |D − P(D of the slabs before)| / |D| of the recorded defect intensity, P the constant,
linear or quadratic extrapolation; a proxy for how well the start can predict the slab.)

- **Which classes**: all of them. The calls a class double from 16 to 32 because a class stops
  fitting in one 15-step cycle: 75 % of the classes finish in one cycle at 21–39, 3 % at mid. The
  low classes (v 2–5) cost most (39–40 calls at mid against 26–28 for v 12–16).
- **When**: slab 50 takes 292 calls, slab 60 421, slab 70 485. The doubling happens at slabs 50–70,
  while the defect peak still sits near 2e6 W/m²; the peak climbs to 2.7e7 between slabs 80 and 100,
  when the calls are already up. The intensity's extrapolation misses triple over the same slabs
  (linear 4.8e-4 at slab 50, 1.5e-3 at 70) and grow fifteenfold from slab 40 to 100. Across the warm slabs the calls correlate with
  the log of the defect peak at 0.54 and with the log of the quadratic miss at 0.52: the focus and
  the start quality move together, and neither alone predicts the calls.
- **The warm start decides it** (measured, the lever table's first line): the same replay with a
  linear start (`EXTRAPOLATION_HISTORY = 1`, `SUMS_HELD` left at 4; see "Warm start") takes 322 calls at mid instead of 542, and 96 instead of
  186 at 3–20; a constant start takes 444. The intensity's own misses favour the quadratic (6.5e-3
  against 1.7e-2 at mid), so the start's error is not the trajectory's: a plausible reading is that
  each held deviation carries its solve's error (residual up to 1e-5), which the quadratic's
  coefficients (3, −3, 1) amplify by √19 = 4.4 and the linear's (2, −1) by √5 = 2.2. Not verified:
  the start residual is not in the trip lines. `nonlocal_chi.py:108` measured the opposite at 128²
  and 256².
- **Restart length**: 30 takes fewer calls (466 at mid) but each step orthogonalises against twice
  the basis, 1492 ms at mid; 8 takes 694 calls, 1408 ms. 15 is the best of the three.
- **Lanes** (40 slabs, solve sums): 1 lane 28.22 s, 2 lanes 25.15 s, 3 lanes 25.72 s, 4 lanes
  25.54 s (stock1, 2 lanes: 24.44 s, so ~3 % is run-to-run). More lanes do not help: the GPU is
  already busy 98 % of the lanes stage.

## The exit regime

Slabs 392–400 cost 29.3 s (stock1), 19.7 s above the late median rate of 1066 ms a slab, for 9 of 401
slabs. Instr2:

- Slabs 393–398 each hold one or two classes that **stagnate**: 641 calls (40 restarts of 15 steps,
  `MAX_RESTARTS`), float32 residual still 2.5–4.4e-5 (2.5–4.4× the tolerance). Eight such classes in
  the run, none before slab 393. Each costs 1.65–2.8 s of lane time.
- A stagnated class is not accepted on the device, so the checker computes its float64 residual
  (15 ms) and `refine` runs a float64-residual correction solve on lane 0 (C then F: 19 ms a class).
  That correction is cheap; the 640 calls before it are the cost.
- The checker widens classes in order, and a lane may reuse a slot only once the class four places
  back is widened (`solve.cpp:962`): a stagnating class holds the other lane, 1.78 s of waiting
  (`exposed_ms`) in a median exit solve, while the GPU runs one lane at its one-lane rate.
- With the linear start the exit window takes 248 calls a slab, 690 ms, no float64 check or refinement
  fires over the 401 slabs (so every class is accepted on the device): the exit costs 0.85 s above its late rate.

## Non-determinism

instr1 failed its check: from slab 394 on its iteration path differs from the other runs. instr2,
passes1 and the one-lane passesl1 agree with each other on every class line of every slab; stock1
and stock2 carry no class lines (no `AK_PROF`) and agree with them on the operator calls and the
chi sums of every slab.

- **First difference**: slab 394, class 3 (lane 1). Its trips have the same kinds and steps for 617
  trips; at trip 618 instr1 finishes after step 5 (582 calls, float32 residual 7.95e-6, formed and
  accepted on the device), while instr2 goes on with step 5 and runs to 641 calls (residual
  3.1e-5), is checked in float64 and refined. The trip lines carry no residuals, so the values may
  have differed earlier without changing a kind; what is certain is that the stopping test, which
  compares the float32 estimate with 8e-6 (tolerance − `DEVICE_MARGIN`, `solve.cpp:1021-1024`),
  came out differently on a class that had sat near that threshold for hundreds of calls.
- **After**: classes 3 and 5 differ at 394–398 (instr1 refines class 3 twice at 397 and 398); at
  399 class 4 differs too (83 against 276 calls), although its own class lines at 396–398 are equal:
  unresolved whether its slab-398 correction differs or a second event struck. The chi sums move by
  2e-14 at 394 and 1.5e-10 at 396–399: every slab is still certified.
- **Slab 400**: in instr1 class 3 stagnates again and its three corrections
  (`AK_METAL_REFINEMENTS`, `native/include/alkalichi/metal.h:78`) end at 1.027e-5, above the
  tolerance. `metal.slab_solve` raises "Metal slab solve not certified" for any residual above 1×
  the tolerance (`alkalichi/metal.py:425-430`), where `chi_map` accepts up to 10×
  (`RESIDUAL_SLACK`, `nonlocal_chi.py:64`, `:730`). The replay, like the fit, moved to `"native"`:
  that slab took 9.7 s of `chi_maps` (the failed Metal solve and the native one) against 3.5 s.
- **What makes the path depend on timing**: the kernels' reductions are fixed-order (group sums,
  `dots`, the compensated `coeffs`, `update`), the host sums are in order (`solve.cpp`
  `true_residual`, `reference_of`), each lane has its own buffers and shared event
  (`solve.cpp:97-150`), the checker's scratch is its own (`solve.cpp:114`, used only at `:696` and
  `:839`), and the slot reuse waits on the widening (`:962`). The one timing-dependent data path
  found: `Batch::run` spins until the command buffer's shared event is signalled and the host then
  reads the shared result buffers before the buffer is `Completed` (`native/metal/slab.cpp:312-327`),
  which `slab.h:123-127` documents as "our inference from encodeSignalEvent's documentation, not a
  guarantee". Two lanes on one queue make the signal-to-read timing vary. A hypothesis, not proven. The two pass-mode runs (passes1, passesl1) wait for `Completed` before the host reads and did not diverge: consistent with it, on two runs.
- **Exposure in production**: in the fit, the first `RuntimeError` sets the member's method to
  `None` (NLSE `callbacks.py:800-802`; it is set again only at `:422`, in `__init__`), so every later
  slab of that march runs on the CPU. Here it happened in 1 of the 4 runs of identical inputs that read without waiting for `Completed` (stock1, stock2, instr1, instr2), at the
  last slab, so it cost 6.2 s. The regime that allows it (stagnating classes refined to just above
  1×) spans slabs 393–400 of this cell; a failure at 393 would put 8 slabs on the CPU, one in an
  earlier stagnation would put the rest of the march there. The native slab rate of this cell is not
  measured.

## Warm start (follow-up of lever 1)

With three deviations held the start is x_n + (x_n − x_(n−1)) + t (x_n − 2 x_(n−1) + x_(n−2)),
coefficients (2 + t, −1 − 2t, t): t = 1 is the quadratic (stock), t = 0 the linear start. An error
of equal size in each held deviation is amplified by √(5 + 8t + 6t²): 4.36 at 1, 2.24 at 0, 1.73 at
−1/3, 1.53 at −2/3. Each variant patches the start in Python on stock 1b8dc2d (session scratch
`variant.py`, `blend.py`), Metal, M3 Max under a load of 4 to 7, tolerance 1e-5. The rows below the
linear one replace the whole coefficient function, which also switches off the scaling of the start
by the intensity sums (`_start_coefficients`); the radial march is therefore given with the scaling
on and off. Operator calls:

| Start | Plane cell, 401 slabs: calls, solve s | Plane, slabs 0–210: calls of 3–210, solve s | Radial pair march, scaling on: calls of slabs 3 on, warm median a slab | Radial pair march, scaling off: same | `bench_slab_march.py` 256², calls a slab |
|---|---|---|---|---|---|
| quadratic, t = 1 (stock) | 187,747, 471.3 | 91,247, 231.3 | 129,124, 689 | 117,858, 638 | 71–83 |
| linear, t = 0 | 97,665, 268.1 | 43,539, 117.1 | 76,500, 400 | 48,567, 242 | 104–110 |
| t = −1/3 | 102,124, 267.6 | 43,997, 119.6 | 79,416, 423 | 50,133, 255 | 115–123 |
| t = −2/3 (least-squares line) | | 46,356, 126.3 | | 52,385, 265 | |
| adaptive t | | 57,456, 152.2 | | 49,832, 238 | |
| last deviation alone | | not counted, 176.6 | 83,316, 425 | (never scaled) | 260–262 |

- Plane cell: this record's replay. Radial pair march: 200 slabs of 1 mm, 2048 nodes, restart 15
  (the driver of `2026-12-12-radial-metal-profile.md`); a march takes 9.66 s with the quadratic and
  6.62 s with the linear start, scaling on. Benchmark: `--window 256 --method metal`, one beam,
  19 classes × 5 populations, restart 30, power drift 0.99 and waist drift 1.01 a slab, slabs 3 to
  5; at 128² the three starts take 71–84, 102–108 and 112–120.
- The linear variant sets `EXTRAPOLATION_HISTORY = 1` and leaves `SUMS_HELD` at 4. With `SUMS_HELD`
  3 the plane takes the same calls on each of the 211 slabs (radial 77,936), and the quadratic with
  the scaling off reproduces stock on each of them: the scaling never fires in this cell.
- With the linear start, as with t = −1/3, no float64 check and no refinement fires over the 401
  slabs; with t = −1/3 the exit window (392–400) takes 263 calls a slab against 1281.
- The adaptive rule, t = ⟨D2_new, D2_old⟩ / ⟨D2_old, D2_old⟩ clipped to [−2/3, 1] with D2 the
  second difference of the held deviations, drifts back toward the quadratic on the plane cell.
- Landed: the linear start, `EXTRAPOLATION_HISTORY = 1` with `SUMS_HELD` pinned at 4
  (`alkalichi/nonlocal_chi.py`). It takes the fewest calls on the plane cell and on the radial
  march, scaling on or off, and one held deviation less; it costs about 40 % more calls than the
  quadratic on the benchmark's smooth analytic drift. The landed code reproduces the variant on
  every slab: 96,948 calls of slabs 3 on over the plane cell (solve 245.5 s, with the chi read-out
  of lever 6 landed too) and 76,500 on the radial march.
- The scaling by the intensity sums cost the radial march 37 % of its calls with the linear start
  (76,500 against 48,567, 22.3 against 17.4 ms a slab) because the sum over the radial nodes was
  unweighted by r: it followed the beam's shape near the axis (ratio of consecutive slabs 0.916 to
  1.068) and the scaling fired on 179 of the 200 slabs. Weighted by r (the power: 0.979 to 0.984 a
  slab) it never fires on that march, which now takes 48,567 calls with the scaling on
  (`_intensity_sum`, `alkalichi/nonlocal_chi.py`).
- The scaling itself stays. Re-measured with the linear start on an absorbed single beam
  (Beer-Lambert march without diffraction, 200 slabs of 1 mm, 128², method native, restart 30,
  tolerance 1e-5, M3 Max; the power falls by 0.946 a slab at slab 100), operator calls of the 200
  slabs with the scaling on against off: 25,782 against 41,524 at 5 W (it fires on 125 slabs),
  22,902 against 49,297 at 1 W (175 slabs). A repeat of the 5 W march gives 25,783 and 41,521: the
  native march is not bitwise the same from run to run here (cause not looked for).

## Pipelined GMRES (follow-up of lever 4)

A class the device may accept, at a restart of at most 15 (`native/metal/solve.cpp`
`PIPELINED_RESTART`; `chi_maps` solves at `TWO_BEAM_KRYLOV_DIMENSION` = 15), takes pipelined
Arnoldi steps (p(1)-GMRES, Ghysels et al. 2013): one sweep over the basis both orthogonalises and
forms the operator's next input, and the class is accepted on the operator's true float32 residual.
Refinement and `host_check` solves, and any restart above 15, keep the stock steps (at restart 30
the pipelined relation drifts: true over estimated residual 15.8 median, 1.003 at 15). Full cell
replay, 401 slabs, 768², Metal, M3 Max, tolerance 1e-5, linear start, two runs each, alternated:

| Build | Solve sum | Calls, slabs 3 on | chi against main, worst over its spread (slabs 200, 395, 400) | Device memory |
|---|---|---|---|---|
| main 3b5a0a0 | 250.4, 247.6 s | 96,948 | 0 (run to run) | 1666 MB |
| pipelined | 229.2, 226.6 s (−8.5 %) | 110,953 (+14.4 %) | 9.4e-8 | 1713 MB |

No float64 check, refinement or error in any run. More calls, each cheaper: on one lane over slabs
21–39 the orthogonalisation of a solve falls from 385.5 to 264.8 ms and the operator rises from
305.0 to 334.1 ms (274 → 303 calls). Not measured: the radial march, CUDA (unchanged code there).

## Re-profile at 7034c3a and the per-count Arnoldi kernel

The profile above predates the linear start, the pipelined steps and the read-out. One pass-mode
replay of the same recording at 7034c3a (instrument rebased onto it, one lane, 401 slabs, 768²,
Metal, M3 Max, tolerance 1e-5): 262.2 s of solve, 228.4 s in GPU passes, no float64 check,
refinement or stagnated class. Calls a slab: 170 (slabs 21–39), 358 (191–210), 287 (392–400).

| Pass | GPU time | Share | A dispatch |
|---|---|---|---|
| `arnoldi` | 69.0 s | 30.2 % | 797 µs |
| `pump` | 38.8 s | 17.0 % | 347 µs |
| `fft_fwd` | 32.5 s | 14.2 % | 273 µs |
| `drain` | 21.9 s | 9.6 % | 196 µs |
| `fft_inv` | 21.0 s | 9.2 % | 176 µs |
| `warm` (the start's LU per window pixel) | 14.6 s | 6.4 % | 2153 µs |
| `update` | 10.1 s | 4.4 % | 401 µs |
| `multiply` | 9.0 s | 4.0 % | 76 µs |
| `arnoldi_last` | 3.7 s | 1.6 % | 1457 µs |
| `drive`, `start_scale`, `dots`, `drain_rhs` | 7.6 s | 3.4 % | |

Operator 54 %, orthogonalisation 37 %, start 9 %. The lookahead a converging cycle wastes is one
operator call (1.07 ms) a class: 6,817 classes, 7.3 s, 3.2 %. The `arnoldi` sweep stood 19.4 s
(8.5 %) above the 394 GB/s floor of the vectors it moves (count + 4 at 59.9 µs each): 1.08× at
one basis vector, 1.47× at fourteen, 97 µs for each vector more.

The kernel took its count at run time, with loops unrolled to 16 vectors and 19 sums whatever the
count. It is now one instance a count (`arnoldi_1` … `arnoldi_16`, as `dots_1` … `dots_8`), the
arithmetic unchanged. A dispatch, 40 slabs, pass mode, one lane (counts 9 and more: 19–57
dispatches each):

| Basis vectors | 1 | 4 | 8 | 14 | last (15) |
|---|---|---|---|---|---|
| before | 327 µs | 582 µs | 978 µs | 1586 µs | 1486 µs |
| per count | 319 µs | 553 µs | 819 µs | 1190 µs | 1027 µs |

Full cell, two lanes, no instrument, one run each: 228.34 → 219.58 s of solve (−3.8 %), the
operator calls of every slab equal and every χ map's sum bitwise equal (401 slabs). Not measured:
a second pair of runs, the compile time of the fifteen pipelines more per ground-state count.

## Pump pixels sorted by node (2026-12-13)

`pump` stood 1.70× above its streaming floor (347 µs a dispatch against 204 µs): the lanes of a
SIMD group read the tables at up to 32 different nodes. Each 32 × 8 tile now has its pixels sorted
by node on the host (`pixel_order`, 0.7 ms a solve on 8 threads). `pump` and `precondition`
compute the pixels in that order, with the same arithmetic. Microbenchmark of one dispatch (MLX,
real node maps): 349 → 285 µs at slab 200, 354 → 299 at slab 30, 315 → 277 at slab 380. A 16 × 8
threadgroup instead gives 311, 323 and 308; the sort and that group shape do not stack.

Full cell at 78f1248, two lanes, no instrument, base and patched alternated, two pairs, sum of
solve: 215.89 → 206.18 s, then 207.33 → 203.63 s (−4.5 %, −1.8 %); slabs 191–210 median
684 → 653 ms, then 658 → 645 ms. The operator calls of every slab are equal and every χ map's sum
is bitwise equal (401 slabs, both pairs). The replay passes σ_SE through
`build_two_beam_table(spin_exchange_cross_section=)`, so the calls match the earlier sections
(170 at slabs 21–39, 358 at 191–210).

## The operator's transforms as one VkFFT convolution (2026-12-13)

The forward transform looked 1.55x slower than the inverse (273 against 176 us a dispatch at 7034c3a).
Its own work is not: alone, either direction takes 166 us at 768^2, G = 10; behind pump-like traffic
the forward takes ~15 us more (system-level cache cold after the pump). The rest is the pump boundary
in its pass interval: the pass intervals overlap, their sum 11 % above the solve span.

Every operator call ran five passes over the 23.65 MB box (R2C rows, C2C columns, `multiply`, C2C,
C2R): 600 us at 394 GB/s, measured 589-600 us (1.0x). VkFFT's convolution fuses the column C2C, the
product by the multiplier and the inverse column C2C into one dispatch. That leaves three passes, a
360 us floor. alkalichi now plans it with the G fields as coordinate features sharing one kernel plane,
float2 (m / (Bx By), 0). Two changes to VkFFT 1.3.4's generator make it exact
(`native/metal/vkfft_metal_convolution.patch`):
- the fused inverse honours `normalize = 0` (NLSE's "1/ny trap");
- the kernel is indexed once for all coordinate features.
The result is bitwise equal to the separable transforms at 768^2.

Pass mode, one lane, slabs 3-20 / 21-39: fwd + multiply + inv 600.1 / 589.4 us -> `fft_conv`
461.3 / 435.2 us. The pass sum a solve goes 262.1 -> 242.3 ms and 322.6 -> 295.8 ms.

Full cell at 3e06253, two lanes, no instrument, base and patched alternated, two pairs, sum of solve:
203.94 -> 188.87 s, then 202.03 -> 190.19 s (-7.4 %, -5.9 %); slabs 191-210 median 654.8 -> 598.8 ms,
then 638.1 -> 605.4 ms. Operator calls of every slab equal, every chi sum bitwise equal (401 slabs,
both pairs), no float64 check or refinement fires.

Other box sides were checked at every 5-smooth side from 6 to 2400:
- bitwise at the powers of 2 and 3 and at many multiples of 5;
- 1-2 ulp (2.4e-7 relative) at others, mostly multiples of 5;
- no plan at 1458;
- wrong where VkFFT splits an axis into two uploads (2250, 2400).
`make_transform` takes the convolution only on 5-smooth sides that it plans in one upload an axis. Any
other box keeps the separable transforms and `multiply`.

Taken from NLSE's VkFFT-on-Metal work:
- the convolution;
- the normalize fix;
- the patch-digest source directory in `vkfft.cmake`;
- the refusal of a split axis.
Not taken:
- the per-field member convolution: 522 us against 417 for the separable path, and it needs the
  launch-offset patch;
- the `coalescedMemory` sweep: 8, 16 and 32 give the same plan, and 16 is already alkalichi's.

## Warm start without a per-pixel LU (2026-12-13)

`warm` took 2154 us a dispatch, 7x `pump`, 17 a solve: 14 % of the pass sum at slabs 3-20. It formed y = M^-1 start
with an LU of the interpolated 10 x 10 M in each thread. Microbenchmark (MLX, real node map, slab 200): the
interpolation and streaming alone take 285 us, the elimination the other ~1500. It is not register spill: the
fully unrolled register forms are slower at G = 6, 8 and 10 (2483 us at G = 10), the pivot-free elimination still
costs ~1100 us above the floor, and threadgroup (5265 us) or SIMD-shuffle (8848 us) layouts are slower again. One
thread eliminating a 10 x 10 system is issue/latency bound; sorting the pixels by node (`pixel_order`) saves 2 %.

`warm` now forms y without a solve. M interpolates the node inverses (1 - tau S_k)^-1 and S the node generators, so
y0 = (1 - tau S) start is exact at the nodes; between them M y0 = (1 + E) start. One correction
y = y0 + (1 - tau S)(start - M y0) leaves M y = (1 - E^2) start: three bilinear matvecs, the pixels in
`pixel_order`. Off the window y = (1 - tau S0) start as before. Without the correction the start costs ~1 operator
call more a class (+10 % over slabs 0-39) and a converged state no longer costs one call a class.

Pass mode, one lane, slabs 3-20 / 21-39, two alternated pairs: `warm` 2154 / 2153 -> 552 / 553 us, then
2159 / 2148 -> 554 / 539 us; the wall a solve 289.5 / 361.3 -> 273.2 / 347.0 ms, then 298.8 / 376.3 -> 281.0 /
350.4 ms.

Full cell at 3e06253, two lanes, no instrument, base and patched alternated, two pairs, sum of solve:
235.00 -> 221.20 s, then 221.40 -> 206.63 s (-5.9 %, -6.7 %); slabs 191-210 median 720.9 -> 701.9 ms, then
697.8 -> 654.5 ms. The arithmetic changes at float32: operator calls differ at 134 of 401 slabs (-4 to +6 a slab,
111777 -> 111768 in all), chi sums by at most 3.1e-8 relative, the chi maps at slabs 200, 395, 400 by at most
9.9e-8 of their spread. No float64 check or refinement fires. The patched runs are bitwise equal to each other.

## Levers

Ceiling: the time saved on a mid slab (191–210: 1325 ms in stock1) and, beside it, on the whole cell
(471.3 s, the sum of stock1's per-slab solve times; the fit's number is 494 s a tilt). Measured: a variant run, the cell
delta over the slabs it ran. Derived: from the pass times and closed forms; the cell figure scales
the mid-slab share to 471 s. The rows follow the measured cell ceilings; the derived ones are not strictly ordered. The ceilings
overlap: 1 and 2 cut the calls, 4 to 7 the time a call (4 and 7 share the dispatches of the
Gram-Schmidt step, 7 and 8 the latency the lanes hide), 6 is per slab. Certification: a class is
accepted either on the device bound (tolerance − `DEVICE_MARGIN`, which `solve.cpp:70` calls
"Measured, not rigorous") or on a float64 residual. Levers 4 to 8 leave that logic alone. With
lever 1 no float64 check fires (0 checks and 0 refinements over the 401 slabs, 16 and 8 in stock1),
so every class rests on the device bound. Lever 2 changes the discretisation, not the certification.

| # | Lever | Ceiling, mid slab | Ceiling, cell | Source | Change needed | float32 exposure |
|---|---|---|---|---|---|---|
| 1 | Linear warm start (b) | 491 ms (1325 → 834) | 203 s (471.3 → 268.1), exit regime gone | measured, full cell replay | the start's coefficients ("Warm start" below; `EXTRAPOLATION_HISTORY` is shared by every `chi_map` and `chi_maps` path, radial, single-beam and CUDA included) | none in the device arithmetic; over the replay the complex sum of each chi map stays within 1.5e-6 (relative, the largest over the slabs) of the recording's, which is not a pointwise bound; every class is accepted on the device bound, no float64 check fires; the replay feeds the intensities recorded on the quadratic march, a live march is not measured |
| 2 | Coarse two-beam solve, fine readout (a) | 1076 ms (248.8 ms at 384²) less the readout | 189 s over slabs 0–210 (231.3 → 42.4) | measured, 211 slabs; readout not measured | solve at 384², read chi out on 768² | not float32: discretisation, up to 3.6 % of the chi contrast at slab 200 (1e-5 at slab 30, 6.8e-4 at 380), cold solves |
| 3 | Exit slabs (g) | (late slabs) 2.2 s a slab above the late rate | 19.7 s, 0.85 s with lever 1 | measured | lever 1, or stop a stagnating class sooner and correct it in float64 (not measured) | none with lever 1; a shorter cap moves work to the float64 correction |
| 4 | One pass over the basis a step (d) | 258 ms (dots, scaled to two lanes; 243 ms of reads at peak) | ~92 s | derived | fuse the dots into the update (a one-reduction Gram-Schmidt) | orthogonality and summation order change; the stagnating classes are where it would show |
| 5 | `pump` at its streaming floor | 87 ms (92 on one lane) | ~31 s | derived | the bilinear tables' traffic (half the floor's rate now) | summation order of the matvec only |
| 6 | `read_chi` behind the lanes (f) | 54 ms a slab, not a call (51 if the last class stays exposed, not verified) | 21.6 s (401 × 53.8) | measured stage | convert each class when it is widened; the checker idles 1276 ms a mid solve | none: same arithmetic |
| 7 | `coeffs` kernel (e) | 126 ms on one lane; on two lanes not bounded by these figures (the two-lane stage, 1283 ms, already beats the one-lane pass work, 1353 ms) | not derived | derived (closed.log) | a tree or one-group reduction of the 720 partials | summation order of the coefficients (now compensated) |
| 8 | More classes per round trip, lanes (c) | ≤ 28 ms (GPU idle in the lanes stage) | ≤ 10 s | refuted: 3 and 4 lanes 2.3 % and 1.6 % slower than 2 (40 slabs) | — | — |
| 9 | Restart length (b) | negative: 30 costs +167 ms, 8 +82 ms at mid | +29.6 s, +7.1 s over 0–210 | refuted | — | — |
| — | Preconditioner (b) | not measured | | | | |

The three numbers that matter: the linear start alone takes 43 % off the cell and removes the exit
regime; the streaming kinds of a mid solve run at 1.11× their floor estimate, so only fewer calls or
fewer passes over the basis can return more; and 1 of the 4 runs that read results without waiting
for `Completed` ended on the CPU through a timing-dependent stagnation at the exit.

## Not measured

- The fine readout's cost after a coarse solve, and the coarse solve with the linear start.
- The native (CPU) slab rate of this cell, hence the cost of a fallback earlier in the march.
- How often the non-determinism strikes (1 of the 4 runs that read without waiting for `Completed`),
  and whether waiting for `Completed` removes it (the two pass-mode runs wait and did not diverge).
- A live march with a new start: the replay feeds the intensities recorded on the quadratic march.
- Whether class 4's divergence at slab 399 is a second event.
- The start residual of each class (would test the noise reading of lever 1).
- A preconditioner change; a cap on restarts for stagnating classes over the full cell.
- Hardware counters (cache hit rates, occupancy); host memory; slabs 0–2 (cold or plain starts) are
  outside the windows.

## Reproduce

```bash
git worktree add ../wt/stock 1b8dc2d && (cd ../wt/stock && uv sync)
git worktree add ../wt/instr 1b8dc2d && (cd ../wt/instr && git apply instrument.patch && uv sync)
ts -L prof-plane-stock -nf -- ./run.sh ../wt/stock stock1            # replay of rec/, 8 min
ts -L prof-plane-instr -nf -- ./run.sh ../wt/instr instr2 AK_PROF=1
ts -L prof-plane-passes -nf -- ./run.sh ../wt/instr passesl1 AK_PROF=1 AK_PROF_PASSES=1 REPLAY_LANES=1
ts -L prof-plane-history1 -nf -- ./runv.sh ../wt/stock history1full VARIANT=history1
ts -L warm-plane-lin -nf -- ./runv.sh ../wt/stock history1full VARIANT=history1   # "Warm start"
python analyze.py; python closed.py; python coarse_error.py
```

The recorder (`record.py`), the replay driver (`replay.py`, `variant.py`), the instrumentation and
the analysis scripts are throwaway probes of this record (session scratch), not part of the
repository.
