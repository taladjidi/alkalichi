# Metal slab solve (2026-12-03)

Superseded by 12fe427 (DEVICE_MARGIN 2e-6 where this record says 1e-6) and f20d9ff (default σ_vc 2.5e-17 m²; the runs here are at σ_vc = σ_SE); the quick/ scratch scripts it names were not kept.

`chi_map(..., method="metal")` on the plane grid: float32 restarted GMRES on the Mac GPU (the
certified scheme of `2026-12-03-mixed-precision.md`), the chunk dots combined and the Givens
rotations applied on the host in float64, then one float64 residual per velocity class on the
CPU, overlapped with the GPU's next classes, and at most 3 refinements per class. Timed against
`method="native"` on the same Mac. The default now accepts a class on the device by a measured
margin instead ("Device acceptance", and since 2026-12-04 on the residual GMRES ended on,
"Acceptance without a device application", with a margin that grows in a weak beam, "Weak-beam
guard", last section); the sections before it time the
float64 check of every class, `metal.configure(host_check=True)`.

## Configuration

- M3 Max (40-core GPU, 394 GB/s, 12.1 TFLOP/s float32; 16 CPU threads), macOS, VkFFT 1.3.4.
  This patch on f143dff (CPU levers 01–05); the box rows on the earlier base 4fadd50.
- 5 W Gaussian, w = 2.23 mm, 12.8 mm window: 128² (box 288², P = 50 613), 256² (576²,
  P = 202 621), 512² (1152², P = 810 693); 19 velocity classes, 5 ground populations,
  restart 30, `SOLVE_TOLERANCE` = 1e-5 on |b − AMy| / τ|m(S − S0)p_th| per class, 16 threads.
- `quick/median.py` (scratch): the medium marched 2 slabs with `"native"`, then the third slab
  solved by `_native_solve` cold and from the linear extrapolation ("warm", 57 operator calls),
  median of 9 (min–max). Alone on the machine through the job queue; load average 3–7, largely
  the solves' own 16 threads.
- March rows: `benchmarks/bench_slab_march.py --window W --tolerance 1e-5 [--method metal]`,
  quadratic start and cold, slabs 3–5 × 3 reruns, median of 9, both methods on the same tree
  (load 10.5–12.2 for Metal, 8.3–12.0 for native).
- χ error: max|χ − χ_native| / max|χ_native − χ(0)| on the window, against `"native"` on the
  same start. Residuals are float64 (the CPU check), the largest over the classes.

## Wall time

| window | start | native (ms) | metal (ms) | speed-up | calls | χ error | residual |
|---|---|---|---|---|---|---|---|
| 128² | cold | 70.2 (68.5–86.1) | 43.0 (39.4–108.2) | 1.6 | 149 | 2.9e-7 | 9.41e-6 |
| 128² | warm | 22.7 (22.4–24.1) | 19.6 (19.0–26.0) | 1.2 | 57 | 2.1e-7 | 6.05e-6 |
| 256² | cold | 361.6 (357.4–405.8) | 87.6 (84.6–150.3) | 4.1 | 149 | 3.5e-7 | 9.42e-6 |
| 256² | warm | 112.2 (111.5–114.2) | 51.3 (48.9–58.9) | 2.2 | 57 | 2.5e-7 | 6.06e-6 |
| 512² | cold | 1412 (1385–1496) | 345.6 (338.6–487.9) | 4.1 | 149 | 4.2e-7 | 9.41e-6 |
| 512² | warm | 440.7 (437.0–452.8) | 204.6 (202.0–226.6) | 2.2 | 57 | 3.7e-7 | 6.05e-6 |

Both methods take the same operator calls and report the same residual to 1e-3 of it (the
reference's 1e-5 margin and float32 rounding); no class needed a refinement (19 checks a slab).

March (`bench_slab_march.py`), the NLSE case; ms, median (min–max) of 9:

| window | start | native | metal | metal speed-up | calls |
|---|---|---|---|---|---|
| 128² | quadratic | 16.9 (15.8–20.5) | 16.4 (15.5–19.3) | 1.0 | 37–40 |
| 256² | quadratic | 65.0 (62.9–76.7) | 47.8 (45.8–50.1) | 1.4 | 36–38 |
| 512² | quadratic | 269.2 (268.0–299.8) | 195.1 (188.6–197.2) | 1.4 | 35–39 |
| 128² | cold | 79.3 (69.0–112.2) | 46.6 (40.7–54.6) | 1.7 | 148–149 |
| 256² | cold | 342.5 (334.9–369.4) | 99.8 (93.3–106.1) | 3.4 | 148–149 |
| 512² | cold | 1384 (1365–1472) | 356.4 (326.2–379.5) | 3.9 | 148–149 |

Largest residual 9.95e-6 (metal, float64 check) and 9.94e-6 (native). At 128² the Metal solve
only ties the CPU: at 0.86 ms per class the round trips (0.22 ms each) and the CPU check set
the time, not the GPU's bandwidth (30 % of it, below). At 512² the march is check-bound: the
float64 check is 19 CPU applications, about 180 ms of the 195 ms (stages below).

## Where the time goes

Stage ms (median), metal default; "GPU" is summed over the two lanes, "check" is the CPU
thread's busy time, "exposed" the wall time the lanes waited for it:

| window | start | GPU | host | check | exposed | setup |
|---|---|---|---|---|---|---|
| 128² | cold | 30.0 | 23.1 | 11.6 | 0.6 | 1.1 |
| 128² | warm | 11.8 | 10.2 | 12.1 | 0.6 | 2.3 |
| 256² | cold | 92.5 | 29.6 | 40.2 | 3.9 | 2.7 |
| 256² | warm | 46.3 | 14.2 | 42.0 | 3.1 | 10.7 |
| 512² | cold | 491.5 | 62.4 | 179.4 | 14.0 | 7.5 |
| 512² | warm | 161.6 | 40.0 | 180.0 | 59.5 | 34.9 |

- Cold is GPU-bound. Warm 512² is check-bound: the check is one CPU operator application per
  class (about 9.5 ms at 512², the CPU's own cost), 180 ms for 19 classes against 205 ms of wall,
  59.5 ms of it exposed. Levers 01–05 did not shorten it (182 ms before). Setup now includes the
  float64 reference τ|m(S − S0)p_th| per class on the CPU: +0.4, +1.3 and +5.2 ms at 128², 256²,
  512² cold.
- Round trips: 188 cold, 77 warm (1 + one per Arnoldi step and per restart). Each costs about
  0.22 ms of commit and `waitUntilCompleted` on a 40-core GPU; two lanes (two host threads,
  alternate classes, each with its own vectors, box and VkFFT plan) hide it behind the other
  lane's GPU work. Spinning on the command buffer's status instead of waiting slowed the GPU
  (128² cold 114.9 against 74.7 ms) and was dropped.
- Roofline share of the wall time, (operator bytes × (calls + 19) + sweep bytes) / wall /
  394 GB/s, with the operator at 0.36 GB a class at 512² (6.84 GB for 19,
  `2026-12-03-metal-kernels.md`, box 1125²) scaled by the box's pixels: 37 % and 30 % at 128²
  (cold, warm), 73 % and 46 % at 256², 74 % and 46 % at 512² (box 1152²). Sweeps: 2.32, 9.28,
  37.1 GB cold, 0.54, 2.16, 8.63 GB warm.

## Schedule options (ms, median of 9)

| window | start | default (2 lanes) | lanes=1 | serial (no overlap) | check_threads 8 | check_threads 4 |
|---|---|---|---|---|---|---|
| 128² | cold | 43.0 | 71.5 | 79.7 | 40.0 | 42.0 |
| 128² | warm | 19.6 | 46.7 | 39.1 | 31.3 | 32.5 |
| 256² | cold | 87.6 | 116.5 | 154.0 | 82.6 | 113.1 |
| 256² | warm | 51.3 | 84.3 | 93.8 | 60.8 | 103.0 |
| 512² | cold | 345.6 | 409.7 | 504.8 | 335.9 | 480.7 |
| 512² | warm | 204.6 | 206.6 | | | |

`check_threads` 0 (each call's threads, 16) stays: the warm solves, the march's, need the full
CPU at 256² and 512², where the check bounds the wall time.

## Box size: 1125² against the cost rule's 1152² (512²)

On base 4fadd50 (before the cost rule landed), runs in the order 1125, 1152, 1152, 1125 (`median.py 512 9 box`, `BOX=1152` patches the size);
ms, median of 9:

| box | metal cold | metal warm | GPU ms warm (summed) | native cold | native warm | device MB |
|---|---|---|---|---|---|---|
| 1125² | 351.0, 348.4 | 204.4, 204.5 | 151.0, 156.3 | 1559, 1572 | 601.1, 592.1 | 1261.8 |
| 1152² | 350.7, 369.8 | 199.0, 202.7 | 165.9, 170.8 | 1499, 1490 | 566.0, 568.7 | 1264.7 |

The GPU pays the 4.9 % more points (VkFFT has no odd-length penalty), but the wall time does not
move (warm −2 %, cold within its spread): the CPU check bounds it and gains from the even box.
χ error against native 4.2e-7 on 1152² (5.2e-7 on 1125²). Metal takes the shared box.

## Memory

Closed form, bytes: per lane (KRYLOV_DIMENSION + 7) n float32 with n = g P, plus the box
g B_x 2(B_y/2 + 1) float32; the slab B_x B_y + B_x (B_y/2 + 1) + 2 V nodes g² + 2 V g² + 2 W²
float32. It equals the measured `device_mb`:

| window | box | 2 lanes | 1 lane (both boxes) | host scratch per lane |
|---|---|---|---|---|
| 128² | 288² | 80.3 MB | 43 MB | 4.0 MB |
| 256² | 576² | 317.2 MB | 167 MB | 16.2 MB |
| 512² | 1152² | 1264.7 MB | 665 MB | 64.9 MB |
| 1024² | 2250² | 5042 MB (closed form) | 2541 MB (closed form) | 259.4 MB |

Plus the CPU check's slab (the native library's, on the host). 1024² was not run.

## Float32 error

- Every residual is relative to the CPU's reference τ|m(S − S0)p_th|, formed in float64 on the
  host from the same drive and row order (native/cpu/slab_pixel.h `drive`); only τ is the
  device's float32 one, so the reference takes a 1e-5 margin (`TAU_MARGIN`) and the reported
  residual bounds the true one. (τ32 − τ64)/τ64, the CPU's τ from `native.slab_solve`
  (scratch `quick/tau.py`, the beams at 5 W, w = 2.23 mm, 12 mm window; "vortex" is the
  Gaussian × 2r²/w², "speckled" × (1 + cos 7θ sin(r / 0.1 mm) / 2)):

  | window | Gaussian | vortex | speckled |
  |---|---|---|---|
  | 128² | −1.4e-8 | −9.6e-8 | −1.6e-7 |
  | 256² | +1.6e-8 | −3.3e-8 | +4.0e-8 |
  | 512² | −8.0e-8 | −4.4e-8 | −6.6e-8 |

  The largest, 1.6e-7, is 60 times below the margin; `test_dwell_time_matches_native` holds
  32² to 1e-6.
- χ against native: at most 4.2e-7 (cold, 512²), 3.7e-7 warm, below the 10 × tolerance of the
  light-induced change both are held to; the float64 residual meets 1e-5 in every class.

## Device acceptance

Up to 0a0bb78 (superseded below): a class whose float32 true residual r32 (|b − AMy| /
reference, on the device; one more device application for a class that ended on its Krylov
estimate) satisfies
r32 + `DEVICE_MARGIN` ≤ tolerance is accepted without the float64 check and reports
r32 + `DEVICE_MARGIN`; its float32 GMRES aims at tolerance − `DEVICE_MARGIN`. Every other class,
every class with `metal.configure(host_check=True)`, and every class at a tolerance at or below
the margin goes through the float64 check and its refinements as before.

- `DEVICE_MARGIN` = 1e-6 = 7.6 × the largest |r32 − r64| measured, 1.32e-7 (512² vortex, 1 W,
  march). r64 is the float64 check of the same widened solution; the scratch diagnostic build
  printed both per class (scratch scripts, not kept; M3 Max, the
  tests' medium of `tests/test_slab_metal.py` `_medium`, 23 classes, 12 mm window, tolerance
  1e-5, 2070 classes over the cases below; beams as in the τ table above, at 1 W and 5 W). Max
  |r32 − r64| per case, cold (23 classes) / the 4-slab march (92 classes, drift 0.99 in power
  and 1.01 in waist per slab):

  | window | Gaussian 1 W | Gaussian 5 W | vortex 1 W | vortex 5 W | speckled 1 W | speckled 5 W |
  |---|---|---|---|---|---|---|
  | 128² | 3.2e-8 / 1.1e-7 | 9.0e-9 / 3.1e-8 | 4.0e-8 / 1.3e-7 | 1.1e-8 / 3.0e-8 | 2.2e-8 / 6.7e-8 | 3.6e-9 / 1.3e-8 |
  | 256² | 3.6e-8 / 6.6e-8 | 9.9e-9 / 2.8e-8 | 3.4e-8 / 1.3e-7 | 1.2e-8 / 3.1e-8 | 2.1e-8 / 6.5e-8 | 4.3e-9 / 1.6e-8 |
  | 512² | 2.1e-8 / 9.0e-8 | 6.6e-9 / 2.6e-8 | 4.9e-8 / 1.3e-7 | 7.1e-9 / 2.9e-8 | 1.3e-8 / 6.9e-8 | 4.0e-9 / 1.4e-8 |

  The sign is mixed (r64 > r32 in one half to two thirds of the classes); 1 W runs about 4
  times 5 W (a weaker drive, a smaller reference); the window does not grow it.
- The margin is measured, not rigorous. A rigorous bound on the float32 operator's error is
  the FFT convolution's (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed.,
  Thm 24.2, forward and inverse transform of 1152² points, log2 = 20.3 stages, η ≈ 6.7u):
  with |u|, |m G*(λu)| and |δ| each at most 0.82 of the reference (diagnostic build), about
  1.2e-5 of the reference: above the 1e-5 tolerance and 91 times the measured error (1.32e-7), so it
  would accept no class. `metal.configure(host_check=True)` is the certified mode.

Timed in one queue session on the M3 Max (16 threads, 19 classes × 5 populations, tolerance
1e-5; this patch on c0fb7e0; load 4.4–10.0, the solves' own threads included). Cold and warm:
`quick/median.py W 9 check` (scratch), median of 9 (min–max) as above; march: `bench_slab_march.py
--window W --tolerance 1e-5 --method native | metal --host-check | metal`, quadratic start, slabs
3–5 × 3 reruns, median of 9. "forced" is `host_check=True`; stages are medians, ms, GPU summed
over the two lanes; checked: classes checked in float64 per solve (`Stats.host_checked`); χ
error as in the configuration, against native on the same start:

| window | start | native | metal forced | metal default | gain | GPU | host | check | exposed | checked | calls forced / default | χ error forced / default |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 128² | march | 17.0 (15.7–21.3) | 16.4 (15.5–17.2) | 17.0 (15.7–17.4) | −4 % | 10.4 | 8.4 | 1.2 | 0.1 | 0 | 37–40 / 57–59 | – |
| 128² | warm | 23.5 | 19.8 | 21.1 | −7 % | 14.3 | 10.7 | 1.4 | 0.0 | 0 | 57 / 76 | 2.1e-7 / 2.1e-7 |
| 128² | cold | 73.6 | 46.1 | 44.5 | 3 % | 33.2 | 23.7 | 0.5 | 0.0 | 0 | 149 / 169 | 2.9e-7 / 2.9e-7 |
| 256² | march | 65.7 (63.6–70.2) | 46.8 (45.4–47.7) | 30.9 (27.8–32.2) | 34 % | 27.5 | 9.7 | 3.5 | 0.1 | 0 | 36–38 / 53–59 | – |
| 256² | warm | 98.2 | 50.2 | 40.6 | 19 % | 39.3 | 13.4 | 4.4 | 0.1 | 0 | 57 / 76 | 2.5e-7 / 2.5e-7 |
| 256² | cold | 340.4 | 86.5 | 84.3 | 3 % | 98.1 | 28.0 | 2.0 | 0.1 | 0 | 149 / 169 | 3.5e-7 / 3.5e-7 |
| 512² | march | 280.5 (267.3–302.1) | 195.8 (190.9–203.4) | 113.3 (105.7–119.2) | 42 % | 152.4 | 17.3 | 11.1 | 0.4 | 0 | 35–39 / 53–59 | – |
| 512² | warm | 424.5 (421.0–434.5) | 201.9 (199.9–212.3) | 145.0 (140.3–146.4) | 28 % | 213.1 | 16.3 | 12.1 | 0.4 | 0 | 57 / 76 | 3.7e-7 / 3.7e-7 |
| 512² | cold | 1376 (1370–1484) | 353.9 (344.8–451.5) | 309.4 (307.8–311.9) | 13 % | 502.4 | 32.0 | 7.2 | 0.4 | 0 | 149 / 169 | 4.2e-7 / 4.2e-7 |

(gain: forced over default, 1 − default / forced; stages of the default.)

- No class was checked in float64 in any default solve here, nor on the 4-slab marches of the
  three beams at 5 W at 128² to 512² (scratch `quick/accept_probe.py`). The "check" stage left
  is the widening of each class's float32 solution to float64 (the returned state).
- Each class that ended on its Krylov estimate takes one more device application for its true
  residual: +19 to +20 calls a solve. At 128² that cancels the check it saves.
- χ: the bench gives none for the march; on the probe's marches the default differs from
  native by at most 1.8e-5 (vortex, second slab, every window), since GMRES aims at
  tolerance − margin and stops a step after native's, and the next starts differ; forced, at
  most 5.8e-7.
- Next bound of the 512² march: the GPU, 152 ms summed over the two lanes against 113 ms of
  wall, with 19 of its 53–59 device applications the acceptance residuals of formed classes.

## Acceptance without a device application (2026-12-04)

The device now tests the float32 residual each class ended on (`gmres_control.h`): the one
formed from its last Krylov basis (r = −Σ formed_i U_i, no operator application) when the
cycle met the target, else the operator's (after a restart, or a warm start that already met
it). A class with that r32 + `DEVICE_MARGIN` ≤ tolerance is accepted and reports the sum; no
class takes a further device application, so the 19 calls a solve the true residuals cost are
gone. `host_check=True` still checks every class in float64; `DEVICE_MARGIN` stays 1e-6.

What it guarantees: a class is accepted only when the residual it reports, r32 + 1e-6, is at
most the tolerance, and r32 is the residual of the δ returned. What it does not: r64 ≤
r32 + 1e-6 is measured, not rigorous; nothing bounds it outside the measured cases.

- Margin: |r32 − r64| per class, r32 as above, r64 the float64 check of the δ the patch
  returns (scratch diagnostic build: every class checked, both printed per class; the scripts
  were not kept, and the library reports only the worst class's residual, so no benchmark on it
  can reproduce the table). 5778 classes, 128² to 512²: the tests'
  medium (`_medium`, 23 classes, 12 mm) with Gaussian, vortex and speckled beams, cold, the
  4-slab march and its last slab solved again from its own solution (zero-cycle warm starts),
  and the benchmark's 6-slab march (19 classes, 12.8 mm) at every start (cold, previous,
  linear, quadratic). 5123 classes ended formed, 655 were zero-cycle warm starts, none ended
  on a restart's residual.

  | population | classes | max \|r32 − r64\| | median | margin / max |
  |---|---|---|---|---|
  | 1 W and 5 W, cold and march (the 2070 above) | 2070 | 1.38e-7 | 6.5e-9 | 7.3 |
  | 1 W and 5 W, all | 4536 | 1.42e-7 (bench, 256², 1 W) | 7.8e-9 | 7.0 |
  | zero-cycle warm starts, 1 W and 5 W | 448 | 1.16e-7 | – | 8.6 |
  | zero-cycle warm starts, 0.2 W | 207 | 6.19e-7 | – | 1.6 |
  | 0.2 W, all | 1242 | 6.26e-7 (vortex, 256², march) | 2.4e-8 | 1.6 |

  The error grows as the drive weakens (about 1/power), and the formed residual is as close
  to r64 as the true r32 of 0a0bb78 (max |formed − true r32| = 2.8e-8). At 0.2 W the margin
  is 1.6 times the largest error, for this rule and the previous one alike; "Weak-beam guard"
  below widens it with the drive's float32 rounding.
- Timed in one queue session on the M3 Max (16 threads, 19 classes × 5 populations, tolerance
  1e-5, lanes 2; load 5.0–12.4, the solves' own threads included):
  `bench_slab_march.py --window W --power P --tolerance 1e-5 --method native | metal
  --host-check | metal`, slabs 3–5 × 3 reruns, median of 9 (min–max), ms; "0a0bb78" is the
  default before this change, built from that commit in a second tree; "forced" is
  `host_check=True` on this patch; GPU is `gpu_ms` summed over the two lanes:

| window | power | start | native | metal forced | default 0a0bb78 | default, this patch | gain | calls 0a0bb78 / patch | GPU 0a0bb78 / patch | checked |
|---|---|---|---|---|---|---|---|---|---|---|
| 128² | 5 W | march | 17.1 | 17.1 | 17.2 (16.0–17.9) | 13.5 (12.5–14.4) | 21 % | 57–59 / 38–40 | 10.3 / 8.3 | 0 |
| 256² | 5 W | march | 64.4 | 47.2 | 30.2 (26.9–32.5) | 25.6 (23.4–26.9) | 15 % | 53–59 / 37–40 | 26.7 / 22.3 | 0 |
| 512² | 5 W | march | 271.4 | 196.7 | 115.0 (112.9–120.9) | 93.4 (86.8–95.7) | 19 % | 53–59 / 36–40 | 158.1 / 119.2 | 0 |
| 128² | 1 W | march | 16.7 | 16.0 | 16.1 (15.4–18.6) | 12.8 (12.3–16.0) | 21 % | 55–59 / 37–40 | 10.0 / 8.2 | 0 |
| 256² | 1 W | march | 67.5 | 46.9 | 30.3 (27.5–34.3) | 24.1 (23.0–27.6) | 20 % | 55–58 / 37–39 | 27.5 / 21.5 | 0 |
| 512² | 1 W | march | 269.0 | 194.3 | 107.8 (98.7–114.6) | 88.1 (84.3–92.2) | 18 % | 48–55 / 34–37 | 144.5 / 113.7 | 0 |
| 128² | 5 W | cold | 72.8 | 46.5 | 44.3 (39.4–48.8) | 41.3 (34.5–41.9) | 7 % | 168 / 149 | 32.6 / 30.7 | 0 |
| 256² | 5 W | cold | 364.4 | 101.0 | 86.0 (82.4–88.7) | 83.6 (79.6–84.2) | 3 % | 168 / 149 | 99.1 / 96.4 | 0 |
| 512² | 5 W | cold | 1396 | 351.9 | 313.0 (303.6–318.2) | 290.9 (285.3–302.2) | 7 % | 168 / 149 | 505.1 / 467.0 | 0 |
| 128² | 1 W | cold | 60.4 | 40.2 | 38.9 (34.8–39.3) | 34.9 (29.4–40.4) | 10 % | 149 / 130 | 27.9 / 26.7 | 0 |
| 256² | 1 W | cold | 291.0 | 89.2 | 74.0 (66.6–77.3) | 70.6 (67.1–72.5) | 5 % | 149 / 130 | 85.4 / 80.8 | 0 |
| 512² | 1 W | cold | 1186 | 312.6 | 272.1 (266.8–283.2) | 252.2 (246.0–262.3) | 7 % | 149 / 130 | 439.7 / 404.8 | 0 |

- No class was checked in float64 in any default solve here (checked = `Stats.host_checked`).
  The march drops 15–21 % and the cold slab 3–10 %; the march's calls fall to forced's
  (37–40 at 128², 36–40 at 512² 5 W), and at 512² the GPU sums 119 ms against 158 ms.
- χ error (max|χ − χ_native| / max|χ_native − χ(0)|, a scratch script, not kept: the bench's medium
  marched with native, then one slab cold and from the quadratic start) is the same for this
  patch, 0a0bb78 and forced, to the digits: cold 2.9e-7, 3.5e-7 and 4.2e-7 at 5 W (2.2e-7,
  3.0e-7, 3.7e-7 at 1 W), quadratic 2.1e-7, 2.6e-7 and 3.7e-7 (2.0e-7, 3.0e-7, 3.4e-7), 128²
  to 512². The cold χ and δ are bitwise those of 0a0bb78. From the quadratic start they
  differ by at most 1.5e-11 in χ (max|χ| 2.2e-3), as 0a0bb78 differs from itself between
  runs (three runs at 128² and 256², 5 W): the start is not bitwise reproducible.

## Weak-beam guard (2026-12-04)

Superseded by "Drive" below, which removes the cancellation and this guard.

The error |r32 − r64| of the rule above grows as the beam weakens: in the drive
d = m (S − S0) p_th the float32 sum keeps a rounding of about eps32 |S0| |p_th| per pixel while
d falls with the power. Per class, with n the window pixels on the mask,

  a = sqrt(n) ‖(|S0| |p_th|)‖ / ‖d‖ (entrywise absolute values; eps32 = 2⁻²⁴),

and the margin of a class is now max(1e-6, 0.5 eps32 a) (`native/metal/solve.cpp`
`device_margin`, `DRIVE_MARGIN_SCALE` = 0.5); a class with r32 + margin ≤ tolerance is accepted
and reports that sum, any other class takes the float64 check and its refinements as before
(no drive: checked). The GMRES target stays tolerance − 1e-6.

- Population: the diagnostic build of "Acceptance without a device application" (every class
  checked, r32, r64 and a printed per class; the scripts were not kept), 19206 classes: the
  tests' medium (23 classes, 12 mm) with the three beams, cold, 4-slab march and again, at
  128², 256² and 512² over 5, 1, 0.2, 0.05, 0.01, 0.001 and 1e-4 W, and at 32² (the tests'
  window) over 0.2 to 0.001 W; cold solves with restart 3 and 5 at 128² to 512², 5 to
  0.001 W; the benchmark's 6-slab march at every start, 128² to 512², 5 to 0.01 W. Every
  solve succeeded, down to 1e-4 W, where 978 of 1242 classes have r64 above the tolerance on
  their first check and are refined.
- The law holds: |r32 − r64| ≤ K eps32 a with K = 0.174 at most for a ≥ 3 (median 0.02 to
  0.09 per half-decade of a), flat from a = 3 to 3e5; below a ≈ 1 a floor of 1.6e-7 (3.4e-7 at 32²),
  which 1e-6 covers. Per power, all populations ("1e-6 alone": classes the rule above would
  accept with r64 > r32 + 1e-6 / with r64 above the tolerance; "checked": classes the guard
  sends to the float64 check; "margin / |r32 − r64|": its least ratio among all classes):

  | power | classes | max a | max \|r32 − r64\| | K, a ≥ 3 | 1e-6 alone | checked | margin / \|r32 − r64\| |
  |---|---|---|---|---|---|---|---|
  | 5 W | 2682 | 6.25 | 3.8e-8 | 0.167 | 0 / 0 | 0 | 26 |
  | 1 W | 2682 | 30.7 | 1.42e-7 | 0.173 | 0 / 0 | 0 | 7.0 |
  | 0.2 W | 3096 | 153 | 6.7e-7 | 0.155 | 0 / 0 | 116 | 4.5 |
  | 0.05 W | 3096 | 611 | 4.1e-6 | 0.146 | 376 / 0 | 1131 | 3.4 |
  | 0.02 W | 414 | 1520 | 1.07e-5 | 0.166 | 158 / 27 | 214 | 2.9 |
  | 0.01 W | 3096 | 3060 | 2.5e-5 | 0.166 | 1536 / 753 | 2079 | 3.0 |
  | 0.005 W | 414 | 6070 | 5.7e-5 | 0.169 | 248 / 180 | 292 | 2.9 |
  | 0.002 W | 414 | 1.5e4 | 1.4e-4 | 0.174 | 295 / 248 | 313 | 2.9 |
  | 0.001 W | 2070 | 3.0e4 | 2.8e-4 | 0.157 | 1513 / 1357 | 1633 | 3.2 |
  | 1e-4 W | 1242 | 3.0e5 | 1.7e-3 | 0.161 | 1046 / 978 | 1080 | 4.9 |
  | all | 19206 | 3.0e5 | 1.7e-3 | 0.174 | 5172 / 3543 | 6858 | 2.87 |

  No accepted class has r64 > r32 + margin. The 0.5 is 2.87 times the largest K; at most 0.546
  keeps the margin at 1e-6 up to a = 30.7, the largest at 1 W and 5 W, so the strong beams are
  as before.
- Classes that ended on a formed residual after one or more restarts (restart 3 and 5, cold;
  2472 of 2484, the other 12 ended within their first cycle; none ended on an operator
  residual): the same law, K ≤ 0.173 for a ≥ 3, 1.37e-7 at most at 1 W and 5 W, margin at
  least 3.9 times |r32 − r64|. They need no rule of their own.
- At the tests' 32² window and 0.01 W (Gaussian, cold), the rule above accepts all 23 classes,
  4 of them with r64 above the tolerance; the guard checks 13 (`tests/test_slab_metal.py`
  `test_weak_beam_classes_fall_back_to_the_float64_check`). That test fails with
  `DRIVE_MARGIN_SCALE` = 0 (no class checked), and `test_device_acceptance_bounds_every_class`
  (reported ≥ max r64 + 5e-7 with no class checked) fails with `DEVICE_MARGIN` = 0: both were
  rebuilt and run so.
- Timings, 74cda97 against the guard, same session (M3 Max, `bench_slab_march.py --window W
  --power P --tolerance 1e-5 --threads 16 --method metal`, slabs 3–5 × 3 reruns, median of 9,
  ms, load 5.8–11.3); calls and checked are equal in both, checked 0 everywhere:

  | window | power | march 74cda97 | march guard | cold 74cda97 | cold guard | calls march / cold |
  |---|---|---|---|---|---|---|
  | 128² | 5 W | 13.9 | 13.4 | 40.9 | 41.3 | 38–40 / 149 |
  | 256² | 5 W | 25.5 | 25.0 | 83.6 | 83.0 | 37–40 / 149 |
  | 512² | 5 W | 92.8 | 91.1 | 287.9 | 285.6 | 36–40 / 149 |
  | 128² | 1 W | 13.4 | 13.3 | 35.2 | 36.2 | 37–40 / 130 |
  | 256² | 1 W | 24.2 | 25.4 | 70.7 | 72.1 | 37–39 / 130 |
  | 512² | 1 W | 86.7 | 89.3 | 249.3 | 249.3 | 34–37 / 130 |

- χ against native on the tests' 4-slab marches of the three beams, re-measured on the guard:
  at 5 W the default differs by at most 1.83e-5 (vortex, second slab, every window), `host_check`
  by 5.79e-7 (speckled, 256²); at 1 W 3.8e-6 and 5.1e-7. No class was checked by default.

## Drive (2026-12-04)

The guard above fixed the symptom; the cause is the float32 drive kernel forming
((1 − t) S_i + t S_(i+1) − S0) p_th from float32 copies of S and S0. The device drive now
interpolates a table D_k = (S_k − S0) p_th of every class and intensity node, formed in float64
on the host at each solve and narrowed (`native/metal/solve.cpp` `drive_table`; V × nodes × g
floats per lane, 147 kB on the default table: 19 × 386 × 5): d = (1 − t) D_i + t D_(i+1), equal to
`slab_pixel.h` `drive` in exact arithmetic, with a float32 error relative to d itself. The CPU
and CUDA drives are untouched. The margin is DEVICE_MARGIN = 1e-6 again for every class with a
drive; a class of reference 0 (no drive, or a dwell time that underflows) is checked.

- Population: the same 19206 classes as the guard's (diagnostic build of this tree, every
  class checked). |r32 − r64| no longer depends on the power or on a: at 128² to 512² it is
  at most 1.02e-7 at every power (9.8 times below 1e-6); the largest anywhere is 6.5e-7 at
  32² (one class: Gaussian 0.05 W, march, a = 0.03, reproduced on a rerun), where the drive's
  own float32 error is 3.9e-8 of d, so it is not the cancellation; its cause is not
  identified (the other 32² powers give 5.7e-8 to 3.3e-7). Default solves of 6-slab marches
  of the three beams at 16², 24², 32², 48² and 64², 5 W to 1e-4 W (11970 classes, none
  checked), have a float64 residual of at most 9.07e-6, and cold Gaussian solves at 16² to
  96² at most 8.97e-6: no window size is known to accept a class above the tolerance, but
  nothing bounds the gap below 16² or in another medium. No class has r64 > r32 + 1e-6,
  and no class has r64 above the tolerance on its first check, down to 1e-4 W:

  | power | classes | max \|r32 − r64\| guard | drive (128²–512²) | r64 > r32 + 1e-6 guard / drive | r64 > tol guard / drive | 1e-6 / max \|r32 − r64\| |
  |---|---|---|---|---|---|---|
  | 5 W | 2682 | 3.8e-8 | 4.7e-8 (4.7e-8) | 0 / 0 | 0 / 0 | 21 |
  | 1 W | 2682 | 1.42e-7 | 5.5e-8 (5.5e-8) | 0 / 0 | 0 / 0 | 18 |
  | 0.2 W | 3096 | 6.7e-7 | 1.20e-7 (7.8e-8) | 0 / 0 | 0 / 0 | 8.3 |
  | 0.05 W | 3096 | 4.1e-6 | 6.5e-7 (7.2e-8) | 376 / 0 | 0 / 0 | 1.5 |
  | 0.02 W | 414 | 1.07e-5 | 3.3e-7 (32² only) | 158 / 0 | 27 / 0 | 3.1 |
  | 0.01 W | 3096 | 2.5e-5 | 1.52e-7 (1.02e-7) | 1536 / 0 | 753 / 0 | 6.6 |
  | 0.005 W | 414 | 5.7e-5 | 7.1e-8 (32² only) | 248 / 0 | 180 / 0 | 14 |
  | 0.002 W | 414 | 1.4e-4 | 5.7e-8 (32² only) | 295 / 0 | 248 / 0 | 18 |
  | 0.001 W | 2070 | 2.8e-4 | 1.03e-7 (1.00e-7) | 1513 / 0 | 1357 / 0 | 9.7 |
  | 1e-4 W | 1242 | 1.7e-3 | 1.02e-7 (1.02e-7) | 1046 / 0 | 978 / 0 | 9.8 |
  | all | 19206 | 1.7e-3 | 6.5e-7 (1.02e-7) | 5172 / 0 | 3543 / 0 | 1.5 |

  Restarted classes (restart 3 and 5): |r32 − r64| ≤ 6.6e-8.
- `tests/test_slab_metal.py` `test_weak_beam_classes_are_device_accepted` (32², 0.01 W,
  Gaussian, cold): no class checked, every r64 within the tolerance, the reported residual
  above them by at least 5e-7. Rebuilt with the float32 drive kernel and no guard, it fails
  (a float64 residual above the tolerance); 27a46d3's guard checks 13 classes there.
- Timings, 27a46d3 (guard) against the drive table, same session (M3 Max,
  `bench_slab_march.py --window W --power P --method metal`: tolerance 1e-5, 16 threads,
  default table; slabs 3–5 × 3 reruns interleaved, median of 9, ms, load 1.6–5.0):

  | window | power | march guard | march drive | cold guard | cold drive | calls march / cold, drive | checked guard / drive |
  |---|---|---|---|---|---|---|---|
  | 256² | 5 W | 25.1 | 25.1 | 83.8 | 83.8 | 38–39 / 149 | 0 / 0 |
  | 256² | 0.2 W | 25.4 | 25.4 | 65.7 | 67.2 | 37–39 / 120 | 0–1 / 0 |
  | 256² | 0.05 W | 35.4 | 24.9 | 68.0 | 63.7 | 37–38 / 116 | 6–10 / 0 |
  | 256² | 0.01 W | 69.1 | 24.2 | 94.0 | 64.9 | 37–38 / 115 | 13–15 / 0 |
  | 512² | 5 W | 92.4 | 91.1 | 286.1 | 286.9 | 36–40 / 149 | 0 / 0 |
  | 512² | 0.2 W | 94.4 | 88.9 | 231.1 | 230.7 | 36–38 / 120 | 0–1 / 0 |
  | 512² | 0.05 W | 134.1 | 89.4 | 248.1 | 221.5 | 35–38 / 116 | 6–9 / 0 |
  | 512² | 0.01 W | 255.8 | 88.9 | 346.7 | 220.7 | 37–38 / 115 | 13–15 / 0 |

  The guard's weak-beam march calls were 42–44 at 0.01 W (its refinements), the drive's 37–38.
  Fainter still (one run each, slabs 3–5, median of 3; guard at 27a46d3 under load 7–9, drive
  at this tree under load 1–5; native takes 72 ms at 256² and 281–292 ms at 512² at every power):

  | window | power | march guard | march drive | cold guard | cold drive | calls march guard / drive | checked guard / drive |
  |---|---|---|---|---|---|---|---|
  | 256² | 1 mW | 126.5 | 24.7 | 149 | 64 | 120 / 38 | 17 / 0 |
  | 256² | 0.1 mW | 172.0 | 25.8 | 190 | 64 | 196 / 38 | 18 / 0 |
  | 512² | 1 mW | 452.4 | 95.5 | 553 | 216 | 119 / 38 | 17 / 0 |
  | 512² | 0.1 mW | 616.4 | 92.9 | 687 | 213 | 195 / 38 | 18 / 0 |

- χ against native on the tests' 4-slab marches of the three beams, 128² to 512²: at 5 W the
  default differs by at most 1.84e-5 (vortex, second slab), `host_check` by 6.4e-7; at 0.01 W
  9.6e-7 and 4.1e-7 (the guard: 9.3e-7 and 5.9e-7, with 57 to 62 of 92 classes checked by
  default). No class was checked by default.

## Fine readout on the GPU (2026-12-04)

`metal.slab_fine_chi` (native/metal/fine.cpp, slab.metal fine_rows and fine_chi): float32 on the
device, node tables and chi_ref(0) in float64 on the host. 1024² fine map × 12.5 µm, gaussian
5 W, w = 2.23 mm, 150 °C, −2 GHz (`bench_slab_fine.py`), n_e = 115, M3 Max, commit cfced2b with
this mode, best of 7 to 9.

- Where the CPU readout goes (16 threads, load 4.6, by ablation): f = 2 (512² window) 25.0 ms,
  of which the x pass about 10.6, the y pass about 6.6, chi_pixel about 6 and the node lookup
  about 0.8; f = 4 (256²) 22.5 ms. At 1 thread 299 ms (f = 2). The warm metal call before:
  f = 4 108.6 ms (solve 85.4, readout 23.2), f = 2 314.7 ms (solve 290.7, readout 26.3).
- Readout alone, same float64 deviation (error = max |chi_gpu − chi_cpu| / max |chi_cpu − chi_zero|):

  | f | window | power | CPU 16 thr | GPU (16 host thr) | error | load |
  |---|---|---|---|---|---|---|
  | 4 | 256² | 5 W | 22.2 ms | 5.54 ms | 3.1e-7 | 3.9–4.4 |
  | 4 | 256² | 0.01 W | 21.5 ms | 5.42 ms | 3.0e-7 | 3.9–4.4 |
  | 2 | 512² | 5 W | 24.6 ms | 10.2 ms | 3.2e-7 | 3.9–4.4 |
  | 2 | 512² | 0.01 W | 25.7 ms | 10.1 ms | 2.9e-7 | 3.9–4.4 |
  | 4 | 256² | 5 W (bench, cold deviation) | 23.1 ms | 5.58 ms | 3.8e-7 | 9.7 |
  | 2 | 512² | 5 W (bench, cold deviation) | 24.9 ms | 10.3 ms | 3.0e-7 | 10.3 |

  With 8 host threads the GPU readout is unchanged (5.58 / 10.1 ms); the CPU's takes 37.5 / 40.9 ms.
- GPU split: f = 4 patch narrowing 1.2 ms, GPU 3.6 ms (4 bands of the 32 MB tile), widening
  0.2 ms; f = 2 patch 4.7 ms (about 78 GB/s, contiguous column runs), GPU 4.35 ms (8 bands),
  widening 0.2 ms; tables 0.04 ms, intensity narrowing 0.12 ms.
- Whole warm `chi_map(method="metal")`, best (median) of 9, two rounds interleaved, load 8.8–10.5:
  f = 4 86.0 (89.9) ms against 99.2 (105.8) ms with the CPU readout (the same tree, metal's readout routed to native.slab_fine_chi as at cfced2b); f = 2 301.6 (304.7) ms
  against 316.9 (320.0) ms.
- Larger map, commit c90e71a, one run of `bench_slab_fine.py --fine 2048 --pixel 12.5e-6 --method metal
  --threads 16 8` (best of its repeats, load 10.2–10.3): f = 4 CPU 77.5 ms (125 ms on 8 threads), GPU
  15.1 ms, error 3.8e-7, warm call 98.2 ms; f = 2 CPU 85.4 ms (142 ms), GPU 27.0 ms, error 3.0e-7, warm
  call 320 ms. The same run at 1024² (load 9.0–9.2): warm call 80.2 ms (f = 4) and 269 ms (f = 2), against
  97.7 and 287 ms at cfced2b (load 3.5); peak RSS of the whole benchmark 1.84 and 5.62 GB against 1.72
  and 5.42 GB.
- The tests' 25 cases (three beams, f = 1, 2, 4 and non-square factors, mask edge, 0.01 W):
  3.5e-7 at worst (vortex, (3, 1)).

## Float32 state and the start inside the solve (2026-12-04)

Above a tolerance of 1e-6 the state `"metal"` returns is float32 on the host, and the extrapolated
start is no longer a float64 array formed before the solve: each lane sums its class's start from
the history in float64 and rounds it into the device's float32 buffer while the other lane is on
the GPU (`ak_metal_slab_solve_from`, ABI 17).

Configuration: bbd85ed against bbd85ed plus this change, M3 Max (40-core GPU), 16 host threads, 2
lanes, tolerance 1e-5, default reduced table (19 classes × 5 populations), −2.5 GHz, 150 °C, span
12.8 mm, quadratic start. `bench_slab_march.py --method metal --window W --power P`.

| Window, power | | s + start_s | s | start_s | convert_ms | calls | checked |
|---|---|---|---|---|---|---|---|
| 256², 5 W | before | 29.46 ms | 25.40 | 4.09 | 6.11 | 38–39 | 0 |
| | after | 25.65 ms (−12.9 %) | 25.59 | 0.05 | 7.25 | 38–39 | 0 |
| | start inside, float64 state | 27.08 ms (−8.1 %) | 27.02 | 0.05 | 10.97 | 38–39 | 0 |
| 512², 5 W | before | 108.27 ms | 92.45 | 15.59 | 21.33 | 36–40 | 0 |
| | after | 95.10 ms (−12.2 %) | 95.01 | 0.09 | 26.13 | 36–40 | 0 |
| | start inside, float64 state | 99.69 ms (−7.9 %) | 99.62 | 0.08 | 43.15 | 36–40 | 0 |
| 256², 1 mW | before / after | 31.58 / 27.65 ms (−12.5 %) | | | | 38 | 0 |
| 512², 1 mW | before / after | 111.26 / 95.60 ms (−14.1 %) | | | | 38 | 0 |

- 5 W rows: medians of 21 slabs, 7 runs with before and after interleaved, load 2.7–3.5. 1 mW rows:
  3 slabs, one run, load 4.7–5.2.
- `convert_ms` rises because the start is now counted there; it overlaps the other lane's GPU
  work. The float32 state alone is worth about 4 %: its conversions were already hidden behind the
  GPU. The start pass was not.
- A second reading of the change alone, 9 slabs per window (3 runs), load 12–19 (Spotlight
  indexing, no other job in the queue): 12.8, 24.7 and 92.6 ms at 128², 256² and 512²; with
  `--host-check` 16.6, 46.9 and 191 ms. 128² has no reading before the change that counts the start.
- χ against `"native"` from the same state (cold, warm, fine at f = 4; 256² and 512²; 5 W and
  1 mW): 2.7e-7 to 5.4e-7 of max|χ − χ(0)| before and after; after against before at most 1.3e-15
  at 5 W and 1.2e-12 at 1 mW.
- Memory, closed form at 512² (19 × 5 × 810 693 elements): one deviation 616 → 308 MB, a state
  with its two history arrays 1.85 → 0.92 GB. Not measured as peak RSS.

## A lane's next class prepared while the GPU runs (2026-12-04)

A timeline of the warm solve at 60b6422 (every command buffer, round trip and host block of 6
quadratic solves per window; scratch tracer, not in the repo), M3 Max (40-core GPU), 16 threads, 2
lanes, tolerance 1e-5, 5 W, −2.5 GHz, 150 °C, `bench_slab_march.py --window W --method metal
--power 5`, load 11.9–15.5, medians, ms:

| | 128² | 256² | 512² |
|---|---|---|---|
| solve | 12.1 | 25.2 | 93.2 |
| serial setup: dwell time (1 GPU trip) | 0.32 | 1.02 | 1.57 |
| serial setup: prepare (lookup, inverses) | 0.29 | 0.41 | 0.64 |
| serial setup: drive tables (both lanes) | 0.23 | 0.26 | 0.25 |
| serial setup: references (float64, 16 threads) | 0.41 | 1.29 | 5.15 |
| lanes phase | 10.4 | 21.2 | 81.2 |
| GPU busy in it | 5.6 | 14.4 | 71.2 |
| GPU idle in it | 4.8 | 6.8 | 10.4 |
| of which no command buffer in flight | 0.29 | 0.99 | 2.4 |
| χ readout after the lanes (serial) | 0.29 | 0.94 | 4.31 |
| start forming per lane (sum) | 0.5 | 1.7–2.2 | 6.7–7.8 |
| round trips (3 per warm class) | 57–59 | 55–57 | 53–59 |

The GPU is idle 46 %, 32 % and 13 % of the lanes phase, almost always with a command buffer in
flight: a round trip costs 0.16–0.34 ms beyond its GPU time, most of it between the GPU's end and
the return of `waitUntilCompleted`. Off the GPU entirely: the serial setup and the readout, 13 to
16 % of the solve.

Change (native/metal/solve.cpp only, no ABI change): each lane has two start buffers; while class v
is on the device, the start and the float64 reference of the lane's next class are formed on their
own thread, and the lane takes them before that class. Each lane builds its own drive table, and
the serial references pass is gone. χ is bitwise that of 60b6422 (cold, warm and fine, 128² to
512²); device memory rises 2.5 % (80.65 → 82.68, 317.5 → 325.6, 1265 → 1297 MB).

Before (60b6422) and after, interleaved, 5 runs per tree and window, 15 quadratic solves each,
median of `s + start_s`, load 4.0–4.2, same operator calls solve by solve, no class checked in
float64:

| window | before ms | after ms | change |
|---|---|---|---|
| 128² | 13.26 | 11.79 | −11.1 % |
| 256² | 25.22 | 21.36 | −15.3 % |
| 512² | 95.34 | 88.77 | −6.9 % |

With every class checked in float64 (`--host-check`: the checker holds the thread pool, so the
prepared class spawns its own threads), interleaved, 9 solves per tree (36 at 128²), load 4.9–8.8:
16.51 → 16.57 ms (+0.4 %) at 128², 47.08 → 46.07 ms (−2.2 %) at 256², 195.4 → 193.8 ms (−0.8 %)
at 512²: no gain and no loss there.

A second reading on the repo tree (bf10c9a plus the change, medians of 9, load 5.9–7.0): 11.73,
21.47 and 88.97 ms; 16.13, 45.9 and 188.7 ms with `--host-check`.

Tried and dropped: one command queue per lane, −1.2 %, +0.5 % and −2.2 % (6 solves per window),
within noise, so the wake-up latency is not the shared queue's ordering.

Not measured: a timeline after the change; 1 mW; a float64 state. Left: the χ readout after the
lanes (0.3, 0.9 and 4.3 ms) and the 0.5 ms GPU wake-up of the dwell-time trip are still serial;
`stage_ms[4]` (setup) now sums work that overlaps the device, so it is no longer wall time.

## Round trips ended on a shared event (2026-12-04)

Timeline at b2038e3 (tracer build, 6 quadratic solves per window, medians, load 2.7–3.9; M3 Max,
16 threads, 2 lanes, tolerance 1e-5, 5 W, −2.5 GHz, 150 °C):

| ms | 128² | 256² | 512² |
|---|---|---|---|
| solve, wall | 10.55 | 21.24 | 88.42 |
| lanes phase | 9.61 | 18.90 | 81.64 |
| GPU busy in it | 5.66 | 13.91 | 73.82 |
| GPU idle in it | 3.97 (41 %) | 4.73 (25 %) | 7.29 (9 %) |
| of which no command buffer in flight | 0.41 | 0.83 | 2.15 |
| round trips | 57–59 | 55–57 | 53–59 |
| GPU time per trip | 0.11 | 0.37 | 2.21 |
| per trip, wake − commit − GPU time | 0.15–0.16 | 0.19–0.23 | 0.28–0.33 |
| of which GPU end → `waitUntilCompleted` returns (upper bound) | 0.11–0.12 | 0.14–0.16 | 0.24–0.26 |

At 128² a round trip's overhead exceeds its GPU time, and the idle GPU almost always has a command
buffer in flight: the idle is the host's wake-up after completion, not host work.

How the host learns that a command buffer is done (tracer build, interleaved, 9 quadratic solves
per variant and window, median `s + start_s` in ms, load 2.6–4.3):

| wait | 128² | 256² | 512² |
|---|---|---|---|
| `waitUntilCompleted` | 11.71 | 20.73 | 89.49 |
| spin on `status()` | 11.53 (−1.6 %) | 20.33 (−1.9 %) | 87.18 (−2.6 %) |
| completion handler, spin on an atomic | 11.83 (+1.0 %) | 20.32 (−2.0 %) | 87.49 (−2.2 %) |
| `encodeSignalEvent`, spin on `signaledValue` | 9.59 (−18.1 %) | 19.37 (−6.6 %) | 84.98 (−5.0 %) |

Only the shared event arrives sooner; the status and the completion handler come through the same
late path as `waitUntilCompleted`.

Change (native/metal/slab.h, slab.cpp, solve.cpp, no ABI change): each lane owns an
`MTLSharedEvent`; a round trip encodes a signal of the lane's next value after its work, commits,
and polls `signaledValue` with `std::this_thread::yield` until it shows, then an acquire fence. The
command buffers are kept and their GPU times read after the lanes. The event is per lane: with one
event for both, a lane saw the other's higher value and read its results early (71 operator calls
against 40 in one solve).

Apple documents that "Metal updates the event after the GPU finishes the buffer's prior commands"
([encodeSignalEvent](https://developer.apple.com/documentation/metal/mtlcommandbuffer/encodesignalevent(_:value:))).
It does not document that the CPU may read a shared buffer's results at that moment, before the
command buffer's status is Completed, nor polling `signaledValue` (the documented way is
`notify(_:atValue:block:)`): the change rests on that inference. Checked: χ bitwise that of b2038e3
(cold, warm and fine, 128² to 512²), same operator calls, round trips and checked classes solve by
solve; float32 error against float64 unchanged, 2.1–5.0 × 10⁻⁷.

Before (b2038e3) and after, interleaved, 5 runs per tree and window, 15 quadratic solves each,
median of `s + start_s`, load 3.0–4.5 (before the fence was added):

| window | before ms | after ms | change | device MB |
|---|---|---|---|---|
| 128² | 12.38 | 10.19 | −17.7 % | 82.68 both |
| 256² | 21.57 | 19.59 | −9.2 % | 325.6 both |
| 512² | 88.99 | 85.91 | −3.5 % | 1297 both |

With `--host-check`: 16.90 → 17.08 ms (+1.1 %) at 128², 45.64 → 45.32 ms (−0.7 %, 30 solves) at
256², 192.7 → 193.7 ms (+0.5 %) at 512²: no gain and no loss.

A second reading on the repo tree with the fence (cc16577 plus the change, medians of 9, load
2.8–7.3, not interleaved: against the reading of the section above): 10.38, 19.56 and 85.72 ms
(−11.5 %, −8.9 %, −3.7 %); 15.84, 45.35 and 193.4 ms with `--host-check` (−1.8 %, −1.2 %, +2.5 %).

Cost: the two lane threads poll instead of sleeping. CPU seconds (user + sys) of one whole
`bench_slab_march.py --method metal --power 5` process, one run each: 3.34 → 3.83 s at 128²
(+15 %), 10.97 → 14.96 s at 512² (+36 %), for 1.81 → 1.71 s and 4.47 → 4.41 s of wall time. A
solve also keeps its command buffers (one per round trip, 53–59 per quadratic solve) until its
lanes end.

Not measured: 1 mW; a float64 state; one lane; an x86_64 Mac (build not tried); the timeline after
the change itself. No test fails if the wait returns early: the bitwise comparison above is not in
the suite. The poll has no timeout of its own (it ends on the event or on the command buffer's
Error status, as `waitUntilCompleted` did, but now burns a core per lane meanwhile).

Left out: 3 lanes with the event wait, 7.85 ms against 9.44 at 128² (−16.9 %) and 18.29 against
19.24 at 256² (−5.0 %) on the tracer build, for +45 % device memory (124.6 against 86.0 MB) and an
ABI change; the start merged into the first step's command buffer (estimated −10 % at 128², not
built).

## More lanes by the grid, and the start merged with the first step (2026-12-04)

Two changes on b92e40c (ABI 19), same machine and operating point as above.

A, lanes: up to 4 (`AK_METAL_LANES`), and by default (`lanes = 0`) 4 up to a class vector length
g P of 506341, 3 up to 2026471, else 2. Sweep with A alone, explicit lanes, median `s + start_s`:

| window (g P) | 2 lanes | 3 lanes | 4 lanes |
|---|---|---|---|
| 128² (253065) | 10.28 ms | 8.10 (−21.1 %) | 7.61 (−25.9 %) |
| 256² (1013105) | 19.81 | 18.30 (−7.6 %) | 18.77 (−5.2 %) |
| 512² (4053465) | 85.24 | 83.86 (−1.6 %) | 84.11 (−1.3 %) |

With A and B: 14.29, 8.98, 7.65 and 7.49 ms for 1 to 4 lanes at 128²; 24.85, 19.60, 18.64 and 18.91
at 256²; 91.05 and 91.87 for 2 and 3 at 512². The default is the fastest of each; the bounds are
the geometric means of the measured lengths (our choice: nothing was measured between them). A lane
holds 40.3, 160.8 and 617 MB at 128², 256² and 512², so a third lane at 512² would cost 617 MB for
no measured gain. A lane's box and transform are made at its first solve.

B, merged start: a class's start and its first Arnoldi step run in one command buffer, the first
scale (sign / |U₀|) formed on the device by a compensated sum (`start_scale`): one round trip less
per class, 19 per solve (cold 188 → 169).

Before (b92e40c) and after, interleaved, 5 runs per tree and window, 15 quadratic solves each,
median of `s + start_s`, load 2.2–6.3 (each tree against its own base reading):

| change | 128² | 256² | 512² |
|---|---|---|---|
| A | 10.19 → 7.65 ms (−24.9 %) | 19.62 → 18.31 (−6.7 %) | 85.88 → 86.53 (+0.8 %, the same 2 lanes) |
| B | 10.15 → 8.76 (−13.7 %) | 19.41 → 18.86 (−2.8 %) | 84.75 → 82.75 (−2.4 %) |
| A + B | 10.07 → 7.46 (−25.9 %) | 20.70 → 19.48 (−5.9 %) | 91.39 → 89.75 (−1.8 %) |

A + B with `--host-check`: −1.6 %, +0.7 % (repeat of a +5.5 % reading taken at load 6.2–6.5) and
+0.4 %.

A second reading on the repo tree (b92e40c plus the change, interleaved with b92e40c, medians of 9,
load 3.2–11.0): 10.19 → 7.38 ms (−27.5 %), 19.83 → 18.34 (−7.5 %), 87.10 → 84.46 (−3.0 %); with
`--host-check` 16.24 → 16.05 (−1.2 %), 46.29 → 46.33 (+0.1 %), 194.4 → 198.2 (+2.0 %).

Device memory: 82.68 → 163.3 MB at 128² (4 lanes), 325.6 → 486.4 MB at 256² (3 lanes), 1297 MB
unchanged at 512². CPU seconds of one bench process (user + sys, load 6.5–7.3): 3.82 → 3.96 s at
128², 14.79 → 14.64 s at 512².

χ: A is bitwise that of b92e40c (cold, warm and fine, 128² and 256²). B is not, since the first
scale is rounded on the device: at most 1.3 × 10⁻⁷ (cold), 1.4 × 10⁻⁷ (warm) and 2.5 × 10⁻⁷ (fine)
of max |χ|, 128² to 512². Float32 error against `"native"`, max |χ_metal − χ_native| / max |χ_native
− χ₀|: 3.4, 3.9 and 4.5 × 10⁻⁷ cold at 128², 256² and 512² (2.9, 4.3 and 5.0 × 10⁻⁷ before), at most
4.0 × 10⁻⁷ warm and fine; no class checked in float64.

Operator calls: the same as b92e40c except in quadratic solves, at most 3 more. A class already
converged at its start now runs the merged step for nothing: a converged warm solve counts
2 × n_velocity operator calls where it counted n_velocity; that case was not timed.

Not measured: the device-acceptance margin study (`DEVICE_MARGIN`, max |r32 − r64| over 19206
classes) with B; lanes between the three grids; another machine; B alone with `--host-check`; a
timeline. `device_mb` counts the lanes of the last solve, not those an earlier, higher setting
left on the slab. Every step now binds its scale as a constant at a 4-byte offset in a buffer,
which works on the M3 Max; whether another GPU (an Intel Mac's) needs a coarser alignment there
was not checked.
