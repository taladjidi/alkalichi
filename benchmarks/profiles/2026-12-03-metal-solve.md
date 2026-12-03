# Metal slab solve (2026-12-03)

`chi_map(..., method="metal")` on the plane grid: float32 restarted GMRES on the Mac GPU (the
certified scheme of `2026-12-03-mixed-precision.md`), the chunk dots combined and the Givens
rotations applied on the host in float64, then one float64 residual per velocity class on the
CPU, overlapped with the GPU's next classes, and at most 3 refinements per class. Timed against
`method="native"` on the same Mac.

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
