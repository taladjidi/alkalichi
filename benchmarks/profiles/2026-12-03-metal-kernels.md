# Metal float32 kernels of the tier-2 slab solve (2026-12-03)

Can the plane slab solve (`ak_slab_solve`) run on the Mac GPU? Metal has no float64, so every
kernel was ported to float32 and timed in a stand-alone prototype, then checked against the
float64 library on real data. No library code changed. The CPU and CUDA numbers are the ones
already recorded, not re-measured.

## Configuration

- Machine: Mac M3 Max, 40-core GPU, 48 GB, macOS 27.2. Ceilings: 394 GB/s read and 12.10 TFLOP/s
  float32 FMA (`.agent/native/native_metal_specs.md`).
- Prototype: C++ with metal-cpp, plus VkFFT 1.3.4 (`VKFFT_BACKEND=5`) with NLSE's
  `vkfft_metal_autorelease.patch`, built as NLSE's `native/metal` builds it.
  - Shared-storage buffers.
  - Kernels are compiled at run time with fast math off.
  - One serial compute encoder per command buffer.
  - Each timing is GPU time (`GPUStartTime` to `GPUEndTime`) of one command buffer holding N
    encodings, divided by N. The median of 7 buffers is reported after a warm-up.
- Kernels: ports of `native/cuda/pixels.cu` and `sweeps.cu`, using the arithmetic of
  `native/cpu/slab_pixel.h`.
  - Box layout `[field][Bx][2 (By/2 + 1)]`, transformed in place by VkFFT `performR2C`.
  - The multiplier is pre-scaled by 1/(Bx By), as in `copy_multiplier`.
- Data: the working point of `bench_slab_march.py` (Gaussian with drifting power and waist), at
  tolerance 1e-5. The fourth slab is re-solved from its quadratic start with
  `native.slab_solve`. That slab's tables, state, χ and float64 operator stages are exported
  for class 9 of 19.
  - The numpy stages match `native.slab_apply` to ≤ 1.1e-15.
  - Solve sizes: 128² gives P = 50613 (box 288²), 256² gives P = 202621 (576²), 512² gives
    P = 810693 (1125²), with g = 5.
  - The slab took 35–38 operator calls.
- Load: every run went through the job queue, alone on the GPU. Machine load average was 1.2–8.3
  from other sessions' CPU jobs.

## Transport: VkFFT R2C, real multiplier, C2R (ms per application)

| Box | Fields | Forward | Multiply | Inverse | Total |
|---|---|---|---|---|---|
| 288² | 5 | 0.020 | 0.005 | 0.019 | 0.046 |
| 288² | 95 | 0.22 | 0.077 | 0.16 | 0.43 |
| 576² | 5 | 0.052 | 0.012 | 0.050 | 0.112 |
| 576² | 95 | 1.42 | 0.72 | 1.40 | 3.54 |
| 1125² | 5 | 0.27 | 0.058 | 0.20 | 0.475 |
| 1125² | 95 | 5.43 | 2.81 | 5.43 | 13.65 |

At 1125² with 95 fields the transport is bandwidth-bound:

- The forward transform moves 1.93 GB in 5.46 ms: two axis passes, each a read and a write, at
  352 GB/s (89 % of 394).
- The multiply runs at 343 GB/s (87 %).
- Five fields (25 MB) stay in the system-level cache and run above the DRAM ceiling.

The VkFFT setting `coalescedMemory` matters at the larger boxes:

- At 8 or 16 B, each axis is one upload.
- At 32 or 64 B, VkFFT splits one axis of the 1125² box (and of the 576² box at 64 B) into two
  uploads. That costs 43 % more at 95 fields.
- Every size compiled at every setting.

Padding the box does not help, because time follows the box's bytes. Times are for 5 and 95
fields:

| Box | 5 fields | 95 fields |
|---|---|---|
| 1125² | 0.475 ms | 13.65 ms |
| 1152² | 0.458 ms | 14.31 ms |
| 1200² | 0.505 ms | 15.5 ms |
| 1250² | 0.533 ms | 16.7 ms |
| 1280² | 0.566 ms | 17.7 ms |

## Operator stages (ms per application)

"1 class" is class 9 (5 fields); "19 classes" is all classes in one dispatch (95 fields).

| Window | Classes | Pump | Forward | Multiply | Inverse | Drain | Operator |
|---|---|---|---|---|---|---|---|
| 128² | 1 | 0.037 | 0.063 | 0.009 | 0.018 | 0.006 | 0.060 |
| 128² | 19 | 0.157 | 0.170 | 0.079 | 0.164 | 0.107 | 0.777 |
| 256² | 1 | 0.033 | 0.052 | 0.012 | 0.051 | 0.022 | 0.174 |
| 256² | 19 | 1.04 | 1.40 | 0.73 | 1.40 | 0.71 | 5.32 |
| 512² | 1 | 0.117 | 0.209 | 0.060 | 0.201 | 0.084 | 0.788 |
| 512² | 19 | 4.25 | 5.46 | 2.81 | 5.49 | 3.10 | 21.10 |

At 128² with one class the single stages are dispatch-bound: a stage timed alone can exceed the
whole operator, so the stages of that row do not sum to its operator time.

Roofline shares at 512² with 19 classes:

- Pump: moves 1.10 GB (y in, x and the box out) at 258 GB/s (66 %). It does 2.04 GFLOP (200
  flop per window pixel and 100 elsewhere, per class) at 0.48 TFLOP/s, 4 % of the FMA peak.
- Drain: at least 0.92 GB at 298 GB/s (76 %).
- Whole operator: 6.84 GB at 324 GB/s (82 %).

One class at a time (0.79 ms) beats 1/19 of the batch (1.11 ms), because its data stays in the
cache.

## Gram-Schmidt sweeps (512², ms; dots / update)

k is the number of basis vectors.

| n | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|
| g P = 4 053 465 | 0.041 / 0.056 | 0.069 / 0.075 | 0.165 / 0.165 | 0.350 / 0.336 |
| V g P = 77 015 835 | 1.55 / 2.56 | 2.40 / 3.40 | 4.28 / 5.16 | 8.46 / 9.22 |

At V g P and k = 4, both sweeps run at 91 % of the bandwidth.

How the dots are summed:

1. Each thread sums float32 FMAs over a grid stride (262 144 threads).
2. `simd_sum` adds within a SIMD group.
3. The 8 SIMD groups are summed in float32.
4. The host sums the 1024 group partials in float64.

The table below gives the error of each dot against the float64 dot of the same float32
vectors, relative to |u||w|.

| n | Terms per thread | Error relative to \|u\|\|w\| |
|---|---|---|
| g P = 810 693 × 5 | 15 | 1.8e-9 – 5.5e-9 |
| V g P | 294 | up to 9.2e-8 |

## Errors of the float32 kernels against float64

The data is the working point at 512², class 9. Each cell gives max |a − r| / max |r|, then
rms(a − r) / rms(r).

| Kernel | Error |
|---|---|
| y rounded to float32 (the floor) | 5.6e-8 / 2.5e-8 |
| pump x = M y | 4.1e-7 / 9.2e-8 |
| pump (γ + S) x | 3.8e-7 / 1.5e-7 |
| transport | 5.0e-7 / 2.5e-7 |
| operator A M y | 4.0e-7 / 1.5e-7 (3.2e-7 at 256², 2.4e-7 at 128²) |
| per-pixel LU solve (warm start) after M y | 5.1e-7 / 1.2e-7 |
| χ readout | 2.8e-7 / 7.7e-8 |
| state float64 → float32 → float64 | exact |

## Boundary costs (512²)

- Round trips:
  - Commit and wait of one dispatch: 176 µs median (153 µs minimum).
  - Within an Arnoldi step, splitting the operator, dots and update into three command buffers
    instead of one adds 0.26 ms per extra round trip.
  - `native/cuda/solve.cu` (`solve_class`, `arnoldi_cycle`, `update_solution`) waits on the host
    6 times for a class that takes one Arnoldi step, plus 2 per further step.
  - Slab 4 (35 calls) makes about 105 round trips.
- State, float64 to float32 and back (V g P values, on the GPU): 2.5 ms each way, 369 GB/s.
- Intensity in: 0.026 ms. χ out: 0.051 ms (one CPU thread each).
- Per-slab kernels for all classes:

  | Kernel | Metal float32 | Mac CPU, 16 threads |
  |---|---|---|
  | drive | 1.74 ms | |
  | M y | 2.17 ms | |
  | warm start | 5.45 ms | 47–54 ms |
  | χ | 0.45 ms | 3.9 ms |

## Comparison at 512² (ms per operator call of one class)

| Stage | Metal float32 | Mac CPU float64, 16 threads | RTX 3050 float64 |
|---|---|---|---|
| pump | 0.117 | | 1.35 |
| transport | 0.470 | | 13.7 |
| drain | 0.084 | | 0.55 |
| operator | 0.788 (1.11 from DRAM) | 5.7–6.1 | about 15.6 |
| right-hand side | 0.65 | 5.1–5.3 | |

Sources:

- RTX 3050: README "CUDA slab solve", stages of the 512² cold solve divided by about 198 calls.
- Mac CPU: library stage timers of the 512² march at tolerance 1e-5 (a sibling profile of the
  same day).

## Projection: one 512² march slab at tolerance 1e-5

The slab takes 35 operator calls: 19 initial residuals and 16 Arnoldi steps.

**B, everything on the GPU in float32**, class after class, with `solve.cu`'s split:

| Cost | Time |
|---|---|
| right-hand sides: 19 × 0.65 | 12.3 ms |
| warm start and M y | 7.6 ms |
| operator calls: 35 × 0.788 | 27.6 ms |
| sweeps | 5.8 ms |
| per slab (dwell, χ, lookup) | 1.0 ms |
| GPU subtotal | 54.3 ms |
| round trips: 105 × 0.20–0.26 ms | 21–27 ms |
| state conversion | 5.1 ms |
| **total** | **80–87 ms** |

With the DRAM-bound per-class costs instead, B takes 101–107 ms. Against the Mac CPU's
433–465 ms, B is 4.0–5.8× faster. B cannot certify 1e-5 by itself, because a float32 residual
has stalled at 1.4e-5. (Corrected the same night: that stall was TF32 on the RTX 3050 in JAX,
not float32; a float32 solve with one float64 check per class certifies 1e-5, see
[2026-12-03-mixed-precision.md](2026-12-03-mixed-precision.md).)

**A, B plus one float64 true residual per class on the CPU.** The CPU applies the native
operator to the float32 solution: 19 × 5.7–6.1 ms = 108–116 ms. The float32 right-hand side,
widened to float64, adds only 4e-7, far below the tolerance.

| Variant | Time | Speed-up over the Mac CPU |
|---|---|---|
| Serial | 188–223 ms | 1.9–2.5× |
| Overlapped: the CPU checks class v while the GPU solves v + 1 (CPU-bound) | about 125–130 ms | 3.3–3.7× |

Each class that fails the check costs one more GPU class and one more CPU residual.

## Decision

**GO**, under this threshold:

1. Every float32 kernel is within 1e-6 relative of float64, a tenth of the tolerance. It holds:
   the worst is 5.1e-7.
2. The certifying scheme A projects to at most half of the Mac CPU slab. It holds when the CPU
   residual overlaps the GPU solve. Serially, it holds only at the low end.

The GO is conditional on float32 GMRES with a float64 residual check needing at most a refinement
pass on a minority of classes.

A `method="metal"` would mirror CUDA's split:

- **Files:** `native/metal/slab.metal`, `slab.cpp` and `solve.cpp`.
- **ABI:** `include/alkalichi/metal.h` copies `cuda.h`'s ABI, with
  `AK_DEVICE` shared-storage memory.
- **Build:** a build switch `ALKALICHI_METAL`.
- **Shared code:**
  - The host GMRES control moves out of `solve.cu`, so CUDA and Metal use one copy.
  - Tables and node lookup stay on the CPU.
  - Scheme A uses the CPU context's `ak_slab_apply`.
- **VkFFT:** `coalescedMemory` 16, never 32 or 64 at 1125².
- **Auto-selection:** never, at first.

## Not measured

- A float32 GMRES solve: the projection composes kernel times.
- One-class timings repeat one class on cache-resident data. The DRAM-bound row bounds this.
- VkFFT's fused convolution: NLSE reports it fails off power-of-two y.
- 1024²: memory is from closed forms only, about 3.4 GiB cold and 6.9 GiB per march step in
  float32. This assumes a 2250² box and P ≈ 4 × 810 693.
