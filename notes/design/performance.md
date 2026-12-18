# Design: table build performance (2026-12-01)

Status: phases A and B implemented (phase B in c8d210b, the native LU behind the pole method);
phase C is a design: the GPU table build runs JAX. Machines, scripts and the
end-to-end table: [benchmarks/README.md](https://github.com/taladjidi/alkalichi/blob/main/benchmarks/README.md).
Workload: the owner's Rb87 D2 Zeeman table, a 106 × 106 real Liouvillian per
(intensity, velocity), 3073 intensities.

## 1. Result
`build_chi_table` at −2 GHz goes from 135.68 s to 1.017 s on the Mac (16 CPU devices,
133×), and from 63.11 s to 5.65 s on the RTX 3050 (11.2×). Almost all of the gain comes
from the velocity mesh (1061 → 21 nodes, §2; these times are at 21, the default is 23 with
the safety factor `DOPPLER_SAFETY`). Sharding gives 3.7× on the Mac (§4). Near
resonance (0 GHz, 1689 nodes, 1701 with the safety factor) the build takes 31.34 s on the Mac and 85.35 s on the GPU.

## 2. Velocity mesh from an accuracy criterion
The Doppler average is a trapezoid rule on x = v/u ∈ [−6, 6]. One Lorentzian
a / (c − k u x + i γ⊥) has centre x_r = c/(ku) and width y = γ⊥/(ku). Poisson summation
gives the trapezoid error with spacing h as the sum of the transform of
e^{−x²}/√π · (a/ku)/(x_r − x + i y) at 2πk/h, k ≠ 0. Two sources contribute:
- **Pole alias** (exact for one Lorentzian): (|a|/(ku√π)) · 2π e^{−x_r² + y²} e^{−2πy/h} / (1 − e^{−2πy/h}).
- **Gaussian alias**: (|a|/(ku√π)) · 2√π e^{−π²/h²} / max(|x_r|, |π/h − y|).

Truncating at |x| = 6 adds e^{−36}. `quadrature_error` sums both terms over the weak-field
lines g → e, with amplitudes 0.5 · prefactor · ρ_g · |μ_ge|². `velocity_points` returns the
smallest odd n whose error is at most the tolerance. The estimate is asymptotic, not a
bound: over odd n from 9 to 2999 at the four test centres, with the estimate above 1e-12,
actual/estimate spans 0.08 to 1.12, and 0.047 to 1.15 (1.1483 at n = 2425, |x_r| = 0.28)
over x_r from −6 to 6 every 0.01 at y = 0.0227. At the n that `velocity_points` returns it is 0.565
to 1.0001.

**Tolerance.** The phase error is δφ = (k/2) δχ L, so δχ = δφ λ/(π L). Giving the
quadrature DOPPLER_SHARE = 0.1 of the budget δφ = π/5000 over L = 0.2 m yields
7.80e-11 for D2, divided by DOPPLER_SAFETY below.

**Checks.**
- Against the Voigt closed form (`wofz`): n is 2051, 1891, 1417 and 19 at the four test
  centres, and every n meets 1e-10 while n − 2 does not meet 5e-11.
- Nonlinear, default n against n = 201 on the Zeeman basis (8 intensities, 1 to 1e6 W/m²).
  The table gives the max |δχ| as a fraction of the 7.80e-11 tolerance:

  | Detuning | Default n | max/tol at default | max/tol at default − 2 |
  |---|---|---|---|
  | −2 GHz | 21 | 0.131 | 1.20 (n = 19) |
  | −3.5 GHz | 19 | 0.008 | 0.859 (n = 17) |
  | −5 GHz | 17 | 0.672 | — |
  | −10 GHz | 17 | 0.381 | — |

  At −5 GHz the error is 5.2e-11 at 1 W/m² and 4.9e-11 at 6.4e5 W/m², so it falls with I.
  The weak field is the worst case, as the criterion assumes. `test_default_mesh_nonlinear`
  checks 1e4 and 6.4e5 W/m² at −2 and −5 GHz.
- **Safety factor (owner, 2026-12-01).** `quadrature_error` is an estimate, and
  actual/estimate reaches 1.15 (1.1483), so the tolerance is divided by DOPPLER_SAFETY = 1.15:
  6.78e-11 for D2. This moves −2 GHz from 21 to 23 nodes and 0 GHz from 1689 to 1701;
  −5 GHz stays at 17. The table above and the timings below were measured at 21 and 1689.
- Defaults: 23 at −2 GHz, 17 at −5 GHz (so the claim that 41 nodes suffice at −5 GHz holds),
  and 1701 at 0 GHz. The old default of 1061 fails near resonance, with an error of 8.8e-8
  at 0 GHz.
- **Graded default near resonance (owner, 2026-12-18).** Where it is smaller than the uniform
  mesh, the default is a trapezoid in t(x) = x + Σ_r asinh((x − x_r)/y) (`doppler.graded_mesh`),
  sized on the exact χ(0) (Voigt closed form) with a 1.25 node margin and then doubled while
  χ(I) from the pole table differs from the next doubling by more than the tolerance
  (`table._checked_mesh`): 127 classes at 0 and −0.25 GHz (uniform 1701, 1687), 99 at −1 GHz
  (1315), 465 at +6.8 GHz, uniform unchanged from −2 GHz outward. The weak field is NOT the
  worst case for a mesh built on the linear poles: at +6.8 GHz a feature of width y moves
  with intensity between them (error 259 tolerances at 117 nodes, I = 1.8e5 W/m²), which the
  doubling check catches. The uniform counts and timings above are unchanged for an explicit
  `n_velocity`. Two-beam tables keep the uniform default.
  Records: `NLSE_tangui_fix_specs/graded_mesh_2026-12-18/design_alk29.md`.

Power broadening only widens the lines, so the weak field is the narrowest case. This
argument assumes a single field: two-photon features are Doppler-free and do not appear
in v.

## 3. Layout, BLAS and padding
- **Solve.** On CPU the solve runs as LAPACK `dgetrf` followed by `dtrsm`. In the compiled
  HLO the batch is batch-major `f64[B,106,106]{1,2,0}`, each matrix column-major. The
  transpose is fused into the assembly, and there is no separate copy.
- **Padding.** Padding 106 → 108, 112 or 128 (identity block) never pays. Wall times in
  seconds, 21 velocities × 3073 intensities:

  | Machine | 106 | 108 | 112 | 128 |
  |---|---|---|---|---|
  | Mac, 1 device | 2.27 | 2.29 | 2.23 | 2.91 |
  | Mac, 16 devices | 0.280 | 0.289 | 0.307 | 0.465 |
  | box CPU, 8 devices | 2.45 | 2.46 | 2.73 | 3.77 |

  On the GPU, 112 is level with 106 and 128 is worse. LAPACK already blocks for its SIMD
  width; padding only adds flops. The SIMD layout belongs in a native kernel (§8).

## 4. Devices (shard_map)
`build_chi_table(devices=...)` shards the intensity axis with `jax.shard_map` over a
one-axis mesh, padding the intensities to a multiple of the device count by repeating the
last one. The library never changes JAX flags. On CPU the user opts in with
`jax.config.update("jax_num_cpu_devices", n)` before the first JAX computation. Solve-only
results on the Mac, f64, 21 velocities:

| Devices | 1 | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|
| Wall (s) | 2.254 | 0.656 | 0.399 | 0.302 | 0.277 |
| Peak RSS (MB) | 357 | 359 | 409 | 391 | 462 |

The results are identical to one device (difference 0.0). The box CPU runs at 2.45 s on
8 devices against 6.06 s on 1. The box GPU is a single device, so the code takes the same
path with a mesh of one.

## 5. Batching (lax.map batch_size)
On the GPU, f64 at 21 velocities, the solve takes 2.994 s unbatched, 1.163 s at batch 32,
1.127 s at 64 and 1.124 s at 96. The curve is flat over 672–2016 matrices per step, so
GPU_MATRICES_PER_STEP = 1344 and the default batch is round(1344 / n_velocity). On CPU,
batching hurts: on the Mac with 16 devices, batch 16 takes 0.410 s against 0.280 s
unbatched, and on the box with 8 devices, 4.92 s against 4.24 s end to end. The CPU
default is therefore unbatched.

## 6. Mixed precision
The "mixed" solver factors in f32 and runs REFINEMENT_STEPS = 2 f64 residual corrections,
inside `lax.custom_linear_solve`. Nested JVPs (slope, and the cubic through three
jacfwd) reuse the same factors, and match the two-level closed form to 1e-10.
- **Accuracy** (`precision.py`, Mac, 16 devices): the max relative error is 2.7e-14 with
  2 steps and 4.4e-10 with 1 step. The 1-step figure is a one-off, measured with
  REFINEMENT_STEPS edited to 1. The phase error is 6.0e-11 rad, against a target of
  6.3e-4.
- **Speed.** The GPU solve-only times are f64 1.127 s, mixed with 2 steps 0.816 s and with
  1 step 0.720 s (batch 64). End to end, mixed loses at 21 nodes (5.65 s against 5.27 s
  for f64) and wins at 1689 nodes (85.35 s against 101.24 s), so "mixed" is the GPU
  default. On CPU mixed is slower (Mac with 16 devices: 0.823 s against 0.280 s), so
  "float64" is the CPU default.

## 7. Dropped, with evidence
- **f32 underflow of chi_prefactor (fixed).** In f32, d² underflows: d ≈ 3.6e-29 C m gives
  d² ≈ 1e-57, below the smallest normal f32, 1.2e-38. The fix squares
  d / √(ε0 ħ) ≈ 1.1e-6 instead. The f32 result matches f64 to 1e-6 relative (test).
- **Stale-LU refinement.** The spectral radius of I − M_k⁻¹ M_{k+1} between adjacent
  intensities is 4e-6 to 2.2e-3, so reaching 1e-14 needs about 6 steps. One step costs
  about 5 µs against 35 µs for a fresh LU and solve, so the gain is at most about 15%, and
  the method serialises the intensities, which defeats sharding and batching.
- **Sparse solve in pure JAX.** A static RCM schedule with the batch innermost solves in
  13.9 µs per matrix (isolated, batch 1344) against 36 µs dense. In the full pipeline it
  takes 2.26 s against 2.27–2.42 s on 1 device and 0.389 s against 0.280 s on 16 devices,
  with 6–9 s of compilation against 2.5 s. Without pivoting, RCM loses accuracy (§8). It
  moves to the native kernels.

## 8. Native kernels (phases B, C)
- **Static pivoting is safe in natural order.** LU with no pivoting and no reordering
  has a max relative readout error of 1.1e-13 against partial-pivot LU. It
  needs 177,550 flops per solve against 794,011 for dense (4.5× fewer), and
  nnz(L+U) = 5546, which is 44 KB in f64 and 22 KB in f32. RCM cuts the flops to 58,981
  (13.5×) but its f64 error is 7.2e-12. COLAMD needs 99,511 flops with an error of
  2.5e-10. Equilibration changes nothing. With an f32 factor and f64 refinement, the max
  relative error is:

  | Order | 0 steps | 1 step | 2 steps | 3 steps |
  |---|---|---|---|---|
  | natural | 5.0e-5 | 1.8e-10 | 6.0e-13 | 5.5e-14 |
  | RCM | 1.1e-3 | 1.0e-6 | 2.0e-9 | 3.3e-12 |

  Both orders were measured over Δ ∈ {0, −2, −5} GHz and I from 1 to 1e6 W/m². The f64
  error floor is 5.5e-14.
- **Phase B, CPU SIMD via the JAX FFI.** The sparse pattern is fixed, so the elimination
  schedule is generated once in natural order with no pivoting. The kernel is SoA across
  matrices: one SIMD lane per matrix, with 4 (AVX2) or 2 (NEON, ×4 registers per op)
  matrices in flight. Each lane runs the same straight-line FMA schedule, so the code
  needs no gathers, and the packet of 5546 × 8 B × lanes stays in L2. For the tangent, a
  `custom_jvp` reuses the factors: dx = −M⁻¹(dM x + db). The build uses
  scikit-build-core, with clang-format and clang-tidy on the sources.
  - Baseline: 64.5k solves in 0.280 s on the Mac (16 devices) is ≈183 GFLOP/s
    dense-equivalent, 26% of the 694–709 GFLOP/s peak (`peak.c` as fixed on
    2026-12-03; the 557–773 quoted before was 12/11 too high and taken under load).
  - Projection: about 9× on the solve, from 4.5× fewer flops times 2× efficiency (50% of
    peak against 26%).
- **Phase C, CUDA sm_86.** One warp per matrix in f32, refined in f64 as in §6. The 22 KB
  f32 factor fits in shared memory (100 KB per SM on sm_86, so 4 warps per SM). The 32 lanes
  split each column update of the schedule. The kernel is compared against cuSOLVER
  `getrfBatched`.
  - Baseline: 17.5 µs per solve in f64 at batch 64, ≈45 GFLOP/s, 35% of the 130 GFLOP/s
    peak.
  - Projection: about 4.5× in f64 from the flop count, more for the f32 factor (f32 peak
    8195 GFLOP/s), down to the f64 refinement matvecs, about 2 × 2 × 5546 flops per solve.
  - Metal follows the phase C design in f32.
- **Gate.** Each kernel ships with a roofline benchmark in `benchmarks/`, and must match
  `steady_state` to ≤ 1e-13 on the table before it becomes a default.
