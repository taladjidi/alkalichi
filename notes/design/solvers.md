# Design: basis builder and the two OBE solvers (2026-12-01)

Status (2026-12-01): §3–5 and §7 (basis, Liouvillian, steady state, checks) are tier 1
of [reference_model.md](reference_model.md) §0 and are built first. §6 and P3 (trajectory
solver) are superseded by reference_model.md §3.

Status: draft for owner review. Inputs: owner decisions,
[physics survey](../research/physics.md), [library survey](../research/libraries.md),
NLSE draft `spec_A.md` (sign conventions §2.1, χ table §4.2), the Metal FFI spike
[spikes/metal_ffi/README.md](https://github.com/taladjidi/alkalichi/blob/0de94162b6895db6c36a3da7b6d0224c61eb278d/spikes/metal_ffi/README.md).

## 1. Interpretation
- **Asked:** the design of (a) the basis builder, (b) the steady-state OBE solver per
  velocity class, (c) the trajectory OBE solver, enough to cut into implementation tasks.
- **Constraints:** full Lindblad OBE, not rate equations; JAX reference implementation,
  forward-mode differentiable; native kernels later through JAX FFI, roofline-benchmarked;
  no numba; constants from Steck 2.3.4.
- **Out of scope:** the NLSE–alkalichi contract and χ table format (open item 3), the
  nonlocal ballistic kernel (built on top of the steady-state output later), buffer gas,
  native kernels themselves (only their interface is fixed here).

## 2. Decisions
Owner, 2026-12-01 (this session):
- **D-basis:** a basis is one isotope, a set of lines ⊆ {D1, D2}, and a resolution
  `"hyperfine"` or `"zeeman"`. One kernel for all.
- **D-two-fields:** the steady-state solver accepts several fields only if each drives a
  different line (one rotating frame exists). Two fields on one line are refused there and
  go to the trajectory solver. No Floquet.
- **D-doppler:** Doppler average on a velocity mesh (batched solves), not the exact
  eigendecomposition method; the exact method stays a test reference (rydiqule
  `solve_doppler_analytic`).

Proposed here (owner to confirm in review):
- **P1 real Hermitian parametrisation.** ρ as n² real unknowns (populations, Re/Im of
  i<j), so the solve is real and half the memory of complex vec(ρ). The trace is not
  imposed: with transit (Γt > 0) the Liouvillian minus Γt is non-singular, and the influx
  fixes the trace.
- **P2 the transit model is a field in the Liouvillian**, not a special case:
  loss −Γt ρ on every element, influx Γt ρ_th, ground relaxation −γ_g (ρ_gg − ρ_th,gg) on
  the ground block. Γt, γ_g = 0 gives the closed atom and the solver must then impose the
  trace (row replacement); both paths are tested.
- **P3 the trajectory estimator reproduces the 2022 Monte Carlo** (§6), so that its
  Δn magnitude can be compared with the paper directly (open item 4).

## 3. Basis builder
Input: `isotope ∈ {"Rb85", "Rb87"}`, `lines ⊆ {"D1", "D2"}`, `resolution`.

Level counts n (ground + excited per line), real unknowns n²:

| Isotope | Lines | hyperfine n | zeeman n | zeeman n² |
|---|---|---|---|---|
| Rb87 | D1 | 2 + 2 = 4 | 8 + 8 = 16 | 256 |
| Rb87 | D2 | 2 + 4 = 6 | 8 + 16 = 24 | 576 |
| Rb87 | D1+D2 | 8 | 32 | 1 024 |
| Rb85 | D1 | 4 | 12 + 12 = 24 | 576 |
| Rb85 | D1+D2 | 8 | 12 + 12 + 24 = 48 | 2 304 |

Output (a frozen dataclass, arrays only, no behaviour):
- `labels`: (manifold, F, m_F or None) per level; `ground`, `excited[line]` index arrays.
- `energy`: level energies relative to each manifold's centroid, rad/s (Steck hyperfine
  A, B constants).
- `dipole[line][q]`, q ∈ {−1, 0, +1}: n×n reduced-units matrices (multiples of
  ⟨J‖er‖J′⟩), Wigner 3j/6j in `zeeman`; in `hyperfine` a single effective matrix with
  |d_FF′|² = S_FF′ ⟨J‖er‖J′⟩²/3 (relative strengths S_FF′, Steck tables).
- `decay`: jump operators for spontaneous emission with branching from the same
  factors, rate Γ_line (Steck).
- `rho_thermal`: ground populations uniform over m_F (hyperfine: G_F = (2F+1)/Σ(2F+1)).

Checks: Σ_F S_FF′ = 1 and Σ_F′ S_FF′ = 1 per Steck; each excited level's branching sums
to 1; hyperfine and zeeman bases give the same weak-field χ for linear polarisation (sum
rule), to round-off.

## 4. Liouvillian assembly
Fields f = 1..m, each with line l_f, polarisation vector ε_f, intensity I_f (W/m²),
detuning Δ_f (rad/s, laser minus a fixed reference frequency per line, convention to
be fixed in the contract), wave vector k_f ẑ (sign allows counter-propagation).

- Rotating frame: each excited manifold of line l rotates at the frequency of the field
  on l. A line with no field is never populated, so the builder drops it.
- Doppler: for an atom with axial velocity v, Δ_f → Δ_f − k_f v. The Liouvillian is
  affine in v: L(v) = L₀ + v L₁. Assemble L₀ and L₁ once per (I, Δ) point; each velocity
  class is a scaled add.
- Terms: Hamiltonian (energies, Rabi couplings Ω_f = E_f ⟨d⟩·ε_f/ħ, E_f = √(2 I_f/(c ε₀))),
  spontaneous decay, self-broadening Γ_self = β_l N on the optical coherences of line l
  (Weller 2011), transit and γ_g (P2).
- Output χ_f(v) = (2N/(ε₀ E_f)) Σ_{(g,e) ∈ l_f} d_ge·ε_f* ρ_eg(v), then
  χ_f = Σ_v w_v χ_f(v) with Maxwell–Boltzmann weights.

## 5. Steady-state solver
Per point p = (I_f, Δ_f, T, Γt, γ_g, …) and velocity class v: solve L(v) x = −b,
b = Γt ρ_th (+ γ_g ρ_th,gg).

- **Velocity mesh.** Doppler width ku vs features of width ~Γ_power/k: ku/Γ ≈ 62 for Rb87
  D1 at 150 °C (u = √(2k_BT/m) = 284 m/s, k u/2π = 357 MHz, Γ/2π = 5.75 MHz, Steck). Mesh:
  Gauss–Hermite base plus refinement windows of width a few Γ_power/k around each field's
  resonant classes v = (Δ_f − ω_FF′)/k_f. Size chosen by a refinement study per basis (target
  |δχ|/|χ| < 1e-4), recorded as a constant with its measurement.
  Implemented instead: a uniform trapezoid mesh sized by a quadrature-error criterion, and
  near resonance a graded trapezoid checked on χ(I), [performance.md](performance.md) §2.
- **Batching.** One call solves a (points × velocities) batch of n²×n² real systems;
  shapes broadcast over all parameters (batched medium, origin handoff).
- **Reference (JAX):** `jnp.linalg.solve`, which already reuses the LU factorisation for
  its JVP through `custom_linear_solve`
  ([jax-v0.12.1 linalg.py#L3139-L3152](https://github.com/jax-ml/jax/blob/f89b64d60e936e8612f15d8d5dd0c0003d5007fb/jax/_src/lax/linalg.py#L3139-L3152)):
  implicit differentiation, dx = −L⁻¹(dL x + db), comes for free.
- **Native (later):** one FFI target per backend (Metal through the CPU-platform FFI as in
  the spike, CUDA, C++), with a `custom_jvp` that calls the same kernel for the tangent
  solve against the stored factorisation. Batch into few large calls (~340 µs fixed cost
  per Metal call, spike).
- **Precision.** Metal has no float64. Measured on the open-Λ model
  ([checks/open_lambda_steady_state.py](../research/checks/open_lambda_steady_state.py)
  Liouvillian, complex64 vs complex128 LU, Ω/Γ ∈ {1e-3 … 100}, Δ/Γ ∈ {0, −5, −100}):
  max relative error on ρ₃₂ ([checks/float32_open_lambda.py](../research/checks/float32_open_lambda.py)) 0.9e-7 to 1.5e-7 for Γt/Γ = 1e-2 … 1e-5, although cond(L) reaches
  2.5e7. To be re-measured on each real basis before float32 is allowed in a native kernel.
- **Cost (dense LU, 2/3 N³ flop, N = n²):** hyperfine 8 levels 1.7e5 flop per solve; zeeman
  16 levels 1.1e7, 32 levels 7.2e8, 48 levels 8.2e9. A 4096-intensity × 200-velocity table at
  16 levels is 9e12 flop; at 32 levels 6e14. Zeeman D1+D2 is a reference, not a table path,
  unless the symmetry reduction below pays.
- **Symmetry reduction (optimisation, measure first):** if all fields are linear and
  parallel (π about one axis) and ρ_th is diagonal, only elements with m_i = m_j are
  ever non-zero. The builder can then return the reduced index set and the solve shrinks
  accordingly. Not in the first version; listed so the basis output keeps the m labels it
  needs.

## 6. Trajectory solver
The reference where the steady state with a scalar Γt fails (non-exponential transit,
Sagle Fig. 6; the 2022 rate model missed Δn and the waist exponent).

- **Same Liouvillian, no transit term:** L(v, t) = L₀(I(r(t))) + v L₁ with Γt = 0; the
  atom's exit is explicit. γ_g stays.
- **Sampling (as the 2022 MC,
  [paper/do_V_span.jl#L236-L326](https://github.com/taladjidi/alkalichi/blob/2cacc114e20a2c7a02cf22e5c866b281c7226feb/paper/do_V_span.jl#L236-L326)):**
  per axial velocity class v_z, straight transverse chords between random points on the
  window boundary, transverse speed from the 2D Maxwell distribution, ρ(0) = ρ_th.
- **Estimator:** accumulate ρ_eg along each chord into the pixels it crosses, divide by the
  pixel counts, weight over v_z. Output χ_f(x, y) on the NLSE grid for a given intensity
  map, not a χ(I) table.
- **Integrator (reference):** stiff ODE (Γ/Γt ~ 1e2–1e4, 2022 used TRBDF2 at rtol 1e-8):
  diffrax `Kvaerno5` with a PID controller, vmapped over trajectories
  ([diffrax v0.7.2 kvaerno5.py#L89](https://github.com/patrick-kidger/diffrax/blob/1810a35a9c1c548e426af71d5fd269ebb33f40e4/diffrax/_solver/kvaerno5.py#L89)).
  Forward sensitivities through `diffrax.ForwardMode`
  ([_adjoint.py#L874](https://github.com/patrick-kidger/diffrax/blob/1810a35a9c1c548e426af71d5fd269ebb33f40e4/diffrax/_adjoint.py#L874)).
  diffrax is not yet in any environment here: add it with the package.
- **Native (later):** batched implicit integrator or Magnus/exponential stepping on the
  piecewise-smooth L(t); decided after the reference gives timings.

## 7. Closed-form checks (physical variables)
| # | Check | Solver | Tolerance |
|---|---|---|---|
| C1 | Two-level, closed, v = 0: χ ∝ (i − δ)/(1 + δ² + I/I_s) with Steck I_sat | steady | 1e-10 rel (float64) |
| C2 | Weak field, closed, Doppler: Voigt via `wofz`, and `elecsus4` | steady | mesh target 1e-4 |
| C3 | Open Λ, v = 0: Fontaine eqs. 1.49–1.53, χ(I_s)/χ(0) = 1/2 (survey §2) | steady | 1e-6 |
| C4 | Uniform field, exit times ~ Exp(Γt): time average of ρ along trajectories equals the steady state of L − Γt with influx Γt ρ_th, exactly (Γt ∫ e^{−Γt τ} e^{Lτ} ρ_th dτ = Γt (Γt − L)⁻¹ ρ_th) | trajectory vs steady | Monte Carlo σ |
| C5 | Hyperfine vs zeeman basis, weak linear field: same χ | basis | round-off |
| C6 | JVP of χ w.r.t. Δ, I, T, Γt vs central finite differences | both | 1e-6 rel (float64) |
| C7 | Same-line two-field input to the steady solver raises | steady | — |
| C8 | rydiqule (zeeman, thermal `repop`) spot points | steady | 1e-6 rel |

## 8. Module layout (package `alkalichi`)
- `constants.py`: Steck 2.3.4 data, Weller β, vapour pressure (Steck eq. 1). Each constant
  with unit and source.
- `basis.py`: §3.
- `liouvillian.py`: §4, returns (L₀, L₁, b) for a batch of points.
- `doppler.py`: velocity mesh and weights.
- `steady.py`: §5.
- `trajectory.py`: §6.

Tasks, in order (each through the architect → implementer pipeline): constants; basis
(+C5); liouvillian + steady (+C1–C3, C6–C8); doppler mesh refinement study; trajectory
(+C4); then the table build against the contract.

## 9. Risks
- **R1 table build time** at zeeman resolution (§5 cost). Mitigation: hyperfine tables,
  symmetry reduction, native kernels.
- **R2 float32** measured only on a 3-level model so far.
- **R3 hyperfine-only physics** drops Zeeman pumping (alignment); C5 only checks the weak
  field. Kardum 2026 matched data with it at one waist; Häupl 2025 used full Zeeman.
- **R4 scalar Γt** cannot be exact (non-exponential transit); the trajectory solver
  measures the error, and open item 4 decides whether the table path is good enough.
