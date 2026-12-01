# Design: the reference ("gold standard") model (2026-12-01)

Status: draft for owner review. Supersedes the trajectory part of
[solvers.md](solvers.md); the steady-state solver there becomes a fast tier, built only
after the ablations below say which physics it needs. Physics grounding:
[audit-2026-12.md](../research/audit-2026-12.md).

## 1. Interpretation
- **Asked:** one slow model that includes as many physical effects as possible, so that
  ablations (switch one effect off, compare) show which effects matter for the lab
  observable. Fast models are then built from the effects that survive.
- **Not asked:** exact agreement with data; speed; the NLSE contract.
- **Owner inputs (2026-12-01):** isotopically pure ⁸⁷Rb, cell length 20 cm, single beam,
  w = 2.23 mm (1/e² intensity radius), 150 °C, Δ = 2–5 GHz red of D2, unshielded cell
  (uncontrolled lab field), observable = total phase through the cell, by interferometry.

## 2. Regime numbers (Inferred, script `docs/research/checks/od_20cm.py`)
N = 8.47e19 m⁻³ (Steck eq. 1, 150 °C). Weak-field, far-wing two-level estimate on F=2
(5/8 of atoms), ⟨J‖er‖J′⟩ and Γ from Steck 2.3.4, Γ_self from Weller Table I (D2):

| Δ (GHz) | linear phase (rad) | OD, no Γ_self | OD, with Γ_self = 2π·8.7 MHz |
|---|---|---|---|
| 2 | 1555 | 4.7 | 11.5 |
| 3.5 | 889 | 1.5 | 3.8 |
| 5 | 622 | 0.75 | 1.8 |

Consequences: (a) the beam is depleted along z, so the atoms' state depends on z and the
light must be propagated self-consistently; (b) self-broadening changes absorption by 2.4×
and is not optional; (c) the linear phase is ~10³ rad, so the nonlinear phase must be
extracted as Δφ(P) − Δφ(P → 0), as the interferometer does.
Rates at 150 °C, w = 2.23 mm (audit): transit ≈ 1.2–1.4e5 s⁻¹, spin exchange
≈ 0.7–0.9e5 s⁻¹, mean free path ≈ 4 mm; Larmor rate at 0.5 G ≈ 2e6 s⁻¹ (0.70 MHz/G, Steck).

## 3. Model
**Paradigm:** direct-simulation Monte Carlo (DSMC) of test atoms, each carrying a density
matrix, coupled to a propagated CW field, iterated to self-consistency.

### 3.1 Atoms
- Basis: ⁸⁷Rb 5S₁/₂ + 5P₃/₂ with Zeeman sublevels, 8 + 16 = 24 levels, 576 real unknowns
  (Hermitian parametrisation). D1 excited states are dropped: with one D2 beam they are
  reached only through fine-structure-mixing collisions. Estimated at ≲1e-3 of decays
  (excited fraction ~Ω²/4Δ² ≈ 6e-3 at 2 GHz; mixing cross section Unverified): checked
  once as an ablation, then dropped (§5, A10).
- Internal evolution: full Lindblad OBE, no adiabatic elimination, in the frame rotating
  at the laser; terms:
  - Hamiltonian: hyperfine energies, Doppler shift −k v_z, Rabi coupling from the local
    field E(x, y, z) with the laser polarisation, Zeeman term μ_B g_F B·F for a static B
    of given magnitude and direction.
  - Spontaneous decay with Steck branching (fixes audit finding #1).
  - Self-broadening: dephasing β_D2 N on optical coherences (Weller 2011, D2).
  - Spin exchange: Happer's mean-field form, ground block,
    dρ/dt = R_SE [φ(1 + 4⟨S⟩·S) − ρ], φ = ρ/4 + S·ρ·S, ⟨S⟩ the local ensemble electron
    spin, R_SE = N σ_SE v_rel. **Formula from memory: the physics task must locate it in
    Walker & Happer 1997 or Happer 1972 and cite the equation before coding.**
  - Radiation trapping, phase 1: an incoherent isotropic repump at rate R_trap (swept),
    driving each atom with a broadband resonant field (Matsko et al. model it this way).
- Transport:
  - 3D positions and velocities; Maxwell–Boltzmann initial state and wall re-emission
    (fixes audit finding #4: no conditional v_z draws).
  - Velocity-changing collisions: Poisson events at rate N σ_vc v_rel, hard-sphere
    re-draw of the relative velocity. σ_vc has no thermal measurement: swept.
  - Walls: atom re-emitted thermal (cosine law), internal state reset to ρ_th; wall
    memory fraction β_wall swept (default 0, uncoated glass, Walker & Happer §IV).
- Domain: the full cell cross-section (cell radius R_cell needed, owner input); in z, a
  set of slabs with periodic z boundaries, one per propagation segment. Justified because
  atoms move ~mm in z per transit while the field changes over cm. Window collisions affect
  only atoms within ~ℓ ≈ 4 mm of the windows, ~4 % of a 20 cm cell (Inferred): ablation A9.

### 3.2 Light
- Field: CW, single frequency, Gaussian at the entrance, linear polarisation.
- Propagation, version 1: no diffraction (Rayleigh range πw²/λ = 20 m ≫ 20 cm):
  dE/dz = i(k/2) χ(x, y, z) E along straight rays, giving absorption and phase.
  Version 2 (if ablation A11 says self-defocusing matters): split-step paraxial
  propagation through NLSE, called from the orchestration layer, not from the atom code.
- Self-consistency: field → run atoms in every slab → χ(x, y, z) → propagate → repeat
  until the total phase changes by < 1e-3 rad between iterations.

### 3.3 Estimators
- χ in each (r, z) or (x, y, z) bin = time average, over all test-atom time spent in the
  bin, of (2N/ε₀E) Σ d·ρ_eg, after the ensemble is stationary (burn-in criterion: the
  ground-population imbalance in the beam drifts by < its standard error).
- Observable: Δφ_NL(P) = φ(P) − φ(P → 0) on axis, and the transverse phase map
  φ(x, y) at the exit; transmission as a by-product. Statistical error bars from
  independent batches.

### 3.4 Numerics
- Integrator: stiff (Δ ~ 2π·5 GHz in the frame, trajectories ~10 µs). Reference:
  diffrax `Kvaerno5` (implicit ESDIRK), steps limited by field change and collision
  events. Candidate: exponential (Magnus) stepping. Chosen by a benchmark on the 24-level
  basis, both checked against each other.
- Collisions and wall hits split the integration (event-driven).
- Cost scale (Inferred): one 576×576 LU ≈ 1.3e8 flop; ~1e5 atoms × ~1e2 steps × a few
  LUs per step per slab ≈ 1e15–1e16 flop per iteration. Hours on one GPU: acceptable for
  the reference, and the reason the hyperfine-only basis (36 unknowns) is ablation A1.
- Precision: float64 for the reference (correctness first); float32 only after a
  comparison on this basis.

## 4. Verification (each switch has a limit with a known answer)
| # | Configuration | Expected |
|---|---|---|
| V1 | No light | ensemble stays thermal: Maxwellian, ρ_th, uniform density |
| V2 | No light, walls only | wall flux and dwell-time distribution vs kinetic theory; Sagle 1996 Fig. 6 shape |
| V3 | Uniform field, exponential exit times, no collisions | steady state of L − Γt (identity in solvers.md C4) |
| V4 | v = 0, two-level limit | χ ∝ (i − δ)/(1 + δ² + I/I_s) |
| V5 | Weak field, Doppler | Voigt / `elecsus4` |
| V6 | Spin exchange only, ground state | trace and nuclear polarisation conserved; relaxation rate R_SE on hyperfine imbalance |
| V7 | Weak field, propagation only | Beer–Lambert with the V5 χ |
| V8 | Zeeman vs hyperfine basis, weak field | same χ |

## 5. Ablation plan
Base: everything on, B = 0.5 G (direction swept), σ_vc = σ_SE, R_trap = 0, β_wall = 0.
Metric: Δφ_NL(P) on axis at Δ = −2, −3.5, −5 GHz over the lab power range (owner to
give). An effect is kept if switching it off moves Δφ_NL by more than the
experimental uncertainty (owner to give) anywhere in that range.

| # | Ablation | Replaced by |
|---|---|---|
| A1 | Zeeman sublevels | hyperfine basis (6 levels) |
| A2 | B field | B = 0 |
| A3 | Adiabatic elimination of optical coherences | rate equations |
| A4 | Explicit transport | scalar Γt (0.96 u/w), steady state |
| A5 | Velocity-changing collisions | ballistic |
| A6 | Spin exchange | off |
| A7 | Self-broadening | off |
| A8 | Radiation trapping (R_trap sweep) | off |
| A9 | Window collisions | periodic z |
| A10 | D1 levels with fine-structure mixing | dropped |
| A11 | Diffraction (version 2 propagation) | rays |

## 6. Modules (package `alkalichi`)
`constants.py` (Steck, Weller, σ_SE, each with source), `basis.py`, `liouvillian.py`
(Hamiltonian, decay, self-broadening, Zeeman), `spin_exchange.py`, `transport.py`
(DSMC: free flight, collisions, walls), `propagation.py` (ray version), `reference.py`
(slabs, self-consistency loop, estimators), `ablation.py` (configs and the metric).
Task order: constants → basis (+V8) → liouvillian (+V4, V5) → transport (+V1, V2) →
atom–field coupling (+V3) → spin exchange (+V6) → propagation and self-consistency (+V7)
→ ablations.

## 7. Open inputs and risks
- **Owner inputs needed:** cell radius; lab power range; interferometer phase
  uncertainty.
- **Unverified physics:** σ_vc (no thermal measurement), Happer formula citation,
  fine-structure mixing cross section, trapping strength. All enter as swept parameters
  or cited before coding.
- **Cost:** if the 24-level reference is too slow for a full ablation sweep, run A1 first
  and do the rest in the hyperfine basis, keeping Zeeman spot checks.
