# Design: the reference ("gold standard") model (2026-12-01)

Status: draft for owner review. The model is a ladder of interchangeable medium models
under one propagator (§0); §3 onwards describes tier 3, the reference. Tier 1 is the
steady-state solver of [solvers.md](solvers.md) §3–5, built first. Physics grounding:
[audit-2026-12.md](../research/audit-2026-12.md).

## 0. Tier ladder and propagation (owner, 2026-12-01)
No global joint solve of OBE and propagation: light only goes forward and atoms are local
in z (ground-state memory ≈ 1–2 mm of z travel, field changes over cm), so the problem is
a z-march. Split-step stays, split as diffraction | medium; the medium substep uses the
full complex susceptibility, A ← A exp(i (k/2) χ dz), because index and absorption both
come from pumping and saturate with different laws (one I_sat for both, as in NLSE's
n2/alpha model, cannot represent it). The uniform Re χ(0) (~10³ rad) is subtracted
upstream; Im χ(0) stays.

| Tier | Medium model | Interface to NLSE | Captures |
|---|---|---|---|
| 0 | n2, alpha, I_sat fitted to tier 1 | existing saturable step | baseline |
| 1 | OBE steady state per velocity class, transit and ground relaxation as rates, Doppler mesh → χ_NL(I) table | tabulated χ(I), integrated per pixel inside the step (RK4 on I, φ) | pumping with true branching, Doppler, self-broadening, saturation, excited HFS |
| 2 | ground-population rate equation in (x, y) with transport (diffusion or ballistic kernel) and spin-exchange reset → χ(x, y) | `set_medium(χ)` from a callback, per slab | nonlocality: beam-size dependence, pumped atoms leaving the beam |
| 3 | DSMC test atoms, full OBE (§3) → χ(r) | `set_medium(χ)` from a callback, per slab | everything; validates 1–2 |

Ablations (§5) compare tiers as well as terms within a tier. NLSE side requested
2026-12-01 (NLSE session): log-I table with explicit χ(0), linear in I below I_min,
clamp above I_max with the maximum I reported; `set_medium` unified with V; NLSE only, CW.

## 1. Interpretation
- **Asked:** one slow model that includes as many physical effects as possible, so that
  ablations (switch one effect off, compare) show which effects matter for the lab
  observable. Fast models are then built from the effects that survive.
- **Not asked:** exact agreement with data; speed; the NLSE contract.
- **Owner inputs (2026-12-01):** isotopically pure ⁸⁷Rb, cell length 20 cm, single beam,
  w = 2.23 mm (1/e² intensity radius), 150 °C, Δ = −2 to −5 GHz from the ⁸⁷Rb F=2→F′=3 line (named reference `F2_F3p`, alkalichi.constants.DETUNING_REFERENCES), cell inner radius
  12.7 mm, power 0.5–5 W, observable = total phase through the cell by interferometry,
  accuracy π/50 rad. **B = 0 for now** (cell unshielded; field effects deferred).
  **Diffraction and self-defocusing are part of the model from the start.**

## 2. Regime numbers (Inferred, script `docs/research/checks/od_20cm.py`)
N = 1.009e20 m⁻³ (Steck 2.3.4 eq. 1, Alcock liquid form, 150 °C; an earlier version of
this table used the older Nesmeyanov form, 8.47e19). Weak-field, far-wing two-level
estimate on F=2 (5/8 of atoms), ⟨J‖er‖J′⟩ and Γ from Steck 2.3.4, Γ_self = β_D2 N from
Weller Table I (D2):

| Δ (GHz) | linear phase (rad) | OD, no Γ_self | OD, with Γ_self = 2π·10.4 MHz |
|---|---|---|---|
| 2 | 1853 | 5.6 | 15.3 |
| 3.5 | 1059 | 1.8 | 5.0 |
| 5 | 741 | 0.90 | 2.4 |

Consequences: (a) the beam is depleted along z, so the atoms' state depends on z and the
light must be propagated self-consistently; (b) self-broadening changes absorption by 2.7×
and is not optional; (c) the linear phase is ~10³ rad, so the nonlinear phase must be
extracted as Δφ(P) − Δφ(P → 0), as the interferometer does.
Rates at 150 °C, w = 2.23 mm (audit): transit ≈ 1.2–1.4e5 s⁻¹, spin exchange
≈ 0.7–0.9e5 s⁻¹, mean free path ≈ 4 mm.

Drive strength: peak I = 2P/(πw²) = 6.4–64 W/cm² for 0.5–5 W, i.e. s = I/I_sat ≈
1.8e3–1.8e4 (isotropic I_sat = 3.58 mW/cm², Steck), Ω = Γ√(s/2) ≈ 2π·(180–570) MHz.
At Δ = 2 GHz, Ω/Δ reaches 0.29 and the light shift Ω²/4Δ ≈ 40 MHz (Inferred): the
weak-excitation expansion behind rate equations is marginal at the top of the power
range, so ablation A3 is a real test, not a formality.

## 3. Model
**Paradigm:** direct-simulation Monte Carlo (DSMC) of test atoms, each carrying a density
matrix, coupled to a propagated CW field, iterated to self-consistency.

### 3.1 Atoms
- Basis: ⁸⁷Rb 5S₁/₂ + 5P₃/₂ with Zeeman sublevels, 8 + 16 = 24 levels, 576 real unknowns
  (Hermitian parametrisation). D1 excited states are dropped: with one D2 beam they are
  reached only through fine-structure-mixing collisions. Estimated at ≲1e-3 of decays
  (excited fraction ~Ω²/4Δ² ≈ 6e-3 at 2 GHz; mixing 8.6e-4 per decay at 150 °C from
  Rae & Krause 1965, notes/research/collisions.md): checked
  once as an ablation, then dropped (§5, A10). With trapping the share is not small: 0.27
  (Voigt) to 0.93 (Doppler core) of each trapped D2 excitation reaches 5P₁/₂
  (trapping.mixed_holstein_solve; docs/explanation/radiation-trapping.md, "What is left out").
- Internal evolution: full Lindblad OBE, no adiabatic elimination, in the frame rotating
  at the laser; terms:
  - Hamiltonian: hyperfine energies, Doppler shift −k v_z, Rabi coupling from the local
    field E(x, y, z) with the laser polarisation. No Zeeman term (B = 0, owner); the
    basis keeps m_F so that a B term can be added later without changing anything else.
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
- Domain: the full cell cross-section, radius 12.7 mm; in z, slabs with periodic z
  boundaries. Justified because atoms move ~mm in z per transit while the field changes
  over cm. Window collisions affect only atoms within ~ℓ ≈ 4 mm of the windows, ~4 % of a
  20 cm cell (Inferred): ablation A9.
- Symmetry: with B = 0, a round beam and transverse transport that is isotropic, χ
  depends on r only (Inferred: the atom's state is a function of the intensity history it
  saw, which is radial; the polarisation axis enters only through the internal state, the
  same for every atom). Estimators bin in r, which cuts Monte Carlo noise; checked once
  on a 2D (x, y) binning.

### 3.2 Light and the z-march
- Field: CW, single frequency, Gaussian at the entrance, linear polarisation.
- Propagation: paraxial split-step with diffraction on a 2D (x, y) grid,
  ∂E/∂z = (i/2k)∇⊥²E + i(k/2)χ(r, z)E, χ frozen over each slab. Self-defocusing is
  included from the first version (owner). The step is linear given χ, so it is a
  ~30-line JAX function in `propagation.py`: NLSE cannot be reused here because the
  owner's dependency rule forbids alkalichi importing NLSE, and NLSE is not JAX.
- **z-march instead of a global iteration:** light only propagates forward and the atoms
  are local in z (slabs), so slab j depends only on the field arriving at z_j. March:
  field at z_j → DSMC ensemble relaxes to steady state under it → χ_j(r) → propagate
  through slab j → z_{j+1}. As implemented (`reference.march`, 2026-12-02): the relaxing
  field is the one at the slab middle, reached from z_j with χ_{j−1} (for the first slab,
  with a starter relaxation under the entry field): second order in the slab length at one
  relaxation per slab; χ frozen at z_j is first order and misses the budget (−2.2 rad per
  20 cm with 1 mm slabs at 5 W, −2.5 GHz, against −0.012 rad).
  The ensemble is carried from slab to slab (warm start), so
  each slab needs only a short re-equilibration (a few transit times) rather than a cold
  start. Slab length from a controller: nonlinear phase per slab ≤ 0.1 rad (the NLSE
  default), and halving it must change the exit phase by < π/500.
- Radiation trapping by photon Monte Carlo (phase 2) is global in z and would add an
  outer iteration over the whole march; phase 1 (R_trap swept) does not.
- Noise: χ_j(r) is a Monte Carlo estimate fed into a nonlinear propagation, where noise
  can seed filamentation. Radial binning keeps χ round; its statistical error must keep
  the exit-phase error below π/500 (a tenth of the lab accuracy), which sets the
  number of test atoms. Measured by running independent seeds.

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
| V7 | Propagation, χ = 0 / uniform χ | Gaussian-beam closed form (waist, Gouy phase) / Beer–Lambert with the V5 χ |
| V7b | Propagation, prescribed local Kerr χ = χ₀ + χ₂I, thin-medium limit | φ_NL = (k/2) Re χ₂ I₀ L_eff, L_eff = (1 − e^{−αL})/α |
| V8 | Zeeman vs hyperfine basis, weak field | same χ |

## 5. Ablation plan
Base: everything on, B = 0, σ_vc = 1.0e-18 m² (the default since 2026-12-16; 2.5e-17 m² from 2026-12-04, σ_SE before), R_trap = 0, β_wall = 0.
Metric: Δφ_NL(P) on axis at Δ = −2, −3.5, −5 GHz, P = 0.5–5 W. An effect is kept if
switching it off moves Δφ_NL by more than π/50 rad (interferometer accuracy, owner)
anywhere in that range; the Monte Carlo error must stay below π/500.

| # | Ablation | Replaced by |
|---|---|---|
| A1 | Zeeman sublevels | hyperfine basis (6 levels) |
| A2 | (deferred: B = 0 in the base) | — |
| A3 | Adiabatic elimination of optical coherences | rate equations |
| A4 | Explicit transport | scalar Γt (0.96 u/w), steady state |
| A5 | Velocity-changing collisions | ballistic |
| A6 | Spin exchange | off |
| A7 | Self-broadening | off |
| A8 | Radiation trapping (R_trap sweep) | off |
| A9 | Window collisions | periodic z |
| A10 | D1 levels with fine-structure mixing | dropped |
| A11 | Diffraction | straight rays (expected to fail: kept only to quantify) |

## 6. Modules (package `alkalichi`)
`constants.py` (Steck, Weller, σ_SE, each with source), `basis.py`, `liouvillian.py`
(Hamiltonian, decay, self-broadening, Zeeman), `spin_exchange.py`, `transport.py`
(DSMC: free flight, collisions, walls), `propagation.py` (paraxial split-step),
`reference.py` (z-march, estimators), `ablation.py` (configs and the metric).
Task order: constants → basis (+V8) → liouvillian (+V4, V5) → transport (+V1, V2) →
atom–field coupling (+V3) → spin exchange (+V6) → propagation and z-march (+V7, V7b)
→ ablations.

## 7. Open inputs and risks
- **Owner inputs:** all given (2026-12-01).
- **Cost of the z-march:** slabs × re-equilibration. If the total nonlinear phase is tens
  of rad, that is hundreds of slabs; the warm start must keep each to a few transit times,
  to be measured on the first prototype.
- **Unverified physics:** σ_vc (no thermal measurement), Happer formula citation,
  fine-structure mixing cross section, trapping strength. All enter as swept parameters
  or cited before coding.
- **Cost:** if the 24-level reference is too slow for a full ablation sweep, run A1 first
  and do the rest in the hyperfine basis, keeping Zeeman spot checks.
