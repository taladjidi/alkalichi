# Handoff: Transit / alkali-vapour χ package

Origin: `NLSE_tangui_fix_specs/native_core/mbe/TRANSIT_HANDOFF.md` (owner
decisions, contract checklist, NLSE draft `spec_A.md`, `ref/`).

## State (2026-12-01)
- Survey done: [docs/research/libraries.md](docs/research/libraries.md),
  [docs/research/physics.md](docs/research/physics.md), check scripts in
  `docs/research/checks/`.
- **Blank-slate restart (owner, 2026-12-01):** old code, paper assets and spikes removed;
  archived at tags `paper-2022` and `archive-transit-2026-12` (pushed to the fork).
  Skeleton follows NLSE_tangui conventions: top-level `alkalichi/`, `tests/`, Sphinx +
  MyST `docs/`, uv (Python 3.13), ruff (NLSE config), ty 0.0.112, pre-commit,
  clang-format/clang-tidy (`.clang-format`, `.clang-tidy`) for native code, CI
  `.github/workflows/ci.yml`. Build backend hatchling until native/ lands (then
  scikit-build-core). License GPLv3 (owner).
- Collision/SE/trapping/wall inputs sourced: [docs/research/collisions.md](docs/research/collisions.md).
- Group theses (Baker-Rasooli 2025, Piekarski 2025, Abuzarli 2022) read: validation targets and model failures in [docs/research/theses.md](docs/research/theses.md). They use the Nesmeyanov density (16 % below Steck 2.3.4) and five different detuning references.
- No write access to Quantum-Optics-LKB/Transit: work goes to the fork
  `taladjidi/alkalichi`, PR back to the org later. The org rename needs an admin.

## Owner decisions (2026-12-01)
- Name: **alkalichi**.
- **Own kernel, full OBE**: batched steady-state density matrix (Zeeman Δm = 0 sector for tier 1, owner 2026-12-01;
  hyperfine basis is ablation A1), not rate equations, no runtime χ library.
  Constants from Steck 2.3.4. `elecsus4` and rydiqule as test-only references.
- **Solve the full ODE (OBE)**; alkalichi produces χ tables that it pushes to NLSE.
  Both solvers: OBE steady state per velocity class (transit as rate Γt) for
  fast tables, and time integration along atom trajectories (like the 2022
  Monte Carlo) as the reference and where the steady state fails.
- Level basis **configurable**: one isotope, lines ⊆ {D1, D2}, hyperfine or full
  m_F, one kernel for all (87Rb D1+D2: 8 hyperfine / 32 m_F levels; the earlier
  "8 levels, 87Rb D1" was wrong, D1 alone is 4).
- Steady state: fields must drive **distinct lines** (one rotating frame, no
  Floquet); same-line pairs go to the trajectory solver. Doppler by **velocity
  mesh**, exact eig+Faddeeva method kept as a test reference only.
- **No numba.** Reference implementation in numpy; when absolute performance is
  needed, write custom kernels starting from the published state of the art:
  CUDA / Metal on GPU, C++ on CPU, same approach as NLSE. Every kernel is
  benchmarked against the hardware roofline (fraction of peak FLOP/s and of
  peak memory bandwidth).
- Physics content from the survey still applies: inter-manifold pumping,
  transit loss + influx, ground relaxation γ_g (spin exchange + walls),
  Γt default = Sagle 0.958 u/w, user-settable. Defect beam = second field in the
  same OBE; nonlocal option via the Skupin ballistic kernel with γ_g.
- Our old codes use inconsistent Γt prefactors (paper 1.128 u/w,
  `bloch_time.py:560` 0.564 u/w).

- **Differentiable**: optimise over detunings, temperature etc. Plan: forward-mode
  sensitivities in our kernels (implicit differentiation of the steady state,
  forward sensitivity equations for trajectories), checked against finite
  differences. **Front end: JAX** (owner, 2026-12-01). Reference implementation
  in JAX (diffrax/lineax/optax available); native kernels plugged in via JAX FFI
  with custom AD rules (HiJAX or custom_jvp). Metal reached through a CPU-platform
  FFI target on unified memory: spike `spikes/metal_ffi/` (tag `archive-transit-2026-12`) shows zero copy and
  parity with torch MPS once MTLBuffer wrappers are reused; a safe reuse scheme
  (residency sets or own pool) is still to design. ~340 µs fixed latency per
  Metal call: batch into few large calls.

- **Goal reframed (owner, 2026-12-01):** not exact quantitative agreement; a model
  that unpacks hot-vapour "black magic" by switching physics terms on and off.
  Owner regime: 150 °C, w = 2.23 mm, 2–5 GHz. Owner distrusts the 2022 work: three-way
  audit in [docs/research/audit-2026-12.md](docs/research/audit-2026-12.md) found
  errors (branching 1/2, no self-broadening, no spin exchange/collisions, biased v_z,
  √2-wide beam, meaningless fit errors). solvers.md P3 withdrawn; solvers.md needs a
  rewrite around switchable physics terms.

- **Propagation (owner, 2026-12-01):** z-march, no global joint solve (light forward,
  atoms local in z). Split-step stays as diffraction | medium; the medium substep uses
  the full complex χ(I) (index and absorption saturate differently, so not
  V + alpha + n2/I_sat). Local tiers 0–1: tabulated χ_NL(I) inside NLSE's step,
  integrated per pixel. Nonlocal tiers 2–3 (rate-equation transport, DSMC): complex
  χ(x, y) set by an NLSE callback per slab. Uniform Re χ(0) subtracted upstream.
  Agreed with the NLSE session (nlse-tangui-bf) 2026-12-01: log-I table, explicit χ(0),
  clamp above I_max + report max I, set_medium unified with V, NLSE only, CW. Scheduled
  there after its current stack, docs pass and ddGPE. Owed: measured n_points for 1e-4.
  reference_model.md to be rewritten as this tier ladder (tier 1 first).

## Open items
1. Reference ("gold") model spec drafted: [docs/design/reference_model.md](docs/design/reference_model.md)
   (owner, 2026-12-01: Rb87, 20 cm cell, single beam w = 2.23 mm, unshielded,
   observable = total phase by interferometry, accuracy π/50; cell radius 12.7 mm;
   0.5–5 W; B = 0 for now; diffraction/self-defocusing mandatory). DSMC test atoms
   with full 24-level D2 OBE + spin exchange + collisions + walls +
   self-broadening, z-march with paraxial split-step (own JAX, NLSE not importable),
   then ablations A1–A11. Still unverified: Happer SE equation number (form verified), σ_vc (no measurement).
   **Tier 1 implemented (2026-12-01):** alkalichi/{constants,rates,basis,liouvillian,
   steady,doppler,susceptibility,table}.py, 179 tests. Production basis is the Zeeman
   Δm = 0 sector (106 unknowns). Production table (1061 velocities × 3073 I, 512/decade)
   takes 136.5 s on the M3 Max CPU (perf study running: traces, memory, roofline, f32
   error, CUDA box, Metal). Validation: closed forms at far detuning / low I;
   `intensity_slope` (dχ/dI at I = 0) matches an independent m-resolved perturbative
   closed form to 1.2e-6. Physics finding: the Rb87 Kerr is 3–15× below the open-Λ
   form and follows a double Λ; in the far tail the ratio to the isotropic double Λ is
   ½[1+f+(1−f)/a] = 0.885 (self-broadening, f = 127/200). That conflicts with [A]'s
   3-level n2 being ~2× below data, so the full model may sit ~5× below data: first
   puzzle to explain.
   Review minors left open:
   - Doppler mesh weights exceed 1 for γ⊥/(ku) ≳ 3 (unreachable in the regime).
   - `to_real` Hermiticity tolerance is too loose (1e-9·max|r|).
   - Spin exchange assumes ⟨S⟩ = 0 (π light, B = 0) without saying so.
   - `interpolate_chi` rebuilds its nodes on every call and accepts I < 0.
   - The driven line is fixed by the reference.
   - The `chi_prefactor` units are wrong in its docstring.
   - The far-detuning test band (0.75, 1) is loose.
   - The ground-coherence path is untested beyond the 1e-5 tolerance.
   - The dipole test compares |d| only.
   Open: the detuning reference of the 2022 n2_paper data (local data indexed in
   docs/research/datasets.md); whether to add F2_F1p/F2_F2p references.
   Owner: T6 (Zeeman Δm = 0 sector +
   Happer SE) approved; detuning taken relative to an explicit named reference
   (default F=2→F′=3; thesis uses three different references: ⁸⁵Rb crossover
   chap3/atoms.tex:750, "line barycenter" appendices.tex:69). Density: Steck 2.3.4
   eq. 1 is the Alcock form, N(150 °C) = 1.009e20 (our docs had the older
   Nesmeyanov 8.47e19; fixed). Table 512 points/decade (measured, π/5000 target). solvers.md steady state =
   later fast tier.
2. Org admin: grant access / rename the org repo.
3. Write the NLSE–Transit contract (checklist in the origin handoff).
4. Open physics question: can a rate model reach the Δn magnitude that the 2022
   Monte Carlo matched? Compare against `n2_MC.py` (tag `paper-2022`).
