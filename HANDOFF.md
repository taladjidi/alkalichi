# Handoff: Transit / alkali-vapour χ package

Origin: `NLSE_tangui_fix_specs/native_core/mbe/TRANSIT_HANDOFF.md` (owner
decisions, contract checklist, NLSE draft `spec_A.md`, `ref/`).

## State (2026-12-01)
- Survey done: [docs/research/libraries.md](docs/research/libraries.md),
  [docs/research/physics.md](docs/research/physics.md), check scripts in
  `docs/research/checks/`.
- Remaining paper work committed, tagged `paper-2022` (2aeaff9); old scripts
  moved to `paper/` (run from there).
- No write access to Quantum-Optics-LKB/Transit: work goes to the fork
  `taladjidi/alkalichi`, PR back to the org later. The org rename needs an admin.

## Owner decisions (2026-12-01)
- Name: **alkalichi**.
- **Own kernel, full OBE**: batched steady-state density matrix (hyperfine;
  Zeeman level still to decide), not rate equations, no runtime χ library.
  Constants from Steck 2.3.4. `elecsus4` and rydiqule as test-only references.
- **Solve the full ODE (OBE)**; alkalichi produces χ tables that it pushes to NLSE.
  Both solvers: OBE steady state per velocity class (transit as rate Γt) for
  fast tables, and time integration along atom trajectories (like the 2022
  Monte Carlo) as the reference and where the steady state fails.
- Level basis **configurable**: hyperfine only (8 levels, 87Rb D1) or full m_F
  (16 levels 87Rb D1, 24 for 85Rb), one kernel for both.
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
  FFI target on unified memory: spike `spikes/metal_ffi/` shows zero copy and
  parity with torch MPS once MTLBuffer wrappers are reused; a safe reuse scheme
  (residency sets or own pool) is still to design. ~340 µs fixed latency per
  Metal call: batch into few large calls.

## Open items
1. Design spec for the two solvers and the basis builder; table build time is
   the risk (rydiqule steady state: ~16 ms/point on CPU).
2. Org admin: grant access / rename the org repo.
3. Write the NLSE–Transit contract (checklist in the origin handoff).
4. Open physics question: can a rate model reach the Δn magnitude that the 2022
   Monte Carlo matched? Compare against `n2_MC.py`.
