# Handoff: Transit / alkali-vapour χ package

Origin: `NLSE_tangui_fix_specs/native_core/mbe/TRANSIT_HANDOFF.md` (owner
decisions, contract checklist, NLSE draft `spec_A.md`, `ref/`).

## State (2026-12-01)
- Survey done: [docs/research/libraries.md](docs/research/libraries.md),
  [docs/research/physics.md](docs/research/physics.md), check scripts in
  `docs/research/checks/`.
- Not done: repo rename, `paper-2022` tag, move of old scripts to `paper/`.
  Blocked on the owner: uncommitted edits in `bloch_time.py`, `bresenham.py`,
  `treat_runs.py` and untracked `bloch_time_guillaume.py`, `git.jl`, `n2_Isat_w0`.

## Proposed decisions (awaiting owner)
- No runtime dependency on any χ library: own batched kernel (numpy → CuPy/numba).
  Constants from Steck 2.3.4. `elecsus4` and rydiqule as test-only references.
- Model: per-velocity-class hyperfine rate equations, inter-manifold pumping,
  transit loss + influx, ground relaxation γ_g (spin exchange + walls).
  Γt default = Sagle 0.958 u/w, user-settable. Defect beam = second pump rate in
  the same equations; nonlocal option via the Skupin ballistic kernel with γ_g.
- Our old codes use inconsistent Γt prefactors (paper 1.128 u/w,
  `bloch_time.py:560` 0.564 u/w).

## Open items
1. Owner: confirm model level and the no-dependency decision.
2. Owner: package name; what to do with uncommitted files before tagging.
3. Write the NLSE–Transit contract (checklist in the origin handoff).
4. Open physics question: can a rate model reach the Δn magnitude that the 2022
   Monte Carlo matched? Compare against `n2_MC.py`.
