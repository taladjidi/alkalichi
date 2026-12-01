# Library survey for the alkali-vapour χ package (2026-12-01)

Research-agent report, kept close to verbatim.

## Answer
No surveyed library fits as a runtime dependency: none computes a batched,
Doppler-averaged steady-state χ(I, Δ, T) with saturation, hyperfine optical
pumping and transit fast enough to build tables. rydiqule covers the physics
but is CPU-only and slow (16–190 ms/point with Doppler). ElecSus is weak-probe
only. ARC and Steck are data. **Write our own kernel; constants from Steck;
rydiqule and ElecSus as test-only references.**

## Comparison
Commits checked 2026-12-01. Apache-2.0, BSD-3, MIT are GPL-3.0-compatible
([FSF list](https://www.gnu.org/licenses/license-list.html)).

| Tool | Licence | Last release / commit | Physics | Batched | Implementation |
|---|---|---|---|---|---|
| ElecSus | Apache-2.0 | v4.0.0b1 beta (`elecsus4`) 2026-11-22; v3 2017 | Weak probe only [1]; HFS + Zeeman; Voigt via `wofz` [2] | Over detuning only | numpy/scipy, Python loop over transitions [2] |
| rydiqule | Apache-2.0 | v2.1.3, 2026-04-16 | Full Lindblad, `f='all', m_f='all'` [3]; transit with `repop` [4]; numeric or exact 1D Doppler [5]; multi-coupling | Yes, parameter stacks → `np.linalg.solve` [6] | numpy CPU; numba/cyrk only for time solver [7]; no GPU |
| ARC | BSD-3 | v3.10.2, 2026-01-21 | Data: HFS elements, `getSaturationIntensity`, `getPressure` [8]; no OBE | n/a | Python + C ext |
| PyLCP | NIST public domain [9] | v1.0.2 2022-06; commit 2024-05 | Laser-cooling OBE/rate eqs, one atom per `solve_ivp` [10] | No | numpy, some numba |
| QuTiP | BSD-3 | v5.3.1, 2026-08 | Generic `steadystate` [11]; no atom data | No | numpy/scipy/Cython |
| LASED | MIT | 1.0.1 2022-03; commit 2022-05 | Zeeman density matrix, time evolution, Python loop over Doppler [12] | No | numpy |
| AtomicDensityMatrix | GPLv3 [13] | ADM_23.04.11 | Mathematica; steady state, velocity classes, transit/optical repopulation [13] | n/a | Mathematica |
| CoOMBE (Durham) | GPL-3.0 | 2025-04-30, no releases | OBE + Maxwell-Bloch, exact Doppler steady state via Faddeeva, rate-eq and weak-probe modes [14] | One point per call (inferred) | Fortran |
| OBE_Python_Tools | No licence → not reusable | 2025-03 | n-level steady state + MB helpers [15] | Partly | numpy |
| clerq (ex-maxwellbloch) | MIT | v0.15.0, 2026-10 | Time-domain MB with Doppler; steady state commented out [16] | No | QuTiP, optional JAX [17] |
| Steck data | No terms stated [18] | Rev. 2.3.4, 2025-08-08 | Constants | n/a | Data |

## rydiqule timing (not physics-validated)
rydiqule 2.1.3, Python 3.12, numpy 2.5.5, Apple M3 Max. Rb87 D1, all F, m_F
(16 states), π polarisation, `gamma_transit=0.1` Mrad/s, stack of Rabi × detuning.
Script: [checks/bench_rydiqule.py](checks/bench_rydiqule.py).

| Doppler | Grid | Per point |
|---|---|---|
| None | 20×200 | 2.3 ms |
| Numeric mesh (561 classes) | 4×50 | 190 ms |
| `solve_doppler_analytic` | 20×200 | 16 ms (~65 s / 4000 pts) |

Caveat: default transit repopulates everything into "state 0" [4]; an explicit
thermal `repop` is needed for pumping studies.

## Recommendation
- Own kernel: stage 1 closed-manifold rate model (spec_A §2.2); stage 2 adds
  inter-manifold pumping + transit as a small per-velocity-class linear system,
  batched over (I, Δ, v, pump I) in numpy, portable to CuPy/numba.
- Data: Steck 2.3.4 [18]; Weller 2011 self-broadening. ARC not needed at runtime.
- Test-only extras: `elecsus4` (weak-probe Doppler limit), rydiqule with full
  Zeeman + thermal `repop` (spot checks of stage 2).
- CoOMBE: algorithm reference (Faddeeva exact Doppler steady state).

## Open questions
- rydiqule physics not validated against Steck Isat or two-level closed form.
- rydiqule second (pump) coupling on the same transition: unchecked.
- ElecSus v4 API is beta. Steck has no licence; reuse with citation is inferred.

## Sources
1. [ElecSus pyproject.toml#L15](https://github.com/durham-qlm/ElecSus/blob/0de6a48c54ecda47eda9d4750673a57454c94e43/pyproject.toml#L15)
2. [ElecSus spectra.py#L154-L195](https://github.com/durham-qlm/ElecSus/blob/0de6a48c54ecda47eda9d4750673a57454c94e43/elecsus/libs/spectra.py#L154-L195)
3. [rydiqule cell.py#L29-L160](https://github.com/QTC-UMD/rydiqule/blob/289dfe97da8a3dfea1c289eafea81ef2ece56e46/src/rydiqule/cell.py#L29-L160)
4. [rydiqule sensor.py#L1853-L1880](https://github.com/QTC-UMD/rydiqule/blob/289dfe97da8a3dfea1c289eafea81ef2ece56e46/src/rydiqule/sensor.py#L1853-L1880)
5. [rydiqule doppler_exact.py#L129](https://github.com/QTC-UMD/rydiqule/blob/289dfe97da8a3dfea1c289eafea81ef2ece56e46/src/rydiqule/doppler_exact.py#L129), [doppler_utils.py#L164](https://github.com/QTC-UMD/rydiqule/blob/289dfe97da8a3dfea1c289eafea81ef2ece56e46/src/rydiqule/doppler_utils.py#L164)
6. [rydiqule solvers.py#L263-L291](https://github.com/QTC-UMD/rydiqule/blob/289dfe97da8a3dfea1c289eafea81ef2ece56e46/src/rydiqule/solvers.py#L263-L291)
7. [rydiqule pyproject.toml#L51-L55](https://github.com/QTC-UMD/rydiqule/blob/289dfe97da8a3dfea1c289eafea81ef2ece56e46/pyproject.toml#L51-L55)
8. [ARC alkali_atom_functions.py#L385](https://github.com/nikolasibalic/ARC-Alkali-Rydberg-Calculator/blob/4b4573e965222e798ac59636ad7a8b3457262835/arc/alkali_atom_functions.py#L385), [#L3290](https://github.com/nikolasibalic/ARC-Alkali-Rydberg-Calculator/blob/4b4573e965222e798ac59636ad7a8b3457262835/arc/alkali_atom_functions.py#L3290), [alkali_atom_data.py#L93](https://github.com/nikolasibalic/ARC-Alkali-Rydberg-Calculator/blob/4b4573e965222e798ac59636ad7a8b3457262835/arc/alkali_atom_data.py#L93)
9. [pylcp LICENSE](https://github.com/JQIamo/pylcp/blob/53885b54b9b81ee63415bb25236d8aecd875db57/LICENSE)
10. [pylcp rateeq.py#L538](https://github.com/JQIamo/pylcp/blob/53885b54b9b81ee63415bb25236d8aecd875db57/pylcp/rateeq.py#L538)
11. [qutip steadystate.py#L41](https://github.com/qutip/qutip/blob/5d796797100efabb304b725b83dad1ce46cc8cd2/qutip/solver/steadystate.py#L41)
12. [LASED time_evolution.py#L83](https://github.com/mvpmanish/LASED/blob/dec863f9abce3a629976bc8cdbac1e09bbd0e8e5/base-LASED/LASED/time_evolution.py#L83)
13. [AtomicDensityMatrix](https://rochesterscientific.com/ADM/)
14. [CoOMBE obe.f90#L126-L134](https://github.com/durham-qlm/CoOMBE/blob/80a56e7abb4058bf08a8187b8e0f7bcaaea19cdc/obe.f90#L126-L134), [README](https://github.com/durham-qlm/CoOMBE/blob/80a56e7abb4058bf08a8187b8e0f7bcaaea19cdc/README.md)
15. [OBE_Tools.py#L234](https://github.com/LucyDownes/OBE_Python_Tools/blob/a2016f4410f68d4a80d66ce2ca7d3cc60f7b9ccc/OBE_Tools.py#L234)
16. [clerq system_base.py#L269](https://github.com/tpogden/clerq/blob/5fdc63c9871cd03ba054dcdf3fb9ee8e1ad8f642/src/clerq/system_base.py#L269)
17. [clerq pyproject.toml#L13-L31](https://github.com/tpogden/clerq/blob/5fdc63c9871cd03ba054dcdf3fb9ee8e1ad8f642/pyproject.toml#L13-L31)
18. [Steck alkali data](https://steck.us/alkalidata/)
19. [ElecSus README](https://github.com/durham-qlm/ElecSus/blob/0de6a48c54ecda47eda9d4750673a57454c94e43/README.md)
