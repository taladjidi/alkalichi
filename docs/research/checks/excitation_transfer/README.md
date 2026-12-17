# Excitation transfer: the checks behind the collision kernel

Resonant collisions Rb87 5P3/2 + 5S1/2 on D2: the source of alkalichi's collision kernel
(`alkalichi/data/rb87_d2_transfer_kernel.npz`, read by `alkalichi.liouvillian.load_transfer_kernel`)
and the checks of `alkalichi` with the transfer on. Run every command from this folder in an
alkalichi checkout (`uv sync` done); `PYTHONPATH=.` lets the scripts import each other.

## Files

| File | What it does |
|---|---|
| `resint.py` | Sudden (no hyperfine splitting) impact model, Carrington-Stacey-Cooper, C3/R^3 exchange: rates of every J multipole channel, in units N gamma lbar^3. `python resint.py 1/2 3/2 100 1500 > out_d2_100.txt` |
| `out_d2_100.txt` | Its output at alpha_max = 100, 1500 points |
| `hfcore.py`, `obs.py`, `prod.py`, `integ.py` | Same collisions with the hyperfine Hamiltonians of both atoms (the defect model): S matrices per velocity and impact parameter, class and multipole channels |
| `run_all.sh` | The production and convergence sweeps (`*.npz`, `log_*.txt`, not kept here), then `analyse.py` (12 workers) |
| `independent_impact.py` | From-scratch sudden impact rates (no engine code, frozen-axis closed form transfer = HWHM): D2 FWHM 9.155, transfer 3.964; D1 5.629, 2.604 N gamma lbar^3 (engine 9.233, 4.026; 5.669, 2.640; 51 s, M3 Max, 2026-12-17). It settles the CSC factor 2: Huennekens 1995's k_RE is 2x what this model gives while the model reproduces CSC's widths |
| `coh_symmetry.py` | Exchange symmetry of the coherence damping: a ground partner (upper level) and a 5P3/2 partner (lower level) damp rho_eg equally, hfcore S matrices at 423 K, alpha 0.05-3; the two differ by 4e-16 at most (2026-12-17), below its 1e-12 bound; prints `exchange symmetry holds`, exits 1 otherwise. `PYTHONPATH=. uv run python coh_symmetry.py` (1.9 s) |
| `kernel.py` | The F-resolved, rotation-invariant kernel per speed from the same S matrices (`TAG.npz`, not kept here) |
| `kernel_analyse.py` | `check SWEEP.npz --json full.json --section defect`: the kernel against `full.json`; `fit OUT.npz SWEEP...`: Maxwell average over 300-500 K, quadratic in ln(T / 423.15 K), the package file; `sudden OUT.npz SWEEP`: the sudden kernel of `tests/data`; `thermal OUT.npz SWEEP...`: the unfitted Maxwell average at 300, 333.15, 500 K, the reference of the temperature test |
| `analyse.py` | Thermal averages of a defect and a sudden sweep: `full.json` (`defect`, `sudden`) |
| `full.json` | Output of `analyse.py full.npz sudden40.npz full.json` (defect sweep, zero-splitting sweep); total, memory_down and ground_depol rechecked from the original npz files, 2026-12-16 |
| `p_unit.json`, `p_all.json` | The sudden and defect constants read by `solved_xy.py` |
| `m0_excited_mixing.py`, `m0_spectator_mixing.py` | Working point and Clebsch-Gordan helpers; the spectator-nucleus factorisation checks |
| `m0_excitation_transfer.py` | First tier-1 model of the transfer (Picard on f, sudden constants) |
| `solved_xy.py` | Independent tier-1 implementation (its own superoperators, Picard on P_F and Y_F): the sudden Re chi_NL ratios `tests/test_transfer.py` pins (`SUDDEN_RATIOS`). `PYTHONPATH=. uv run --no-sync python solved_xy.py .` |

## The package kernel

```sh
P="uv run --no-sync python kernel.py"
$P full 1 1 80.0,105.9,140.2,185.7,245.8,325.5,430.9,570.5,755.3,1000.0 60 300 40 50 0.1 1.0 12
$P full_ext 1 1 30.0,60.0,1300.0,1700.0 60 300 40 50 0.1 1.0 12
$P sudden40 0 0 400 60 300 40 50 0.1 1.0 12
uv run --no-sync python kernel_analyse.py fit ../../../../alkalichi/data/rb87_d2_transfer_kernel.npz full.npz full_ext.npz
uv run --no-sync python kernel_analyse.py sudden ../../../../tests/data/rb87_d2_transfer_kernel_sudden.npz sudden40.npz
uv run --no-sync python kernel_analyse.py thermal ../../../../tests/data/rb87_d2_transfer_kernel_thermal.npz full.npz full_ext.npz
```

The fit's error is 1.2e-4 of the largest coefficient per partner level; it agrees with
`full.json` (Gauss-Laguerre 48) to 2.8e-4 at 423.15 K off the ground F = 1 / F = 2 coherences.

The parametrised model alkalichi used before (`TRANSFER_MODEL`, `p_unit.json`, `p_all.json`)
survives as the sudden reference of `tests/transfer_reference.py`: the sudden kernel at
Gamma_self / 9.2326 reproduces it within 1e-3 (`tests/test_transfer.py`).

## Expected output of `solved_xy.py`

801 velocity classes, 150 C, -2.5 GHz from F=2 -> F'=3, waist 2.23 mm, I = 1e3, 1e4, 1e5,
6.4e5 W/m^2. Section `p_unit` (sudden) gives Re chi_NL ratios 1.1178 1.0622 0.8240 0.6581;
`p_all cross=zero` (defect, w_12 = 0, the former alkalichi model) gives 1.2136 1.1584 0.9158 0.7345.
