# Excitation transfer: the checks behind `TRANSFER_MODEL`

Resonant collisions Rb87 5P3/2 + 5S1/2 on D2, the source of the constants of
`alkalichi/constants.py` (`TransferModel`, `TRANSFER_MODEL`, `SUDDEN_TRANSFER_MODEL`) and the
independent check of `alkalichi` with the transfer on. Run every command from this folder in an
alkalichi checkout (`uv sync` done); `PYTHONPATH=.` lets the scripts import each other.

## Files

| File | What it does |
|---|---|
| `resint.py` | Sudden (no hyperfine splitting) impact model, Carrington-Stacey-Cooper, C3/R^3 exchange: rates of every J multipole channel, in units N gamma lbar^3. `python resint.py 1/2 3/2 100 1500 > out_d2_100.txt` |
| `out_d2_100.txt` | Its output at alpha_max = 100, 1500 points |
| `hfcore.py`, `obs.py`, `prod.py`, `integ.py` | Same collisions with the hyperfine Hamiltonians of both atoms (the defect model): S matrices per velocity and impact parameter, class and multipole channels |
| `run_all.sh` | The production and convergence sweeps (`*.npz`, `log_*.txt`, not kept here), then `analyse.py` (12 workers) |
| `analyse.py` | Thermal averages of a defect and a sudden sweep: `full.json` (`defect`, `sudden`) |
| `full.json` | Output of `analyse.py full.npz sudden40.npz full.json` (defect sweep, zero-splitting sweep); total, memory_down and ground_depol rechecked from the original npz files, 2026-12-16 |
| `p_unit.json`, `p_all.json` | The sudden and defect constants read by `solved_xy.py` |
| `m0_excited_mixing.py`, `m0_spectator_mixing.py` | Working point and Clebsch-Gordan helpers; the spectator-nucleus factorisation checks |
| `m0_excitation_transfer.py` | First tier-1 model of the transfer (Picard on f, sudden constants) |
| `solved_xy.py` | Independent tier-1 implementation (its own superoperators, Picard on P_F and Y_F): the Re chi_NL ratios that `tests/test_transfer.py` pins. `PYTHONPATH=. uv run --no-sync python solved_xy.py .` |

## Constants of `alkalichi/constants.py`

Rates are ratios to the self-broadening rate Gamma_self, i.e. to the coherence FWHM of
`out_d2_100.txt` (9.2326 N gamma lbar^3; 9.233 below).

| Constant | Sudden (`SUDDEN_TRANSFER_MODEL`) | Defect (`TRANSFER_MODEL`) | Source |
|---|---|
| transfer g_0 | 0.436 | 0.436 | `out_d2_100.txt` `('eA', 'eA', 0) destr 4.0263` / 9.2326; the defect share is carried by `defect` |
| elastic g_k, k = 1..3 | 0.123, 0.174, 0.219 | 0.14263, 0.17941, 0.21423 | `full.json` `elastic_k` / 9.233 (sudden: destr_k - 4.0263 of `out_d2_100.txt`) |
| ground depolarisation g_d | 1.325 / 9.233 | 1.325 / 9.233 x 1.0834 | `out_d2_100.txt` `('gB', 'gB', 1) destr 5.3517` - 4.0263; defect factor `full.json` `ground_depol` 1.4357 / 1.3252 |
| defect s[B][A] | all 1 | (1.0829, 0.6287), (0.6287, 1.0455) | `full.json` `k[B->A]` defect / sudden |
| memory | 0.576 | 0.4064 | `full.json` `memory_down` (= `memory_up`) |

`p_unit.json` and `p_all.json` hold the same numbers for `solved_xy.py`.

## Expected output of `solved_xy.py`

801 velocity classes, 150 C, -2.5 GHz from F=2 -> F'=3, waist 2.23 mm, I = 1e3, 1e4, 1e5,
6.4e5 W/m^2. Section `p_unit` (sudden) gives Re chi_NL ratios 1.1178 1.0622 0.8240 0.6581;
`p_all cross=zero` (defect, w_12 = 0, the alkalichi model) gives 1.2136 1.1584 0.9158 0.7345.
