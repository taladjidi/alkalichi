"""Two-beam tier 2: how far the slaved (Schur) state lags an atom crossing the strong defect.

Question: tier 2 slaves the fast variables to the slow ground block. Plain slaving transports
s with the Schur complement S0 = A + B Y0, Y0 = -D^-1 C; the corrected model (pumping._eliminate)
transports sigma = K s, K = 1 + B D^-2 C, with the generator S0 K^-1.
The D1 defect is strong and narrow (90 mW, w = 80 um, +2 GHz from D1 F=2 -> F'=2, peak
Omega/2pi = 3.1 GHz), so an atom sees it switch on within tens of excited-state lifetimes.
How large is the slaving error over one crossing?

Method: one v_z = 0 atom of the Zeeman crossed-polarisation basis crosses the Gaussian defect
through its axis at speed v_perp, in the constant 5 W fluid (6e5 W/m^2, -8 GHz from D2
F=2 -> F'=3), 150 C, spin exchange on, Gamma_loc = 0, starting thermal. The full
512-coordinate Liouvillian (assemble_drives) and the two reduced 18-coordinate generators
(plain S0 computed here, corrected from _two_beam_class) are each propagated by exact expm over piecewise-constant steps at the
midpoint intensity, from -3.5 w / v_perp to +3.5 w / v_perp. Compared after the crossing: the
F = 1 population (thermal 3/8) and the pumped ratio (F1 - 3/8) / (F1 full - 3/8) of each model.
The corrected sigma starts at s_thermal (the full state starts with no excitation, f = 0) and is read back as s = K^-1 sigma after the crossing.

Usage:
    uv run --no-sync python docs/research/checks/two_beam_slaving.py

Result (M3 Max, 2026-12-04):
    u = 284.5 m/s, R_SE = 9.392e+04 s^-1
    defect peak 8.952e+06 W/m^2, Omega/2pi = 3.15 GHz
    v_perp/u  F1 full  F1 plain  F1 corrected  pumped plain  pumped corrected
    1         0.585    0.612    0.585         1.128         0.9985
    0.25      0.598    0.611    0.597         1.058         0.9990
    0.0625    0.516    0.519    0.516         1.021         0.9994
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg

jax.config.update("jax_enable_x64", True)

from alkalichi.basis import build_basis  # noqa: E402
from alkalichi.liouvillian import build_superoperators  # noqa: E402
from alkalichi.pumping import (  # noqa: E402
    TWO_BEAM_LINES,
    TWO_BEAM_POLARISATION,
    TWO_BEAM_REFERENCES,
    _two_beam_class,
    ground_block_indices,
)
from alkalichi.rates import most_probable_speed  # noqa: E402
from alkalichi.steady import Drive, assemble_drives  # noqa: E402
from alkalichi.susceptibility import (  # noqa: E402
    collision_rates,
    core_detuning,
    rabi_frequency,
)

TEMPERATURE = 423.15  # K; 150 C, owner regime
DETUNINGS = (-8e9, 2e9)  # Hz; fluid from D2 F2_F3p, defect from D1 F2_F2p (owner 2026-12-04)
FLUID_INTENSITY = 6e5  # W/m^2; peak of 5 W at w = 2.3 mm
DEFECT_POWER = 0.09  # W; owner range 60-120 mW
DEFECT_WAIST = 80e-6  # m; owner range 60-100 um
HALF_SPAN = 3.5  # crossing from -HALF_SPAN w to +HALF_SPAN w
# (speed in units of u, time step in s): 2 ns resolves the 26 ns lifetime; the slow atom takes 8 ns
CROSSINGS = ((1.0, 2e-9), (0.25, 2e-9), (0.0625, 8e-9))
THERMAL_F1 = 3 / 8  # thermal F = 1 population of 87Rb (3 of 8 ground Zeeman states)


def _plain_and_k(liouvillian, slow, fast):
    """Plain slaved generator A + B Y0 and K = 1 + B D^-2 C of the slow block of L."""
    a = liouvillian[np.ix_(slow, slow)]
    b = liouvillian[np.ix_(slow, fast)]
    c = liouvillian[np.ix_(fast, slow)]
    d = liouvillian[np.ix_(fast, fast)]
    y0 = -np.linalg.solve(d, c)
    return a + b @ y0, np.eye(len(slow)) - b @ np.linalg.solve(d, y0)


def main() -> None:
    basis = build_basis("Rb87", ("D1", "D2"), "zeeman")
    sup = build_superoperators(basis, polarisation=TWO_BEAM_POLARISATION)
    slow, fast, coordinates = ground_block_indices(basis, sup)
    rates = {
        line: collision_rates(basis, line, TEMPERATURE, 1.0) for line in TWO_BEAM_LINES
    }
    detuning = [
        float(core_detuning(basis, hz, TWO_BEAM_REFERENCES[line]))
        for line, hz in zip(TWO_BEAM_LINES, DETUNINGS, strict=True)
    ]
    broadening = [float(rates[line].self_broadening) for line in TWO_BEAM_LINES]
    spin_exchange = float(rates[TWO_BEAM_LINES[0]].ground_relaxation)
    speed = float(most_probable_speed(TEMPERATURE, basis.mass))
    peak = 2 * DEFECT_POWER / (math.pi * DEFECT_WAIST**2)
    f1 = [
        k
        for k, (i, _, part) in enumerate(coordinates)
        if part == "population" and basis.labels[i].f == 1
    ]
    peak_rabi = float(rabi_frequency(peak, basis.reduced_dipole[TWO_BEAM_LINES[1]]))
    print(f"u = {speed:.1f} m/s, R_SE = {spin_exchange:.3e} s^-1")
    print(f"defect peak {peak:.3e} W/m^2, Omega/2pi = {peak_rabi / 2 / math.pi / 1e9:.2f} GHz")
    print("v_perp/u  F1 full  F1 plain  F1 corrected  pumped plain  pumped corrected")
    for fraction, step in CROSSINGS:
        v_perp = fraction * speed
        crossing = DEFECT_WAIST / v_perp
        times = np.linspace(
            -HALF_SPAN * crossing,
            HALF_SPAN * crossing,
            int(2 * HALF_SPAN * crossing / step) + 1,
        )
        dt = times[1] - times[0]
        full = np.asarray(sup.thermal).copy()
        plain = full[slow].copy()
        sigma = plain.copy()
        for t in times[:-1]:
            defect = peak * math.exp(-2 * ((t + dt / 2) * v_perp) ** 2 / DEFECT_WAIST**2)
            rabi = [
                float(rabi_frequency(i, basis.reduced_dipole[line]))
                for i, line in zip((FLUID_INTENSITY, defect), TWO_BEAM_LINES, strict=True)
            ]
            drives = tuple(
                Drive(line, detuning[k], rabi[k], broadening[k], 0.0)
                for k, line in enumerate(TWO_BEAM_LINES)
            )
            liouvillian = np.asarray(assemble_drives(sup, drives, 0.0, spin_exchange))
            s0, k = _plain_and_k(liouvillian, slow, fast)
            k_last = k
            generator = np.asarray(
                _two_beam_class(
                    jnp.array(rabi),
                    jnp.array(detuning),
                    edge=False,
                    sup=sup,
                    self_broadening=jnp.array(broadening),
                    trapping=jnp.zeros(2),
                    transit=0.0,
                    ground_relaxation=spin_exchange,
                    slow=slow,
                    fast=fast,
                ).generator
            )
            full = scipy.linalg.expm(liouvillian * dt) @ full
            plain = scipy.linalg.expm(s0 * dt) @ plain
            sigma = scipy.linalg.expm(generator * dt) @ sigma
        f1_full = float(full[slow][f1].sum())
        f1_plain = float(plain[f1].sum())
        f1_corrected = float((np.linalg.solve(k_last, sigma))[f1].sum())
        ratios = [(x - THERMAL_F1) / (f1_full - THERMAL_F1) for x in (f1_plain, f1_corrected)]
        print(
            f"{fraction:<8g}  {f1_full:.3f}    {f1_plain:.3f}    {f1_corrected:.3f}         "
            f"{ratios[0]:.3f}         {ratios[1]:.4f}"
        )


if __name__ == "__main__":
    main()
