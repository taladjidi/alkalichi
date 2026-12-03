"""Saturated absorption: probe solved with the pump-probe beat terms (first-order Floquet) against the population model.

docs/explanation/saturated-absorption.md reads the probe from the pump-only populations D_i of the closed V atom
of each ground level (A_0 - A, its figure). Here the probe is solved to first order in its own field, with the
coherences between excited levels and the terms at the beat b = omega_pump - omega_probe, for each velocity class
of a midpoint grid of step CLASS_STEP over +-CLASS_REACH u/lambda, at the page's s = 0.5 and 25 degC. Per ground
level and feature it prints the depth with the beat terms and from the populations, both over the deepest population
feature of the level, then their ratio. Reconstructed from a session script; the ranges match the page.

Run 2026-12-03 at alkalichi 8a60b7d on an Apple M3 Max:
    uv run --no-sync python docs/research/checks/sas_floquet_probe.py
Rb85 2 F'=1 0.612 0.633 0.97; F'=2 0.937 1.000 0.94; F'=3 0.602 0.637 0.95; co 1',2' 0.748 0.816 0.92; co 1',3' 0.645 0.670 0.96; co 2',3' 0.755 0.801 0.94
Rb85 3 F'=2 0.024 0.023 1.04; F'=3 0.219 0.231 0.95; F'=4 0.888 1.000 0.89; co 2',3' 0.071 0.072 0.98; co 2',4' 0.137 0.144 0.95; co 3',4' 0.434 0.465 0.93
Rb87 1 F'=0 0.186 0.190 0.98; F'=1 0.921 1.000 0.92; F'=2 0.915 0.995 0.92; co 0',1' 0.414 0.434 0.95; co 0',2' 0.372 0.388 0.96; co 1',2' 0.876 0.936 0.94
Rb87 2 F'=1 0.008 0.008 1.02; F'=2 0.154 0.162 0.95; F'=3 0.880 1.000 0.88; co 1',2' 0.032 0.033 0.99; co 1',3' 0.053 0.055 0.96; co 2',3' 0.314 0.336 0.94
full / population over every feature: 0.88 to 1.04
"""

import itertools
import math

import numpy as np

from alkalichi.basis import reduced_f_ratio
from alkalichi.constants import DETUNING_REFERENCES, GROUND_J, ISOTOPES, SPEED_OF_LIGHT, transition_frequency
from alkalichi.rates import most_probable_speed

SAS_LINE = "D2"
SAS_TEMPERATURE = 298.15  # K; SAS_TEMPERATURE of the explanation page
SAS_SATURATION = 0.5  # s of a unit-strength transition; SAS_SATURATION of the explanation page
WEAK_SATURATION = 1e-9  # s of the pump-off reference
SAS_ORIGIN = DETUNING_REFERENCES["F2_F3p"].frequency  # Hz
CLASS_STEP = 0.4e6  # Hz of Doppler shift between classes, under a third of Gamma / 4 pi = 3.0 MHz
CLASS_REACH = 5  # classes out to +-5 u / lambda; the Gaussian weight there is exp(-25) = 1.4e-11


def sas_transitions():
    """Allowed D2 transitions: (isotope, F, F', Hz from SAS_ORIGIN, ground fraction p, S_FF'), as on the page."""
    rows = []
    for name, isotope in ISOTOPES.items():
        line = isotope.lines[SAS_LINE]
        n_ground = sum(2 * f + 1 for f in isotope.ground_shift)
        for f, fp in itertools.product(isotope.ground_shift, line.excited_shift):
            strength = reduced_f_ratio(f, fp, GROUND_J, line.excited_j, isotope.nuclear_spin) ** 2
            if strength > 0.0:  # S_FF' = 0 is a dipole-forbidden |F - F'| > 1 pair
                fraction = isotope.abundance * (2 * f + 1) / n_ground
                rows.append((name, f, fp, transition_frequency(isotope, SAS_LINE, f, fp) - SAS_ORIGIN, fraction, strength))
            else:
                pass
    return rows


def sas_features(rows):
    """Dips and crossovers of each ground level: {(isotope, F): [(Hz from SAS_ORIGIN, label)]}, as on the page."""
    groups = {}
    for name, f, fp, centre, _, _ in rows:
        groups.setdefault((name, f), []).append((fp, centre))
    return {key: [(centre, f"F'={fp}") for fp, centre in lines]
            + [((c1 + c2) / 2, f"co {a}',{b}'") for (a, c1), (b, c2) in itertools.combinations(lines, 2)]
            for key, lines in groups.items()}


def doppler_width(name):
    """Most probable Doppler shift u / lambda of the isotope on SAS_LINE, Hz."""
    isotope = ISOTOPES[name]
    return float(most_probable_speed(SAS_TEMPERATURE, isotope.mass)) * isotope.lines[SAS_LINE].frequency / SPEED_OF_LIGHT


def liouvillian(hamiltonian, jumps):
    """Column-stacked Lindblad superoperator."""
    n = hamiltonian.shape[0]
    eye = np.eye(n)
    result = -1j * (np.kron(eye, hamiltonian) - np.kron(hamiltonian.T, eye)).astype(complex)
    for jump in jumps:
        product = jump.conj().T @ jump
        result += np.kron(jump.conj(), jump) - 0.5 * np.kron(eye, product) - 0.5 * np.kron(product.T, eye)
    return result


def responses(rows, saturation, pump, probe):
    """Probe absorption of the closed V atom at rest per class, in units of Gamma: (with beat terms, from populations).

    pump and probe are the angular frequencies (rad/s from SAS_ORIGIN) each class sees. The pump is solved
    exactly in its rotating frame; the probe to first order, at the beat b = pump - probe.
    """
    gamma = ISOTOPES[rows[0][0]].lines[SAS_LINE].decay_rate
    n = len(rows) + 1
    dipole = np.zeros((n, n))
    for k, row in enumerate(rows, start=1):
        dipole[0, k] = dipole[k, 0] = math.sqrt(row[5])
    energy = 2 * math.pi * np.array([0.0, *(row[3] for row in rows)]) / gamma
    rabi = math.sqrt(2 * saturation * (gamma / 2) * gamma) / gamma  # s = Omega^2 / (2 gamma_perp Gamma), gamma_perp = Gamma / 2
    excited = np.diag([0.0] + [1.0] * (n - 1))
    jumps = [np.outer(np.eye(n)[0], np.eye(n)[k]) for k in range(1, n)]
    size = n * n
    commutator = lambda v: -1j * (np.kron(np.eye(n), v) - np.kron(v.T, np.eye(n)))  # noqa: E731
    pump_frame = liouvillian(np.diag(energy) - rabi / 2 * dipole, jumps)[None] + (pump / gamma)[:, None, None] * commutator(-excited)[None]
    system = pump_frame.copy()
    trace = np.zeros(size)
    trace[[k * n + k for k in range(n)]] = 1
    system[:, 0, :] = trace
    rhs = np.zeros((pump.size, size), complex)
    rhs[:, 0] = 1
    steady = np.linalg.solve(system, rhs[..., None])[..., 0]
    raising = np.zeros((n, n))
    raising[1:, 0] = dipole[1:, 0]
    source = (commutator(-0.5 * raising) @ steady.T).T
    beat = (pump - probe) / gamma
    first = np.linalg.solve(1j * beat[:, None, None] * np.eye(size)[None] - pump_frame, source[..., None])[..., 0]
    coherence = first.reshape(-1, n, n).transpose(0, 2, 1)
    full = sum(math.sqrt(rows[k - 1][5]) * coherence[:, k, 0] for k in range(1, n)).imag
    rho = steady.reshape(-1, n, n).transpose(0, 2, 1).real
    population = sum(rows[k - 1][5] * (rho[:, 0, 0] - rho[:, k, k]) / (1 + ((probe / gamma - energy[k]) / 0.5) ** 2) for k in range(1, n))
    return full, population


rows = sas_transitions()
ratios = []
for key, features in sas_features(rows).items():
    group = [row for row in rows if row[:2] == key]
    width = doppler_width(key[0])
    shifts = (np.arange(-int(CLASS_REACH * width / CLASS_STEP), int(CLASS_REACH * width / CLASS_STEP)) + 0.5) * CLASS_STEP
    weights = np.exp(-((shifts / width) ** 2)) / (math.sqrt(math.pi) * width) * CLASS_STEP
    depths = {}
    for position, label in features:
        pump, probe = 2 * math.pi * (position + shifts), 2 * math.pi * (position - shifts)
        full_off, population_off = responses(group, WEAK_SATURATION, pump, probe)
        full_on, population_on = responses(group, SAS_SATURATION, pump, probe)
        depths[label] = (weights @ (full_off - full_on), weights @ (population_off - population_on))
    top = max(population for _, population in depths.values())
    print(*key, "; ".join(f"{label} {full / top:.3f} {population / top:.3f} {full / population:.2f}" for label, (full, population) in depths.items()))
    ratios += [full / population for full, population in depths.values()]
print(f"full / population over every feature: {min(ratios):.2f} to {max(ratios):.2f}")
