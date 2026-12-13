"""D7 of the atom-noise contract: the emission noise against S(k) - 1 on NLSE's vapour quench page.

One-off calculation record (not part of alkalichi). Question: at the configuration of NLSE's
examples/cosmological_particle_creation_vapour.py (85Rb D2, 150 C, -1.5 GHz from F = 3 ->
F' = 4, 0.1 W in a 4 mm waist, 10 mm cell, 100 ns pulse with a 10 ns rise, 161 Doppler
classes, every Zeeman sublevel), is the light the excited atoms emit into the beam's modes
large enough to matter for S(k)? Decisions D1-D3 and D7 of
NLSE_tangui_fix_specs/noise_2026-12-13/decisions.md.

Per pixel the Wigner field gains (n + 1/2)(1 - exp(-alpha dz)) a step, alpha = k0 Im chi the
net absorption and n = alpha_em / alpha = Im chi_em / Im chi (trajectory.emission_readout).
A vacuum mode leaves a uniform cell of length L with N = n (1 - exp(-alpha L)) photons
(n_b, research.md Q5), and S(k) gains 2 N (Steinhauer et al. 2022, S = 1 + 2 <c+ c>,
https://arxiv.org/pdf/2102.08279#page=15). Along the page's beam alpha and n change with I(z),
so the exit occupancy is also integrated exactly, dN/dz = -alpha N + alpha_em, with the
page's beam ODE dI/dz = -alpha I; its S(k) - 1 is the page's moment equations (exit_moments,
after_free_space).

The page's constants and functions are read from its source (the NLSE checkout below, at
the commit printed), not copied: every import but NLSE's, every assignment before the first
function, and every function, then this script's history adds trajectory.emission_readout
to the page's chi_history. Trapping on is the page's trapping_rate (its on-axis shortcut,
scaled by I / I0); off is rates.trapping = 0.

Run: uv run python docs/research/checks/vapour_noise_magnitude.py [NLSE checkout]
"""

import ast
import itertools
import pathlib
import subprocess
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator

from alkalichi.susceptibility import chi_prefactor, rabi_frequency
from alkalichi.trajectory import advance, emission_readout, readout, thermal_states

NLSE_CHECKOUT = pathlib.Path.home() / "Documents/LKB/NLSE_tangui"
PAGE = "examples/cosmological_particle_creation_vapour.py"
SKIPPED_MODULES = ("NLSE", "_twa", "matplotlib")  # the page's imports this record needs not
K_POINTS = 1501  # k samples on [0, K_MAX] for the scale of S(k) - 1
RTOL = 1e-9  # the exit-occupancy ODE's relative tolerance (the page's ODE_RTOL)


def load_page(path):
    """Return the page's namespace: its imports (bar SKIPPED_MODULES), constants and functions."""
    tree = ast.parse(path.read_text())
    kept, defining = [], False
    for node in tree.body:
        match node:
            case ast.Import() | ast.ImportFrom():
                names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [
                    alias.name for alias in node.names
                ]
                if not any(name.startswith(SKIPPED_MODULES) for name in names):
                    kept.append(node)
            case ast.FunctionDef():
                defining = True
                kept.append(node)
            case ast.Assign() if not defining:
                kept.append(node)
    namespace = {}
    exec(compile(ast.Module(kept, []), str(path), "exec"), namespace)
    return namespace


def histories(page, peak, edges, trapped, vapour):
    """chi and Im chi_em after each step, for atoms under the pulse of peak intensity peak.

    The page's chi_history, plus the emission of the same states with the same step rates.
    """
    basis, sup, rates = vapour["basis"], vapour["sup"], vapour["rates"]
    velocity, weights = vapour["mesh"]
    doppler = -float(rates.doppler_width) * velocity
    dipole = basis.reduced_dipole[page["LINE"]]
    prefactor = float(chi_prefactor(rates.density, dipole))
    states = thermal_states(sup, velocity.size)
    chi, emitted = [], []
    for (start, end), rate in zip(itertools.pairwise(edges), trapped, strict=True):
        rabi = float(rabi_frequency(peak * page["ramp"]((start + end) / 2), dipole))
        step_rates = rates._replace(trapping=rate * peak / page["I0"])
        kwargs = {"sup": sup, "line": page["LINE"], "detuning": vapour["delta"]}
        states = advance(
            states, np.full(velocity.size, rabi), doppler, end - start, rates=step_rates, **kwargs
        )
        chi.append(prefactor * np.sum(weights * np.asarray(readout(states, sup, page["LINE"]))) / rabi)
        per_atom = emission_readout(states, doppler, rates=step_rates, **kwargs)
        emitted.append(prefactor * np.sum(weights * np.asarray(per_atom)))
    return np.array(chi), np.array(emitted)


def exit_occupancy(page, k0, intensity, chi, emitted):
    """Photons a vacuum mode carries out of the slice: dN/dz = -alpha N + alpha_em along I(z)."""
    ln_nodes = np.log(intensity)
    alpha = PchipInterpolator(ln_nodes, k0 * chi.imag)
    alpha_em = PchipInterpolator(ln_nodes, k0 * emitted)

    def rhs(z, y):
        level = np.log(y[0])
        return [-alpha(level) * y[0], -alpha(level) * y[1] + alpha_em(level)]

    end = solve_ivp(rhs, (0, page["L_CELL"]), [intensity[page["TOP"]], 0.0], rtol=RTOL).y[:, -1]
    return end[1], end[0] / intensity[page["TOP"]]


def main():
    checkout = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else NLSE_CHECKOUT
    commit = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    alkalichi = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    print(f"page {PAGE} at NLSE {commit}; alkalichi {alkalichi} + emission_readout")
    page = load_page(checkout / PAGE)
    vapour = page["vapour_model"]()
    k0 = 2 * np.pi / float(vapour["basis"].wavelength[page["LINE"]])
    run_edges, refined_edges = page["SLICE_EDGES"], page["halved"](page["SLICE_EDGES"])
    slices, halved = page["slices"], page["halved"]
    record = np.unique(np.round(np.concatenate(
        [slices(run_edges)[0], slices(refined_edges)[0], [page["RISE"], page["PULSE"]]]
    ), page["TIME_DECIMALS"]))
    edges = page["step_edges"](record)
    read = np.searchsorted(edges, record) - 1
    scale = page["ramp"](slices(edges)[0])[read]
    nodes = page["I0"] * 10 ** (
        np.arange(-page["NODE_DECADES"] * page["NODES_PER_DECADE"], page["NODES_ABOVE"] + 1)
        / page["NODES_PER_DECADE"]
    )
    start = time.perf_counter()
    trapped = page["trapping_rate"](edges, vapour)["rate"]
    off = np.zeros(edges.size - 1)
    weak, _ = histories(page, page["WEAK"], edges, off, vapour)
    chi_zero = weak[read]
    medium = {}
    for label, rate in (("on", trapped), ("off", off)):
        runs = [histories(page, peak, edges, rate, vapour) for peak in nodes]
        medium[label] = (
            np.stack([chi[read] for chi, _ in runs]),
            np.stack([emitted[read] for _, emitted in runs]),
        )
    print(f"histories: {nodes.size} intensities x 2 + weak, {edges.size - 1} steps, "
          f"{time.perf_counter() - start:.0f} s")
    print(f"I0 = {page['I0']:.4e} W/m^2, nodes I/I0 = {np.round(nodes / page['I0'], 3)}, "
          f"L = {page['L_CELL']} m, k0 = {k0:.6e} 1/m")

    print("\nPer node and time: n = Im chi_em / Im chi, alpha L = k0 Im chi L, "
          "n_b = n (1 - exp(-alpha L)) (uniform cell at that node)")
    print("trap  t(ns)  I/I0    Im chi       Im chi_em    n          alpha L   n_b        2 n_b")
    for label, (chi, emitted) in medium.items():
        for column, t in enumerate(record):
            for row, peak in enumerate(nodes):
                n = emitted[row, column] / chi[row, column].imag
                alpha_l = k0 * chi[row, column].imag * page["L_CELL"]
                n_b = n * -np.expm1(-alpha_l)
                print(f"{label:4s}  {t * 1e9:5.1f}  {peak * scale[column] / page['I0']:6.3f}  "
                      f"{chi[row, column].imag:.4e}  {emitted[row, column]:.4e}  {n:.3e}  "
                      f"{alpha_l:7.4f}  {n_b:.3e}  {2 * n_b:.3e}")

    print("\nPer slice of the run (the page's lag-corrected chi for the beam and S(k), the raw "
          "Im chi_em): exit occupancy N along I(z), 2 N, and max |S(k) - 1| over k <= K_MAX "
          "from the page's moment equations, at each of its TAUS (ps)")
    k = np.linspace(0, page["K_MAX"], K_POINTS)
    _, durations = slices(run_edges)
    columns = np.searchsorted(record, np.round(slices(run_edges)[0], page["TIME_DECIMALS"]))
    taus = ", ".join(f"{tau * 1e12:.0f}" for tau in page["TAUS"])
    print(f"trap  slice(ns)  T       N          2N         max|S-1| at {taus}   2N/max|S-1|")
    for label, (chi, emitted) in medium.items():
        corrected = chi - chi_zero + vapour["chi_linear"]
        for column in columns:
            intensity = nodes * scale[column]
            occupancy, transmission = exit_occupancy(
                page, k0, intensity, corrected[:, column], emitted[:, column]
            )
            moments, _, _ = page["exit_moments"](k, k0, intensity, corrected[:, column])
            signal = np.array([
                np.max(np.abs(page["after_free_space"](k, k0, tau, moments) - 1))
                for tau in page["TAUS"]
            ])
            print(f"{label:4s}  {record[column] * 1e9:9.1f}  {transmission:.4f}  "
                  f"{occupancy:.3e}  {2 * occupancy:.3e}  "
                  f"{' '.join(f'{s:.3e}' for s in signal)}   "
                  f"{2 * occupancy / signal.min():.2e}..{2 * occupancy / signal.max():.2e}")


if __name__ == "__main__":
    main()
