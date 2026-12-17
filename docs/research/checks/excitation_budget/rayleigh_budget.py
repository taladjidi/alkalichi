"""Budget of the re-absorbed Rayleigh light at the working point (M0 D item B).

    uv run --no-sync python docs/research/checks/excitation_budget/rayleigh_budget.py <table.pkl>

<table.pkl> is closure_table.py's pickle. The library's source is p times the laser
excitation's emission (p = rates.redistributed_share, 0.63); the other 1 - p leaves as Rayleigh
light at the laser frequency and is taken as lost. That light is extinguished at the local
alpha(omega_L) = k Im chi, the laser's own: each extinction redistributes onto the line with
probability p and scatters again with 1 - p. With a the probability that a Rayleigh photon is
extinguished before the wall, the redistributed share becomes p_eff = p / (1 - (1 - p) a).

a is taken for emission on the axis of an infinite cylinder, dipole pattern of a dipole normal
to the axis (linear or circular light), W(mu) = (3/8)(1 + mu^2), mu the cosine to the axis:
a = 1 - int W(mu) exp(-tau_R / sqrt(1 - mu^2)) dmu, tau_R = int_0^R alpha dr, alpha from the
stock closure. Every scattering order takes the same a. Not counted: the frequency shift
(k_s - k_L).v (+6 % on a far-wing alpha at 2.5 GHz), the cell's ends (rays within 0.125 rad of
the axis, 1 % of the light), the pumping by the Rayleigh light itself (1e-3 of the trapped rate).

Where the extra source lands brackets the answer (the mean free path 1 / alpha is several cm,
the beam 2.23 mm): "local" gives it the laser source's profile (upper bound on the axis),
"uniform" spreads each component's extra source evenly over the cell's section. "p = 1" is
a = 1, every photon redistributed in the end.

"transport" is the number between them: the Rayleigh light of each annulus goes through
trapping.cylinder_operator at the single frequency omega_L (absorption alpha(r) of the stock
closure, isotropic emission, every scattering order), X = X0 + (1 - p) P^T X in photons per
annulus, and p P^T X is the extra source. Each component's extra source keeps the component of
the laser source it comes from.
"""

import pickle
import sys
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
from scipy import integrate

sys.path.insert(0, str(Path(__file__).parent))

from alkalichi import trapping
from alkalichi.ballistic import radial_grid
from alkalichi.constants import RB87, SPEED_OF_LIGHT
from alkalichi.nonlocal_chi import chi_map, default_transport, nonlocal_medium
from alkalichi.rates import excitation_loss, number_density
from budget import TEMPERATURE, beam
from closure_loss import METHOD, PHOTON_NODES, RADIAL_EXTENT, RADIAL_NODES, phase_rates

DIPOLE_THIN = 9 * np.pi / 16  # a / tau_R as tau_R -> 0: int (3/8)(1 + mu^2) / sqrt(1 - mu^2) dmu
THIN_DEPTH = 1e-6  # tau_R of the thin-limit self-check
THICK_DEPTH = 50.0  # tau_R of the thick-limit self-check (a -> 1)


def dipole_escape(mu, depth):
    """Escaping share per unit mu of a dipole normal to the axis, through the radial depth."""
    return 3 / 8 * (1 + mu**2) * np.exp(-depth / np.sqrt(1 - mu**2))


def extinction(depth):
    """a: share of the axis' Rayleigh light extinguished before the wall of an infinite cylinder."""
    return 1 - 2 * integrate.quad(dipole_escape, 0, 1, args=(depth,))[0]


def self_check():
    """The thin limit a = (9 pi / 16) tau_R and the thick limit a = 1."""
    assert np.isclose(extinction(THIN_DEPTH) / THIN_DEPTH, DIPOLE_THIN, rtol=1e-4)
    assert np.isclose(extinction(THICK_DEPTH), 1.0, atol=1e-12)


def radial_depth(radius, chi, wavenumber, cell_radius):
    """tau_R = int_0^R k Im chi dr, chi constant inside the first node."""
    inside = radius < cell_radius
    r = np.concatenate([[0.0], radius[inside], [cell_radius]])
    alpha = wavenumber * chi.imag[inside]
    return np.trapezoid(np.concatenate([[alpha[0]], alpha, [alpha[-1]]]), r)


def no_extra(area, sources):
    """The stock source."""
    return np.zeros_like(sources)


def uniform_extra(area, sources, *, gain):
    """gain times each component's source, spread evenly over the section."""
    mean = (sources @ area) / area.sum()
    return gain * np.broadcast_to(mean[:, None], sources.shape)


def transport_extra(area, sources, *, operator, share):
    """The Rayleigh partner (1 - p) / p of sources, carried by operator until redistributed (p) or out."""
    assert np.array_equal(area, operator.area)
    emitted = area * sources * (1 - share) / share
    scattered = np.linalg.solve(
        np.eye(area.size) - (1 - share) * operator.transfer.T, emitted.T
    ).T
    extra = share * (scattered @ operator.transfer) / area
    escaped = scattered @ operator.escape
    assert np.allclose(emitted.sum(axis=1), escaped + (extra @ area), rtol=1e-10)
    return extra


def extended_solve(operators, sources, transfer, survival=None, *, stock, extra):
    """component_holstein_solve of the sources plus extra(area, sources)."""
    return stock(operators, sources + extra(operators[0].area, sources), transfer, survival)


def closed(medium, intensity, extra):
    """chi and the closure of one cold closure whose photon solve takes the sources plus extra."""
    stock = trapping.component_holstein_solve
    trapping.component_holstein_solve = partial(extended_solve, stock=stock, extra=extra)
    try:
        chi, state = chi_map(medium, intensity, None, method=METHOD)
    finally:
        trapping.component_holstein_solve = stock
    return np.asarray(chi), state.trapping


def rayleigh_operator(photon, radius, chi, wavenumber):
    """The cylinder operator of light at omega_L: absorption k Im chi(r) on the photon nodes."""
    alpha = wavenumber * np.interp(photon.radius, radius, chi.imag)
    return trapping.cylinder_operator(
        photon.radius, photon.cell_radius, alpha[:1], np.ones(1), scale=alpha / alpha[0]
    )


def main():
    self_check()
    trapped = pickle.loads(Path(sys.argv[1]).read_bytes())
    grid = radial_grid(RADIAL_NODES, RADIAL_EXTENT)
    radius = np.asarray(grid.r)
    intensity = beam(radius)
    wavenumber = 2 * np.pi * RB87.lines[trapped.table.line].frequency / SPEED_OF_LIGHT
    losses = {"none": None, "all": excitation_loss(TEMPERATURE, RB87, number_density(TEMPERATURE))}
    print("| loss | source | p_eff | R_F(0), s^-1 | axis, rad/mm | 2 mm | axis - 2 mm | Im chi(0), 1e-6 | evaluations | wall, s |")
    print("|" + "---|" * 10, flush=True)
    done = 0
    for name, loss in losses.items():
        medium = nonlocal_medium(
            grid, trapped.table, default_transport(trapped.table), trapping=trapped,
            photon_nodes=PHOTON_NODES, excitation_loss=loss,
        )
        photon = medium.trapping
        share = photon.redistributed
        stock_chi, _ = closed(medium, intensity, no_extra)
        depth = radial_depth(radius, stock_chi, wavenumber, photon.cell_radius)
        reabsorbed = extinction(depth)
        effective = share / (1 - (1 - share) * reabsorbed)
        print(
            f"loss {name}: R {photon.cell_radius:.4e} m, alpha(0) {wavenumber * stock_chi.imag[0]:.3f} /m, "
            f"tau_R {depth:.4f}, a {reabsorbed:.4f}, p {share:.4f} -> p_eff {effective:.4f} (+{100 * (effective / share - 1):.1f} %)",
            file=sys.stderr, flush=True,
        )
        operator = rayleigh_operator(photon, radius, stock_chi, wavenumber)
        print(
            f"loss {name}: isotropic operator, extinguished before the wall from the axis {1 - operator.escape[0]:.4f}, "
            f"from the outermost annulus {1 - operator.escape[-1]:.4f}",
            file=sys.stderr, flush=True,
        )
        cases = {
            "stock": (share, no_extra, "-"),
            "local": (effective, no_extra, f"{effective:.4f}"),
            "uniform": (share, partial(uniform_extra, gain=effective / share - 1), f"{effective:.4f}"),
            "transport": (share, partial(transport_extra, operator=operator, share=share), "-"),
            "p = 1": (1.0, no_extra, "1.0000"),
        }
        for source, (local_share, extra, label) in cases.items():
            clock = time.perf_counter()
            chi, closure = closed(
                replace(medium, trapping=photon._replace(redistributed=local_share)), intensity, extra
            )
            wall = time.perf_counter() - clock
            axis, probe = phase_rates(chi, radius, wavenumber)
            rates = closure.rates[:, 0]
            done += 1
            print(
                f"| {name} | {source} | {label} | {rates[0]:.4e} / {rates[1]:.4e} | {axis:.4f} | {probe:.4f} | "
                f"{axis - probe:.4f} | {1e6 * chi.imag[0]:.4f} | {closure.evaluations} | {wall:.1f} |",
                flush=True,
            )
            print(f"closure {done}/{2 * len(cases)} done in {wall:.0f} s", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
