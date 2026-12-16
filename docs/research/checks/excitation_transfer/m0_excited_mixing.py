"""M0 audit: how far chi moves if resonance collisions also mix the excited sublevels.

Not in the model: Gamma_self only dephases the optical coherences. Here an upper-bound mixing
term is added to the constant superoperator, at rate g = s * Gamma_self:
    L[rho] = g * sum_G (P_G Tr(P_G rho) / n_G - P_G rho P_G)
with G = the whole excited manifold ("all": populations equalised over every F', m) or each F'
apart ("per F'": Zeeman depolarisation only). The real collision leaves the nuclear spin alone,
so "all" overstates it.

Working point: 150 C, -2.5 GHz from F2_F3p, w 2.23 mm (tier 1), 5 W radial slab (tier 2).
"""

import dataclasses

import numpy as np

from alkalichi import liouvillian
from alkalichi.ballistic import radial_grid
from alkalichi.basis import build_basis
from alkalichi.doppler import doppler_mesh
from alkalichi.nonlocal_chi import chi_map, default_transport, nonlocal_medium
from alkalichi.pumping import build_pumping_table
from alkalichi.susceptibility import collision_rates, core_detuning, susceptibility
from alkalichi.table import build_chi_table, interpolate_chi

TEMPERATURE = 423.15  # K; owner working point
WAIST = 2.23e-3  # m; owner working point
DETUNING = -2.5e9  # Hz from F2_F3p; owner working point
POWER = 5.0  # W; owner working point
INTENSITY = np.array([1e3, 1e4, 1e5, 6.4e5])  # W/m^2; up to the 5 W peak
POINTS_PER_DECADE = 32  # as m0_tier1_sensitivity.py
SCALES = (0.25, 0.5, 1.0)  # mixing rate over Gamma_self
NODES, RADIUS = 2048, 16e-3  # radial grid, as NLSE
CHECK_INTENSITY = 1e5  # W/m^2; where the table is checked against the direct solve
CHECK_VELOCITIES = 801  # Doppler nodes of the direct solve
CHECK_TOLERANCE = 2e-3  # relative; table interpolation error


def mixing_complex(basis, groups):
    """Complex superoperator of unit-rate mixing inside each group of level indices."""
    n = len(basis.labels)
    mix = np.zeros((n * n, n * n), dtype=complex)
    for group in groups:
        for i in group:
            for j in group:
                mix[i * n + j, i * n + j] -= 1.0
            for k in group:
                mix[i * n + i, k * n + k] += 1.0 / len(group)
    return mix


def mixed_basis(mixing_of, rate):
    """A fresh basis whose cached superoperators carry the mixing term at the given rate."""
    basis = build_basis("Rb87", ("D2",), "zeeman")
    full = liouvillian.build_full_superoperators(basis)
    keep = liouvillian.polarisation_sector(basis, dict(full.axes))
    v, w = liouvillian.hermitian_maps(len(basis.labels))
    mix = liouvillian.to_real(mixing_of(basis), v, w)[np.ix_(keep, keep)]
    sup = liouvillian.build_superoperators(basis)
    assert mix.shape == sup.constant.shape
    sup = dataclasses.replace(sup, constant=sup.constant + rate * mix)
    liouvillian._SUPEROPERATORS[id(basis)] = (basis, sup)
    return basis, sup


def all_excited(basis):
    return mixing_complex(basis, [list(basis.excited["D2"])])


def per_level(basis):
    levels = sorted({basis.labels[i].f for i in basis.excited["D2"]})
    groups = [[i for i in basis.excited["D2"] if basis.labels[i].f == f] for f in levels]
    return mixing_complex(basis, groups)


def tier_one(basis):
    table = build_chi_table(
        TEMPERATURE, WAIST, DETUNING, points_per_decade=POINTS_PER_DECADE, basis=basis
    )
    chi = interpolate_chi(table, INTENSITY)
    return (chi - table.chi_zero).real, chi.imag, table


def tier_two(basis):
    table = build_pumping_table(TEMPERATURE, DETUNING, basis=basis)
    grid = radial_grid(NODES, RADIUS)
    medium = nonlocal_medium(grid, table, default_transport(table))
    intensity = 2 * POWER / (np.pi * WAIST**2) * np.exp(-2 * grid.r**2 / WAIST**2)
    chi = np.asarray(chi_map(medium, intensity)[0])
    dark = np.asarray(chi_map(medium, np.zeros_like(intensity))[0])
    nodes = [int(np.argmin(np.abs(grid.r - r))) for r in (0.0, WAIST)]
    return (chi - dark)[nodes]


def check_direct(basis, sup, table, rates):
    """The table of a mixed basis must match the dense direct solve with the same superoperators."""
    direct = susceptibility(
        CHECK_INTENSITY,
        basis=basis,
        sup=sup,
        line="D2",
        delta=core_detuning(basis, DETUNING),
        rates=rates,
        mesh=doppler_mesh(CHECK_VELOCITIES),
    )
    tabulated = interpolate_chi(table, np.array([CHECK_INTENSITY]))[0]
    error = abs(complex(direct) - complex(tabulated)) / abs(complex(direct) - complex(table.chi_zero))
    print(f"table vs direct solve at {CHECK_INTENSITY:.0e} W/m^2: {error:.1e} of chi_NL")
    assert error < CHECK_TOLERANCE, error


def main():
    plain, _ = mixed_basis(all_excited, 0.0)
    rates = collision_rates(plain, "D2", TEMPERATURE, WAIST)
    gamma_self = float(rates.self_broadening)
    base_index, base_absorption, _ = tier_one(plain)
    base_slab = tier_two(plain)
    print("Gamma_self =", gamma_self, "rad/s; base Re chi_NL:", base_index, "slab:", base_slab)
    print("variant | tier-1 Re chi_NL ratio at", INTENSITY, "| Im chi ratio | tier-2 Re ratio r=0, w")
    for label, mixing_of in (("all", all_excited), ("per F'", per_level)):
        for scale in SCALES:
            basis, sup = mixed_basis(mixing_of, scale * gamma_self)
            index, absorption, table = tier_one(basis)
            slab = tier_two(basis)
            print(
                f"{label:7s} x{scale:4.2f} | "
                + " ".join(f"{r:6.3f}" for r in index / base_index)
                + " | "
                + " ".join(f"{r:6.3f}" for r in absorption / base_absorption)
                + " | "
                + " ".join(f"{r:6.3f}" for r in slab.real / base_slab.real),
                flush=True,
            )
            if scale == SCALES[-1]:
                check_direct(basis, sup, table, rates)


if __name__ == "__main__":
    main()
