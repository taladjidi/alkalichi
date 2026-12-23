"""Fine-structure mixing 5P3/2 <-> 5P1/2 with ground partners (collision_rates(fine_structure=True)).

Closed forms and limits in physical variables: the 5P1/2 balance of the rate equations, its
collision-dominated limit (detailed balance), the Q = 0 limit (the D2-only chi), the dark-line
sector's invariance and the collision map's trace, isotropy and nuclear-state conservation.
"""

import functools
import math

import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi.ballistic import radial_grid
from alkalichi.basis import build_basis
from alkalichi.constants import BOLTZMANN, CELL_RADIUS, HBAR, ISOTOPES
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import (
    FINE_STRUCTURE_LINE,
    _manifold_coupling,
    build_full_superoperators,
    build_superoperators,
    cross_line_broadening,
    dark_line_sector,
    delta_m_sector,
    fine_structure_complex,
)
from alkalichi.nonlocal_chi import (
    chi_map,
    nonlocal_medium,
)
from alkalichi.pumping import build_pumping_table, build_trapped_table
from alkalichi.rates import self_broadening_rate
from alkalichi.slab import (
    Transport,
)
from alkalichi.susceptibility import (
    _transfer_coefficients,
    check_no_transfer,
    check_transfer_switch,
    class_state,
    collision_rates,
    core_detuning,
    susceptibility,
    transfer_fixed_point,
    transfer_mean_field,
)
from alkalichi.table import build_chi_table
from conftest import OWNER_POWER, OWNER_TEMPERATURE as TEMPERATURE, OWNER_WAIST as WAIST

LINE = "D2"
ISOTOPE = "Rb87"
DETUNING = -2.5e9  # Hz from F2_F3p; the working point of tests/test_transfer.py
VELOCITIES = 13  # Doppler nodes, as tests/test_transfer_radial.py
SECTOR_SIZE = 120  # real coordinates of the D1 + D2 dark-line Delta m = 0 sector: 24 populations + 48 pairs
TABLE_GRID = {
    "intensity_min": 1e3,
    "intensity_max": 1e6,
    "points_per_decade": 1,
}  # W/m^2; nodes 0, 1e3, 1e4, 1e5, 1e6, as tests/test_transfer_radial.py
LOCAL_GRID = radial_grid(64, 25e-3)  # m; as tests/test_transfer_radial.py
NO_TRANSPORT_RATE = 1e5  # s^-1; gamma_c of a Transport at speed 0, any positive value
CLASS_DETUNINGS = (
    0.0,
    -2 * math.pi * 2.5e9,
)  # rad/s; on resonance and at the working point
CLASS_RABIS = (2 * math.pi * 1e6, 2 * math.pi * 3e8)  # rad/s; weak and saturating
BALANCE_RTOL = 1e-10  # 5P1/2 balance against its closed form (rounding of the 120-coordinate solve)
COLLISION_SCALE = 1e6  # factor on Rates.fine_structure of the collision-dominated limit (k_u 2.9e10 s^-1)
WEAK_RTOL = (
    1e-10  # Q = 0 chi against the D2-only basis (rounding of two different solves)
)
MAP_ATOL = 1e-13  # trace, isotropy and nuclear-state checks of fine_structure_complex
EXACT_TOLERANCE = (
    1e-10  # chi_map tolerance of the node check, as tests/test_transfer_radial.py
)
NODE_RTOL = 1e-8  # closed chi at node intensities against tier 1, as tests/test_transfer_radial.py
DEPHASING_RTOL = 1e-14  # cross-line dephasing against its closed form (one product)
# 5P1/2 / 5P3/2 at 150 C, p_5S = 1, Gamma_t = 0: k_d / (Gamma_D1 + k_u), k from
# rates.fine_structure_rates (Q = 7.2e-19 m^2, Rae and Krause 1965: 32986.22 and 29410.89 s^-1) and
# Gamma_D1 = 3.61283e7 s^-1 of the basis (Steck Rb87 D1); the trial design quoted 9.1229e-4
FINITE_DECAY_RATIO = 9.12287e-4
FINITE_DECAY_RTOL = 1e-5  # the 6 digits quoted


@functools.cache
def both_basis():
    """Rb87 D1 + D2 Zeeman basis."""
    return build_basis(ISOTOPE, ("D1", "D2"), "zeeman")


@functools.cache
def fs_sup():
    """Superoperators with the fine structure (dark D1)."""
    return build_superoperators(both_basis(), fine_structure=True)


def fs_rates(transfer: bool = False):
    """collision_rates with the fine structure on, at the owner's waist."""
    return collision_rates(
        both_basis(), LINE, TEMPERATURE, WAIST, fine_structure=True, transfer=transfer
    )


def tier1_kwargs(basis, sup):
    """Tier-1 arguments but rates and intensity."""
    return {
        "basis": basis,
        "sup": sup,
        "line": LINE,
        "delta": core_detuning(basis, DETUNING),
        "mesh": tuple(jnp.asarray(a) for a in doppler_mesh(VELOCITIES)),
    }


def manifold_fractions(field) -> tuple[float, float, float]:
    """(ground, 5P3/2, 5P1/2) fractions of a fine-structure field (ground F, D2 F', D1 F')."""
    field = np.asarray(field)
    return float(field[:2].sum()), float(field[2:-2].sum()), float(field[-2:].sum())


def balance(rates, ground: float) -> float:
    """5P1/2 / 5P3/2 of the rate equations: k_d p_5S / (Gamma_D1 + k_u p_5S + Gamma_t)."""
    down, up = np.asarray(rates.fine_structure)
    decay = both_basis().decay_rate[FINE_STRUCTURE_LINE]
    return down * ground / (decay + up * ground + float(rates.transit))


def class_ratio(rates, rabi: float, detuning: float) -> float:
    """5P1/2 / 5P3/2 of one velocity class's steady state."""
    sup = fs_sup()
    x = class_state(rabi, sup=sup, line=LINE, detuning=detuning, rates=rates)
    _, upper, lower = manifold_fractions(sup.transfer_rows[LINE] @ np.asarray(x))
    return lower / upper


def optical_intensity() -> float:
    """On-axis intensity of the owner's beam, W/m^2."""
    return 2 * OWNER_POWER / (math.pi * WAIST**2)


@pytest.mark.parametrize("rabi", CLASS_RABIS)
@pytest.mark.parametrize("detuning", CLASS_DETUNINGS)
@pytest.mark.parametrize("transit", [False, True])
def test_finite_decay_balance(rabi, detuning, transit):
    """n_1/2 / n_3/2 = k_d / (Gamma_D1 + k_u + Gamma_t) at p_5S = 1, any intensity and detuning (the 5P1/2 rate equation)."""
    rates = fs_rates()
    rates = rates if transit else rates._replace(transit=jnp.asarray(0.0))
    ratio = class_ratio(rates, rabi, detuning)
    assert ratio == pytest.approx(balance(rates, 1.0), rel=BALANCE_RTOL)
    if not transit:
        assert ratio == pytest.approx(FINITE_DECAY_RATIO, rel=FINITE_DECAY_RTOL)


def test_collision_dominated_detailed_balance():
    """Collision-dominated: n_1/2 / n_3/2 tends to (g_1/2 / g_3/2) exp(Delta E / k_B T), within (Gamma_D1 + Gamma_t) / k_u."""
    base = fs_rates()
    rates = base._replace(fine_structure=base.fine_structure * COLLISION_SCALE)
    lines = ISOTOPES[ISOTOPE].lines
    splitting = 2 * math.pi * HBAR * (lines["D2"].frequency - lines["D1"].frequency)
    limit = (
        (2 * 0.5 + 1) / (2 * 1.5 + 1) * math.exp(splitting / (BOLTZMANN * TEMPERATURE))
    )
    ratio = class_ratio(rates, CLASS_RABIS[1], CLASS_DETUNINGS[0])
    decay = both_basis().decay_rate[FINE_STRUCTURE_LINE] + float(rates.transit)
    bound = decay / float(rates.fine_structure[1])
    assert abs(ratio / limit - 1) <= bound
    assert ratio == pytest.approx(balance(rates, 1.0), rel=BALANCE_RTOL)


def test_fixed_point_three_level_balance():
    """At the Doppler-averaged fixed point (transfer on), 5P1/2 / 5P3/2 = k_d p_5S / (Gamma_D1 + k_u p_5S + Gamma_t), p_5S its ground fraction."""
    rates = fs_rates(transfer=True)
    kwargs = tier1_kwargs(both_basis(), fs_sup())
    point = transfer_fixed_point(optical_intensity(), rates=rates, **kwargs)
    assert bool(point.converged)
    closed = rates._replace(transfer_field=point.field)
    ground, _, _ = manifold_fractions(point.field)
    _, upper, lower = manifold_fractions(
        transfer_mean_field(optical_intensity(), rates=closed, **kwargs)
    )
    assert lower / upper == pytest.approx(balance(rates, ground), rel=BALANCE_RTOL)


def tier1_chi(basis, sup, rates, intensity: float) -> complex:
    """Tier-1 chi(I), at the transfer fixed point when the mean field is on."""
    kwargs = tier1_kwargs(basis, sup)
    if rates.transfer_field is not None:
        point = transfer_fixed_point(intensity, rates=rates, **kwargs)
        rates = rates._replace(transfer_field=point.field)
    return complex(susceptibility(intensity, rates=rates, **kwargs))


@pytest.mark.parametrize("transfer", [False, True])
def test_weak_mixing_is_d2_only(transfer):
    """Q = 0: the D1 + D2 chi with zero fine-structure rates is the D2-only chi (the 5P1/2 block decouples and stays empty)."""
    rates = fs_rates(transfer)._replace(fine_structure=jnp.zeros(2))
    d2 = build_basis(ISOTOPE, ("D2",), "zeeman")
    d2_rates = collision_rates(d2, LINE, TEMPERATURE, WAIST, transfer=transfer)
    for intensity in (1e3, optical_intensity()):
        mixed = tier1_chi(both_basis(), fs_sup(), rates, intensity)
        plain = tier1_chi(d2, build_superoperators(d2), d2_rates, intensity)
        assert abs(mixed - plain) <= WEAK_RTOL * abs(plain)


def test_dark_line_sector_is_invariant():
    """No term of a D2-driven Liouvillian feeds the coherences of 5P1/2 with the other manifolds from the kept coordinates."""
    basis = both_basis()
    full = build_full_superoperators(basis, fine_structure=True)
    sector = delta_m_sector(basis)
    kept = np.intersect1d(sector, dark_line_sector(basis, FINE_STRUCTURE_LINE))
    dropped = np.setdiff1d(sector, kept)
    assert kept.size == SECTOR_SIZE == fs_sup().constant.shape[0]
    terms = [
        full.constant,
        full.detuning[LINE],
        full.rabi[LINE],
        full.self_broadening[LINE],
        full.ground_relaxation,
        *full.trapping["D1"],
        *full.trapping["D2"],
        *full.transfer[LINE],
    ]
    for term in terms:
        assert np.all(term[np.ix_(dropped, kept)] == 0)
    assert np.all(full.thermal[dropped] == 0)


def random_density(n: int, seed: int) -> np.ndarray:
    """A random density matrix (n, n)."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    rho = a @ a.conj().T
    return rho / np.trace(rho)


def nuclear_state(basis, members, j, rho) -> np.ndarray:
    """Tr_J of a manifold block of rho, in the uncoupled basis, (2I+1, 2I+1)."""
    coupling = _manifold_coupling(basis, members, j)
    block = coupling.T @ rho[np.ix_(members, members)] @ coupling
    nuclear = int(2 * ISOTOPES[ISOTOPE].nuclear_spin + 1)
    states = block.shape[0] // nuclear
    return block.reshape(states, nuclear, states, nuclear).trace(axis1=0, axis2=2)


def test_fine_structure_map():
    """Trace kept; isotropic 5P3/2 goes to isotropic 5P1/2; the nuclear state (with its coherences) is carried over; optical coherences untouched."""
    basis = both_basis()
    n = basis.energy.size
    lines = ISOTOPES[ISOTOPE].lines
    upper, lower = np.asarray(basis.excited["D2"]), np.asarray(basis.excited["D1"])
    down, up = fine_structure_complex(basis)
    rho = random_density(n, 0)
    for term in (down, up):
        assert abs(np.trace((term @ rho.reshape(-1)).reshape(n, n))) <= MAP_ATOL
    isotropic = np.zeros((n, n))
    isotropic[upper, upper] = 1 / upper.size
    expected = -isotropic
    expected[lower, lower] = 1 / lower.size
    moved = (down @ isotropic.reshape(-1)).reshape(n, n)
    assert np.max(np.abs(moved - expected)) <= MAP_ATOL
    gained = (down @ rho.reshape(-1)).reshape(n, n)
    np.testing.assert_allclose(
        nuclear_state(basis, lower, lines["D1"].excited_j, gained),
        nuclear_state(basis, upper, lines["D2"].excited_j, rho),
        atol=MAP_ATOL,
    )
    optical = np.zeros((n, n), complex)
    optical[basis.ground[0], upper[0]] = 1
    assert np.max(np.abs(down @ optical.reshape(-1))) == 0


def test_cross_line_broadening_lowers_d2_dephasing():
    """With a 5P1/2 fraction p, the D2 optical dephasing is Gamma_self (1 - (1 - k_D1 / k_D2) p) / 2."""
    rates = fs_rates()
    sup = fs_sup()
    lower = 0.2  # 5P1/2 fraction of the field
    field = jnp.asarray([0.5, 0.3, 0, 0, 0, 0, 0.12, 0.08])
    weights = np.asarray(
        _transfer_coefficients(sup, LINE, rates._replace(transfer_field=field))
    )
    gamma = float(rates.self_broadening)
    total = gamma * sup.self_broadening[LINE] + weights[-1] * sup.transfer[LINE][-1]
    lines = ISOTOPES[ISOTOPE].lines
    share = 1 - float(
        self_broadening_rate("D1", lines["D1"], 1.0)
        / self_broadening_rate("D2", lines["D2"], 1.0)
    )
    assert share == cross_line_broadening(ISOTOPE)
    optical = np.flatnonzero(np.diag(sup.self_broadening[LINE]))
    np.testing.assert_allclose(
        np.diag(total)[optical],
        -0.5 * gamma * (1 - share * lower),
        rtol=DEPHASING_RTOL,
    )


def test_fine_structure_refusals():
    """Mismatched switches raise ValueError; the trapped paths raise NotImplementedError."""
    rates = fs_rates()
    d2 = build_basis(ISOTOPE, ("D2",), "zeeman")
    with pytest.raises(ValueError, match="fine structure needs"):
        collision_rates(d2, LINE, TEMPERATURE, WAIST, fine_structure=True)
    with pytest.raises(ValueError, match="driven on"):
        collision_rates(both_basis(), "D1", TEMPERATURE, WAIST, fine_structure=True)
    with pytest.raises(NotImplementedError, match="isotopically pure"):
        collision_rates(
            both_basis(),
            LINE,
            TEMPERATURE,
            WAIST,
            fine_structure=True,
            isotope_fraction=0.5,
        )
    with pytest.raises(ValueError, match="go together"):
        _transfer_coefficients(build_superoperators(both_basis()), LINE, rates)
    with pytest.raises(ValueError, match="go together"):
        _transfer_coefficients(fs_sup(), LINE, rates._replace(fine_structure=None))
    with pytest.raises(ValueError, match="fine_structure needs transfer_field"):
        check_transfer_switch(rates._replace(transfer_field=None))
    with pytest.raises(NotImplementedError, match="fine structure"):
        check_no_transfer(rates, "here")
    with pytest.raises(NotImplementedError):
        build_trapped_table(TEMPERATURE, DETUNING, basis=both_basis(), rates=rates)
    with pytest.raises(NotImplementedError):
        build_chi_table(
            TEMPERATURE,
            WAIST,
            DETUNING,
            basis=both_basis(),
            rates=rates,
            trapping_factor=0.5,
        )


@functools.cache
def fs_table():
    """Pumping table with the fine structure and the transfer, at the owner's transit rate."""
    rates = fs_rates(transfer=True)
    return build_pumping_table(
        TEMPERATURE,
        DETUNING,
        basis=both_basis(),
        rates=rates,
        local_rate=float(rates.transit),
        n_velocity=VELOCITIES,
        **TABLE_GRID,
    )


@pytest.mark.parametrize("method", ["jax", "native"])
def test_fine_structure_radial_nodes_are_tier1(method):
    """Nonlocal untrapped without transport: the closed chi at the node intensities is tier 1's (fine structure and transfer on)."""
    table = fs_table()
    medium = nonlocal_medium(
        LOCAL_GRID, table, Transport(0.0, NO_TRANSPORT_RATE, CELL_RADIUS)
    )
    nodes = table.intensities[1:]
    chi, _ = chi_map(
        medium,
        np.resize(nodes, LOCAL_GRID.r.size),
        tolerance=EXACT_TOLERANCE,
        method=method,
    )
    rates = fs_rates(transfer=True)
    for k, value in enumerate(nodes):
        expected = tier1_chi(both_basis(), fs_sup(), rates, float(value))
        assert abs(complex(np.asarray(chi)[k]) - expected) <= NODE_RTOL * abs(expected)
