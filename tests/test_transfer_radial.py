"""Tier-2 excitation transfer: the pumping table's TransferTerms and the radial closure of mu(r)."""

import dataclasses
import functools

import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import native, nonlocal_chi, pumping
from alkalichi.ballistic import plane_grid, radial_grid
from alkalichi.constants import CELL_RADIUS
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.nonlocal_chi import (
    SOLVE_TOLERANCE,
    TRANSFER_CLOSURE_ITERATIONS,
    TRANSFER_CLOSURE_SHARE,
    Transport,
    chi_map,
    default_transport,
    nonlocal_medium,
)
from alkalichi.pumping import (
    build_pumping_table,
    build_two_beam_table,
    contract_transfer,
    production_basis,
)
from alkalichi.susceptibility import (
    collision_rates,
    core_detuning,
    dark_transfer_field,
    susceptibility,
    transfer_fixed_point,
)
from conftest import (
    OWNER_POWER,
    OWNER_TEMPERATURE as TEMPERATURE,
    OWNER_WAIST as WAIST,
    gaussian,
    needs_metal,
    transit_rate,
)

LINE = "D2"
DETUNING = -2.5e9  # Hz from F2_F3p; the working point of tests/test_transfer.py
VELOCITIES = 13  # Doppler nodes; their weights sum to 1 + 1e-4
TABLE_GRID = {
    "intensity_min": 1e3,
    "intensity_max": 1e6,
    "points_per_decade": 1,
}  # W/m^2; nodes 0, 1e3, 1e4, 1e5, 1e6
LOCAL_GRID = radial_grid(
    64, 25e-3
)  # m; in-cell pixels each a transfer node (TRANSFER_NODES); "metal" needs 64 radial nodes (leaf of 64)
SLAB_GRID = radial_grid(64, 25e-3)  # m; radial grid of the transported slabs
NO_TRANSPORT_RATE = 1e5  # s^-1; gamma_c of a Transport at speed 0, any positive value
EXACT_TOLERANCE = 1e-10  # chi_map tolerance of the exact-limit check
NODE_RTOL = 1e-8  # closed chi at node intensities against tier 1 (design_main.md 5 item 8); measured 6.8e-12 native, 6.6e-12 jax (M3 Max, 2026-12-16)
LOCAL_SHARE = 1e-5  # local limit at SOLVE_TOLERANCE: max |chi - tier 1| over max |chi - chi(0)| (brief); measured 1.2e-8 native, 3.6e-9 jax, 7.1e-9 metal
SHIFTS = (
    (0.2, 1.0),
    (-0.2, 1.0),
    (0.0, 1.5),
    (0.0, 0.5),
    (0.2, 1.5),
    (-0.2, 0.5),
)  # (step in x_1 = P_1 / (P_1 + P_2), factor on Y) of the linearisation check (design_main.md 5 item 9)
LINEARISATION_NODES = (2, 3, 4)  # table nodes 1e4, 1e5, 1e6 W/m^2
LINEARISATION_RTOL = 1e-2  # max |G(mu) - G_lin(mu)| over max |G(mu) - G(mu*)|; measured 8.4e-3 at 1e6 W/m^2 (x_1 -0.2, Y x 0.5), 5.9e-3 at 1e5, 1.6e-3 at 1e4: second order, not design_main's 7e-5 estimate
DARK_ATOL = 1e-12  # closed mu of a dark slab against the dark field, per atom; measured 0 native and jax
SWITCHES = (
    "excitation_transfer",
    "excited_elastic",
    "ground_depolarisation",
)  # Rates fields of the three transfer rates (design_main.md 5 item 10)
RADIAL_METHODS = [
    pytest.param(
        "native",
        marks=pytest.mark.skipif(
            not native.available(), reason="native extension not built"
        ),
    ),
    "jax",
]  # chi_map solvers of a radial grid (test_nonlocal_chi.py)
LOCAL_METHODS = [*RADIAL_METHODS, pytest.param("metal", marks=needs_metal)]


@functools.cache
def transfer_rates(switch: str | None = None):
    """collision_rates with the transfer on; with a switch, that rate alone."""
    rates = collision_rates(production_basis(), LINE, TEMPERATURE, WAIST, transfer=True)
    if switch is None:
        return rates
    else:
        alone = {name: 0.0 for name in SWITCHES if name != switch}
        return rates._replace(**alone)


@functools.cache
def transfer_table(switch: str | None = None, use_reflection: bool = True):
    """Pumping table with the transfer at the owner's transit rate (transfer_rates)."""
    return build_pumping_table(
        TEMPERATURE,
        DETUNING,
        rates=transfer_rates(switch),
        local_rate=transit_rate(),
        n_velocity=VELOCITIES,
        use_reflection=use_reflection,
        **TABLE_GRID,
    )


@functools.cache
def _tier1_inputs() -> dict:
    """Arguments of the tier-1 transfer susceptibility at the table's transit rate."""
    basis = production_basis()
    return {
        "basis": basis,
        "sup": build_superoperators(basis),
        "line": LINE,
        "delta": core_detuning(basis, DETUNING),
        "rates": transfer_rates()._replace(transit=transit_rate()),
        "mesh": tuple(jnp.asarray(a) for a in doppler_mesh(VELOCITIES)),
    }


@functools.cache
def tier1(intensity: float) -> complex:
    """Tier-1 chi(I) with the transfer at its fixed point mu*(I)."""
    kwargs = _tier1_inputs()
    point = transfer_fixed_point(intensity, **kwargs)
    rates = kwargs["rates"]._replace(transfer_field=point.field)
    return complex(susceptibility(intensity, **{**kwargs, "rates": rates}))


def local_medium(table):
    """The table's medium on LOCAL_GRID without transport, and node intensities cycling on its pixels."""
    medium = nonlocal_medium(
        LOCAL_GRID, table, Transport(0.0, NO_TRANSPORT_RATE, CELL_RADIUS)
    )
    return medium, np.resize(table.intensities[1:], LOCAL_GRID.r.size)


def beam(grid) -> np.ndarray:
    """The owner's 5 W beam on a radial grid, W/m^2."""
    return gaussian(grid.r, OWNER_POWER, WAIST)


def local_error(method: str, tolerance: float) -> tuple[float, float]:
    """Largest relative and delta-chi-scaled errors of the closed chi against tier 1 on the in-cell pixels."""
    medium, intensity = local_medium(transfer_table())
    chi, _ = chi_map(medium, intensity, tolerance=tolerance, method=method)
    inside = LOCAL_GRID.r < CELL_RADIUS
    expected = np.array([tier1(float(i)) for i in intensity[inside]])
    error = np.abs(np.asarray(chi)[inside] - expected)
    return (
        float(np.max(error / np.abs(expected))),
        float(np.max(error) / np.max(np.abs(expected - medium.chi_zero))),
    )


@pytest.mark.parametrize("method", RADIAL_METHODS)
def test_transfer_radial_nodes_are_tier1(method):
    """At node intensities without transport the closure gives the tier-1 transfer chi (design_main.md 5 item 8)."""
    relative, _ = local_error(method, EXACT_TOLERANCE)
    assert relative <= NODE_RTOL


@pytest.mark.parametrize("method", LOCAL_METHODS)
def test_transfer_radial_local_limit(method):
    """Transport speed 0 at chi_map's default tolerance: each node radius is tier 1 at its intensity."""
    _, share = local_error(method, SOLVE_TOLERANCE)
    assert share <= LOCAL_SHARE


def _shifted(reference: np.ndarray, step: float, factor: float) -> np.ndarray:
    """Reference (2, n_F) with x_1 = P_1 / sum P moved by step and Y scaled by factor, sum mu kept."""
    ground, excited = reference
    total = ground.sum() + excited.sum() - factor * excited.sum()
    fraction = ground[0] / ground.sum() + step
    return np.stack([total * np.array([fraction, 1 - fraction]), factor * excited])


@pytest.mark.parametrize("node", LINEARISATION_NODES)
def test_transfer_linearisation_bound(node):
    """S from TransferTerms against the direct elimination at shifted mean fields (design_main.md 5 item 9)."""
    table = transfer_table(use_reflection=False)
    assert table.transfer is not None
    kwargs = _tier1_inputs()
    sup, rates = kwargs["sup"], kwargs["rates"]
    basis = kwargs["basis"]
    slow, fast = pumping.slow_fast_indices(basis, sup)
    detunings = pumping._class_detunings(
        kwargs["delta"], rates, np.asarray(kwargs["mesh"][0])
    )
    rabi = pumping.rabi_frequency(
        jnp.asarray(table.intensities[node : node + 1]), basis.reduced_dipole[LINE]
    )
    reference = table.transfer.reference[node]
    ratios = []
    for step, factor in SHIFTS:
        field = _shifted(reference, step, factor)
        linear = np.asarray(contract_transfer(table, field[None])[0])[node, 0]
        _, (_, direct) = pumping._transfer_map(
            rabi,
            jnp.asarray(np.stack([field, field])),
            detunings=detunings,
            sup=sup,
            rates=rates,
            line=LINE,
            slow=tuple(slow.tolist()),
            fast=tuple(fast.tolist()),
        )
        exact = np.asarray(direct.generator)[0]
        moved = np.max(np.abs(exact - table.generator[node]))
        ratios.append(np.max(np.abs(linear - exact)) / moved)
    assert max(ratios) <= LINEARISATION_RTOL


@pytest.mark.parametrize("switch", SWITCHES)
def test_transfer_switch_alone_converges(switch):
    """Each transfer rate alone builds a table whose radial closure converges (design_main.md 5 item 10)."""
    table = transfer_table(switch)
    medium = nonlocal_medium(SLAB_GRID, table, default_transport(table))
    _, state = chi_map(medium, beam(SLAB_GRID), method="jax")
    assert state.transfer is not None
    assert state.transfer.change <= TRANSFER_CLOSURE_SHARE * SOLVE_TOLERANCE
    assert state.transfer.iterations < TRANSFER_CLOSURE_ITERATIONS


@pytest.mark.parametrize("method", RADIAL_METHODS)
def test_transfer_dark_slab_is_dark(method):
    """Without light every transfer node closes on the dark field in one solve (on a radial grid every pixel is on the window)."""
    table = transfer_table()
    medium = nonlocal_medium(SLAB_GRID, table, default_transport(table))
    _, state = chi_map(medium, np.zeros(SLAB_GRID.r.size), method=method)
    assert state.transfer is not None
    assert state.transfer.iterations == 1
    weight = doppler_mesh(VELOCITIES)[1].sum()  # the table's raw Doppler weights
    dark = weight * np.asarray(dark_transfer_field(production_basis()))
    np.testing.assert_allclose(
        state.transfer.field,
        np.broadcast_to(dark, state.transfer.field.shape),
        rtol=0,
        atol=DARK_ATOL,
    )


@pytest.mark.parametrize("method", RADIAL_METHODS)
def test_transfer_radial_warm_start(method):
    """A slab started from the last one's state takes its mean fields and closes in fewer solves."""
    table = transfer_table()
    medium = nonlocal_medium(SLAB_GRID, table, default_transport(table))
    _, cold = chi_map(medium, beam(SLAB_GRID), method=method)
    _, warm = chi_map(medium, beam(SLAB_GRID), initial=cold.restart(), method=method)
    assert cold.transfer is not None and warm.transfer is not None
    assert warm.transfer.iterations < cold.transfer.iterations


@pytest.mark.parametrize("method", RADIAL_METHODS)
def test_transfer_radial_off_bit_identical(method):
    """Without the transfer the table has no TransferTerms and chi_map is the plain library or JAX solve, bit for bit."""
    table = dataclasses.replace(transfer_table(), transfer=None)
    medium = nonlocal_medium(SLAB_GRID, table, default_transport(table))
    intensity = beam(SLAB_GRID)
    chi, state = chi_map(medium, intensity, method=method)
    plain = nonlocal_medium(SLAB_GRID, table, default_transport(table))
    match method:
        case "jax":
            expected, _ = nonlocal_chi._jax_chi_map(
                plain, jnp.asarray(intensity), None, SOLVE_TOLERANCE
            )
        case library:
            expected, _ = nonlocal_chi._native_chi_map(
                plain,
                nonlocal_chi._library_intensity(intensity, library),
                None,
                SOLVE_TOLERANCE,
                library,
            )
    assert state.transfer is None
    np.testing.assert_array_equal(np.asarray(chi), np.asarray(expected))


def test_transfer_closure_limit_raises(monkeypatch):
    """A closure that does not converge in TRANSFER_CLOSURE_ITERATIONS slab solves raises RuntimeError."""
    monkeypatch.setattr(nonlocal_chi, "TRANSFER_CLOSURE_ITERATIONS", 1)
    table = transfer_table()
    medium = nonlocal_medium(SLAB_GRID, table, default_transport(table))
    with pytest.raises(RuntimeError, match="excitation-transfer closure"):
        chi_map(medium, beam(SLAB_GRID), method="jax")


def test_transfer_refusals(monkeypatch):
    """Plane grids, trapping, fine intensities and two-beam tables refuse the transfer, naming the opt-out."""
    table = transfer_table()
    transport = default_transport(table)
    axis = np.linspace(-1e-3, 1e-3, 4)
    with pytest.raises(NotImplementedError, match=r"transfer=False"):
        nonlocal_medium(plane_grid(axis, axis, CELL_RADIUS), table, transport)
    with pytest.raises(NotImplementedError, match=r"transfer=False"):
        nonlocal_medium(SLAB_GRID, table, transport, trapping=object())
    medium = nonlocal_medium(SLAB_GRID, table, transport)
    with pytest.raises(NotImplementedError, match=r"transfer=False"):
        chi_map(medium, np.zeros(2 * SLAB_GRID.r.size), method="jax")
    monkeypatch.setattr(
        pumping, "collision_rates", functools.partial(collision_rates, transfer=True)
    )
    with pytest.raises(NotImplementedError, match=r"transfer=False"):
        build_two_beam_table(TEMPERATURE, DETUNING, DETUNING, cache=False)
