"""Tier-2 excitation transfer: the pumping table's TransferTerms and the radial closure of mu(r)."""

import dataclasses
import functools

import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import (
    closures,
    cuda,
    nonlocal_chi,
    pumping,
)
from alkalichi.ballistic import radial_grid
from alkalichi.constants import CELL_RADIUS
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.nonlocal_chi import (
    SOLVE_TOLERANCE,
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
from alkalichi.slab import (
    Transport,
)
from alkalichi.susceptibility import (
    chi_prefactor,
    collision_rates,
    core_detuning,
    dark_transfer_field,
    susceptibility,
    transfer_fixed_point,
)
from alkalichi.table import doppler_tolerance
from conftest import (
    NO_TRANSPORT_RATE,
    OWNER_POWER,
    OWNER_TEMPERATURE as TEMPERATURE,
    OWNER_WAIST as WAIST,
    RADIAL_METHODS,
    gaussian,
    needs_cuda,
    needs_metal,
    needs_native,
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
)  # m; "metal" and "cuda" need 64 radial nodes (leaf of 64)
SLAB_GRID = radial_grid(64, 25e-3)  # m; radial grid of the transported slabs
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
)  # (step in x_1 = P_1 / (P_1 + P_2), factor on the excited populations) of the linearisation check (design_main.md 5 item 9)
LINEARISATION_NODES = (2, 3, 4)  # table nodes 1e4, 1e5, 1e6 W/m^2
LINEARISATION_RTOL = 3e-5  # refined-shift error, max |linear - exact| over max |exact at the reference| per array; 2 x the measured 1.1e-5 (generator, node 4 = 1e6 W/m^2, x_1 +0.2, Y x 1.5 refined by 4; M3 Max, 2026-12-17)
LINEARISATION_ZERO_RTOL = 1e-12  # exact vs table and vs contract_transfer at the reference field, max |a - b| over max |b|; measured 0.0 on all arrays and nodes (same computation), so a floor above rounding, not 10 x measured
LINEARISATION_REFINEMENT = (
    4  # the shift (step and Y - 1) is divided by this for the second-order check
)
LINEARISATION_ORDER_FLOOR = 8  # least error(full) / error(refined); exact second order gives 16, measured minimum 15.7
LINEARISATION_ROUNDING = 1e-13  # error(refined) below which the ratio is rounding; measured minimum 1.5e-12 (trace, node 2), no array skipped
MESH_DETUNING = -0.25e9  # Hz; near resonance, where the default mesh is graded
UNIFORM_VELOCITIES = (
    1407  # classes; the trapezoid's default at MESH_DETUNING (test_table.py)
)
MESH_SHIFTS = ((0.0, 1.0), (0.2, 1.0), (0.0, 1.5))  # as SHIFTS: the reference, x_1, Y
FIELD_ATOL = 1e-10  # mean field per atom (up to 0.7), graded against uniform mesh; measured 2.3e-11 with the 74 classes of MESH_CONTRAST_SHARE (M3 Max, 2026-12-23)
DARK_ATOL = 1e-12  # closed mu of a dark slab against the dark field, per atom; measured 0 native and jax
LOCAL_METHODS = [
    *RADIAL_METHODS,
    pytest.param("metal", marks=needs_metal),
    pytest.param("cuda", marks=needs_cuda),
]


@functools.cache
def rates_on():
    """collision_rates with the transfer on."""
    return collision_rates(production_basis(), LINE, TEMPERATURE, WAIST, transfer=True)


@functools.cache
def transfer_table(use_reflection: bool = True):
    """Pumping table with the transfer at the owner's transit rate (rates_on)."""
    return build_pumping_table(
        TEMPERATURE,
        DETUNING,
        rates=rates_on(),
        local_rate=transit_rate(),
        n_velocity=VELOCITIES,
        use_reflection=use_reflection,
        **TABLE_GRID,
    )


@functools.cache
def mesh_table(n_velocity: int | None):
    """Pumping table with the transfer at MESH_DETUNING on n_velocity uniform classes, or on the default mesh."""
    return build_pumping_table(
        TEMPERATURE,
        MESH_DETUNING,
        rates=rates_on(),
        local_rate=transit_rate(),
        n_velocity=n_velocity,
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
        "rates": rates_on()._replace(transit=transit_rate()),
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
    """Reference (n_levels,), ground F then excited F', with x_1 = P_1 / (P_1 + P_2) moved by step and the excited populations scaled by factor, sum mu kept."""
    ground, excited = reference[:2], reference[2:]
    total = ground.sum() + excited.sum() - factor * excited.sum()
    fraction = ground[0] / ground.sum() + step
    return np.concatenate(
        [total * np.array([fraction, 1 - fraction]), factor * excited]
    )


def _linear_arrays(table, node: int, field: np.ndarray) -> tuple[np.ndarray, ...]:
    """(generator, readout, trace, rows) of a node at a mean field (n_levels,) from contract_transfer."""
    return tuple(np.asarray(a)[node, 0] for a in contract_transfer(table, field[None]))


def _exact_arrays(table, node: int, field: np.ndarray) -> tuple[np.ndarray, ...]:
    """(generator, readout, trace, rows) of a node at a mean field (n_levels,) from the direct elimination, in the table's units."""
    kwargs = _tier1_inputs()
    sup, rates, basis = kwargs["sup"], kwargs["rates"], kwargs["basis"]
    slow, fast = pumping.slow_fast_indices(basis, sup)
    detunings = pumping._class_detunings(
        kwargs["delta"], rates, np.asarray(kwargs["mesh"][0])
    )
    rabi = pumping.rabi_frequency(
        jnp.asarray(table.intensities[node : node + 1]), basis.reduced_dipole[LINE]
    )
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
    weights = np.asarray(kwargs["mesh"][1])
    scale = float(chi_prefactor(rates.density, basis.reduced_dipole[LINE])) * weights
    return (
        np.asarray(direct.generator)[0],
        scale[:, None] * np.asarray(direct.readout)[0],
        np.asarray(direct.trace)[0],
        weights[:, None, None] * np.asarray(direct.fields)[0],
    )


def _table_arrays(table, node: int) -> tuple[np.ndarray, ...]:
    """(generator, readout, trace, rows) of the table at its node, at the reference mean field."""
    return (
        table.generator[node],
        table.readout[node],
        table.trace[node],
        table.transfer.rows[node, 0],
    )


def _relative_gaps(
    first: tuple[np.ndarray, ...],
    second: tuple[np.ndarray, ...],
    scale: tuple[np.ndarray, ...],
) -> list[float]:
    """Per array, max |first - second| over max |scale|."""
    return [
        float(np.max(np.abs(a - b)) / np.max(np.abs(c)))
        for a, b, c in zip(first, second, scale, strict=True)
    ]


def _local_response(table, node: int, field: np.ndarray) -> tuple[complex, np.ndarray]:
    """Chi and mean fields of the node's local populations, -S^-1 source per class, at a mean field (n_levels,)."""
    generator, readout, trace, rows = _linear_arrays(table, node, field)
    source = np.broadcast_to(table.source, readout.shape)[..., None]
    populations = np.linalg.solve(generator, -source)[..., 0]
    populations /= np.einsum("vg,vg->v", trace, populations)[:, None]
    return (
        np.einsum("vg,vg->", readout, populations),
        np.einsum("vlg,vg->l", rows, populations),
    )


@needs_native
@pytest.mark.parametrize("shift", MESH_SHIFTS)
def test_transfer_table_default_mesh(shift):
    """The graded default mesh gives the uniform one's chi and mean fields, at the reference field and, through the derivatives, away from it."""
    graded = mesh_table(None)
    uniform = mesh_table(UNIFORM_VELOCITIES)
    assert graded.n_velocity < uniform.n_velocity // 10
    tolerance = doppler_tolerance(uniform.wavelength)
    for node in LINEARISATION_NODES:
        field = _shifted(uniform.transfer.reference[node], *shift)
        chi, mean = _local_response(graded, node, field)
        expected_chi, expected_mean = _local_response(uniform, node, field)
        assert abs(chi - expected_chi) <= tolerance
        np.testing.assert_allclose(mean, expected_mean, rtol=0, atol=FIELD_ATOL)


def _refined_shift(step: float, factor: float) -> tuple[float, float]:
    """The shift (step, factor) divided by LINEARISATION_REFINEMENT."""
    return step / LINEARISATION_REFINEMENT, 1 + (factor - 1) / LINEARISATION_REFINEMENT


def _linearisation_errors(table, node: int, step: float, factor: float) -> list[float]:
    """Per array, max |linear - exact| over max |exact at the reference field| at a shift."""
    reference = table.transfer.reference[node]
    field = _shifted(reference, step, factor)
    return _relative_gaps(
        _linear_arrays(table, node, field),
        _exact_arrays(table, node, field),
        _exact_arrays(table, node, reference),
    )


@pytest.mark.parametrize("node", LINEARISATION_NODES)
def test_transfer_linearisation_zero_shift(node):
    """At the reference field the direct elimination, the table and contract_transfer agree on all four arrays."""
    table = transfer_table(use_reflection=False)
    assert table.transfer is not None
    reference = table.transfer.reference[node]
    exact = _exact_arrays(table, node, reference)
    linear = _linear_arrays(table, node, reference)
    stored = _table_arrays(table, node)
    assert max(_relative_gaps(exact, stored, stored)) <= LINEARISATION_ZERO_RTOL
    assert max(_relative_gaps(exact, linear, stored)) <= LINEARISATION_ZERO_RTOL


@pytest.mark.parametrize("node", LINEARISATION_NODES)
def test_transfer_linearisation_second_order(node):
    """All four arrays of contract_transfer against the direct elimination at shifted mean fields.

    The error falls by 16 when the shift is divided by 4 (second order: the derivatives are
    exact), and the refined error is small (design_main.md 5 item 9).
    """
    table = transfer_table(use_reflection=False)
    assert table.transfer is not None
    for step, factor in SHIFTS:
        full = _linearisation_errors(table, node, step, factor)
        refined = _linearisation_errors(table, node, *_refined_shift(step, factor))
        assert max(refined) <= LINEARISATION_RTOL
        for coarse, fine in zip(full, refined, strict=True):
            if fine >= LINEARISATION_ROUNDING:
                assert coarse / fine >= LINEARISATION_ORDER_FLOOR


@pytest.mark.parametrize("method", RADIAL_METHODS)
def test_transfer_dark_slab_is_dark(method):
    """Without light every transfer node closes on the dark field in one solve (on a radial grid every pixel is on the window)."""
    table = transfer_table()
    medium = nonlocal_medium(SLAB_GRID, table, default_transport(table))
    _, state = chi_map(medium, np.zeros(SLAB_GRID.r.size), method=method)
    assert state.transfer is not None
    assert state.transfer.iterations == 1
    weight = doppler_mesh(VELOCITIES)[1].sum()  # the table's raw Doppler weights
    dark = weight * np.asarray(dark_transfer_field(production_basis(), LINE))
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
                nonlocal_chi._library_intensities(library, intensity)[0],
                None,
                SOLVE_TOLERANCE,
                library,
            )
    assert state.transfer is None
    np.testing.assert_array_equal(np.asarray(chi), np.asarray(expected))


@needs_cuda
def test_device_beam_of_a_transfer_slab_gives_the_host_chi_on_the_device():
    table = transfer_table()
    medium = nonlocal_medium(SLAB_GRID, table, default_transport(table))
    intensity = np.asarray(beam(SLAB_GRID))
    host, _ = chi_map(medium, intensity, method="cuda")
    chi, state = chi_map(medium, cuda.DeviceArray.from_host(intensity), method="cuda")
    assert state.transfer is not None
    assert isinstance(chi, cuda.DeviceArray)
    np.testing.assert_array_equal(np.asarray(chi), np.asarray(host))


def test_transfer_closure_limit_raises(monkeypatch):
    """A closure that does not converge in TRANSFER_CLOSURE_ITERATIONS slab solves raises RuntimeError."""
    monkeypatch.setattr(closures, "TRANSFER_CLOSURE_ITERATIONS", 1)
    table = transfer_table()
    medium = nonlocal_medium(SLAB_GRID, table, default_transport(table))
    with pytest.raises(RuntimeError, match="excitation-transfer closure"):
        chi_map(medium, beam(SLAB_GRID), method="jax")


def test_transfer_refusals(monkeypatch):
    """Trapping, fine intensities and two-beam tables refuse the transfer, naming the opt-out."""
    table = transfer_table()
    transport = default_transport(table)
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
