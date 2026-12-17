"""Per-pixel term weights of the slab kernels (AK_DEFECT_WEIGHTS) and the excitation-transfer closure on them."""

import dataclasses

import numpy as np
import pytest
from alkalichi import native, nonlocal_chi, pumping
from alkalichi.ballistic import plane_grid, radial_grid
from alkalichi.constants import CELL_RADIUS
from alkalichi.doppler import doppler_mesh
from alkalichi.nonlocal_chi import (
    SOLVE_TOLERANCE,
    TRANSFER_CLOSURE_SHARE,
    Transport,
    chi_map,
    default_transport,
    nonlocal_medium,
)
from alkalichi.pumping import build_pumping_table
from alkalichi.susceptibility import collision_rates, dark_transfer_field
from conftest import (
    ATOM_RESONANCE,
    OWNER_POWER,
    OWNER_TEMPERATURE as T_OWNER,
    OWNER_WAIST as WAIST,
    OWNER_WINDOW_WIDTH,
    SYNTHETIC_THERMAL,
    SYNTHETIC_TOLERANCE,
    SYNTHETIC_TRACE,
    gaussian,
    lab_detuning,
    synthetic_case,
    transit_rate,
)
from test_transfer import (
    EXACT_TOLERANCE,
    LINE,
    NO_TRANSPORT_RATE,
    RADIAL_CLOSED_FORM_RTOL,
    RADIAL_ITERATED_ATOL,
    TWO_LEVEL_INTENSITY,
    TWO_LEVEL_START_FACTOR,
    TWO_LEVEL_TOP,
    TWO_LEVEL_TRANSFER,
    TWO_LEVEL_VELOCITIES,
    two_level_closed_form,
    two_level_superoperators,
)
from test_transfer_radial import SLAB_GRID, beam, transfer_table

pytestmark = pytest.mark.skipif(
    not native.available(), reason="native extension not built"
)

SEED = 20261217  # random packed vectors, readouts and slope weights
WEIGHTS_ULP = 1  # one term at (1 - t, t) against node interpolation, in ulp of the larger; measured 0 (apply and solve, M3 Max 2026-12-17)
SYNTHETIC_RESTARTS = 20  # restarts of the synthetic solves
SLOPE_TERMS = 2  # slope terms of the off-window check beside its one base
PLANE_POINTS = 64  # pixels per side of the plane window against the radial slab (test_nonlocal_chi.py)
RADIAL_REFERENCE = radial_grid(
    1024, 25e-3
)  # m; radial grid the plane window is compared with
PLANE_RADIAL_RTOL = 4e-3  # max |d chi_plane - d chi_radial| / max |d chi_radial| on TABLE_GRID's 5 nodes; measured 3.15e-3 off and 2.95e-3 on, native, 3.24e-3 and 2.95e-3 jax (M3 Max 2026-12-17)
TRANSFER_SLACK = 1.1  # the transfer's plane-radial difference over that without it, at most (measured 0.94 native, 0.91 jax)
TWO_LEVEL_AXIS = np.linspace(
    -6e-3, 6e-3, 8
)  # m; plane window of the two-level slab, every pixel in the cell


def _synthetic_slab(case, generator, **keywords) -> int:
    return native.slab_create(
        np.asarray(case["mask"]), np.asarray(case["multiplier"]), case["rate"],
        np.asarray(case["intensities"]), generator, np.asarray(case["outside"]),
        case["window_shape"], case["offset"], **keywords,
    )  # fmt: skip


def _ulp(a: np.ndarray, b: np.ndarray) -> float:
    """Largest |a - b| in ulp of the larger magnitude, elementwise."""
    return float(np.max(np.abs(a - b) / np.spacing(np.maximum(np.abs(a), np.abs(b)))))


def test_one_term_weights_are_node_interpolation():
    """One base at weights (1 - t, t) of the node lookup is the one-axis slab: apply and solve to WEIGHTS_ULP."""
    case = synthetic_case()
    nodes = np.asarray(case["nodes"])
    plain = _synthetic_slab(case, nodes)
    weighted = _synthetic_slab(case, nodes[:, None], n_base=1)
    rng = np.random.default_rng(SEED)
    try:
        intensity = case["intensity"]
        native.slab_prepare(plain, case["tau"], intensity)
        index, t = native.slab_interpolation(plain)
        weights = np.stack([intensity, 1 - t, t])
        native.slab_prepare(weighted, case["tau"], weights)
        flat, held = native.slab_interpolation(weighted)
        np.testing.assert_array_equal(flat, index)
        np.testing.assert_array_equal(held, np.stack([t, 1 - t, t]))
        shape = native.slab_shape(plain)
        for velocity in range(shape.n_velocity):
            y = rng.standard_normal((shape.n_ground, shape.pixels))
            expected, _ = native.slab_apply(plain, velocity, y)
            got, _ = native.slab_apply(weighted, velocity, y)
            assert _ulp(got, expected) <= WEIGHTS_ULP
        tables = (shape.n_nodes, shape.n_velocity, shape.n_ground)
        readout = rng.standard_normal(tables) + 1j * rng.standard_normal(tables)
        trace = rng.uniform(*SYNTHETIC_TRACE, tables)
        thermal = rng.uniform(*SYNTHETIC_THERMAL, shape.n_ground)
        numbers = (
            SYNTHETIC_TOLERANCE,
            nonlocal_chi.KRYLOV_DIMENSION,
            SYNTHETIC_RESTARTS,
        )
        expected = native.slab_solve(
            plain, intensity, thermal, readout, trace, *numbers
        )
        got = native.slab_solve(
            weighted, weights, thermal, readout[:, None], trace[:, None], *numbers
        )
        assert _ulp(got.chi, expected.chi) <= WEIGHTS_ULP
        assert _ulp(got.deviation, expected.deviation) <= WEIGHTS_ULP
    finally:
        native.slab_destroy(plain)
        native.slab_destroy(weighted)


def _off_window(case, pixels: int) -> np.ndarray:
    """Whether each mask pixel (row-major on the box) is off the window."""
    box = np.flatnonzero(np.asarray(case["mask"]).ravel())
    x, y = np.unravel_index(box, np.asarray(case["mask"]).shape)
    (wx, wy), (ox, oy) = case["window_shape"], case["offset"]
    inside = (x >= ox) & (x < ox + wx) & (y >= oy) & (y < oy + wy)
    assert inside.any() and not inside.all() and box.size == pixels
    return ~inside


def test_off_window_pixels_are_dark():
    """Off the window a weighted slab takes S0 whatever its weights: A M y of y off the window is the one-axis slab's, bit for bit."""
    case = synthetic_case()
    nodes = np.asarray(case["nodes"])
    rng = np.random.default_rng(SEED)
    slopes = rng.standard_normal((nodes.shape[0], SLOPE_TERMS, *nodes.shape[1:]))
    plain = _synthetic_slab(case, nodes)
    weighted = _synthetic_slab(
        case, np.concatenate([nodes[:, None], slopes], axis=1), n_base=1
    )
    try:
        native.slab_prepare(plain, case["tau"], case["intensity"])
        _, t = native.slab_interpolation(plain)
        slope_weights = rng.standard_normal((2 * SLOPE_TERMS, *t.shape))
        weights = np.concatenate([case["intensity"][None], [1 - t, t], slope_weights])
        native.slab_prepare(weighted, case["tau"], weights)
        shape = native.slab_shape(plain)
        off = _off_window(case, shape.pixels)
        for velocity in range(shape.n_velocity):
            y = rng.standard_normal((shape.n_ground, shape.pixels)) * off
            expected, _ = native.slab_apply(plain, velocity, y)
            got, _ = native.slab_apply(weighted, velocity, y)
            np.testing.assert_array_equal(got, expected)
            on = rng.standard_normal((shape.n_ground, shape.pixels)) * ~off
            assert not np.array_equal(  # the window's weights are read
                native.slab_apply(weighted, velocity, on)[0],
                native.slab_apply(plain, velocity, on)[0],
            )
    finally:
        native.slab_destroy(plain)
        native.slab_destroy(weighted)


@pytest.mark.parametrize("method", ["native", "jax"])
def test_weights_closure_is_the_node_closure(method):
    """On a radial slab whose in-cell pixels are all transfer nodes, the per-pixel closure is the per-node one within the closure tolerance."""
    table = transfer_table()
    transport = default_transport(table)
    intensity = beam(SLAB_GRID)
    _, state = chi_map(
        nonlocal_medium(SLAB_GRID, table, transport), intensity, method=method
    )
    pixels = nonlocal_chi._transfer_pixels(SLAB_GRID.r, transport.cell_radius)
    assert np.array_equal(pixels, np.flatnonzero(SLAB_GRID.r < transport.cell_radius))
    _, reference = nonlocal_chi._transfer_closure(
        nonlocal_medium(SLAB_GRID, table, transport),
        intensity,
        (None, SOLVE_TOLERANCE),
        method,
        (nonlocal_chi._transfer_node_step, pixels),
    )
    assert state.transfer is not None and reference.transfer is not None
    np.testing.assert_array_equal(state.transfer.radius, reference.transfer.radius)
    np.testing.assert_allclose(
        state.transfer.field,
        reference.transfer.field,
        rtol=0,
        atol=TRANSFER_CLOSURE_SHARE * SOLVE_TOLERANCE,
    )


def _plane_radial_difference(table, method: str) -> float:
    """The relative plane-radial difference max |d chi_plane - d chi_radial| / max |d chi_radial| of the 5 W beam, d chi = chi - chi(I = 0)."""
    transport = default_transport(table)
    x = (np.arange(PLANE_POINTS) - (PLANE_POINTS - 1) / 2) * (
        OWNER_WINDOW_WIDTH / PLANE_POINTS
    )
    radius = np.hypot(x[:, None], x[None, :])
    plane = nonlocal_medium(plane_grid(x, x, CELL_RADIUS), table, transport)
    radial = nonlocal_medium(RADIAL_REFERENCE, table, transport)
    nodes = RADIAL_REFERENCE.r
    reference = np.asarray(
        chi_map(radial, gaussian(nodes, OWNER_POWER, WAIST), method="native")[0]
    ) - np.asarray(chi_map(radial, np.zeros(nodes.size), method="native")[0])
    on_window = np.interp(radius, nodes, reference.real) + 1j * np.interp(
        radius, nodes, reference.imag
    )
    lit = np.asarray(
        chi_map(plane, gaussian(radius, OWNER_POWER, WAIST), method=method)[0]
    )
    dark = np.asarray(chi_map(plane, np.zeros(radius.shape), method=method)[0])
    return float(np.max(np.abs(lit - dark - on_window)) / np.max(np.abs(reference)))


@pytest.mark.parametrize("method", ["native", "jax"])
def test_plane_window_matches_the_radial_slab(method):
    """A round beam on a plane window closes to the radial slab within the grids' own difference (measured without the transfer)."""
    table = transfer_table()
    without = _plane_radial_difference(
        dataclasses.replace(table, transfer=None), method
    )
    with_transfer = _plane_radial_difference(table, method)
    assert with_transfer <= PLANE_RADIAL_RTOL
    assert with_transfer <= TRANSFER_SLACK * without


@pytest.mark.parametrize("method", ["native", "jax"])
def test_two_level_plane_closed_form(two_level, monkeypatch, method):
    """A uniform beam on a plane window without transport closes mu on the two-level closed form at every pixel (test_two_level_radial_closed_form).

    The second solve starts 50 % off and must iterate back to the closed form.
    """
    sup = two_level_superoperators(two_level)
    monkeypatch.setattr(pumping, "_superoperators", lambda basis: sup)
    local_rate = transit_rate()
    off = collision_rates(two_level, LINE, T_OWNER, WAIST)._replace(
        transit=local_rate, ground_relaxation=0.0
    )
    rates = off._replace(
        excitation_transfer=TWO_LEVEL_TRANSFER * two_level.decay_rate[LINE],
        transfer_field=dark_transfer_field(two_level),
    )
    table = build_pumping_table(
        T_OWNER,
        lab_detuning(two_level, ATOM_RESONANCE),
        basis=two_level,
        rates=rates,
        local_rate=local_rate,
        intensity_min=TWO_LEVEL_INTENSITY,
        intensity_max=TWO_LEVEL_TOP * TWO_LEVEL_INTENSITY,
        points_per_decade=1,
        n_velocity=TWO_LEVEL_VELOCITIES,
    )
    grid = plane_grid(TWO_LEVEL_AXIS, TWO_LEVEL_AXIS, CELL_RADIUS)
    medium = nonlocal_medium(
        grid, table, Transport(0.0, NO_TRANSPORT_RATE, CELL_RADIUS)
    )
    intensity = np.full((TWO_LEVEL_AXIS.size,) * 2, TWO_LEVEL_INTENSITY)
    chi, state = chi_map(medium, intensity, tolerance=EXACT_TOLERANCE, method=method)
    mesh = doppler_mesh(TWO_LEVEL_VELOCITIES)
    fraction, _ = two_level_closed_form(two_level, sup, off, mesh)
    assert state.transfer is not None
    assert state.transfer.field.shape[0] == intensity.size
    np.testing.assert_allclose(
        state.transfer.field[:, 1, 0], fraction, rtol=RADIAL_CLOSED_FORM_RTOL
    )
    shifted = np.array(state.transfer.field)
    shifted[:, 1, 0] *= TWO_LEVEL_START_FACTOR
    shifted[:, 0, 0] -= (TWO_LEVEL_START_FACTOR - 1.0) * state.transfer.field[:, 1, 0]
    initial = state._replace(transfer=state.transfer._replace(field=shifted))
    chi_again, again = chi_map(
        medium, intensity, initial=initial, tolerance=EXACT_TOLERANCE, method=method
    )
    assert again.transfer.iterations > 1
    np.testing.assert_allclose(
        again.transfer.field[:, 1, 0], fraction, rtol=0, atol=RADIAL_ITERATED_ATOL
    )
    np.testing.assert_allclose(
        again.transfer.field[:, 0, 0],
        np.sum(mesh[1]) - fraction,
        rtol=0,
        atol=RADIAL_ITERATED_ATOL,
    )
    ratio = np.max(np.abs(chi_again - chi)) / np.max(np.abs(chi))
    assert ratio <= RADIAL_ITERATED_ATOL, ratio
