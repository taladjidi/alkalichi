"""Per-pixel term weights of the slab kernels (AK_DEFECT_WEIGHTS) and the excitation-transfer closure on them."""

import dataclasses
import functools

import jax.numpy as jnp
import numpy as np
import pytest
import test_transfer
from alkalichi import (
    closures,
    native,
    pumping,
    slab,
)
from alkalichi.ballistic import crop, plane_grid, radial_grid
from alkalichi.closures import (
    TRANSFER_CLOSURE_SHARE,
    _trapped_jax_solve,
    _trapped_library_solve,
)
from alkalichi.constants import CELL_RADIUS
from alkalichi.doppler import doppler_mesh
from alkalichi.nonlocal_chi import (
    SOLVE_TOLERANCE,
    chi_map,
    default_transport,
    nonlocal_medium,
)
from alkalichi.pumping import (
    build_pumping_table,
    contract_transfer,
    interpolate_grid,
    interpolation_weights,
)
from alkalichi.slab import (
    NonlocalMedium,
    SlabState,
    Transport,
    box_deviation,
)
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
    needs_cuda,
    needs_metal,
    synthetic_case,
    transit_rate,
)
from jax import Array
from test_transfer import (
    EXACT_TOLERANCE,
    LINE,
    NO_TRANSPORT_RATE,
    RADIAL_CLOSED_FORM_RTOL,
    RADIAL_ITERATED_ATOL,
    RADIAL_ITERATED_RTOL,
    TWO_LEVEL_INTENSITY,
    TWO_LEVEL_START_FACTOR,
    TWO_LEVEL_TOP,
    TWO_LEVEL_TRANSFER,
    TWO_LEVEL_VELOCITIES,
    test_two_level_radial_closed_form,
    two_level_closed_form,
    two_level_superoperators,
)
from test_transfer_radial import SLAB_GRID, beam, transfer_table

pytestmark = pytest.mark.skipif(
    not native.available(), reason="native extension not built"
)

SEED = 20261217  # random packed vectors, readouts and slope weights
WEIGHTS_ULP = 1  # one term at (1 - t, t) against node interpolation, in ulp of the larger: apply and the solve's deviation; measured 0 (M3 Max clang, Ryzen 3 4100 gcc 16.2, EPYC 7763 gcc 15.2, 2026-12-17)
WEIGHTS_CHI_ULP = 32  # the same for the solve's chi, whose readout sums n_velocity x n_ground interpolated products (slab_pixel.h chi_term, equal "to its rounding"); measured 0 (M3 Max, Ryzen), 2.24 at SEED and at most 5.66 over 8 seeds (EPYC 7763, gcc 15.2.0, GitHub ubuntu-26.04 run 50088121559, 2026-12-17)
SYNTHETIC_RESTARTS = 20  # restarts of the synthetic solves
SLOPE_TERMS = 2  # slope terms of the off-window check beside its one base
PLANE_POINTS = 64  # pixels per side of the plane window against the radial slab (test_nonlocal_chi.py)
RADIAL_REFERENCE = radial_grid(
    1024, 25e-3
)  # m; radial grid the plane window is compared with
PLANE_RADIAL_RTOL = 4e-3  # max |d chi_plane - d chi_radial| / max |d chi_radial| on TABLE_GRID's 5 nodes; measured 3.15e-3 off and 2.95e-3 on, native, 3.24e-3 and 2.95e-3 jax (M3 Max 2026-12-17)
TRANSFER_SLACK = 1.1  # the transfer's plane-radial difference over that without it, at most (measured 0.94 native, 0.91 jax)
GPU_METHODS = [
    pytest.param("metal", marks=needs_metal),
    pytest.param("cuda", marks=needs_cuda),
]
METHODS = ["native", "jax", *GPU_METHODS]
LIBRARY_METHODS = ["native", *GPU_METHODS]
TIGHT_TOLERANCE = (
    0.1 * SOLVE_TOLERANCE
)  # chi_map tolerance of the closure comparisons: the closure's inner tolerances their bounds were measured at (slab 1e-2, closure 1e-1 of SOLVE_TOLERANCE, the shares before TRANSFER_SLAB_SHARE 1e-1 and TRANSFER_CLOSURE_SHARE 1)
CLOSURE_SPREAD = 4  # two closures stopped at a change below TRANSFER_CLOSURE_SHARE x TIGHT_TOLERANCE differ by up to 2 q / (1 - q) of it, q ~ 0.67 the closure's contraction on SLAB_GRID; measured 2.1 (metal against native, the native closure 2e-6 off its fixed point at 7 solves, M3 Max 2026-12-17)
GPU_CHI_SHARE = SOLVE_TOLERANCE  # max |chi_gpu - chi_native| / max |chi_native - chi(I = 0)|; measured metal 2.6e-6 radial (the native closure 2e-6 off its fixed point), 8.5e-7 plane, closures at TIGHT_TOLERANCE (M3 Max 2026-12-17); cuda 2.5e-6 radial, 2.9e-7 plane (RTX 3050 2026-12-17)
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
    """One base at weights (1 - t, t) of the node lookup is the one-axis slab: apply and deviation to WEIGHTS_ULP, chi to WEIGHTS_CHI_ULP."""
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
            slab.KRYLOV_DIMENSION,
            SYNTHETIC_RESTARTS,
        )
        expected = native.slab_solve(
            plain, intensity, thermal, readout, trace, *numbers
        )
        got = native.slab_solve(
            weighted, weights, thermal, readout[:, None], trace[:, None], *numbers
        )
        assert _ulp(got.chi, expected.chi) <= WEIGHTS_CHI_ULP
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


def _transfer_fields(
    medium: NonlocalMedium,
    deviation,
    tables: tuple[Array, Array],
    intensity: np.ndarray,
    defect: tuple[np.ndarray, np.ndarray],
    pixels: np.ndarray,
) -> np.ndarray:
    """Mean fields sum_v (rows_v . F_v) / (trace_v . F_v) of a slab on the transfer nodes, (n_r, n_levels).

    Args:
        medium: The medium.
        deviation: The slab's deviation, box or packed.
        tables: The contracted mean-field rows (n_I, n_d, n_v, n_levels, n_g) and trace (n_I, n_d,
            n_v, n_g) of the slab (contract_transfer).
        intensity: I on the transfer nodes, W/m^2, (n_r,).
        defect: Radius of the transfer nodes and the tables' radius nodes, m.
        pixels: Indices of the transfer nodes on the window.
    """
    rows, trace = tables
    radius, nodes = defect
    grid = medium.grid
    window = crop(
        box_deviation(medium, deviation),
        grid.window_shape(),
        tuple(grid.offset),
    )
    populations = (
        np.asarray(window)[..., pixels]
        + np.asarray(medium.table.thermal)[None, :, None]
    )
    weights = (
        interpolation_weights(medium.table.intensities, intensity),
        interpolation_weights(nodes, radius),
    )
    numerator = jnp.einsum(
        "pvfg,vgp->pvf", interpolate_grid(rows, *weights), populations
    )
    denominator = jnp.einsum(
        "pvg,vgp->pv", interpolate_grid(trace, *weights), populations
    )
    return np.asarray(jnp.sum(numerator / denominator[..., None], axis=1))


def _transfer_node_step(
    medium: NonlocalMedium,
    intensity: np.ndarray,
    field: np.ndarray,
    pixels: np.ndarray,
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[Array, SlabState, np.ndarray]:
    """One slab of the closure with mu on the nodes `pixels` of a radial grid: chi, the state and mu(slab) on them.

    The table is contracted at each node's mu (contract_transfer) on a radius axis, r = 0 taking
    the first node's, and solved as a trapped slab (linear in r between the nodes): the
    tests' reference of _transfer_pixel_step.
    n_threads: host threads of the slab solve.
    """
    grid = medium.grid
    radius = np.asarray(crop(grid.radius(), grid.window_shape(), tuple(grid.offset)))
    nodes = np.concatenate([[0.0], radius[pixels]])
    generator, readout, trace, rows = contract_transfer(
        medium.table, np.concatenate([field[:1], field])
    )
    arguments = (
        medium,
        (radius, nodes),
        intensity,
        (generator, readout, trace),
        initial,
        tolerance,
    )
    match method:
        case "jax":
            chi, state = _trapped_jax_solve(*arguments)
        case library:
            chi, state = _trapped_library_solve(
                *arguments, library, n_threads=n_threads
            )
    image = _transfer_fields(
        medium,
        state.deviation,
        (rows, trace),
        intensity[pixels],
        (radius[pixels], nodes),
        pixels,
    ).reshape(field.shape)
    return chi, state, image


@pytest.mark.parametrize("method", METHODS)
def test_weights_closure_is_the_node_closure(method):
    """On a radial slab whose in-cell pixels are all transfer nodes, the per-pixel closure is the per-node one within CLOSURE_SPREAD closure tolerances."""
    table = transfer_table()
    transport = default_transport(table)
    intensity = beam(SLAB_GRID)
    _, state = chi_map(
        nonlocal_medium(SLAB_GRID, table, transport),
        intensity,
        tolerance=TIGHT_TOLERANCE,
        method=method,
    )
    pixels = np.flatnonzero(SLAB_GRID.r < transport.cell_radius)
    _, reference = closures._transfer_closure(
        nonlocal_medium(SLAB_GRID, table, transport),
        intensity,
        (None, TIGHT_TOLERANCE),
        method,
        (_transfer_node_step, pixels),
    )
    assert state.transfer is not None and reference.transfer is not None
    np.testing.assert_array_equal(state.transfer.radius, reference.transfer.radius)
    np.testing.assert_allclose(
        state.transfer.field,
        reference.transfer.field,
        rtol=0,
        atol=CLOSURE_SPREAD * TRANSFER_CLOSURE_SHARE * TIGHT_TOLERANCE,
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


@pytest.mark.parametrize("method", METHODS)
def test_plane_window_matches_the_radial_slab(method):
    """A round beam on a plane window closes to the radial slab within the grids' own difference (measured without the transfer)."""
    table = transfer_table()
    without = _plane_radial_difference(
        dataclasses.replace(table, transfer=None), method
    )
    with_transfer = _plane_radial_difference(table, method)
    assert with_transfer <= PLANE_RADIAL_RTOL
    assert with_transfer <= TRANSFER_SLACK * without


@pytest.mark.parametrize("method", METHODS)
def test_two_level_plane_closed_form(two_level, monkeypatch, method):
    """A uniform beam on a plane window without transport closes mu on the two-level closed form at every pixel (test_two_level_radial_closed_form).

    The second solve starts 50 % off and must iterate back to the closed form.
    """
    sup = two_level_superoperators(two_level)
    monkeypatch.setattr(
        pumping, "_superoperators", lambda basis, fine_structure=False: sup
    )
    local_rate = transit_rate()
    off = collision_rates(two_level, LINE, T_OWNER, WAIST)._replace(
        transit=local_rate, ground_relaxation=0.0
    )
    rates = off._replace(
        transfer_rates=jnp.array(
            [TWO_LEVEL_TRANSFER * two_level.decay_rate[LINE], 0.0, 0.0]
        ),
        transfer_field=dark_transfer_field(two_level, LINE),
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
        state.transfer.field[:, 1], fraction, rtol=RADIAL_CLOSED_FORM_RTOL
    )
    shifted = np.array(state.transfer.field)
    shifted[:, 1] *= TWO_LEVEL_START_FACTOR
    shifted[:, 0] -= (TWO_LEVEL_START_FACTOR - 1.0) * state.transfer.field[:, 1]
    initial = state._replace(transfer=state.transfer._replace(field=shifted))
    chi_again, again = chi_map(
        medium, intensity, initial=initial, tolerance=EXACT_TOLERANCE, method=method
    )
    assert again.transfer.iterations > 1
    np.testing.assert_allclose(
        again.transfer.field[:, 1], fraction, rtol=0, atol=RADIAL_ITERATED_ATOL
    )
    np.testing.assert_allclose(
        again.transfer.field[:, 0],
        np.sum(mesh[1]) - fraction,
        rtol=0,
        atol=RADIAL_ITERATED_ATOL,
    )
    ratio = np.max(np.abs(chi_again - chi)) / np.max(np.abs(chi))
    assert ratio <= RADIAL_ITERATED_RTOL, ratio


@pytest.mark.parametrize("method", GPU_METHODS)
def test_two_level_radial_closed_form_gpu(two_level, monkeypatch, method):
    """test_two_level_radial_closed_form on a GPU weights slab, on SLAB_GRID: GPU radial leaves take 64 rows (TWO_LEVEL_GRID has 8)."""
    monkeypatch.setattr(test_transfer, "TWO_LEVEL_GRID", SLAB_GRID)
    test_two_level_radial_closed_form(two_level, monkeypatch, method)


def _gpu_grids():
    """SLAB_GRID and a PLANE_POINTS plane window of the 5 W beam: (grid, intensity)."""
    x = (np.arange(PLANE_POINTS) - (PLANE_POINTS - 1) / 2) * (
        OWNER_WINDOW_WIDTH / PLANE_POINTS
    )
    plane = plane_grid(x, x, CELL_RADIUS)
    radius = np.hypot(x[:, None], x[None, :])
    return [(SLAB_GRID, beam(SLAB_GRID)), (plane, gaussian(radius, OWNER_POWER, WAIST))]


@pytest.mark.parametrize("method", GPU_METHODS)
@pytest.mark.parametrize("case", [0, 1], ids=["radial", "plane"])
def test_gpu_closure_is_the_cpu_closure(case, method):
    """A float32 GPU weights closure is the CPU float64 one: mu within CLOSURE_SPREAD closure tolerances, chi within GPU_CHI_SHARE of the beam's change."""
    grid, intensity = _gpu_grids()[case]
    table = transfer_table()
    transport = default_transport(table)
    chi, state = chi_map(
        nonlocal_medium(grid, table, transport),
        intensity,
        tolerance=TIGHT_TOLERANCE,
        method="native",
    )
    got, gpu = chi_map(
        nonlocal_medium(grid, table, transport),
        intensity,
        tolerance=TIGHT_TOLERANCE,
        method=method,
    )
    dark, _ = chi_map(
        nonlocal_medium(grid, table, transport),
        np.zeros_like(intensity),
        method="native",
    )
    assert state.transfer is not None and gpu.transfer is not None
    np.testing.assert_allclose(
        gpu.transfer.field,
        state.transfer.field,
        rtol=0,
        atol=CLOSURE_SPREAD * TRANSFER_CLOSURE_SHARE * TIGHT_TOLERANCE,
    )
    change = np.max(np.abs(np.asarray(chi) - np.asarray(dark)))
    share = np.max(np.abs(np.asarray(got) - np.asarray(chi))) / change
    assert share <= GPU_CHI_SHARE, share


def _recorded(raw: list, off_rows, medium, field):
    """off_rows(medium, field), field appended to raw first."""
    raw.append(np.asarray(field))
    return off_rows(medium, field)


@pytest.mark.parametrize("method", LIBRARY_METHODS)
def test_padded_radial_pixels_are_finite(monkeypatch, method):
    """SLAB_GRID's padding pixels on its 128-pixel row take base weight 1: the library's raw chi and mu are finite there too."""
    raw = []
    record = functools.partial(_recorded, raw, slab._off_rows)
    monkeypatch.setattr(slab, "_off_rows", record)
    table = transfer_table()
    medium = nonlocal_medium(SLAB_GRID, table, default_transport(table))
    chi_map(medium, beam(SLAB_GRID), method=method)
    assert raw and raw[0].size > SLAB_GRID.r.size  # the padded box was read
    assert all(np.all(np.isfinite(field)) for field in raw)


def test_negative_n_base_raises():
    """native.slab_create refuses n_base < 0 (0 is node interpolation, >= 1 the weights mode)."""
    case = synthetic_case()
    with pytest.raises(ValueError, match="n_base"):
        _synthetic_slab(case, np.asarray(case["nodes"])[:, None], n_base=-1)
