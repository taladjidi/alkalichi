"""Native tier-2 plane slab solve (ak_slab_solve, chi_map method "native") against method "jax"."""

import copy
import dataclasses
import functools
import gc
import inspect
import pickle
import re
from unittest import mock

import jax
import numpy as np
import pytest
from alkalichi import (
    cuda,
    metal,
    native,
    nonlocal_chi,
    slab,
)
from alkalichi.ballistic import radial_grid
from alkalichi.constants import (
    SPIN_EXCHANGE_CROSS_SECTION,
)
from alkalichi.nonlocal_chi import (
    SOLVE_TOLERANCE,
    _default_method,
    chi_map,
    chi_maps,
    default_transport,
    nonlocal_medium,
    two_beam_medium,
)
from alkalichi.pumping import build_two_beam_table
from alkalichi.slab import (
    EXTRAPOLATION_HISTORY,
    KRYLOV_DIMENSION,
    MAX_RESTARTS,
    RESIDUAL_SLACK,
    SlabState,
    StartRule,
    _on_rows,
    _slab,
    _slab_data,
    _start_coefficients,
    _state_layout,
    box_deviation,
)
from conftest import (
    CHI_SLACK,
    DARK_CHI_RTOL,
    OWNER_POWER as POWER,
    OWNER_TEMPERATURE,
    OWNER_WAIST as WAIST,
    OWNER_WINDOW_WIDTH as WINDOW_WIDTH,
    RESIDUAL_ATOL,
    SHORT_RESTART,
    SKUPIN_CROSS_SECTION,
    SLAB_MAX_RESTART,
    SMALL_WINDOW,
    START_RTOL,
    WARM_FACTOR,
    assert_drive_scale_free,
    chi_error,
    gaussian,
    library_solve,
    needs_cuda,
    needs_metal,
    operator_residuals,
    plane_medium,
    slab_residuals,
    slab_table,
)

pytestmark = pytest.mark.skipif(
    not native.available(), reason="native extension not built"
)

THREAD_COUNTS = (1, 2, 3, 4)  # pool sizes whose chi and state must agree bit for bit
POWER_DRIFT = (
    0.99  # power ratio of consecutive slabs of the march test, as after 1 % absorption
)
WAIST_DRIFT = (
    1.01  # waist ratio of consecutive slabs of the march test, as after 1 % diffraction
)
MARCH_SLABS = 5  # intensities of the march test: the first 4 solved in turn, the guesses of the 5th compared
MARCHES = {
    "native": ("native",) * MARCH_SLABS,
    "jax": ("jax",) * MARCH_SLABS,
    "to-native": ("native", "jax", "native", "jax", "native"),
    "to-jax": ("jax", "native", "jax", "native", "jax"),
    "cuda": ("cuda",) * MARCH_SLABS,
    "to-cuda": ("cuda", "jax", "native", "jax", "cuda"),
    "from-cuda": ("native", "cuda", "jax", "cuda", "native"),
    "metal": ("metal",) * MARCH_SLABS,
    "to-metal": ("native", "metal", "jax", "native", "metal"),
    "from-metal": ("metal", "jax", "metal", "metal", "native"),
    "metal-to-jax": ("metal", "native", "metal", "metal", "jax"),
}  # method of each slab of the march test; the crossings hand mixed box, packed, device, float32 and float64 histories over
SOLVERS = {
    "native": (native, "slab_solve"),
    "jax": (slab, "_solve"),
    "cuda": (cuda, "slab_solve"),
    "metal": (metal, "slab_solve"),
}  # per method, the function chi_map hands its start to, as its argument `initial`
NEEDS_DEVICE = pytest.mark.skipif(
    not cuda.available(), reason="CUDA extension or CUDA device missing"
)  # marks a march that runs method "cuda"
NEEDS_METAL = pytest.mark.skipif(
    not metal.available(), reason="Metal extension or Metal device missing"
)  # marks a march that runs method "metal"
START_CLASSES = 23  # uniform velocity classes of the class-start tests, where the three bounds below were measured
COMMON_ERROR_CALLS = 56  # max operator calls with one error on every start: 49 measured, 210 when each class solves it anew (M3 Max)
COLD_CALLS = 198  # max operator calls of a cold solve: 180 measured, 249 from zero starts (M3 Max)
BAD_START_EXTRA_CALLS = 13  # max extra operator calls of one bad class start: 10 (first) and 8 (middle) measured (M3 Max)
WEAK_SCALE = 1e-8  # power of the weak march over POWER: peak 4e-4 W/m^2 on its last slab, linear pumping
ABSORBED_DRIFT = 0.8  # power ratio q of consecutive slabs of the weak march: the unscaled start misses by ((1 - q) / q)^3 = 0.0156; q^-4 = 2.4 within START_SCALE_RANGE
WEAK_TOLERANCE = 1e-10  # relative residual of the weak march's solves: far below the start errors compared
WEAK_PLAIN_RTOL = 0.01  # plain start's error against the closed form, relative: 0.13 % measured (M3 Max), the pumping's nonlinearity
FINE_FACTOR = (
    2  # fine pixels per window pixel along each axis of the weak march's fine cases
)
RADIAL_POINTS = 64  # nodes of the weak march's radial grid (as the radial test below)
RADIAL_EXTENT = 25e-3  # m; its radius
RADIAL_ROWS_POINTS = 600  # nodes of the radial native-against-JAX tests: 3 rows of slab.RADIAL_ROW (256), the last padded
LANE_THREADS = 8  # pool threads of the lanes test
LANE_CASES = (
    ("radial", 2),
    ("radial", 7),
    ("radial", 64),
    ("plane", 4),
)  # grid and lanes of the lanes test: two lanes, seven (the 19 classes not a multiple), more than LANE_THREADS and V (clamped), and a plane slab (no convolution: one lane)
RADIAL_ROW_CASES = (
    256,
    1024,
)  # nodes per row of the radial slab's box: slab.RADIAL_ROW's default (3 rows of RADIAL_ROWS_POINTS, the padded last row outside the mask) and one row longer than the grid (the mask's own row is padded)
WEAK_CASES = {
    "native": ("native", "plane", 1),
    "jax-radial": ("jax", "radial", 1),
    "native-radial": ("native", "radial", 1),
    "native-fine": ("native", "plane", FINE_FACTOR),
    "jax-fine": ("jax", "plane", FINE_FACTOR),
}  # method, grid and fine factor of the weak march's last slab
WEAK_START_ERROR = 1e-3  # max |scaled start - deviation| / max |deviation|: 7.7e-5 measured at WEAK_SCALE, 7.7e-6 at 1e-9 (M3 Max)
TAU_RTOL = 1e-12  # dwell time, native against slab._dwell_time (rounding of the sums)
SEED = 20261203  # random arrays of the combine tests
COMBINE_SHAPE = (
    5,
    4,
    32768,
)  # 655 360 doubles: 2.5 tasks of 262144 (COMBINE_CHUNK, native/cpu/slab_solve.cpp)
COMBINE_COEFFICIENTS = (
    3.0,
    -3.0,
    1.0,
    0.5,
)  # native.COMBINE_MAX_TERMS terms; the quadratic's coefficients (exact in float32)
ALIGN_OFFSET = (
    4  # bytes; a pointer off the ABI's 8-byte alignment (tests/test_slab_native.py)
)
TOO_MANY_TERMS = native.COMBINE_MAX_TERMS + 1  # arrays of a combine ak_combine refuses
START_CHI_RTOL = 1e-12  # max |chi - chi from the NumPy start| / max |chi - chi_zero|: the starts differ by rounding (FMA on arm64); measured 9.7e-16 on an M3 Max, 0 on x86-64
FLOOR_TOLERANCE = 1e-8  # relative residual under the float32-basis floor of the 32^2 problem at gamma_c = R_SE (3.6e-8 reached with 3633 calls, M3 Max): every class's Givens estimate meets it, every formed residual misses it (3.75e-8 reported)
FORMED_RESIDUAL_RTOL = 0.1  # (reported - max_v operator_residuals) / the latter, a formed end reporting its float32 rounding bound on top: 1.2e-2 measured cold at 32^2 (M3 Max), 8 x margin
UNREACHABLE_TOLERANCE = (
    1e-30  # relative residual far under the rounding floor: no class converges
)
RESOLVE_CHI_RTOL = 1e-12  # chi of a re-solve from the cold deviation against the cold chi: rounding of y0 = M^-1 delta0, 4.3e-16 measured (M3 Max)
LONG_RESTART = 1000  # Krylov dimension no class runs out of at FLOOR_TOLERANCE and gamma_c = R_SE: 362 calls in all (M3 Max); at sigma_vc = 2.5e-17 m^2 a class runs out of it
UNIT_SLAB_PIXELS = (
    1  # pixels per side of the box, window and mask of the one-pixel slab
)
UNIT_SLAB_GROUND = 1  # its ground-state components g
UNIT_SLAB_OFFSET = (0, 0)  # box index of its window pixel
UNIT_SLAB_NODES = (
    2  # its table nodes, the fewest ak_slab_create takes; both hold the same S
)
UNIT_SLAB_INTENSITIES = (
    0.0,
    1.0,
)  # W/m^2; its node intensities: any weight gives the one S
UNIT_SLAB_TAU = (
    1.0  # s; its dwell time <I, G * I> / <I, I>: multiplier 1, so G * x = tau x
)
UNIT_SLAB_RATE = 2.0  # s^-1; its gamma_c
UNIT_SLAB_THERMAL = 1.0  # its p_th
UNIT_SLAB_GENERATOR = -1.5  # s^-1; S of its regular class: b = tau (S - S0) p_th = 0.5, a power of 2, so V_0 = b / |b| = 1 exactly and the first Arnoldi step breaks down exactly
UNIT_SLAB_OUTSIDE = -2.0  # s^-1; S0 of its regular class
UNIT_SLAB_DEVIATION = (
    UNIT_SLAB_TAU
    * (UNIT_SLAB_GENERATOR - UNIT_SLAB_OUTSIDE)
    * UNIT_SLAB_THERMAL
    / (1 - UNIT_SLAB_TAU * (UNIT_SLAB_RATE + UNIT_SLAB_GENERATOR))
)  # closed form of its delta: A delta = b, A = 1 - tau (gamma_c + S) on one pixel; 1
SINGULAR_GENERATOR = (
    1.0  # s^-1; S with 1 - tau S = 0: a NaN node inverse M, b stays finite
)
SINGULAR_OUTSIDE = 0.5  # s^-1; S0 of that class: b = 0.5
UNIT_SLAB_RESTARTS = 3  # max_restarts of the one-pixel solves: a NaN class not ended would cost 2 calls per restart
BREAKDOWN_CALLS = 2  # operator calls of a one-pixel class: its Arnoldi step, then the true residual (1 if a breakdown were accepted on its formed residual)
FULL_BLOCK_RESIDUAL = (
    2.0**-24
)  # max_v operator_residuals of a solve whose coarse block is every cell node: A M Q = 1, so its one Arnoldi step solves for the float32 basis vector V_0 = b / |b|, each entry within 2^-24 of b's; 3.3e-8 measured (M3 Max)
BLOCK_MARCH_POINTS = 4096  # nodes of the coarse-block march over radial.py's RADIUS (14 mm): 0.2 mm holds 58 of them
BLOCK_MARCH_RADIUS = 14e-3  # m; the swimmer fit's radial grid (radial.py RADIUS)
BLOCK_MARCH_DETUNINGS = (
    -4e9,
    2.5e9,
)  # Hz; fluid from F2_F3p and defect from D1_F2_F2p of profile_radial.py's table
BLOCK_MARCH_FLUID_RANGE = (1e3, 3e6)  # W/m^2; its fluid axis (radial.py FLUID_TOP)
BLOCK_MARCH_DEFECT_RANGE = (1e3, 3e8)  # W/m^2; its defect axis (radial.py DEFECT_TOP)
BLOCK_MARCH_VELOCITIES = 3  # Doppler nodes: the slow on-axis mode shows at any count
BLOCK_MARCH_FLUID = (4.5, 1.7e-3)  # W, m; radial.py FLUID_POWER, FLUID_WAIST
BLOCK_MARCH_DEFECT = (
    0.1,
    80e-6,
)  # W, m; radial.py DEFECT_WAIST at profile_radial.py's 0.1 W: pumps the nodes the block holds
BLOCK_MARCH_ABSORPTION = 0.97  # power ratio of consecutive slabs
BLOCK_MARCH_SLABS = 5  # slabs of the march: the cold one, then 4 warm
BLOCK_MARCH_WARM = (
    2  # slabs before the ones the bound holds: the cold one and the first warm one
)
BLOCK_MARCH_CALLS = 48  # max operator calls of a later slab: 32 measured with the block, 98 without (RADIAL_BLOCK_RADIUS = 0); 2048 nodes: 32 and 55 (M3 Max)
UNIT_SLAB_RTOL = (
    1e-15  # its delta against the closed form: exact (0) measured on the M3 Max
)


def _solve(
    medium,
    intensity,
    initial=None,
    tolerance=SOLVE_TOLERANCE,
    restart=KRYLOV_DIMENSION,
    max_restarts=MAX_RESTARTS,
    n_threads=native.N_THREADS,
    readout=None,
    trace=None,
    overwrite=False,
    lanes=1,
):
    """native.slab_solve of chi_map's problem (the counts and tau chi_map drops)."""
    reduced = nonlocal_chi._window(medium, "native", tolerance)
    thermal, readouts, traces = slab._slab_tables(medium, reduced)
    return native.slab_solve(
        _slab(medium, "native", reduced), intensity, thermal,
        readouts if readout is None else readout, traces if trace is None else trace,
        slab._solve_tolerance(reduced, tolerance, slab.WINDOW_SHARE), restart, max_restarts, initial, n_threads, overwrite=overwrite, lanes=lanes,
    )  # fmt: skip


@pytest.mark.parametrize("window", [64, 128])
def test_native_matches_jax_cold_and_warm(window):
    medium, radius = plane_medium(window)
    intensity = gaussian(radius, POWER, WAIST)
    jax_cold, jax_state = chi_map(medium, intensity, method="jax")
    jax_warm, _ = chi_map(medium, WARM_FACTOR * intensity, jax_state, method="jax")
    cold, state = chi_map(medium, intensity, method="native")
    warm, warm_state = chi_map(medium, WARM_FACTOR * intensity, state, method="native")
    for chi, reference, solved in (
        (cold, jax_cold, state),
        (warm, jax_warm, warm_state),
    ):
        assert chi_error(chi, reference, medium.chi_zero) <= CHI_SLACK * SOLVE_TOLERANCE
        assert solved.residual <= SOLVE_TOLERANCE
        assert np.asarray(chi).shape == (window, window)


def _radial_medium(points):
    """A one-beam medium on a radial grid of points nodes over RADIAL_EXTENT, and its radius."""
    table = slab_table()
    radial = radial_grid(points, RADIAL_EXTENT)
    return nonlocal_medium(radial, table, default_transport(table)), radial.r


@pytest.mark.parametrize("row", RADIAL_ROW_CASES)
def test_native_matches_jax_on_a_radial_grid_cold_and_warm(monkeypatch, row):
    """The radial slab (nodes on rows, HODLR convolution, r-weighted dwell) solves the JAX system."""
    monkeypatch.setattr(slab, "RADIAL_ROW", row)
    medium, radius = _radial_medium(RADIAL_ROWS_POINTS)
    intensity = gaussian(radius, POWER, WAIST)
    jax_cold, jax_state = chi_map(medium, intensity, method="jax")
    jax_warm, _ = chi_map(medium, WARM_FACTOR * intensity, jax_state, method="jax")
    cold, state = chi_map(medium, intensity, method="native")
    warm, warm_state = chi_map(medium, WARM_FACTOR * intensity, state, method="native")
    for chi, reference, solved in (
        (cold, jax_cold, state),
        (warm, jax_warm, warm_state),
    ):
        assert chi_error(chi, reference, medium.chi_zero) <= CHI_SLACK * SOLVE_TOLERANCE
        assert solved.residual <= SOLVE_TOLERANCE
        assert np.asarray(chi).shape == (RADIAL_ROWS_POINTS,)
    # packed on the cell's nodes, as a plane state on its mask pixels
    assert state.deviation.shape[2:] == (int(np.count_nonzero(medium.mask)),)


@pytest.mark.parametrize(("grid", "lanes"), LANE_CASES)
def test_lanes_solve_bit_for_bit(grid, lanes):
    """Classes solved at once on lanes give the serial solve's chi, deviation and counts exactly, cold and warm."""
    match grid:
        case "plane":
            medium, radius = plane_medium(SMALL_WINDOW)
            intensity = gaussian(radius, POWER, WAIST)
        case _:
            medium, radius = _radial_medium(RADIAL_ROWS_POINTS)
            intensity = _on_rows(medium, gaussian(radius, POWER, WAIST))
    cold = [
        _solve(medium, intensity, n_threads=LANE_THREADS, lanes=count)
        for count in (1, lanes)
    ]
    warm = [
        _solve(
            medium,
            WARM_FACTOR * intensity,
            solved.deviation,
            n_threads=LANE_THREADS,
            lanes=count,
        )
        for solved, count in zip(cold, (1, lanes), strict=True)
    ]
    for serial, laned in (cold, warm):
        assert np.array_equal(laned.chi, serial.chi)
        assert np.array_equal(laned.deviation, serial.deviation)
        assert (laned.residual, laned.operator_calls, laned.formed_classes) == (
            serial.residual, serial.operator_calls, serial.formed_classes,
        )  # fmt: skip


def test_full_coarse_block_is_the_direct_solve(monkeypatch):
    """With every cell node in the coarse block, Q = (A M)^-1: one Arnoldi step per class solves it."""
    monkeypatch.setattr(slab, "RADIAL_BLOCK_RADIUS", np.inf)
    medium, radius = _radial_medium(RADIAL_POINTS)
    assert slab._block_pixels(medium) == np.count_nonzero(medium.mask)
    intensity = gaussian(radius, POWER, WAIST)
    solved = _solve(medium, _on_rows(medium, intensity))
    assert solved.operator_calls == solved.formed_classes == medium.table.n_velocity
    assert (
        operator_residuals(medium, intensity, solved.deviation).max()
        <= FULL_BLOCK_RESIDUAL
    )


def _counted(calls, solver, *args, **kwargs):
    """solver(*args, **kwargs), its operator calls appended to calls."""
    solution = solver(*args, **kwargs)
    calls.append(solution.operator_calls)
    return solution


def _block_march_calls():
    """Operator calls of each slab of a radial two-beam march whose narrow defect beam sits on the axis."""
    table = build_two_beam_table(
        OWNER_TEMPERATURE, *BLOCK_MARCH_DETUNINGS, fluid_range=BLOCK_MARCH_FLUID_RANGE,
        defect_range=BLOCK_MARCH_DEFECT_RANGE, points_per_decade=1, n_velocity=BLOCK_MARCH_VELOCITIES,
    )  # fmt: skip
    grid = radial_grid(BLOCK_MARCH_POINTS, BLOCK_MARCH_RADIUS)
    medium = two_beam_medium(grid, table, default_transport(table))
    calls = []
    counted = functools.partial(_counted, calls, native.slab_solve)
    state = None
    with mock.patch.object(native, "slab_solve", counted):
        for k in range(BLOCK_MARCH_SLABS):
            drop = BLOCK_MARCH_ABSORPTION**k
            fluid = gaussian(grid.r, BLOCK_MARCH_FLUID[0] * drop, BLOCK_MARCH_FLUID[1])
            defect = gaussian(
                grid.r, BLOCK_MARCH_DEFECT[0] * drop, BLOCK_MARCH_DEFECT[1]
            )
            _, state = chi_maps(medium, fluid, defect, state, method="native")
    return calls


def test_coarse_block_bounds_the_warm_march_calls():
    """The near-axis block keeps a warm slab's calls from growing with the nodes under a narrow beam."""
    calls = _block_march_calls()
    assert len(calls) == BLOCK_MARCH_SLABS
    assert max(calls[BLOCK_MARCH_WARM:]) <= BLOCK_MARCH_CALLS


def test_fine_readout_refuses_a_radial_slab():
    medium, radius = _radial_medium(RADIAL_ROWS_POINTS)
    intensity = gaussian(radius, POWER, WAIST)
    _, state = chi_map(medium, intensity, method="native")
    table, box = medium.table, _on_rows(medium, intensity)
    runs = np.zeros((box.shape[0], 2), dtype=np.int32)
    with pytest.raises(RuntimeError, match="AK_E_SHAPE"):
        native.slab_fine_chi(
            medium.slabs["native"],
            box,
            (1, 1),
            runs,
            table.thermal,
            table.readout,
            table.trace,
            state.deviation,
        )


@pytest.mark.parametrize("grid", ["plane", "radial"])
def test_dwell_time_matches_jax(grid):
    match grid:
        case "plane":
            medium, radius = plane_medium(SMALL_WINDOW)
        case _:
            medium, radius = _radial_medium(RADIAL_ROWS_POINTS)
    intensity = gaussian(radius, POWER, WAIST)
    grid, table = medium.grid, medium.table
    *_, tau, _ = _slab_data(
        intensity, table.intensities, table.generator, table.readout, table.trace,
        table.thermal, medium.convolve, medium.mask, medium.weight, grid.window_shape(),
        tuple(grid.box_shape), tuple(grid.offset),
    )  # fmt: skip
    tau_native = _solve(medium, _on_rows(medium, intensity)).tau
    assert tau_native == pytest.approx(float(tau), rel=TAU_RTOL)


@pytest.mark.parametrize(
    "method",
    [
        "native",
        pytest.param("cuda", marks=needs_cuda),
        pytest.param("metal", marks=needs_metal),
    ],
)
def test_dark_slab_is_chi_zero(method, slab_pixels):
    medium, _ = plane_medium(slab_pixels)
    chi, state = chi_map(medium, np.zeros((slab_pixels, slab_pixels)), method=method)
    np.testing.assert_allclose(np.asarray(chi), medium.chi_zero, rtol=DARK_CHI_RTOL)
    np.testing.assert_array_equal(np.asarray(state.deviation), 0.0)
    assert state.residual == 0.0


def test_own_state_costs_one_call_per_class():
    """The warm start y0 = M^-1 delta0 reproduces delta0: re-solving the same slab only checks it.

    Cold, far above the rounding floor, every class ends on its formed residual; the re-solve's
    first operator call meets the tolerance, so no class runs a cycle.

    At sigma_vc = 2.5e-17 m^2: at the default one class's formed residual plus its rounding bound misses the tolerance, so it closes on an operator call (formed_classes = 22 of 23, box, 2026-12-16).
    """
    medium, radius = plane_medium(SMALL_WINDOW, cross_section=SKUPIN_CROSS_SECTION)
    intensity = gaussian(radius, POWER, WAIST)
    n_velocity = medium.table.n_velocity
    cold = _solve(medium, intensity)
    again = _solve(medium, intensity, cold.deviation)
    assert again.operator_calls <= n_velocity < cold.operator_calls
    assert cold.formed_classes == n_velocity
    assert again.formed_classes == 0
    assert again.residual <= SOLVE_TOLERANCE
    np.testing.assert_allclose(again.chi, cold.chi, rtol=RESOLVE_CHI_RTOL)


@pytest.fixture(
    params=[
        native,
        pytest.param(cuda, marks=needs_cuda),
        pytest.param(metal, marks=needs_metal),
    ],
    ids=["native", "cuda", "metal"],
)
def library(request):
    """A library that starts each class from the ones before it, Metal on one lane as the others."""
    if request.param is metal:
        metal.configure(lanes=1)
        yield metal
        metal.configure()
    else:
        yield request.param


def test_an_error_common_to_all_classes_is_solved_once(library):
    """A class starts from initial plus the error of the classes before it.

    With one error on every class's start, class 0 solves it; class 1 starts from its own
    initial and solves the error again; the later ones only check their start, on Metal with
    the first Arnoldi step beside it: one more call a class.
    """
    medium, radius = plane_medium(SMALL_WINDOW, START_CLASSES)
    intensity = gaussian(radius, POWER, WAIST)
    deviation = np.asarray(
        library_solve(library, medium, intensity, tolerance=1e-8).deviation
    )
    start = deviation + 0.1 * deviation[len(deviation) // 2]
    solved = library_solve(library, medium, intensity, start)
    checks = START_CLASSES if library is metal else 0
    assert solved.operator_calls <= COMMON_ERROR_CALLS + checks


def test_a_cold_class_starts_from_the_ones_before_it(library):
    """A cold class extrapolates the classes before it instead of starting from zero."""
    medium, radius = plane_medium(SMALL_WINDOW, START_CLASSES)
    intensity = gaussian(radius, POWER, WAIST)
    solved = library_solve(library, medium, intensity)
    assert solved.operator_calls <= COLD_CALLS


@pytest.mark.parametrize("bad", [0.0, 0.5], ids=["first", "middle"])
def test_a_bad_start_costs_its_own_class_only(library, bad):
    """One class with a wrong start, at fraction `bad` of the classes, costs about one solve."""
    medium, radius = plane_medium(SMALL_WINDOW, START_CLASSES)
    intensity = gaussian(radius, POWER, WAIST)
    deviation = np.asarray(
        library_solve(library, medium, intensity, tolerance=1e-8).deviation
    )
    start = deviation.copy()
    k = int(bad * len(deviation))
    start[k] += 0.1 * deviation[k]
    good = library_solve(library, medium, intensity, deviation)
    solved = library_solve(library, medium, intensity, start)
    assert solved.operator_calls - good.operator_calls <= BAD_START_EXTRA_CALLS


def test_states_hand_over_between_methods(slab_pixels):
    medium, radius = plane_medium(slab_pixels)
    intensity = gaussian(radius, POWER, WAIST)
    _, jax_state = chi_map(medium, intensity, method="jax")
    _, native_state = chi_map(medium, intensity, method="native")
    reference, _ = chi_map(medium, WARM_FACTOR * intensity, method="jax")
    from_jax, packed = chi_map(
        medium, WARM_FACTOR * intensity, jax_state, method="native"
    )
    from_native, box = chi_map(
        medium, WARM_FACTOR * intensity, native_state, method="jax"
    )
    for chi in (from_jax, from_native):
        assert chi_error(chi, reference, medium.chi_zero) <= CHI_SLACK * SOLVE_TOLERANCE
    assert packed.deviation.shape == native_state.deviation.shape
    assert box.deviation.shape == jax_state.deviation.shape


def _in_layout(medium, deviation, method):
    """A deviation in the form method starts from: on the box ("jax"), packed, or on its window alone."""
    deviation = np.asarray(deviation)
    reduced = nonlocal_chi._window(medium, method, SOLVE_TOLERANCE)
    solved = "packed" if reduced is None else "window"
    form = "box" if method == "jax" else solved
    if _state_layout(medium, deviation) == form:
        return deviation
    box = np.asarray(box_deviation(medium, deviation))
    match form:
        case "box":
            return box
        case "packed":
            return native.pack(np.asarray(medium.mask), box)
        case _:
            return reduced.restrict(box)


def _expected_start(medium, state, rule, method, intensity_sum):
    """sum_k c_k s_(n-k) over the state's deviations that the rule combines.

    Args:
        medium: The plane medium of the march.
        state: The state started from.
        rule: StartRule of the start.
        method: Layout of the result (_in_layout).
        intensity_sum: The started slab's _intensity_sum: c_k from _start_coefficients.

    Returns:
        The start formed in NumPy, in float64 (from float32 "metal" deviations too).
    """
    deviations = (state.deviation, *state.history[: rule.order - 1])
    coefficients = _start_coefficients(rule, state.intensity_sums, intensity_sum)
    return _host_sum(coefficients, [_in_layout(medium, d, method) for d in deviations])


def _host_sum(coefficients, arrays):
    """sum_k coefficients[k] arrays[k] in float64 NumPy."""
    return sum(
        c * np.asarray(a, dtype=np.float64)
        for c, a in zip(coefficients, arrays, strict=True)
    )


def _recorded(solver, starts, *args, **kwargs):
    """solver(*args, **kwargs), its `initial` copied to the host into starts before the call.

    The library methods write the solution over a fresh start, so it is read before the solve;
    a metal.Start is summed in float64 (the sum "metal" rounds to float32 class by class).
    """
    initial = inspect.signature(solver).bind(*args, **kwargs).arguments["initial"]
    if isinstance(initial, metal.Start):
        starts.append(_host_sum(initial.coefficients, initial.arrays))
    else:
        starts.append(np.array(initial))
    return solver(*args, **kwargs)


def _chi_map_start(medium, intensity, state, method):
    """chi_map's chi and state, and the start it handed to its solver."""
    module, name = SOLVERS[method]
    starts = []
    recorder = functools.partial(_recorded, getattr(module, name), starts)
    with mock.patch.object(module, name, recorder):
        chi, solved = chi_map(medium, intensity, state, method=method)
    (start,) = starts
    return chi, solved, start


@pytest.mark.parametrize(
    "methods",
    [
        pytest.param(
            methods,
            marks=[NEEDS_DEVICE] * ("cuda" in methods)
            + [NEEDS_METAL] * ("metal" in methods),
        )
        for methods in MARCHES.values()
    ],
    ids=MARCHES.keys(),
)
def test_march_extrapolates_the_initial_guess(methods, slab_pixels):
    """chi_map starts from the extrapolation; it beats the last deviation; chi stays the cold chi.

    The 5th slab is started from the state with each plain rule in turn, its history whole: each start is the
    NumPy sum (_expected_start), each extrapolated start takes fewer operator calls than the last deviation alone, and the
    solved slab keeps the intensity sums of the deviations it holds.
    """
    medium, radius = plane_medium(slab_pixels)
    *earlier, last = (
        gaussian(radius, POWER * POWER_DRIFT**k, WAIST * WAIST_DRIFT**k)
        for k in range(MARCH_SLABS)
    )
    state = None
    for intensity, method in zip(earlier, methods, strict=False):
        _, state = chi_map(medium, intensity, state, method=method)
    assert len(state.history) == EXTRAPOLATION_HISTORY
    assert len(state.intensity_sums) == EXTRAPOLATION_HISTORY + 1
    method = methods[-1]
    intensity_sum = float(np.sum(np.asarray(last)))
    calls = []
    for order in range(1, EXTRAPOLATION_HISTORY + 2):
        rule = StartRule(order, False)
        ruled = state._replace(start_rule=rule)
        chi, solved, start = _chi_map_start(medium, last, ruled, method)
        expected = _expected_start(medium, state, rule, method, intensity_sum)
        assert np.abs(start - expected).max() <= START_RTOL * np.abs(expected).max()
        assert solved.intensity_sums == (
            intensity_sum,
            *state.intensity_sums[:EXTRAPOLATION_HISTORY],
        )
        packed = _in_layout(medium, start, "native")
        calls.append(_solve(medium, last, packed).operator_calls)
    previous, *extrapolated = calls
    assert max(extrapolated) < previous
    cold, _ = chi_map(medium, last, method=method)
    assert chi_error(chi, cold, medium.chi_zero) <= CHI_SLACK * SOLVE_TOLERANCE
    assert solved.residual <= SOLVE_TOLERANCE
    assert solved.history[0] is state.deviation
    assert len(solved.history) == EXTRAPOLATION_HISTORY


@pytest.mark.parametrize(
    "method",
    [
        "native",
        "jax",
        pytest.param("cuda", marks=NEEDS_DEVICE),
        pytest.param("metal", marks=NEEDS_METAL),
    ],
)
def test_state_with_a_longer_history_is_cut(method, slab_pixels):
    """A state with more earlier deviations than EXTRAPOLATION_HISTORY is cut to it."""
    medium, radius = plane_medium(slab_pixels)
    state = None
    for k in range(MARCH_SLABS - 1):
        intensity = gaussian(radius, POWER * POWER_DRIFT**k, WAIST * WAIST_DRIFT**k)
        _, state = chi_map(medium, intensity, state, method=method)
    longer = state._replace(history=(*state.history, state.deviation, state.deviation))
    _, solved = chi_map(medium, intensity, longer, method=method)
    assert len(solved.history) == EXTRAPOLATION_HISTORY
    assert solved.history[0] is longer.deviation


def _max_error(start, deviation) -> float:
    """Max |start - deviation| / max |deviation|.

    Args:
        start: A start, packed.
        deviation: The solution it guesses, packed.

    Returns:
        The error relative to the solution's largest entry.
    """
    return float(np.abs(start - deviation).max() / np.abs(deviation).max())


def _weak_medium(grid, pixels):
    """Medium of the weak march on a window of that many pixels ("plane") or the radial grid, and its radius.

    Args:
        grid: "plane" or "radial".
        pixels: Pixels per side of the window.

    Returns:
        The medium, and the radius of its window pixels (or nodes), m.
    """
    match grid:
        case "plane":
            return plane_medium(pixels)
        case _:
            table = slab_table()
            radial = radial_grid(RADIAL_POINTS, RADIAL_EXTENT)
            return nonlocal_medium(radial, table, default_transport(table)), radial.r


def _fine_radius(factor, pixels):
    """Radius of the pixels of the plane window of that many pixels `factor` times finer, m.

    Fine pixel u sits u / factor window pixels from the first, so every factor-th is a window
    pixel (nonlocal_chi._fine_axis).
    """
    step = WINDOW_WIDTH / pixels
    x = (np.arange(pixels * factor) / factor - (pixels - 1) / 2) * step
    return np.hypot(x[:, None], x[None, :])


@pytest.mark.parametrize("case", WEAK_CASES.values(), ids=WEAK_CASES.keys())
def test_scaled_start_is_exact_on_a_weak_absorbed_beam(case, slab_pixels):
    """Weak pumping: the start scaled by the intensity sums is exact on an absorbed beam.

    The deviation is linear in I, so on a beam of fixed shape losing a factor q of its power per
    slab the scaled start is exact, and the unscaled quadratic start misses by
    ((1 - q) / q)^3 of the deviation (closed form, 0.0156 at q = 0.8): the start of the same
    state without its intensity sums, a three-field SlabState, end to end. The slabs before
    the last are solved on the window; the last is also passed f times finer, whose start must
    take the sum of the window's pixels (at f = 2 the fine sum, about 4 times more, would put
    S / S_0 = 3.2 out of START_SCALE_RANGE and give the plain start).
    """
    method, grid, factor = case
    medium, radius = _weak_medium(grid, slab_pixels)
    *earlier, last = (
        gaussian(radius, POWER * WEAK_SCALE * ABSORBED_DRIFT**k, WAIST)
        for k in range(MARCH_SLABS)
    )
    fine_radius = radius if factor == 1 else _fine_radius(factor, slab_pixels)
    passed = gaussian(
        fine_radius, POWER * WEAK_SCALE * ABSORBED_DRIFT ** (MARCH_SLABS - 1), WAIST
    )
    state = None
    for intensity in earlier:
        _, state = chi_map(medium, intensity, state, WEAK_TOLERANCE, method)
    _, _, start = _chi_map_start(medium, passed, state, method)
    _, exact = chi_map(medium, last, None, WEAK_TOLERANCE, method)
    three_fields = SlabState(state.deviation, state.residual, state.history)
    _, _, plain = _chi_map_start(medium, passed, three_fields, method)
    closed = ((1 - ABSORBED_DRIFT) / ABSORBED_DRIFT) ** (EXTRAPOLATION_HISTORY + 1)
    plain_error = _max_error(plain, np.asarray(exact.deviation))
    assert abs(plain_error - closed) <= WEAK_PLAIN_RTOL * closed
    assert _max_error(start, np.asarray(exact.deviation)) <= WEAK_START_ERROR


def test_default_method_and_fallback(monkeypatch):
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    assert _default_method(medium, intensity, SOLVE_TOLERANCE) == "native"
    radial, radial_radius = _radial_medium(RADIAL_POINTS)
    radial_intensity = gaussian(radial_radius, POWER, WAIST)
    assert _default_method(radial, radial_intensity, SOLVE_TOLERANCE) == "native"
    traced = []
    jax.jit(lambda i: traced.append(_default_method(medium, i, SOLVE_TOLERANCE)) or i)(
        intensity
    )
    assert traced == ["jax"]
    monkeypatch.setattr(native, "_load", lambda: None)
    _, state = chi_map(medium, intensity)
    assert state.deviation.shape[2:] == tuple(medium.grid.box_shape)
    with pytest.raises(ValueError, match="needs the native extension"):
        chi_map(medium, intensity, method="native")


def test_rejects_bad_methods_states_and_arrays(monkeypatch):
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    with pytest.raises(ValueError, match="unknown method"):
        chi_map(medium, intensity, method="fast")

    _, state = chi_map(medium, intensity, method="native")
    short = state._replace(deviation=state.deviation[..., :-1])
    for method in ("native", "jax"):
        with pytest.raises(ValueError, match="initial state shape"):
            chi_map(medium, intensity, initial=short, method=method)
    # one restart: the cap, not the unreachable tolerance, ends the solve (5.8 s at 40)
    monkeypatch.setattr(nonlocal_chi, "MAX_RESTARTS", 1)
    with pytest.raises(RuntimeError, match="did not converge"):
        chi_map(medium, intensity, tolerance=UNREACHABLE_TOLERANCE, method="native")
    with pytest.raises(ValueError, match="need intensity"):
        _solve(medium, intensity[:-1])
    with pytest.raises(RuntimeError, match="AK_E_ARG"):
        _solve(medium, intensity, restart=0)
    with pytest.raises(RuntimeError, match="AK_E_ARG"):
        _solve(medium, intensity, lanes=0)


def _slab_id(medium):
    """The id of the native slab that chi_map solved, the cell's or the window's."""
    (key,) = {"native", ("window", "native")} & medium.slabs.keys()
    return medium.slabs[key]


def test_slab_lives_and_dies_with_its_medium(slab_pixels):
    medium, radius = plane_medium(slab_pixels)
    intensity = gaussian(radius, POWER, WAIST)
    chi_map(medium, intensity, method="native")
    slab_id = _slab_id(medium)
    chi_map(medium, intensity, method="native")
    assert _slab_id(medium) == slab_id
    assert dataclasses.replace(medium).slabs == {}
    del medium
    gc.collect()
    with pytest.raises(ValueError, match="unknown slab"):
        native.slab_solve(
            slab_id, intensity, np.zeros(8), np.zeros((2, 1, 8)), np.zeros((2, 1, 8)),
            SOLVE_TOLERANCE, 1, 1,
        )  # fmt: skip


def test_non_finite_residual_raises(slab_pixels):
    medium, radius = plane_medium(slab_pixels)
    intensity = gaussian(radius, POWER, WAIST)
    holed = intensity.copy()
    holed[3, 3] = np.nan
    for method in ("native", "jax"):
        with pytest.raises(
            RuntimeError, match="did not converge: relative residual nan"
        ):
            chi_map(medium, holed, method=method)
    _, state = chi_map(medium, intensity, method="native")
    poisoned = state._replace(deviation=np.full(state.deviation.shape, np.nan))
    assert np.isnan(_solve(medium, intensity, poisoned.deviation).residual)
    with pytest.raises(RuntimeError, match="did not converge: relative residual nan"):
        chi_map(medium, intensity, initial=poisoned, method="native")


def test_per_node_arrays_need_the_slab_nodes():
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    table = medium.table
    with pytest.raises(ValueError, match="the generator's nodes"):
        _solve(medium, intensity, readout=table.readout[:2])
    with pytest.raises(ValueError, match="the generator's nodes"):
        _solve(medium, intensity, trace=table.trace[:2])


@pytest.mark.parametrize(
    "duplicate",
    [copy.copy, copy.deepcopy, lambda medium: pickle.loads(pickle.dumps(medium))],
    ids=["copy", "deepcopy", "pickle"],
)
def test_copies_create_their_own_slab(duplicate, slab_pixels):
    medium, radius = plane_medium(slab_pixels)
    intensity = gaussian(radius, POWER, WAIST)
    chi, _ = chi_map(medium, intensity, method="native")
    original = _slab_id(medium)
    twin = duplicate(medium)
    assert twin.slabs == {}
    del medium
    gc.collect()
    twin_chi, _ = chi_map(twin, intensity, method="native")
    np.testing.assert_array_equal(np.asarray(twin_chi), np.asarray(chi))
    assert _slab_id(twin) != original


def test_kept_basis_gives_a_fresh_slabs_answer():
    """The slab keeps its Krylov vectors between solves, remapped when restart changes."""
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    _solve(medium, intensity, restart=SHORT_RESTART)
    _solve(medium, intensity)
    kept = _solve(medium, intensity)
    fresh = _solve(plane_medium(SMALL_WINDOW)[0], intensity)
    np.testing.assert_array_equal(kept.chi, fresh.chi)
    np.testing.assert_array_equal(kept.deviation, fresh.deviation)


def test_chi_and_state_are_bitwise_at_any_thread_count():
    medium, radius = plane_medium(64)
    intensity = gaussian(radius, POWER, WAIST)
    reference = _solve(medium, intensity, n_threads=THREAD_COUNTS[0])
    for n_threads in THREAD_COUNTS[1:]:
        solution = _solve(medium, intensity, n_threads=n_threads)
        np.testing.assert_array_equal(solution.chi, reference.chi)
        np.testing.assert_array_equal(solution.deviation, reference.deviation)


def _assert_bounds_true_residual(reported, true):
    """A reported residual bounds the true one, within the float32 rounding bound a formed end adds."""
    assert true - RESIDUAL_ATOL <= reported <= true * (1 + FORMED_RESIDUAL_RTOL)


def test_reported_residual_is_the_operators(slab_pixels):
    """Cold and from a march's start, the reported residual bounds max_v slab_residuals."""
    medium, radius = plane_medium(slab_pixels)
    *earlier, last = (
        gaussian(radius, POWER * POWER_DRIFT**k, WAIST * WAIST_DRIFT**k)
        for k in range(MARCH_SLABS)
    )
    state = None
    for intensity in earlier:
        _, state = chi_map(medium, intensity, state, method="native")
    assert len(state.history) == EXTRAPOLATION_HISTORY
    _, marched = chi_map(medium, last, state, method="native")
    for solved in (_solve(medium, last), marched):
        classes = slab_residuals(medium, last, solved.deviation)
        _assert_bounds_true_residual(solved.residual, classes.max())
        assert classes.max() <= SOLVE_TOLERANCE


def test_restart_cycles_converge_and_their_exit_is_reported(monkeypatch, slab_pixels):
    medium, radius = plane_medium(slab_pixels)
    intensity = gaussian(radius, POWER, WAIST)
    reference = _solve(medium, intensity)
    short = _solve(medium, intensity, restart=SHORT_RESTART)
    assert short.residual <= SOLVE_TOLERANCE
    assert short.operator_calls > reference.operator_calls
    _assert_bounds_true_residual(
        short.residual, slab_residuals(medium, intensity, short.deviation).max()
    )
    error = chi_error(short.chi, reference.chi, medium.chi_zero)
    assert error <= CHI_SLACK * SOLVE_TOLERANCE
    cut = _solve(medium, intensity, restart=SHORT_RESTART, max_restarts=1)
    n_velocity = medium.table.generator.shape[1]
    assert (
        cut.residual > RESIDUAL_SLACK * SOLVE_TOLERANCE
    )  # one cycle does not converge
    # each extrapolated start costs one more residual call
    assert cut.operator_calls <= n_velocity * (SHORT_RESTART + 2)
    assert cut.residual == pytest.approx(
        slab_residuals(medium, intensity, cut.deviation).max(), abs=RESIDUAL_ATOL
    )
    monkeypatch.setattr(nonlocal_chi, "MAX_RESTARTS", 0)
    cold = slab_residuals(medium, intensity, np.zeros_like(cut.deviation)).max()
    with pytest.raises(  # no cycle: the zero start's |b| / (tau |m (S - S0) p_th|)
        RuntimeError,
        match="did not converge: relative residual " + re.escape(f"{cold:.3e}"),
    ):
        chi_map(medium, intensity, method="native")
    with pytest.raises(RuntimeError, match="AK_E_ARG"):
        _solve(medium, intensity, restart=SLAB_MAX_RESTART + 1)


def test_met_estimate_under_the_rounding_floor_is_not_reported():
    """A class whose Givens estimate meets a tolerance its residual misses reports the residual.

    Under the floor of the float32 basis the estimate keeps falling while the residual does
    not. With one restart and a basis no class exhausts (one that did would cost LONG_RESTART
    + 1 calls alone), every cycle ends on a met estimate, so a solver that trusted it would
    report at most the tolerance. A class that starts near its solution may end on a formed
    residual, whose bound is checked by the same comparison. At gamma_c = R_SE (sigma_vc =
    sigma_SE), where FLOOR_TOLERANCE and LONG_RESTART were measured: at sigma_vc = 2.5e-17 m^2 a
    class exhausts the basis before its estimate meets the tolerance. Formed ends:
    test_own_state_costs_one_call_per_class (formed_classes = V cold).
    """
    medium, radius = plane_medium(
        SMALL_WINDOW, cross_section=SPIN_EXCHANGE_CROSS_SECTION
    )
    intensity = gaussian(radius, POWER, WAIST)
    solved = _solve(
        medium,
        intensity,
        tolerance=FLOOR_TOLERANCE,
        restart=LONG_RESTART,
        max_restarts=1,
    )
    assert solved.operator_calls <= LONG_RESTART
    assert solved.residual == pytest.approx(
        operator_residuals(medium, intensity, solved.deviation).max(), abs=RESIDUAL_ATOL
    )
    assert FLOOR_TOLERANCE < solved.residual < SOLVE_TOLERANCE


def _unit_slab_solve(generators, outsides):
    """native.slab_solve, cold, of the one-pixel slab: g = 1, one class per S (s^-1) in generators.

    One pixel of box, window and mask and a multiplier of 1 make G * x = tau x, so class v has
    b = tau (S_v - S0_v) p_th and A = 1 - tau (gamma_c + S_v).
    """
    n_velocity = len(generators)
    pixel = (UNIT_SLAB_PIXELS, UNIT_SLAB_PIXELS)
    block = (n_velocity, UNIT_SLAB_GROUND, UNIT_SLAB_GROUND)  # [V, g, g]
    nodes = (UNIT_SLAB_NODES, n_velocity, UNIT_SLAB_GROUND)  # [n_nodes, V, g]
    generator = np.broadcast_to(
        np.reshape(generators, block), (UNIT_SLAB_NODES, *block)
    )
    slab_id = native.slab_create(
        np.ones(pixel), np.ones(pixel), UNIT_SLAB_RATE, np.array(UNIT_SLAB_INTENSITIES),
        generator, np.reshape(outsides, block), pixel, UNIT_SLAB_OFFSET,
    )  # fmt: skip
    try:
        return native.slab_solve(
            slab_id, np.ones(pixel), np.full(UNIT_SLAB_GROUND, UNIT_SLAB_THERMAL), np.ones(nodes, dtype=complex),
            np.ones(nodes), SOLVE_TOLERANCE, KRYLOV_DIMENSION, UNIT_SLAB_RESTARTS,
        )  # fmt: skip
    finally:
        native.slab_destroy(slab_id)


def test_breakdown_ends_its_cycle_on_an_operator_call():
    """A cycle that breaks down is not accepted on its formed residual: the operator checks it.

    The one-pixel slab's Krylov space is span(b), so its first Arnoldi step breaks down; the class
    ends on the true residual after one more call, with delta the closed form.
    """
    solved = _unit_slab_solve((UNIT_SLAB_GENERATOR,), (UNIT_SLAB_OUTSIDE,))
    assert solved.tau == UNIT_SLAB_TAU
    assert solved.operator_calls == BREAKDOWN_CALLS
    assert solved.formed_classes == 0
    assert solved.residual <= SOLVE_TOLERANCE
    np.testing.assert_allclose(
        solved.deviation, UNIT_SLAB_DEVIATION, rtol=UNIT_SLAB_RTOL
    )


def test_nan_in_a_cycle_ends_its_class_and_is_reported():
    """A NaN from the operator inside a cycle ends its class on its next call; residual NaN.

    Class 0 has 1 - tau S = 0, a NaN node inverse: from a finite r0 = b its first Arnoldi step
    gives NaN. Class 1, the breakdown class, is solved after it: the reported NaN survives its
    finite residual (std::max(0.0, NaN) would have dropped it) and its delta is the closed form.
    """
    solved = _unit_slab_solve(
        (SINGULAR_GENERATOR, UNIT_SLAB_GENERATOR), (SINGULAR_OUTSIDE, UNIT_SLAB_OUTSIDE)
    )
    singular, regular = solved.deviation
    assert np.isnan(solved.residual)
    assert solved.operator_calls == len(solved.deviation) * BREAKDOWN_CALLS
    assert solved.formed_classes == 0
    assert np.isnan(singular).all()
    np.testing.assert_allclose(regular, UNIT_SLAB_DEVIATION, rtol=UNIT_SLAB_RTOL)


def _combine_bound(coefficients, arrays):
    """Per element, count eps sum_k |c_k a_k|: count roundings each in ak_combine and NumPy."""
    magnitude = sum(
        abs(c) * np.abs(a) for c, a in zip(coefficients, arrays, strict=True)
    )
    return len(arrays) * np.finfo(np.float64).eps * magnitude


def _raw_combine(out, addresses, count, n):
    """ak_combine's status on raw addresses, coefficients 1."""
    pointers, weights = native._combine_terms((1.0,) * len(addresses), addresses)
    return native._library().ak_combine(out, pointers, weights, count, n)


def test_combine_matches_numpy_and_may_write_over_an_array():
    rng = np.random.default_rng(SEED)
    arrays = tuple(rng.standard_normal(COMBINE_SHAPE) for _ in COMBINE_COEFFICIENTS)
    for count in range(1, native.COMBINE_MAX_TERMS + 1):
        coefficients, terms = COMBINE_COEFFICIENTS[:count], arrays[:count]
        combined = native.combine(coefficients, terms)
        expected = sum(c * a for c, a in zip(coefficients, terms, strict=True))
        assert np.all(
            np.abs(combined - expected) <= _combine_bound(coefficients, terms)
        )
    over = arrays[1].copy()
    addresses = [
        arrays[0].ctypes.data,
        over.ctypes.data,
        *(a.ctypes.data for a in arrays[2:]),
    ]
    pointers, weights = native._combine_terms(COMBINE_COEFFICIENTS, addresses)
    status = native._library().ak_combine(
        over.ctypes.data, pointers, weights, len(arrays), over.size
    )
    assert status == native.AK_OK
    np.testing.assert_array_equal(over, combined)


def test_combine_rejects_arguments():
    one = np.ones(4)
    with pytest.raises(ValueError, match="one coefficient each"):
        native.combine((1.0, 2.0), (one,))
    with pytest.raises(ValueError, match="need 1 to"):
        native.combine((), ())
    with pytest.raises(ValueError, match="need 1 to"):
        native.combine((1.0,) * TOO_MANY_TERMS, (one,) * TOO_MANY_TERMS)
    with pytest.raises(ValueError, match="one shape"):
        native.combine((1.0, 1.0), (one, np.ones(5)))
    out, address = np.empty(4), one.ctypes.data
    arg, align = (
        native.AK_STATUS_NAMES.index("AK_E_ARG"),
        native.AK_STATUS_NAMES.index("AK_E_ALIGN"),
    )
    assert _raw_combine(out.ctypes.data, [address], 0, out.size) == arg
    assert (
        _raw_combine(
            out.ctypes.data, [address] * TOO_MANY_TERMS, TOO_MANY_TERMS, out.size
        )
        == arg
    )
    assert _raw_combine(out.ctypes.data, [address], 1, -1) == arg
    assert _raw_combine(None, [address], 1, out.size) == arg
    assert _raw_combine(out.ctypes.data, [None], 1, out.size) == arg
    assert _raw_combine(out.ctypes.data + ALIGN_OFFSET, [address], 1, 1) == align
    assert _raw_combine(out.ctypes.data, [address + ALIGN_OFFSET], 1, 1) == align
    assert _raw_combine(out.ctypes.data, [address], 1, 0) == native.AK_OK


def test_combine_copies_a_misaligned_array():
    """An array off the ABI's 8-byte alignment is copied, not refused (AK_E_ALIGN)."""
    values = np.random.default_rng(SEED).standard_normal(COMBINE_SHAPE)
    raw = np.empty(values.nbytes + ALIGN_OFFSET, dtype=np.uint8)
    shifted = raw[ALIGN_OFFSET:].view(np.float64).reshape(COMBINE_SHAPE)
    shifted[...] = values
    assert not shifted.flags.aligned
    coefficient = COMBINE_COEFFICIENTS[0]
    np.testing.assert_array_equal(
        native.combine((coefficient,), (shifted,)), coefficient * values
    )


def test_overwrite_writes_the_solution_over_the_start(slab_pixels):
    """ak_slab_solve may write over its initial: each class reads its slice before writing it."""
    medium, radius = plane_medium(slab_pixels)
    intensity = gaussian(radius, POWER, WAIST)
    _, state = chi_map(medium, intensity, method="native")
    warm = WARM_FACTOR * intensity
    reference = _solve(medium, warm, state.deviation)
    start = state.deviation.copy()
    solved = _solve(medium, warm, start, overwrite=True)
    assert solved.deviation is start
    assert solved.operator_calls == reference.operator_calls
    np.testing.assert_array_equal(solved.deviation, reference.deviation)
    np.testing.assert_array_equal(solved.chi, reference.chi)
    assert _solve(medium, warm, overwrite=True).residual <= SOLVE_TOLERANCE
    frozen = state.deviation.copy()
    frozen.flags.writeable = False
    with pytest.raises(ValueError, match="writeable"):
        _solve(medium, warm, frozen, overwrite=True)


def _arrays(state):
    """The deviation and the history of a state."""
    return (state.deviation, *state.history)


def _spied(solver, calls, *args, **kwargs):
    """solver(*args, **kwargs), appending (its `initial`, its result) to calls."""
    call = inspect.signature(solver).bind(*args, **kwargs)
    result = solver(*args, **kwargs)
    calls.append((call.arguments["initial"], result))
    return result


def test_native_march_keeps_the_callers_states_and_the_numpy_start_result(slab_pixels):
    """chi_map writes each slab's solution over the start it formed, never over a state.

    The start from ak_combine costs the operator calls, and gives the chi, of the NumPy start
    sum_k c_k s_k (_expected_start), up to its rounding. A start of order 1 with a history held is the
    last deviation itself, which is not written either.
    """
    medium, radius = plane_medium(slab_pixels)
    *earlier, last = (
        gaussian(radius, POWER * POWER_DRIFT**k, WAIST * WAIST_DRIFT**k)
        for k in range(MARCH_SLABS)
    )
    state, states, kept, calls = None, [], [], []
    spy = functools.partial(_spied, native.slab_solve, calls)
    with mock.patch.object(native, "slab_solve", spy):
        for intensity in earlier:
            _, state = chi_map(medium, intensity, state, method="native")
            states.append(state)
            kept.append(tuple(np.array(a) for a in _arrays(state)))
        chi, _ = chi_map(medium, last, state, method="native")
        ruled = state._replace(start_rule=StartRule(1, False))
        chi_map(medium, last, ruled, method="native")
    for held, copies in zip(states, kept, strict=True):
        for array, copied in zip(_arrays(held), copies, strict=True):
            np.testing.assert_array_equal(array, copied)
    (cold, _), (own, from_own), *extrapolated, (single, from_single) = calls
    assert cold is None
    assert own is states[0].deviation
    assert from_own.deviation is not own
    assert single is state.deviation
    assert from_single.deviation is not single
    for start, solution in extrapolated:  # extrapolated: new arrays
        assert solution.deviation is start
    intensity_sum = float(np.sum(last))
    assert state.start_rule is not None  # the rule chi_map took
    numpy_start = _expected_start(
        medium, state, state.start_rule, "native", intensity_sum
    )
    reference = _solve(medium, last, numpy_start)
    assert extrapolated[-1][1].operator_calls == reference.operator_calls
    assert chi_error(chi, reference.chi, medium.chi_zero) <= START_CHI_RTOL


@pytest.mark.parametrize("grid", ("plane", "radial"))
def test_absolute_drive_scale_changes_nothing(grid):
    """A slab driven 1e-15 to 1e-21 as hard costs the same calls and meets the tolerance in float64."""
    medium, radius = (
        plane_medium(SMALL_WINDOW) if grid == "plane" else _radial_medium(RADIAL_POINTS)
    )
    assert_drive_scale_free(medium, gaussian(radius, POWER, WAIST), "native")
