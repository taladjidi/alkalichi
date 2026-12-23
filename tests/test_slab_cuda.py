"""CUDA tier-2 plane slab solve (alkalichi.cuda, chi_map method "cuda") against the CPU library."""

import copy
import ctypes
import functools
import math
import pickle

import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import (
    cuda,
    native,
    slab,
)
from alkalichi.ballistic import plane_grid
from alkalichi.nonlocal_chi import (
    SOLVE_TOLERANCE,
    chi_map,
    chi_maps,
    default_transport,
    two_beam_medium,
)
from alkalichi.pumping import build_two_beam_table
from alkalichi.slab import (
    EXTRAPOLATION_HISTORY,
    KRYLOV_DIMENSION,
    MAX_RESTARTS,
    _slab,
)
from conftest import (
    BROKEN_ENTRY,
    CHI_SLACK,
    DARK_CHI_RTOL,
    LOOKUP_CASE_IDS,
    LOOKUP_CASES,
    OFF_RESONANCE,
    OWNER_POWER as POWER,
    OWNER_TEMPERATURE,
    OWNER_WAIST as WAIST,
    RADIAL_POINTS_CASES,
    RESIDUAL_ATOL,
    SHORT_RESTART,
    SKUPIN_CROSS_SECTION,
    SLAB_MAX_RESTART,
    SMALL_WINDOW,
    SYNTHETIC_CHI_RTOL,
    SYNTHETIC_MULTIPLIER,
    SYNTHETIC_RATE_SCALE,
    SYNTHETIC_TOLERANCE,
    WARM_FACTOR,
    InterfaceOnly,
    chi_error,
    even_case,
    gaussian,
    keep_solve,
    library_solve,
    lookup_case,
    needs_cuda,
    operator_residuals,
    plane_medium,
    radial_medium,
    synthetic_case,
    synthetic_solve,
    two_axis_case,
)

SEED = 20261202  # random y
CONVOLUTION_BOXES = (
    (10, 12), (30, 72), (120, 240), (540, 64), (15, 45), (625, 15), (12, 3125), (14, 12), (12, 13),
)  # fmt: skip
# box sides whose fused transforms take every radix, odd sides and 2 to 5 stages (5 in float32
# only: 3125 complex float64 exceed the shared memory; native/cpu/lit_plan.h plan_axis), then a column and a row that are not 5-smooth: cuFFT
CONVOLUTION_CHI_RTOL = {
    "float64": SYNTHETIC_CHI_RTOL,
    "mixed": SYNTHETIC_CHI_RTOL,
    "float32": 2e-5,
}  # max |chi_cuda - chi_native| / max |chi_native| of each solver; "float32" stops at a residual
# of 1e-6 and reaches 7.5e-7 on the fused boxes, 1.0e-5 on (14, 12) (cuFFT), RTX 3050
LEVEL_SCALES = (
    1.0,
    0.6,
    0.3,
)  # multipliers of a reduced slab's levels, over the first's
WALL_MODES, WALL_SHARE = (
    3,
    0.5,
)  # modes per axis of its wall, whose part is of its flights' order
COMBINE_SHAPE = (
    3,
    5,
    7,
)  # arrays of the combine test: odd sizes, no vector width divides them
RUNS = (
    5,
    7,
    3,
)  # runs, spacing, length of the copy_runs test: entries left between runs and after the last
COMBINE_COEFFICIENTS = (
    3.0,
    -3.0,
    1.0,
    0.5,
)  # native.COMBINE_MAX_TERMS terms; the quadratic's coefficients (exact in float32)
COPY_SHAPE = (3,)  # device arrays of the copy and out-of-memory tests
ROUND_TRIP_SHAPE = (3, 5)  # device array of the round-trip test
TAU_RTOL = 1e-12  # dwell time, cuda against native (rounding of the sums, tests/test_slab_solve_native.py)
SOLVE_CHI_RTOL = 1e-7  # max |chi_cuda - chi_native| / max |chi_native| at one operator-call count: native's float32 Krylov basis (03ce25a) leaves 1.2e-8-2.0e-8 against the float64 CUDA solve (RTX 3050, 2026-12-06; 1e-10 passed before 03ce25a), as tests/test_pumping.py NATIVE_DEVIATION_FLOOR
COMBINE_RTOL = (
    1e-15  # max |combine - numpy| / max |numpy|: one fused multiply-add per term
)
TOO_MANY = 10**12  # float64 elements no device holds: 8 TB
FAKE_SLAB = -1  # slab id no library returns
POWER_DRIFT = 0.99  # power ratio of consecutive slabs of the march test (tests/test_slab_solve_native.py)
WAIST_DRIFT = 1.01  # waist ratio of consecutive slabs of the march test (tests/test_slab_solve_native.py)
MARCH_SLABS = (
    5  # slabs of the march test, solved in turn (tests/test_slab_solve_native.py)
)
TIGHT_TOLERANCE = 1e-8  # relative residual below the float32 stopping floor 1e-6 (native/cuda/solve.cu STOP_FLOOR)
FAINT = 1e-3  # intensity / first table node: formed from S and S0, a drive was off by up to 10.9 times itself in float32 (class 22) and by 3.4e-8 in float64; every method now interpolates the float64 table (native/cpu/slab_tables.h drive_table)
VERY_FAINT = 1e-9  # intensity / first table node: the float64 drive from S and S0 was off by 3e-2 here at e13af42 (native/cpu/gmres_control.h DEVICE_MARGIN)
LINEAR_FAINT = 1e-6  # intensity / first table node of the linearity test's reference: nonlinear by O(1e-6), below SOLVE_TOLERANCE
FLOAT32_SLACK = 2.0  # float64 residual / tolerance of solver "float32": its GMRES stops on its own float32 residual
FAINT_POWER = 0.01  # W; formed in float32 from S and S0, the drive cancelled where S ~ S0 and put up to 2.4e-5 between the weak classes' float32 and float64 residuals at 0.01 W (benchmarks/README.md "Device acceptance"); native/cpu/slab_tables.h drive_table keeps them within DEVICE_MARGIN
DEVICE_MARGIN = 2e-6  # native/cpu/gmres_control.h DEVICE_MARGIN: a device-accepted class reports its float32 residual + this
RADIAL_SOLVERS = (
    "mixed",
    "float64",
)  # cuda.slab_solve solvers: float32 or float64 device GMRES
RADIAL_INTENSITY_ARGUMENT = 1  # cuda.slab_solve's positional index of the intensity
RADIAL_TOLERANCE_ARGUMENT = (
    5  # and of the tolerance (slab_id, intensity, thermal, readout, trace, tolerance)
)
RADIAL_MAX_RESTARTS_ARGUMENT = (
    7  # and of max_restarts (..., tolerance, restart, max_restarts)
)
FULL_BLOCK_POINTS = (
    64  # nodes of the full-block limit: g P = 8 x 64 within RADIAL_BLOCK (2048)
)
FULL_BLOCK_CALLS = (
    4  # operator calls per class when Q = (A M)^-1 (tests/test_slab_metal.py)
)
AK_E_SHAPE = native.AK_STATUS_NAMES.index("AK_E_SHAPE")  # ak_status in backend.h
AK_E_ARG = native.AK_STATUS_NAMES.index("AK_E_ARG")  # ak_status in backend.h
OWN_STATE_WINDOW = 64  # pixels per side of the one-beam own-state window
OWN_STATE_DEFECT_RANGE = (1e1, 1e8)  # W/m^2; its defect axis
OWN_STATE_VELOCITIES = 5  # its Doppler nodes
OWN_STATE_PIXELS = 128  # pixels per side of its window
OWN_STATE_PITCH = 25e-6  # m
OWN_STATE_DEFECT = (0.14, 60e-6)  # W, m; its defect beam
FLOAT32_CALLS = 1.5  # operator calls of "float32" or "mixed" / those of "float64": the float32 rounding barely slows the GMRES


def _drive(table, weight: float, dtype) -> np.ndarray:
    """Drive of every class at a table weight between the first two nodes, as native/cpu/slab_pixel.h forms it."""
    first, second, thermal = (
        np.asarray(x, dtype)
        for x in (table.generator[0], table.generator[1], table.thermal)
    )
    t = dtype(weight)
    mixed = (dtype(1) - t) * first + t * second - first
    return (mixed * thermal[:, None]).sum(axis=-2)


@needs_cuda
@pytest.mark.parametrize("window", [64, 128])
def test_cuda_matches_native_cold_and_warm(window):
    medium, radius = plane_medium(window)
    intensity = gaussian(radius, POWER, WAIST)
    cpu_cold, cpu_state = chi_map(medium, intensity, method="native")
    cpu_warm, _ = chi_map(medium, WARM_FACTOR * intensity, cpu_state, method="native")
    cold, state = chi_map(medium, intensity, method="cuda")
    warm, warm_state = chi_map(medium, WARM_FACTOR * intensity, state, method="cuda")
    for chi, reference, solved in (
        (cold, cpu_cold, state),
        (warm, cpu_warm, warm_state),
    ):
        assert chi_error(chi, reference, medium.chi_zero) <= CHI_SLACK * SOLVE_TOLERANCE
        assert solved.residual <= SOLVE_TOLERANCE
        assert isinstance(solved.deviation, cuda.DeviceArray)
        assert np.asarray(chi).shape == (window, window)


def _one_beam_solve(n_velocity):
    """chi_map of the owner's beam on the 64-per-decade table, as a function of the start."""
    medium, radius = plane_medium(OWN_STATE_WINDOW, n_velocity)
    intensity = gaussian(radius, POWER, WAIST)
    return functools.partial(chi_map, medium, intensity, method="cuda")


def _two_beam_solve():
    """chi_maps on a table of the default density, 8 per decade, as a function of the start."""
    table = build_two_beam_table(
        OWNER_TEMPERATURE,
        *OFF_RESONANCE,
        defect_range=OWN_STATE_DEFECT_RANGE,
        n_velocity=OWN_STATE_VELOCITIES,
    )
    x = (np.arange(OWN_STATE_PIXELS) - OWN_STATE_PIXELS // 2) * OWN_STATE_PITCH
    medium = two_beam_medium(
        plane_grid(x, x, np.inf), table, default_transport(table, np.inf)
    )
    radius = np.hypot(x[:, None], x[None, :])
    fluid = gaussian(radius, POWER, WAIST)
    defect = gaussian(radius, *OWN_STATE_DEFECT)
    return functools.partial(chi_maps, medium, fluid, defect, method="cuda")


@needs_cuda
@pytest.mark.parametrize(
    "case",
    [
        functools.partial(_one_beam_solve, None),
        functools.partial(_one_beam_solve, 19),
        _two_beam_solve,
    ],
    ids=["one-beam", "one-beam-19", "two-beam"],
)
def test_own_state_costs_one_call_per_class(case, monkeypatch):
    """A slab restarted from its own solution takes the call per class that checks it, as with the float64 warm start of c951cef: M^-1 is as good on a coarse two-beam table as on a fine one-beam one."""
    solve = case()
    _, state = solve()
    solutions = []
    monkeypatch.setattr(
        cuda, "slab_solve", functools.partial(keep_solve, solutions, cuda.slab_solve)
    )
    solve(initial=state._replace(history=()))
    (own,) = solutions
    assert own.operator_calls == state.deviation.shape[0]


@needs_cuda
@pytest.mark.parametrize("use_reflection", [True, False], ids=["reduced", "full"])
def test_slab_solve_matches_native(use_reflection):
    """Same GMRES in float64: same steps, tau and chi; the residual the operator's; warm wins.

    Cold, warm and cold at SHORT_RESTART, where the classes restart. The native solve adds two steps
    at a time from the fifth on: a class that closes on the first has paid one operator call more.
    SHORT_RESTART leaves no room for such a block: the calls are equal.

    At sigma_vc = 2.5e-17 m^2 (the default until 2026-12-16): one class of the native solve misses its float32 rounding bound and closes on an operator call (249 calls against 248, box, 2026-12-16).
    """
    medium, radius = plane_medium(
        SMALL_WINDOW,
        cross_section=SKUPIN_CROSS_SECTION,
        use_reflection=use_reflection,
    )
    intensity = gaussian(radius, POWER, WAIST)
    gpu = library_solve(cuda, medium, intensity, solver="float64")
    cpu = library_solve(native, medium, intensity)
    gpu_warm = library_solve(
        cuda, medium, WARM_FACTOR * intensity, gpu.deviation, solver="float64"
    )
    cpu_warm = library_solve(native, medium, WARM_FACTOR * intensity, cpu.deviation)
    short = (
        library_solve(cuda, medium, intensity, restart=SHORT_RESTART, solver="float64"),
        library_solve(native, medium, intensity, restart=SHORT_RESTART),
    )
    classes = gpu.deviation.shape[0]
    for solved, reference, drive, spare_calls in (
        (gpu, cpu, intensity, classes),
        (gpu_warm, cpu_warm, WARM_FACTOR * intensity, classes),
        (*short, intensity, 0),
    ):
        assert isinstance(solved.deviation, cuda.DeviceArray)
        assert solved.residual == pytest.approx(
            operator_residuals(medium, drive, solved.deviation).max(), abs=RESIDUAL_ATOL
        )
        assert 0 <= reference.operator_calls - solved.operator_calls <= spare_calls
        assert solved.tau == pytest.approx(reference.tau, rel=TAU_RTOL)
        np.testing.assert_allclose(
            solved.chi,
            reference.chi,
            rtol=0,
            atol=SOLVE_CHI_RTOL * np.abs(reference.chi).max(),
        )
        assert solved.residual <= SOLVE_TOLERANCE
    assert gpu_warm.operator_calls < gpu.operator_calls


@needs_cuda
@pytest.mark.parametrize(
    ("solver", "certify"),
    [("mixed", False), ("mixed", True), ("float32", False)],
    ids=["mixed", "certified", "float32"],
)
def test_float32_solves_meet_the_tolerance_in_float64(solver, certify):
    """The float32 GMRES, cold and warm, meets the tolerance in float64; chi as the float64 one.

    "mixed" accepts every class on the device at POWER (none is certified): its reported residual
    is a float32 one plus its margin, so it exceeds the jax one by DEVICE_MARGIN less the float32
    error the margin covers (at least half of it). Certified, it checks every class in
    float64 and reports the jax residual; "float32" lands within its rounding of it.
    """
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    n_velocity = medium.table.n_velocity
    cpu = library_solve(native, medium, intensity)
    cpu_warm = library_solve(native, medium, WARM_FACTOR * intensity, cpu.deviation)
    try:
        cuda.configure(certify=certify)
        gpu = library_solve(cuda, medium, intensity, solver=solver)
        gpu_warm = library_solve(
            cuda, medium, WARM_FACTOR * intensity, gpu.deviation, solver=solver
        )
    finally:
        cuda.configure()
    bound = SOLVE_TOLERANCE * (1.0 if solver == "mixed" else FLOAT32_SLACK)
    for solved, reference, drive in (
        (gpu, cpu, intensity),
        (gpu_warm, cpu_warm, WARM_FACTOR * intensity),
    ):
        true_residual = operator_residuals(medium, drive, solved.deviation).max()
        assert true_residual <= bound
        match (solver, certify):
            case ("mixed", True):
                assert solved.residual == pytest.approx(
                    true_residual, abs=RESIDUAL_ATOL
                )
                assert solved.checked_classes == n_velocity
            case ("mixed", False):
                assert (
                    true_residual + DEVICE_MARGIN / 2
                    <= solved.residual
                    <= SOLVE_TOLERANCE
                )
                assert solved.checked_classes == 0
            case _:
                assert solved.residual <= SOLVE_TOLERANCE
                assert solved.checked_classes == 0
        assert solved.operator_calls <= FLOAT32_CALLS * reference.operator_calls
        assert (
            chi_error(solved.chi, reference.chi, medium.chi_zero)
            <= CHI_SLACK * SOLVE_TOLERANCE
        )


@needs_cuda
@pytest.mark.parametrize("solver", ["mixed", "float64"])
def test_mixed_raises_where_float64_reports_a_miss(solver):
    """No restart: "mixed" stays above the tolerance after its corrections and raises.

    "float64" reports the residual of its start instead, b itself, without an operator call.
    """
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    if solver == "mixed":
        with pytest.raises(
            RuntimeError, match=r"did not converge.*corrections of its float64 residual"
        ):
            library_solve(cuda, medium, intensity, solver=solver, max_restarts=0)
    else:
        solved = library_solve(cuda, medium, intensity, solver=solver, max_restarts=0)
        assert solved.residual > SOLVE_TOLERANCE
        assert solved.operator_calls == 0


@needs_cuda
def test_mixed_corrections_reach_a_tolerance_below_float32():
    """At TIGHT_TOLERANCE the float32 GMRES alone stops short; "mixed" gets there by corrections."""
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    alone = library_solve(
        cuda, medium, intensity, solver="float32", tolerance=TIGHT_TOLERANCE
    )
    assert (
        operator_residuals(medium, intensity, alone.deviation).max() > TIGHT_TOLERANCE
    )
    mixed = library_solve(
        cuda, medium, intensity, solver="mixed", tolerance=TIGHT_TOLERANCE
    )
    true_residual = operator_residuals(medium, intensity, mixed.deviation).max()
    assert true_residual <= TIGHT_TOLERANCE
    assert mixed.residual == pytest.approx(true_residual, abs=RESIDUAL_ATOL)
    assert (
        mixed.checked_classes == medium.table.n_velocity
    )  # no margin leaves the GMRES an aim above STOP_FLOOR
    exact = library_solve(
        cuda, medium, intensity, solver="float64", tolerance=TIGHT_TOLERANCE
    )
    assert (
        chi_error(mixed.chi, exact.chi, medium.chi_zero) <= CHI_SLACK * TIGHT_TOLERANCE
    )


@needs_cuda
def test_mixed_accepts_a_drive_that_cancels_in_float32():
    """A uniform beam of FAINT x the first table node: formed in float32 from S and S0, its drive is wrong.

    The device interpolates (S_k - S0) p_th formed in float64 (native/cpu/slab_tables.h drive_table):
    every class is accepted on the device and the deviation is the float64 solve's.
    """
    medium, _ = plane_medium(SMALL_WINDOW)
    intensity = np.full(
        medium.grid.window_shape(), FAINT * float(medium.table.intensities[1])
    )
    wide = _drive(medium.table, FAINT, np.float64)
    narrow = _drive(medium.table, FAINT, np.float32)
    assert (
        np.linalg.norm(narrow - wide, axis=1) / np.linalg.norm(wide, axis=1)
    ).max() > 1.0
    exact = library_solve(cuda, medium, intensity, solver="float64")
    mixed = library_solve(cuda, medium, intensity, solver="mixed")
    assert np.abs(np.asarray(exact.deviation)).max() > 0.0
    assert mixed.checked_classes == 0
    assert (
        operator_residuals(medium, intensity, mixed.deviation).max() <= SOLVE_TOLERANCE
    )
    np.testing.assert_allclose(
        np.asarray(mixed.deviation),
        np.asarray(exact.deviation),
        rtol=0,
        atol=CHI_SLACK * SOLVE_TOLERANCE * np.abs(np.asarray(exact.deviation)).max(),
    )


@needs_cuda
def test_mixed_deviation_is_linear_in_a_very_faint_beam():
    """Closed form, weak-pumping limit: the deviation is linear in the intensity (alkalichi/nonlocal_chi.py).

    Below ~1e-5 of the first node the float64 drive formed from S and S0 cancels, so no float64
    reference exists there; the device's table drive must still give delta(I) / I constant.
    """
    medium, _ = plane_medium(SMALL_WINDOW)
    node = float(medium.table.intensities[1])
    slopes = []
    for weight in (VERY_FAINT, LINEAR_FAINT):
        intensity = np.full(medium.grid.window_shape(), weight * node)
        solved = library_solve(cuda, medium, intensity, solver="mixed")
        assert solved.checked_classes == 0
        slopes.append(np.asarray(solved.deviation) / weight)
    np.testing.assert_allclose(
        slopes[0],
        slopes[1],
        rtol=0,
        atol=CHI_SLACK * SOLVE_TOLERANCE * np.abs(slopes[1]).max(),
    )


@needs_cuda
def test_mixed_accepts_the_weak_classes_of_a_faint_beam():
    """At FAINT_POWER, where S ~ S0, every class is accepted on the device within DEVICE_MARGIN.

    The float32 drive interpolates (S_k - S0) p_th formed in float64 (native/cpu/slab_tables.h
    drive_table), so it does not cancel: no class is certified, the jax residual meets the
    tolerance and the reported one exceeds it by at least half of DEVICE_MARGIN.
    """
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, FAINT_POWER, WAIST)
    solved = library_solve(cuda, medium, intensity, solver="mixed")
    true_residual = operator_residuals(medium, intensity, solved.deviation).max()
    assert solved.checked_classes == 0
    assert true_residual + DEVICE_MARGIN / 2 <= solved.residual <= SOLVE_TOLERANCE


@needs_cuda
def test_configure_rejects_bad_options():
    """ak_cuda_configure takes certify 0 or 1 only, and no NULL; configure() restores the default."""
    lib = cuda._library()
    assert lib.ak_cuda_configure(ctypes.pointer(cuda.Options(2))) == AK_E_SHAPE
    assert lib.ak_cuda_configure(None) == AK_E_ARG
    cuda.configure()


def test_unknown_solver_raises():
    # Checked before the library loads: runs without CUDA.
    with pytest.raises(ValueError, match="unknown solver 'float16'"):
        cuda.slab_solve(
            FAKE_SLAB, None, None, None, None, SOLVE_TOLERANCE, 1, 1, solver="float16"
        )


@needs_cuda
@pytest.mark.parametrize("power", [POWER, 0.0], ids=["lit", "dark"])
def test_device_intensity_gives_the_host_chi_on_the_device(power, slab_pixels):
    # Same solve, same inputs: the chi of a device intensity is the host path's to the bit.
    medium, radius = plane_medium(slab_pixels)
    intensity = gaussian(radius, power, WAIST)
    host, host_state = chi_map(medium, intensity, method="cuda")
    chi, state = chi_map(medium, cuda.DeviceArray.from_host(intensity), method="cuda")
    assert isinstance(chi, cuda.DeviceArray)
    assert chi.dtype == np.complex128
    assert chi.shape == (slab_pixels, slab_pixels)
    np.testing.assert_array_equal(np.asarray(chi), np.asarray(host))
    assert state.residual == host_state.residual
    if power == 0.0:
        np.testing.assert_allclose(np.asarray(chi), medium.chi_zero, rtol=DARK_CHI_RTOL)


@pytest.mark.parametrize(
    "interface",
    [
        {"typestr": "<f4"},
        {"shape": (SMALL_WINDOW, SMALL_WINDOW + 1)},
        {"strides": (8, 8 * SMALL_WINDOW)},
        {"mask": object()},
    ],
    ids=["float32", "shape", "transposed", "masked"],
)
def test_device_intensity_outside_the_contract_raises(interface):
    # Checked before any device call: runs without CUDA.
    window = (SMALL_WINDOW, SMALL_WINDOW)
    array = type("Foreign", (), {})()
    array.__cuda_array_interface__ = {
        "shape": window, "typestr": "<f8", "data": (1, False), "version": 3, **interface,
    }  # fmt: skip
    assert cuda.on_device(array)
    with pytest.raises(ValueError, match="a device intensity must be float64"):
        cuda._device_window(array, window)


@needs_cuda
def test_device_tables_give_the_host_tables_chi():
    # Same solve, same inputs: tables read in place on the device give the uploaded tables' chi to the bit.
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    table = medium.table
    host = library_solve(cuda, medium, intensity)
    device = cuda.slab_solve(
        _slab(medium, "cuda"), intensity, table.thermal,
        cuda.DeviceArray.from_host(table.readout, np.complex128),
        cuda.DeviceArray.from_host(table.trace), SOLVE_TOLERANCE, KRYLOV_DIMENSION, MAX_RESTARTS,
    )  # fmt: skip
    np.testing.assert_array_equal(device.chi, host.chi)
    assert device.residual == host.residual


@pytest.mark.parametrize(
    "interface",
    [{"typestr": "<f4"}, {"strides": (8, 8 * SMALL_WINDOW)}, {"mask": object()}],
    ids=["float32", "transposed", "masked"],
)
def test_device_table_outside_the_contract_raises(interface):
    # Checked before any device call: runs without CUDA.
    array = type("Foreign", (), {})()
    array.__cuda_array_interface__ = {
        "shape": (SMALL_WINDOW, SMALL_WINDOW), "typestr": "<f8", "data": (1, False), "version": 3,
        **interface,
    }  # fmt: skip
    with pytest.raises(ValueError, match="a device table must be float64"):
        cuda._device_table(array, np.float64)


def test_device_table_is_a_stand_in_and_its_address():
    array = type("Foreign", (), {})()
    array.__cuda_array_interface__ = {
        "shape": (2, 3), "typestr": "<c16", "data": (4096, False), "version": 3,
    }  # fmt: skip
    host, address = cuda._device_table(array, np.complex128)
    assert (host.shape, host.dtype, address) == ((2, 3), np.complex128, 4096)
    table = np.zeros((2, 3))
    assert cuda._device_table(table, np.float64) == (table, None)


@needs_cuda
def test_non_finite_residual_raises():
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    holed = intensity.copy()
    holed[3, 3] = np.nan
    with pytest.raises(RuntimeError, match="did not converge: relative residual nan"):
        chi_map(medium, holed, method="cuda")
    poisoned = np.full(library_solve(cuda, medium, intensity).deviation.shape, np.nan)
    assert math.isnan(library_solve(cuda, medium, intensity, poisoned).residual)


@needs_cuda
@pytest.mark.parametrize("restart", [0, SLAB_MAX_RESTART + 1])
def test_restart_outside_its_bound_raises(restart):
    medium, radius = plane_medium(SMALL_WINDOW)
    with pytest.raises(RuntimeError, match="AK_E_ARG"):
        library_solve(cuda, medium, gaussian(radius, POWER, WAIST), restart=restart)


@needs_cuda
def test_combine_matches_numpy_and_overwrite_reuses_the_start():
    rng = np.random.default_rng(SEED)
    hosts = [rng.standard_normal(COMBINE_SHAPE) for _ in COMBINE_COEFFICIENTS]
    combined = cuda.combine(
        COMBINE_COEFFICIENTS, tuple(map(cuda.DeviceArray.from_host, hosts))
    )
    expected = sum(c * h for c, h in zip(COMBINE_COEFFICIENTS, hosts, strict=True))
    np.testing.assert_allclose(
        np.asarray(combined),
        expected,
        rtol=0,
        atol=COMBINE_RTOL * np.abs(expected).max(),
    )
    with pytest.raises(ValueError, match="one coefficient each"):
        cuda.combine((1.0,), (combined, combined))
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    _, state = chi_map(medium, intensity, method="cuda")
    start = cuda.combine((1.0,), (state.deviation,))
    table = medium.table
    solved = cuda.slab_solve(
        _slab(medium, "cuda"), WARM_FACTOR * intensity, table.thermal, table.readout, table.trace, SOLVE_TOLERANCE, KRYLOV_DIMENSION,
        MAX_RESTARTS, start, overwrite=True,
    )  # fmt: skip
    assert solved.deviation is start
    assert solved.residual <= SOLVE_TOLERANCE


@needs_cuda
def test_combine_refuses_complex_arrays():
    array = cuda.DeviceArray(COMBINE_SHAPE, np.complex128)
    with pytest.raises(ValueError, match="float64 DeviceArrays"):
        cuda.combine((1.0,), (array,))


@needs_cuda
def test_copy_runs_equals_the_numpy_slice():
    runs, spacing, length = RUNS
    host = np.arange(runs * spacing + 1, dtype=np.float64)
    array = cuda.DeviceArray.from_host(host)
    np.testing.assert_array_equal(
        cuda.copy_runs(array, runs, spacing, length),
        host[: runs * spacing].reshape(runs, spacing)[:, :length],
    )
    np.testing.assert_array_equal(slab._sample(array), slab._sample(host))
    with pytest.raises(ValueError, match="float64 DeviceArray"):
        cuda.copy_runs(array, runs + 1, spacing, length)
    with pytest.raises(ValueError, match="float64 DeviceArray"):
        complex_array = cuda.DeviceArray(COMBINE_SHAPE, np.complex128)
        cuda.copy_runs(complex_array, 1, 1, 1)


@needs_cuda
def test_out_of_memory_names_the_remedies_and_leaves_no_pending_error():
    with pytest.raises(
        RuntimeError, match=r"out of GPU memory.*history=.*smaller window"
    ):
        cuda.DeviceArray((TOO_MANY,))
    host = np.arange(COPY_SHAPE[0], dtype=np.float64)
    survivor = cuda.combine((1.0,), (cuda.DeviceArray.from_host(host),))
    np.testing.assert_array_equal(np.asarray(survivor), host)


@needs_cuda
@pytest.mark.parametrize(
    "duplicate",
    [copy.copy, copy.deepcopy, pickle.dumps],
    ids=["copy", "deepcopy", "pickle"],
)
def test_device_array_refuses_copies(duplicate):
    device = cuda.DeviceArray.from_host(np.ones(COPY_SHAPE))
    with pytest.raises(TypeError, match="cannot be copied or pickled"):
        duplicate(device)


@needs_cuda
def test_states_hand_over_between_methods(slab_pixels):
    """Each method's state starts the others; the GPU state is a converged native state.

    The deviations are not compared entry by entry: GMRES in float32 and in float64 stop at
    different points that both meet the residual tolerance, and the operator stretches that
    residual ball into deviations 1e2 to 3.3e2 x tolerance x max |delta| from the converged one
    (this window, tolerance 1e-7 to 1e-5; 72 to 151 x at sigma_vc = sigma_SE), against at most
    0.54 x on chi (box RTX 3050, 2026-12-04). The handed-over state is checked on the solver's
    own contract instead: native re-solving the same slab from the GPU deviation only checks it,
    one operator call per class, as from its own state (tests/test_slab_solve_native.py
    test_own_state_costs_one_call_per_class).
    """
    medium, radius = plane_medium(slab_pixels)
    intensity = gaussian(radius, POWER, WAIST)
    _, cpu_state = chi_map(medium, intensity, method="native")
    _, gpu_state = chi_map(medium, intensity, method="cuda")
    reference, _ = chi_map(medium, WARM_FACTOR * intensity, method="native")
    from_cpu, _ = chi_map(medium, WARM_FACTOR * intensity, cpu_state, method="cuda")
    from_gpu, _ = chi_map(medium, WARM_FACTOR * intensity, gpu_state, method="native")
    via_jax, _ = chi_map(medium, WARM_FACTOR * intensity, gpu_state, method="jax")
    for chi in (from_cpu, from_gpu, via_jax):
        assert chi_error(chi, reference, medium.chi_zero) <= CHI_SLACK * SOLVE_TOLERANCE
    whole = library_solve(
        cuda, medium, intensity
    )  # library_solve's slab: the whole cell
    handed = library_solve(native, medium, intensity, np.asarray(whole.deviation))
    assert handed.operator_calls <= medium.table.n_velocity
    assert handed.formed_classes == 0


@needs_cuda
def test_device_array_round_trip():
    host = np.random.default_rng(SEED).standard_normal(ROUND_TRIP_SHAPE)
    device = cuda.DeviceArray.from_host(host)
    np.testing.assert_array_equal(np.asarray(device), host)
    # jnp.asarray reads __jax_array__ (a host copy): a CPU JAX must still get the values.
    np.testing.assert_array_equal(np.asarray(jnp.asarray(device)), host)
    assert np.asarray(device, dtype=np.float32).dtype == np.float32
    with pytest.raises(ValueError, match="no host view"):
        np.array(device, copy=False)


def test_cuda_without_library_raises(monkeypatch):
    medium, radius = plane_medium(SMALL_WINDOW)
    monkeypatch.setattr(cuda, "_load", lambda: None)
    with pytest.raises(ValueError, match="needs the CUDA extension"):
        chi_map(medium, gaussian(radius, POWER, WAIST), method="cuda")


def test_check_even_accepts_the_kernel_multiplier_and_rejects_one_odd_entry():
    # Pure NumPy, and slab_create checks before it loads the library: runs without CUDA.
    medium, _ = plane_medium(SMALL_WINDOW)
    multiplier = np.asarray(medium.convolve.keywords["multiplier"])
    native._check_even(multiplier, "CUDA")
    native._check_even(even_case(synthetic_case())["multiplier"], "CUDA")
    odd = multiplier.copy()
    odd[BROKEN_ENTRY] = np.nextafter(odd[BROKEN_ENTRY], np.inf)
    with pytest.raises(ValueError, match="the CUDA slab needs an even multiplier"):
        native._check_even(odd, "CUDA")
    with pytest.raises(ValueError, match="the CUDA slab needs an even multiplier"):
        cuda.slab_create(
            medium.mask, odd, medium.transport.rate, medium.table.intensities,
            medium.table.generator, medium.outside, medium.grid.window_shape(), tuple(medium.grid.offset),
        )  # fmt: skip


class _OutOfMemory:
    """Stand-in for the CUDA library whose ak_slab_create reports AK_E_MEMORY."""

    @staticmethod
    def ak_slab_create(*_arguments) -> int:
        """Status of a slab the device cannot hold."""
        return cuda.AK_E_MEMORY


def test_slab_create_names_the_remedies_when_out_of_memory(monkeypatch):
    # The library is replaced: runs without CUDA.
    case = even_case(synthetic_case())
    monkeypatch.setattr(cuda, "_load", _OutOfMemory)
    with pytest.raises(
        RuntimeError, match=r"^ak_slab_create: out of GPU memory.*smaller window$"
    ):
        cuda.slab_create(
            case["mask"], case["multiplier"], case["rate"], case["intensities"], case["nodes"],
            case["outside"], case["window_shape"], case["offset"],
        )  # fmt: skip


@needs_cuda
def test_cuda_march_keeps_the_callers_states(slab_pixels):
    """chi_map writes each slab's solution over the start it formed, never over a state.

    The first warm slab starts from the state's own deviation, the later ones from new
    extrapolated starts (cuda.combine): no state's deviation or history changes afterwards.
    """
    medium, radius = plane_medium(slab_pixels)
    state, states, kept = None, [], []
    for k in range(MARCH_SLABS):
        intensity = gaussian(radius, POWER * POWER_DRIFT**k, WAIST * WAIST_DRIFT**k)
        _, solved = chi_map(medium, intensity, state, method="cuda")
        assert state is None or solved.deviation is not state.deviation
        state = solved
        states.append(state)
        kept.append(tuple(np.asarray(a) for a in (state.deviation, *state.history)))
    assert len(state.history) == EXTRAPOLATION_HISTORY
    for held, copies in zip(states, kept, strict=True):
        for array, copied in zip((held.deviation, *held.history), copies, strict=True):
            np.testing.assert_array_equal(np.asarray(array), copied)


@needs_cuda
@pytest.mark.parametrize("count", LOOKUP_CASES, ids=LOOKUP_CASE_IDS)
def test_synthetic_solve_matches_native(count):
    """The cuda solve of a synthetic case gives native's chi, through the node lookup and g = 3.

    The device lookup of the solve's prepare (one axis; the flat node i n_d + k of two) against
    native's, which tests/test_slab_native.py checks against pumping.interpolation_weights; and
    the generic ground-count kernels (G = 0 of with_ground, native/cpu/slab_pixel.h).
    """
    case = lookup_case(count)
    reference = synthetic_solve(native, case)
    solved = synthetic_solve(cuda, case, solver="float64")
    assert max(solved.residual, reference.residual) <= SYNTHETIC_TOLERANCE
    np.testing.assert_allclose(
        solved.chi,
        reference.chi,
        rtol=0,
        atol=SYNTHETIC_CHI_RTOL * np.abs(reference.chi).max(),
    )


def _boxed(case, box):
    """The synthetic case in a corner of a larger box, with a random even multiplier of its own."""
    mask = np.zeros(box)
    rows, columns = np.shape(case["mask"])
    mask[:rows, :columns] = case["mask"]
    rng = np.random.default_rng(SEED)
    multiplier = rng.uniform(
        *SYNTHETIC_MULTIPLIER, (box[0], np.fft.rfftfreq(box[1]).size)
    )
    return even_case({**case, "mask": mask, "multiplier": multiplier})


@needs_cuda
@pytest.mark.parametrize("solver", CONVOLUTION_CHI_RTOL)
@pytest.mark.parametrize("box", CONVOLUTION_BOXES)
def test_convolution_matches_native_on_every_box(box, solver):
    """The cuda solve gives native's chi whatever radices, or cuFFT, transform the box.

    "float32" has no float64 correction: an inexact float32 transform would show in its chi.
    """
    case = _boxed(synthetic_case(), box)
    reference = synthetic_solve(native, case).chi
    np.testing.assert_allclose(
        synthetic_solve(cuda, case, solver=solver).chi,
        reference,
        rtol=0,
        atol=CONVOLUTION_CHI_RTOL[solver] * np.abs(reference).max(),
    )


def _reduced_case(case, box):
    """_boxed as a reduced slab of random levels: one multiplier per level, wall modes and a drive."""
    boxed = _boxed(case, box)
    rng = np.random.default_rng(SEED)
    drive_shape = np.shape(case["nodes"])[:-1]
    level = np.arange(drive_shape[-1]) % len(LEVEL_SCALES)
    modes = (rng.uniform(-1.0, 1.0, (side, WALL_MODES)) for side in box)
    core = rng.uniform(-1.0, 1.0, (len(LEVEL_SCALES), WALL_MODES**2, WALL_MODES**2))
    # the wall's part of the operator below WALL_SHARE of the multipliers' largest value
    pixels = np.count_nonzero(boxed["mask"])
    core *= WALL_SHARE * SYNTHETIC_MULTIPLIER[1] / (WALL_MODES**4 * pixels)
    reduction = native.Reduction(
        level,
        np.multiply.outer(LEVEL_SCALES, boxed["multiplier"]),
        *modes,
        core,
        rng.uniform(0.0, SYNTHETIC_RATE_SCALE, drive_shape),
    )
    return {**boxed, "rate": 0.0, "reduction": reduction}


@needs_cuda
@pytest.mark.parametrize("solver", CONVOLUTION_CHI_RTOL)
@pytest.mark.parametrize("box", CONVOLUTION_BOXES)
@pytest.mark.parametrize("build", [synthetic_case, two_axis_case])
def test_reduced_solve_matches_native_on_every_box(build, box, solver):
    """A reduced slab's chi is native's: two components of one field have two multipliers.

    On the fused boxes by pairs of columns, by cuFFT on the others; and the wall's modes.
    """
    case = _reduced_case(build(), box)
    reference = synthetic_solve(native, case).chi
    np.testing.assert_allclose(
        synthetic_solve(cuda, case, solver=solver).chi,
        reference,
        rtol=0,
        atol=CONVOLUTION_CHI_RTOL[solver] * np.abs(reference).max(),
    )


def _no_host_copy(array):
    """Stand for cuda.host_copy where it must not be called."""
    raise AssertionError("cuda.host_copy was called")


def test_on_host_reads_a_jax_array_by_asarray(monkeypatch):
    # A jax.Array has the interface on a CUDA jaxlib: it is still read by np.asarray.
    values = np.random.default_rng(SEED).standard_normal(ROUND_TRIP_SHAPE)
    monkeypatch.setattr(cuda, "host_copy", _no_host_copy)
    np.testing.assert_array_equal(slab._on_host(jnp.asarray(values)), values)


@needs_cuda
def test_on_host_copies_an_interface_only_array():
    values = np.random.default_rng(SEED).standard_normal(ROUND_TRIP_SHAPE)
    device = InterfaceOnly(cuda.DeviceArray.from_host(values))
    np.testing.assert_array_equal(slab._on_host(device), values)


def _medium_of(kind):
    """The plane or radial medium of the interface-only test, and its radius."""
    if kind == "plane":
        return plane_medium(SMALL_WINDOW)
    else:
        return radial_medium(RADIAL_POINTS_CASES[0])


@needs_cuda
@pytest.mark.parametrize("kind", ["plane", "radial"], ids=["plane", "radial"])
def test_an_interface_only_intensity_gives_the_host_chi(kind):
    # A CuPy intensity has no usable __array__: the sum of I is read through the interface.
    medium, radius = _medium_of(kind)
    intensity = gaussian(radius, POWER, WAIST)
    host, host_state = chi_map(medium, intensity, method="cuda")
    device = InterfaceOnly(cuda.DeviceArray.from_host(intensity))
    chi, state = chi_map(medium, device, method="cuda")
    np.testing.assert_array_equal(np.asarray(chi), np.asarray(host))
    assert state.residual == host_state.residual


def _with_solver(monkeypatch, solver):
    """Make chi_map's cuda.slab_solve calls use `solver`."""
    solve = cuda.slab_solve
    monkeypatch.setattr(
        cuda, "slab_solve", lambda *a, **k: solve(*a, **{**k, "solver": solver})
    )


@needs_cuda
@pytest.mark.parametrize("solver", RADIAL_SOLVERS)
@pytest.mark.parametrize("points", RADIAL_POINTS_CASES)
def test_radial_matches_native_cold_and_warm(monkeypatch, points, solver):
    """The batched radial GMRES meets the tolerance in float64 and gives native's chi."""
    medium, radius = radial_medium(points)
    intensity = gaussian(radius, POWER, WAIST)
    native_cold, native_state = chi_map(medium, intensity, method="native")
    native_warm, _ = chi_map(
        medium, WARM_FACTOR * intensity, native_state, method="native"
    )
    _with_solver(monkeypatch, solver)
    cold, state = chi_map(medium, intensity, method="cuda")
    warm, warm_state = chi_map(medium, WARM_FACTOR * intensity, state, method="cuda")
    for chi, reference, solved, beam in (
        (cold, native_cold, state, intensity),
        (warm, native_warm, warm_state, WARM_FACTOR * intensity),
    ):
        assert (
            chi_error(np.asarray(chi), reference, medium.chi_zero)
            <= CHI_SLACK * SOLVE_TOLERANCE
        )
        assert solved.residual <= SOLVE_TOLERANCE
        true = operator_residuals(medium, beam, solved.deviation)
        assert true.max() <= SOLVE_TOLERANCE


@needs_cuda
def test_radial_full_block_is_the_direct_solve(monkeypatch):
    """With every cell node in the coarse block, Q = (A M)^-1 up to float32: a class ends in a cycle."""
    monkeypatch.setattr(slab, "RADIAL_BLOCK_RADIUS", np.inf)
    medium, radius = radial_medium(FULL_BLOCK_POINTS)
    assert slab._block_pixels(medium) == np.count_nonzero(medium.mask)
    intensity = gaussian(radius, POWER, WAIST)
    solutions = []
    solve = cuda.slab_solve
    monkeypatch.setattr(
        cuda,
        "slab_solve",
        lambda *a, **k: solutions.append(solve(*a, **k)) or solutions[-1],
    )
    _, state = chi_map(medium, intensity, method="cuda")
    assert solutions[0].operator_calls <= FULL_BLOCK_CALLS * medium.table.n_velocity
    assert (
        operator_residuals(medium, intensity, state.deviation).max() <= SOLVE_TOLERANCE
    )


def _record_lit_radial_solve(monkeypatch, points=RADIAL_POINTS_CASES[0]):
    """Run a lit radial chi_map of `points` nodes on cuda and return the medium (it owns the slab), solve, its slab_solve call (args, kwargs) and the state."""
    medium, radius = radial_medium(points)
    calls = []
    solve = cuda.slab_solve
    monkeypatch.setattr(
        cuda, "slab_solve", lambda *a, **k: calls.append((a, k)) or solve(*a, **k)
    )
    _, state = chi_map(medium, gaussian(radius, POWER, WAIST), method="cuda")
    monkeypatch.setattr(cuda, "slab_solve", solve)
    args, kwargs = calls[0]
    return medium, solve, args, kwargs, state


def _replaced(args, index, value):
    """The tuple args with args[index] replaced by value."""
    return (*args[:index], value, *args[index + 1 :])


@needs_cuda
def test_radial_warm_dark_class_is_zero(monkeypatch):
    """A radial class with a zero reference ends at delta 0 and residual 0 from a nonzero start, as the CPU's."""
    _medium, solve, args, kwargs, state = _record_lit_radial_solve(
        monkeypatch
    )  # the medium owns the slab
    dark = np.zeros_like(np.asarray(args[RADIAL_INTENSITY_ARGUMENT]))
    args = _replaced(args, RADIAL_INTENSITY_ARGUMENT, dark)
    solution = solve(
        *args, **{**kwargs, "initial": state.deviation, "overwrite": False}
    )
    assert solution.residual == 0.0
    np.testing.assert_array_equal(np.asarray(solution.deviation), 0.0)


@needs_cuda
def test_radial_tight_tolerance_is_met_by_corrections(monkeypatch):
    """Below the float32 floor, the float64 check sends each class to correction solves that meet the tolerance."""
    medium, solve, args, kwargs, _ = _record_lit_radial_solve(monkeypatch)
    args = _replaced(args, RADIAL_TOLERANCE_ARGUMENT, TIGHT_TOLERANCE)
    solution = solve(*args, **kwargs)
    n_velocity = medium.table.n_velocity
    assert solution.residual <= TIGHT_TOLERANCE
    assert (
        solution.checked_classes >= 2 * n_velocity
    )  # every class corrected once at least
    true = operator_residuals(
        medium, gaussian(medium.grid.r, POWER, WAIST), solution.deviation
    ).max()
    assert abs(solution.residual - true) <= RESIDUAL_ATOL


@needs_cuda
def test_radial_exhausted_refinements_raise(monkeypatch):
    """With no restarts left, a class the corrections cannot bring under the tolerance raises."""
    _medium, solve, args, kwargs, _ = _record_lit_radial_solve(monkeypatch)
    args = _replaced(args, RADIAL_MAX_RESTARTS_ARGUMENT, 0)
    with pytest.raises(RuntimeError, match="did not converge"):
        solve(*args, **kwargs)
