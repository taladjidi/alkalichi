"""CUDA tier-2 plane slab solve (alkalichi.cuda, chi_map method "cuda") against the CPU library."""

import copy
import ctypes
import functools
import math
import pickle

import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import cuda, native
from alkalichi.ballistic import _rfft_convolve, plane_grid
from alkalichi.nonlocal_chi import (
    CELL_RADIUS,
    EXTRAPOLATION_HISTORY,
    KRYLOV_DIMENSION,
    MAX_RESTARTS,
    SOLVE_TOLERANCE,
    _slab,
    chi_map,
    default_transport,
    nonlocal_medium,
)
from alkalichi.pumping import build_pumping_table, interpolation_weights
from conftest import (
    LOOKUP_ATOL,
    LOOKUP_INTENSITIES,
    LOOKUP_NODE_COUNTS,
    RESIDUAL_ATOL,
    SHORT_RESTART,
    SLAB_MAX_RESTART,
    SYNTHETIC_GROUND,
    class_reference,
    operator_residuals,
    probe_classes,
    synthetic_case,
    two_axis_create_status,
    two_readout_solve_status,
)
from jax import tree_util

TEMPERATURE = 423.15  # K; owner regime, 150 C (tests/test_nonlocal_chi.py)
DETUNING = -2e9  # Hz from F=2 -> F'=3 (tests/test_nonlocal_chi.py)
WAIST = 2.23e-3  # m; owner beam
POWER = 5.0  # W; owner working point
WINDOW_WIDTH = (
    12e-3  # m; plane window of tests/test_slab_solve_native.py, box 150^2 at 64
)
SMALL_WINDOW = 32  # pixels per side of the window of the cheap tests
WARM_FACTOR = 0.99  # power of the next slab, as after 1 % absorption (tests/test_slab_solve_native.py)
CHI_SLACK = (
    10.0  # max |chi_cuda - chi_native| / max |chi_native - chi_zero| over tolerance
)
OPERATOR_RTOL = (
    1e-12  # relative L2 of A M y = A y at tau = 0, as tests/test_slab_native.py RTOL
)
SEED = 20261202  # random y
DARK_CHI_RTOL = 1e-14  # chi of a dark slab against chi_zero: delta = 0 exactly (tests/test_slab_solve_native.py)
COMBINE_SHAPE = (
    3,
    5,
    7,
)  # arrays of the combine test: odd sizes, no vector width divides them
COMBINE_COEFFICIENTS = (
    3.0,
    -3.0,
    1.0,
    0.5,
)  # native.COMBINE_MAX_TERMS terms; the quadratic start's first 3
COPY_SHAPE = (3,)  # device arrays of the copy and out-of-memory tests
ROUND_TRIP_SHAPE = (3, 5)  # device array of the round-trip test
TAU_RTOL = 1e-12  # dwell time, cuda against native (rounding of the sums, tests/test_slab_solve_native.py)
SOLVE_CHI_RTOL = (
    1e-10  # max |chi_cuda - chi_native| / max |chi_native| at one operator-call count
)
COMBINE_RTOL = (
    1e-15  # max |combine - numpy| / max |numpy|: one fused multiply-add per term
)
TOO_MANY = 10**12  # float64 elements no device holds: 8 TB
FAKE_SLAB = -1  # slab id no library returns
SPECIALISED_GROUND = (
    5,
    8,
)  # ground counts with their own kernels (with_ground, native/cpu/slab_pixel.h)
BROKEN_ENTRY = (
    1,
    0,
)  # (kx, ky) multiplier index moved by one ulp; its mirror (-1, 0) is not
POWER_DRIFT = 0.99  # power ratio of consecutive slabs of the march test (tests/test_slab_solve_native.py)
WAIST_DRIFT = 1.01  # waist ratio of consecutive slabs of the march test (tests/test_slab_solve_native.py)
MARCH_SLABS = (
    5  # slabs of the march test, solved in turn (tests/test_slab_solve_native.py)
)
TIGHT_TOLERANCE = 1e-8  # relative residual below the float32 stopping floor 1e-6 (native/cuda/solve.cu STOP_FLOOR)
FAINT = 1e-3  # intensity / first table node: a drive formed from S and S0 is off by up to 10.9 times itself in float32 (class 22), by 3.4e-8 in float64; at 1e-6 the float64 one (jax, native, the float64 solve) is already off by 2.7e-5 (class 20), above the tolerance
VERY_FAINT = 1e-9  # intensity / first table node: the float64 drive from S and S0 is off by 3e-2 here (native/cuda/solve.cu DEVICE_MARGIN)
LINEAR_FAINT = 1e-6  # intensity / first table node of the linearity test's reference: nonlinear by O(1e-6), below SOLVE_TOLERANCE
FLOAT32_SLACK = 2.0  # float64 residual / tolerance of solver "float32": its GMRES stops on its own float32 residual
FAINT_POWER = 0.01  # W; formed in float32 from S and S0, the drive cancelled where S ~ S0 and put up to 2.4e-5 between the weak classes' float32 and float64 residuals at 0.01 W (benchmarks/README.md "Device acceptance"); native/cuda/solve.cu drive_table keeps them within DEVICE_MARGIN
DEVICE_MARGIN = 1e-6  # native/cuda/solve.cu DEVICE_MARGIN: a device-accepted class reports its float32 residual + this
AK_E_SHAPE = native.AK_STATUS_NAMES.index("AK_E_SHAPE")  # ak_status in backend.h
AK_E_ARG = native.AK_STATUS_NAMES.index("AK_E_ARG")  # ak_status in backend.h
FLOAT32_CALLS = 1.5  # operator calls of "float32" or "mixed" / those of "float64": the float32 rounding barely slows the GMRES

needs_device = pytest.mark.skipif(
    not (cuda.available() and native.available()),
    reason="CUDA extension, CUDA device or native extension missing; build with "
    "ALKALICHI_CUDA=1 uv sync (CUDACXX, CUDAHOSTCXX exported) and keep them exported for every "
    "uv run, or use uv run --no-sync",
)


def _gaussian(radius, power, waist):
    return 2 * power / (math.pi * waist**2) * np.exp(-2 * radius**2 / waist**2)


@functools.cache
def _table(*, use_reflection=True):
    return build_pumping_table(TEMPERATURE, DETUNING, use_reflection=use_reflection)


def _medium(window, *, use_reflection=True):
    """Plane medium of a window of WINDOW_WIDTH, and the window's radius."""
    table = _table(use_reflection=use_reflection)
    x = (np.arange(window) - (window - 1) / 2) * (WINDOW_WIDTH / window)
    medium = nonlocal_medium(
        plane_grid(x, x, CELL_RADIUS), table, default_transport(table)
    )
    return medium, np.hypot(x[:, None], x[None, :])


def _drive(table, weight: float, dtype) -> np.ndarray:
    """Drive of every class at a table weight between the first two nodes, as native/cpu/slab_pixel.h forms it."""
    first, second, thermal = (
        np.asarray(x, dtype)
        for x in (table.generator[0], table.generator[1], table.thermal)
    )
    t = dtype(weight)
    mixed = (dtype(1) - t) * first + t * second - first
    return (mixed * thermal[:, None]).sum(axis=-2)


def _even_case() -> dict:
    """The synthetic slab of tests/conftest.py (g = SYNTHETIC_GROUND) with an even multiplier.

    m(kx, ky) is replaced by (m(kx, ky) + m(-kx, ky)) / 2, even to the bit, as the CUDA slab needs.
    """
    case = synthetic_case()
    multiplier = np.asarray(case["multiplier"])
    even = np.mean([multiplier, np.roll(multiplier[::-1], 1, axis=0)], axis=0)
    convolve = tree_util.Partial(_rfft_convolve, multiplier=jnp.asarray(even))
    return {**case, "multiplier": even, "convolve": convolve}


def _chi_error(chi, reference, chi_zero):
    reference = np.asarray(reference)
    return (
        np.abs(np.asarray(chi) - reference).max() / np.abs(reference - chi_zero).max()
    )


@needs_device
@pytest.mark.parametrize("window", [64, 128])
def test_cuda_matches_native_cold_and_warm(window):
    medium, radius = _medium(window)
    intensity = _gaussian(radius, POWER, WAIST)
    cpu_cold, cpu_state = chi_map(medium, intensity, method="native")
    cpu_warm, _ = chi_map(medium, WARM_FACTOR * intensity, cpu_state, method="native")
    cold, state = chi_map(medium, intensity, method="cuda")
    warm, warm_state = chi_map(medium, WARM_FACTOR * intensity, state, method="cuda")
    for chi, reference, solved in (
        (cold, cpu_cold, state),
        (warm, cpu_warm, warm_state),
    ):
        assert (
            _chi_error(chi, reference, medium.chi_zero) <= CHI_SLACK * SOLVE_TOLERANCE
        )
        assert solved.residual <= SOLVE_TOLERANCE
        assert isinstance(solved.deviation, cuda.DeviceArray)
        assert np.asarray(chi).shape == (window, window)


@needs_device
def test_dark_slab_is_chi_zero():
    medium, _ = _medium(SMALL_WINDOW)
    chi, state = chi_map(medium, np.zeros((SMALL_WINDOW, SMALL_WINDOW)), method="cuda")
    np.testing.assert_allclose(np.asarray(chi), medium.chi_zero, rtol=DARK_CHI_RTOL)
    np.testing.assert_array_equal(np.asarray(state.deviation), 0.0)
    assert state.residual == 0.0


def _library_solve(
    library, medium, intensity, initial=None, restart=KRYLOV_DIMENSION, **options
):
    """library.slab_solve of chi_map's problem on the medium's slab of that library.

    options: keywords of cuda.slab_solve (solver); max_restarts, else MAX_RESTARTS; tolerance,
    else SOLVE_TOLERANCE.
    """
    table = medium.table
    method = "cuda" if library is cuda else "native"
    max_restarts = options.pop("max_restarts", MAX_RESTARTS)
    tolerance = options.pop("tolerance", SOLVE_TOLERANCE)
    return library.slab_solve(
        _slab(medium, method), intensity, table.thermal, table.readout, table.trace, tolerance, restart,
        max_restarts, initial, **options,
    )  # fmt: skip


@needs_device
@pytest.mark.parametrize("use_reflection", [True, False], ids=["reduced", "full"])
def test_slab_solve_matches_native(use_reflection):
    """Same GMRES in float64: same calls, tau and chi; the residual the operator's; warm wins.

    Cold, warm and cold at SHORT_RESTART, where the classes restart.
    """
    medium, radius = _medium(SMALL_WINDOW, use_reflection=use_reflection)
    intensity = _gaussian(radius, POWER, WAIST)
    gpu = _library_solve(cuda, medium, intensity, solver="float64")
    cpu = _library_solve(native, medium, intensity)
    gpu_warm = _library_solve(
        cuda, medium, WARM_FACTOR * intensity, gpu.deviation, solver="float64"
    )
    cpu_warm = _library_solve(native, medium, WARM_FACTOR * intensity, cpu.deviation)
    short = (
        _library_solve(
            cuda, medium, intensity, restart=SHORT_RESTART, solver="float64"
        ),
        _library_solve(native, medium, intensity, restart=SHORT_RESTART),
    )
    for solved, reference, drive in (
        (gpu, cpu, intensity),
        (gpu_warm, cpu_warm, WARM_FACTOR * intensity),
        (*short, intensity),
    ):
        assert isinstance(solved.deviation, cuda.DeviceArray)
        assert solved.residual == pytest.approx(
            operator_residuals(medium, drive, solved.deviation).max(), abs=RESIDUAL_ATOL
        )
        assert solved.operator_calls == reference.operator_calls
        assert solved.tau == pytest.approx(reference.tau, rel=TAU_RTOL)
        np.testing.assert_allclose(
            solved.chi,
            reference.chi,
            rtol=0,
            atol=SOLVE_CHI_RTOL * np.abs(reference.chi).max(),
        )
        assert solved.residual <= SOLVE_TOLERANCE
    assert gpu_warm.operator_calls < gpu.operator_calls


@needs_device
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
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    n_velocity = medium.table.n_velocity
    cpu = _library_solve(native, medium, intensity)
    cpu_warm = _library_solve(native, medium, WARM_FACTOR * intensity, cpu.deviation)
    try:
        cuda.configure(certify=certify)
        gpu = _library_solve(cuda, medium, intensity, solver=solver)
        gpu_warm = _library_solve(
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
            _chi_error(solved.chi, reference.chi, medium.chi_zero)
            <= CHI_SLACK * SOLVE_TOLERANCE
        )


@needs_device
@pytest.mark.parametrize("solver", ["mixed", "float64"])
def test_mixed_raises_where_float64_reports_a_miss(solver):
    """No restart: "mixed" stays above the tolerance after its corrections and raises.

    "float64" reports the residual of its start instead, b itself, without an operator call.
    """
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    if solver == "mixed":
        with pytest.raises(
            RuntimeError, match=r"did not converge.*float32 corrections"
        ):
            _library_solve(cuda, medium, intensity, solver=solver, max_restarts=0)
    else:
        solved = _library_solve(cuda, medium, intensity, solver=solver, max_restarts=0)
        assert solved.residual > SOLVE_TOLERANCE
        assert solved.operator_calls == 0


@needs_device
def test_mixed_corrections_reach_a_tolerance_below_float32():
    """At TIGHT_TOLERANCE the float32 GMRES alone stops short; "mixed" gets there by corrections."""
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    alone = _library_solve(
        cuda, medium, intensity, solver="float32", tolerance=TIGHT_TOLERANCE
    )
    assert (
        operator_residuals(medium, intensity, alone.deviation).max() > TIGHT_TOLERANCE
    )
    mixed = _library_solve(
        cuda, medium, intensity, solver="mixed", tolerance=TIGHT_TOLERANCE
    )
    true_residual = operator_residuals(medium, intensity, mixed.deviation).max()
    assert true_residual <= TIGHT_TOLERANCE
    assert mixed.residual == pytest.approx(true_residual, abs=RESIDUAL_ATOL)
    assert (
        mixed.checked_classes == medium.table.n_velocity
    )  # no margin leaves the GMRES an aim above STOP_FLOOR
    exact = _library_solve(
        cuda, medium, intensity, solver="float64", tolerance=TIGHT_TOLERANCE
    )
    assert (
        _chi_error(mixed.chi, exact.chi, medium.chi_zero) <= CHI_SLACK * TIGHT_TOLERANCE
    )


@needs_device
def test_mixed_accepts_a_drive_that_cancels_in_float32():
    """A uniform beam of FAINT x the first table node: formed in float32 from S and S0, its drive is wrong.

    The device interpolates (S_k - S0) p_th formed in float64 (native/cuda/solve.cu drive_table):
    every class is accepted on the device and the deviation is the float64 solve's.
    """
    medium, _ = _medium(SMALL_WINDOW)
    intensity = np.full(
        medium.grid.window_shape(), FAINT * float(medium.table.intensities[1])
    )
    wide = _drive(medium.table, FAINT, np.float64)
    narrow = _drive(medium.table, FAINT, np.float32)
    assert (
        np.linalg.norm(narrow - wide, axis=1) / np.linalg.norm(wide, axis=1)
    ).max() > 1.0
    exact = _library_solve(cuda, medium, intensity, solver="float64")
    mixed = _library_solve(cuda, medium, intensity, solver="mixed")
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


@needs_device
def test_mixed_deviation_is_linear_in_a_very_faint_beam():
    """Closed form, weak-pumping limit: the deviation is linear in the intensity (alkalichi/nonlocal_chi.py).

    Below ~1e-5 of the first node the float64 drive formed from S and S0 cancels, so no float64
    reference exists there; the device's table drive must still give delta(I) / I constant.
    """
    medium, _ = _medium(SMALL_WINDOW)
    node = float(medium.table.intensities[1])
    slopes = []
    for weight in (VERY_FAINT, LINEAR_FAINT):
        intensity = np.full(medium.grid.window_shape(), weight * node)
        solved = _library_solve(cuda, medium, intensity, solver="mixed")
        assert solved.checked_classes == 0
        slopes.append(np.asarray(solved.deviation) / weight)
    np.testing.assert_allclose(
        slopes[0],
        slopes[1],
        rtol=0,
        atol=CHI_SLACK * SOLVE_TOLERANCE * np.abs(slopes[1]).max(),
    )


@needs_device
def test_mixed_accepts_the_weak_classes_of_a_faint_beam():
    """At FAINT_POWER, where S ~ S0, every class is accepted on the device within DEVICE_MARGIN.

    The float32 drive interpolates (S_k - S0) p_th formed in float64 (native/cuda/solve.cu
    drive_table), so it does not cancel: no class is certified, the jax residual meets the
    tolerance and the reported one exceeds it by at least half of DEVICE_MARGIN.
    """
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, FAINT_POWER, WAIST)
    solved = _library_solve(cuda, medium, intensity, solver="mixed")
    true_residual = operator_residuals(medium, intensity, solved.deviation).max()
    assert solved.checked_classes == 0
    assert true_residual + DEVICE_MARGIN / 2 <= solved.residual <= SOLVE_TOLERANCE


@needs_device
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


@needs_device
@pytest.mark.parametrize("power", [POWER, 0.0], ids=["lit", "dark"])
def test_device_intensity_gives_the_host_chi_on_the_device(power):
    # Same solve, same inputs: the chi of a device intensity is the host path's to the bit.
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, power, WAIST)
    host, host_state = chi_map(medium, intensity, method="cuda")
    chi, state = chi_map(medium, cuda.DeviceArray.from_host(intensity), method="cuda")
    assert isinstance(chi, cuda.DeviceArray)
    assert chi.dtype == np.complex128
    assert chi.shape == (SMALL_WINDOW, SMALL_WINDOW)
    np.testing.assert_array_equal(np.asarray(chi), np.asarray(host))
    assert state.residual == host_state.residual
    if power == 0.0:
        np.testing.assert_allclose(np.asarray(chi), medium.chi_zero, rtol=DARK_CHI_RTOL)
    else:
        pass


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


@needs_device
@pytest.mark.parametrize("prepared", ["tau", "tau=0"])
def test_slab_apply_matches_native(prepared):
    """A M y on the GPU and the CPU, prepared on a Gaussian's node weights; at tau = 0, M = 1."""
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    tau = _library_solve(native, medium, intensity).tau if prepared == "tau" else 0.0
    table = medium.table
    _, weight = interpolation_weights(table.intensities, intensity)
    assert 0 < np.min(weight) < np.max(weight) < 1
    _library_solve(cuda, medium, intensity)  # creates the GPU slab
    cuda.slab_prepare(_slab(medium, "cuda"), tau, intensity)
    native.slab_prepare(_slab(medium, "native"), tau, intensity)
    n_velocity, n_ground = table.generator.shape[1:3]
    y = np.random.default_rng(SEED).standard_normal(
        (n_ground, int(np.count_nonzero(medium.mask)))
    )
    for velocity in (0, n_velocity - 1):
        gpu, stage_ms = cuda.slab_apply(_slab(medium, "cuda"), velocity, y)
        cpu, _ = native.slab_apply(_slab(medium, "native"), velocity, y)
        np.testing.assert_allclose(
            gpu, cpu, rtol=0, atol=OPERATOR_RTOL * np.abs(cpu).max()
        )
        assert stage_ms.shape == (native.SLAB_STAGES,) and np.all(stage_ms >= 0)


@needs_device
def test_node_lookup_matches_interpolation_weights():
    """The device lookup of ak_slab_prepare is pumping.interpolation_weights, as the CPU one."""
    case = _even_case()
    window = np.array(LOOKUP_INTENSITIES).reshape(case["window_shape"])
    for count in LOOKUP_NODE_COUNTS:
        nodes = np.asarray(case["intensities"])[:count]
        slab_id = cuda.slab_create(
            np.asarray(case["mask"]), case["multiplier"], case["rate"], nodes,
            np.asarray(case["nodes"])[:count], np.asarray(case["outside"]), case["window_shape"],
            case["offset"],
        )  # fmt: skip
        try:
            with pytest.raises(RuntimeError, match="AK_E_PLAN"):
                cuda.slab_interpolation(slab_id)
            for intensity in (window, case["intensity"]):
                cuda.slab_prepare(slab_id, float(case["tau"]), intensity)
                index, weight = cuda.slab_interpolation(slab_id)
                expected_index, expected_weight = interpolation_weights(
                    nodes, intensity
                )
                np.testing.assert_array_equal(index, expected_index)
                np.testing.assert_allclose(
                    weight, expected_weight, rtol=0, atol=LOOKUP_ATOL
                )
        finally:
            cuda.slab_destroy(slab_id)


@needs_device
def test_non_finite_residual_raises():
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    holed = intensity.copy()
    holed[3, 3] = np.nan
    with pytest.raises(RuntimeError, match="did not converge: relative residual nan"):
        chi_map(medium, holed, method="cuda")
    _, state = chi_map(medium, intensity, method="cuda")
    poisoned = np.full(state.deviation.shape, np.nan)
    assert math.isnan(_library_solve(cuda, medium, intensity, poisoned).residual)


@needs_device
@pytest.mark.parametrize("restart", [0, SLAB_MAX_RESTART + 1])
def test_restart_outside_its_bound_raises(restart):
    medium, radius = _medium(SMALL_WINDOW)
    with pytest.raises(RuntimeError, match="AK_E_ARG"):
        _library_solve(cuda, medium, _gaussian(radius, POWER, WAIST), restart=restart)


@needs_device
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
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    _, state = chi_map(medium, intensity, method="cuda")
    start = cuda.combine((1.0,), (state.deviation,))
    table = medium.table
    solved = cuda.slab_solve(
        _slab(medium, "cuda"), WARM_FACTOR * intensity, table.thermal, table.readout, table.trace, SOLVE_TOLERANCE, KRYLOV_DIMENSION,
        MAX_RESTARTS, start, overwrite=True,
    )  # fmt: skip
    assert solved.deviation is start
    assert solved.residual <= SOLVE_TOLERANCE


@needs_device
def test_out_of_memory_names_the_remedies_and_leaves_no_pending_error():
    with pytest.raises(
        RuntimeError, match=r"out of GPU memory.*history=.*smaller window"
    ):
        cuda.DeviceArray((TOO_MANY,))
    host = np.arange(COPY_SHAPE[0], dtype=np.float64)
    survivor = cuda.combine((1.0,), (cuda.DeviceArray.from_host(host),))
    np.testing.assert_array_equal(np.asarray(survivor), host)


@needs_device
@pytest.mark.parametrize(
    "duplicate",
    [copy.copy, copy.deepcopy, pickle.dumps],
    ids=["copy", "deepcopy", "pickle"],
)
def test_device_array_refuses_copies(duplicate):
    device = cuda.DeviceArray.from_host(np.ones(COPY_SHAPE))
    with pytest.raises(TypeError, match="cannot be copied or pickled"):
        duplicate(device)


@needs_device
def test_states_hand_over_between_methods():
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
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    _, cpu_state = chi_map(medium, intensity, method="native")
    _, gpu_state = chi_map(medium, intensity, method="cuda")
    reference, _ = chi_map(medium, WARM_FACTOR * intensity, method="native")
    from_cpu, _ = chi_map(medium, WARM_FACTOR * intensity, cpu_state, method="cuda")
    from_gpu, _ = chi_map(medium, WARM_FACTOR * intensity, gpu_state, method="native")
    via_jax, _ = chi_map(medium, WARM_FACTOR * intensity, gpu_state, method="jax")
    for chi in (from_cpu, from_gpu, via_jax):
        assert (
            _chi_error(chi, reference, medium.chi_zero) <= CHI_SLACK * SOLVE_TOLERANCE
        )
    handed = _library_solve(native, medium, intensity, np.asarray(gpu_state.deviation))
    assert handed.operator_calls <= medium.table.n_velocity
    assert handed.formed_classes == 0


@needs_device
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
    medium, radius = _medium(SMALL_WINDOW)
    monkeypatch.setattr(cuda, "_load", lambda: None)
    with pytest.raises(ValueError, match="needs the CUDA extension"):
        chi_map(medium, _gaussian(radius, POWER, WAIST), method="cuda")


def test_check_even_accepts_the_kernel_multiplier_and_rejects_one_odd_entry():
    # Pure NumPy, and slab_create checks before it loads the library: runs without CUDA.
    medium, _ = _medium(SMALL_WINDOW)
    multiplier = np.asarray(medium.convolve.keywords["multiplier"])
    native._check_even(multiplier, "CUDA")
    native._check_even(_even_case()["multiplier"], "CUDA")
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
    """Stand-in for the CUDA library whose slab calls report AK_E_MEMORY."""

    @staticmethod
    def ak_slab_create(*_arguments) -> int:
        """Status of a slab the device cannot hold."""
        return cuda.AK_E_MEMORY

    @staticmethod
    def ak_slab_prepare(*_arguments) -> int:
        """Status of an intensity the device cannot hold."""
        return cuda.AK_E_MEMORY


def test_slab_calls_name_the_remedies_when_out_of_memory(monkeypatch):
    # The library is replaced: runs without CUDA.
    case = _even_case()
    shape = native._SlabShape(case["window_shape"], *case["outside"].shape[:2], 0, 0)
    monkeypatch.setattr(cuda, "_load", _OutOfMemory)
    monkeypatch.setitem(cuda._SLABS, FAKE_SLAB, shape)
    with pytest.raises(
        RuntimeError, match=r"^ak_slab_create: out of GPU memory.*smaller window$"
    ):
        cuda.slab_create(
            case["mask"], case["multiplier"], case["rate"], case["intensities"], case["nodes"],
            case["outside"], case["window_shape"], case["offset"],
        )  # fmt: skip
    with pytest.raises(
        RuntimeError, match=r"^ak_slab_prepare: out of GPU memory.*smaller window$"
    ):
        cuda.slab_prepare(FAKE_SLAB, case["tau"], case["intensity"])


@needs_device
def test_generic_ground_count_matches_jax():
    """A M y at g = SYNTHETIC_GROUND, the kernels' generic path (G = 0), against the JAX operator."""
    case = _even_case()
    mask = np.asarray(case["mask"])
    assert SYNTHETIC_GROUND not in SPECIALISED_GROUND
    slab_id = cuda.slab_create(
        mask, case["multiplier"], case["rate"], case["intensities"], np.asarray(case["nodes"]),
        np.asarray(case["outside"]), case["window_shape"], case["offset"],
    )  # fmt: skip
    try:
        cuda.slab_prepare(slab_id, float(case["tau"]), case["intensity"])
        for velocity in probe_classes(case):
            y = np.asarray(case["rhs"][velocity])
            out, _ = cuda.slab_apply(slab_id, velocity, native.pack(mask, y))
            reference = class_reference(y, case, velocity)
            error = np.linalg.norm(native.unpack(mask, out) - reference)
            assert error <= OPERATOR_RTOL * np.linalg.norm(reference)
    finally:
        cuda.slab_destroy(slab_id)


@needs_device
def test_cuda_march_keeps_the_callers_states():
    """chi_map writes each slab's solution over the start it formed, never over a state.

    The first warm slab starts from the state's own deviation, the later ones from new
    extrapolated starts (cuda.combine): no state's deviation or history changes afterwards.
    """
    medium, radius = _medium(SMALL_WINDOW)
    state, states, kept = None, [], []
    for k in range(MARCH_SLABS):
        intensity = _gaussian(radius, POWER * POWER_DRIFT**k, WAIST * WAIST_DRIFT**k)
        _, solved = chi_map(medium, intensity, state, method="cuda")
        assert state is None or solved.deviation is not state.deviation
        state = solved
        states.append(state)
        kept.append(tuple(np.asarray(a) for a in (state.deviation, *state.history)))
    assert len(state.history) == EXTRAPOLATION_HISTORY
    for held, copies in zip(states, kept, strict=True):
        for array, copied in zip((held.deviation, *held.history), copies, strict=True):
            np.testing.assert_array_equal(np.asarray(array), copied)


@needs_device
def test_cuda_create_rejects_two_intensity_axes():
    """The shared tables are built with one axis only: a medium with n_defect_nodes = 2 is AK_E_SHAPE."""
    assert two_axis_create_status(cuda._library()) == AK_E_SHAPE


@needs_device
def test_cuda_solve_rejects_two_readouts():
    """n_readouts = 2 is the CPU library's two-beam solve only: AK_E_SHAPE here."""
    medium, radius = _medium(SMALL_WINDOW)
    chi_map(medium, np.zeros_like(radius), method="cuda")
    status = two_readout_solve_status(
        cuda._library(), medium.slabs["cuda"], cuda._context()
    )
    assert status == AK_E_SHAPE
