"""CUDA tier-2 plane slab solve (alkalichi.cuda, chi_map method "cuda") against the CPU library."""

import copy
import functools
import math
import pickle

import numpy as np
import pytest
from alkalichi import cuda, native
from alkalichi.ballistic import plane_grid
from alkalichi.nonlocal_chi import (
    CELL_RADIUS,
    KRYLOV_DIMENSION,
    MAX_RESTARTS,
    SOLVE_TOLERANCE,
    _slab,
    chi_map,
    default_transport,
    nonlocal_medium,
)
from alkalichi.pumping import build_pumping_table, interpolation_weights
from conftest import operator_residuals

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
TAU_RTOL = 1e-12  # dwell time, cuda against native (rounding of the sums, tests/test_slab_solve_native.py)
SOLVE_CHI_RTOL = (
    1e-10  # max |chi_cuda - chi_native| / max |chi_native| at one operator-call count
)
COMBINE_RTOL = (
    1e-15  # max |combine - numpy| / max |numpy|: one fused multiply-add per term
)
SHORT_RESTART = 3  # Krylov dimension at which the first cycle does not converge (tests/test_slab_solve_native.py)
RESIDUAL_ATOL = 1e-14  # |reported - max_v |b - A delta| / |b| by method "jax"|, as tests/test_slab_solve_native.py
TOO_MANY = 10**12  # float64 elements no device holds: 8 TB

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
    np.testing.assert_allclose(np.asarray(chi), medium.chi_zero, rtol=1e-14)
    np.testing.assert_array_equal(np.asarray(state.deviation), 0.0)
    assert state.residual == 0.0


def _library_solve(library, medium, intensity, initial=None, restart=KRYLOV_DIMENSION):
    """library.slab_solve of chi_map's problem on the medium's slab of that library."""
    table = medium.table
    index, weight = interpolation_weights(table.intensities, intensity)
    method = "cuda" if library is cuda else "native"
    return library.slab_solve(
        _slab(medium, method), intensity, np.asarray(index), np.asarray(weight), table.thermal,
        table.readout, table.trace, SOLVE_TOLERANCE, restart,
        MAX_RESTARTS, initial,
    )  # fmt: skip


@needs_device
@pytest.mark.parametrize("use_reflection", [True, False], ids=["reduced", "full"])
def test_slab_solve_matches_native(use_reflection):
    """Same GMRES in float64: same calls, tau and chi; the residual the operator's; warm wins.

    Cold, warm and cold at SHORT_RESTART, where the classes restart.
    """
    medium, radius = _medium(SMALL_WINDOW, use_reflection=use_reflection)
    intensity = _gaussian(radius, POWER, WAIST)
    gpu = _library_solve(cuda, medium, intensity)
    cpu = _library_solve(native, medium, intensity)
    gpu_warm = _library_solve(cuda, medium, WARM_FACTOR * intensity, gpu.deviation)
    cpu_warm = _library_solve(native, medium, WARM_FACTOR * intensity, cpu.deviation)
    short = (
        _library_solve(library, medium, intensity, restart=SHORT_RESTART)
        for library in (cuda, native)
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
@pytest.mark.parametrize("prepared", ["tau", "tau=0"])
def test_slab_apply_matches_native(prepared):
    """A M y on the GPU and the CPU, prepared on a Gaussian's node weights; at tau = 0, M = 1."""
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    tau = _library_solve(native, medium, intensity).tau if prepared == "tau" else 0.0
    table = medium.table
    index, weight = interpolation_weights(table.intensities, intensity)
    assert 0 < np.min(weight) < np.max(weight) < 1
    _library_solve(cuda, medium, intensity)  # creates the GPU slab
    cuda.slab_prepare(_slab(medium, "cuda"), tau, np.asarray(index), np.asarray(weight))
    native.slab_prepare(
        _slab(medium, "native"), tau, np.asarray(index), np.asarray(weight)
    )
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
@pytest.mark.parametrize("restart", [0, native.SLAB_MAX_RESTART + 1])
def test_restart_outside_its_bound_raises(restart):
    medium, radius = _medium(SMALL_WINDOW)
    with pytest.raises(RuntimeError, match="AK_E_ARG"):
        _library_solve(cuda, medium, _gaussian(radius, POWER, WAIST), restart=restart)


@needs_device
def test_combine_matches_numpy_and_overwrite_reuses_the_start():
    rng = np.random.default_rng(SEED)
    hosts = [rng.standard_normal((3, 5, 7)) for _ in range(native.COMBINE_MAX_TERMS)]
    coefficients = (3.0, -3.0, 1.0, 0.5)
    combined = cuda.combine(coefficients, tuple(map(cuda.DeviceArray.from_host, hosts)))
    expected = sum(c * h for c, h in zip(coefficients, hosts, strict=True))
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
    index, weight = interpolation_weights(table.intensities, WARM_FACTOR * intensity)
    solved = cuda.slab_solve(
        _slab(medium, "cuda"), WARM_FACTOR * intensity, np.asarray(index), np.asarray(weight),
        table.thermal, table.readout, table.trace, SOLVE_TOLERANCE, KRYLOV_DIMENSION,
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
    host = np.arange(3.0)
    survivor = cuda.combine((1.0,), (cuda.DeviceArray.from_host(host),))
    np.testing.assert_array_equal(np.asarray(survivor), host)


@needs_device
@pytest.mark.parametrize(
    "duplicate",
    [copy.copy, copy.deepcopy, pickle.dumps],
    ids=["copy", "deepcopy", "pickle"],
)
def test_device_array_refuses_copies(duplicate):
    device = cuda.DeviceArray.from_host(np.ones(3))
    with pytest.raises(TypeError, match="cannot be copied or pickled"):
        duplicate(device)


@needs_device
def test_states_hand_over_between_methods():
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
    np.testing.assert_allclose(
        np.asarray(gpu_state.deviation),
        cpu_state.deviation,
        atol=CHI_SLACK * SOLVE_TOLERANCE * np.abs(cpu_state.deviation).max(),
    )


@needs_device
def test_device_array_round_trip():
    host = np.random.default_rng(SEED).standard_normal((3, 5))
    device = cuda.DeviceArray.from_host(host)
    np.testing.assert_array_equal(np.asarray(device), host)
    assert np.asarray(device, dtype=np.float32).dtype == np.float32
    with pytest.raises(ValueError, match="no host view"):
        np.array(device, copy=False)


def test_cuda_without_library_raises(monkeypatch):
    medium, radius = _medium(SMALL_WINDOW)
    monkeypatch.setattr(cuda, "_load", lambda: None)
    with pytest.raises(ValueError, match="needs the CUDA extension"):
        chi_map(medium, _gaussian(radius, POWER, WAIST), method="cuda")
