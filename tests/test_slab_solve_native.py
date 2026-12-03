"""Native tier-2 plane slab solve (ak_slab_solve, chi_map method "native") against method "jax"."""

import copy
import dataclasses
import functools
import gc
import inspect
import math
import pickle
from unittest import mock

import jax
import numpy as np
import pytest
from alkalichi import cuda, native, nonlocal_chi
from alkalichi.ballistic import plane_grid, radial_grid
from alkalichi.nonlocal_chi import (
    CELL_RADIUS,
    EXTRAPOLATION_HISTORY,
    KRYLOV_DIMENSION,
    MAX_RESTARTS,
    RESIDUAL_SLACK,
    SOLVE_TOLERANCE,
    _default_method,
    _slab,
    _slab_data,
    chi_map,
    default_transport,
    nonlocal_medium,
)
from alkalichi.pumping import build_pumping_table, interpolation_weights

pytestmark = pytest.mark.skipif(
    not native.available(), reason="native extension not built"
)

TEMPERATURE = 423.15  # K; owner regime, 150 C (tests/test_nonlocal_chi.py)
DETUNING = -2e9  # Hz from F=2 -> F'=3 (tests/test_nonlocal_chi.py)
WAIST = 2.23e-3  # m; owner beam
POWER = 5.0  # W; owner working point
WINDOW_WIDTH = 12e-3  # m; plane window of tests/test_nonlocal_chi.py, box 150^2 at 64, 300^2 at 128
SMALL_WINDOW = 32  # pixels per side of the window of the cheap tests
WARM_FACTOR = 0.99  # power of the next slab, as after 1 % absorption (benchmarks/bench_slab_stages.py)
CHI_SLACK = 10.0  # max |chi_native - chi_jax| / max |chi_jax - chi_zero| over tolerance
THREAD_COUNTS = (1, 2, 3, 4)  # pool sizes whose chi and state must agree bit for bit
SHORT_RESTART = 3  # Krylov dimension of a restart-cycle test: 354 calls cold at 32^2, 5 cycles a class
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
}  # method of each slab of the march test; the crossings hand mixed box, packed and device histories over
GUESS_COEFFICIENTS = (
    (1.0,),
    (2.0, -1.0),
    (3.0, -3.0, 1.0),
)  # of s_n, s_(n-1), s_(n-2) in the start from 0, 1, 2 earlier deviations: constant, linear, quadratic extrapolation in the slab index (Lagrange through equally spaced points)
SOLVERS = {
    "native": (native, "slab_solve"),
    "jax": (nonlocal_chi, "_solve"),
    "cuda": (cuda, "slab_solve"),
}  # per method, the function chi_map hands its start to, as its argument `initial`
NEEDS_DEVICE = pytest.mark.skipif(
    not cuda.available(), reason="CUDA extension or CUDA device missing"
)  # marks a march that runs method "cuda"
PACKED_NDIM = 3  # axes of a packed deviation (n_velocity, n_g, P); a box one has 4
START_RTOL = 1e-14  # max |start - sum c_k s_k| / max |sum c_k s_k|: rounding, sum |c_k| = 7 times eps 2.2e-16 = 1.6e-15; 0 measured
TAU_RTOL = (
    1e-12  # dwell time, native against nonlocal_chi._dwell_time (rounding of the sums)
)


def _gaussian(radius, power, waist):
    return 2 * power / (math.pi * waist**2) * np.exp(-2 * radius**2 / waist**2)


@functools.cache
def _table():
    return build_pumping_table(TEMPERATURE, DETUNING)


def _medium(window):
    """Plane medium of a window of WINDOW_WIDTH, and the window's radius."""
    table = _table()
    x = (np.arange(window) - (window - 1) / 2) * (WINDOW_WIDTH / window)
    medium = nonlocal_medium(
        plane_grid(x, x, CELL_RADIUS), table, default_transport(table)
    )
    return medium, np.hypot(x[:, None], x[None, :])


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
):
    """native.slab_solve of chi_map's problem (the counts and tau chi_map drops)."""
    table = medium.table
    index, weight = interpolation_weights(table.intensities, intensity)
    return native.slab_solve(
        _slab(medium), intensity, np.asarray(index), np.asarray(weight), table.thermal,
        table.readout if readout is None else readout, table.trace if trace is None else trace,
        tolerance, restart, max_restarts, initial, n_threads,
    )  # fmt: skip


def _chi_error(chi, reference, chi_zero):
    reference = np.asarray(reference)
    return (
        np.abs(np.asarray(chi) - reference).max() / np.abs(reference - chi_zero).max()
    )


@pytest.mark.parametrize("window", [64, 128])
def test_native_matches_jax_cold_and_warm(window):
    medium, radius = _medium(window)
    intensity = _gaussian(radius, POWER, WAIST)
    jax_cold, jax_state = chi_map(medium, intensity, method="jax")
    jax_warm, _ = chi_map(medium, WARM_FACTOR * intensity, jax_state, method="jax")
    cold, state = chi_map(medium, intensity, method="native")
    warm, warm_state = chi_map(medium, WARM_FACTOR * intensity, state, method="native")
    for chi, reference, solved in (
        (cold, jax_cold, state),
        (warm, jax_warm, warm_state),
    ):
        assert (
            _chi_error(chi, reference, medium.chi_zero) <= CHI_SLACK * SOLVE_TOLERANCE
        )
        assert solved.residual <= SOLVE_TOLERANCE
        assert np.asarray(chi).shape == (window, window)


def test_dwell_time_matches_jax():
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    grid, table = medium.grid, medium.table
    *_, tau = _slab_data(
        intensity, table.intensities, table.generator, table.readout, table.trace,
        table.thermal, medium.convolve, medium.mask, medium.weight, grid.window_shape(),
        tuple(grid.box_shape), tuple(grid.offset),
    )  # fmt: skip
    assert _solve(medium, intensity).tau == pytest.approx(float(tau), rel=TAU_RTOL)


def test_dark_slab_is_chi_zero():
    medium, _ = _medium(SMALL_WINDOW)
    chi, state = chi_map(
        medium, np.zeros((SMALL_WINDOW, SMALL_WINDOW)), method="native"
    )
    np.testing.assert_allclose(np.asarray(chi), medium.chi_zero, rtol=1e-14)
    np.testing.assert_array_equal(state.deviation, 0.0)
    assert state.residual == 0.0


def test_own_state_costs_one_call_per_class():
    """The warm start y0 = M^-1 delta0 reproduces delta0: re-solving the same slab only checks it."""
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    cold = _solve(medium, intensity)
    again = _solve(medium, intensity, cold.deviation)
    assert again.operator_calls <= medium.table.n_velocity < cold.operator_calls
    assert again.residual <= SOLVE_TOLERANCE
    np.testing.assert_allclose(again.chi, cold.chi, rtol=1e-12)


def test_states_hand_over_between_methods():
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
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
        assert (
            _chi_error(chi, reference, medium.chi_zero) <= CHI_SLACK * SOLVE_TOLERANCE
        )
    assert packed.deviation.shape == native_state.deviation.shape
    assert box.deviation.shape == jax_state.deviation.shape


def _in_layout(medium, deviation, method):
    """A deviation packed (method "native") or on the box ("jax"), by native.pack or unpack."""
    deviation = np.asarray(deviation)
    mask = np.asarray(medium.mask)
    match (method, deviation.ndim == PACKED_NDIM):
        case ("native" | "cuda", True) | ("jax", False):
            return deviation
        case ("native" | "cuda", False):
            return native.pack(mask, deviation)
        case _:
            return native.unpack(mask, deviation)


def _expected_start(medium, state, held, method):
    """sum_k c_k s_(n-k) over the state's deviation and its first `held` earlier ones."""
    deviations = (state.deviation, *state.history[:held])
    return sum(
        c * _in_layout(medium, d, method)
        for c, d in zip(GUESS_COEFFICIENTS[held], deviations, strict=True)
    )


def _recorded(solver, starts, *args, **kwargs):
    """solver(*args, **kwargs), its `initial` copied to the host into starts before the call.

    Method "cuda" writes the solution over a fresh device start, so it is read before the solve.
    """
    call = inspect.signature(solver).bind(*args, **kwargs)
    starts.append(np.array(call.arguments["initial"]))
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
        pytest.param(methods, marks=[NEEDS_DEVICE] if "cuda" in methods else [])
        for methods in MARCHES.values()
    ],
    ids=MARCHES.keys(),
)
def test_march_extrapolates_the_initial_guess(methods):
    """chi_map starts from the extrapolation; it beats the last deviation; chi stays the cold chi.

    Operator calls of the 5th slab at 32^2 from the start chi_map hands its solver with 0, 1, 2
    earlier deviations, measured on this commit (cold 246): 184, 120, 109 on each march of
    MARCHES; the quadratic start's chi within 0.78-1.12 x SOLVE_TOLERANCE of the cold chi.
    """
    medium, radius = _medium(SMALL_WINDOW)
    *earlier, last = (
        _gaussian(radius, POWER * POWER_DRIFT**k, WAIST * WAIST_DRIFT**k)
        for k in range(MARCH_SLABS)
    )
    state = None
    for intensity, method in zip(earlier, methods, strict=False):
        _, state = chi_map(medium, intensity, state, method=method)
    assert len(state.history) == EXTRAPOLATION_HISTORY
    method = methods[-1]
    calls = []
    for held in range(EXTRAPOLATION_HISTORY + 1):
        cut = state._replace(history=state.history[:held])
        chi, solved, start = _chi_map_start(medium, last, cut, method)
        expected = _expected_start(medium, state, held, method)
        assert np.abs(start - expected).max() <= START_RTOL * np.abs(expected).max()
        packed = _in_layout(medium, start, "native")
        calls.append(_solve(medium, last, packed).operator_calls)
    previous, linear, quadratic = calls
    assert quadratic < linear < previous
    cold, _ = chi_map(medium, last, method=method)
    assert _chi_error(chi, cold, medium.chi_zero) <= CHI_SLACK * SOLVE_TOLERANCE
    assert solved.residual <= SOLVE_TOLERANCE
    assert solved.history[0] is state.deviation
    assert solved.history[1] is state.history[0]


def test_default_method_and_fallback(monkeypatch):
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    assert _default_method(medium, intensity) == "native"
    traced = []
    jax.jit(lambda i: traced.append(_default_method(medium, i)) or i)(intensity)
    assert traced == ["jax"]
    monkeypatch.setattr(native, "_load", lambda: None)
    _, state = chi_map(medium, intensity)
    assert state.deviation.shape[2:] == tuple(medium.grid.box_shape)
    with pytest.raises(ValueError, match="needs the native extension"):
        chi_map(medium, intensity, method="native")


def test_rejects_bad_methods_states_and_arrays():
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    table = medium.table
    with pytest.raises(ValueError, match="unknown method"):
        chi_map(medium, intensity, method="fast")
    radial = nonlocal_medium(radial_grid(64, 25e-3), table, default_transport(table))
    with pytest.raises(ValueError, match="plane grid"):
        chi_map(radial, np.zeros(64), method="native")
    _, state = chi_map(medium, intensity, method="native")
    short = state._replace(deviation=state.deviation[..., :-1])
    for method in ("native", "jax"):
        with pytest.raises(ValueError, match="initial state shape"):
            chi_map(medium, intensity, initial=short, method=method)
    with pytest.raises(RuntimeError, match="did not converge"):
        chi_map(medium, intensity, tolerance=1e-30, method="native")
    with pytest.raises(ValueError, match="intensity, node_index"):
        _solve(medium, intensity[:-1])
    with pytest.raises(RuntimeError, match="AK_E_ARG"):
        _solve(medium, intensity, restart=0)


def test_slab_lives_and_dies_with_its_medium():
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    chi_map(medium, intensity, method="native")
    slab_id = medium.slabs["native"]
    chi_map(medium, intensity, method="native")
    assert medium.slabs["native"] == slab_id
    assert dataclasses.replace(medium).slabs == {}
    del medium
    gc.collect()
    with pytest.raises(ValueError, match="unknown slab"):
        native.slab_solve(
            slab_id, intensity, np.zeros(intensity.shape), intensity, np.zeros(8),
            np.zeros((2, 1, 8)), np.zeros((2, 1, 8)), SOLVE_TOLERANCE, 1, 1,
        )  # fmt: skip


def test_non_finite_residual_raises():
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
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
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    table = medium.table
    with pytest.raises(ValueError, match="the generator's nodes"):
        _solve(medium, intensity, readout=table.readout[:2])
    with pytest.raises(ValueError, match="the generator's nodes"):
        _solve(medium, intensity, trace=table.trace[:2])
    index, weight = interpolation_weights(table.intensities, intensity)
    with pytest.raises(ValueError, match="node_index must be integers"):
        native.slab_solve(
            _slab(medium), intensity, np.asarray(index, dtype=float), np.asarray(weight),
            table.thermal, table.readout, table.trace, SOLVE_TOLERANCE, 1, 1,
        )  # fmt: skip


@pytest.mark.parametrize(
    "duplicate",
    [copy.copy, copy.deepcopy, lambda medium: pickle.loads(pickle.dumps(medium))],
    ids=["copy", "deepcopy", "pickle"],
)
def test_copies_create_their_own_slab(duplicate):
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    chi, _ = chi_map(medium, intensity, method="native")
    original = medium.slabs["native"]
    twin = duplicate(medium)
    assert twin.slabs == {}
    del medium
    gc.collect()
    twin_chi, _ = chi_map(twin, intensity, method="native")
    np.testing.assert_array_equal(np.asarray(twin_chi), np.asarray(chi))
    assert twin.slabs["native"] != original


def test_chi_and_state_are_bitwise_at_any_thread_count():
    medium, radius = _medium(64)
    intensity = _gaussian(radius, POWER, WAIST)
    reference = _solve(medium, intensity, n_threads=THREAD_COUNTS[0])
    for n_threads in THREAD_COUNTS[1:]:
        solution = _solve(medium, intensity, n_threads=n_threads)
        np.testing.assert_array_equal(solution.chi, reference.chi)
        np.testing.assert_array_equal(solution.deviation, reference.deviation)


def test_restart_cycles_converge_and_their_exit_is_reported(monkeypatch):
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    reference = _solve(medium, intensity)
    short = _solve(medium, intensity, restart=SHORT_RESTART)
    assert short.residual <= SOLVE_TOLERANCE
    assert short.operator_calls > reference.operator_calls
    error = _chi_error(short.chi, reference.chi, medium.chi_zero)
    assert error <= CHI_SLACK * SOLVE_TOLERANCE
    cut = _solve(medium, intensity, restart=SHORT_RESTART, max_restarts=1)
    n_velocity = medium.table.generator.shape[1]
    assert cut.residual > RESIDUAL_SLACK * SOLVE_TOLERANCE
    assert cut.operator_calls <= n_velocity * (SHORT_RESTART + 1)
    monkeypatch.setattr(nonlocal_chi, "MAX_RESTARTS", 0)
    with pytest.raises(
        RuntimeError, match=r"did not converge: relative residual 1\.000e"
    ):
        chi_map(medium, intensity, method="native")
    with pytest.raises(RuntimeError, match="AK_E_ARG"):
        _solve(medium, intensity, restart=native.SLAB_MAX_RESTART + 1)
