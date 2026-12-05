"""Metal tier-2 plane slab solve (alkalichi.metal, chi_map method "metal") against the CPU library.

The GPU solves in float32; each class is accepted on the device by the measured margin or checked
in float64 on the CPU: residuals are checked against the float64 operator
(conftest.operator_residuals), chi against the float64 native solve.
"""

import functools
import math

import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import metal, native, nonlocal_chi
from alkalichi.ballistic import _rfft_convolve, plane_grid, radial_grid
from alkalichi.constants import (
    SPIN_EXCHANGE_CROSS_SECTION,
    VELOCITY_CHANGING_CROSS_SECTION,
)
from alkalichi.nonlocal_chi import (
    CELL_RADIUS,
    EXTRAPOLATION_HISTORY,
    KRYLOV_DIMENSION,
    MAX_RESTARTS,
    SOLVE_TOLERANCE,
    SlabState,
    Transport,
    _default_method,
    _slab,
    chi_map,
    default_transport,
    nonlocal_medium,
)
from alkalichi.pumping import build_pumping_table
from conftest import (
    RESIDUAL_ATOL,
    SYNTHETIC_GROUND,
    class_reference,
    operator_residuals,
    probe_classes,
    synthetic_case,
    two_axis_create_status,
    two_readout_solve_status,
)
from jax import tree_util
from test_nonlocal_chi import TRANSIT_TABLE, _tier1

TEMPERATURE = 423.15  # K; owner regime, 150 C (tests/test_nonlocal_chi.py)
DETUNING = -2e9  # Hz from F=2 -> F'=3 (tests/test_nonlocal_chi.py)
WAIST = 2.23e-3  # m; owner beam
POWER = 5.0  # W; owner working point
WINDOW_WIDTH = 12e-3  # m; plane window of tests/test_slab_cuda.py
SMALL_WINDOW = 32  # pixels per side of the window of the cheap tests
FEW_CLASSES = 3  # velocity classes of the few-classes test: fewer than metal.LANES
GRID_LANES_AT = (
    (128, 4),
    (256, 3),
    (512, 2),
)  # window side in pixels, and the lanes the default takes there (native/metal/solve.cpp GRID_LANES)
MEMORY_WINDOW = 128  # pixels per side: a 288^2 box (nonlocal_chi.METAL_MIN_BOX_PIXELS)
FLOOR_WINDOW = 128  # pixels per side of the float32 floor test (mixed-precision study)
WARM_FACTOR = (
    0.99  # power of the next slab, as after 1 % absorption (tests/test_slab_cuda.py)
)
POWER_DRIFT = 0.99  # power ratio of consecutive march slabs (tests/test_slab_cuda.py)
WAIST_DRIFT = 1.01  # waist ratio of consecutive march slabs (tests/test_slab_cuda.py)
MARCH_SLABS = 4  # slabs of the march test; the last starts from a full history
SEED = 20261202  # random y
APPLY_RTOL = 1e-6  # max |A M y metal - native| / max |native|: float32 operator, 4.0e-7 at 512^2 (benchmarks/profiles/2026-12-03-metal-kernels.md)
CHI_RTOL = 2e-6  # max |chi_metal - chi_native| / max |chi_native - chi_zero| at the same tolerance with host_check (the same GMRES steps): 7.3e-7 at most on 7-slab marches (benchmarks/profiles/2026-12-03-mixed-precision.md)
FLOOR_TOLERANCE = 1e-6  # tolerance of the floor test: float32 reaches it, TF32 or one long float32 dot sum does not (mixed-precision study)
FLOOR_SLACK = (
    1.1  # true residual over FLOOR_TOLERANCE allowed: 1.02 measured in the study
)
FLOOR_CALLS = (
    1.3  # float32 calls over the float64 solve's: 215 / 181 = 1.19 in the study
)
REPORT_RTOL = 2e-5  # reported residual over the float64 one, at most 1 + this: the 1e-5 margin on the reference tau |m (S - S0) p_th| (native/metal/solve.cpp TAU_MARGIN) plus the float32 tau's 1e-7 error
TAU_RTOL = 1e-6  # the float32 dwell time against the float64 one; 10 x below TAU_MARGIN (native/metal/solve.cpp)
TIER1_TOLERANCE = 1e-6  # tolerance of the uniform-beam limit; float32 floor 1.6e-7 (mixed-precision study)
TIER1_RTOL = 1e-6  # chi of the uniform beam against tier 1 at TIER1_TOLERANCE
TIGHT_TOLERANCE = 1e-9  # below the float32 floor: met by the float64 refinements alone
FORCING_SCALE = (
    1e3  # inner_scale that stops the float32 solve at 1e-2: every class fails its check
)
HANDOVER_SLACK = 10.0  # max |chi - chi_native cold| / max |chi_native - chi_zero| over tolerance from another start or another stopping step, as device acceptance's (tests/test_slab_cuda.py CHI_SLACK; 1.8 measured, 128^2 to 512^2 vortex march)
DARK_CHI_RTOL = 1e-14  # chi of a dark slab against chi_zero: delta = 0 exactly (tests/test_slab_cuda.py)
WORST_CLASS = 7  # velocity class whose start is zeroed in the worst-class test: not 0, the first of a tie
DEVICE_MARGIN = 1e-6  # native/metal/solve.cpp DEVICE_MARGIN: a device-accepted class reports r32 + this
WEAK_POWER = 0.01  # W; at SMALL_WINDOW a float32-formed drive (S ~ S0 cancels) has 4 of 23 classes accepted above the tolerance (benchmarks/profiles/2026-12-03-metal-solve.md "Drive")
MISS_SCALE = 2.0  # inner_scale of the host_check solve of the matched test: float32 GMRES stops at 2 x tolerance, so some classes miss it (at gamma_c = R_SE; at the default sigma_vc all 23 do)
MATCHED_SCALE = (
    MISS_SCALE * SOLVE_TOLERANCE / (SOLVE_TOLERANCE - DEVICE_MARGIN)
)  # the default's inner_scale that stops float32 GMRES where host_check's stops: it aims at tolerance - DEVICE_MARGIN
BEAMS = ("gaussian", "vortex", "speckled")  # profiles of the device-acceptance test
SPECKLE_DEPTH = 0.5  # relative intensity modulation of the speckled beam
SPECKLE_ORDER = 7  # azimuthal order of the speckled beam's modulation
SPECKLE_SCALE = 1e-4  # m; radial scale of the speckled beam's modulation, sin(r / this)
QUADRATIC = (
    3.0,
    -3.0,
    1.0,
)  # plain quadratic start coefficients: a float32 value times each is exact in float64, so the sum's rounding does not depend on fused multiply-adds
BROKEN_ENTRY = (
    1,
    0,
)  # (kx, ky) multiplier index moved by one ulp (tests/test_slab_cuda.py)

needs_device = pytest.mark.skipif(
    not (metal.available() and native.available()),
    reason="Metal extension, Metal device or native extension missing (built by default on Apple)",
)


def _gaussian(radius, power, waist):
    return 2 * power / (math.pi * waist**2) * np.exp(-2 * radius**2 / waist**2)


def _beam(name, window, power, waist):
    """Gaussian, vortex or speckled beam on _medium(window)'s window, W/m^2 (_profile)."""
    x = (np.arange(window) - (window - 1) / 2) * (WINDOW_WIDTH / window)
    return _profile(name, x, x, power, waist)


def _profile(name, x, y, power, waist):
    """Gaussian, vortex or speckled beam centred at 0 on the axes x, y, W/m^2.

    The charge-1 vortex is 2 r^2 / w^2 times the Gaussian (the same power).
    """
    radius = np.hypot(x[:, None], y[None, :])
    gaussian = _gaussian(radius, power, waist)
    match name:
        case "gaussian":
            return gaussian
        case "vortex":
            return gaussian * 2 * radius**2 / waist**2
        case "speckled":
            angle = np.arctan2(y[None, :], x[:, None])
            modulation = np.cos(SPECKLE_ORDER * angle) * np.sin(radius / SPECKLE_SCALE)
            return gaussian * (1 + SPECKLE_DEPTH * modulation)
        case _:
            raise ValueError(f"unknown beam {name!r}")


def _assert_bound(reported, true, margin=0.0):
    """The reported residual bounds the float64 one from above, within its margins.

    The margin on the reference, plus `margin`: 2 DEVICE_MARGIN for device-accepted classes (their
    margin and the float32 error it covers).
    """
    assert (
        true - RESIDUAL_ATOL
        <= reported
        <= true * (1 + REPORT_RTOL) + RESIDUAL_ATOL + margin
    )


@functools.cache
def _table(n_velocity=None):
    return build_pumping_table(TEMPERATURE, DETUNING, n_velocity=n_velocity)


def _medium(window, n_velocity=None, cross_section=VELOCITY_CHANGING_CROSS_SECTION):
    """Plane medium of a window of WINDOW_WIDTH (n_velocity classes, the default's if None) at sigma_vc = cross_section (m^2), and the window's radius."""
    table = _table(n_velocity)
    x = (np.arange(window) - (window - 1) / 2) * (WINDOW_WIDTH / window)
    transport = default_transport(table, velocity_changing_cross_section=cross_section)
    medium = nonlocal_medium(plane_grid(x, x, CELL_RADIUS), table, transport)
    return medium, np.hypot(x[:, None], x[None, :])


def _chi_error(chi, reference, chi_zero):
    reference = np.asarray(reference)
    return (
        np.abs(np.asarray(chi) - reference).max() / np.abs(reference - chi_zero).max()
    )


def _library_solve(library, medium, intensity, initial=None, tolerance=SOLVE_TOLERANCE):
    """library.slab_solve of chi_map's problem on the medium's slab of that library."""
    table = medium.table
    method = "metal" if library is metal else "native"
    return library.slab_solve(
        _slab(medium, method), intensity, table.thermal, table.readout, table.trace, tolerance,
        KRYLOV_DIMENSION, MAX_RESTARTS, initial,
    )  # fmt: skip


@pytest.fixture
def forced_refinements():
    """Metal solves stop their float32 GMRES at FORCING_SCALE x tolerance until the test ends."""
    metal.configure(inner_scale=FORCING_SCALE)
    yield
    metal.configure()


@needs_device
@pytest.mark.parametrize("prepared", ["tau", "tau=0"])
def test_slab_apply_matches_native(prepared):
    """The float32 A M y within APPLY_RTOL of the float64 one, M = 1 at tau = 0."""
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    tau = _library_solve(native, medium, intensity).tau if prepared == "tau" else 0.0
    metal.slab_prepare(_slab(medium, "metal"), tau, intensity)
    native.slab_prepare(_slab(medium, "native"), tau, intensity)
    n_velocity, n_ground = medium.table.generator.shape[1:3]
    y = np.random.default_rng(SEED).standard_normal(
        (n_ground, int(np.count_nonzero(medium.mask)))
    )
    for velocity in (0, n_velocity // 2, n_velocity - 1):
        gpu, stage_ms = metal.slab_apply(_slab(medium, "metal"), velocity, y)
        cpu, _ = native.slab_apply(_slab(medium, "native"), velocity, y)
        np.testing.assert_allclose(
            gpu, cpu, rtol=0, atol=APPLY_RTOL * np.abs(cpu).max()
        )
        assert stage_ms.shape == (native.SLAB_STAGES,) and stage_ms[0] > 0
    index, weight = metal.slab_interpolation(_slab(medium, "metal"))
    expected = native.slab_interpolation(_slab(medium, "native"))
    np.testing.assert_array_equal(index, expected[0])
    np.testing.assert_array_equal(weight, expected[1])


@needs_device
def test_generic_ground_count_matches_jax():
    """A M y at g = SYNTHETIC_GROUND (the kernels' generic path) against the JAX operator, even multiplier."""
    case = synthetic_case()
    multiplier = np.asarray(case["multiplier"])
    even = np.mean([multiplier, np.roll(multiplier[::-1], 1, axis=0)], axis=0)
    convolve = tree_util.Partial(_rfft_convolve, multiplier=jnp.asarray(even))
    case = {**case, "multiplier": even, "convolve": convolve}
    mask = np.asarray(case["mask"])
    slab_id = metal.slab_create(
        mask, even, case["rate"], case["intensities"], np.asarray(case["nodes"]),
        np.asarray(case["outside"]), case["window_shape"], case["offset"],
    )  # fmt: skip
    try:
        metal.slab_prepare(slab_id, float(case["tau"]), case["intensity"])
        assert np.asarray(case["nodes"]).shape[2] == SYNTHETIC_GROUND
        for velocity in probe_classes(case):
            y = np.asarray(case["rhs"][velocity])
            out, _ = metal.slab_apply(slab_id, velocity, native.pack(mask, y))
            reference = class_reference(y, case, velocity)
            error = np.abs(native.unpack(mask, out) - reference).max()
            assert error <= APPLY_RTOL * np.abs(reference).max()
    finally:
        metal.slab_destroy(slab_id)


@needs_device
def test_cold_and_warm_are_certified_and_match_native():
    """Every class's float64 residual meets the tolerance, the reported one bounds them, chi is native's.

    The state is float32 at the default tolerance (metal.state_dtype), and its residual is that
    of the float32 state.
    """
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    cpu, cpu_state = chi_map(medium, intensity, method="native")
    cpu_warm, _ = chi_map(medium, WARM_FACTOR * intensity, cpu_state, method="native")
    cold, state = chi_map(medium, intensity, method="metal")
    warm, warm_state = chi_map(medium, WARM_FACTOR * intensity, state, method="metal")
    for chi, reference, solved, drive in (
        (cold, cpu, state, intensity),
        (warm, cpu_warm, warm_state, WARM_FACTOR * intensity),
    ):
        residuals = operator_residuals(medium, drive, solved.deviation)
        assert residuals.max() <= SOLVE_TOLERANCE
        _assert_bound(solved.residual, residuals.max(), 2 * DEVICE_MARGIN)
        assert (
            isinstance(solved.deviation, np.ndarray)
            and solved.deviation.dtype == np.float32
        )
        error = _chi_error(chi, reference, medium.chi_zero)
        assert error <= HANDOVER_SLACK * SOLVE_TOLERANCE


@needs_device
def test_dwell_time_matches_native():
    """The device's float32 tau, which scales the residual's reference, is the CPU's within TAU_RTOL."""
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    gpu = _library_solve(metal, medium, intensity)
    cpu = _library_solve(native, medium, intensity)
    assert gpu.tau == pytest.approx(cpu.tau, rel=TAU_RTOL)


@needs_device
@pytest.mark.parametrize("beam", BEAMS)
def test_device_acceptance_bounds_every_class(beam):
    """Device acceptance, cold then along a MARCH_SLABS march: every class meets the tolerance.

    Every class's float64 residual meets the tolerance, the reported one bounds them, chi is
    native's to the tolerance (GMRES aims below it, so it may stop a step after native's); no
    class is checked in float64, so the reported residual is some class's r32 + DEVICE_MARGIN and
    exceeds every float64 one by DEVICE_MARGIN less the float32 error (at least half of it).
    """
    medium, _ = _medium(SMALL_WINDOW)
    states = {"native": None, "metal": None}
    for k in range(MARCH_SLABS):
        intensity = _beam(
            beam, SMALL_WINDOW, POWER * POWER_DRIFT**k, WAIST * WAIST_DRIFT**k
        )
        chis = {}
        for method in states:
            chis[method], states[method] = chi_map(
                medium, intensity, states[method], method=method
            )
        assert metal.slab_stats(_slab(medium, "metal")).host_checked == 0
        residuals = operator_residuals(medium, intensity, states["metal"].deviation)
        assert residuals.max() <= SOLVE_TOLERANCE
        _assert_bound(states["metal"].residual, residuals.max(), 2 * DEVICE_MARGIN)
        assert states["metal"].residual >= residuals.max() + DEVICE_MARGIN / 2
        error = _chi_error(chis["metal"], chis["native"], medium.chi_zero)
        assert error <= HANDOVER_SLACK * SOLVE_TOLERANCE
    assert len(states["metal"].history) == EXTRAPOLATION_HISTORY


@needs_device
def test_weak_beam_classes_are_device_accepted():
    """A beam so weak that S ~ S0: the device drive keeps DEVICE_MARGIN and accepts every class.

    At WEAK_POWER a drive formed in float32 from S and S0 cancels, so some float64 residuals
    exceed their r32 by more than DEVICE_MARGIN; formed from float64 differences (solve.cpp
    drive_table) it does not: no class is checked, every float64 residual meets the tolerance and
    the reported one exceeds them by at least half of DEVICE_MARGIN.
    """
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, WEAK_POWER, WAIST)
    solved = _library_solve(metal, medium, intensity)
    assert metal.slab_stats(_slab(medium, "metal")).host_checked == 0
    residuals = operator_residuals(medium, intensity, solved.deviation)
    assert residuals.max() <= SOLVE_TOLERANCE
    _assert_bound(solved.residual, residuals.max(), 2 * DEVICE_MARGIN)
    assert solved.residual >= residuals.max() + DEVICE_MARGIN / 2


@needs_device
def test_device_acceptance_takes_no_device_application():
    """Stopped where host_check stops, the default takes its float32 calls and its solution.

    Both float32 solves stop at MISS_SCALE x tolerance: the default accepts a class on the
    residual GMRES ended on (no further device application, so the same operator calls) when it
    is at most tolerance - DEVICE_MARGIN, and checks the others in float64 (some of each), where
    those above the tolerance are refined as with host_check (the same solution, bitwise). Every
    float64 residual meets the tolerance and the reported one bounds them. At gamma_c = R_SE
    (sigma_vc = sigma_SE), where MISS_SCALE leaves some classes on each side: at the default
    sigma_vc every class misses tolerance - DEVICE_MARGIN and none is accepted on the device.
    """
    medium, radius = _medium(SMALL_WINDOW, cross_section=SPIN_EXCHANGE_CROSS_SECTION)
    intensity = _gaussian(radius, POWER, WAIST)
    solved, checked = {}, {}
    try:
        for name, options in (
            ("host_check", {"host_check": True, "inner_scale": MISS_SCALE}),
            ("default", {"inner_scale": MATCHED_SCALE}),
        ):
            metal.configure(**options)
            solved[name] = _library_solve(metal, medium, intensity)
            checked[name] = metal.slab_stats(_slab(medium, "metal")).host_checked
    finally:
        metal.configure()
    n_velocity = solved["default"].deviation.shape[0]
    assert checked["host_check"] == n_velocity
    assert 0 < checked["default"] < n_velocity
    assert solved["default"].operator_calls == solved["host_check"].operator_calls
    np.testing.assert_array_equal(
        solved["default"].deviation, solved["host_check"].deviation
    )
    residuals = operator_residuals(medium, intensity, solved["default"].deviation)
    assert residuals.max() <= SOLVE_TOLERANCE
    _assert_bound(solved["default"].residual, residuals.max(), 2 * DEVICE_MARGIN)


@needs_device
@pytest.mark.parametrize(
    ("options", "tolerance", "state"),
    [
        ({"host_check": True}, SOLVE_TOLERANCE, np.float32),
        ({}, FLOOR_TOLERANCE, np.float64),
    ],
)
def test_host_check_checks_every_class(options, tolerance, state):
    """host_check, or a tolerance at the margin: every class is checked in float64.

    The reported residual is the float64 one of the state returned, within the reference's
    margin: float32 under host_check at the default tolerance (a refined class is rounded, then
    checked again), float64 at the margin. chi is native's to float32.
    """
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    try:
        metal.configure(**options)
        solved = _library_solve(metal, medium, intensity, tolerance=tolerance)
        stats = metal.slab_stats(_slab(medium, "metal"))
    finally:
        metal.configure()
    assert stats.host_checked == solved.deviation.shape[0]
    assert solved.deviation.dtype == state == metal.state_dtype(tolerance)
    residuals = operator_residuals(medium, intensity, solved.deviation)
    assert residuals.max() <= tolerance
    _assert_bound(solved.residual, residuals.max())
    cpu = _library_solve(native, medium, intensity, tolerance=tolerance)
    assert _chi_error(solved.chi, cpu.chi, medium.chi_zero) <= CHI_RTOL


@needs_device
def test_float32_floor_at_tolerance_1e6():
    """A cold 128^2 solve at 1e-6: true residual <= 1.1e-6 within 1.3x the float64 calls (catches TF32, long float32 sums)."""
    medium, radius = _medium(FLOOR_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    cpu = _library_solve(native, medium, intensity, tolerance=FLOOR_TOLERANCE)
    gpu = _library_solve(metal, medium, intensity, tolerance=FLOOR_TOLERANCE)
    true = operator_residuals(medium, intensity, gpu.deviation).max()
    assert true <= FLOOR_SLACK * FLOOR_TOLERANCE
    assert gpu.operator_calls <= FLOOR_CALLS * cpu.operator_calls


@needs_device
def test_uniform_beam_with_transport_is_tier1():
    """Closed-form limit: a uniform beam on an infinite cell is tier 1 at every pixel."""
    x = np.linspace(-1e-3, 1e-3, 8)
    transport = Transport(
        TRANSIT_TABLE.speed, TRANSIT_TABLE.spin_exchange_rate, math.inf
    )
    medium = nonlocal_medium(plane_grid(x, x, math.inf), TRANSIT_TABLE, transport)
    intensity = float(TRANSIT_TABLE.intensities[2])
    for tolerance in (TIER1_TOLERANCE, TIGHT_TOLERANCE):
        chi, state = chi_map(
            medium, np.full((8, 8), intensity), tolerance=tolerance, method="metal"
        )
        assert state.residual <= tolerance
        np.testing.assert_allclose(np.asarray(chi), _tier1(intensity), rtol=TIER1_RTOL)


@needs_device
def test_dark_slab_is_chi_zero():
    medium, _ = _medium(SMALL_WINDOW)
    chi, state = chi_map(medium, np.zeros((SMALL_WINDOW, SMALL_WINDOW)), method="metal")
    np.testing.assert_allclose(np.asarray(chi), medium.chi_zero, rtol=DARK_CHI_RTOL)
    np.testing.assert_array_equal(state.deviation, 0.0)
    assert state.residual == 0.0


@needs_device
def test_states_hand_over_between_methods():
    """A native or jax state starts a metal slab and back; a converged state costs one float32 call per class.

    A metal state with a float32 history starts every method, the default too, as is, restarted
    or rebuilt from its deviation, and is left as it was.
    """
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    _, cpu_state = chi_map(medium, intensity, method="native")
    _, gpu_state = chi_map(medium, intensity, method="metal")
    _, jax_state = chi_map(medium, intensity, method="jax")
    reference, _ = chi_map(medium, WARM_FACTOR * intensity, method="native")
    from_cpu, _ = chi_map(medium, WARM_FACTOR * intensity, cpu_state, method="metal")
    from_gpu, _ = chi_map(medium, WARM_FACTOR * intensity, gpu_state, method="native")
    from_jax, _ = chi_map(medium, WARM_FACTOR * intensity, jax_state, method="metal")
    via_jax, _ = chi_map(medium, WARM_FACTOR * intensity, gpu_state, method="jax")
    for chi in (
        from_cpu,
        from_gpu,
        from_jax,
        via_jax,
    ):  # other starts: chi agree to the tolerance, not to float32
        assert (
            _chi_error(chi, reference, medium.chi_zero)
            <= HANDOVER_SLACK * SOLVE_TOLERANCE
        )
    again = _library_solve(metal, medium, intensity, gpu_state.deviation)
    n_velocity = gpu_state.deviation.shape[0]
    # the float32 start's residual meets the tolerance: per class that residual and the first
    # Arnoldi step run with it in one command buffer (native/metal/solve.cpp DeviceClass::start)
    assert again.operator_calls == 2 * n_velocity
    assert again.residual <= SOLVE_TOLERANCE
    _, march = chi_map(medium, WARM_FACTOR * intensity, gpu_state, method="metal")
    assert march.restart().deviation is march.deviation
    next_intensity = WARM_FACTOR**2 * intensity
    reference, _ = chi_map(medium, next_intensity, method="native")
    alive = [np.array(d) for d in (march.deviation, *march.history)]
    # a float32 history, opaque to the caller: the default method takes it; states taken
    # again by any method stay as they were
    for state, method in (
        (march, None),
        (march, "jax"),
        (march, "metal"),
        (march.restart(), "metal"),
        (march.restart(), "native"),
        (SlabState(deviation=march.deviation, residual=0.0), None),
    ):
        chi, _ = chi_map(medium, next_intensity, state, method=method)
        assert (
            _chi_error(chi, reference, medium.chi_zero)
            <= HANDOVER_SLACK * SOLVE_TOLERANCE
        )
    for kept, now in zip(alive, (march.deviation, *march.history), strict=True):
        np.testing.assert_array_equal(now, kept)


@needs_device
@pytest.mark.parametrize("tolerance", [SOLVE_TOLERANCE, FLOOR_TOLERANCE])
def test_start_is_its_sum_rounded_to_the_state(tolerance):
    """A metal.Start of float32 and float64 arrays solves as its float64 sum rounded to the state.

    Bitwise the same deviation, chi and operator calls as the start summed in NumPy and rounded
    to state_dtype(tolerance) (float32, or float64 at the margin), each class's start being
    summed in float64 on the host as it is solved; the Start's arrays are not written.
    """
    medium, radius = _medium(SMALL_WINDOW)
    intensities = [
        _gaussian(radius, POWER * POWER_DRIFT**k, WAIST)
        for k in range(len(QUADRATIC) + 1)
    ]
    *earlier, last = intensities
    states = [_library_solve(metal, medium, i).deviation for i in earlier[::-1]]
    arrays = (states[0], states[1].astype(np.float64), states[2])  # newest first, mixed
    kept = [a.copy() for a in arrays]
    summed = sum(
        c * a.astype(np.float64) for c, a in zip(QUADRATIC, arrays, strict=True)
    )
    state = metal.state_dtype(tolerance)
    folded = _library_solve(
        metal, medium, last, metal.combine(QUADRATIC, arrays), tolerance
    )
    explicit = _library_solve(metal, medium, last, summed.astype(state), tolerance)
    assert folded.deviation.dtype == state
    np.testing.assert_array_equal(folded.deviation, explicit.deviation)
    np.testing.assert_array_equal(folded.chi, explicit.chi)
    assert folded.operator_calls == explicit.operator_calls
    for array, copy in zip(arrays, kept, strict=True):
        np.testing.assert_array_equal(array, copy)


@needs_device
def test_start_rejects_bad_terms():
    """A Start needs 1 to COMBINE_MAX_TERMS arrays of one shape, one coefficient each."""
    medium, radius = _medium(SMALL_WINDOW)
    shape = metal.slab_shape(_slab(medium, "metal"))
    packed = np.zeros((shape.n_velocity, shape.n_ground, shape.pixels))
    too_many = (packed,) * (native.COMBINE_MAX_TERMS + 1)
    for start in (
        metal.combine((), ()),
        metal.combine((1.0,) * len(too_many), too_many),
        metal.combine((1.0, 1.0), (packed,)),
        metal.combine((1.0, 1.0), (packed, packed[:, :, :-1])),
    ):
        with pytest.raises(ValueError, match=r"need 1 to|of one shape"):
            _library_solve(metal, medium, _gaussian(radius, POWER, WAIST), start)


@needs_device
@pytest.mark.usefixtures("forced_refinements")
def test_refinement_certifies_a_failing_check():
    """With the float32 solve stopped at 1e-2, each class fails its check and is refined to the tolerance."""
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    solved = _library_solve(metal, medium, intensity)
    stats = metal.slab_stats(_slab(medium, "metal"))
    n_velocity = solved.deviation.shape[0]
    assert stats.refinements >= n_velocity
    assert (
        stats.checks == n_velocity + stats.refinements
    )  # one application per class and per pass
    residuals = operator_residuals(medium, intensity, solved.deviation)
    assert residuals.max() <= SOLVE_TOLERANCE
    _assert_bound(solved.residual, residuals.max())


@needs_device
def test_exhausted_refinements_raise():
    """With no GMRES cycle (max_restarts 0) no class moves from its start through REFINEMENTS passes and the solve raises."""
    medium, radius = _medium(SMALL_WINDOW)
    table = medium.table
    slab_id = _slab(medium, "metal")
    with pytest.raises(
        RuntimeError, match=r"class \d+ keeps a float64 residual .* after 3 refinements"
    ):
        metal.slab_solve(
            slab_id, _gaussian(radius, POWER, WAIST), table.thermal, table.readout,
            table.trace, SOLVE_TOLERANCE, KRYLOV_DIMENSION, 0,
        )  # fmt: skip
    n_velocity = metal.slab_shape(slab_id).n_velocity
    assert metal.slab_stats(slab_id).refinements == metal.REFINEMENTS * n_velocity


@needs_device
def test_exhausted_refinements_name_the_worst_class():
    """Of a certified solution with one class zeroed, started with no GMRES cycle, the error names that class."""
    medium, radius = _medium(SMALL_WINDOW)
    table = medium.table
    intensity = _gaussian(radius, POWER, WAIST)
    start = np.array(_library_solve(metal, medium, intensity).deviation)
    start[WORST_CLASS] = 0.0
    with pytest.raises(
        RuntimeError, match=rf"class {WORST_CLASS} keeps a float64 residual"
    ):
        metal.slab_solve(
            _slab(medium, "metal"), intensity, table.thermal, table.readout, table.trace,
            SOLVE_TOLERANCE, KRYLOV_DIMENSION, 0, start,
        )  # fmt: skip


def test_default_method_picks_metal_from_its_box(monkeypatch):
    """method=None: metal from METAL_MIN_BOX_PIXELS box pixels above DEVICE_MARGIN, else native, else jax."""
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    box = math.prod(medium.grid.box_shape)
    assert (
        box < nonlocal_chi.METAL_MIN_BOX_PIXELS
    )  # the cheap tests' medium stays native
    monkeypatch.setattr(metal, "available", lambda: True)
    monkeypatch.setattr(native, "available", lambda: True)
    for threshold, tolerance, expected in (
        (box + 1, SOLVE_TOLERANCE, "native"),
        (box, SOLVE_TOLERANCE, "metal"),
        (box, metal.DEVICE_MARGIN, "native"),
    ):
        monkeypatch.setattr(nonlocal_chi, "METAL_MIN_BOX_PIXELS", threshold)
        assert _default_method(medium, intensity, tolerance) == expected
    monkeypatch.setattr(metal, "available", lambda: False)
    assert _default_method(medium, intensity, SOLVE_TOLERANCE) == "native"
    monkeypatch.setattr(native, "available", lambda: False)
    assert _default_method(medium, intensity, SOLVE_TOLERANCE) == "jax"


@needs_device
@pytest.mark.parametrize(
    "options",
    [
        {"check_threads": 1},
        {"overlap": False, "check_threads": 1},
        {"lanes": 1},
        {"lanes": 2},
        {"lanes": 3},
    ],
)
def test_schedule_does_not_change_the_result(options):
    """Lanes, overlap and the check's threads change timings only: bitwise the same deviation and chi."""
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    reference = _library_solve(metal, medium, intensity)
    try:
        metal.configure(**options)
        solved = _library_solve(metal, medium, intensity)
    finally:
        metal.configure()
    np.testing.assert_array_equal(solved.deviation, reference.deviation)
    np.testing.assert_array_equal(solved.chi, reference.chi)


@needs_device
def test_fewer_classes_than_lanes_solve_as_one_lane():
    """Lanes past the velocity classes stay idle: bitwise the one-lane deviation and chi, and one lane's vectors and box per class."""
    medium, radius = _medium(SMALL_WINDOW, FEW_CLASSES)
    assert medium.table.n_velocity == FEW_CLASSES < metal.LANES
    intensity = _gaussian(radius, POWER, WAIST)
    solved, device_mb = {}, {}
    try:
        for lanes in (1, FEW_CLASSES, metal.LANES, metal.GRID_LANES):
            metal.configure(lanes=lanes)
            solved[lanes] = _library_solve(metal, medium, intensity)
            device_mb[lanes] = metal.slab_stats(_slab(medium, "metal")).device_mb
    finally:
        metal.configure()
    for lanes in (FEW_CLASSES, metal.LANES, metal.GRID_LANES):
        np.testing.assert_array_equal(solved[lanes].deviation, solved[1].deviation)
        np.testing.assert_array_equal(solved[lanes].chi, solved[1].chi)
        assert device_mb[lanes] == device_mb[FEW_CLASSES]
    assert device_mb[1] < device_mb[FEW_CLASSES]


def _device_mb(medium, intensity, lanes):
    """Device memory of a cold solve on `lanes` lanes (the caller restores the options)."""
    metal.configure(lanes=lanes)
    _library_solve(metal, medium, intensity)
    return metal.slab_stats(_slab(medium, "metal")).device_mb


@needs_device
def test_each_lane_holds_its_own_device_memory():
    """Device memory grows with every lane from 1 to metal.LANES: no lane count runs as another."""
    medium, radius = _medium(SMALL_WINDOW)
    intensity = _gaussian(radius, POWER, WAIST)
    try:
        device_mb = [
            _device_mb(medium, intensity, lanes) for lanes in range(1, metal.LANES + 1)
        ]
    finally:
        metal.configure()
    assert np.all(np.diff(device_mb) > 0.0)


@needs_device
@pytest.mark.parametrize(("window", "lanes"), GRID_LANES_AT)
def test_default_lanes_follow_the_grid(window, lanes):
    """The default takes the lanes of the grid's size: that count's device memory, not one lane less."""
    medium, radius = _medium(window)
    intensity = _gaussian(radius, POWER, WAIST)
    try:
        by_grid = _device_mb(medium, intensity, metal.GRID_LANES)
        chosen = _device_mb(medium, intensity, lanes)
        fewer = _device_mb(medium, intensity, lanes - 1)
    finally:
        metal.configure()
    assert by_grid == chosen > fewer


def test_configure_rejects_bad_options():
    if not metal.available():
        pytest.skip("Metal extension or device missing")
    for options in (
        {"inner_scale": 0.5},
        {"check_threads": -1},
        {"lanes": metal.GRID_LANES - 1},
        {"lanes": metal.LANES + 1},
    ):
        with pytest.raises(RuntimeError, match="AK_E_SHAPE"):
            metal.configure(**options)
    metal.configure(
        lanes=metal.LANES
    )  # LANES is AK_METAL_LANES: the largest the library takes
    metal.configure()


def test_metal_without_library_raises(monkeypatch):
    medium, radius = _medium(SMALL_WINDOW)
    monkeypatch.setattr(metal, "_load", lambda: None)
    with pytest.raises(ValueError, match="needs the Metal extension"):
        chi_map(medium, _gaussian(radius, POWER, WAIST), method="metal")
    with pytest.raises(RuntimeError, match="Metal extension not built"):
        metal.slab_stats(0)


@needs_device
def test_radial_grid_raises():
    table = _table()
    radial = nonlocal_medium(radial_grid(64, 25e-3), table, default_transport(table))
    with pytest.raises(ValueError, match="'metal' needs a plane grid"):
        chi_map(radial, np.zeros(64), method="metal")


def test_check_even_rejects_one_odd_entry():
    # Pure NumPy, and slab_create checks before it loads the library: runs without Metal.
    medium, _ = _medium(SMALL_WINDOW)
    multiplier = np.asarray(medium.convolve.keywords["multiplier"])
    native._check_even(multiplier, "Metal")
    odd = multiplier.copy()
    odd[BROKEN_ENTRY] = np.nextafter(odd[BROKEN_ENTRY], np.inf)
    with pytest.raises(ValueError, match="the Metal slab needs an even multiplier"):
        metal.slab_create(
            medium.mask, odd, medium.transport.rate, medium.table.intensities,
            medium.table.generator, medium.outside, medium.grid.window_shape(), tuple(medium.grid.offset),
        )  # fmt: skip


MEMORY_ERROR = "ak_slab_create failed with status 8 (AK_E_MEMORY)"  # native._status_error's message for Metal out of device memory
RETRY_RTOL = (
    1e-12  # relative to max |chi - chi_0|; the retry is the "native" call itself
)


def _no_memory(*_arguments, **_keywords):
    raise RuntimeError(MEMORY_ERROR)


@pytest.mark.skipif(not native.available(), reason="native extension not built")
def test_default_metal_without_device_memory_retries_on_native(monkeypatch):
    """method=None picks "metal" on a >= 288^2 box; its create failing for memory gives the "native" result."""
    medium, radius = _medium(MEMORY_WINDOW)
    intensity = np.asarray(_gaussian(radius, POWER, WAIST))
    assert math.prod(medium.grid.box_shape) >= nonlocal_chi.METAL_MIN_BOX_PIXELS
    assert SOLVE_TOLERANCE > DEVICE_MARGIN
    monkeypatch.setattr(metal, "available", lambda: True)

    monkeypatch.setattr(metal, "slab_create", _no_memory)
    assert nonlocal_chi._default_method(medium, intensity, SOLVE_TOLERANCE) == "metal"
    expected, _ = chi_map(medium, intensity, method="native")
    chi, _ = chi_map(medium, intensity)
    np.testing.assert_allclose(
        np.asarray(chi),
        np.asarray(expected),
        rtol=0,
        atol=RETRY_RTOL * np.abs(np.asarray(expected) - medium.chi_zero).max(),
    )
    with pytest.raises(RuntimeError, match="AK_E_MEMORY"):
        chi_map(medium, intensity, method="metal")


@needs_device
def test_metal_create_rejects_two_intensity_axes():
    """The shared tables are built with one axis only: a medium with n_defect_nodes = 2 is AK_E_SHAPE."""
    assert two_axis_create_status(metal._library()) == native.AK_STATUS_NAMES.index(
        "AK_E_SHAPE"
    )


@needs_device
def test_metal_solve_rejects_two_readouts():
    """n_readouts = 2 is the CPU library's two-beam solve only: AK_E_SHAPE here."""
    medium, radius = _medium(SMALL_WINDOW)
    chi_map(medium, np.zeros_like(radius), method="metal")
    status = two_readout_solve_status(
        metal._library(), medium.slabs["metal"], metal._context()
    )
    assert status == native.AK_STATUS_NAMES.index("AK_E_SHAPE")
