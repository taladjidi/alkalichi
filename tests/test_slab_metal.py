"""Metal tier-2 plane slab solve (alkalichi.metal, chi_map method "metal") against the CPU library.

The GPU solves in float32; each class is accepted on the device by the measured margin or checked
in float64 on the CPU: residuals are checked against the float64 operator
(conftest.operator_residuals), chi against the float64 native solve.
"""

import dataclasses
import functools
import locale
import math

import numpy as np
import pytest
from alkalichi import (
    ballistic,
    metal,
    native,
    nonlocal_chi,
)
from alkalichi.ballistic import plane_grid, radial_grid
from alkalichi.constants import (
    SPIN_EXCHANGE_CROSS_SECTION,
)
from alkalichi.metal import DEVICE_MARGIN
from alkalichi.nonlocal_chi import (
    SOLVE_TOLERANCE,
    _default_method,
    _fine_runs,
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
    SlabState,
    Transport,
    _slab,
)
from conftest import (
    BROKEN_ENTRY,
    MAX_RESTARTS,
    OWNER_POWER as POWER,
    OWNER_WAIST as WAIST,
    OWNER_WINDOW_WIDTH as WINDOW_WIDTH,
    POWER_DRIFT,
    RADIAL_MAX_RESTARTS_ARGUMENT,
    RADIAL_POINTS_CASES,
    RADIAL_TOLERANCE_ARGUMENT,
    RESIDUAL_ATOL,
    RETRY_RTOL,
    SKUPIN_CROSS_SECTION,
    SMALL_WINDOW,
    SYNTHETIC_CHI_RTOL,
    SYNTHETIC_MULTIPLIER,
    SYNTHETIC_SEED,
    SYNTHETIC_TOLERANCE,
    WAIST_DRIFT,
    WARM_CALL_SHARE,
    WARM_FACTOR,
    chi_error,
    contrast_error,
    even_case,
    gaussian,
    keep_solve,
    library_solve,
    needs_metal,
    needs_native,
    no_memory,
    operator_residuals,
    plane_medium,
    radial_medium,
    record_lit_radial_solve,
    replaced,
    synthetic_case,
    synthetic_solve,
    tier1,
    transit_table,
)

FEW_CLASSES = 3  # velocity classes of the few-classes test: fewer than metal.LANES
GRID_LANES_AT = (
    (128, "cold", 4),
    (256, "cold", 3),
    (512, "cold", 1),
    (512, "linear", 2),
)  # window side in pixels, start, and the lanes the default takes there (native/metal/solve.cpp GRID_LANES)
LINEAR = (
    2.0,
    -1.0,
)  # linear start coefficients: with 2 terms or more no class starts from another (native/metal/solve.cpp EXTRAPOLATED_TERMS)
MEMORY_WINDOW = 128  # pixels per side: a 288^2 box (nonlocal_chi.METAL_MIN_BOX_PIXELS)
FLOOR_WINDOW = 128  # pixels per side of the float32 floor test (mixed-precision study)
MARCH_SLABS = 4  # slabs of the march test; the last starts from a full history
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
TRAPPED_TOLERANCE = 3e-7  # the slab tolerance of a trapped plane slab at the default 1e-5 (closures.TRAPPING_PLANE_SLAB_SHARE)
CORRECTED_SHARE = 0.15  # over the tolerance: CORRECTION_AIM of native/cpu/gmres_control.h, 0.1, and slack for the float32 rounding
STARTS_BELOW_MARGIN = {
    "cold": None,
    "single": (1.0,),
    "sum": (1.0, 0.0),
    "far": (0.5, 0.0),
    "worse than none": (-10.0, 0.0),
}  # coefficients of the previous slab's deviation in the start of a solve below DEVICE_MARGIN
TIGHT_TOLERANCE = 1e-9  # below the float32 floor: met by the float64 refinements alone
CORRECTED_TOLERANCE = 2.5e-6  # above metal.DEVICE_MARGIN so the state is float32, low enough that classes miss it on the device and are corrected (2 refinements on the 1024-node medium at sigma_vc = SKUPIN_CROSS_SECTION)
CORRECTED_CLASSES = 19  # uniform classes: on the 6 of the default mesh every class meets CORRECTED_TOLERANCE on the device
FORCING_SCALE = (
    1e3  # inner_scale that stops the float32 solve at 1e-2: every class fails its check
)
HANDOVER_SLACK = 10.0  # max |chi - chi_native cold| / max |chi_native - chi_zero| over tolerance from another start or another stopping step, as device acceptance's (tests/test_slab_cuda.py CHI_SLACK; 1.8 measured, 128^2 to 512^2 vortex march)
WORST_CLASS = 7  # velocity class whose start is zeroed in the worst-class test: not 0, the first of a tie
PIPELINED_RESTART = 15  # native/metal/solve.cpp PIPELINED_RESTART: the largest restart the default solves with pipelined steps
WEAK_POWER = 0.01  # W; at SMALL_WINDOW a float32-formed drive (S ~ S0 cancels) has 4 of 23 classes accepted above the tolerance (benchmarks/profiles/2026-12-03-metal-solve.md "Drive")
MISS_SCALE = 2.0  # inner_scale of the host_check solve of the matched test: float32 GMRES stops at 2 x tolerance, so some classes miss it (at gamma_c = R_SE; at sigma_vc = 2.5e-17 m^2 all 23 do)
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
)  # quadratic start coefficients: a float32 value times each is exact in float64, so the sum's rounding does not depend on fused multiply-adds
CONVOLUTION_BOXES = (
    (10, 12),
    (30, 72),
    (120, 240),
    (540, 64),
    (14, 12),
    (12, 13),
)  # box sides: unequal, transformed in 2 and 3 stages (native/cpu/lit_plan.h plan_axis) with odd radices; 14 and 13 by VkFFT
POOR_POINT = (
    419.15,
    -1e9,
    2e9,
)  # K, Hz, Hz; temperature, fluid and defect detunings; with POOR_RING chosen so that both grids raised with node inverses alone (Mac, 2026-12-24, at 1babbce)
POOR_MESH = {
    "fluid_range": (1e3, 8e6),
    "defect_range": (1e1, 2e7),
    "points_per_decade": 3,
    "n_velocity": 17,
}  # W/m^2; a mesh too coarse for M interpolated from the node inverses alone: both grids raised with it (class 5 at 1.6e-3 on the plane, 1.6e-4 on the radial grid; Mac, 2026-12-24)
POOR_WINDOW = (
    128,
    60e-6,
    3.5e-3,
)  # pixels per side, m pitch, m wall radius; STALL_GRID of tests/test_two_beam_table.py
POOR_RADIAL = (
    512,
    16e-3,
)  # nodes, m outer radius: 7 waists of the fluid beam (16 / 2.23 = 7.2)
POOR_FLUID = (
    5.0,
    2.23e-3,
)  # W, m waist; owner fluid beam, STALL_FLUID of tests/test_two_beam_table.py
POOR_RING = (
    5.6e5,
    1.25e-3,
    0.15e-3,
)  # W/m^2 peak, m radius, m half width; the ring, STALL_RING of tests/test_two_beam_table.py; chosen with POOR_POINT


def _beam(name, window, power, waist):
    """Gaussian, vortex or speckled beam on plane_medium(window)'s window, W/m^2 (_profile)."""
    x = (np.arange(window) - (window - 1) / 2) * (WINDOW_WIDTH / window)
    return _profile(name, x, x, power, waist)


def _profile(name, x, y, power, waist):
    """Gaussian, vortex or speckled beam centred at 0 on the axes x, y, W/m^2.

    The charge-1 vortex is 2 r^2 / w^2 times the Gaussian (the same power).
    """
    radius = np.hypot(x[:, None], y[None, :])
    beam = gaussian(radius, power, waist)
    match name:
        case "gaussian":
            return beam
        case "vortex":
            return beam * 2 * radius**2 / waist**2
        case "speckled":
            angle = np.arctan2(y[None, :], x[:, None])
            modulation = np.cos(SPECKLE_ORDER * angle) * np.sin(radius / SPECKLE_SCALE)
            return beam * (1 + SPECKLE_DEPTH * modulation)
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


@pytest.fixture
def forced_refinements():
    """Metal solves stop their float32 GMRES at FORCING_SCALE x tolerance until the test ends."""
    metal.configure(inner_scale=FORCING_SCALE)
    yield
    metal.configure()


@needs_metal
def test_cold_and_warm_are_certified_and_match_native():
    """Every class's float64 residual meets the tolerance, the reported one bounds them, chi is native's.

    The state is float32 at the default tolerance (metal.state_dtype), and its residual is that
    of the float32 state.
    """
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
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
        error = chi_error(chi, reference, medium.chi_zero)
        assert error <= HANDOVER_SLACK * SOLVE_TOLERANCE


@needs_metal
def test_box_without_pruned_transforms_matches_native(monkeypatch):
    """A box side with a prime factor above 5 is transformed by VkFFT (native/metal/slab.cpp encode_vkfft): chi is native's."""
    monkeypatch.setattr(
        ballistic, "_fast_size", lambda minimum: 14 * math.ceil(minimum / 14)
    )
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    cpu, _ = chi_map(medium, intensity, method="native")
    chi, _ = chi_map(medium, intensity, method="metal")
    assert chi_error(chi, cpu, medium.chi_zero) <= HANDOVER_SLACK * SOLVE_TOLERANCE


@needs_metal
def test_dwell_time_matches_native():
    """The device's float32 tau, which scales the residual's reference, is the CPU's within TAU_RTOL."""
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    gpu = library_solve(metal, medium, intensity)
    cpu = library_solve(native, medium, intensity)
    assert gpu.tau == pytest.approx(cpu.tau, rel=TAU_RTOL)


@needs_metal
@pytest.mark.parametrize("beam", BEAMS)
def test_device_acceptance_bounds_every_class(beam):
    """Device acceptance, cold then along a MARCH_SLABS march: every class meets the tolerance.

    Every class's float64 residual meets the tolerance, the reported one bounds them, chi is
    native's to the tolerance (GMRES aims below it, so it may stop a step after native's); no
    class is checked in float64, so the reported residual is some class's r32 + DEVICE_MARGIN and
    exceeds every float64 one by DEVICE_MARGIN less the float32 error (at least half of it).
    """
    medium, _ = plane_medium(SMALL_WINDOW)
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
        assert metal.slab_stats(_slab(medium, "metal")).checks == 0
        residuals = operator_residuals(medium, intensity, states["metal"].deviation)
        assert residuals.max() <= SOLVE_TOLERANCE
        _assert_bound(states["metal"].residual, residuals.max(), 2 * DEVICE_MARGIN)
        assert states["metal"].residual >= residuals.max() + DEVICE_MARGIN / 2
        error = chi_error(chis["metal"], chis["native"], medium.chi_zero)
        assert error <= HANDOVER_SLACK * SOLVE_TOLERANCE
    assert len(states["metal"].history) == EXTRAPOLATION_HISTORY


@needs_metal
def test_weak_beam_classes_are_device_accepted():
    """A beam so weak that S ~ S0: the device drive keeps DEVICE_MARGIN and accepts every class.

    At WEAK_POWER a drive formed in float32 from S and S0 cancels, so some float64 residuals
    exceed their r32 by more than DEVICE_MARGIN; formed from float64 differences (solve.cpp
    drive_table) it does not: no class is checked, every float64 residual meets the tolerance and
    the reported one exceeds them by at least half of DEVICE_MARGIN.
    """
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, WEAK_POWER, WAIST)
    solved = library_solve(metal, medium, intensity)
    assert metal.slab_stats(_slab(medium, "metal")).checks == 0
    residuals = operator_residuals(medium, intensity, solved.deviation)
    assert residuals.max() <= SOLVE_TOLERANCE
    _assert_bound(solved.residual, residuals.max(), 2 * DEVICE_MARGIN)
    assert solved.residual >= residuals.max() + DEVICE_MARGIN / 2


@needs_metal
@pytest.mark.parametrize(
    "restart", [1, 2, PIPELINED_RESTART, PIPELINED_RESTART + 1, KRYLOV_DIMENSION]
)
def test_device_acceptance_takes_no_device_application(restart):
    """Stopped where host_check stops, the default takes its float32 calls and its solution.

    Both float32 solves stop at MISS_SCALE x tolerance: the default accepts a class on the
    residual GMRES ended on (no further device application, so the same operator calls) when it
    is at most tolerance - DEVICE_MARGIN, and checks the others in float64 (some of each), where
    those above the tolerance are refined as with host_check (the same solution, bitwise). Every
    float64 residual meets the tolerance and the reported one bounds them. At gamma_c = R_SE
    (sigma_vc = sigma_SE), where MISS_SCALE leaves some classes on each side: at sigma_vc = 2.5e-17 m^2
    every class misses tolerance - DEVICE_MARGIN and none is accepted on the device.

    That holds above PIPELINED_RESTART. Up to it the default takes pipelined steps (solve.cpp
    PipelinedClass), which end on the operator's true residual: more operator calls than
    host_check's stock GMRES (530 against 507 at restart 1, 341 against 309 at 2, 238 against 189
    at 15, where 16 and 30 take 189 each; M3 Max, 2026-12-12) and another solution, within the
    same bounds.
    """
    medium, radius = plane_medium(
        SMALL_WINDOW, cross_section=SPIN_EXCHANGE_CROSS_SECTION
    )
    intensity = gaussian(radius, POWER, WAIST)
    solved, checked = {}, {}
    try:
        for name, options in (
            ("host_check", {"host_check": True, "inner_scale": MISS_SCALE}),
            ("default", {"inner_scale": MATCHED_SCALE}),
        ):
            metal.configure(**options)
            solved[name] = library_solve(metal, medium, intensity, restart=restart)
            stats = metal.slab_stats(_slab(medium, "metal"))
            checked[name] = (
                stats.checks - stats.refinements
            )  # classes: a float32 correction is checked too
    finally:
        metal.configure()
    n_velocity = solved["default"].deviation.shape[0]
    assert checked["host_check"] == n_velocity
    if restart <= PIPELINED_RESTART:
        assert solved["default"].operator_calls > solved["host_check"].operator_calls
    else:
        assert 0 < checked["default"] < n_velocity
        assert solved["default"].operator_calls == solved["host_check"].operator_calls
        np.testing.assert_array_equal(
            solved["default"].deviation, solved["host_check"].deviation
        )
    residuals = operator_residuals(medium, intensity, solved["default"].deviation)
    assert residuals.max() <= SOLVE_TOLERANCE
    _assert_bound(solved["default"].residual, residuals.max(), 2 * DEVICE_MARGIN)


@needs_metal
@pytest.mark.parametrize(
    ("options", "tolerance", "state"),
    [
        ({"host_check": True, "lanes": 1}, SOLVE_TOLERANCE, np.float32),
        ({"lanes": 1}, FLOOR_TOLERANCE, np.float64),
    ],
)
def test_host_check_checks_every_class(options, tolerance, state):
    """host_check, or a cold solve at the margin: every class is checked in float64.

    The reported residual is the float64 one of the state returned, within the reference's
    margin: float32 under host_check at the default tolerance (a refined class is rounded, then
    checked again), float64 at the margin. On one lane every class starts from the one before it, as
    native's: the same GMRES steps, so the same chi to CHI_RTOL.
    """
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    try:
        metal.configure(**options)
        solved = library_solve(metal, medium, intensity, tolerance=tolerance)
        stats = metal.slab_stats(_slab(medium, "metal"))
    finally:
        metal.configure()
    assert stats.checks == solved.deviation.shape[0]
    assert solved.deviation.dtype == state == metal.state_dtype(tolerance)
    residuals = operator_residuals(medium, intensity, solved.deviation)
    assert residuals.max() <= tolerance
    _assert_bound(solved.residual, residuals.max())
    cpu = library_solve(native, medium, intensity, tolerance=tolerance)
    assert chi_error(solved.chi, cpu.chi, medium.chi_zero) <= CHI_RTOL


@needs_metal
def test_float32_floor_at_tolerance_1e6():
    """A cold 128^2 solve at 1e-6: true residual <= 1.1e-6 within 1.3x the float64 calls (catches TF32, long float32 sums)."""
    medium, radius = plane_medium(FLOOR_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    gpu = library_solve(metal, medium, intensity, tolerance=FLOOR_TOLERANCE)
    true = operator_residuals(medium, intensity, gpu.deviation).max()
    assert true <= FLOOR_SLACK * FLOOR_TOLERANCE
    cpu = library_solve(native, medium, intensity, tolerance=FLOOR_TOLERANCE)
    assert gpu.operator_calls <= FLOOR_CALLS * cpu.operator_calls


@needs_metal
def test_uniform_beam_with_transport_is_tier1():
    """Closed-form limit: a uniform beam on an infinite cell is tier 1 at every pixel."""
    x = np.linspace(-1e-3, 1e-3, 8)
    transport = Transport(
        transit_table().speed, transit_table().spin_exchange_rate, math.inf
    )
    medium = nonlocal_medium(plane_grid(x, x, math.inf), transit_table(), transport)
    intensity = float(transit_table().intensities[2])
    for tolerance in (TIER1_TOLERANCE, TIGHT_TOLERANCE):
        chi, state = chi_map(
            medium, np.full((8, 8), intensity), tolerance=tolerance, method="metal"
        )
        assert state.residual <= tolerance
        np.testing.assert_allclose(np.asarray(chi), tier1(intensity), rtol=TIER1_RTOL)


@needs_metal
def test_states_hand_over_between_methods():
    """A native or jax state starts a metal slab and back; a converged state costs one float32 call per class.

    A metal state with a float32 history starts every method, the default too, as is, restarted
    or rebuilt from its deviation, and is left as it was.
    """
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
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
            chi_error(chi, reference, medium.chi_zero)
            <= HANDOVER_SLACK * SOLVE_TOLERANCE
        )
    again = library_solve(metal, medium, intensity, gpu_state.deviation)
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
            chi_error(chi, reference, medium.chi_zero)
            <= HANDOVER_SLACK * SOLVE_TOLERANCE
        )
    for kept, now in zip(alive, (march.deviation, *march.history), strict=True):
        np.testing.assert_array_equal(now, kept)


@needs_metal
@pytest.mark.parametrize("tolerance", [SOLVE_TOLERANCE, FLOOR_TOLERANCE])
def test_start_is_its_sum_rounded_to_the_state(tolerance):
    """A metal.Start of float32 and float64 arrays solves as its float64 sum rounded to the state.

    Bitwise the same deviation, chi and operator calls as the start summed in NumPy and rounded
    to state_dtype(tolerance) (float32, or float64 at the margin), each class's start being
    summed in float64 on the host as it is solved; the Start's arrays are not written. The
    rounded sum is passed as two terms, since a single array also starts classes from each other.
    """
    medium, radius = plane_medium(SMALL_WINDOW)
    intensities = [
        gaussian(radius, POWER * POWER_DRIFT**k, WAIST)
        for k in range(len(QUADRATIC) + 1)
    ]
    *earlier, last = intensities
    states = [library_solve(metal, medium, i).deviation for i in earlier[::-1]]
    arrays = (states[0], states[1].astype(np.float64), states[2])  # newest first, mixed
    kept = [a.copy() for a in arrays]
    summed = sum(
        c * a.astype(np.float64) for c, a in zip(QUADRATIC, arrays, strict=True)
    )
    state = metal.state_dtype(tolerance)
    folded = library_solve(
        metal, medium, last, metal.combine(QUADRATIC, arrays), tolerance=tolerance
    )
    rounded = summed.astype(state)
    explicit = library_solve(
        metal,
        medium,
        last,
        metal.combine((1.0, 0.0), (rounded, rounded)),
        tolerance=tolerance,
    )
    assert folded.deviation.dtype == state
    np.testing.assert_array_equal(folded.deviation, explicit.deviation)
    np.testing.assert_array_equal(folded.chi, explicit.chi)
    assert folded.operator_calls == explicit.operator_calls
    for array, copy in zip(arrays, kept, strict=True):
        np.testing.assert_array_equal(array, copy)


@needs_metal
def test_start_rejects_bad_terms():
    """A Start needs 1 to COMBINE_MAX_TERMS arrays of one shape, one coefficient each."""
    medium, radius = plane_medium(SMALL_WINDOW)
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
            library_solve(metal, medium, gaussian(radius, POWER, WAIST), start)


@needs_metal
@pytest.mark.usefixtures("forced_refinements")
def test_refinement_certifies_a_failing_check():
    """With the float32 solve stopped at 1e-2, each class fails its check and is refined to the tolerance."""
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    solved = library_solve(metal, medium, intensity)
    stats = metal.slab_stats(_slab(medium, "metal"))
    n_velocity = solved.deviation.shape[0]
    assert stats.refinements >= n_velocity
    assert (
        stats.checks == n_velocity + stats.refinements
    )  # one application per class and per pass
    residuals = operator_residuals(medium, intensity, solved.deviation)
    assert residuals.max() <= SOLVE_TOLERANCE
    _assert_bound(solved.residual, residuals.max())


def _below_margin_solve(name):
    """The solve at TRAPPED_TOLERANCE from STARTS_BELOW_MARGIN[name], its stats, medium and intensity."""
    medium, radius = plane_medium(SMALL_WINDOW)
    before = library_solve(
        metal, medium, gaussian(radius, POWER, WAIST), tolerance=TRAPPED_TOLERANCE
    ).deviation
    weights = STARTS_BELOW_MARGIN[name]
    start = (
        None if weights is None else metal.combine(weights, (before,) * len(weights))
    )
    intensity = gaussian(radius, WARM_FACTOR * POWER, WAIST)
    solved = library_solve(metal, medium, intensity, start, tolerance=TRAPPED_TOLERANCE)
    return solved, metal.slab_stats(_slab(medium, "metal")), medium, intensity


@needs_metal
@pytest.mark.parametrize("name", ["cold", "single", "sum"])
def test_below_the_margin_a_class_takes_one_float64_residual(name):
    """Cold or warm at TRAPPED_TOLERANCE: one float64 operator application a class, not two."""
    solved, stats, _, _ = _below_margin_solve(name)
    n_velocity = solved.deviation.shape[0]
    assert stats.checks == n_velocity
    assert stats.refinements == (n_velocity if name == "cold" else 0)


@needs_metal
@pytest.mark.parametrize("name", STARTS_BELOW_MARGIN)
def test_below_the_margin_the_float64_residual_meets_the_tolerance(name):
    """Every class meets TRAPPED_TOLERANCE in float64, below the reported residual, from any start; chi is native's."""
    solved, _, medium, intensity = _below_margin_solve(name)
    residuals = operator_residuals(medium, intensity, solved.deviation)
    assert residuals.max() <= solved.residual <= TRAPPED_TOLERANCE
    cpu = library_solve(native, medium, intensity, tolerance=TRAPPED_TOLERANCE)
    error = chi_error(solved.chi, cpu.chi, medium.chi_zero)
    assert error <= HANDOVER_SLACK * TRAPPED_TOLERANCE


@needs_metal
def test_corrections_land_well_below_the_tolerance():
    """Every class of a cold solve is corrected to CORRECTION_AIM (native/cpu/gmres_control.h), a tenth of the tolerance: less noise in a trapped closure. The corrections add nothing to formed_classes, the first solve of each class."""
    solved, stats, medium, intensity = _below_margin_solve("cold")
    assert stats.refinements == solved.deviation.shape[0]
    assert solved.formed_classes == solved.deviation.shape[0]
    residuals = operator_residuals(medium, intensity, solved.deviation)
    assert residuals.max() <= CORRECTED_SHARE * TRAPPED_TOLERANCE


@needs_metal
def test_host_check_certifies_a_warm_solve_below_the_margin():
    """host_check at TRAPPED_TOLERANCE from a start: every class and every correction is checked in float64."""
    try:
        metal.configure(host_check=True)
        solved, stats, medium, intensity = _below_margin_solve("sum")
    finally:
        metal.configure()
    assert stats.checks == solved.deviation.shape[0] + stats.refinements
    residuals = operator_residuals(medium, intensity, solved.deviation)
    assert residuals.max() <= TRAPPED_TOLERANCE
    _assert_bound(solved.residual, residuals.max())


@functools.cache
def _poor_inverse_slab(shape):
    """Medium, fluid and defect beams of a "plane" or "radial" slab whose classes need the pixels' own inverses."""
    table = build_two_beam_table(*POOR_POINT, **POOR_MESH)
    if shape == "plane":
        points, pitch, wall = POOR_WINDOW
        x = (np.arange(points) - points // 2) * pitch
        grid, radius = plane_grid(x, x, wall), np.hypot(x[:, None], x[None, :])
        transport = default_transport(table, wall)
    else:
        grid = radial_grid(*POOR_RADIAL)
        radius, transport = grid.r, default_transport(table)
    peak, ring, half_width = POOR_RING
    defect = peak * np.exp(-2 * ((radius - ring) / half_width) ** 4)
    medium = two_beam_medium(grid, table, transport)
    return medium, gaussian(radius, *POOR_FLUID), defect


@needs_metal
@pytest.mark.parametrize("shape", ["plane", "radial"])
def test_classes_with_poor_node_inverses_match_native(shape, monkeypatch):
    """Every class converges uncorrected to native's chi, and at once from its own state."""
    medium, fluid, defect = _poor_inverse_slab(shape)
    expected, _ = chi_maps(medium, fluid, defect, method="native")
    solutions = []
    monkeypatch.setattr(
        metal,
        "slab_solve",
        functools.partial(keep_solve, solutions, metal.slab_solve),
    )
    chi, state = chi_maps(medium, fluid, defect, method="metal")
    assert state.residual <= SOLVE_TOLERANCE
    assert metal.slab_stats(_slab(medium, "metal")).refinements == 0
    errors = contrast_error(chi, expected, medium.chi_zero)
    assert max(errors.values()) <= HANDOVER_SLACK * SOLVE_TOLERANCE, errors
    _, again = chi_maps(medium, fluid, defect, initial=state, method="metal")
    assert again.residual <= SOLVE_TOLERANCE
    cold, warm = (solution.operator_calls for solution in solutions)
    assert warm <= WARM_CALL_SHARE * cold


@needs_metal
@pytest.mark.usefixtures("forced_refinements")
def test_refinement_takes_the_pixel_inverses():
    """The corrections of a class with poor node inverses precondition as its solve does: one meets the tolerance."""
    medium, fluid, defect = _poor_inverse_slab("plane")
    _, state = chi_maps(medium, fluid, defect, method="metal")
    assert state.residual <= SOLVE_TOLERANCE
    refinements = metal.slab_stats(_slab(medium, "metal")).refinements
    assert refinements == medium.table.n_velocity


@needs_metal
def test_exhausted_refinements_raise():
    """With no GMRES cycle (max_restarts 0) no class moves from its start through REFINEMENTS passes and the solve raises."""
    medium, radius = plane_medium(SMALL_WINDOW)
    table = medium.table
    slab_id = _slab(medium, "metal")
    with pytest.raises(
        RuntimeError, match=r"class \d+ keeps a residual .* after 3 refinements"
    ):
        metal.slab_solve(
            slab_id, gaussian(radius, POWER, WAIST), table.thermal, table.readout,
            table.trace, SOLVE_TOLERANCE, KRYLOV_DIMENSION, 0,
        )  # fmt: skip
    n_velocity = metal.slab_shape(slab_id).n_velocity
    assert metal.slab_stats(slab_id).refinements == metal.REFINEMENTS * n_velocity


@needs_metal
def test_exhausted_refinements_name_the_worst_class():
    """Of a certified solution with one class zeroed, started with no GMRES cycle, the error names that class."""
    medium, radius = plane_medium(SMALL_WINDOW)
    table = medium.table
    intensity = gaussian(radius, POWER, WAIST)
    start = np.array(library_solve(metal, medium, intensity).deviation)
    start[WORST_CLASS] = 0.0
    with pytest.raises(RuntimeError, match=rf"class {WORST_CLASS} keeps a residual"):
        metal.slab_solve(
            _slab(medium, "metal"), intensity, table.thermal, table.readout, table.trace,
            SOLVE_TOLERANCE, KRYLOV_DIMENSION, 0, start,
        )  # fmt: skip


def test_default_method_picks_metal_from_its_box(monkeypatch):
    """method=None: metal from METAL_MIN_BOX_PIXELS box pixels above DEVICE_MARGIN, else native, else jax."""
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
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


def test_default_method_of_a_trapped_medium_has_its_own_box(monkeypatch):
    """method=None on a trapped medium: metal from TRAPPED_METAL_MIN_BOX_PIXELS box pixels."""
    medium, radius = plane_medium(SMALL_WINDOW)
    trapped = dataclasses.replace(
        medium, trapping=object()
    )  # only its presence is read
    intensity = gaussian(radius, POWER, WAIST)
    box = math.prod(medium.grid.box_shape)
    monkeypatch.setattr(metal, "available", lambda: True)
    monkeypatch.setattr(native, "available", lambda: True)
    monkeypatch.setattr(nonlocal_chi, "METAL_MIN_BOX_PIXELS", box)
    monkeypatch.setattr(nonlocal_chi, "TRAPPED_METAL_MIN_BOX_PIXELS", box + 1)
    assert _default_method(trapped, intensity, SOLVE_TOLERANCE) == "native"
    assert _default_method(medium, intensity, SOLVE_TOLERANCE) == "metal"
    monkeypatch.setattr(nonlocal_chi, "TRAPPED_METAL_MIN_BOX_PIXELS", box)
    assert _default_method(trapped, intensity, SOLVE_TOLERANCE) == "metal"


def _linear_start(medium, radius):
    """The linear Start of a slab at POWER from the two before it, POWER_DRIFT apart."""
    states = [
        library_solve(metal, medium, gaussian(radius, POWER / POWER_DRIFT**k, WAIST))
        for k in (1, 2)
    ]
    return metal.combine(LINEAR, tuple(state.deviation for state in states))


@needs_metal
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
    """From an extrapolated start, lanes, overlap and the check's threads change timings only: bitwise the same deviation and chi."""
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    start = _linear_start(medium, radius)
    reference = library_solve(metal, medium, intensity, start)
    try:
        metal.configure(**options)
        solved = library_solve(metal, medium, intensity, start)
    finally:
        metal.configure()
    np.testing.assert_array_equal(solved.deviation, reference.deviation)
    np.testing.assert_array_equal(solved.chi, reference.chi)


@needs_metal
@pytest.mark.parametrize("previous", [False, True], ids=["cold", "previous"])
def test_lanes_of_a_chained_solve_agree(previous):
    """Cold or from the previous slab, a class starts from those before it on its lane: chi agrees at any lanes to the tolerance.

    Without overlap it is the one-lane solve, bitwise.
    """
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    start = None
    if previous:
        before = gaussian(radius, POWER / WARM_FACTOR, WAIST)
        start = library_solve(metal, medium, before).deviation
    cpu = library_solve(native, medium, intensity)
    solved = {}
    try:
        for lanes in range(1, metal.LANES + 1):
            metal.configure(lanes=lanes)
            solved[lanes] = library_solve(metal, medium, intensity, start)
        metal.configure(overlap=False)
        inline = library_solve(metal, medium, intensity, start)
    finally:
        metal.configure()
    for solution in solved.values():
        assert solution.residual <= SOLVE_TOLERANCE
        error = chi_error(solution.chi, cpu.chi, medium.chi_zero)
        assert error <= HANDOVER_SLACK * SOLVE_TOLERANCE
    np.testing.assert_array_equal(inline.deviation, solved[1].deviation)
    np.testing.assert_array_equal(inline.chi, solved[1].chi)


@needs_metal
def test_fewer_classes_than_lanes_solve_as_one_lane():
    """Lanes past the velocity classes stay idle: bitwise the one-lane deviation and chi, and one lane's vectors and box per class."""
    medium, radius = plane_medium(SMALL_WINDOW, FEW_CLASSES)
    assert medium.table.n_velocity == FEW_CLASSES < metal.LANES
    intensity = gaussian(radius, POWER, WAIST)
    start = _linear_start(medium, radius)
    solved, device_mb = {}, {}
    try:
        for lanes in (1, FEW_CLASSES, metal.LANES, metal.GRID_LANES):
            metal.configure(lanes=lanes)
            solved[lanes] = library_solve(metal, medium, intensity, start)
            device_mb[lanes] = metal.slab_stats(_slab(medium, "metal")).device_mb
    finally:
        metal.configure()
    for lanes in (FEW_CLASSES, metal.LANES, metal.GRID_LANES):
        np.testing.assert_array_equal(solved[lanes].deviation, solved[1].deviation)
        np.testing.assert_array_equal(solved[lanes].chi, solved[1].chi)
        assert device_mb[lanes] == device_mb[FEW_CLASSES]
    assert device_mb[1] < device_mb[FEW_CLASSES]


def _device_mb(medium, intensity, lanes, start=None):
    """Device memory of a solve from `start` on `lanes` lanes (the caller restores the options)."""
    metal.configure(lanes=lanes)
    library_solve(metal, medium, intensity, start)
    return metal.slab_stats(_slab(medium, "metal")).device_mb


@needs_metal
def test_each_lane_holds_its_own_device_memory():
    """Device memory grows with every lane from 1 to metal.LANES: no lane count runs as another."""
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    try:
        device_mb = [
            _device_mb(medium, intensity, lanes) for lanes in range(1, metal.LANES + 1)
        ]
    finally:
        metal.configure()
    assert np.all(np.diff(device_mb) > 0.0)


@needs_metal
@pytest.mark.parametrize(("window", "order", "lanes"), GRID_LANES_AT)
def test_default_lanes_follow_the_grid(window, order, lanes):
    """The default takes the lanes of the grid's size and start: that count's device memory, not another's."""
    medium, radius = plane_medium(window)
    intensity = gaussian(radius, POWER, WAIST)
    start = _linear_start(medium, radius) if order == "linear" else None
    other = lanes % metal.LANES + 1
    try:
        by_grid = _device_mb(medium, intensity, metal.GRID_LANES, start)
        chosen = _device_mb(medium, intensity, lanes, start)
        different = _device_mb(medium, intensity, other, start)
    finally:
        metal.configure()
    assert by_grid == chosen != different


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
    medium, radius = plane_medium(SMALL_WINDOW)
    monkeypatch.setattr(metal, "_load", lambda: None)
    with pytest.raises(ValueError, match="needs the Metal extension"):
        chi_map(medium, gaussian(radius, POWER, WAIST), method="metal")
    with pytest.raises(RuntimeError, match="Metal extension not built"):
        metal.slab_stats(0)


@needs_metal
def test_radial_refuses_host_check():
    """Every radial class is checked in float64 already: host_check raises AK_E_SHAPE."""
    medium, radius = radial_medium(RADIAL_POINTS_CASES[0])
    metal.configure(host_check=True)
    try:
        with pytest.raises(RuntimeError, match="AK_E_SHAPE"):
            chi_map(medium, gaussian(radius, POWER, WAIST), method="metal")
    finally:
        metal.configure(host_check=False)


@needs_metal
def test_radial_tight_tolerance_is_met_by_corrections(monkeypatch):
    """Below the float32 floor, the float64 check sends each class to correction solves that meet the tolerance."""
    medium, solve, args, kwargs, _ = record_lit_radial_solve(monkeypatch, metal)
    args = replaced(args, RADIAL_TOLERANCE_ARGUMENT, TIGHT_TOLERANCE)
    solution = solve(*args, **kwargs)
    stats = metal.slab_stats(_slab(medium, "metal"))
    n_velocity = medium.table.n_velocity
    assert solution.residual <= TIGHT_TOLERANCE
    assert stats.refinements >= n_velocity
    assert stats.checks == n_velocity + stats.refinements
    _assert_bound(
        solution.residual,
        operator_residuals(
            medium, gaussian(medium.grid.r, POWER, WAIST), solution.deviation
        ).max(),
    )


@needs_metal
def test_radial_float32_state_is_corrected(monkeypatch):
    """Above the device margin the state is float32, and the float64 check still sends missed classes to corrections.

    At sigma_vc = 2.5e-17 m^2: at the default every class meets CORRECTED_TOLERANCE on the device and none is refined (Mac push hook, 2026-12-16); on CORRECTED_CLASSES uniform classes.
    """
    medium, solve, args, kwargs, _ = record_lit_radial_solve(
        monkeypatch,
        metal,
        RADIAL_POINTS_CASES[1],
        SKUPIN_CROSS_SECTION,
        CORRECTED_CLASSES,
    )
    args = replaced(args, RADIAL_TOLERANCE_ARGUMENT, CORRECTED_TOLERANCE)
    solution = solve(*args, **kwargs)
    stats = metal.slab_stats(_slab(medium, "metal"))
    assert np.asarray(solution.deviation).dtype == np.float32
    assert stats.refinements > 0
    assert stats.checks == medium.table.n_velocity + stats.refinements
    assert solution.residual <= CORRECTED_TOLERANCE
    _assert_bound(
        solution.residual,
        operator_residuals(
            medium, gaussian(medium.grid.r, POWER, WAIST), solution.deviation
        ).max(),
    )


@needs_metal
def test_radial_exhausted_refinements_raise(monkeypatch):
    """With no restarts left, a class the corrections cannot bring under the tolerance raises."""
    medium, solve, args, kwargs, _ = record_lit_radial_solve(monkeypatch, metal)
    args = replaced(args, RADIAL_MAX_RESTARTS_ARGUMENT, 0)
    with pytest.raises(
        RuntimeError, match=r"class \d+ keeps a residual .* after 3 refinements"
    ):
        solve(*args, **kwargs)
    stats = metal.slab_stats(_slab(medium, "metal"))
    assert stats.refinements == metal.REFINEMENTS * medium.table.n_velocity


def test_check_even_rejects_one_odd_entry():
    # Pure NumPy, and slab_create checks before it loads the library: runs without Metal.
    medium, _ = plane_medium(SMALL_WINDOW)
    multiplier = np.asarray(medium.convolve.keywords["multiplier"])
    native._check_even(multiplier, "Metal")
    odd = multiplier.copy()
    odd[BROKEN_ENTRY] = np.nextafter(odd[BROKEN_ENTRY], np.inf)
    with pytest.raises(ValueError, match="the Metal slab needs an even multiplier"):
        metal.slab_create(
            medium.mask, odd, medium.transport.rate, medium.table.intensities,
            medium.table.generator, medium.outside, medium.grid.window_shape(), tuple(medium.grid.offset),
        )  # fmt: skip


@needs_native
def test_default_metal_without_device_memory_retries_on_native(monkeypatch):
    """method=None picks "metal" on a >= 288^2 box; its create failing for memory gives the "native" result."""
    medium, radius = plane_medium(MEMORY_WINDOW)
    intensity = np.asarray(gaussian(radius, POWER, WAIST))
    assert math.prod(medium.grid.box_shape) >= nonlocal_chi.METAL_MIN_BOX_PIXELS
    assert SOLVE_TOLERANCE > DEVICE_MARGIN
    monkeypatch.setattr(metal, "available", lambda: True)

    monkeypatch.setattr(metal, "slab_create", no_memory)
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


def _boxed(case, box):
    """The synthetic case in the far corner of a larger box, with a random even multiplier of its own."""
    mask = np.zeros(box)
    rows, columns = np.shape(case["mask"])
    mask[-rows:, -columns:] = case["mask"]
    rng = np.random.default_rng(SYNTHETIC_SEED)
    multiplier = rng.uniform(
        *SYNTHETIC_MULTIPLIER, (box[0], np.fft.rfftfreq(box[1]).size)
    )
    return even_case({**case, "mask": mask, "multiplier": multiplier})


@needs_metal
@pytest.mark.parametrize("box", CONVOLUTION_BOXES)
def test_convolution_matches_native_on_every_box(box):
    """Every plan of the box's transforms gives native's chi: a wrong root or order moves it by O(1)."""
    _assert_box_matches_native(box)


@needs_metal
def test_convolution_compiles_under_a_comma_locale():
    """The kernels' source is the same under a decimal-comma locale, so they compile and agree."""
    try:
        locale.setlocale(locale.LC_NUMERIC, "fr_FR.UTF-8")
    except locale.Error:
        pytest.skip("no fr_FR.UTF-8 locale")
    try:
        _assert_box_matches_native((18, 20))
    finally:
        locale.setlocale(locale.LC_NUMERIC, "C")


def _assert_box_matches_native(box):
    """Metal gives native's chi for the synthetic case in a box of this size."""
    case = _boxed(synthetic_case(), box)
    reference = synthetic_solve(native, case)
    solved = synthetic_solve(metal, case)
    assert max(solved.residual, reference.residual) <= SYNTHETIC_TOLERANCE
    np.testing.assert_allclose(
        solved.chi,
        reference.chi,
        rtol=0,
        atol=SYNTHETIC_CHI_RTOL * np.abs(reference.chi).max(),
    )


def _device_solve(medium, intensity, initial=None, **options):
    """metal.slab_solve_device of the medium's slab, with fresh MetalBuffers for each array.

    Returns the DeviceSlabSolution and the read-back chi and deviation.
    """
    shape = metal.slab_shape(_slab(medium, "metal"))
    tolerance = options.pop("tolerance", SOLVE_TOLERANCE)
    dtype = metal.state_dtype(tolerance)
    with (
        metal.MetalBuffer(
            np.dtype(np.float64).itemsize * int(np.prod(shape.intensity_shape))
        ) as intensity_buffer,
        metal.MetalBuffer(
            np.dtype(dtype).itemsize * shape.n_velocity * shape.n_ground * shape.pixels
        ) as deviation_buffer,
        metal.MetalBuffer(
            np.dtype(np.complex128).itemsize
            * shape.window_shape[0]
            * shape.window_shape[1]
        ) as chi_buffer,
        metal.MetalBuffer(
            np.dtype(dtype).itemsize * shape.n_velocity * shape.n_ground * shape.pixels
        ) as initial_buffer,
    ):
        intensity_buffer.copy_from_host(intensity)
        if initial is not None:
            initial_buffer.copy_from_host(initial)
        solved = metal.slab_solve_device(
            _slab(medium, "metal"),
            intensity_buffer,
            medium.table.thermal,
            medium.table.readout,
            medium.table.trace,
            tolerance,
            KRYLOV_DIMENSION,
            MAX_RESTARTS,
            initial_buffer if initial is not None else None,
            deviation=deviation_buffer,
            chi=chi_buffer,
            **options,
        )
        return (
            solved,
            chi_buffer.copy_to_host(np.complex128, shape.window_shape),
            deviation_buffer.copy_to_host(
                dtype, (shape.n_velocity, shape.n_ground, shape.pixels)
            ),
        )


@needs_metal
def test_device_solve_matches_host_solve():
    """Device buffers give the host solve's chi, deviation and residual, cold and warm."""
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    cold = library_solve(metal, medium, intensity)
    solved, chi, deviation = _device_solve(medium, intensity)
    assert solved.residual <= SOLVE_TOLERANCE
    np.testing.assert_allclose(
        chi, cold.chi, rtol=0, atol=CHI_RTOL * np.abs(cold.chi).max()
    )
    np.testing.assert_allclose(
        deviation, cold.deviation, rtol=0, atol=CHI_RTOL * np.abs(cold.deviation).max()
    )
    warm = library_solve(metal, medium, WARM_FACTOR * intensity, cold.deviation)
    solved, chi, deviation = _device_solve(
        medium, WARM_FACTOR * intensity, cold.deviation
    )
    assert solved.residual <= SOLVE_TOLERANCE
    np.testing.assert_allclose(
        chi, warm.chi, rtol=0, atol=CHI_RTOL * np.abs(warm.chi).max()
    )
    np.testing.assert_allclose(
        deviation, warm.deviation, rtol=0, atol=CHI_RTOL * np.abs(warm.deviation).max()
    )


@needs_metal
def test_device_fine_chi_matches_host_fine_chi():
    """The device fine readout of a device-solved deviation is the host fine readout's."""
    medium, radius = plane_medium(SMALL_WINDOW)
    factors = (2, 2)
    fine_axis = (
        np.arange(factors[0] * SMALL_WINDOW) - (factors[0] * SMALL_WINDOW - 1) / 2
    ) * (WINDOW_WIDTH / (factors[0] * SMALL_WINDOW))
    fine_intensity = gaussian(
        np.hypot(fine_axis[:, None], fine_axis[None, :]), POWER, WAIST
    )
    _, state = chi_map(medium, gaussian(radius, POWER, WAIST), method="metal")
    slab_id = _slab(medium, "metal")
    shape = metal.slab_shape(slab_id)
    host = metal.slab_fine_chi(
        slab_id,
        fine_intensity,
        factors,
        _fine_runs(medium, factors),
        medium.table.thermal,
        medium.table.readout,
        medium.table.trace,
        state.deviation,
    )
    with (
        metal.MetalBuffer(
            np.dtype(np.float64).itemsize
            * factors[0]
            * shape.window_shape[0]
            * factors[1]
            * shape.window_shape[1]
        ) as intensity_buffer,
        metal.MetalBuffer(
            state.deviation.dtype.itemsize
            * shape.n_velocity
            * shape.n_ground
            * shape.pixels
        ) as deviation_buffer,
        metal.MetalBuffer(
            np.dtype(np.complex128).itemsize
            * factors[0]
            * shape.window_shape[0]
            * factors[1]
            * shape.window_shape[1]
        ) as chi_buffer,
    ):
        intensity_buffer.copy_from_host(fine_intensity)
        deviation_buffer.copy_from_host(state.deviation)
        metal.slab_fine_chi_device(
            slab_id,
            intensity_buffer,
            factors,
            _fine_runs(medium, factors),
            medium.table.thermal,
            medium.table.readout,
            medium.table.trace,
            deviation_buffer,
            chi_buffer,
        )
        device = chi_buffer.copy_to_host(np.complex128, host.shape)
    np.testing.assert_allclose(device, host, rtol=0, atol=CHI_RTOL * np.abs(host).max())


@needs_metal
def test_device_buffer_copy_roundtrip_and_release():
    """A MetalBuffer round-trips host data and a released buffer refuses further use."""
    with metal.MetalBuffer(64) as buffer:
        assert buffer.nbytes == 64
        buffer.copy_from_host(np.arange(8, dtype=np.float64))
        np.testing.assert_array_equal(
            buffer.copy_to_host(np.float64, (8,)), np.arange(8, dtype=np.float64)
        )
        with pytest.raises(ValueError, match="bytes"):
            buffer.copy_from_host(np.arange(4, dtype=np.float64))
    with pytest.raises(RuntimeError, match="released"):
        _ = buffer.ptr
    buffer.release()  # idempotent
    with pytest.raises(RuntimeError, match="AK_E_ARG"):
        buffer.copy_from_host(np.arange(8, dtype=np.float64))


@needs_metal
def test_device_solve_float64_matches_host_solve():
    """A tolerance below DEVICE_MARGIN keeps the state float64 on the device, as on the host."""
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    cold = library_solve(metal, medium, intensity, tolerance=1e-7)
    solved, chi, deviation = _device_solve(medium, intensity, tolerance=1e-7)
    assert solved.residual <= 1e-7
    np.testing.assert_allclose(
        chi, cold.chi, rtol=0, atol=CHI_RTOL * np.abs(cold.chi).max()
    )
    np.testing.assert_allclose(
        deviation, cold.deviation, rtol=0, atol=CHI_RTOL * np.abs(cold.deviation).max()
    )


@needs_metal
def test_device_solve_rejects_undersized_intensity():
    """An intensity buffer smaller than the slab's axes is a ValueError, not a silent read."""
    medium, _radius = plane_medium(SMALL_WINDOW)
    shape = metal.slab_shape(_slab(medium, "metal"))
    need = np.dtype(np.float64).itemsize * int(np.prod(shape.intensity_shape))
    with (
        metal.MetalBuffer(need - np.dtype(np.float64).itemsize) as intensity,
        metal.MetalBuffer(
            np.dtype(np.float32).itemsize
            * shape.n_velocity
            * shape.n_ground
            * shape.pixels
        ) as deviation,
        metal.MetalBuffer(
            np.dtype(np.complex128).itemsize
            * shape.window_shape[0]
            * shape.window_shape[1]
        ) as chi,
    ):
        with pytest.raises(ValueError, match="intensity"):
            metal.slab_solve_device(
                _slab(medium, "metal"),
                intensity,
                medium.table.thermal,
                medium.table.readout,
                medium.table.trace,
                SOLVE_TOLERANCE,
                KRYLOV_DIMENSION,
                MAX_RESTARTS,
                deviation=deviation,
                chi=chi,
            )


@needs_metal
def test_device_solve_rejects_undersized_deviation():
    """A deviation buffer smaller than the state is a ValueError, not a short write."""
    medium, _radius = plane_medium(SMALL_WINDOW)
    shape = metal.slab_shape(_slab(medium, "metal"))
    packed = shape.n_velocity * shape.n_ground * shape.pixels
    with (
        metal.MetalBuffer(
            np.dtype(np.float64).itemsize * int(np.prod(shape.intensity_shape))
        ) as intensity,
        metal.MetalBuffer(np.dtype(np.float32).itemsize * (packed - 1)) as deviation,
        metal.MetalBuffer(
            np.dtype(np.complex128).itemsize
            * shape.window_shape[0]
            * shape.window_shape[1]
        ) as chi,
    ):
        with pytest.raises(ValueError, match="deviation"):
            metal.slab_solve_device(
                _slab(medium, "metal"),
                intensity,
                medium.table.thermal,
                medium.table.readout,
                medium.table.trace,
                SOLVE_TOLERANCE,
                KRYLOV_DIMENSION,
                MAX_RESTARTS,
                deviation=deviation,
                chi=chi,
            )


@needs_metal
def test_device_solve_radial_rejected():
    """Radial slabs are plane-only in the device ABI (AK_E_SHAPE)."""
    medium, _radius = radial_medium(RADIAL_POINTS_CASES[0])
    shape = metal.slab_shape(_slab(medium, "metal"))
    # sized to the shape's intensity axes, so the Python pre-check passes and the native
    # radial rejection is what fires
    need = np.dtype(np.float64).itemsize * int(np.prod(shape.intensity_shape))
    with (
        metal.MetalBuffer(need) as intensity_buffer,
        metal.MetalBuffer(
            np.dtype(np.float32).itemsize
            * shape.n_velocity
            * shape.n_ground
            * shape.pixels
        ) as deviation,
        metal.MetalBuffer(
            np.dtype(np.complex128).itemsize
            * shape.window_shape[0]
            * shape.window_shape[1]
        ) as chi,
    ):
        intensity_buffer.copy_from_host(np.zeros(need // np.dtype(np.float64).itemsize))
        with pytest.raises(RuntimeError, match="AK_E_SHAPE"):
            metal.slab_solve_device(
                _slab(medium, "metal"),
                intensity_buffer,
                medium.table.thermal,
                medium.table.readout,
                medium.table.trace,
                SOLVE_TOLERANCE,
                KRYLOV_DIMENSION,
                MAX_RESTARTS,
                deviation=deviation,
                chi=chi,
            )


@needs_metal
def test_device_fine_chi_rejects_non_buffer_deviation():
    """A host array as the fine deviation is a TypeError, not an AttributeError."""
    medium, _radius = plane_medium(SMALL_WINDOW)
    factors = (2, 2)
    fine_axis = (
        np.arange(factors[0] * SMALL_WINDOW) - (factors[0] * SMALL_WINDOW - 1) / 2
    ) * (WINDOW_WIDTH / (factors[0] * SMALL_WINDOW))
    fine_intensity = gaussian(
        np.hypot(fine_axis[:, None], fine_axis[None, :]), POWER, WAIST
    )
    shape = metal.slab_shape(_slab(medium, "metal"))
    with (
        metal.MetalBuffer(
            np.dtype(np.float64).itemsize
            * factors[0]
            * shape.window_shape[0]
            * factors[1]
            * shape.window_shape[1]
        ) as intensity,
        metal.MetalBuffer(
            np.dtype(np.complex128).itemsize
            * factors[0]
            * shape.window_shape[0]
            * factors[1]
            * shape.window_shape[1]
        ) as chi,
    ):
        intensity.copy_from_host(fine_intensity)
        with pytest.raises(TypeError, match="deviation"):
            metal.slab_fine_chi_device(
                _slab(medium, "metal"),
                intensity,
                factors,
                _fine_runs(medium, factors),
                medium.table.thermal,
                medium.table.readout,
                medium.table.trace,
                np.zeros(
                    (shape.n_velocity, shape.n_ground, shape.pixels), dtype=np.float32
                ),
                chi,
            )
