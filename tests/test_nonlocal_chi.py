import dataclasses
import functools
import inspect
import math
import re
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import cuda, native, nonlocal_chi
from alkalichi.ballistic import kernel, plane_grid, radial_grid
from alkalichi.basis import build_basis
from alkalichi.constants import (
    SPIN_EXCHANGE_CROSS_SECTION,
    VELOCITY_CHANGING_CROSS_SECTION,
)
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.nonlocal_chi import (
    CELL_RADIUS,
    EXTRAPOLATION_HISTORY,
    KRYLOV_DIMENSION,
    MAX_RESTARTS,
    RADIAL_WALL_MARGIN,
    RESIDUAL_SLACK,
    SCALED_START_MISS,
    SOLVE_TOLERANCE,
    START_SCALE_RANGE,
    SUMS_HELD,
    SlabState,
    Transport,
    _deviations,
    _drive_norms,
    _extrapolate,
    _extrapolation_coefficients,
    _library_start,
    _next_state,
    _slab_data,
    _solve,
    _start_coefficients,
    chi_map,
    default_transport,
    nonlocal_medium,
)
from alkalichi.pumping import build_pumping_table
from alkalichi.susceptibility import (
    collision_rates,
    core_detuning,
    linear_susceptibility,
    susceptibility,
)
from alkalichi.table import production_basis
from jax import tree_util
from scipy import integrate, special

TEMPERATURE = 423.15  # K; owner regime, 150 C
PLANE_METHODS = [
    pytest.param(
        "native",
        marks=pytest.mark.skipif(
            not native.available(), reason="native extension not built"
        ),
    ),
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not cuda.available(), reason="CUDA extension or CUDA device missing"
        ),
    ),
    "jax",
]  # chi_map solvers of a plane grid
DETUNING = -2e9  # Hz from F=2 -> F'=3
WAIST = 2.23e-3  # m; owner beam, sets the tier-1 transit rate
N_VELOCITY = 3  # Doppler nodes; the limits hold at any count
D2_WAVELENGTH = 780.241209686e-9  # m; Rb87 D2 vacuum wavelength, Steck Rb87 table 3
NODES = (1e3, 1e5)  # W/m^2; table intensity range, 1 node per decade
SKUPIN_CROSS_SECTION = 2.5e-17  # m^2; sigma_vc of Skupin et al., PRL 98, 263902 (2007), p. 2 (https://arxiv.org/pdf/physics/0612200v1#page=2)
AXIAL_VELOCITY = 7  # Doppler nodes of the axial test: with 3 the outer weights are 4e-16 and redrawing v_z changes nothing
AXIAL_NODE = 2  # table node (1e4 W/m^2) of the axial test
AXIAL_MIN_SHIFT = (
    1e-3  # redrawing v_z moves chi by more than this of |chi - chi(0)|; measured 5.9e-3
)

BASIS = production_basis()
SUP = build_superoperators(BASIS)
RATES = collision_rates(BASIS, "D2", TEMPERATURE, WAIST)
MESH = tuple(jnp.asarray(a) for a in doppler_mesh(N_VELOCITY))
DELTA = core_detuning(BASIS, DETUNING)
TRANSIT_TABLE = build_pumping_table(
    TEMPERATURE,
    DETUNING,
    local_rate=float(RATES.transit),
    intensity_min=NODES[0],
    intensity_max=NODES[1],
    points_per_decade=1,
    n_velocity=N_VELOCITY,
)
CONSERVING_TABLE = build_pumping_table(
    TEMPERATURE,
    DETUNING,
    intensity_min=NODES[0],
    intensity_max=NODES[1],
    points_per_decade=1,
    n_velocity=N_VELOCITY,
)
AXIAL_TABLE = build_pumping_table(
    TEMPERATURE,
    DETUNING,
    local_rate=float(RATES.transit),
    intensity_min=NODES[0],
    intensity_max=NODES[1],
    points_per_decade=1,
    n_velocity=AXIAL_VELOCITY,
)
RADIAL = radial_grid(
    256, 25e-3
)  # m; reaches 12.3 mm beyond the wall, past RADIAL_WALL_MARGIN l at sigma_vc = sigma_SE (12.1 mm) and at the default (0.99 mm)
POLYNOMIAL = (
    0.5,
    -2.0,
    3.0,
)  # coefficients of k^0, k^1, k^2 in the slab index k; exact in binary
MARCH_DRIFT = 0.99  # power ratio of consecutive slabs of the radial march, as after 1 % absorption
MARCH_SLABS = (
    7  # intensities of the radial march: the first 6 solved in turn, the 7th compared
)
WARM_RTOL = (
    1e-9  # chi from any start against the cold chi, at _convolutions' tolerance 1e-10
)
WRONG_STATE_WINDOW = (
    8  # pixels per side of the plane window of the wrong-shape state test
)
WRONG_STATE_HALF_WIDTH = (
    1e-3  # m; half width of that window, as test_uniform_beam_with_transport_is_tier1
)
BEAM_SUM = (
    5.0 / 100e-6**2
)  # W/m^2, intensity summed over the window: 5 W on 100 um pixels, as NLSE's march
ABSORBED_RATIO = 0.93  # power ratio of consecutive slabs of the 1 W, -2 GHz NLSE march at slab 5 (benchmarks/profiles/2026-12-03-march-growth.md)
SATURATED_RATIO = 0.99  # that of a beam losing 1 % a slab: the plain polynomial misses its sums by 1e-6, under SCALED_START_MISS
SUM_RTOL = (
    1e-14  # coefficients against their closed form: rounding of a few products of q
)
SUM_ATOL = (
    1e-15  # 1 - sum c_k of the plain start: rounding of 3 - 3 + 1, exact in binary
)
CUT_PIXELS = 1  # pixels cut off the last box axis of the wrong-shape state
START_RTOL = 1e-14  # max |start - sum c_k s_k| / max |sum c_k s_k|: rounding, sum |c_k| = 7 times eps 2.2e-16 = 1.6e-15; 0 measured with the plain c_k, 7e-16 with the scaled ones (M3 Max)
EXTRAPOLATORS = [
    pytest.param((jnp, _extrapolate), id="jax"),
    pytest.param(
        (np, functools.partial(_library_start, native)),
        id="native",
        marks=pytest.mark.skipif(
            not native.available(), reason="native extension not built"
        ),
    ),
]  # (array module, extrapolation) of each method's start: _solve's on the box, ak_combine's packed


def _method_array(values: np.ndarray, method: str):
    """The array values as a deviation of method: a DeviceArray for "cuda", a JAX array for "jax", else NumPy."""
    match method:
        case "cuda":
            return cuda.DeviceArray.from_host(values)
        case "jax":
            return jnp.asarray(values)
        case _:
            return values


def _tier1(intensity):
    """Tier-1 chi(I) at the owner's waist; chi(0) is the exact linear limit."""
    kwargs = {
        "basis": BASIS,
        "sup": SUP,
        "line": "D2",
        "delta": DELTA,
        "rates": RATES,
        "mesh": MESH,
    }
    if intensity == 0.0:
        return complex(linear_susceptibility(**kwargs))
    else:
        return complex(susceptibility(intensity, **kwargs))


def _gaussian(radius, power, waist):
    return 2 * power / (math.pi * waist**2) * np.exp(-2 * radius**2 / waist**2)


@pytest.mark.parametrize("method", PLANE_METHODS)
def test_no_transport_is_tier1_per_pixel(method):
    x = np.linspace(-1e-3, 1e-3, 4)
    grid = plane_grid(x, x, math.inf)
    medium = nonlocal_medium(grid, TRANSIT_TABLE, Transport(0.0, 1e5, math.inf))
    intensity = np.array(TRANSIT_TABLE.intensities)[[0, 1, 2, 3]][:, None] * np.ones(4)
    chi, state = chi_map(medium, intensity, tolerance=1e-12, method=method)
    expected = [_tier1(float(i)) for i in intensity[:, 0]]
    np.testing.assert_allclose(
        np.asarray(chi), np.array(expected)[:, None] * np.ones(4), rtol=1e-10
    )
    assert state.residual <= 1e-11


@pytest.mark.parametrize("method", PLANE_METHODS)
def test_uniform_beam_with_transport_is_tier1(method):
    x = np.linspace(-1e-3, 1e-3, 8)
    grid = plane_grid(x, x, math.inf)
    transport = Transport(
        TRANSIT_TABLE.speed, TRANSIT_TABLE.spin_exchange_rate, math.inf
    )
    medium = nonlocal_medium(grid, TRANSIT_TABLE, transport)
    intensity = float(TRANSIT_TABLE.intensities[2])
    chi, _ = chi_map(medium, np.full((8, 8), intensity), tolerance=1e-12, method=method)
    np.testing.assert_allclose(np.asarray(chi), _tier1(intensity), rtol=1e-10)


def test_dark_cell_is_linear_chi():
    medium = nonlocal_medium(RADIAL, TRANSIT_TABLE, default_transport(TRANSIT_TABLE))
    chi, _ = chi_map(medium, np.zeros(RADIAL.r.size))
    np.testing.assert_allclose(np.asarray(chi), _tier1(0.0), rtol=1e-12)
    no_light = nonlocal_medium(
        RADIAL, CONSERVING_TABLE, default_transport(CONSERVING_TABLE)
    )
    _, state = chi_map(no_light, np.zeros(RADIAL.r.size))
    np.testing.assert_array_equal(np.asarray(state.deviation), 0.0)
    np.testing.assert_allclose(np.asarray(chi), medium.chi_zero, rtol=1e-14)


def test_medium_exposes_chi_zero_and_wavelength():
    medium = nonlocal_medium(RADIAL, TRANSIT_TABLE, default_transport(TRANSIT_TABLE))
    assert isinstance(medium.chi_zero, complex)
    np.testing.assert_allclose(medium.chi_zero, _tier1(0.0), rtol=1e-12)
    assert medium.wavelength == pytest.approx(D2_WAVELENGTH, rel=1e-9)


def test_ground_population_is_conserved():
    medium = nonlocal_medium(
        RADIAL, CONSERVING_TABLE, default_transport(CONSERVING_TABLE)
    )
    _, state = chi_map(medium, _gaussian(RADIAL.r, 1.0, WAIST), tolerance=1e-10)
    deviation = np.asarray(state.deviation)
    # The total of every sublevel is 1^T orbit delta: weight each kept population by its multiplicity.
    total = np.einsum("g,vg...->v...", CONSERVING_TABLE.orbit.sum(axis=0), deviation)
    assert np.abs(total).max() <= 1e-11 * np.abs(deviation).max()
    np.testing.assert_array_equal(deviation[..., RADIAL.r >= CELL_RADIUS], 0.0)


CONVOLUTIONS = [0]  # host-side count of kernel convolutions, one per GMRES matvec


def _count_convolution():
    CONVOLUTIONS[0] += 1


def _counting_convolve(field, inner):
    """inner(field), counting each call on the host."""
    jax.debug.callback(_count_convolution)
    return inner(field)


def _convolutions(medium, intensity, initial):
    """chi_map at tolerance 1e-10 and the number of kernel convolutions it took."""
    CONVOLUTIONS[0] = 0
    chi, state = chi_map(medium, intensity, initial=initial, tolerance=1e-10)
    jax.effects_barrier()
    return chi, state, CONVOLUTIONS[0]


def test_warm_start_and_nonconvergence():
    medium = nonlocal_medium(
        RADIAL, CONSERVING_TABLE, default_transport(CONSERVING_TABLE)
    )
    counting = dataclasses.replace(
        medium,
        convolve=tree_util.Partial(_counting_convolve, inner=medium.convolve),
    )
    intensity = _gaussian(RADIAL.r, 1.0, WAIST)
    chi, state, cold = _convolutions(counting, intensity, None)
    # next slab: 1 % less power, as after absorption; the same slab again
    _, _, warm = _convolutions(counting, 0.99 * intensity, state)
    again, repeat, same = _convolutions(counting, intensity, state)
    assert warm < cold
    assert same < warm
    np.testing.assert_allclose(np.asarray(again), np.asarray(chi), rtol=1e-9)
    assert repeat.residual <= 1e-9
    with pytest.raises(RuntimeError, match="did not converge"):
        chi_map(medium, intensity, tolerance=1e-30)


@pytest.mark.parametrize("extrapolator", EXTRAPOLATORS)
def test_extrapolation_is_exact_on_polynomials(extrapolator):
    """Count deviations on a polynomial of degree count - 1 in k extrapolate to its next value."""
    module, extrapolate = extrapolator
    for count in range(1, EXTRAPOLATION_HISTORY + 2):
        values = np.polynomial.polynomial.polyval(
            np.arange(count + 1), POLYNOMIAL[:count]
        )
        newest_first = tuple(module.full(2, values[k]) for k in reversed(range(count)))
        guess = extrapolate(newest_first, _extrapolation_coefficients(count))
        np.testing.assert_array_equal(np.asarray(guess), values[count])
    single = module.ones(2)
    assert extrapolate((single,), (1.0,)) is single


def _absorbed_sums(ratio: float, count: int) -> tuple[float, ...]:
    """Intensity sums of `count` slabs before one of BEAM_SUM, each `ratio` of the one before.

    Args:
        ratio: Power ratio q of consecutive slabs.
        count: Slabs before, newest first.

    Returns:
        BEAM_SUM / q^k for k = 1 .. count, W/m^2.
    """
    return tuple(BEAM_SUM / ratio**k for k in range(1, count + 1))


def test_start_coefficients_scale_by_the_intensity_sums_or_fall_back():
    """c_k q^(k+1) on a sustained decay with every sum held, finite, positive and in range.

    Else, and for a single deviation (the start is then the deviation itself), the plain c_k.
    """
    count = EXTRAPOLATION_HISTORY + 1
    plain = _extrapolation_coefficients(count)
    held = _absorbed_sums(ABSORBED_RATIO, SUMS_HELD)
    scaled = _start_coefficients(count, held, BEAM_SUM)
    expected = [c * ABSORBED_RATIO ** (k + 1) for k, c in enumerate(plain)]
    np.testing.assert_allclose(scaled, expected, rtol=SUM_RTOL)
    linear = (2 * ABSORBED_RATIO, -(ABSORBED_RATIO**2))  # (2 S / S_0, -S / S_1)
    np.testing.assert_allclose(
        _start_coefficients(2, held, BEAM_SUM), linear, rtol=SUM_RTOL
    )
    assert _start_coefficients(1, held, BEAM_SUM) == _extrapolation_coefficients(1)
    dark, far = 0.0, BEAM_SUM * START_SCALE_RANGE**2
    fallbacks = {
        "no sums": ((), BEAM_SUM),
        "a sum short": (held[: SUMS_HELD - 1], BEAM_SUM),
        "saturated": (_absorbed_sums(SATURATED_RATIO, SUMS_HELD), BEAM_SUM),
        "dark slab": ((held[0], dark, *held[2:]), BEAM_SUM),
        "negative": ((held[0], -held[1], *held[2:]), BEAM_SUM),
        "inf": ((held[0], math.inf, *held[2:]), BEAM_SUM),
        "nan": ((held[0], math.nan, *held[2:]), BEAM_SUM),
        "subnormal": ((held[0], math.ulp(dark), *held[2:]), BEAM_SUM),
        "out of range": ((held[0], far, *held[2:]), BEAM_SUM),
        "dark next": (held, dark),
    }
    for name, (sums, next_sum) in fallbacks.items():
        assert _start_coefficients(count, sums, next_sum) == plain, name


def test_start_is_scaled_only_on_a_decay_of_this_slab_and_the_last():
    """A large miss of the plain quadratic on one of the two slabs and none on the other: plain.

    Held sums constant at BEAM_SUM: the quadratic misses the last slab by 0 and a slab of
    q BEAM_SUM by 1 - q. Held sums constant but the newest, q BEAM_SUM: it misses the last slab
    by (1 - q) / q and hits 3 q - 2 of BEAM_SUM exactly. Both misses exceed SCALED_START_MISS.
    """
    count = EXTRAPOLATION_HISTORY + 1
    plain = _extrapolation_coefficients(count)
    steady = (BEAM_SUM,) * SUMS_HELD
    dropped = (ABSORBED_RATIO * BEAM_SUM, *steady[1:])
    for sums, next_sum in (
        (steady, ABSORBED_RATIO * BEAM_SUM),
        (dropped, (3 * ABSORBED_RATIO - 2) * BEAM_SUM),
    ):
        assert _start_coefficients(count, sums, next_sum) == plain
    assert 1 - ABSORBED_RATIO > SCALED_START_MISS


def test_restart_drops_the_history_and_waits_for_a_new_sequence_of_sums():
    """A restarted state starts from its deviation alone, with only its own slab's sum.

    Marching on from it at a sustained decay q, the start is scaled once SUMS_HELD sums of the
    new sequence are held (the fourth slab after the restart), not before.
    """
    deviation = np.ones(2)
    state = SlabState(
        deviation,
        0.0,
        (deviation,) * EXTRAPOLATION_HISTORY,
        _absorbed_sums(ABSORBED_RATIO, SUMS_HELD),
    )
    restarted = state.restart()
    assert _deviations(restarted) == (deviation,)
    assert restarted.intensity_sums == state.intensity_sums[:1]
    scaled = []
    for slab in range(SUMS_HELD):
        intensity_sum = BEAM_SUM * ABSORBED_RATIO**slab
        count = len(_deviations(restarted))
        coefficients = _start_coefficients(
            count, restarted.intensity_sums, intensity_sum
        )
        scaled.append(coefficients != _extrapolation_coefficients(count))
        restarted = _next_state(restarted, deviation, 0.0, intensity_sum)
    assert scaled == [False] * (SUMS_HELD - 1) + [True]


def test_scaled_start_misses_a_saturated_deviation_by_the_closed_form():
    """Saturation, a constant deviation: the plain start is exact, the scaled one misses by (1 - q)^3.

    sum_k c_k q^(k+1) = 3 q - 3 q^2 + q^3 = 1 - (1 - q)^3 of the constant. On the 1 W march's
    decay the sums pass SCALED_START_MISS and the start is scaled, so it misses; on a beam losing
    1 % a slab they do not, and the start is plain, so it is exact.
    """
    count = EXTRAPOLATION_HISTORY + 1
    for ratio, miss in (
        (ABSORBED_RATIO, (1 - ABSORBED_RATIO) ** count),
        (SATURATED_RATIO, 0.0),
    ):
        sums = _absorbed_sums(ratio, SUMS_HELD)
        coefficients = _start_coefficients(count, sums, BEAM_SUM)
        assert 1 - sum(coefficients) == pytest.approx(miss, rel=SUM_RTOL, abs=SUM_ATOL)
    absorbed = _absorbed_sums(ABSORBED_RATIO, SUMS_HELD)
    assert (
        1 - ABSORBED_RATIO
    ) ** count > SCALED_START_MISS  # the sums' own plain miss, scaled
    assert absorbed[-1] < START_SCALE_RANGE * BEAM_SUM


def _counted_start(medium, intensity, initial):
    """_convolutions, and the start chi_map handed to _solve (its argument `initial`)."""
    with mock.patch.object(nonlocal_chi, "_solve", wraps=_solve) as spy:
        chi, state, convolutions = _convolutions(medium, intensity, initial)
    call = inspect.signature(_solve).bind(*spy.call_args.args, **spy.call_args.kwargs)
    return chi, state, convolutions, np.asarray(call.arguments["initial"])


def _start_error(start, state, held, intensity_sum) -> float:
    """Relative error of start against sum_k c_k s_(n-k) over `held` earlier deviations (max norms).

    Args:
        start: The start chi_map handed its solver.
        state: The state it started from.
        held: Earlier deviations of the state combined.
        intensity_sum: Sum of the started slab's intensity, W/m^2: c_k from _start_coefficients.

    Returns:
        max |start - expected| / max |expected|.
    """
    deviations = (state.deviation, *state.history[:held])
    coefficients = _start_coefficients(held + 1, state.intensity_sums, intensity_sum)
    expected = sum(
        c * np.asarray(d) for c, d in zip(coefficients, deviations, strict=True)
    )
    return np.abs(start - expected).max() / np.abs(expected).max()


def test_radial_march_extrapolates_the_initial_guess():
    """The radial grid (method "jax") starts from the extrapolation too; chi stays the cold chi.

    Kernel convolutions of the 7th slab, measured on this commit: 82 cold, 58 from the last
    deviation, 45 linear, 32 quadratic (at the 5th slab 81, 58, 46, 56: a pure power drift on 3
    classes needs a few slabs before the quadratic start pays).
    """
    medium = nonlocal_medium(
        RADIAL, CONSERVING_TABLE, default_transport(CONSERVING_TABLE)
    )
    counting = dataclasses.replace(
        medium,
        convolve=tree_util.Partial(_counting_convolve, inner=medium.convolve),
    )
    *earlier, last = (
        _gaussian(RADIAL.r, MARCH_DRIFT**k, WAIST) for k in range(MARCH_SLABS)
    )
    intensity_sum = float(np.sum(np.asarray(last)))
    state = None
    for intensity in earlier:
        _, state, _ = _convolutions(counting, intensity, state)
    reference, _, cold = _convolutions(counting, last, None)
    counts = []
    for held in range(EXTRAPOLATION_HISTORY + 1):
        cut = state._replace(history=state.history[:held])
        chi, _, convolutions, start = _counted_start(counting, last, cut)
        assert _start_error(start, state, held, intensity_sum) <= START_RTOL
        np.testing.assert_allclose(
            np.asarray(chi), np.asarray(reference), rtol=WARM_RTOL
        )
        counts.append(convolutions)
    previous, linear, quadratic = counts
    assert quadratic < linear < previous < cold
    longer = state._replace(history=(*state.history, state.deviation))
    *_, start = _counted_start(counting, last, longer)
    assert (
        _start_error(start, state, EXTRAPOLATION_HISTORY, intensity_sum) <= START_RTOL
    )


WEAK_DRIVE = (
    1e-18  # scale of one class's right-hand side; below the 2.2e-16 GMRES threshold
)
LOOSE_TOLERANCE = 1e-2  # relative residual; the classes stop at different residuals
WEAK_SLACK = 10.0  # weak class's max error over tolerance x its scale at sigma_vc = sigma_SE: 2.4 measured at 1e-6, 1.8 at 1e-5 (M3 Max)


def _solve_scaled(medium, intensity, drive, tolerance, initial):
    """Deviation and residual of _solve with class v's right-hand side times drive[v]."""
    grid, table = medium.grid, medium.table
    window_shape, offset = grid.window_shape(), tuple(grid.offset)
    generator, _, _, rhs, tau = _slab_data(
        jnp.asarray(intensity),
        jnp.asarray(table.intensities),
        jnp.asarray(table.generator),
        jnp.asarray(table.readout),
        jnp.asarray(table.trace),
        jnp.asarray(table.thermal),
        medium.convolve,
        medium.mask,
        medium.weight,
        window_shape,
        tuple(grid.box_shape),
        offset,
    )
    scale = jnp.asarray(drive).reshape(-1, *([1] * (rhs.ndim - 1)))
    norms = _drive_norms(
        generator, medium.outside, table.thermal, medium.mask, window_shape, offset
    )
    solution, residual = _solve(
        scale * rhs,
        jnp.zeros_like(rhs) if initial is None else initial,
        tolerance,
        tau,
        jnp.asarray(drive) * norms,
        medium.convolve,
        medium.mask,
        generator,
        medium.outside,
        medium.transport.rate,
        window_shape,
        offset,
        KRYLOV_DIMENSION,
        MAX_RESTARTS,
    )
    return np.asarray(solution), float(residual)


def test_weak_and_dark_classes_are_solved_per_class():
    """A class with a 1e-18 drive is solved to scale; a dark class is exactly 0, warm start or not.

    At sigma_vc = sigma_SE, where WEAK_SLACK was measured: at the default sigma_vc the weak
    class's error is 81 x tolerance x its scale (the reference class carries the same error).
    """
    transport = default_transport(
        CONSERVING_TABLE, velocity_changing_cross_section=SPIN_EXCHANGE_CROSS_SECTION
    )
    medium = nonlocal_medium(RADIAL, CONSERVING_TABLE, transport)
    intensity = _gaussian(RADIAL.r, 1.0, WAIST)
    reference, _ = _solve_scaled(
        medium, intensity, (1.0, 1.0, 1.0), SOLVE_TOLERANCE, None
    )
    solution, residual = _solve_scaled(
        medium, intensity, (1.0, WEAK_DRIVE, 0.0), SOLVE_TOLERANCE, reference
    )
    assert residual <= RESIDUAL_SLACK * SOLVE_TOLERANCE
    np.testing.assert_allclose(solution[0], reference[0], rtol=1e-9)
    np.testing.assert_allclose(
        solution[1],
        WEAK_DRIVE * reference[1],
        atol=WEAK_SLACK * SOLVE_TOLERANCE * WEAK_DRIVE * np.abs(reference[1]).max(),
    )
    np.testing.assert_array_equal(solution[2], 0.0)


def test_residual_is_the_worst_class():
    """The reported residual is the largest of the per-class residuals."""
    medium = nonlocal_medium(
        RADIAL, CONSERVING_TABLE, default_transport(CONSERVING_TABLE)
    )
    intensity = _gaussian(RADIAL.r, 1.0, WAIST)
    alone = [
        _solve_scaled(medium, intensity, only, LOOSE_TOLERANCE, None)[1]
        for only in np.eye(N_VELOCITY)
    ]
    _, together = _solve_scaled(
        medium, intensity, np.ones(N_VELOCITY), LOOSE_TOLERANCE, None
    )
    assert min(alone) < 0.9 * max(alone)
    assert together == pytest.approx(max(alone), rel=1e-12)


def test_rejects_bad_shapes_and_grids():
    transport = default_transport(CONSERVING_TABLE)
    medium = nonlocal_medium(RADIAL, CONSERVING_TABLE, transport)
    with pytest.raises(ValueError, match="window"):
        chi_map(medium, np.zeros(RADIAL.r.size + 1))
    with pytest.raises(ValueError, match="beyond"):
        nonlocal_medium(radial_grid(16, 10e-3), CONSERVING_TABLE, transport)
    reach = CELL_RADIUS + RADIAL_WALL_MARGIN * transport.speed / transport.rate
    with pytest.raises(ValueError, match="mean free paths"):
        nonlocal_medium(radial_grid(64, 0.99 * reach), CONSERVING_TABLE, transport)
    with pytest.raises(ValueError, match="beyond"):
        nonlocal_medium(RADIAL, CONSERVING_TABLE, Transport(1.0, 1.0, math.inf))
    window = np.linspace(-1e-3, 1e-3, 8)
    with pytest.raises(ValueError, match="hold the cell"):
        nonlocal_medium(
            plane_grid(window, window, math.inf), CONSERVING_TABLE, transport
        )
    state = chi_map(medium, np.zeros(RADIAL.r.size))[1]
    short = state._replace(deviation=state.deviation[..., :-1])
    with pytest.raises(ValueError, match="initial state shape"):
        chi_map(medium, np.zeros(RADIAL.r.size), initial=short)


@pytest.mark.parametrize("method", PLANE_METHODS)
def test_wrong_shape_state_raises_one_message_for_every_method(method):
    # A deviation of neither the box's nor the packed shape, in the method's own array type.
    x = np.linspace(-WRONG_STATE_HALF_WIDTH, WRONG_STATE_HALF_WIDTH, WRONG_STATE_WINDOW)
    transport = Transport(
        TRANSIT_TABLE.speed, TRANSIT_TABLE.spin_exchange_rate, math.inf
    )
    medium = nonlocal_medium(plane_grid(x, x, math.inf), TRANSIT_TABLE, transport)
    box = (*TRANSIT_TABLE.generator.shape[1:3], *medium.grid.box_shape)
    short = (*box[:-1], box[-1] - CUT_PIXELS)
    wrong = SlabState(_method_array(np.zeros(short), method), SOLVE_TOLERANCE, ())
    expected = (
        f"initial state shape {short} fits neither the medium's box {box} "
        "nor its packed pixels"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(expected)}$"):
        chi_map(medium, np.zeros(medium.grid.window_shape()), wrong, method=method)


@pytest.mark.parametrize(
    "fields",
    [
        (1.0, 0.0, CELL_RADIUS),
        (-1.0, 1.0, CELL_RADIUS),
        (1.0, 1.0, 0.0),
        (math.nan, 1.0, CELL_RADIUS),
    ],
)
def test_transport_rejects_unphysical_fields(fields):
    with pytest.raises(ValueError, match="need rate > 0, speed >= 0"):
        Transport(*fields)


@pytest.mark.parametrize("method", PLANE_METHODS)
def test_off_centre_window_sees_the_wall_on_the_cell_axis(method):
    # Both windows sit on the same 0.2 mm lattice and get boxes of the same size centred on the
    # cell axis, hence the same periodic cell: chi agrees where they overlap. A box centred on the
    # shifted window ends at x = -10.4 mm and cuts the cell (measured 6e-8 relative mismatch).
    spacing = 0.2e-3
    centred = np.arange(60) * spacing - 6e-3
    shifted = np.arange(60) * spacing - 2e-3  # x in [-2, 9.8] mm
    transport = default_transport(CONSERVING_TABLE)
    chis = []
    for x in (centred, shifted):
        grid = plane_grid(x, x, CELL_RADIUS)
        box_x, _ = grid.box_axes()
        assert box_x[0] <= -CELL_RADIUS and box_x[-1] >= CELL_RADIUS
        medium = nonlocal_medium(grid, CONSERVING_TABLE, transport)
        intensity = _gaussian(np.hypot(x[:, None], x[None, :]), 0.05, 0.5e-3)
        chis.append(
            np.asarray(chi_map(medium, intensity, tolerance=1e-10, method=method)[0])
        )
    overlap = slice(20, 60), slice(0, 40)  # centred[20:] == shifted[:40]
    np.testing.assert_allclose(centred[overlap[0]], shifted[overlap[1]], atol=1e-15)
    np.testing.assert_allclose(
        chis[1][overlap[1], overlap[1]], chis[0][overlap[0], overlap[0]], rtol=1e-9
    )


@pytest.mark.parametrize("method", PLANE_METHODS)
def test_plane_window_matches_radial_grid_in_production(method):
    # Production path: default table (23 Doppler classes, 64 nodes per decade), 64^2 window of
    # 12 mm in the padded box with the wall at CELL_RADIUS, against the radial grid.
    # Measured max |d chi_plane - d chi_radial| / max |d chi_radial|: 3.3e-5 at 0.5 W, 2.5e-5 at 5 W
    # (1.6e-4 and 2.2e-4 at sigma_vc = sigma_SE).
    table = build_pumping_table(TEMPERATURE, DETUNING)
    transport = default_transport(table)
    x = (np.arange(64) - 31.5) * (12e-3 / 64)
    plane = nonlocal_medium(plane_grid(x, x, CELL_RADIUS), table, transport)
    radial_nodes = radial_grid(1024, 25e-3)
    radial = nonlocal_medium(radial_nodes, table, transport)
    radius = np.hypot(x[:, None], x[None, :])
    dark_plane = np.asarray(chi_map(plane, np.zeros((64, 64)), method=method)[0])
    dark_radial = np.asarray(chi_map(radial, np.zeros(radial_nodes.r.size))[0])
    for power in (0.5, 5.0):
        plane_chi = np.asarray(
            chi_map(plane, _gaussian(radius, power, WAIST), method=method)[0]
        )
        radial_chi = np.asarray(
            chi_map(radial, _gaussian(radial_nodes.r, power, WAIST))[0]
        )
        reference = radial_chi - dark_radial
        on_window = np.interp(radius, radial_nodes.r, reference.real) + 1j * np.interp(
            radius, radial_nodes.r, reference.imag
        )
        error = np.abs(plane_chi - dark_plane - on_window).max()
        assert error <= 3e-4 * np.abs(reference).max()


HYPERFINE = build_basis("Rb87", ("D2",), "hyperfine")
WEAK_PEAK = 1e-3  # W/m^2; << the first table node, so the response is linear
SOURCE_WAIST = 0.5e-3  # m


def _weighted_source(source_radius, radius, speed, rate):
    if source_radius == 0.0:
        return 0.0
    else:
        return (
            2
            * math.pi
            * source_radius
            * kernel(source_radius, speed, rate)
            * math.exp(-2 * (radius - source_radius) ** 2 / SOURCE_WAIST**2)
            * special.i0e(4 * radius * source_radius / SOURCE_WAIST**2)
        )


def _ballistic_gaussian(radius, speed, rate):
    """Closed form G * exp(-2 r^2 / w^2) by real-space quadrature."""
    split = radius + 5 * SOURCE_WAIST
    points = [radius] if radius > 0 else None
    args = (radius, speed, rate)
    near, _ = integrate.quad(
        _weighted_source, 0.0, split, args=args, limit=500, points=points
    )
    far, _ = integrate.quad(_weighted_source, split, np.inf, args=args, limit=500)
    return near + far


def test_weak_beam_follows_ballistic_green_function():
    # Hyperfine basis: S0 = R_SE (p_th 1^T - 1); with gamma_c = R_SE (sigma_vc = sigma_SE, set
    # here: not the default), (gamma_c + S0) delta = 0 for 1^T delta = 0, so
    # delta = m G * [I S1 p_th] exactly at first order in I.
    table = build_pumping_table(
        TEMPERATURE,
        DETUNING,
        basis=HYPERFINE,
        intensity_min=1.0,
        intensity_max=10.0,
        points_per_decade=1,
        n_velocity=N_VELOCITY,
    )
    transport = default_transport(
        table, velocity_changing_cross_section=SPIN_EXCHANGE_CROSS_SECTION
    )
    medium = nonlocal_medium(RADIAL, table, transport)
    profile = np.exp(-2 * RADIAL.r**2 / SOURCE_WAIST**2)
    _, state = chi_map(medium, WEAK_PEAK * profile, tolerance=1e-12)
    slope = (
        (table.generator[1] - table.generator[0]) @ table.thermal / table.intensities[1]
    )
    nodes = [
        0,
        int(np.searchsorted(RADIAL.r, 0.5e-3)),
        int(np.searchsorted(RADIAL.r, 2e-3)),
    ]
    spread = np.array(
        [
            _ballistic_gaussian(RADIAL.r[i], transport.speed, transport.rate)
            for i in nodes
        ]
    )
    expected = WEAK_PEAK * slope[:, :, None] * spread
    np.testing.assert_allclose(
        np.asarray(state.deviation)[..., nodes],
        expected,
        rtol=1e-5,
        atol=1e-5 * np.abs(expected).max(),
    )


def test_velocity_changing_default_is_skupins_cross_section():
    """gamma_c = R_SE sigma_vc / sigma_SE, sigma_vc = Skupin's by default; sigma_SE gives R_SE bitwise."""
    assert VELOCITY_CHANGING_CROSS_SECTION == SKUPIN_CROSS_SECTION
    transport = default_transport(CONSERVING_TABLE)
    assert transport.rate == pytest.approx(
        CONSERVING_TABLE.spin_exchange_rate
        * SKUPIN_CROSS_SECTION
        / SPIN_EXCHANGE_CROSS_SECTION,
        rel=1e-15,
    )
    assert not transport.axial_redistribution
    spin_exchange = default_transport(
        CONSERVING_TABLE, velocity_changing_cross_section=SPIN_EXCHANGE_CROSS_SECTION
    )
    assert spin_exchange.rate == CONSERVING_TABLE.spin_exchange_rate
    with pytest.raises(ValueError, match="rate"):
        default_transport(CONSERVING_TABLE, velocity_changing_cross_section=0.0)


def _redistributed_tier1(table, node, rate):
    """Uniform beam, infinite cell: gamma_c (delta_j - sum_k w_k delta_k) - S_j delta_j = (S_j - S0_j) p_th."""
    generator = np.asarray(table.generator[node])
    n_velocity, n_g = generator.shape[:2]
    weights = doppler_mesh(n_velocity)[1]
    mixing = np.kron(
        np.eye(n_velocity) - np.outer(np.ones(n_velocity), weights / weights.sum()),
        np.eye(n_g),
    )
    system = rate * mixing - _block_diagonal(generator)
    thermal = np.asarray(table.thermal)
    drive = np.einsum("vgh,h->vg", generator - np.asarray(table.generator[0]), thermal)
    populations = thermal + np.linalg.solve(system, drive.ravel()).reshape(
        n_velocity, n_g
    )
    readout, trace = np.asarray(table.readout[node]), np.asarray(table.trace[node])
    return complex(
        np.sum(np.sum(readout * populations, 1) / np.sum(trace * populations, 1))
    )


def _block_diagonal(blocks):
    n_velocity, n_g = blocks.shape[:2]
    out = np.zeros((n_velocity * n_g, n_velocity * n_g))
    for j in range(n_velocity):
        out[j * n_g : (j + 1) * n_g, j * n_g : (j + 1) * n_g] = blocks[j]
    return out


def _uniform_chi(table, axial):
    """Susceptibility of a uniform beam at table node AXIAL_NODE on an infinite plane, method "jax"."""
    x = np.linspace(-1e-3, 1e-3, 8)
    transport = Transport(
        table.speed, table.spin_exchange_rate, math.inf, axial_redistribution=axial
    )
    medium = nonlocal_medium(plane_grid(x, x, math.inf), table, transport)
    intensity = float(table.intensities[AXIAL_NODE])
    chi, _ = chi_map(medium, np.full((8, 8), intensity), tolerance=1e-12)
    return np.asarray(chi), medium.chi_zero


def test_axial_redistribution_of_a_uniform_beam_is_the_coupled_local_solve():
    """A collision redraws v_z too: the classes couple through gamma_c sum_k w_k delta_k."""
    per_class, chi_zero = _uniform_chi(AXIAL_TABLE, axial=False)
    chi, _ = _uniform_chi(AXIAL_TABLE, axial=True)
    pumped = np.abs(per_class - chi_zero).max()
    assert np.abs(chi - per_class).max() > AXIAL_MIN_SHIFT * pumped
    expected = _redistributed_tier1(
        AXIAL_TABLE, AXIAL_NODE, AXIAL_TABLE.spin_exchange_rate
    )
    np.testing.assert_allclose(chi, expected, rtol=0, atol=1e-10 * pumped)


@pytest.mark.parametrize("method", ["native", "metal", "cuda"])
def test_axial_redistribution_needs_jax(method):
    x = np.linspace(-1e-3, 1e-3, 4)
    transport = Transport(
        CONSERVING_TABLE.speed, CONSERVING_TABLE.spin_exchange_rate, math.inf, True
    )
    medium = nonlocal_medium(plane_grid(x, x, math.inf), CONSERVING_TABLE, transport)
    with pytest.raises(ValueError, match="axial_redistribution needs 'jax'"):
        chi_map(medium, np.ones((4, 4)), method=method)
