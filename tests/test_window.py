"""alkalichi.window: the slab solved on its window alone, against the whole cell and a closed form."""

import dataclasses
import functools
import math
import warnings

import numpy as np
import pytest
from alkalichi import (
    nonlocal_chi,
    slab as slab_module,
    window,
)
from alkalichi.ballistic import plane_grid, radial_grid
from alkalichi.constants import (
    CELL_RADIUS,
    SPIN_EXCHANGE_CROSS_SECTION,
    VELOCITY_CHANGING_CROSS_SECTION,
)
from alkalichi.fine_grid import FINE_STENCIL
from alkalichi.nonlocal_chi import (
    SOLVE_TOLERANCE,
    chi_map,
    chi_maps,
    default_transport,
    nonlocal_medium,
    two_beam_medium,
)
from alkalichi.pumping import build_pumping_table, build_two_beam_table
from alkalichi.slab import (
    SLAB_LIBRARIES,
    TWO_BEAM_WINDOW_SHARE,
    WINDOW_SHARE,
    WINDOW_TOLERANCE,
    SlabState,
    _packed_shape,
    _reduced,
    _slab,
    _state_layout,
    _window,
    box_deviation,
)
from conftest import (
    OWNER_POWER as POWER,
    OWNER_TEMPERATURE as TEMPERATURE,
    OWNER_WAIST as WAIST,
    OWNER_WINDOW_WIDTH as WIDTH,
    REDUCED_WINDOW as WINDOW,
    SMALL_WINDOW,
    always_reduced,
    chi_error,
    contrast_error,
    gaussian,
    needs_cuda,
    needs_metal,
    needs_native,
    never_reduced,
    plane_medium,
    slab_table,
    window_residuals,
)
from test_nonlocal_chi import HYPERFINE, SOURCE_WAIST, WEAK_PEAK, _ballistic_gaussian

pytestmark = needs_native

METHODS = ("native", pytest.param("cuda", marks=needs_cuda))
REFERENCE_TOLERANCE = 1e-8  # of the "jax" references, solved on the whole cell
SHIFT = 1.5e-3  # m; centre of the structured beam, off both axes
CORE_WAIST = 0.6e-3  # m; 1/e^2 radius of its dark core, and scale of its fringes
WINDOW_ERROR = 1e-5  # of chi and delta: the default solve tolerance
STATE_TOLERANCE = 1e-7  # of the solve whose delta is compared: at 1e-5 the whole cell's own delta is 4e-5 from "jax"'s
GREEN_WINDOW, GREEN_WIDTH = 64, 8e-3  # pixels per side and m; 4 pixels per SOURCE_WAIST
GREEN_ERROR = 1e-5  # the default solve tolerance; 6e-7 measured
THREADS = 4  # pool threads of the thread-count test
TWO_BEAMS = (-8e9, 2e9)  # Hz; detunings, as tests/test_two_beam_undersampling.py
WEAK_POWER = 0.05  # W; of the narrow beam of the error test: far under saturation, where chi follows the flights alone
ERROR_TOLERANCE = (
    1e-10  # of the solves that measure the reduction's error, 1e-8 to 1e-5
)
LONG, SHORT = (
    VELOCITY_CHANGING_CROSS_SECTION / 10,
    VELOCITY_CHANGING_CROSS_SECTION * 10,
)  # m^2; cross sections of a long and a short mean free path
CENTRE = (0.0, 0.0)
ON_PIXEL = (
    -WIDTH / 128,
    -WIDTH / 128,
)  # m; puts a pixel of 64 on the cell's centre: the window and its margin are their own mirror images, and the core is folded
ERROR_CASES = {
    "centred": (423.15, VELOCITY_CHANGING_CROSS_SECTION, (WIDTH, WIDTH), CENTRE, (64, 64), 6e-7),
    "folded": (423.15, VELOCITY_CHANGING_CROSS_SECTION, (WIDTH, WIDTH), ON_PIXEL, (64, 64), 6e-7),
    "off centre": (423.15, VELOCITY_CHANGING_CROSS_SECTION, (6e-3, 6e-3), (5e-3, 3e-3), (64, 64), 3e-6),
    "not square": (423.15, VELOCITY_CHANGING_CROSS_SECTION, (14e-3, 6e-3), CENTRE, (96, 64), 5e-7),
    "wide": (423.15, VELOCITY_CHANGING_CROSS_SECTION, (15e-3, 15e-3), CENTRE, (64, 64), 4.5e-6),
    "near the wall": (423.15, VELOCITY_CHANGING_CROSS_SECTION, (16.5e-3, 16.5e-3), CENTRE, (96, 96), 4.5e-5),
    "long flights": (373.15, LONG, (WIDTH, WIDTH), CENTRE, (64, 64), 2.5e-6),
    "short flights": (443.15, SHORT, (WIDTH, WIDTH), CENTRE, (64, 64), 2e-8),
}  # fmt: skip
# K, m^2, widths and centre of the window (m), pixels, and the most chi may be off: 1.5 times the error measured 2026-12-23 (twice for short flights)
BEAM_RANGES = {"fluid_range": (1e3, 1e6), "defect_range": (1e3, 1e5)}  # W/m^2
FOLDED_RTOL = 1e-10  # of the solves of the cores compared folded and not
FOLDED_ERROR = 1e-7  # of their largest entry; 2e-9 measured at 1e-11
# the shipped rule, read at import: any_size replaces it
NATIVE_TWO_BEAMS = slab_module.TWO_BEAM_WINDOW_SIZES["native"]


def _axis(pixels, width=WIDTH, centre=0.0):
    return centre + (np.arange(pixels) - (pixels - 1) / 2) * (width / pixels)


def _beam(kind, x, y):
    """The owner's Gaussian beam, or an off-axis one with a dark core and fringes, W/m^2."""
    match kind:
        case "gaussian":
            return gaussian(np.hypot(x[:, None], y[None, :]), POWER, WAIST)
        case _:
            radius = np.hypot(x[:, None] - SHIFT, y[None, :] + SHIFT)
            core = 1 - np.exp(-2 * radius**2 / CORE_WAIST**2)
            return gaussian(radius, POWER, WAIST) * core * np.cos(y / CORE_WAIST) ** 2


@functools.cache
def _two_beam_table():
    return build_two_beam_table(
        TEMPERATURE, *TWO_BEAMS, **BEAM_RANGES, points_per_decade=2, n_velocity=5
    )


def _one_beam_medium():
    return plane_medium(WINDOW)[0]


def _two_beam_medium():
    table, x = _two_beam_table(), _axis(WINDOW)
    return two_beam_medium(
        plane_grid(x, x, CELL_RADIUS), table, default_transport(table)
    )


@pytest.fixture(autouse=True)
def any_size(monkeypatch):
    """The size rule off: these windows are smaller than those whose march repays the setup."""
    sizes = dict.fromkeys(slab_module.WINDOW_SIZES, (0, 0, math.inf))
    for name in ("WINDOW_SIZES", "TWO_BEAM_WINDOW_SIZES"):
        monkeypatch.setattr(slab_module, name, sizes)


def _whole_tolerance(reduced, tolerance, share):
    """slab_module._solve_tolerance without the reduction's error."""
    return tolerance


def test_margin_is_the_fine_stencil():
    assert window.MARGIN == (-FINE_STENCIL[0], FINE_STENCIL[-1])


def test_level_split_into_a_conjugate_pair_at_round_off():
    """-1 twice, which eig returns as -1 +- 1e-14i with conjugate vectors: still a level of two."""
    tiny = 1e-14
    outside = np.array([[-1.0, tiny, 0.0], [-tiny, -1.0, 0.0], [1.0, 1.0, 0.0]])
    levels, level, basis = window._eigenbasis(outside, np.array([0.0, 0.0, 1.0]))
    np.testing.assert_allclose(levels, [-1.0])
    np.testing.assert_array_equal(level, [0, 0])
    np.testing.assert_allclose(outside @ basis[:, :2], -basis[:, :2], atol=1e-13)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("factors", [(1, 1), (2, 3)])
@pytest.mark.parametrize("kind", ["gaussian", "structured"])
def test_window_matches_the_whole_cell(kind, factors, method):
    """One beam, chi on the window or a finer grid: cold, and warm from its own and from "jax"'s state."""
    medium, _ = plane_medium(WINDOW)
    x, y = (
        medium.grid.x[0] + np.arange(WINDOW * f) * (WIDTH / WINDOW / f) for f in factors
    )
    intensity = _beam(kind, x, y)
    reference, whole = chi_map(
        medium, intensity, tolerance=REFERENCE_TOLERANCE, method="jax"
    )
    solve = {"tolerance": SOLVE_TOLERANCE, "method": method}
    chi, state = chi_map(medium, intensity, **solve)
    assert _state_layout(medium, state.deviation) == "window"
    warm, _ = chi_map(medium, intensity, state, **solve)
    handed, _ = chi_map(medium, intensity, whole, **solve)
    for solved in (chi, warm, handed):
        assert chi_error(solved, reference, medium.chi_zero) <= WINDOW_ERROR


@pytest.mark.parametrize("method", METHODS)
def test_two_beams_match_the_whole_cell(method):
    """Both lines, cold and from "jax"'s state."""
    medium, x = _two_beam_medium(), _axis(WINDOW)
    fluid = _beam("gaussian", x, x)
    defect = gaussian(np.hypot(x[:, None] - SHIFT, x[None, :]), POWER / 50, WAIST / 2)
    reference, whole = chi_maps(
        medium, fluid, defect, tolerance=REFERENCE_TOLERANCE, method="jax"
    )
    solve = {"tolerance": SOLVE_TOLERANCE, "method": method}
    chi, state = chi_maps(medium, fluid, defect, **solve)
    assert _state_layout(medium, state.deviation) == "window"
    warm, _ = chi_maps(medium, fluid, defect, whole, **solve)
    for solved in (chi, warm):
        errors = contrast_error(solved, reference, medium.chi_zero)
        assert max(errors.values()) <= WINDOW_ERROR, errors


@pytest.mark.parametrize("method", METHODS)
def test_state_is_the_whole_cells_on_the_window(method, monkeypatch):
    """box_deviation of the window's state is "jax"'s delta there, 0 beyond; "jax" starts from it."""
    medium, _ = plane_medium(WINDOW)
    intensity = _beam("structured", medium.grid.x, medium.grid.y)
    reference, whole = chi_map(
        medium, intensity, tolerance=REFERENCE_TOLERANCE, method="jax"
    )
    with monkeypatch.context() as patch:  # the window alone at any tolerance
        patch.setattr(nonlocal_chi, "_window", always_reduced)
        patch.setattr(nonlocal_chi, "_solve_tolerance", _whole_tolerance)
        _, state = chi_map(medium, intensity, tolerance=STATE_TOLERANCE, method=method)
    box, expected = box_deviation(medium, state.deviation), np.asarray(whole.deviation)
    inside = np.zeros(medium.grid.box_shape, dtype=bool)
    inside[_reduced(medium).domain] = True
    error = np.abs(box - expected)[..., inside].max() / np.abs(expected).max()
    assert error <= WINDOW_ERROR
    assert not np.any(box[..., ~inside])
    back, _ = chi_map(
        medium, intensity, state, tolerance=REFERENCE_TOLERANCE, method="jax"
    )
    assert chi_error(back, reference, medium.chi_zero) <= SOLVE_TOLERANCE


@pytest.mark.parametrize("method", METHODS)
def test_weak_beam_follows_ballistic_green_function(method):
    """Delta = G * [I S1 p_th] at first order in I, as test_nonlocal_chi's, which solves a radial cell.

    At gamma_c = R_SE, gamma_c + S0 is 0 on the deviations: only free flights are left.
    """
    table = build_pumping_table(
        TEMPERATURE, -2.5e9, basis=HYPERFINE, intensity_min=1.0, intensity_max=10.0,
        points_per_decade=1, n_velocity=5,
    )  # fmt: skip
    transport = default_transport(
        table, velocity_changing_cross_section=SPIN_EXCHANGE_CROSS_SECTION
    )
    # odd: one pixel is on the axis
    x = _axis(GREEN_WINDOW + 1, GREEN_WIDTH)
    medium = nonlocal_medium(plane_grid(x, x, CELL_RADIUS), table, transport)
    profile = WEAK_PEAK * np.exp(-2 * (x[:, None] ** 2 + x**2) / SOURCE_WAIST**2)
    _, state = chi_map(medium, profile, tolerance=SOLVE_TOLERANCE, method=method)
    assert _state_layout(medium, state.deviation) == "window"
    centre = GREEN_WINDOW // 2
    rows = centre + np.array([0, 4, 16])  # 0, 0.5 and 2 mm from the axis
    offset_x, offset_y = medium.grid.offset
    delta = box_deviation(medium, state.deviation)[
        ..., offset_x + rows, offset_y + centre
    ]
    slope = (
        (table.generator[1] - table.generator[0]) @ table.thermal / table.intensities[1]
    )
    spread = [_ballistic_gaussian(x[i], transport.speed, transport.rate) for i in rows]
    expected = WEAK_PEAK * slope[:, :, None] * np.array(spread)
    np.testing.assert_allclose(
        delta, expected, rtol=0, atol=GREEN_ERROR * np.abs(expected).max()
    )


@pytest.mark.parametrize(
    "case",
    [
        "radial",
        "no wall",
        "across the wall",
        "near the wall",
        "coarse",
        "rest",
        "v_z",
        "trapped",
    ],
)
def test_other_slabs_solve_the_whole_cell(case):
    table = slab_table()
    transport = default_transport(table)
    x = _axis(WINDOW)
    grid = plane_grid(x, x, CELL_RADIUS)
    match case:
        case "radial":
            grid = radial_grid(256, 25e-3)
        case "no wall":
            grid = plane_grid(x, x, math.inf)
            transport = dataclasses.replace(transport, cell_radius=math.inf)
        case "across the wall":
            x = _axis(WINDOW, centre=CELL_RADIUS / 2)
            grid = plane_grid(x, x, CELL_RADIUS)
        case "near the wall":  # its corner 0.1 mm inside
            x = _axis(
                WINDOW, math.sqrt(2) * (CELL_RADIUS - 1e-4) * WINDOW / (WINDOW + 5)
            )
            grid = plane_grid(x, x, CELL_RADIUS)
        case "coarse":  # its wall core's estimate is above the tolerance's share
            x = _axis(SMALL_WINDOW)
            grid = plane_grid(x, x, CELL_RADIUS)
        case "rest":
            transport = dataclasses.replace(transport, speed=0.0)
        case "v_z":
            transport = dataclasses.replace(transport, axial_redistribution=True)
    medium = nonlocal_medium(grid, table, transport)
    if case == "trapped":  # only its presence is read
        medium = dataclasses.replace(medium, trapping=object())
    assert _window(medium, "native", SOLVE_TOLERANCE) is None


@pytest.mark.parametrize("method", METHODS)
def test_a_coarse_window_is_solved_with_its_cell(method):
    """32 pixels: reducible, but beyond the estimate's share, so the state is the whole cell's."""
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    chi, state = chi_map(medium, intensity, method=method)
    assert _reduced(medium).error > WINDOW_SHARE * SOLVE_TOLERANCE
    assert _state_layout(medium, state.deviation) == "packed"
    reference, _ = chi_map(
        medium, intensity, tolerance=REFERENCE_TOLERANCE, method="jax"
    )
    assert chi_error(chi, reference, medium.chi_zero) <= SOLVE_TOLERANCE


@pytest.mark.parametrize("method", METHODS)
def test_tolerance_and_method_choose_the_slab(method):
    """Under the reduction's error, under WINDOW_TOLERANCE and by "jax", the whole cell is solved, from a window state too."""
    medium, radius = plane_medium(WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    assert _window(medium, method, 0.99 * WINDOW_TOLERANCE) is None
    assert "window" not in medium.slabs  # nothing formed for it
    reduced = _window(medium, method, SOLVE_TOLERANCE)
    assert reduced is not None
    assert _window(medium, method, 0.99 * reduced.error / WINDOW_SHARE) is None
    assert _window(medium, "jax", SOLVE_TOLERANCE) is None
    _, state = chi_map(medium, intensity, method=method)
    chi, tight = chi_map(
        medium, intensity, state, tolerance=REFERENCE_TOLERANCE, method=method
    )
    assert _state_layout(medium, tight.deviation) == "packed"
    cold, _ = chi_map(medium, intensity, tolerance=REFERENCE_TOLERANCE, method=method)
    assert chi_error(chi, cold, medium.chi_zero) <= SOLVE_TOLERANCE


@pytest.mark.parametrize(
    "method",
    [
        "native",
        "jax",
        pytest.param("metal", marks=needs_metal),
        pytest.param("cuda", marks=needs_cuda),
    ],
)
def test_every_method_and_the_window_take_each_others_states(method):
    """A march handed over at each slab, so its history mixes the forms, ends on the cold chi."""
    medium, radius = plane_medium(WINDOW)
    beams = [gaussian(radius, POWER * 0.99**k, WAIST) for k in range(4)]
    reference, _ = chi_map(
        medium, beams[-1], tolerance=REFERENCE_TOLERANCE, method="jax"
    )
    for methods in (("native", method) * 2, (method, "native") * 2):
        state = None
        for beam, solver in zip(beams, methods, strict=True):
            chi, state = chi_map(medium, beam, state, method=solver)
        assert chi_error(chi, reference, medium.chi_zero) <= WINDOW_ERROR


def test_state_starts_a_different_beam_after_dark_slabs():
    """The window is the grid's, not the beam's: any state starts any intensity, a dark one's too."""
    medium, _ = plane_medium(WINDOW)
    x, y = medium.grid.x, medium.grid.y
    last = _beam("structured", x, y)
    reference, _ = chi_map(medium, last, tolerance=REFERENCE_TOLERANCE, method="jax")
    _, bright = chi_map(medium, _beam("gaussian", x, y), method="native")
    chi, dark = chi_map(medium, np.zeros_like(last), bright, method="native")
    np.testing.assert_allclose(chi, medium.chi_zero, rtol=1e-12)
    assert not np.any(dark.deviation)
    for state in (bright, dark):  # the dark slab skipped, or solved
        chi, _ = chi_map(medium, last, state, method="native")
        assert chi_error(chi, reference, medium.chi_zero) <= WINDOW_ERROR


def test_restart_keeps_the_window_deviation():
    medium, radius = plane_medium(WINDOW)
    beam, state = gaussian(radius, POWER, WAIST), None
    for _ in range(3):
        _, state = chi_map(medium, beam, state, method="native")
    restarted = state.restart()
    assert restarted.deviation is state.deviation and restarted.history == ()
    _, after = chi_map(medium, beam, restarted, method="native")
    assert len(after.history) == 1 and after.history[0] is state.deviation
    assert SlabState(deviation=None, residual=0.0).history == ()


@pytest.mark.parametrize(
    "sizes, build",
    [("WINDOW_SIZES", _one_beam_medium), ("TWO_BEAM_WINDOW_SIZES", _two_beam_medium)],
)
def test_size_chooses_the_slab(sizes, build, monkeypatch):
    """The window alone is solved from both sizes of the whole cell on, up to the loosest tolerance.

    Those sizes and that tolerance are the ones for its number of beams.
    """
    medium = build()
    shape = _packed_shape(medium)
    unknowns, pixels = math.prod(shape), shape[-1]
    for least, on_window in (
        ((unknowns + 1, pixels, SOLVE_TOLERANCE), False),
        ((unknowns, pixels + 1, SOLVE_TOLERANCE), False),
        ((unknowns, pixels, 0.99 * SOLVE_TOLERANCE), False),
        ((unknowns, pixels, SOLVE_TOLERANCE), True),
    ):
        monkeypatch.setattr(slab_module, sizes, {"native": least})
        reduced = _window(medium, "native", SOLVE_TOLERANCE)
        assert (reduced is not None) == on_window


def test_native_two_beams_take_the_window_up_to_the_default_tolerance():
    """At SOLVE_TOLERANCE and not above, where a "native" march of two beams is slower on it."""
    assert NATIVE_TWO_BEAMS == (0, 50_000, SOLVE_TOLERANCE)


def _axes(case):
    """The window's axes of an ERROR_CASES entry."""
    widths, centre, pixels = case[2:5]
    return tuple(_axis(n, w, c) for n, w, c in zip(pixels, widths, centre, strict=True))


@pytest.mark.parametrize("case", ERROR_CASES.values(), ids=ERROR_CASES.keys())
def test_estimate_covers_the_measured_error(case, monkeypatch):
    """WindowSlab.error against chi of the window minus chi of the whole cell, both solved far below it.

    Light all over the window, then a narrow weak beam at its corner, where the core's error peaks.
    """
    temperature, cross_section = case[:2]
    table = build_pumping_table(temperature, -2.5e9)
    transport = default_transport(table, velocity_changing_cross_section=cross_section)
    x, y = _axes(case)
    medium = nonlocal_medium(plane_grid(x, y, CELL_RADIUS), table, transport)
    waist = min(np.ptp(x), np.ptp(y)) / 6
    corner = np.hypot(x[:, None] - x[-1], y - y[-1])
    beams = (
        np.full((x.size, y.size), 2 * POWER / (math.pi * WAIST**2)),
        gaussian(corner, WEAK_POWER, waist),
    )
    solve = {"tolerance": ERROR_TOLERANCE, "method": "native"}
    errors = []
    for beam in beams:
        with monkeypatch.context() as patch:
            patch.setattr(nonlocal_chi, "_window", always_reduced)
            chi, _ = chi_map(medium, beam, **solve)
            patch.setattr(nonlocal_chi, "_window", never_reduced)
            whole, _ = chi_map(medium, beam, **solve)
        errors.append(chi_error(chi, whole, medium.chi_zero))
    assert max(errors) <= max(_reduced(medium).error, WINDOW_TOLERANCE / 4)
    assert max(errors) <= case[-1]  # a wrong core raises the estimate too


@pytest.mark.parametrize("box", [(16, 15), (9, 12)])
def test_even_transform_is_the_fft(box):
    """A quadrant, all of it or zero past its first pixels, to its spectrum's and back, against rfft2."""
    distance = [np.minimum(np.arange(n), n - np.arange(n)) for n in box]
    quadrant = np.random.default_rng(0).normal(size=window._half(box))
    held, keep = (4, 3), (3, 5)
    corner = tuple(map(slice, keep))
    for part in (quadrant, quadrant[: held[0], : held[1]]):
        padded = np.zeros_like(quadrant)
        padded[: part.shape[0], : part.shape[1]] = part
        field = padded[np.ix_(*distance)]
        spectrum = np.fft.rfft2(field)
        found = window._even_transform(part, box, keep, 1)
        np.testing.assert_allclose(found, spectrum[corner], atol=1e-12)
        back = window._even_transform(spectrum.real, box, keep, 1) / math.prod(box)
        np.testing.assert_allclose(back, field[corner], atol=1e-12)


@pytest.mark.parametrize(
    "half_lit, corner, folds",
    [
        ([], (2, 2), (2, 2)),
        ((0, 0), (2, 2), (1, 1)),  # a pixel at one corner of the cell
        (0, (2, 2), (1, 2)),  # a row on one side of it
        ([], (1, 2), (1, 2)),  # the window off its centre along x
    ],
)
def test_folds_need_mirror_symmetry(half_lit, corner, folds):
    """An axis is folded where the cell's share and the window's place in it are both symmetric along it."""
    share = np.ones((7, 7))
    share[half_lit] = 0.5
    assert window._folds(share, corner, (3, 3)) == folds


def _recorded_folds(seen, folds, *args):
    """window._folds, its result appended to seen."""
    seen.append(folds(*args))
    return seen[-1]


def _no_folds(share, corner, shape):
    """window._folds of a window that is not centred."""
    return (1, 1)


@pytest.mark.parametrize("pixels_off, folds", [((0, 0), (2, 2)), ((0, 5), (2, 1))])
def test_a_folded_core_is_the_unfolded_one(pixels_off, folds, monkeypatch):
    """Along each axis where a pixel is the cell's centre, one solve for both parities changes nothing."""
    table = slab_table()
    x, y = (
        _axis(SMALL_WINDOW, centre=(off - 0.5) * WIDTH / SMALL_WINDOW)
        for off in pixels_off
    )
    medium = nonlocal_medium(
        plane_grid(x, y, CELL_RADIUS), table, default_transport(table)
    )
    monkeypatch.setattr(window, "CORE_RTOL", FOLDED_RTOL)
    cores, seen = [], []
    for rule in (functools.partial(_recorded_folds, seen, window._folds), _no_folds):
        monkeypatch.setattr(window, "_folds", rule)
        cores.append(_reduced(medium).with_wall(math.inf, 1).wall.core)
    assert set(seen) == {folds}
    folded, whole = cores
    assert np.max(np.abs(folded - whole)) <= FOLDED_ERROR * np.max(np.abs(whole))


def test_an_unconverged_wall_core_falls_back_to_the_cell(monkeypatch):
    """Its solves cut to two steps: one warning, then the whole cell without another try."""
    monkeypatch.setattr(window, "CORE_ITERATIONS", 2)
    medium, radius = plane_medium(SMALL_WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    with pytest.warns(RuntimeWarning, match="wall core not converged"):
        _, state = chi_map(medium, intensity, method="native")
    assert _state_layout(medium, state.deviation) == "packed"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, again = chi_map(medium, intensity, state, method="native")
    assert _state_layout(medium, again.deviation) == "packed"


def _counted_core(formed, core, *args):
    """window._wall_core, its grid and thread count appended to formed."""
    formed.append(args[-2:])
    return core(*args)


def test_a_refused_window_forms_the_rough_core_once(monkeypatch):
    """Above the share by its missing modes alone, the fine core is never formed; n_threads are the call's."""
    formed = []
    counted = functools.partial(_counted_core, formed, window._wall_core)
    monkeypatch.setattr(window, "_wall_core", counted)
    refused, _ = plane_medium(WINDOW)
    tail = _reduced(refused).with_wall(0.0, 1).error
    assert 0 < tail < math.inf
    formed.clear()
    monkeypatch.setattr(slab_module, "WINDOW_TOLERANCE", 0.0)
    for _ in range(2):
        assert _window(refused, "native", 0.9 * tail / WINDOW_SHARE, 1) is None
    assert formed == [(window.COARSE_PIXELS[0], 1)]
    formed.clear()
    accepted, radius = plane_medium(WINDOW)
    chi_map(accepted, gaussian(radius, POWER, WAIST), method="native", n_threads=2)
    assert formed == [(pixels, 2) for pixels in window.COARSE_PIXELS]


@pytest.mark.parametrize("method", METHODS)
def test_residual_is_the_windows(method):
    """The solved deviation meets its tolerance in the window's system applied in NumPy (window_residuals)."""
    medium, _ = plane_medium(WINDOW)
    intensity = _beam("structured", medium.grid.x, medium.grid.y)
    _, state = chi_map(medium, intensity, method=method)
    assert _state_layout(medium, state.deviation) == "window"
    true = window_residuals(medium, intensity, np.asarray(state.deviation)).max()
    assert 0 < true <= WINDOW_SHARE * SOLVE_TOLERANCE


def test_a_window_slab_is_bitwise_at_any_thread_count():
    """The wall part's tasks and the column bands write the same bits on one thread as on several."""
    medium, radius = plane_medium(WINDOW)
    intensity = gaussian(radius, POWER, WAIST)
    reference, state = chi_map(medium, intensity, method="native", n_threads=1)
    assert _state_layout(medium, state.deviation) == "window"
    chi, other = chi_map(medium, intensity, method="native", n_threads=THREADS)
    np.testing.assert_array_equal(np.asarray(chi), np.asarray(reference))
    np.testing.assert_array_equal(
        np.asarray(other.deviation), np.asarray(state.deviation)
    )


def _recorded_share(shares, solve_tolerance, reduced, tolerance, share):
    """slab_module._solve_tolerance, its share appended to shares."""
    shares.append(share)
    return solve_tolerance(reduced, tolerance, share)


@pytest.mark.parametrize(
    "build, solve, beams, share",
    [
        (_one_beam_medium, chi_map, 1, WINDOW_SHARE),
        (_two_beam_medium, chi_maps, 2, TWO_BEAM_WINDOW_SHARE),
    ],
)
def test_each_number_of_beams_has_its_share(build, solve, beams, share, monkeypatch):
    """The residual a window is solved to, over the tolerance: smaller with two beams."""
    shares = []
    recorded = functools.partial(_recorded_share, shares, slab_module._solve_tolerance)
    monkeypatch.setattr(nonlocal_chi, "_solve_tolerance", recorded)
    medium, x = build(), _axis(WINDOW)
    _, state = solve(medium, *[_beam("gaussian", x, x)] * beams, method="native")
    assert _state_layout(medium, state.deviation) == "window"
    assert shares == [share]


def _create(method, reduction, reduced, table):
    keywords = reduced.slab(table.generator) | {"reduction": reduction}
    return SLAB_LIBRARIES[method].slab_create(nodes=table.intensities, **keywords)


@pytest.mark.parametrize("method", METHODS)
def test_library_rejects_a_bad_reduction(method):
    medium, _ = plane_medium(WINDOW)
    table, reduced = medium.table, _window(medium, method, SOLVE_TOLERANCE)
    good = reduced.slab(table.generator)["reduction"]
    with pytest.raises(ValueError):
        _create(method, good._replace(core=good.core[:, :-1]), reduced, table)
    longer = np.vstack([good.wall_y, good.wall_y[-1:]])  # the same rfft length
    with pytest.raises(ValueError, match="need the reduction's arrays"):
        _create(method, good._replace(wall_y=longer), reduced, table)
    level = good.level.copy()
    level[0] = len(good.multipliers)
    with pytest.raises(RuntimeError, match="AK_E_SHAPE"):
        _create(method, good._replace(level=level), reduced, table)
    slab = _slab(medium, method, reduced)
    generator = reduced.slab(table.generator)["generator"]
    with pytest.raises(RuntimeError, match="AK_E_SHAPE"):
        SLAB_LIBRARIES[method].slab_set_tables(
            slab, generator, np.arange(len(generator))
        )
