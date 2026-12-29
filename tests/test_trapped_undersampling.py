"""chi of a trapped plane slab read out on a window finer than the solved one, for one beam (chi_map) and two (chi_maps).

The closure of a plane slab is tested in test_nonlocal_chi and test_two_beam_closure, the fine
readout of a bare one in test_slab_fine and test_two_beam_undersampling.
"""

import dataclasses
import functools
from unittest import mock

import numpy as np
import pytest
from alkalichi import closures, cuda, native, pumping
from alkalichi.ballistic import plane_grid
from alkalichi.constants import CELL_RADIUS
from alkalichi.nonlocal_chi import (
    SOLVE_TOLERANCE,
    chi_map,
    chi_maps,
    default_transport,
    fine_mask,
    nonlocal_medium,
    two_beam_medium,
)
from alkalichi.pumping import (
    TWO_BEAM_LINES,
    build_trapped_table,
    build_two_beam_trapped_table,
)
from alkalichi.slab import Transport
from conftest import (
    CHI_SLACK,
    OWNER_TEMPERATURE,
    OWNER_WAIST,
    gaussian,
    needs_cuda,
    needs_metal,
    needs_native,
)

DETUNING = -2.5e9  # Hz; the one-beam working point
DETUNINGS = (-3.6423e9, 2.5036e9)  # Hz; D2 fluid, D1 defect: the two-beam working point
FLUID = (5.0, OWNER_WAIST)  # W, m
DEFECT = (0.14, 1e-3)  # W, m
DEFECT_OFFSET = 1.5e-3  # m; x of the defect's axis, so that a swapped axis cannot pass
POINTS_PER_DECADE = 4  # intensity nodes per decade of the tests' tables; at 2 the two-beam closure of an off-axis defect does not converge
VELOCITIES = 3  # Doppler classes of the tests' tables
LOCAL_RATE = 1e4  # s^-1; Gamma_loc of the tests' tables, any positive value
PHOTON_NODES = 8  # annuli of the rates
SOLVED = (
    48,
    40,
)  # solved pixels along x and y; unequal, so that a swapped axis cannot pass
CELL_SIDE = 2.1 * CELL_RADIUS  # m; a window that holds the cell
CUT = (
    -4e-3,
    1e-3,
    12e-3,
)  # m; first x, first y and side of a window that cuts the wall
FACTORS = (2, 4)  # undersampling of the tests
BEAMS = (1, 2)
GPUS = [
    pytest.param("metal", marks=needs_metal),
    pytest.param("cuda", marks=needs_cuda),
]
LIBRARIES = [pytest.param("native", marks=needs_native), *GPUS]
UNIFORM_LIGHT = (3e5, 5e4)  # W/m^2; I_f and I_d of the uniform-beam test
AXIS_RATE = 1e6  # s^-1; every R_F of that test on the axis of the cell
RATE_RISE = 9.0  # of AXIS_RATE, from the axis to the wall, as the radius squared
RADIUS_ERROR = 1e-2  # chi there against every pixel solved, of its light-induced change: 3.9e-3 measured (deviation between the solved pixels), 4.4e-2 at the radius of the solved pixel below
STRIPE_ERROR = 0.03  # rates of the stripes against the smooth light's, of the largest: 1.0e-2 measured, 1 with means of the solved pixels alone
ZERO_RATE_ERROR = {
    1: CHI_SLACK * SOLVE_TOLERANCE,
    2: 3e-4,
}  # chi at zero rates against the bare medium's, of its light-induced change, by beams: two solves (5.2e-6 measured); with two, 3 corners of the pixel's intensity cell instead of 4 (9.3e-5 measured)
TRAPPING_EFFECT = 1.0  # the same at the closed rates, at least: 1.33 to 2.88 measured
READOUT_ERROR = {
    "native": 1e-12,
    "jax": 1e-12,
    "metal": 1e-6,
    "cuda": 1e-6,
}  # of one deviation and one table: rounding (3.3e-14 measured), or the gate of the float32 readouts (test_slab_fine.METAL_READOUT_ERROR; 6.9e-7 measured)
LIGHT_EFFECT = (
    0.1  # |chi / chi_dark - 1| of the uniform beams, at least: 0.137 to 0.606 measured
)
LOCAL = Transport(0.0, 1e5, CELL_RADIUS)  # no transport: each pixel its own atoms


@functools.cache
def _trapped(beams):
    """A coarse trapped table of one beam or two at the working point."""
    options = {
        "points_per_decade": POINTS_PER_DECADE,
        "n_velocity": VELOCITIES,
        "local_rate": LOCAL_RATE,
    }
    return (
        build_two_beam_trapped_table(OWNER_TEMPERATURE, *DETUNINGS, **options)
        if beams == 2
        else build_trapped_table(OWNER_TEMPERATURE, DETUNING, **options)
    )


def _axes(window, factor):
    """X and y of the window's fine pixels, whose every factor-th are the SOLVED ones."""
    first_x, first_y, side = (
        (-CELL_SIDE / 2, -CELL_SIDE / 2, CELL_SIDE) if window == "cell" else CUT
    )
    return tuple(
        first + np.arange(n * factor) * side / (n * factor)
        for first, n in zip((first_x, first_y), SOLVED, strict=True)
    )


def _medium(beams, axes, transport=None):
    trapped = _trapped(beams)
    build = two_beam_medium if beams == 2 else nonlocal_medium
    return build(
        plane_grid(*axes, CELL_RADIUS),
        trapped.table,
        transport or default_transport(trapped.table, CELL_RADIUS),
        trapping=trapped,
        photon_nodes=PHOTON_NODES,
    )


def _light(beams, axes):
    """The working point's beams on the axes, W/m^2, the defect off the axis of the cell."""
    x, y = axes
    fluid = gaussian(np.hypot(x[:, None], y[None]), *FLUID)
    defect = gaussian(np.hypot(x[:, None] - DEFECT_OFFSET, y[None]), *DEFECT)
    return [np.asarray(field) for field in (fluid, defect)][:beams]


def _solve(medium, light, **options):
    """(chi (lines, *window), state) of chi_map or chi_maps."""
    if len(light) == 2:
        chi, state = chi_maps(medium, *light, **options)
        return np.stack([np.asarray(chi[line]) for line in TWO_BEAM_LINES]), state
    chi, state = chi_map(medium, *light, **options)
    return np.asarray(chi)[None], state


def _dark(medium):
    """Chi without light, (lines, 1, 1)."""
    zero = medium.chi_zero
    lines = (
        [zero[line] for line in TWO_BEAM_LINES] if isinstance(zero, dict) else [zero]
    )
    return np.array(lines)[:, None, None]


def _error(chi, reference, medium):
    """The worst line's max |chi - reference| / max |reference - chi_dark|."""
    contrast = np.abs(reference - _dark(medium)).max((1, 2))
    return (np.abs(chi - reference).max((1, 2)) / contrast).max()


def _readings_at(rate, readings, closure, rates, start):
    """closures._slab_readings at the given rate, a number or one per annulus, on every ground F."""
    return readings(closure, np.broadcast_to(rate, rates.shape).copy(), start)


def _given_rate(rate):
    """The plane slabs of the block at the given rate (_readings_at), whatever the closure finds."""
    readings = functools.partial(_readings_at, rate, closures._slab_readings)
    return mock.patch.object(closures, "_slab_readings", readings)


@pytest.fixture
def native_closure(monkeypatch):
    """The radial closure is native's: jax takes minutes over it, and it is not what these tests read."""
    if native.available():
        monkeypatch.setattr(
            closures,
            "_closed_state",
            functools.partial(_closed_native, closures._closed_state),
        )


def _closed_native(closed, radial, means, start, tolerance, _method, n_threads):
    return closed(radial, means, start, tolerance, "native", n_threads)


@pytest.mark.parametrize("method", LIBRARIES)
@pytest.mark.parametrize("window", ("cell", "cut"))
@pytest.mark.parametrize("beams", BEAMS)
def test_zero_rates_are_the_bare_fine_readout(beams, window, method):
    """No trapped light: chi of the bare medium's fine readout; at the closed rates it is another."""
    axes = _axes(window, 2)
    medium, light = _medium(beams, axes), _light(beams, axes)
    options = {"method": method, "undersampling": 2}
    bare, _ = _solve(dataclasses.replace(medium, trapping=None), light, **options)
    with _given_rate(0.0):
        dark, _ = _solve(medium, light, **options)
    closed, _ = _solve(medium, light, **options)
    assert _error(dark, bare, medium) <= ZERO_RATE_ERROR[beams]
    assert _error(closed, bare, medium) >= TRAPPING_EFFECT


@pytest.mark.parametrize("method", LIBRARIES)
@pytest.mark.parametrize("window", ("cell", "cut"))
@pytest.mark.parametrize("factor", FACTORS)
@pytest.mark.parametrize("beams", BEAMS)
def test_a_fine_pixel_on_a_solved_one_reads_its_chi(beams, factor, window, method):
    """Same means, same slab, same table entry: every f-th fine pixel has chi of undersampling 1."""
    axes = _axes(window, factor)
    light = _light(beams, axes)
    solved = [field[::factor, ::factor] for field in light]
    chi, state = _solve(
        _medium(beams, axes), light, method=method, undersampling=factor
    )
    medium = _medium(beams, [axis[::factor] for axis in axes])
    want, solved_state = _solve(medium, solved, method=method)
    error = _error(chi[:, ::factor, ::factor], want, medium)
    assert error <= READOUT_ERROR[method]
    np.testing.assert_array_equal(state.trapping.rates, solved_state.trapping.rates)
    np.testing.assert_array_equal(state.deviation, solved_state.deviation)


@pytest.mark.parametrize("method", [*LIBRARIES, "jax"])
@pytest.mark.parametrize("beams", BEAMS)
def test_a_fine_pixel_reads_the_rates_of_its_own_radius(native_closure, beams, method):
    """Uniform light, atoms at rest, rates that vary along the annuli: the chi of every pixel solved.

    The rates rise as the radius squared, so that a pixel at another's radius reads another chi.
    """
    axes = _axes("cell", 2)
    medium = _medium(beams, axes, LOCAL)
    light = [np.full([a.size for a in axes], value) for value in UNIFORM_LIGHT[:beams]]
    trapping = medium.trapping if beams == 1 else medium.trapping.lines["D2"]
    rise = RATE_RISE * (np.asarray(trapping.radius) / CELL_RADIUS) ** 2
    with _given_rate(AXIS_RATE * (1 + rise)):
        chi, _ = _solve(medium, light, method=method, undersampling=2)
        want, _ = _solve(medium, light, method=method, undersampling=1)
    inside = fine_mask(medium, (1, 1))
    values = want[:, inside]
    assert _error(chi[:, inside][:, None], values[:, None], medium) <= RADIUS_ERROR
    assert np.all(np.abs(values / _dark(medium)[:, 0] - 1).max(1) >= LIGHT_EFFECT)


@needs_native
@pytest.mark.parametrize("beams", BEAMS)
def test_light_the_solved_pixels_miss_closes_the_rates_of_its_mean(beams):
    """Stripes dark on every solved pixel, "averaged": the rates of the smooth light."""
    axes = _axes("cell", 2)
    medium = _medium(beams, axes)
    smooth = [field / 2 for field in _light(beams, axes)]  # stripes within the table
    stripes = 2.0 * (np.arange(axes[0].size) % 2)[:, None]
    options = {"method": "native", "undersampling": 2, "restriction": "averaged"}
    _, want = _solve(medium, smooth, **options)
    _, state = _solve(medium, [field * stripes for field in smooth], **options)
    rates, expected = state.trapping.rates, want.trapping.rates
    assert np.abs(rates - expected).max() <= STRIPE_ERROR * np.abs(expected).max()


@pytest.mark.parametrize("method", LIBRARIES)
@pytest.mark.parametrize("restriction", ("sampled", "averaged"))
@pytest.mark.parametrize("window", ("cell", "cut"))
@pytest.mark.parametrize("beams", BEAMS)
def test_library_matches_the_jax_reference(
    native_closure, beams, window, restriction, method
):
    """The fine maps on a medium of the solved window, across the wall too."""
    axes = _axes(window, 2)
    medium, light = _medium(beams, [axis[::2] for axis in axes]), _light(beams, axes)
    options = {"restriction": restriction}
    want, _ = _solve(medium, light, method="jax", **options)
    chi, _ = _solve(medium, light, method=method, **options)
    assert _error(chi, want, medium) <= CHI_SLACK * SOLVE_TOLERANCE


@needs_native
@pytest.mark.parametrize("beams", BEAMS)
def test_the_state_is_the_solved_window_s_and_starts_the_next_slab(beams):
    axes = _axes("cut", 2)
    medium, light = _medium(beams, axes), _light(beams, axes)
    options = {"method": "native", "undersampling": 2}
    _, cold = _solve(medium, light, **options)
    dimmer = [0.99 * field for field in light]
    chi, warm = _solve(medium, dimmer, initial=cold, **options)
    want, again = _solve(medium, dimmer, **options)
    assert warm.trapping.evaluations < again.trapping.evaluations
    assert _error(chi, want, medium) <= CHI_SLACK * SOLVE_TOLERANCE


@needs_cuda
@pytest.mark.parametrize("beams", BEAMS)
def test_device_light_gives_the_host_chi_on_the_device(beams):
    axes = _axes("cut", 2)
    medium, light = _medium(beams, axes), _light(beams, axes)
    device = [cuda.DeviceArray.from_host(field) for field in light]
    options = {"method": "cuda", "undersampling": 2}
    solve = chi_maps if beams == 2 else chi_map
    chi, _ = solve(medium, *device, **options)
    found = [chi[line] for line in TWO_BEAM_LINES] if beams == 2 else [chi]
    assert all(isinstance(each, cuda.DeviceArray) for each in found)
    want, _ = _solve(medium, light, **options)
    np.testing.assert_array_equal(np.stack([np.asarray(each) for each in found]), want)


@needs_native
@pytest.mark.parametrize("axes", (2, 3))
def test_used_nodes_are_those_of_numpy(axes):
    """Cells, simplices, weights: places on the nodes, between them, past the ends and tied."""
    nodes = [np.concatenate([[0.0], np.geomspace(1.0, 10.0 * n, n)]) for n in (7, 5, 9)]
    nodes = nodes[:axes]
    draw = np.random.default_rng(0)
    pixels = [
        [draw.uniform(0.0, 1.2 * node[-1], shape) for node in nodes]
        for shape in ((23, 17), (40, 31))
    ]
    for places in pixels:
        for place, node in zip(places, nodes, strict=True):
            place.flat[: node.size] = node
            place.flat[-3:] = node[1] * 0.5  # equal shares on every axis
    for sets in (pixels, [[place[:2, :1] for place in pixels[0]]]):
        used, listed = native.used_nodes(nodes, sets)
        want, want_listed = pumping._used_nodes(nodes, sets)
        np.testing.assert_array_equal(used, want)
        assert len(listed) == len(want_listed) == (len(sets) if axes == 3 else 0)
        for got, each in zip(listed, want_listed, strict=True):
            np.testing.assert_array_equal(got[: native.CORNERS], each[: native.CORNERS])
            np.testing.assert_allclose(
                got[native.CORNERS :], each[native.CORNERS :], rtol=0, atol=8e-16
            )


@needs_native
def test_used_nodes_refuses_places_of_other_shapes():
    nodes = [np.array([0.0, 1.0, 2.0])] * 2
    with pytest.raises(ValueError, match="one shape"):
        native.used_nodes(nodes, [[np.zeros((2, 3)), np.zeros((3, 2))]])
    with pytest.raises(ValueError, match="need 2 arrays"):
        native.used_nodes(nodes, [[np.zeros(3)]])
