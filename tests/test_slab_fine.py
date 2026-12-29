"""chi_map on an intensity finer than the window: the coarse solve and the fine readout."""

import functools
import math
import re
from unittest.mock import Mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import (
    cuda,
    metal,
    native,
    nonlocal_chi,
    slab as slab_module,
)
from alkalichi.ballistic import plane_grid, radial_grid
from alkalichi.fine_grid import FINE_STENCIL, _fine_deviation, _fine_runs, _fine_stencil
from alkalichi.nonlocal_chi import (
    CELL_RADIUS,
    SOLVE_TOLERANCE,
    _fine_tables,
    chi_map,
    default_transport,
    fine_mask,
    nonlocal_medium,
)
from alkalichi.slab import (
    Transport,
    _chi,
    _slab,
)
from conftest import (
    CHI_SLACK,
    DARK_CHI_RTOL,
    OWNER_POWER as POWER,
    OWNER_WAIST as WAIST,
    OWNER_WINDOW_WIDTH as WIDTH,
    chi_error,
    gaussian,
    library_solve,
    needs_cuda,
    needs_metal,
    needs_native,
    slab_table,
)
from test_slab_metal import BEAMS, FORCING_SCALE, WEAK_POWER, WORST_CLASS, _profile

WINDOW = 16  # window pixels per side of the cheap tests
EDGE_START = 6e-3  # m; first x of the window that crosses the wall (to 6 + 16 x 0.5 mm = 13.5 mm)
EDGE_SPACING = 0.5e-3  # m
EDGE_BEAM = 8e-3  # m; x and y of the beam centre on that window, 1.4 mm inside the wall
COMPONENTS = (
    1.0,
    -0.5,
    0.25,
    -0.75,
    0.5,
)  # deviation of each kept population, a fraction of p_th: chi is blind to delta proportional to p_th
METAL = pytest.param("metal", marks=needs_metal)
CUDA = pytest.param("cuda", marks=needs_cuda)
FINE_METHODS = [pytest.param("native", marks=needs_native), "jax"]
FINE_LIBRARIES = [  # methods with a library fine readout (slab_module.SLAB_LIBRARIES)
    pytest.param("native", marks=needs_native),
    METAL,
    CUDA,
]
CUDA_READOUT_RTOL = 1e-12  # max |chi_cuda - chi_native| / max |chi_native - chi_zero|, same deviation, solver "float64": rounding only (nvcc contracts to FMA, the x86 host build does not), relative to a max |chi - chi_zero| that shrinks with the power; 6.1e-16 to 1.6e-15 measured at 5 W, 5.7e-14 to 1.2e-13 at 0.01 W over these cases (RTX 3050, n_e 115)
# A fine window of more than one band of native/cuda/fine.cu: 128 fine rows of 0.99 MB at n_e 115, 68 per 64 MiB band, so 2 bands (measured)
CUDA_BAND_FACTORS = (8, 64)
FACTORS = ((2, 2), (3, 1), (1, 4))  # (f_x, f_y) of the tests
UNIFORM_RTOL = 1e-12  # chi of a uniform beam against the window's: Lagrange weights sum to 1 to rounding, 1.1e-15 measured
POLYNOMIAL_RTOL = 1e-12  # max |error| / max |exact| of the fine deviation (jax), and of chi - chi_zero (native), of a polynomial the taps reproduce: rounding only. Estimate Lambda^2 gamma_24 = 1.39^2 x 24 x 1.1e-16 = 5e-15 (Lebesgue constant of the 6 nodes on [0, 1), two passes of 12 roundings; Higham 2002, Lemma 3.1); 4.3e-16 (jax) and 4.3e-15 (native) measured (M3 Max)
UNREPRODUCED_ERROR = 1e-9  # least max |error| / max |exact| of the fine deviation of a polynomial one degree above what the taps reproduce; 8.8e-8 (degree 6, 6 taps) and 8.2e-9 (degree 5, 5 taps at the wall) measured
FINE_SOLVE_WINDOW = 128  # fine pixels per side of the comparison with the fine solve
FINE_SOLVE_PIXEL = 100e-6  # m; the beam is 1e-7 of its peak at the window edge
FINE_SOLVE_ERROR = 1e-4  # max |chi - chi_fine_solve| / max |chi_fine_solve - chi_zero| at f = 2, 128^2 x 100 um, tolerance 1e-8; 5.1e-6 measured (M3 Max)
FINE_SOLVE_TOLERANCE = 1e-8  # both solves, so that the error is the coarse grid's
UNIFORM_DEVIATION = -0.05  # deviation of the uniform-deviation test, a fraction of p_th
POLYNOMIAL_SCALE = 0.05  # largest deviation of the polynomial tests, a fraction of p_th: small, so the populations stay positive
THREAD_COUNTS = (1, 2, 3, 4)  # pool sizes whose fine chi must agree bit for bit
QUINTIC = (
    0.4,
    -0.3,
    0.2,
    -0.1,
    0.3,
    -0.2,
)  # coefficients of s^0 .. s^5 of the polynomial deviations, s = (box index - offset) / window
SEXTIC = (
    *QUINTIC,
    0.25,
)  # the negative control: one degree above what 6 taps reproduce
WALL_FACTORS = (2, 3)  # (f_x, f_y) of the tests across the wall
METAL_FACTORS = (
    (1, 1),
    (2, 2),
    (4, 4),
    *FACTORS[1:],
)  # (f_x, f_y) of the Metal readout tests
METAL_READOUT_ERROR = 1e-6  # max |chi_metal - chi_native| / max |chi_native - chi_zero| on one deviation: the gate of the float32 readout; 3.5e-7 worst over these cases (vortex, (3, 1)), 2.9e-7 to 3.8e-7 on the 1024^2 bench map (M3 Max)
BAND_FACTORS = (
    300,
    1,
)  # (f_x, f_y): 4800 fine rows of 16 pixels, over the 4204 one tile holds (native/metal/fine.cpp TILE_BYTES 32 MiB / (95 elements x 21 patch columns x 4 B)): two bands, the second partial
METAL_CASES = [
    *((beam, POWER, "centred") for beam in BEAMS),
    ("gaussian", WEAK_POWER, "centred"),
    ("gaussian", POWER, "edge"),
]  # (beam, power, window) of the Metal readout tests: the profiles, a weak beam (chi ~ chi_zero), the wall
CUDA_CASES = [
    *METAL_CASES,
    ("gaussian", WEAK_POWER, "edge"),
]  # (beam, power, window) of the CUDA readout tests: the Metal ones and the weak beam at the wall
CUDA_READOUT_ERROR = 1e-6  # as CUDA_READOUT_RTOL, solver "mixed" (the float32 readout): METAL_READOUT_ERROR, the gate of the float32 readout; 1.1e-7 to 3.8e-7 measured over these cases (worst vortex, (8, 64); RTX 3050, n_e 115), 2.5e-7 to 2.7e-7 on the bench maps
CORRECTED_READOUT_RTOL = 1e-12  # max |chi_metal - chi_native| / max |chi_native - chi_zero| of the Metal solve's chi against the CPU's float64 readout of its returned deviation: rounding only (the two libraries' contraction flags); 2.9e-16 measured (M3 Max), 1.0e-4 when the corrected class is read before its correction
CUDA_SOLVER_BOUNDS = [
    ("float64", CUDA_READOUT_RTOL),
    ("mixed", CUDA_READOUT_ERROR),
]  # (solver, bound) of the CUDA readout tests


def _fine(axis, factor):
    """Fine axis whose every factor-th point is axis."""
    return axis[0] + np.arange(axis.size * factor) * ((axis[1] - axis[0]) / factor)


def _medium(x, y, cell_radius=CELL_RADIUS):
    table = slab_table()
    transport = default_transport(table)
    if math.isinf(cell_radius):
        transport = Transport(transport.speed, transport.rate, math.inf)
    return nonlocal_medium(plane_grid(x, y, cell_radius), table, transport)


def _centred(window):
    return (np.arange(window) - (window - 1) / 2) * (WIDTH / window)


def _edge():
    return EDGE_START + np.arange(WINDOW) * EDGE_SPACING


def _fine_intensity(x, y, factors, power=POWER, centre=0.0):
    """The Gaussian beam on the fine window, centred at (centre, centre)."""
    fine_x, fine_y = _fine(x, factors[0]) - centre, _fine(y, factors[1]) - centre
    return gaussian(np.hypot(fine_x[:, None], fine_y[None, :]), power, WAIST)


def _fine_chi(
    medium, intensity, factors, deviation, n_threads=native.N_THREADS, method="native",
    **options,
):  # fmt: skip
    """The method's slab_fine_chi of deviation, on the slab it was solved on; options go to it (cuda: solver)."""
    window = slab_module._state_layout(medium, deviation) == "window"
    reduced = slab_module._reduced(medium) if window else None
    return slab_module.SLAB_LIBRARIES[method].slab_fine_chi(
        _slab(medium, method, reduced), intensity, factors, _fine_runs(medium, factors),
        *slab_module._slab_tables(medium, reduced), deviation, n_threads, **options,
    )  # fmt: skip


@pytest.mark.parametrize(
    ("method", "options"),
    [
        pytest.param("native", {}, marks=needs_native),
        pytest.param("cuda", {"solver": "float64"}, marks=needs_cuda),
    ],
)  # the float64 readouts ("metal" and the default "cuda" read out in float32)
def test_factor_one_is_the_window_readout_bit_for_bit(method, options):
    # The window crosses the wall: pixels off the cell take the thermal populations in both.
    x = _edge()
    medium = _medium(x, x)
    intensity = _fine_intensity(x, x, (1, 1), centre=EDGE_BEAM)
    chi, state = chi_map(medium, intensity, method=method)
    np.testing.assert_array_equal(
        _fine_chi(medium, intensity, (1, 1), state.deviation, method=method, **options),
        np.asarray(chi),
    )


def test_fine_mask_is_the_cell_on_the_fine_pixels():
    """True where radius < R at the fine pixels of a window across the wall; (1, 1): the window's."""
    x = _edge()
    medium = _medium(x, x)
    for factors in FACTORS:
        fine_x, fine_y = _fine(x, factors[0]), _fine(x, factors[1])
        expected = np.hypot(fine_x[:, None], fine_y[None, :]) < CELL_RADIUS
        assert expected.any() and not expected.all()
        np.testing.assert_array_equal(fine_mask(medium, factors), expected)
    window = nonlocal_chi.crop(
        np.asarray(medium.mask) != 0, medium.grid.window_shape(), medium.grid.offset
    )
    np.testing.assert_array_equal(fine_mask(medium, (1, 1)), window)


@pytest.mark.parametrize("method", FINE_METHODS)
@pytest.mark.parametrize("factors", FACTORS)
def test_uniform_beam_gives_uniform_chi(method, factors):
    x = _centred(WINDOW)
    medium = _medium(x, x, math.inf)
    level = float(slab_table().intensities[100])
    coarse, _ = chi_map(medium, np.full((WINDOW, WINDOW), level), method=method)
    shape = (factors[0] * WINDOW, factors[1] * WINDOW)
    chi, _ = chi_map(medium, np.full(shape, level), method=method)
    assert np.asarray(chi).shape == shape
    np.testing.assert_allclose(
        np.asarray(chi), np.asarray(coarse)[0, 0], rtol=UNIFORM_RTOL
    )


def _polynomial(s, coefficients):
    return sum(c * s**k for k, c in enumerate(coefficients))


def _polynomial_deviation(medium, factors, coefficients):
    """Box deviation p(s_x) p(s_y) per population and its exact values on the fine window.

    s = (box index - offset) / window along each axis, so s spans [0, 1) over the window.
    """
    table, grid = medium.table, medium.grid
    scale = (
        POLYNOMIAL_SCALE
        * (np.asarray(COMPONENTS) * np.asarray(table.thermal))[None, :, None, None]
    )
    sx, sy = (
        (np.arange(length) - offset) / n
        for length, offset, n in zip(grid.box_shape, grid.offset, grid.window_shape())
    )
    fine_sx, fine_sy = (
        np.arange(n * f) / (f * n) for n, f in zip(grid.window_shape(), factors)
    )
    box, fine = (
        scale
        * (
            _polynomial(a, coefficients)[:, None]
            * _polynomial(b, coefficients)[None, :]
        )
        for a, b in ((sx, sy), (fine_sx, fine_sy))
    )
    return (
        np.broadcast_to(box, (table.n_velocity, *box.shape[1:])),
        np.broadcast_to(fine, (table.n_velocity, *fine.shape[1:])),
    )


def _deviation_error(medium, box, fine, factors, select):
    """Max |_fine_deviation - fine| / max |fine| over the fine pixels select."""
    deviation = np.asarray(
        _fine_deviation(medium, medium.grid, jnp.asarray(box), factors)
    )
    return np.abs(deviation - fine)[..., select].max() / np.abs(fine[..., select]).max()


def _native_error(medium, box, fine, factors, intensity, select):
    """_chi_error of the native fine chi against the readout of fine, over select."""
    table = medium.table
    readout, trace = _fine_tables(table, jnp.asarray(intensity))
    reference = _chi(jnp.asarray(fine), jnp.asarray(table.thermal), readout, trace)
    chi = _fine_chi(medium, intensity, factors, native.pack(medium.mask, box))
    return chi_error(
        np.asarray(chi)[select], np.asarray(reference)[select], medium.chi_zero
    )


def _wrapped_taps_off_mask(medium):
    """Whether the stencil pixels that wrap around the box all lie off the cell mask.

    A box polynomial jumps where the box wraps; taps off the mask never enter, so the fine
    deviation is the polynomial's as long as no wrapped tap is on the mask.
    """
    grid, mask = medium.grid, np.asarray(medium.mask) != 0
    wrapped = []
    for axis, (offset, n, length) in enumerate(
        zip(grid.offset, grid.window_shape(), grid.box_shape, strict=True)
    ):
        index = offset + np.arange(FINE_STENCIL[0], n + FINE_STENCIL[-1])
        lines = index[(index < 0) | (index >= length)] % length
        wrapped.append(np.take(mask, lines, axis=axis).any())
    return not any(wrapped)


@pytest.mark.parametrize("factors", FACTORS)
def test_quintic_deviation_is_interpolated_exactly(factors):
    # Lagrange through 6 points reproduces a degree-5 polynomial in each box index: the fine
    # deviation, and chi read out there, are those of the polynomial to rounding, in both methods.
    # The window and its stencil lie inside the cell, so every tap is on the mask.
    x = _centred(WINDOW)
    medium = _medium(x, x)
    assert _wrapped_taps_off_mask(medium)
    inside = fine_mask(medium, factors)
    assert inside.all()
    box, fine = _polynomial_deviation(medium, factors, QUINTIC)
    assert _deviation_error(medium, box, fine, factors, inside) <= POLYNOMIAL_RTOL
    sextic_box, sextic_fine = _polynomial_deviation(medium, factors, SEXTIC)
    assert (
        _deviation_error(medium, sextic_box, sextic_fine, factors, inside)
        >= UNREPRODUCED_ERROR
    )
    if native.available():
        intensity = _fine_intensity(x, x, factors)
        error = _native_error(medium, box, fine, factors, intensity, inside)
        assert error <= POLYNOMIAL_RTOL


def _fewest_taps(medium, factors):
    """Fewest on-mask taps behind each fine pixel [f_x W_x, f_y W_y], as _fine_deviation takes them.

    The y pass goes through the stencil columns with a tap, each of which went through its own
    on-mask rows: a pixel's count is the least of those, 0 where no column has one.
    """
    grid = medium.grid
    (rows, _), (columns, _) = (
        _fine_stencil(n, f) for n, f in zip(grid.window_shape(), factors, strict=True)
    )
    (offset_x, offset_y), (box_x, box_y) = grid.offset, grid.box_shape
    tile = (
        offset_y + np.arange(FINE_STENCIL[0], grid.window_shape()[1] + FINE_STENCIL[-1])
    ) % box_y
    rows = (offset_x + rows) % box_x
    along_x = (np.asarray(medium.mask)[rows[:, None, :], tile[None, :, None]] != 0).sum(
        -1
    )
    taps = along_x[:, columns - FINE_STENCIL[0]]  # [u, w, k]: x taps of each y tap
    along_y = (taps > 0).sum(-1)
    return np.minimum(np.where(taps > 0, taps, len(FINE_STENCIL)).min(-1), along_y)


@pytest.mark.parametrize("degree", range(len(QUINTIC)))
def test_n_taps_at_the_wall_reproduce_degree_n_minus_1(degree):
    # Next to the wall a fine pixel interpolates through its on-mask taps only: n of them
    # reproduce a polynomial of degree n - 1 exactly. Each degree is checked on the fine pixels
    # with at least degree + 1 taps, among them pixels with exactly that many; the pixels with
    # degree taps are not exact (the negative control).
    x = _edge()
    medium = _medium(x, x)
    assert _wrapped_taps_off_mask(medium)
    taps = _fewest_taps(medium, WALL_FACTORS)
    inside = fine_mask(medium, WALL_FACTORS)
    select = inside & (taps >= degree + 1)
    assert np.any(inside & (taps == degree + 1))
    box, fine = _polynomial_deviation(medium, WALL_FACTORS, QUINTIC[: degree + 1])
    assert _deviation_error(medium, box, fine, WALL_FACTORS, select) <= POLYNOMIAL_RTOL
    fewer = inside & (taps == degree)
    assert (degree == 0) or (
        _deviation_error(medium, box, fine, WALL_FACTORS, fewer) >= UNREPRODUCED_ERROR
    )
    if native.available():
        intensity = _fine_intensity(x, x, WALL_FACTORS, centre=EDGE_BEAM)
        error = _native_error(medium, box, fine, WALL_FACTORS, intensity, select)
        assert error <= POLYNOMIAL_RTOL


@pytest.mark.parametrize("method", FINE_METHODS)
def test_off_the_fine_mask_reads_the_thermal_populations(method):
    # Every fine pixel off the cell takes no deviation, also next to lit coarse pixels whose
    # deviation the interpolation would spread: chi of the thermal populations at its own
    # intensity, as the same-grid readout off the cell. That is chi(0) only where it is dark.
    x = _edge()
    medium = _medium(x, x)
    factors = WALL_FACTORS
    inside = fine_mask(medium, factors)
    lit = _fine_intensity(x, x, factors, centre=EDGE_BEAM)
    assert 0 < inside.sum() < inside.size
    readout, trace = _fine_tables(medium.table, jnp.asarray(lit))
    thermal = jnp.asarray(medium.table.thermal)
    zero = jnp.zeros((medium.table.n_velocity, thermal.size, *lit.shape))
    expected = np.asarray(_chi(zero, thermal, readout, trace))
    chi = np.asarray(chi_map(medium, lit, method=method)[0])
    np.testing.assert_allclose(chi[~inside], expected[~inside], rtol=DARK_CHI_RTOL)
    assert np.all(chi[~inside] != medium.chi_zero)
    intensity = np.where(inside, lit, 0.0)
    chi = np.asarray(chi_map(medium, intensity, method=method)[0])
    np.testing.assert_allclose(chi[~inside], medium.chi_zero, rtol=DARK_CHI_RTOL)
    assert np.all(chi[inside] != medium.chi_zero)
    runs = _fine_runs(medium, factors)
    columns = np.arange(inside.shape[1])
    np.testing.assert_array_equal(
        (columns >= runs[:, :1]) & (columns < runs[:, 1:]), inside
    )


@pytest.mark.parametrize("method", FINE_LIBRARIES)
@pytest.mark.parametrize("window", ["centred", "edge"])
def test_library_matches_the_jax_reference(method, window):
    x, centre = (_centred(WINDOW), 0.0) if window == "centred" else (_edge(), EDGE_BEAM)
    medium = _medium(x, x)
    intensity = _fine_intensity(x, x, (2, 3), centre=centre)
    reference, _ = chi_map(medium, intensity, method="jax")
    chi, state = chi_map(medium, intensity, method=method)
    assert chi_error(chi, reference, medium.chi_zero) <= CHI_SLACK * SOLVE_TOLERANCE
    # The method's own slab solved it (no fallback); "cuda" read chi out on the GPU (no CPU
    # slab exists) and keeps its state on the device, the others on the host.
    assert method in medium.slabs or ("window", method) in medium.slabs
    if method == "cuda":
        assert "native" not in medium.slabs and ("window", "native") not in medium.slabs
        assert isinstance(state.deviation, cuda.DeviceArray)
    else:
        assert isinstance(state.deviation, np.ndarray)
    assert slab_module._state_layout(medium, state.deviation) in ("packed", "window")


@needs_metal
@pytest.mark.parametrize("state", [np.float64, np.float32])
@pytest.mark.parametrize("factors", METAL_FACTORS)
@pytest.mark.parametrize(("beam", "power", "window"), METAL_CASES)
def test_metal_readout_matches_native(beam, power, window, factors, state):
    """The GPU's float32 readout of one deviation, held in float64 or float32, against the CPU's."""
    x, centre = (_centred(WINDOW), 0.0) if window == "centred" else (_edge(), EDGE_BEAM)
    medium = _medium(x, x)
    coarse = _profile(beam, x - centre, x - centre, power, WAIST)
    _, solved = chi_map(medium, coarse, method="native")
    fine_x, fine_y = _fine(x, factors[0]) - centre, _fine(x, factors[1]) - centre
    intensity = _profile(beam, fine_x, fine_y, power, WAIST)
    reference = _fine_chi(medium, intensity, factors, solved.deviation)
    deviation = np.asarray(solved.deviation).astype(state)
    chi = _fine_chi(medium, intensity, factors, deviation, method="metal")
    assert chi.dtype == np.complex128
    assert chi.shape == intensity.shape
    assert chi_error(chi, reference, medium.chi_zero) <= METAL_READOUT_ERROR


@needs_metal
def test_metal_readout_spans_several_bands():
    """More fine rows than one tile holds: every band of the GPU's readout against the CPU's."""
    x = _centred(WINDOW)
    medium = _medium(x, x)
    _, state = chi_map(
        medium, _profile("gaussian", x, x, POWER, WAIST), method="native"
    )
    fine_x, fine_y = _fine(x, BAND_FACTORS[0]), _fine(x, BAND_FACTORS[1])
    intensity = _profile("gaussian", fine_x, fine_y, POWER, WAIST)
    reference = _fine_chi(medium, intensity, BAND_FACTORS, state.deviation)
    chi = _fine_chi(medium, intensity, BAND_FACTORS, state.deviation, method="metal")
    assert chi_error(chi, reference, medium.chi_zero) <= METAL_READOUT_ERROR


@needs_metal
def test_metal_chi_map_reads_chi_out_on_the_device():
    x = _centred(WINDOW)
    medium = _medium(x, x)
    intensity = _fine_intensity(x, x, (2, 3))
    chi, state = chi_map(medium, intensity, method="metal")
    expected = _fine_chi(medium, intensity, (2, 3), state.deviation, method="metal")
    np.testing.assert_array_equal(np.asarray(chi), expected)


@needs_metal
def test_metal_chi_reads_a_corrected_class_after_its_correction():
    """The Metal solve's chi is the float64 readout of the deviation it returns, corrected classes included.

    The start is a certified solution with class WORST_CLASS zeroed and the float32 solve stops at
    FORCING_SCALE x tolerance: the classes before it are final at their start (read out behind the
    device), it fails its float64 check and is corrected after the lanes, and from it on the classes
    are read out after the corrections. The reference is the CPU's readout (factor 1) of the
    returned deviation; the window crosses the wall, so off-mask pixels are read too.
    """
    x = _edge()
    medium = _medium(x, x)
    intensity = _fine_intensity(x, x, (1, 1), centre=EDGE_BEAM)
    start = np.array(library_solve(metal, medium, intensity).deviation)
    start[WORST_CLASS] = 0.0
    try:
        metal.configure(inner_scale=FORCING_SCALE)
        solved = library_solve(metal, medium, intensity, start)
    finally:
        metal.configure()
    assert metal.slab_stats(_slab(medium, "metal")).refinements > 0
    reference = _fine_chi(medium, intensity, (1, 1), solved.deviation)
    assert chi_error(solved.chi, reference, medium.chi_zero) <= CORRECTED_READOUT_RTOL


@needs_native
def test_fine_readout_approaches_the_fine_solve():
    x = (np.arange(FINE_SOLVE_WINDOW) - (FINE_SOLVE_WINDOW - 1) / 2) * FINE_SOLVE_PIXEL
    medium = _medium(x[::2], x[::2])
    intensity = _fine_intensity(x, x, (1, 1))
    reference, _ = chi_map(_medium(x, x), intensity, tolerance=FINE_SOLVE_TOLERANCE)
    chi, _ = chi_map(medium, intensity, tolerance=FINE_SOLVE_TOLERANCE)
    assert chi_error(chi, reference, medium.chi_zero) <= FINE_SOLVE_ERROR


@pytest.mark.parametrize("factors", FACTORS)
def test_uniform_deviation_is_read_out_up_to_the_wall(factors):
    # Fine pixels next to the wall interpolate through the stencil pixels inside the cell only:
    # a deviation uniform over the cell stays uniform there (taps off the cell read as 0 would not).
    x = _edge()
    medium = _medium(x, x)
    table, grid = medium.table, medium.grid
    level = (
        UNIFORM_DEVIATION
        * (np.asarray(COMPONENTS) * np.asarray(table.thermal))[None, :, None, None]
    )
    box = np.broadcast_to(level, (table.n_velocity, level.shape[1], *grid.box_shape))
    inside = fine_mask(medium, factors)
    expected = np.broadcast_to(level, (*box.shape[:2], *inside.shape)) * inside
    np.testing.assert_allclose(
        np.asarray(_fine_deviation(medium, grid, jnp.asarray(box), factors)),
        expected,
        rtol=UNIFORM_RTOL,
    )
    if native.available():
        intensity = _fine_intensity(x, x, factors, centre=EDGE_BEAM)
        readout, trace = _fine_tables(table, jnp.asarray(intensity))
        reference = _chi(
            jnp.asarray(expected), jnp.asarray(table.thermal), readout, trace
        )
        chi = _fine_chi(medium, intensity, factors, native.pack(medium.mask, box))
        assert chi_error(chi, reference, medium.chi_zero) <= POLYNOMIAL_RTOL


@needs_native
def test_fine_chi_is_bitwise_at_any_thread_count():
    x = _centred(WINDOW)
    medium = _medium(x, x)
    intensity = _fine_intensity(x, x, (2, 2))
    _, state = chi_map(medium, intensity, method="native")
    reference = _fine_chi(medium, intensity, (2, 2), state.deviation, THREAD_COUNTS[0])
    for n_threads in THREAD_COUNTS[1:]:
        np.testing.assert_array_equal(
            _fine_chi(medium, intensity, (2, 2), state.deviation, n_threads), reference
        )


@pytest.mark.parametrize("method", FINE_METHODS)
def test_state_is_the_windows_and_starts_the_next_slab(method):
    x = _centred(WINDOW)
    medium = _medium(x, x)
    intensity = _fine_intensity(x, x, (2, 2))
    chi, state = chi_map(medium, intensity, method=method)
    coarse_chi, coarse_state = chi_map(medium, intensity[::2, ::2], method=method)
    np.testing.assert_array_equal(
        np.asarray(state.deviation), np.asarray(coarse_state.deviation)
    )
    warm, warm_state = chi_map(medium, intensity, initial=state, method=method)
    assert warm_state.history[0] is state.deviation
    assert chi_error(warm, chi, medium.chi_zero) <= CHI_SLACK * SOLVE_TOLERANCE
    window, _ = chi_map(medium, intensity[::2, ::2], initial=warm_state, method="jax")
    assert chi_error(window, coarse_chi, medium.chi_zero) <= CHI_SLACK * SOLVE_TOLERANCE


@pytest.mark.parametrize("method", [*FINE_METHODS, METAL, CUDA])
def test_state_of_a_same_shape_call_starts_a_fine_call_and_back(method):
    # The state lives on the window either way: a same-shape call's state starts a fine call on
    # the same medium, whose state starts a same-shape call again. A medium of another factor has
    # another window, and its state fits neither form.
    x = _centred(WINDOW)
    medium = _medium(x, x)
    intensity = _fine_intensity(x, x, (2, 2))
    coarse_chi, coarse_state = chi_map(medium, intensity[::2, ::2], method=method)
    chi, _ = chi_map(medium, intensity, method=method)
    warm, warm_state = chi_map(medium, intensity, initial=coarse_state, method=method)
    assert warm_state.history[0] is coarse_state.deviation
    assert chi_error(warm, chi, medium.chi_zero) <= CHI_SLACK * SOLVE_TOLERANCE
    back, _ = chi_map(medium, intensity[::2, ::2], initial=warm_state, method=method)
    assert chi_error(back, coarse_chi, medium.chi_zero) <= CHI_SLACK * SOLVE_TOLERANCE
    other = _medium(x[::2], x[::2])
    with pytest.raises(ValueError, match="fits neither"):
        chi_map(other, intensity, initial=coarse_state, method=method)


def test_rejects_other_shapes_and_radial_grids():
    x = _centred(WINDOW)
    medium = _medium(x, x)
    for shape in (
        (WINDOW + 1, WINDOW),
        (2 * WINDOW, WINDOW // 2),
        (0, WINDOW),
        (WINDOW,),
    ):
        expected = f"intensity shape {shape} differs from the window {(WINDOW, WINDOW)}"
        with pytest.raises(ValueError, match=re.escape(expected) + ".*whole multiple"):
            chi_map(medium, np.zeros(shape), method="jax")
    radial = nonlocal_medium(
        radial_grid(256, 25e-3), slab_table(), default_transport(slab_table())
    )
    with pytest.raises(ValueError, match="needs a plane grid"):
        chi_map(radial, np.zeros(512))
    with pytest.raises(ValueError, match="needs a plane grid"):
        fine_mask(radial, (2, 2))


@pytest.mark.parametrize("method", FINE_LIBRARIES)
def test_fine_readout_rejects_bad_arrays(method):
    x = _centred(WINDOW)
    medium = _medium(x, x)
    intensity = np.zeros((2 * WINDOW, 2 * WINDOW))
    _, state = chi_map(medium, intensity[::2, ::2], method=method)
    table = medium.table
    runs = _fine_runs(medium, (2, 2))
    arguments = (table.thermal, table.readout, table.trace, state.deviation)
    readout, slab = (
        slab_module.SLAB_LIBRARIES[method].slab_fine_chi,
        _slab(medium, method),
    )
    with pytest.raises(ValueError, match="factors must be >= 1"):
        readout(slab, intensity, (0, 2), runs, *arguments)
    with pytest.raises(ValueError, match="need intensity, runs"):
        readout(slab, intensity[:-1], (2, 2), runs, *arguments)
    for bad in ((-1, 3), (5, 4), (0, 2 * WINDOW + 1)):
        wrong = runs.copy()
        wrong[3] = bad
        with pytest.raises(RuntimeError, match="AK_E_SHAPE"):
            readout(slab, intensity, (2, 2), wrong, *arguments)


@needs_cuda
@pytest.mark.parametrize(("solver", "bound"), CUDA_SOLVER_BOUNDS)
@pytest.mark.parametrize("factors", [*FACTORS, CUDA_BAND_FACTORS])
@pytest.mark.parametrize(("beam", "power", "window"), CUDA_CASES)
def test_cuda_readout_is_the_cpu_readout_of_the_same_deviation(
    beam, power, window, factors, solver, bound
):
    x, centre = (_centred(WINDOW), 0.0) if window == "centred" else (_edge(), EDGE_BEAM)
    medium = _medium(x, x)
    _, state = chi_map(
        medium, _profile(beam, x - centre, x - centre, power, WAIST), method="native"
    )
    fine_x, fine_y = _fine(x, factors[0]) - centre, _fine(x, factors[1]) - centre
    intensity = _profile(beam, fine_x, fine_y, power, WAIST)
    expected = _fine_chi(medium, intensity, factors, state.deviation)
    chi = _fine_chi(
        medium, intensity, factors, state.deviation, method="cuda", solver=solver
    )
    assert isinstance(chi, np.ndarray)
    assert chi.dtype == np.complex128
    assert chi_error(chi, expected, medium.chi_zero) <= bound


@needs_cuda
def test_cuda_readout_follows_the_solver():
    """None reads out as "mixed" (the global precision float64), "float32" alike; "float64" not."""
    x = _edge()
    medium = _medium(x, x)
    intensity = _fine_intensity(x, x, WALL_FACTORS, centre=EDGE_BEAM)
    _, state = chi_map(medium, intensity, method="cuda")
    chi = {
        solver: _fine_chi(
            medium,
            intensity,
            WALL_FACTORS,
            state.deviation,
            method="cuda",
            solver=solver,
        )
        for solver in (None, "mixed", "float32", "float64")
    }
    np.testing.assert_array_equal(chi[None], chi["mixed"])
    np.testing.assert_array_equal(chi["float32"], chi["mixed"])
    assert np.any(chi["float64"] != chi["mixed"])


@needs_cuda
def test_device_fine_intensity_gives_the_host_chi_on_the_device():
    # Same solve on the restricted intensity, same readout: the host path's chi to the bit.
    x = _edge()
    medium = _medium(x, x)
    factors = WALL_FACTORS
    intensity = _fine_intensity(x, x, factors, centre=EDGE_BEAM)
    host, host_state = chi_map(medium, intensity, method="cuda")
    chi, state = chi_map(medium, cuda.DeviceArray.from_host(intensity), method="cuda")
    assert isinstance(chi, cuda.DeviceArray)
    assert chi.dtype == np.complex128
    assert chi.shape == intensity.shape
    np.testing.assert_array_equal(np.asarray(chi), np.asarray(host))
    np.testing.assert_array_equal(
        np.asarray(state.deviation), np.asarray(host_state.deviation)
    )
    assert state.residual == host_state.residual


@needs_cuda
def test_restrict_takes_every_fth_pixel_on_the_device():
    values = np.arange(6 * 12, dtype=float).reshape(6, 12)
    coarse = cuda.restrict(cuda.DeviceArray.from_host(values), (2, 3))
    assert isinstance(coarse, cuda.DeviceArray)
    np.testing.assert_array_equal(np.asarray(coarse), values[::2, ::3])


@pytest.mark.parametrize("shape", [(5, 12), (6,), (6, 12, 1)])
def test_restrict_rejects_a_shape_no_whole_multiple(shape):
    # Checked before any device call: runs without CUDA.
    array = type("Foreign", (), {})()
    array.__cuda_array_interface__ = {
        "shape": shape, "typestr": "<f8", "data": (1, False), "version": 3,
    }  # fmt: skip
    with pytest.raises(ValueError, match="whole multiple of factors"):
        cuda.restrict(array, (2, 3))


def test_restrict_rejects_a_host_array():
    """A NumPy intensity is a ValueError, with or without CUDA: restrict samples on the device."""
    with pytest.raises(ValueError, match="device array"):
        cuda.restrict(np.ones((4, 6)), (2, 3))


@pytest.mark.parametrize("method", [*FINE_METHODS, METAL, CUDA])
@pytest.mark.parametrize("restriction", ["sampled", "averaged"])
def test_undersampling_is_the_fine_map_on_the_coarse_medium(method, restriction):
    """The keyword on the fine medium and the shape on the coarse one: same chi and state to the bit."""
    x = _fine(_centred(WINDOW), 2)
    medium = _medium(x, x)
    intensity = _fine_intensity(x, x, (1, 1))
    options = {"method": method, "restriction": restriction}
    chi, state = chi_map(medium, intensity, undersampling=2, **options)
    same, same_state = chi_map(_medium(x[::2], x[::2]), intensity, **options)
    np.testing.assert_array_equal(np.asarray(chi), np.asarray(same))
    np.testing.assert_array_equal(
        np.asarray(state.deviation), np.asarray(same_state.deviation)
    )
    coarse = medium.slabs[("undersampling", 2)]
    warm, _ = chi_map(medium, intensity, state, undersampling=2, **options)
    assert medium.slabs[("undersampling", 2)] is coarse
    assert chi_error(warm, chi, medium.chi_zero) <= CHI_SLACK * SOLVE_TOLERANCE


@needs_native
def test_undersampled_solve_approaches_the_window_solve():
    """The keyword against the solve of every pixel of the same medium, and the averaged restriction against the sampled one."""
    x = (np.arange(FINE_SOLVE_WINDOW) - (FINE_SOLVE_WINDOW - 1) / 2) * FINE_SOLVE_PIXEL
    medium = _medium(x, x)
    intensity = _fine_intensity(x, x, (1, 1))
    options = {"tolerance": FINE_SOLVE_TOLERANCE, "method": "native"}
    reference, _ = chi_map(medium, intensity, **options)
    sampled, _ = chi_map(medium, intensity, undersampling=2, **options)
    assert chi_error(sampled, reference, medium.chi_zero) <= FINE_SOLVE_ERROR
    averaged, _ = chi_map(
        medium, intensity, undersampling=2, restriction="averaged", **options
    )
    assert np.any(np.asarray(averaged) != np.asarray(sampled))


@pytest.mark.parametrize("method", FINE_METHODS)
def test_undersampled_uniform_beam_gives_the_window_chi(method):
    """A uniform beam on a periodic window pumps a uniform deviation: either restriction reads out the window's chi."""
    x = _centred(WINDOW)
    medium = _medium(x, x, math.inf)
    intensity = np.full((WINDOW, WINDOW), float(slab_table().intensities[100]))
    window, _ = chi_map(medium, intensity, method=method)
    for restriction in nonlocal_chi.RESTRICTIONS:
        chi, _ = chi_map(
            medium, intensity, method=method, undersampling=2, restriction=restriction
        )
        np.testing.assert_allclose(
            np.asarray(chi), np.asarray(window), rtol=UNIFORM_RTOL
        )


def test_a_jitted_undersampled_call_leaves_the_medium_usable():
    """Under jax.jit the solve raises; the coarse medium it leaves holds no tracer, and the next call has a new medium's chi."""
    x = _centred(WINDOW)
    medium = _medium(x, x)
    intensity = jnp.asarray(_fine_intensity(x, x, (1, 1)))
    solve = functools.partial(chi_map, method="jax", undersampling=2)
    with pytest.raises(jax.errors.TracerArrayConversionError):
        jax.jit(lambda one: solve(medium, one)[0])(intensity)
    assert ("undersampling", 2) in medium.slabs
    chi, _ = solve(medium, intensity)
    expected, _ = solve(_medium(x, x), intensity)
    np.testing.assert_array_equal(np.asarray(chi), np.asarray(expected))


@needs_cuda
def test_averaged_float32_device_intensity_raises_before_the_solve(monkeypatch):
    x = _centred(WINDOW)
    intensity = _fine_intensity(x, x, (1, 1))
    device = cuda.DeviceArray.from_host(intensity, np.float32)
    monkeypatch.setattr(nonlocal_chi, "_native_chi_map", Mock())
    with pytest.raises(ValueError, match="a device intensity must be float64"):
        chi_map(
            _medium(x, x),
            device,
            method="cuda",
            undersampling=2,
            restriction="averaged",
        )
    nonlocal_chi._native_chi_map.assert_not_called()


def test_undersampling_and_restriction_are_checked():
    x = _centred(WINDOW)
    medium = _medium(x, x)
    dark = np.zeros((WINDOW, WINDOW))
    for undersampling, message in (
        (0, "whole number >= 1"),
        (2.0, "whole number >= 1"),
        (3, "must divide both window sizes"),
    ):
        with pytest.raises(ValueError, match=message):
            chi_map(medium, dark, method="jax", undersampling=undersampling)
    with pytest.raises(ValueError, match="restriction must be one of"):
        chi_map(medium, dark, method="jax", undersampling=2, restriction="mean")
    radial = nonlocal_medium(
        radial_grid(256, 25e-3), slab_table(), default_transport(slab_table())
    )
    with pytest.raises(ValueError, match="needs a plane grid"):
        chi_map(radial, np.zeros(256), method="jax", undersampling=2)


@needs_cuda
@pytest.mark.parametrize("restriction", ["sampled", "averaged"])
def test_device_undersampled_intensity_gives_the_host_chi(restriction):
    x = _centred(WINDOW)
    medium = _medium(x, x)
    intensity = _fine_intensity(x, x, (1, 1))
    options = {"method": "cuda", "undersampling": 2, "restriction": restriction}
    host, _ = chi_map(medium, intensity, **options)
    chi, _ = chi_map(medium, cuda.DeviceArray.from_host(intensity), **options)
    assert isinstance(chi, cuda.DeviceArray)
    np.testing.assert_array_equal(np.asarray(chi), np.asarray(host))
