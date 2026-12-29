import math

import numpy as np
import pytest
from alkalichi import ballistic, native
from alkalichi.ballistic import (
    PlaneGrid,
    _centred_offset,
    _fast_size,
    azimuthal_mean,
    check_plane_box,
    crop,
    embed,
    kernel,
    kernel_multiplier,
    long_flight_kernel,
    long_flight_multiplier,
    plane_grid,
    radial_grid,
)
from alkalichi.constants import BOLTZMANN, CELL_RADIUS, RB87
from alkalichi.rates import number_density, spin_exchange_rate
from conftest import OWNER_WAIST as BEAM_WAIST
from scipy import integrate, special

SPEED = 284.5  # m/s; most probable Rb87 speed at 150 C
RATE = 9.39e4  # s^-1; R_SE at 150 C
WAIST = 0.5e-3  # m; Gaussian test source exp(-2 r^2 / w^2)
TIE_AXIS_POINTS = 64  # even window: 0 lies half-way between two pixels
TIE_SPACING = 1e-5  # m; arange axis whose x[0] / dx misses -31.5 by 8.9e-14
TIE_BOX_SIZES = (
    67,
    243,
    375,
)  # odd boxes: the centred offset is x.5 (1.5, 89.5, 155.5)
OFFSET_SPACINGS = (1e-5, 3.3e-5, 2e-4)  # m; window pitches of the non-tie scan
OFFSET_STARTS = (-2e-3, -1.234e-3, 0.0, 0.77e-3)  # m; window x[0] of the non-tie scan
OFFSET_SIZES = range(64, 400, 7)  # box sizes of the non-tie scan, even and odd
NON_TIE_BAND = 1e-9  # pixel; offsets this close to x.5 are left to the tie test; above ballistic's tie band 16 eps (first^2 + |position|) <= 1.5e-10 here (|first| <= 200)
NEAR_TIE_FIRST = (
    -2000.5 + 1.5e-6
)  # axis[0] / spacing, pixels: 1.5e-6 off a tie, inside the old band AXIS_RTOL |first| = 2.0e-6, far outside 16 eps first^2 = 1.4e-8
NEAR_TIE_BOX = (
    4003  # odd box: offset 0.5 + 1.5e-6, rounded as is to 1, half to even to 0
)
BOX_MARGIN = 1.0625  # fraction of the cell radius around it (period 4R + R/8); frozen copy of ballistic.BOX_MARGIN, so that shrinking the margin there fails here
HIERARCHICAL_NODES = 2048  # radial nodes: 4 leaves of 512, two hierarchical levels
RADIAL_REACH = 26e-3  # m; radial grid radius of the slab benchmark (benchmarks/bench_slab_stages.py RADIUS_MAX)
SPREAD = 1e-3  # m; Gaussian multiplier exp(-k^2 b^2 / 4) of width b
CLOSED_FORM_TOLERANCE = (
    1e-12  # of the peak; measured 8.9e-14 (Gaussian pair), 1.9e-14 (u = 0)
)
NLSE_NODES, NLSE_RADIUS = (
    2048,
    16e-3,
)  # NLSE's radial grid: nodes, m; 3.3 mm beyond the wall
FREE_FLIGHT_CROSS_SECTION = (
    1.0e-18  # m^2; sigma_vc of the free-flight tests, the owner's (M0 B, 2026-12-15)
)
FREE_FLIGHT_TEMPERATURES = (
    333.15,
    423.15,
)  # K; 60 and 150 C: l = u / gamma = 1.86 m and 6.21 mm at FREE_FLIGHT_CROSS_SECTION
FREE_FLIGHT_WAIST = (
    2e-3  # m; Gaussian source exp(-r^2 / w^2), 3e-18 of its peak at the wall
)
FREE_FLIGHT_STRIDE = 16  # every 16th node inside the cell is checked: 104 of 1663
FREE_FLIGHT_TOLERANCE = 1e-11  # of the peak; measured 2.6e-13 at 60 C and 1.8e-13 at 150 C, the hierarchical compression (CONVOLUTION_RTOL: <= 3.4e-12 on random fields); the plain QDHT on the same grid misses by 6.4e-2 and 2.4e-3 (box, 2026-12-16)
FLIGHT_SPAN = (
    40.0  # event times 1 / gamma integrated past T: the rest weighs exp(-40) = 4e-18
)
FLIGHT_TIMES = (
    0.0,
    1e-6,
    1e-5,
)  # s; T of the long-flight multiplier test: 0, 0.29 and 2.9 times w / u at 150 C, SPEED
MULTIPLIER_WAVENUMBERS = (0.0, 30.0, 3e3)  # rad/m; long-flight multiplier test
DENSE_QDHT_TOLERANCE = (
    1e-10  # max |G * f - dense QDHT| / max |dense QDHT| per field; measured 3.4e-12
)


CELL_PIXEL_AXIS = (
    6.4e-3  # m; half-width of the plane cell test window, 64 pixels of 0.2 mm
)
CELL_PIXELS = 64  # pixels of the plane cell test window
CELL_STRIDE = 4  # every 4th pixel of the box row inside the cell is checked
PLANE_CELL_TOLERANCE = 1e-12  # of the peak; measured 1.4e-15 at 60 C and 9.8e-16 at 150 C on the box 2026-12-16 (p9_plane_gaussian_box.out); the plain periodic multiplier on the same box misses by 2.45 and 8.3e-5
LONG_FLIGHT_TIME = 1.8e-5  # s; T = 2R / (5 u) at 150 C
LONG_FLIGHT_RADII = (0.0, 1e-3, 2e-2)  # m; r of the long-flight kernel test
KERNEL_QUAD_TOLERANCE = (
    1e-10  # relative; long_flight_kernel against scipy quad of its time integral
)
KERNEL_CLOSED_TOLERANCE = (
    1e-12  # relative; long_flight_kernel at r = 0 against its closed form
)


def _long_flight_integrand(t, radius):
    return math.exp(-RATE * t - radius**2 / (SPEED * t) ** 2) / (
        math.pi * SPEED**2 * t**2
    )


def _weighted_kernel(radius):
    return 2 * math.pi * radius * kernel(radius, SPEED, RATE) if radius > 0 else 0.0


def _hankel_integrand(radius, wavenumber):
    return _weighted_kernel(radius) * special.j0(wavenumber * radius)


def _convolution_integrand(source_radius, radius):
    if source_radius == 0.0:
        return 0.0
    else:
        return (
            _weighted_kernel(source_radius)
            * math.exp(-2 * (radius - source_radius) ** 2 / WAIST**2)
            * special.i0e(4 * radius * source_radius / WAIST**2)
        )


def _gaussian_convolution(radius):
    """G * exp(-2 r^2 / w^2) at radius, by real-space quadrature (angular average = Bessel I0)."""
    split = radius + 5 * WAIST
    points = [radius] if radius > 0 else None
    near, _ = integrate.quad(
        _convolution_integrand, 0.0, split, args=(radius,), limit=500, points=points
    )
    far, _ = integrate.quad(
        _convolution_integrand, split, np.inf, args=(radius,), limit=500
    )
    return near + far


def test_kernel_integrates_to_inverse_rate():
    total, _ = integrate.quad(_weighted_kernel, 0.0, np.inf, limit=400)
    assert total * RATE == pytest.approx(1.0, rel=1e-6)


@pytest.mark.parametrize("wavenumber", [10.0, 300.0])
def test_multiplier_is_hankel_transform_of_kernel(wavenumber):
    transform, _ = integrate.quad(
        _hankel_integrand, 0.0, 0.2, args=(wavenumber,), limit=2000
    )
    assert float(kernel_multiplier(wavenumber, SPEED, RATE)) == pytest.approx(
        transform, rel=1e-8
    )


def test_multiplier_local_limits():
    k = np.array([0.0, 1.0, 1e4])
    np.testing.assert_allclose(kernel_multiplier(k, SPEED, RATE)[0], 1 / RATE, rtol=0)
    np.testing.assert_allclose(kernel_multiplier(k, 0.0, RATE), 1 / RATE, rtol=0)
    # diffusive small-k limit: 1/G~ = gamma + D k^2, D = u^2 / (2 gamma)
    small = 1.0
    expected = 1 / (RATE + SPEED**2 / (2 * RATE) * small**2)
    assert float(kernel_multiplier(small, SPEED, RATE)) == pytest.approx(
        expected, rel=1e-8
    )


@pytest.mark.parametrize("n_points", [256, HIERARCHICAL_NODES])
def test_radial_convolution_matches_real_space_quadrature(n_points):
    grid = radial_grid(n_points, 30e-3)
    source = np.exp(-2 * grid.r**2 / WAIST**2)
    result = np.asarray(grid.convolver(kernel_multiplier(grid.k, SPEED, RATE))(source))
    nodes = [
        0,
        int(np.searchsorted(grid.r, 0.5e-3)),
        int(np.searchsorted(grid.r, 2e-3)),
    ]
    reference = np.array([_gaussian_convolution(grid.r[i]) for i in nodes])
    np.testing.assert_allclose(result[nodes], reference, rtol=2e-6)


def test_radial_convolution_of_gaussian_pair():
    # 2D Fourier pair: exp(-r^2/w^2) <-> pi w^2 exp(-k^2 w^2/4); times exp(-k^2 b^2/4) it is
    # the transform of w^2 / (w^2 + b^2) exp(-r^2 / (w^2 + b^2))
    grid = radial_grid(HIERARCHICAL_NODES, RADIAL_REACH)
    convolve = grid.convolver(np.exp(-(grid.k**2) * SPREAD**2 / 4))
    result = np.asarray(convolve(np.exp(-(grid.r**2) / BEAM_WAIST**2)))
    width = BEAM_WAIST**2 + SPREAD**2
    expected = BEAM_WAIST**2 / width * np.exp(-(grid.r**2) / width)
    np.testing.assert_allclose(
        result, expected, rtol=0, atol=CLOSED_FORM_TOLERANCE * expected[0]
    )


def test_radial_convolution_without_motion_is_local():
    # u = 0: G~(k) = G~(0) = 1/gamma for every k, so G * f = f / gamma
    grid = radial_grid(HIERARCHICAL_NODES, RADIAL_REACH)
    source = np.exp(-(grid.r**2) / BEAM_WAIST**2)
    result = np.asarray(grid.convolver(kernel_multiplier(grid.k, 0.0, RATE))(source))
    np.testing.assert_allclose(
        result, source / RATE, rtol=0, atol=CLOSED_FORM_TOLERANCE / RATE
    )


def test_radial_convolver_matches_dense_qdht():
    grid = radial_grid(HIERARCHICAL_NODES, RADIAL_REACH)
    multiplier = kernel_multiplier(grid.k, SPEED, RATE)
    rng = np.random.default_rng(0)
    fields = np.vstack(
        [
            np.exp(-(grid.r**2) / BEAM_WAIST**2),
            rng.standard_normal((16, HIERARCHICAL_NODES)),
        ]
    )
    scaled = fields * grid.to_spectral
    dense = ((scaled @ grid.matrix) * multiplier) @ grid.matrix / grid.to_spectral
    result = np.asarray(grid.convolver(multiplier)(fields))
    error = np.max(np.abs(result - dense), axis=1) / np.max(np.abs(dense), axis=1)
    assert np.max(error) <= DENSE_QDHT_TOLERANCE


def _free_flight_transport(temperature):
    """Speed u and rate gamma_c of Rb87 at temperature with FREE_FLIGHT_CROSS_SECTION (default_transport)."""
    speed = math.sqrt(2 * BOLTZMANN * temperature / RB87.mass)
    rate = spin_exchange_rate(
        temperature, RB87.mass, number_density(temperature), FREE_FLIGHT_CROSS_SECTION
    )
    return speed, float(rate)


def _free_flight_integrand(theta, radius, speed, rate):
    scale = FREE_FLIGHT_WAIST / speed  # s; t = scale tan(theta)
    return scale * math.exp(
        -rate * scale * math.tan(theta)
        - (radius * math.cos(theta) / FREE_FLIGHT_WAIST) ** 2
    )


def _free_flight_gaussian(radius, speed, rate):
    """G * exp(-r^2 / w^2) in free space, at radius.

    An atom leaves the source and flies a time t with weight exp(-gamma t); after it the
    Gaussian has spread to w^2 + u^2 t^2 with its area kept:
    int_0^inf exp(-gamma t) w^2 / (w^2 + u^2 t^2) exp(-r^2 / (w^2 + u^2 t^2)) dt, here with
    u t = w tan(theta).
    """
    value, _ = integrate.quad(
        _free_flight_integrand,
        0.0,
        math.pi / 2,
        args=(radius, speed, rate),
        epsabs=0.0,
        epsrel=1e-13,
        limit=200,
    )
    return value


def _flight_integrand(time, wavenumber, rate):
    return math.exp(-rate * time - (wavenumber * SPEED * time) ** 2 / 4)


@pytest.mark.parametrize("flight_time", FLIGHT_TIMES)
def test_long_flight_multiplier_is_its_time_integral(flight_time):
    for wavenumber in MULTIPLIER_WAVENUMBERS:
        integral, _ = integrate.quad(
            _flight_integrand,
            flight_time,
            flight_time + FLIGHT_SPAN / RATE,
            args=(wavenumber, RATE),
            epsabs=0.0,
            epsrel=1e-12,
            limit=200,
        )
        assert float(
            long_flight_multiplier(wavenumber, SPEED, RATE, flight_time)
        ) == pytest.approx(integral, rel=1e-10)
    assert float(long_flight_multiplier(1e3, SPEED, RATE, math.inf)) == 0.0


@pytest.mark.parametrize("temperature", FREE_FLIGHT_TEMPERATURES)
def test_cell_convolution_is_free_flight_at_any_transport_length(temperature):
    # the grid ends 3.3 mm beyond the wall, l = 0.5 to 570 times that: no image of the QDHT
    # reaches the cell
    speed, rate = _free_flight_transport(temperature)
    grid = radial_grid(NLSE_NODES, NLSE_RADIUS)
    source = np.exp(-(grid.r**2) / FREE_FLIGHT_WAIST**2)
    result = np.asarray(grid.ballistic_convolver(speed, rate, CELL_RADIUS)(source))
    nodes = np.flatnonzero(grid.r < CELL_RADIUS)[::FREE_FLIGHT_STRIDE]
    expected = np.array([_free_flight_gaussian(grid.r[i], speed, rate) for i in nodes])
    np.testing.assert_allclose(
        result[nodes], expected, rtol=0, atol=FREE_FLIGHT_TOLERANCE * expected[0]
    )


def test_cell_convolution_without_motion_is_local():
    grid = radial_grid(NLSE_NODES, NLSE_RADIUS)
    source = np.exp(-(grid.r**2) / BEAM_WAIST**2)
    result = np.asarray(grid.ballistic_convolver(0.0, RATE, CELL_RADIUS)(source))
    np.testing.assert_allclose(
        result, source / RATE, rtol=0, atol=CLOSED_FORM_TOLERANCE / RATE
    )


EVEN_AXES = (
    np.linspace(-6.4e-3, 6.4e-3, 80),
    np.linspace(-4.8e-3, 4.8e-3, 48),
)  # m; unequal pixels, non-square window of the evenness test


def _plane_cell():
    axis = np.linspace(-CELL_PIXEL_AXIS, CELL_PIXEL_AXIS, CELL_PIXELS)
    grid = plane_grid(axis, axis, CELL_RADIUS)
    return grid, np.exp(-(grid.radius() ** 2) / FREE_FLIGHT_WAIST**2)


@pytest.mark.parametrize("temperature", FREE_FLIGHT_TEMPERATURES)
def test_plane_cell_convolution_is_free_flight_at_any_transport_length(temperature):
    speed, rate = _free_flight_transport(temperature)
    grid, source = _plane_cell()
    result = np.asarray(grid.ballistic_convolver(speed, rate, CELL_RADIUS)(source))
    box_x, box_y = grid.box_axes()
    row = np.argmin(np.abs(box_x))
    columns = np.flatnonzero(np.hypot(box_x[row], box_y) < CELL_RADIUS)[::CELL_STRIDE]
    expected = np.array(
        [
            _free_flight_gaussian(math.hypot(box_x[row], box_y[j]), speed, rate)
            for j in columns
        ]
    )
    np.testing.assert_allclose(
        result[row, columns],
        expected,
        rtol=0,
        atol=PLANE_CELL_TOLERANCE * expected.max(),
    )


def test_long_flight_kernel_is_its_time_integral():
    for radius in LONG_FLIGHT_RADII:
        reference, _ = integrate.quad(
            _long_flight_integrand,
            LONG_FLIGHT_TIME,
            FLIGHT_SPAN / RATE,
            args=(radius,),
            epsabs=0,
            epsrel=1e-12,
            limit=200,
        )
        np.testing.assert_allclose(
            long_flight_kernel(radius, SPEED, RATE, LONG_FLIGHT_TIME),
            reference,
            rtol=KERNEL_QUAD_TOLERANCE,
        )
    closed = (
        math.exp(-RATE * LONG_FLIGHT_TIME) / LONG_FLIGHT_TIME
        - RATE * special.exp1(RATE * LONG_FLIGHT_TIME)
    ) / (math.pi * SPEED**2)
    np.testing.assert_allclose(
        long_flight_kernel(0.0, SPEED, RATE, LONG_FLIGHT_TIME),
        closed,
        rtol=KERNEL_CLOSED_TOLERANCE,
    )


def test_plane_cell_multiplier_is_even_to_the_bit():
    speed, rate = _free_flight_transport(FREE_FLIGHT_TEMPERATURES[1])
    for grid in (_plane_cell()[0], plane_grid(*EVEN_AXES, CELL_RADIUS)):
        multiplier = ballistic._cell_multiplier(grid, speed, rate, CELL_RADIUS)
        native._check_even(multiplier, "test")


def test_plane_cell_convolution_without_motion_is_local():
    grid, source = _plane_cell()
    result = np.asarray(grid.ballistic_convolver(0.0, RATE, CELL_RADIUS)(source))
    np.testing.assert_allclose(
        result, source / RATE, rtol=0, atol=CLOSED_FORM_TOLERANCE / RATE
    )


def test_cell_convolution_needs_the_grid_beyond_the_wall():
    grid = radial_grid(64, CELL_RADIUS)
    with pytest.raises(ValueError, match="beyond the cell radius"):
        grid.ballistic_convolver(SPEED, RATE, CELL_RADIUS)


def test_plane_convolution_matches_real_space_quadrature():
    n, width = 256, 30e-3
    x = (np.arange(n) - n // 2) * (width / n)
    grid = plane_grid(x, x, math.inf)
    source = np.exp(-2 * grid.radius() ** 2 / WAIST**2)
    result = np.asarray(
        grid.convolver(kernel_multiplier(grid.wavenumber(), SPEED, RATE))(source)
    )
    centre, off = n // 2, n // 2 + 17  # x = 0 and x = 1.99 mm
    reference = [_gaussian_convolution(0.0), _gaussian_convolution(abs(x[off]))]
    # periodic images of the 30 mm box: 1e-5 on axis, 2e-4 at 2 mm (measured)
    np.testing.assert_allclose(result[centre, [centre, off]], reference, rtol=3e-4)


def test_plane_grid_pads_window_to_cover_cell():
    x = np.linspace(-2e-3, 2e-3, 33)
    y = np.linspace(-1e-3, 1e-3, 17)
    grid = plane_grid(x, y, 12.7e-3)
    spacing = x[1] - x[0]
    assert all(
        size * spacing >= 2 * 12.7e-3 * (1 + BOX_MARGIN) for size in grid.box_shape
    )
    bx, by = grid.box_axes()
    np.testing.assert_allclose(
        bx[grid.offset[0] : grid.offset[0] + x.size], x, atol=1e-15
    )
    np.testing.assert_allclose(
        by[grid.offset[1] : grid.offset[1] + y.size], y, atol=1e-15
    )
    window = np.random.default_rng(0).normal(size=(3, x.size, y.size))
    boxed = embed(window, grid.box_shape, grid.offset)
    np.testing.assert_array_equal(crop(boxed, grid.window_shape(), grid.offset), window)
    assert float(np.abs(boxed).sum()) == pytest.approx(float(np.abs(window).sum()))


def test_box_size_takes_the_cheaper_even_transform():
    """1118 points (512^2 pixels of 25 um) take 1152 = 2^7 3^2, not the odd 1125 = 3^2 5^3.

    26.5 against 34.2 ms a convolution (M3 Max, benchmarks/profiles/2026-12-03-cpu-levers.md);
    even 5-smooth sizes stay.
    """
    assert _fast_size(1118) == 1152
    assert _fast_size(559) == 576
    assert _fast_size(16) == 16


def test_plane_grid_without_wall_keeps_window():
    x = np.linspace(-1e-3, 1e-3, 16)
    grid = plane_grid(x, x, math.inf)
    assert grid.box_shape == (16, 16)
    assert grid.offset == (0, 0)


def test_plane_grid_rejects_nonuniform_axis():
    with pytest.raises(ValueError, match="uniform"):
        plane_grid(np.array([0.0, 1.0, 3.0]), np.linspace(0, 1, 3), math.inf)


def test_multiplier_rejects_nonpositive_rate():
    for rate in (0.0, -1.0):
        with pytest.raises(ValueError, match="positive"):
            kernel_multiplier(1.0, SPEED, rate)


@pytest.mark.parametrize("size", TIE_BOX_SIZES)
def test_centred_offset_tie_ignores_axis_rounding(size):
    # A centred even window in an odd box: x[0] / dx + (size - 1) / 2 is x.5. The arange axis
    # lands just below it, the linspace axis just above; both round as the exact tie does.
    half = (TIE_AXIS_POINTS - 1) / 2
    exact = _centred_offset(np.arange(TIE_AXIS_POINTS) - half, size)
    stepped = (np.arange(TIE_AXIS_POINTS) - half) * TIE_SPACING
    spaced = np.linspace(-half * TIE_SPACING, half * TIE_SPACING, TIE_AXIS_POINTS)
    assert exact == round((size - 1) / 2 - half)  # an exact x.5: half to even
    assert _centred_offset(stepped, size) == exact
    assert _centred_offset(spaced, size) == exact


def test_centred_offset_rounds_non_ties_as_before():
    # Every offset not within NON_TIE_BAND of x.5 is round(x[0] / dx + (size - 1) / 2), as before
    # the tie rule, so plane boxes off a tie do not move.
    checked = 0
    for n in (59, 60, 64, 101):
        for spacing in OFFSET_SPACINGS:
            for start in OFFSET_STARTS:
                axis = start + np.arange(n) * spacing
                for size in OFFSET_SIZES:
                    position = (
                        float(axis[0]) / float(axis[1] - axis[0]) + (size - 1) / 2
                    )
                    # ties are covered by test_centred_offset_tie_ignores_axis_rounding
                    if abs(position % 1 - 0.5) > NON_TIE_BAND:
                        assert _centred_offset(axis, size) == round(position)
                        checked += 1
    assert checked > 0


def test_centred_offset_near_tie_rounds_as_is():
    # 1.5e-6 pixel above a tie is no tie: the axis rounding is 1e3 x smaller.
    axis = (NEAR_TIE_FIRST + np.arange(TIE_AXIS_POINTS)) * TIE_SPACING
    assert _centred_offset(axis, NEAR_TIE_BOX) == round(
        NEAR_TIE_FIRST + (NEAR_TIE_BOX - 1) / 2
    )
    assert round(NEAR_TIE_FIRST + (NEAR_TIE_BOX - 1) / 2) == 1


def test_plane_box_is_centred_on_the_cell_axis():

    # Off-centre window of the review: x in [-2, 9.8] mm. The box must hold the disk |r| < R with
    # BOX_MARGIN around the axis x = y = 0, and the window must keep its coordinates.
    x = np.arange(60) * 0.2e-3 - 2e-3
    grid = plane_grid(x, x, 12.7e-3)
    reach = 12.7e-3 * (1 + BOX_MARGIN)
    bx, by = grid.box_axes()
    for axis in (bx, by):
        assert axis[0] - 0.1e-3 <= -reach and axis[-1] + 0.1e-3 >= reach
        assert abs(axis[0] + axis[-1]) <= 0.2e-3  # centred within a pixel
    np.testing.assert_allclose(
        bx[grid.offset[0] : grid.offset[0] + x.size], x, atol=1e-15
    )
    np.testing.assert_allclose(
        grid.radius()[grid.offset[0], grid.offset[1]], math.hypot(x[0], x[0])
    )
    # a window wider than the cell is kept whole, around the same axis
    wide = np.arange(200) * 0.2e-3 - 20e-3
    wide_grid = plane_grid(wide, wide, 12.7e-3)
    assert wide_grid.offset[0] >= 0
    assert wide_grid.offset[0] + wide.size <= wide_grid.box_shape[0]


def test_check_plane_box_rejects_window_or_cell_outside_the_box():
    x = np.linspace(-1e-3, 1e-3, 8)
    with pytest.raises(ValueError, match="leaves the box"):
        check_plane_box(PlaneGrid(x, x, (10, 10), (5, 5)), math.inf)
    with pytest.raises(ValueError, match="hold the cell"):
        check_plane_box(plane_grid(x, x, math.inf), 12.7e-3)
    with pytest.raises(ValueError, match="hold the cell"):
        check_plane_box(plane_grid(x, x, 5e-3), 12.7e-3)


FLOAT32_POINTS = (
    4096  # largest NLSE axis we expect; float32 step scatter grows with max|x| / dx
)
FLOAT32_WINDOWS = (
    (-15e-3, 15e-3),
    (0.1, 0.13),
)  # m; centred, and far off-centre (worst rounding)
CHIRP = 5e-2  # relative step drift that must be rejected; the bound 4 eps max|x| / dx is 1e-3 centred, 8.5e-3 at [0.1, 0.13] m


@pytest.mark.parametrize("window", FLOAT32_WINDOWS)
def test_plane_grid_accepts_float32_axes(window):
    axis64 = np.linspace(*window, FLOAT32_POINTS)
    axis32 = axis64.astype(np.float32)
    grid32 = plane_grid(axis32, axis32, math.inf)
    np.testing.assert_allclose(
        grid32.x[grid32.offset[0] : grid32.offset[0] + FLOAT32_POINTS],
        axis64,
        atol=np.finfo(np.float32).eps * max(map(abs, window)),
    )
    chirped = (
        axis64[0]
        + np.cumsum(
            np.r_[0, np.diff(axis64) * np.linspace(1, 1 + CHIRP, FLOAT32_POINTS - 1)]
        )
    ).astype(np.float32)
    with pytest.raises(ValueError, match="uniform"):
        plane_grid(chirped, axis32, math.inf)


def test_plane_grid_rejects_fine_nonuniform_and_odd_dtypes():
    axis = np.arange(64) * 1e-6  # m; 1 um steps, below numpy's default allclose atol
    chirped = axis * (1 + 5e-3 * axis / axis[-1])
    with pytest.raises(ValueError, match="uniform"):
        plane_grid(chirped, axis, math.inf)
    for bad in (np.r_[axis[:-1], np.nan], np.r_[axis[:-1], np.inf]):
        with pytest.raises(ValueError, match="uniform"):
            plane_grid(bad, axis, math.inf)
    for bad in (axis.astype(np.float16), axis.astype(complex)):
        with pytest.raises(ValueError, match="float32"):
            plane_grid(bad, axis, math.inf)
    np.testing.assert_array_equal(plane_grid(axis, axis, math.inf).x, axis)


MEAN_PIXEL = 0.1e-3  # m; pixel of the azimuthal-mean tests
MEAN_RADIAL = radial_grid(256, 1.05 * CELL_RADIUS)
MEAN_POWER_RTOL = 3e-3  # power of the returned means vs the pixels'; measured 4.4e-5 (spot), 6.9e-4 (uniform light, cut cell)
MEAN_ERROR = (
    1e-3  # azimuthal mean vs its closed form, over the field's maximum; measured 2.4e-4
)
ARC_ERROR = 3e-3  # the same for uniform light on a square window, whose arc has square-root edges; measured 1.1e-3


def _mean_grid(half_width, shift=0.0):
    """A plane grid of MEAN_PIXEL pixels over +- half_width, its pixels shift off the axis, m."""
    count = 2 * round(half_width / MEAN_PIXEL)
    x = (np.arange(count) - (count - 1) / 2) * MEAN_PIXEL + shift
    return plane_grid(x, x, CELL_RADIUS)


def _spot(grid, waist, centre=0.0):
    return np.exp(
        -2 * ((grid.x[:, None] - centre) ** 2 + grid.y[None, :] ** 2) / waist**2
    )


@pytest.mark.parametrize("shift", (0.0, 0.3 * MEAN_PIXEL))
def test_azimuthal_mean_of_round_and_shifted_spots(shift):
    """A round spot is its own mean; one at c has exp(-2 (r^2 + c^2) / w^2) I0(4 r c / w^2); neither exceeds the brightest pixel."""
    grid = _mean_grid(CELL_RADIUS, shift)
    r, waist = MEAN_RADIAL.r, 1e-3
    centres = np.array([0.0, 1.5e-3])
    fields = np.stack([_spot(grid, waist, c) for c in centres])
    got = azimuthal_mean(grid, MEAN_RADIAL, CELL_RADIUS)(fields)
    centres = centres[:, None]
    want = np.exp(-2 * (r - centres) ** 2 / waist**2) * special.i0e(
        4 * r * centres / waist**2
    )
    want = np.minimum(want, fields.max(axis=(1, 2))[:, None])
    np.testing.assert_allclose(got, want, rtol=0, atol=MEAN_ERROR)


@pytest.mark.parametrize(
    ("half_width", "waist", "centre"),
    (
        (CELL_RADIUS, 1e-3, 1.5e-3),  # m; spot off the axis, whole cell
        (6e-3, math.inf, 0.0),  # m; uniform light, window that cuts the cell
    ),
)
def test_azimuthal_mean_keeps_the_power_of_the_pixels(half_width, waist, centre):
    """2 pi int mean(r) r dr of the returned means is the power of the pixels, cut window or not."""
    grid = _mean_grid(half_width)
    field = _spot(grid, waist, centre)
    r = MEAN_RADIAL.r
    mean = azimuthal_mean(grid, MEAN_RADIAL, CELL_RADIUS)(field)
    np.testing.assert_allclose(
        2 * np.pi * np.trapezoid(mean * r, r),
        field.sum() * MEAN_PIXEL**2,
        rtol=MEAN_POWER_RTOL,
    )


def test_azimuthal_mean_counts_missing_pixels_as_dark():
    """Uniform light on a window of half width a: the mean is 1 to r = a, then the arc of the circle inside it."""
    half = 6e-3
    r = MEAN_RADIAL.r
    got = azimuthal_mean(_mean_grid(half), MEAN_RADIAL, CELL_RADIUS)(
        np.ones((120, 120))
    )
    arc = 1 - 4 / np.pi * np.arccos(np.minimum(1, half / r))  # share of the circle
    want = np.maximum(arc, 0.0)
    smooth = np.abs(r - half) > 10 * MEAN_PIXEL  # the arc's square-root edge rings
    np.testing.assert_allclose(got[smooth], want[smooth], rtol=0, atol=ARC_ERROR)


def test_widened_window_holds_the_cell_on_the_same_box():
    """widened() keeps the box, its axes and the old window's pixels, and holds every pixel of the disk."""
    grid = _mean_grid(3e-3, 0.4 * MEAN_PIXEL)
    wide = grid.widened(CELL_RADIUS)
    assert wide.box_shape == grid.box_shape
    for got, want in zip(wide.box_axes(), grid.box_axes(), strict=True):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-15)
    for got, want in ((wide.x, grid.x), (wide.y, grid.y)):
        assert got[0] <= max(want[0], MEAN_PIXEL - CELL_RADIUS)
        assert got[-1] >= min(want[-1], CELL_RADIUS - MEAN_PIXEL)
