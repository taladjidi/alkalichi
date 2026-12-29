"""Ballistic transport kernel of Skupin et al. and its discretisation on plane and radial grids.

An atom leaving an event at the origin with a 2D Maxwellian transverse velocity
(exp(-v^2/u^2), u = sqrt(2 k_B T / m)) and a next event at rate gamma is found, time-integrated,
with density G(r) = (1 / (pi u r)) int_0^inf exp(-gamma r / (u xi) - xi^2) d xi, int G d^2r = 1/gamma
(Skupin, Saffman, Krolikowski, PRL 98, 263902 (2007), eq. 10, https://arxiv.org/abs/physics/0612200).
Its 2D Fourier transform, given in the text after eq. 10, is
G~(k) = int_0^inf exp(-gamma t - k^2 u^2 t^2 / 4) dt = (sqrt(pi) / (k u)) erfcx(gamma / (k u)).
Convolutions with G are Fourier multipliers: rfft2 on a periodic plane box, quasi-discrete
Hankel transform (QDHT) of order 0 on a radial grid
(Guizar-Sicairos & Gutierrez-Vega, JOSA A 21, 53 (2004), eqs. 9-17). On the radial grid the
transform, the multiplier and the inverse transform make one n x n matrix, held in
hierarchical low-rank form (alkalichi.hierarchical). The QDHT convolves the field's
continuation beyond the grid radius, so in a cell the radial grid takes only the short flights
through it, those that cannot cross the gap between the wall and the grid's edge, and adds the
long ones by a quadrature over k in free space (RadialGrid.ballistic_convolver).
On a plane grid in a cell, the long flights' kernel is windowed beyond the cell diameter and the
box holds twice the cell diameter, so no periodic image couples two points of the cell
(PlaneGrid.ballistic_convolver).
"""

import functools
import itertools
import math
from dataclasses import dataclass
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array, tree_util
from scipy import fft, sparse, special

from alkalichi import hierarchical

KERNEL_QUAD_RTOL = 1e-12  # relative accuracy asked of scipy quad for G(r); far below the 1e-5 to 1e-6 tolerance of the tests that use it
AXIS_NDIM = 1  # a grid axis is a 1D array
WINDOW_NDIM = 2  # axes of a plane window
CUBIC_SPLINE = (
    np.array([[1, -3, 3, -1], [4, 0, -6, 3], [1, 3, 3, -3], [0, 0, 0, 1]]) / 6
)  # the four uniform cubic B-splines that cross a knot interval, in powers of the place t in [0, 1) on it, (spline, power)
MIN_AXIS_POINTS = 2  # points; a uniform step needs two
AXIS_RTOL = 1e-9  # relative rounding allowed on grid coordinates and steps; float64 linspace/arange steps agree to ~1e-15
TIE_ULPS = 16.0  # tie band of _centred_offset, in eps (first^2 + |position|) pixels: x[0] / dx of an arange or linspace axis rounds by <= 2 eps first^2 (measured, |first| 0.5 to 1e6 pixels), adding (size - 1) / 2 by eps |position| / 2
AXIS_ULPS = 4.0  # step rounding allowed on a float32 axis, in eps(dtype) max|x|: each coordinate rounds by <= eps max|x| / 2, a step by <= eps max|x|
CONVOLUTION_RTOL = 1e-12  # ||C - C_H||_F / ||C||_F of the hierarchical radial convolution matrix; G * f then differs from the dense QDHT by <= 3.4e-12 of max|G * f| on random fields and 9.4e-13 on the slab solver's fields, n = 1024-4096 (measured); at 1e-14 the rounding of C sets the ranks (529 at n = 2048)
KERNEL_TAPER = 0.125  # roll-off width of the plane kernel's window beyond the cell diameter, in cell radii: delta chi moves by <= 1.4e-8 between R/2 and R/16 (box, 2026-12-16)
BOX_MARGIN = (
    1 + KERNEL_TAPER / 2
)  # fraction of the cell radius added around it in a padded plane box: the period 4R + taper keeps every periodic image of the windowed kernel (PlaneGrid.ballistic_convolver) off the pairs of points of the cell; the solve takes 1.8 x (128^2 window of 100 um) to 3.1 x the time of the margin 0.1 of before (box, native and CUDA, 2026-12-16)
LONG_FLIGHT_LAYER = 40.0  # long_flight_kernel integrates v = 1 / t down to gamma / LAYER, where exp(-gamma / v) = exp(-40) = 4e-18
LONG_FLIGHT_KERNEL_NODES = 16  # Gauss-Legendre nodes per dyadic panel in v of long_flight_kernel: G * Gaussian on a plane grid 1.4e-15 of the peak (box, 2026-12-16)
KERNEL_PROFILE_NODES = 4097  # radii on [0, 2R + taper] of the cubic spline of the windowed long-flight kernel: 6.6 um apart at R = 12.7 mm, against its width u T = 5 mm
FFT_LEVEL_NS = 2.05  # ns per box point and per log2(n) of the FFTW transforms on both axes of one slab convolution at n^2 (g = 5), before the columns got their own kernel (native/cpu/columns.cpp); fit with FFT_ODD_NS over the 5- and 7-smooth n in [240, 1300], rms 1.8 ns; M3 Max, one thread, MEASURE plans (benchmarks/profiles/2026-12-03-cpu-levers.md)
FFT_ODD_NS = 8.5  # ns per box point added at odd n, where r2c lacks the half-length complex transform; same fit (1125: 27 ns per point measured, 1152: 20)
SHORT_FLIGHT_REACH = 5.0  # widths u T of the short-flight kernel in the gap R_max - R of a radial grid (RadialGrid.ballistic_convolver): its Gaussian tail exp(-(d / (u T))^2) reaches the QDHT's continuation beyond R_max at exp(-25) = 1.4e-11; G * Gaussian against the closed form 2.1e-15 of the peak at 4 and at 5 on 2048 nodes on 16 mm, 60 and 150 C (measured 2026-12-16); on a plane grid T = 2R / (REACH u), the short flights then end within the window's flat part 2R
LONG_FLIGHT_CUTOFF = 11.4  # k u T where the long-flight quadrature stops: G~_T(k) <= exp(-(k u T / 2)^2) G~_T(0) = 7.7e-15 G~_T(0) there (long_flight_multiplier)
LONG_FLIGHT_PANEL_PERIODS = 8  # periods pi / R_max of the fastest oscillation of J0(k r) J0(k r') (r + r' <= 2 R_max) per Gauss-Legendre panel of the long-flight quadrature
LONG_FLIGHT_PANEL_NODES = 32  # Gauss-Legendre nodes per panel, 4 per period: G * Gaussian 2.1e-15 of the peak as with 24 nodes on 4 periods (measured 2026-12-16)
LONG_FLIGHT_GRADING = 2.0  # the first long-flight panel ends below 1 / (2 l), l = u / gamma: below 1 / l G~ turns from sqrt(pi) / (k u) to 1 / gamma, a feature panels of PANEL_PERIODS cannot hold when l >> R_max; the panels above it double up to the first uniform one


def kernel(radius: float, speed: float, rate: float) -> float:
    """Real-space ballistic kernel G(r), Skupin eq. 10, by quadrature.

    Args:
        radius: Distance r > 0, m.
        speed: Most probable speed u, m/s.
        rate: Event rate gamma, s^-1.

    Returns:
        G(r), s m^-2.
    """
    # imported here, not at the top: 60-85 ms of the package import, for tests and docs
    from scipy import integrate

    integrand = functools.partial(_kernel_integrand, radius * rate / speed)
    value, _ = integrate.quad(
        integrand, 0.0, np.inf, epsabs=0.0, epsrel=KERNEL_QUAD_RTOL
    )  # scipy's default 50 subintervals suffice: <= 855 evaluations over r = 1e-9 - 3e-2 m
    return value / (math.pi * speed * radius)


def _kernel_integrand(scaled_radius: float, xi: float) -> float:
    """exp(-r gamma / (u xi) - xi^2) of Skupin eq. 10, zero at xi = 0."""
    if xi == 0.0:
        return 0.0
    else:
        return math.exp(-scaled_radius / xi - xi * xi)


def kernel_multiplier(wavenumber, speed: float, rate: float) -> np.ndarray:
    """Fourier transform G~(k) of the ballistic kernel, s.

    G~(0) = 1/gamma; speed = 0 (no transport) gives 1/gamma for every k. It is
    long_flight_multiplier with T = 0.

    Args:
        wavenumber: |k|, rad/m, any shape, non-negative.
        speed: Most probable speed u, m/s.
        rate: Event rate gamma > 0, s^-1.

    Returns:
        G~(k), same shape as wavenumber.

    Raises:
        ValueError: If rate is not positive.
    """
    return long_flight_multiplier(wavenumber, speed, rate, 0.0)


def long_flight_multiplier(
    wavenumber, speed: float, rate: float, flight_time: float
) -> np.ndarray:
    """Fourier transform of the part of the ballistic kernel from flights longer than T, s.

    G~_T(k) = int_T^inf exp(-gamma t - k^2 u^2 t^2 / 4) dt
    = (sqrt(pi) / (k u)) erfcx(k u T / 2 + gamma / (k u)) exp(-(k u T / 2)^2 - gamma T),
    by completing the square; exp(-gamma T) / gamma at k u = 0. T = 0 gives G~(k), T = inf 0.

    Args:
        wavenumber: |k|, rad/m, any shape, non-negative.
        speed: Most probable speed u, m/s.
        rate: Event rate gamma > 0, s^-1.
        flight_time: Shortest flight time T kept, s, >= 0 or math.inf.

    Returns:
        G~_T(k), same shape as wavenumber.

    Raises:
        ValueError: If rate is not positive.
    """
    _check_rate(rate)
    ku = np.asarray(wavenumber, dtype=float) * speed
    local = ku == 0.0
    safe = np.where(local, 1.0, ku)
    spread = safe * flight_time / 2
    ballistic = (
        math.sqrt(math.pi)
        / safe
        * special.erfcx(spread + rate / safe)
        * np.exp(-(spread**2) - rate * flight_time)
    )
    return np.where(local, math.exp(-rate * flight_time) / rate, ballistic)


def long_flight_kernel(
    radius, speed: float, rate: float, flight_time: float
) -> np.ndarray:
    """Real-space kernel of the flights longer than T, G_T(r), by Gauss-Legendre quadrature.

    G_T(r) = int_T^inf exp(-gamma t - r^2 / (u t)^2) / (pi u^2 t^2) dt
    = (1 / (pi u^2)) int_0^{1/T} exp(-gamma / v - (r v / u)^2) dv, v = 1 / t:
    the 2D transform pair of long_flight_multiplier, smooth on the width u T. The integral
    runs over dyadic panels in v, down to gamma / LONG_FLIGHT_LAYER.

    Args:
        radius: r, m, any shape, non-negative.
        speed: Most probable speed u > 0, m/s.
        rate: Event rate gamma > 0, s^-1.
        flight_time: Shortest flight time T > 0, s.

    Returns:
        G_T(r), s m^-2, same shape as radius.
    """
    top = 1 / flight_time
    panels = max(1, math.ceil(math.log2(LONG_FLIGHT_LAYER * top / rate)))
    edges = np.concatenate(([0.0], top * 0.5 ** np.arange(panels, -1, -1)))
    nodes, weights = np.polynomial.legendre.leggauss(LONG_FLIGHT_KERNEL_NODES)
    half = np.diff(edges) / 2
    inverse_time = (
        ((edges[1:] + edges[:-1]) / 2)[:, None] + half[:, None] * nodes
    ).ravel()
    decay = (half[:, None] * weights).ravel() * np.exp(-rate / inverse_time)
    spread = np.exp(
        -((np.asarray(radius, dtype=float)[..., None] * inverse_time / speed) ** 2)
    )
    return spread @ decay / (math.pi * speed**2)


def _kernel_window(radius, flat: float, taper: float) -> np.ndarray:
    """Window, 1 up to flat, 0 from flat + taper, C-infinity between.

    e(1 - x) / (e(1 - x) + e(x)) with x = (r - flat) / taper and e(x) = exp(-1 / x).

    Args:
        radius: r, m, any shape.
        flat: Radius up to which the window is 1, m.
        taper: Roll-off width, m, > 0.

    Returns:
        Window values in [0, 1], same shape as radius.
    """
    x = np.clip((radius - flat) / taper, 0.0, 1.0)
    rise = np.where(x > 0, np.exp(-1 / np.where(x > 0, x, 1.0)), 0.0)
    fall = np.where(x < 1, np.exp(-1 / np.where(x < 1, 1 - x, 1.0)), 0.0)
    return fall / (fall + rise)


def _mirrored(half: np.ndarray, size: int) -> np.ndarray:
    """Rows 0 to size // 2 of a function even in its periodic row index, continued to all size rows."""
    index = np.arange(size)
    return half[np.minimum(index, size - index)]


def _windowed_long_flight_multiplier(
    grid: "PlaneGrid",
    speed: float,
    rate: float,
    flight_time: float,
    flat: float,
    taper: float,
) -> np.ndarray:
    """rfft2 multiplier, kx >= 0, of G_T(r) window(r) summed over its periodic images on a PlaneGrid's box.

    The images' sum is even along x and y: it is evaluated on the quadrant x, y >= 0.

    Args:
        grid: Plane grid whose box is the period.
        speed: Most probable speed u > 0, m/s.
        rate: Event rate gamma > 0, s^-1.
        flight_time: Shortest long flight time T, s.
        flat: Radius up to which the window is 1, m.
        taper: Roll-off width of the window, m.

    Returns:
        Rows 0 to n_x // 2 of the multiplier of shape ``rfft2`` of the box, s.
    """
    # imported here, not at the top (as integrate in kernel): keeps scipy.interpolate off the package import
    from scipy import interpolate

    reach = flat + taper
    radii = np.linspace(0.0, reach, KERNEL_PROFILE_NODES)
    profile = interpolate.CubicSpline(
        radii,
        long_flight_kernel(radii, speed, rate, flight_time)
        * _kernel_window(radii, flat, taper),
    )
    steps = (_spacing(grid.x), _spacing(grid.y))
    rows, columns = grid.box_shape
    offsets = [
        np.arange(n // 2 + 1) * h for n, h in zip(grid.box_shape, steps, strict=True)
    ]
    periods = [n * h for n, h in zip(grid.box_shape, steps, strict=True)]
    quadrant = np.zeros([offset.size for offset in offsets])
    # the images at +1 lie beyond the period, 4R + taper or more (check_plane_box), out of reach
    for shift_x, shift_y in itertools.product((-1, 0), repeat=2):
        distance = np.hypot(
            offsets[0][:, None] + shift_x * periods[0],
            offsets[1][None, :] + shift_y * periods[1],
        )
        inside = distance < reach
        quadrant[inside] += profile(distance[inside])
    kernel = _mirrored(_mirrored(quadrant, rows).T, columns).T
    return steps[0] * steps[1] * np.fft.rfft2(kernel).real[: rows // 2 + 1]


def _cell_multiplier(
    grid: "PlaneGrid", speed: float, rate: float, cell_radius: float
) -> np.ndarray:
    """Multiplier of a PlaneGrid for a cell of radius R: G up to the distance 2R, 0 from 2R + taper.

    Args:
        grid: Plane grid.
        speed: Most probable speed u > 0, m/s.
        rate: Event rate gamma > 0, s^-1.
        cell_radius: Inner cell radius R, m, finite.

    Returns:
        Multiplier, s, of shape ``rfft2`` of the box.
    """
    flat, taper = 2 * cell_radius, KERNEL_TAPER * cell_radius
    flight_time = flat / (SHORT_FLIGHT_REACH * speed)
    rows = grid.box_shape[0]
    wavenumber = grid.wavenumber()[: rows // 2 + 1]
    short = kernel_multiplier(wavenumber, speed, rate) - long_flight_multiplier(
        wavenumber, speed, rate, flight_time
    )
    long = _windowed_long_flight_multiplier(grid, speed, rate, flight_time, flat, taper)
    # mirrored: even to the bit in kx, as the CUDA and Metal slabs need (native._check_even); rfft2 rounds kx and -kx apart
    return _mirrored(short + long, rows)


def _check_rate(rate: float) -> None:
    """Raise ValueError unless the event rate gamma is positive (G~(0) = 1/gamma)."""
    if not rate > 0:
        raise ValueError(f"event rate must be positive, got {rate}")


def _rfft_convolve(field, multiplier) -> Array:
    """Periodic convolution over the last two axes, as a real multiplier on the rfft2 grid."""
    shape = field.shape[-2:]
    return jnp.fft.irfft2(jnp.fft.rfft2(field) * multiplier, s=shape)


def _compressed(dense: np.ndarray) -> tree_util.Partial:
    """Convolution field (..., n) -> C field, C compressed to CONVOLUTION_RTOL."""
    return tree_util.Partial(
        hierarchical.product,
        matrix=tree_util.tree_map(
            jnp.asarray, hierarchical.compress(dense, CONVOLUTION_RTOL)
        ),
    )


def _bessel_weights(grid: "RadialGrid") -> np.ndarray:
    """Weights w_n of int_0^inf f(r) r dr = sum_n w_n f(r_n) on the QDHT nodes, m^2.

    w_n = 2 / (S J1(j_n))^2 with S = j_(N+1) / R_max: exact for f entire of exponential type
    below 2 S, such as the band-limited interpolant of the nodes times J0(k r) for k <= S
    (Frappier & Olivier, Math. Comp. 60, 303 (1993), https://doi.org/10.1090/S0025-5718-1993-1149290-5,
    alpha = 0).
    """
    band = _band(grid)
    return 2 * (grid.to_spectral / (grid.radius_max * band)) ** 2


def _band(grid: "RadialGrid") -> float:
    """Band S = j_(N+1) / R_max of a radial grid, rad/m: its nodes are r_n = j_n / S."""
    return float(grid.k[0] / grid.r[0] * grid.radius_max)


def _long_flight_quadrature(
    radius_max: float, length: float, reach: float, band: float
) -> tuple[np.ndarray, np.ndarray]:
    """Nodes k and weights of the long-flight quadrature over [0, min(LONG_FLIGHT_CUTOFF / (u T), S)].

    Uniform Gauss-Legendre panels of at most LONG_FLIGHT_PANEL_PERIODS periods pi / R_max; the
    first is cut into panels halving toward k = 0 until one ends below
    1 / (LONG_FLIGHT_GRADING l).

    Args:
        radius_max: Grid radius R_max, m.
        length: Transport length l = u / gamma, m.
        reach: Width u T of the shortest long flight, m.
        band: Band S of the grid, rad/m: the nodes hold no k above it.

    Returns:
        Nodes k, rad/m, and weights, rad/m, (M,) each.
    """
    top = min(LONG_FLIGHT_CUTOFF / reach, band)
    width = LONG_FLIGHT_PANEL_PERIODS * math.pi / radius_max
    uniform = np.linspace(0.0, top, math.ceil(top / width) + 1)[1:]
    halvings = max(0, math.ceil(math.log2(uniform[0] * length * LONG_FLIGHT_GRADING)))
    graded = uniform[0] * 2.0 ** -np.arange(halvings, 0, -1)
    edges = np.concatenate(([0.0], graded, uniform))
    abscissae, weights = np.polynomial.legendre.leggauss(LONG_FLIGHT_PANEL_NODES)
    lower, upper = edges[:-1, None], edges[1:, None]
    nodes = (lower + upper) / 2 + (upper - lower) / 2 * abscissae
    return nodes.ravel(), ((upper - lower) / 2 * weights).ravel()


def _long_flight_matrix(
    grid: "RadialGrid", speed: float, rate: float, reach: float
) -> np.ndarray:
    """Convolution with the flights longer than T = reach / u, as an n x n matrix in free space.

    (G_T * f)(r_i) = (1 / 2 pi) int_0^inf G~_T(k) F(k) J0(k r_i) k dk with
    F(k) = 2 pi int_0^inf f(r) J0(k r) r dr, the k integral by _long_flight_quadrature, F by
    _bessel_weights: exact for the band-limited interpolant of the nodes, up to the quadrature
    over k, with no continuation beyond R_max.

    Args:
        grid: Radial grid.
        speed: Most probable speed u, m/s.
        rate: Event rate gamma > 0, s^-1.
        reach: Width u T of the shortest long flight, m, > 0.

    Returns:
        The matrix C_T, s: (G_T * f)(r_i) = sum_n C_T[i, n] f(r_n).
    """
    if speed == 0.0:  # no flight leaves its node: G is local, all of it on the QDHT
        return np.zeros((grid.r.size, grid.r.size))
    wavenumber, weight = _long_flight_quadrature(
        grid.radius_max, speed / rate, reach, _band(grid)
    )
    bessel = special.j0(np.outer(grid.r, wavenumber))
    spectral = (
        weight
        * wavenumber
        * long_flight_multiplier(wavenumber, speed, rate, reach / speed)
    )
    return (bessel * spectral) @ (bessel * _bessel_weights(grid)[:, None]).T


def _convolution_matrix(
    matrix: np.ndarray, to_spectral: np.ndarray, multiplier: np.ndarray
) -> np.ndarray:
    """Radial convolution as one matrix C = diag(J/R) T diag(m) T diag(R/J): G * f = C f."""
    return ((matrix * multiplier) @ matrix) * (
        to_spectral[None, :] / to_spectral[:, None]
    )


@dataclass(frozen=True)
class PlaneGrid:
    """Caller (x, y) window embedded in a periodic box that contains the cell.

    The cell axis is at x = y = 0; the window is a uniform grid, indexed [i_x, i_y].

    Attributes:
        x: Window x coordinates, m, (n_x,).
        y: Window y coordinates, m, (n_y,).
        box_shape: Box size in pixels, >= the window.
        offset: Box index of the window's first pixel, per axis.
    """

    x: np.ndarray
    y: np.ndarray
    box_shape: tuple[int, int]
    offset: tuple[int, int]

    def box_axes(self) -> tuple[np.ndarray, np.ndarray]:
        """Box coordinates along x and y, m."""
        return _box_axis(self.x, self.box_shape[0], self.offset[0]), _box_axis(
            self.y, self.box_shape[1], self.offset[1]
        )

    def radius(self) -> np.ndarray:
        """Distance of each box pixel from the cell axis, m."""
        bx, by = self.box_axes()
        return np.hypot(bx[:, None], by[None, :])

    def wavenumber(self) -> np.ndarray:
        """|k| on the rfft2 grid of the box, rad/m."""
        kx = 2 * math.pi * np.fft.fftfreq(self.box_shape[0], _spacing(self.x))
        ky = 2 * math.pi * np.fft.rfftfreq(self.box_shape[1], _spacing(self.y))
        return np.hypot(kx[:, None], ky[None, :])

    def convolver(self, multiplier: np.ndarray) -> tree_util.Partial:
        """Convolution field ``(..., *box_shape)`` -> G * field, for this grid's Fourier multiplier."""
        return tree_util.Partial(_rfft_convolve, multiplier=jnp.asarray(multiplier))

    def ballistic_convolver(
        self, speed: float, rate: float, cell_radius: float
    ) -> tree_util.Partial:
        """Convolution field ``(..., *box_shape)`` -> G * field with the ballistic kernel.

        Args:
            speed: Most probable speed u, m/s.
            rate: Event rate gamma > 0, s^-1.
            cell_radius: Inner cell radius R, m, or math.inf.

        In a cell the kernel is G up to the cell diameter 2R and windowed to 0 at
        2R + KERNEL_TAPER R (short flights by their closed form, long ones by rfft2 of the
        windowed G_T), exact for fields supported in the cell and read in the cell. Without a
        wall (math.inf) or without motion it is the plain periodic multiplier.

        Raises:
            ValueError: If the box does not hold the window and the cell (check_plane_box), or
                rate is not positive.
        """
        check_plane_box(self, cell_radius)
        if math.isfinite(cell_radius) and speed > 0:
            multiplier = _cell_multiplier(self, speed, rate, cell_radius)
        else:
            multiplier = kernel_multiplier(self.wavenumber(), speed, rate)
        return self.convolver(multiplier)

    def window_shape(self) -> tuple[int, ...]:
        """Shape of the caller window."""
        return (self.x.size, self.y.size)

    def widened(self, reach: float) -> "PlaneGrid":
        """This grid's box with the window widened to hold the disk of radius reach, m, about the cell axis too."""
        axes = self.box_axes()
        spans = []
        for axis, size, offset in zip(
            axes, self.window_shape(), self.offset, strict=True
        ):
            held = np.append(
                np.flatnonzero(np.abs(axis) < reach), (offset, offset + size - 1)
            )
            spans.append(slice(int(held.min()), int(held.max()) + 1))
        x, y = (axis[span] for axis, span in zip(axes, spans, strict=True))
        return PlaneGrid(x, y, self.box_shape, (spans[0].start, spans[1].start))


def embed(window, box_shape: tuple[int, ...], offset: tuple[int, ...]) -> Array:
    """Window array ``(..., *window)`` zero-padded into the box over its trailing len(offset) axes."""
    window = jnp.asarray(window)
    n_grid = len(offset)
    pad = [(0, 0)] * (window.ndim - n_grid) + [
        (o, b - o - n)
        for o, b, n in zip(offset, box_shape, window.shape[-n_grid:], strict=True)
    ]
    return jnp.pad(window, pad)


def crop(box, window_shape: tuple[int, ...], offset: tuple[int, ...]) -> Array:
    """Window part ``(..., *window)`` of a box array ``(..., *box)`` over its trailing len(offset) axes."""
    index = tuple(slice(o, o + n) for o, n in zip(offset, window_shape, strict=True))
    return box[(Ellipsis, *index)]


def _spacing(axis: np.ndarray) -> float:
    """Uniform spacing of a coordinate axis, m."""
    return float(axis[1] - axis[0])


def _box_axis(axis: np.ndarray, size: int, offset: int) -> np.ndarray:
    """Coordinates of a box axis that holds the window axis at index offset."""
    return axis[0] + (np.arange(size) - offset) * _spacing(axis)


def _box_layout(axis: np.ndarray, cell_radius: float) -> tuple[int, int]:
    """Box size and window offset along one axis.

    Without a wall the window is the periodic box. With one, the cell axis 0 sits within half a
    pixel of the box centre (size - 1) / 2, and the box, counting each pixel's width, reaches
    max(R (1 + BOX_MARGIN), |window|) on both sides. The size is the cheapest such one by
    _fast_size.
    """
    if math.isfinite(cell_radius):
        spacing = _spacing(axis)
        reach = max(cell_radius * (1 + BOX_MARGIN), abs(axis[0]), abs(axis[-1]))
        size = _fast_size(math.ceil(2 * reach / spacing))
        while not _covers(_box_axis(axis, size, _centred_offset(axis, size)), reach):
            size = _fast_size(size + 1)
        return size, _centred_offset(axis, size)
    else:
        return axis.size, 0


def _fast_size(minimum: int) -> int:
    """The 5-smooth box size n in [minimum, 2 minimum] (a power of 2 is one) of least _fft_cost.

    5-smooth because rfft2 + irfft2 of 184 fields takes 54 ms at 298^2 (2 x 149) and 12 ms at
    300^2; by cost because an odd size costs 1.4 x per point, so 1152 = 2^7 3^2 replaces
    1125 = 3^2 5^3.
    """
    sizes = (
        n
        for n in range(minimum, 2 * minimum + 1)
        if fft.next_fast_len(n, real=True) == n
    )
    return min(sizes, key=_fft_cost)


def _fft_cost(n: int) -> float:
    """Modelled time of one slab convolution (g = 5) on an n^2 box with FFTW on both axes, ns."""
    return n * n * (FFT_LEVEL_NS * math.log2(n) + FFT_ODD_NS * (n % 2))


def _centred_offset(axis: np.ndarray, size: int) -> int:
    """Window offset that puts the coordinate 0 nearest the centre (size - 1) / 2 of the box.

    A tie (the offset is x.5: even axis size, odd box size) rounds half to even, also when the
    rounding of an arange or linspace axis moves it off x.5, by up to
    TIE_ULPS eps (first^2 + |position|) pixels, first = axis[0] / spacing. Any other offset is
    rounded as is; on an axis uniform only to AXIS_RTOL a near-tie may round either way, which
    moves the box by one pixel.
    """
    first = float(axis[0]) / _spacing(axis)
    position = first + (size - 1) / 2
    half = math.floor(position) + 0.5
    band = TIE_ULPS * np.finfo(float).eps * (first * first + abs(position))
    # the side of a tie must not depend on the rounding of the axis
    if abs(position - half) <= band:
        return round(half)
    else:
        return round(position)


def _covers(box_axis: np.ndarray, reach: float) -> bool:
    """Whether the box pixels, each spacing wide, cover [-reach, reach] (to AXIS_RTOL)."""
    half_pixel = _spacing(box_axis) / 2
    slack = AXIS_RTOL * reach
    return bool(
        box_axis[0] - half_pixel <= -reach + slack
        and box_axis[-1] + half_pixel >= reach - slack
    )


def check_plane_box(grid: "PlaneGrid", cell_radius: float) -> None:
    """Raise ValueError unless the window lies in the box and the box holds the cell.

    Counting each pixel's width, the box must reach R (1 + BOX_MARGIN) on both sides of the cell
    axis 0 along x and y.

    Args:
        grid: Plane grid.
        cell_radius: Inner cell radius R, m, or math.inf (no wall: only the window is checked).

    Raises:
        ValueError: If the window leaves the box or the box does not hold the cell with BOX_MARGIN.
    """
    reach = cell_radius * (1 + BOX_MARGIN)
    for axis, box, size, offset in zip(
        (grid.x, grid.y), grid.box_axes(), grid.box_shape, grid.offset, strict=True
    ):
        if offset < 0 or offset + axis.size > size:
            raise ValueError(
                f"window of {axis.size} pixels at offset {offset} leaves the box of {size}"
            )
        elif math.isfinite(cell_radius) and not _covers(box, reach):
            raise ValueError(
                f"box [{box[0]:.4g}, {box[-1]:.4g}] m does not hold the cell of radius "
                f"{cell_radius:.4g} m with margin {BOX_MARGIN}; build the grid with this radius"
            )


def _uniform_axis(axis: np.ndarray) -> np.ndarray:
    """A grid axis in float64, after checking that it is uniform.

    float64 and integer axes must be uniform to AXIS_RTOL and are kept as given. float32 axes
    (NLSE's) are allowed their rounding, AXIS_ULPS eps max|x| per step, and are rebuilt from
    their end points so that the grid does not inherit it.

    Args:
        axis: Increasing coordinates, m; float64, float32 or integer, 1D.

    Returns:
        The axis in float64.

    Raises:
        ValueError: Unless the axis is 1D, real (float32, float64 or integer), with >= 2 points,
            uniformly spaced and increasing.
    """
    axis = np.asarray(axis)
    if axis.dtype not in (np.float32, np.float64) and not np.issubdtype(
        axis.dtype, np.integer
    ):
        raise ValueError(
            f"grid axes must be float32, float64 or integer, not {axis.dtype}"
        )
    coords = axis.astype(float)
    steps = np.diff(coords) if axis.ndim == AXIS_NDIM else np.zeros(0)
    if axis.ndim != AXIS_NDIM or axis.size < MIN_AXIS_POINTS or np.any(steps <= 0):
        raise ValueError(
            "grid axes must be uniform, increasing, with at least 2 points"
        )
    rounding = (
        AXIS_ULPS * np.finfo(np.float32).eps * np.max(np.abs(coords))
        if axis.dtype == np.float32
        else 0.0
    )
    step = (coords[-1] - coords[0]) / (axis.size - 1)
    if not np.max(np.abs(steps - step)) <= AXIS_RTOL * step + rounding:  # NaN fails
        raise ValueError(
            "grid axes must be uniform, increasing, with at least 2 points"
        )
    elif axis.dtype == np.float32:
        return np.linspace(coords[0], coords[-1], axis.size)
    else:
        return coords


def plane_grid(x: np.ndarray, y: np.ndarray, cell_radius: float) -> PlaneGrid:
    """PlaneGrid for an (x, y) window, in a box centred on the cell axis that holds the cell.

    The box is centred on x = y = 0, wherever the window lies, and covers both the window and the
    disk of radius R (1 + BOX_MARGIN). An infinite cell_radius (no wall) keeps the window as the
    periodic box.

    Args:
        x: Window x coordinates, m.
        y: Window y coordinates, m.
        cell_radius: Inner radius of the cell, m, or math.inf.

    Returns:
        The PlaneGrid.

    Raises:
        ValueError: If an axis is not uniform, or if the box does not hold the window and the cell.
    """
    x, y = _uniform_axis(x), _uniform_axis(y)
    (box_x, offset_x), (box_y, offset_y) = (
        _box_layout(x, cell_radius),
        _box_layout(y, cell_radius),
    )
    grid = PlaneGrid(x, y, (box_x, box_y), (offset_x, offset_y))
    check_plane_box(grid, cell_radius)
    return grid


@dataclass(frozen=True)
class RadialGrid:
    """QDHT grid of order 0 for round beams: f(r) on r_n = j_n R / j_{N+1}, zero beyond R.

    Attributes:
        radius_max: R, m.
        r: Nodes r_n, m, (n,).
        k: Spectral nodes k_m = j_m / R, rad/m, (n,).
        matrix: Symmetric QDHT matrix T, (n, n); T @ T = identity up to the QDHT error.
        to_spectral: R / |J1(j_n)|, the scaling of f before T, (n,).
    """

    radius_max: float
    r: np.ndarray
    k: np.ndarray
    matrix: np.ndarray
    to_spectral: np.ndarray

    def radius(self) -> np.ndarray:
        """Node radii, m."""
        return self.r

    def wavenumber(self) -> np.ndarray:
        """Spectral nodes |k|, rad/m."""
        return self.k

    def convolver(self, multiplier: np.ndarray) -> tree_util.Partial:
        """Convolution field (..., n) -> G * field, for this grid's Fourier multiplier.

        The QDHT, the multiplier and the inverse QDHT are merged into one matrix, compressed
        to CONVOLUTION_RTOL.

        Raises:
            ValueError: If the multiplier is not real.
        """
        if np.iscomplexobj(multiplier):
            raise ValueError("the radial convolution takes a real Fourier multiplier")
        return _compressed(
            _convolution_matrix(
                self.matrix, self.to_spectral, np.asarray(multiplier, dtype=float)
            )
        )

    def ballistic_convolver(
        self, speed: float, rate: float, cell_radius: float
    ) -> tree_util.Partial:
        """Convolution field (..., n) -> G * field with the ballistic kernel, in a cell of radius R.

        The QDHT convolves the field's continuation beyond R_max (convolver), so it takes only
        the flights shorter than T = (R_max - R) / (SHORT_FLIGHT_REACH u): from r < R they reach
        R_max through a Gaussian tail of exp(-SHORT_FLIGHT_REACH^2). The longer flights spread
        over u T or more, so their multiplier long_flight_multiplier falls as
        exp(-(k u T / 2)^2): they are integrated over k in free space (_long_flight_matrix).
        For a field that vanishes beyond R the sum is G * field at every node r < R, whatever
        u / gamma; at nodes beyond R the short flights see the continuation. The sum is
        compressed to CONVOLUTION_RTOL.

        Args:
            speed: Most probable speed u, m/s; 0 is local, G * f = f / gamma.
            rate: Event rate gamma > 0, s^-1.
            cell_radius: Inner cell radius R, m.

        Raises:
            ValueError: If the grid does not reach beyond the cell radius (check_radial_grid),
                or rate is not positive.
        """
        check_radial_grid(self, cell_radius)
        reach = (self.radius_max - cell_radius) / SHORT_FLIGHT_REACH
        flight_time = reach / speed if speed > 0 else math.inf
        short = kernel_multiplier(self.k, speed, rate) - long_flight_multiplier(
            self.k, speed, rate, flight_time
        )
        return _compressed(
            _convolution_matrix(self.matrix, self.to_spectral, short)
            + _long_flight_matrix(self, speed, rate, reach)
        )

    def window_shape(self) -> tuple[int, ...]:
        """The radial grid is its own window: (n,)."""
        return (self.r.size,)

    @property
    def box_shape(self) -> tuple[int, ...]:
        """The radial grid is its own box: (n,)."""
        return (self.r.size,)

    @property
    def offset(self) -> tuple[int, ...]:
        """Window offset in the box: (0,)."""
        return (0,)


def check_radial_grid(grid: RadialGrid, cell_radius: float) -> None:
    """Raise ValueError unless the radial grid reaches beyond the cell wall, R_max > R.

    Args:
        grid: Radial grid.
        cell_radius: Inner cell radius R, m.

    Raises:
        ValueError: If R_max <= R, or R is infinite (a radial grid needs a wall).
    """
    if not grid.radius_max > cell_radius:
        raise ValueError(
            f"radial grid radius {grid.radius_max:.4g} m must reach beyond the cell radius "
            f"{cell_radius:.4g} m"
        )


def radial_grid(n_points: int, radius_max: float) -> RadialGrid:
    """QDHT grid with n_points nodes on [0, radius_max] (Guizar-Sicairos 2004 eqs. 9-17).

    Args:
        n_points: Number of nodes.
        radius_max: Radius R beyond which fields vanish, m.

    Returns:
        The RadialGrid.
    """
    zeros = special.jn_zeros(0, n_points + 1)
    roots, last = zeros[:-1], zeros[-1]
    j1 = np.abs(special.j1(roots))
    matrix = 2 * special.j0(np.outer(roots, roots) / last) / (np.outer(j1, j1) * last)
    return RadialGrid(
        radius_max=radius_max,
        r=roots * radius_max / last,
        k=roots / radius_max,
        matrix=matrix,
        to_spectral=radius_max / j1,
    )


class AzimuthalMean(NamedTuple):
    """Means of a plane window's field over whole circles about the cell axis, at the nodes of a radial grid (azimuthal_mean).

    Attributes:
        projection: Sums over the window's pixels of the field times each spline of r, sparse, (n_splines, n_pixels).
        nodes: Values at the radial nodes from those sums, (n_r, n_splines).
    """

    projection: sparse.csr_array
    nodes: np.ndarray

    def __call__(self, fields: np.ndarray) -> np.ndarray:
        """The means of fields >= 0, (..., *window) -> (..., n_r), kept between 0 and each field's maximum."""
        flat = fields.reshape(-1, self.projection.shape[1])
        means = self.nodes @ (self.projection @ flat.T)
        bounded = np.clip(means, 0.0, flat.max(axis=1))
        return bounded.T.reshape(*fields.shape[:-WINDOW_NDIM], len(self.nodes))


def azimuthal_mean(
    grid: PlaneGrid, radial: RadialGrid, cell_radius: float
) -> AzimuthalMean:
    """The AzimuthalMean of a plane window at the nodes of a radial grid, 0 at those beyond the wall.

    The mean is the least-squares fit of an even cubic spline in r, its knots one pixel apart, to every
    pixel of the box inside the cell. A pixel that the window lacks counts as dark, so that a circle
    that leaves the window is divided by its whole length. The splines sum to 1: the fit has the
    window's power, summed over the lattice's pixels.

    Args:
        grid: The plane grid, whose box holds the cell.
        radial: The radial grid.
        cell_radius: Inner cell radius R, m, finite.

    Returns:
        The AzimuthalMean.
    """
    count = max(1, int(cell_radius / max(_spacing(grid.x), _spacing(grid.y))))
    splines = _even_splines(grid.radius().ravel(), cell_radius, count)
    window = np.zeros(grid.box_shape, dtype=bool)
    crop(window, grid.window_shape(), grid.offset)[...] = True
    at_nodes = _even_splines(radial.r, cell_radius, count)
    gram = (splines @ splines.T).toarray()
    return AzimuthalMean(
        splines[:, np.flatnonzero(window)],
        at_nodes.T @ np.linalg.pinv(gram, hermitian=True),
    )


def _even_splines(radius: np.ndarray, reach: float, count: int) -> sparse.csr_array:
    """The cubic B-splines on count equal intervals of [0, reach], folded about r = 0, at each radius: (count + 2, n); 0 from reach on."""
    inside = np.flatnonzero(radius < reach)
    place = radius[inside] * (count / reach)
    interval = np.minimum(place.astype(int), count - 1)
    values = CUBIC_SPLINE @ (place - interval) ** np.arange(len(CUBIC_SPLINE))[:, None]
    splines = np.abs(interval + np.arange(-1, len(CUBIC_SPLINE) - 1)[:, None])
    return sparse.csr_array(
        (values.ravel(), (splines.ravel(), np.tile(inside, len(CUBIC_SPLINE)))),
        shape=(count + 2, radius.size),
    )
