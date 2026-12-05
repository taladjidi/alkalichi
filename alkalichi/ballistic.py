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
hierarchical low-rank form (alkalichi.hierarchical).
"""

import functools
import math
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jax import Array, tree_util
from scipy import fft, special

from alkalichi import hierarchical

KERNEL_QUAD_RTOL = 1e-12  # relative accuracy asked of scipy quad for G(r); far below the 1e-5 to 1e-6 tolerance of the tests that use it
AXIS_NDIM = 1  # a grid axis is a 1D array
MIN_AXIS_POINTS = 2  # points; a uniform step needs two
AXIS_RTOL = 1e-9  # relative rounding allowed on grid coordinates and steps; float64 linspace/arange steps agree to ~1e-15
TIE_ULPS = 16.0  # tie band of _centred_offset, in eps (first^2 + |position|) pixels: x[0] / dx of an arange or linspace axis rounds by <= 2 eps first^2 (measured, |first| 0.5 to 1e6 pixels), adding (size - 1) / 2 by eps |position| / 2
AXIS_ULPS = 4.0  # step rounding allowed on a float32 axis, in eps(dtype) max|x|: each coordinate rounds by <= eps max|x| / 2, a step by <= eps max|x|
CONVOLUTION_RTOL = 1e-12  # ||C - C_H||_F / ||C||_F of the hierarchical radial convolution matrix; G * f then differs from the dense QDHT by <= 3.4e-12 of max|G * f| on random fields and 9.4e-13 on the slab solver's fields, n = 1024-4096 (measured); at 1e-14 the rounding of C sets the ranks (529 at n = 2048)
BOX_MARGIN = 0.1  # fraction of the cell radius added around it in a padded plane box, 10 l at the default sigma_vc; max delta chi error vs the radial grid 2.6e-5 at 0.1 to 1.0; at sigma_vc = sigma_SE 2.2e-4 at 0.1, 6.0e-5 at 0.25 (1.44 x the pixels), 1.6e-5 at 0.5 (docs/reference/tier2-accuracy.md)
FFT_LEVEL_NS = 2.05  # ns per box point and per log2(n) of one slab convolution's FFTW transforms at n^2 (g = 5: r2c and c2r rows, c2c column bands), fit with FFT_ODD_NS over the 5- and 7-smooth n in [240, 1300], rms 1.8 ns; M3 Max, one thread, MEASURE plans (benchmarks/profiles/2026-12-03-cpu-levers.md)
FFT_ODD_NS = 8.5  # ns per box point added at odd n, where r2c lacks the half-length complex transform; same fit (1125: 27 ns per point measured, 1152: 20)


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

    G~(0) = 1/gamma; speed = 0 (no transport) gives 1/gamma for every k.

    Args:
        wavenumber: |k|, rad/m, any shape, non-negative.
        speed: Most probable speed u, m/s.
        rate: Event rate gamma > 0, s^-1.

    Returns:
        G~(k), same shape as wavenumber.

    Raises:
        ValueError: If rate is not positive.
    """
    _check_rate(rate)
    ku = np.asarray(wavenumber, dtype=float) * speed
    local = ku == 0.0
    safe = np.where(local, 1.0, ku)
    ballistic = math.sqrt(math.pi) / safe * special.erfcx(rate / safe)
    return np.where(local, 1.0 / rate, ballistic)


def _check_rate(rate: float) -> None:
    """Raise ValueError unless the event rate gamma is positive (G~(0) = 1/gamma)."""
    if not rate > 0:
        raise ValueError(f"event rate must be positive, got {rate}")
    else:
        pass


def _rfft_convolve(field, multiplier) -> Array:
    """Periodic convolution over the last two axes, as a real multiplier on the rfft2 grid."""
    shape = field.shape[-2:]
    return jnp.fft.irfft2(jnp.fft.rfft2(field) * multiplier, s=shape)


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

    def window_shape(self) -> tuple[int, ...]:
        """Shape of the caller window."""
        return (self.x.size, self.y.size)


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
    """Modelled FFTW time of one slab convolution (g = 5) on an n^2 box, ns."""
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
        else:
            pass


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
    else:
        pass
    coords = axis.astype(float)
    steps = np.diff(coords) if axis.ndim == AXIS_NDIM else np.zeros(0)
    if axis.ndim != AXIS_NDIM or axis.size < MIN_AXIS_POINTS or np.any(steps <= 0):
        raise ValueError(
            "grid axes must be uniform, increasing, with at least 2 points"
        )
    else:
        pass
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
        dense = _convolution_matrix(
            self.matrix, self.to_spectral, np.asarray(multiplier, dtype=float)
        )
        return tree_util.Partial(
            hierarchical.product,
            matrix=tree_util.tree_map(
                jnp.asarray, hierarchical.compress(dense, CONVOLUTION_RTOL)
            ),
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
