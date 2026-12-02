"""Tier 2: nonlocal chi(x, y) of a slab from ballistic transport of the ground populations.

Per Doppler class (v_z is kept by collisions; v_perp is independent of v_z), the ground
populations F(r) obey the BGK-closed ballistic balance F = G * [(gamma_c + S(I(r))) F + s] with
G the Skupin kernel at the velocity-randomising rate gamma_c (alkalichi.ballistic) and S, s the
local pumping (alkalichi.pumping). The cell wall re-emits thermal atoms: F = p_th outside the
disk |r| < R, which is exact for a convex cell (docs/explanation/nonlocal.md). With the field
frozen for the slab, the problem is linear in delta = F - p_th:

    delta - m G * [(gamma_c + S) delta] = m G * [m (S p_th + s)],    m = 1 on the disk,

solved by GMRES, right-preconditioned per pixel by (1 - tau S)^-1 with tau the kernel's dwell
time at the beam's scales, with the true residual checked afterwards. chi per pixel is
sum_j (readout_j . F_j) / (trace_j . F_j), as in tier 1.
"""

import functools
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, tree_util
from jax.scipy.sparse.linalg import gmres

from alkalichi.ballistic import (
    PlaneGrid,
    RadialGrid,
    check_plane_box,
    crop,
    embed,
    kernel_multiplier,
)
from alkalichi.pumping import PumpingTable, interpolate_rows, interpolation_weights

CELL_RADIUS = (
    12.7e-3  # m; assumed inner radius of a 1-inch (25.4 mm) cell, a modelling choice
)
RADIAL_WALL_MARGIN = 4.0  # mean free paths u / gamma_c a radial grid must reach beyond the wall; max delta chi error at 4 l: 6.8e-6 at w = 2.23 mm, 1.3e-4 at w = 8 mm, 5 W (docs/reference/tier2-accuracy.md)
SOLVE_TOLERANCE = 1e-6  # relative residual; delta chi error 3.7e-6 of max |delta chi| at 5 W, 2.23 mm (docs/reference/tier2-accuracy.md)
KRYLOV_DIMENSION = 30  # GMRES restart length; 26-41 matvecs reach 1e-6 on the owner regime (docs/reference/tier2-accuracy.md)
MAX_RESTARTS = 40  # GMRES outer iterations
RESIDUAL_SLACK = 10.0  # true residual may exceed the Arnoldi estimate by rounding; accept up to 10 x tolerance
PIXEL_MATRIX_AXES = 3  # leading axes (n_velocity, n_g, n_g) of a per-pixel generator, before its grid axes


@dataclass(frozen=True)
class Transport:
    """Ballistic transport of the ground populations.

    Attributes:
        speed: Most probable speed u, m/s; 0 means no transport (tier 1 per pixel).
        rate: Velocity-randomising collision rate gamma_c > 0, s^-1.
        cell_radius: Inner cell radius R, m; math.inf for no wall (plane grids only).
    """

    speed: float
    rate: float
    cell_radius: float

    def __post_init__(self) -> None:
        """Raise ValueError unless rate > 0 (G~(0) = 1/gamma_c), speed >= 0 and cell_radius > 0."""
        if not (self.rate > 0 and self.speed >= 0 and self.cell_radius > 0):
            raise ValueError(
                "need rate > 0, speed >= 0 and cell_radius > 0, got "
                f"{self.rate}, {self.speed}, {self.cell_radius}"
            )
        else:
            pass


def default_transport(
    table: PumpingTable, cell_radius: float = CELL_RADIUS
) -> Transport:
    """Transport at the table's temperature with gamma_c = R_SE (sigma_vc = sigma_SE).

    Args:
        table: Pumping table, for u and R_SE.
        cell_radius: Inner cell radius, m.

    Returns:
        The Transport.
    """
    return Transport(table.speed, table.spin_exchange_rate, cell_radius)


@dataclass(frozen=True)
class NonlocalMedium:
    """Everything of a slab solve that does not depend on the intensity map.

    Attributes:
        grid: Plane or radial grid.
        table: Local pumping table.
        transport: Transport parameters.
        convolve: G * field over the grid's trailing axes (a jax Partial).
        mask: 1 inside the cell, 0 outside, on the box.
        outside: S at I = 0 per class, (n_velocity, n_g, n_g), applied off the window.
        weight: Area weight of each box node for inner products: 1 on a plane, r on a radial grid.
        chi_zero: Total chi at I = 0 (thermal populations), uniform over the grid; complex.
    """

    grid: PlaneGrid | RadialGrid
    table: PumpingTable
    transport: Transport
    convolve: tree_util.Partial
    mask: Array
    outside: Array
    weight: Array
    chi_zero: complex

    @property
    def wavelength(self) -> float:
        """Vacuum wavelength of the line the medium was built for, m."""
        return self.table.wavelength


class SlabState(NamedTuple):
    """Solution of one slab, reusable as the next slab's initial guess.

    Attributes:
        deviation: delta = F - p_th on the box, ``(n_velocity, n_g, *box_shape)``.
        residual: True relative residual of the linear solve, the largest over the velocity classes.
    """

    deviation: Array
    residual: float


def nonlocal_medium(
    grid: PlaneGrid | RadialGrid, table: PumpingTable, transport: Transport
) -> NonlocalMedium:
    """Precompute the kernel multiplier, the cell mask and the dark-pixel generator.

    Args:
        grid: Plane grid (built with the same cell radius) or radial grid.
        table: Local pumping table.
        transport: Transport parameters.

    Returns:
        The NonlocalMedium.

    Raises:
        ValueError: If a radial grid does not reach RADIAL_WALL_MARGIN mean free paths beyond a
            finite wall, or if a plane grid's box does not hold the window and the cell.
    """
    _check_grid(grid, transport)
    radius = grid.radius()
    multiplier = kernel_multiplier(grid.wavenumber(), transport.speed, transport.rate)
    return NonlocalMedium(
        grid=grid,
        table=table,
        transport=transport,
        convolve=grid.convolver(multiplier),
        mask=jnp.asarray(radius < transport.cell_radius, dtype=float),
        outside=jnp.asarray(table.generator[0]),
        weight=jnp.asarray(
            radius if isinstance(grid, RadialGrid) else np.ones_like(radius)
        ),
        chi_zero=_chi_zero(table),
    )


def _chi_zero(table: PumpingTable) -> complex:
    """Total chi at I = 0: the slab solve has zero right-hand side, so populations stay thermal."""
    thermal = jnp.asarray(table.thermal)
    zero = jnp.zeros((table.n_velocity, thermal.size))
    return complex(
        _chi(zero, thermal, jnp.asarray(table.readout[0]), jnp.asarray(table.trace[0]))
    )


def _check_grid(grid: PlaneGrid | RadialGrid, transport: Transport) -> None:
    """Raise ValueError unless the grid holds the cell of the transport (see nonlocal_medium)."""
    if isinstance(grid, RadialGrid):
        reach = (
            transport.cell_radius
            + RADIAL_WALL_MARGIN * transport.speed / transport.rate
        )
        if not reach <= grid.radius_max:
            raise ValueError(
                f"radial grid radius {grid.radius_max:.4g} m must reach beyond the cell radius "
                f"{transport.cell_radius:.4g} m by {RADIAL_WALL_MARGIN} mean free paths "
                f"(to {reach:.4g} m)"
            )
        else:
            pass
    else:
        check_plane_box(grid, transport.cell_radius)


def _move_grid_last(values: Array, n_grid: int) -> Array:
    """(*grid, n_v, ...) -> (n_v, ..., *grid)."""
    return jnp.moveaxis(values, tuple(range(n_grid)), tuple(range(-n_grid, 0)))


def _apply_generator(generator: Array, populations: Array) -> Array:
    """Per-pixel S F: generator (n_v, g, h, *grid), populations (n_v, h, *grid) -> (n_v, g, *grid)."""
    return jnp.einsum("vgh...,vh...->vg...", generator, populations)


def _apply_outside(outside: Array, populations: Array) -> Array:
    """Uniform S0 F: outside (n_v, g, h), populations (n_v, h, *box) -> (n_v, g, *box)."""
    return jnp.einsum("vgh,vh...->vg...", outside, populations)


def _apply_pixels(
    window_matrices, outside_matrix, field, window_shape, offset
) -> Array:
    """Per-pixel matrices on the box: window_matrices on the window pixels, outside_matrix elsewhere."""
    window = crop(field, window_shape, offset)
    correction = _apply_generator(window_matrices, window) - _apply_outside(
        outside_matrix, window
    )
    return _apply_outside(outside_matrix, field) + embed(
        correction, field.shape[-len(offset) :], offset
    )


def _operator(
    deviation, convolve, mask, generator, outside, rate, window_shape, offset
) -> Array:
    """A delta = delta - m G * [(gamma_c + S) delta]."""
    pumped = rate * deviation + _apply_pixels(
        generator, outside, deviation, window_shape, offset
    )
    return deviation - mask * convolve(pumped)


def _preconditioned(
    field, preconditioner, preconditioner_outside, window_shape, offset, **operator
) -> Array:
    """A M y, with the per-pixel right preconditioner M = (1 - tau S)^-1."""
    return _operator(
        _apply_pixels(
            preconditioner, preconditioner_outside, field, window_shape, offset
        ),
        window_shape=window_shape,
        offset=offset,
        **operator,
    )


def _dwell_time(intensity, convolve, weight) -> Array:
    """Dwell time tau = <I, G * I> / <I, I>, s: G~ at the beam scales; 0 for I = 0.

    It is G~ averaged over |I~(k)|^2 (Parseval): 1/gamma_c for a wide beam, ~ w / u for a narrow.
    """
    norm = jnp.sum(weight * intensity * intensity)
    spread = jnp.sum(weight * intensity * convolve(intensity))
    return jnp.where(norm > 0, spread / jnp.where(norm > 0, norm, 1.0), 0.0)


def _pixel_inverse(generator, tau) -> Array:
    """(1 - tau S)^-1 per class and pixel; generator (n_v, g, h, *grid) -> same layout."""
    n_grid = generator.ndim - PIXEL_MATRIX_AXES
    matrices = jnp.moveaxis(generator, (1, 2), (-2, -1))
    inverse = jnp.linalg.inv(jnp.eye(generator.shape[1]) - tau * matrices)
    return jnp.moveaxis(inverse, (-2, -1), (1, 2)) if n_grid else inverse


@functools.partial(jax.jit, static_argnames=("window_shape", "box_shape", "offset"))
def _slab_data(
    intensity,
    nodes,
    generator,
    readout,
    trace,
    thermal,
    convolve,
    mask,
    weight,
    window_shape,
    box_shape,
    offset,
):
    """Per-pixel generator, readout and trace on the window; right-hand side; dwell time.

    The drive S p_th + s equals (S - S0) p_th because the dark cell is stationary
    (S0 p_th + s = 0); this form is exactly zero in the dark, free of rounding.
    """
    n_grid = len(offset)
    index, weight_node = interpolation_weights(nodes, intensity)
    pixel_generator = _move_grid_last(
        interpolate_rows(generator, index, weight_node), n_grid
    )
    pixel_readout = _move_grid_last(
        interpolate_rows(readout, index, weight_node), n_grid
    )
    pixel_trace = _move_grid_last(interpolate_rows(trace, index, weight_node), n_grid)
    thermal_window = jnp.broadcast_to(
        thermal[None, :, *([None] * n_grid)], pixel_trace.shape
    )
    dark = generator[0][..., *([None] * n_grid)]
    drive = _apply_generator(pixel_generator - dark, thermal_window)
    window_mask = crop(mask, window_shape, offset)
    rhs = mask * convolve(embed(window_mask * drive, box_shape, offset))
    tau = _dwell_time(
        embed(window_mask * intensity, box_shape, offset), convolve, weight
    )
    return pixel_generator, pixel_readout, pixel_trace, rhs, tau


def _solve_class(
    rhs,
    initial,
    generator,
    outside,
    tolerance,
    tau,
    convolve,
    mask,
    rate,
    window_shape,
    offset,
    restart,
    maxiter,
):
    """Right-preconditioned GMRES for the delta of the classes in the leading axis.

    GMRES solves A M y = b with M = (1 - tau S)^-1 per pixel, so its residual is the true one;
    delta = M y, and the warm start is y0 = (1 - tau S) delta0. The system is solved for
    rhs / |rhs|: jax GMRES drops Krylov vectors below an absolute threshold, which would leave
    a class with a rounding-level drive unsolved. A zero right-hand side gives delta = 0 and
    residual 0.
    """
    norm = jnp.linalg.norm(rhs)
    dark = norm == 0
    scale = jnp.where(dark, 1.0, norm)
    common = {
        "convolve": convolve,
        "mask": mask,
        "generator": generator,
        "outside": outside,
        "rate": rate,
        "window_shape": window_shape,
        "offset": offset,
    }
    preconditioner = _pixel_inverse(generator, tau)
    preconditioner_outside = _pixel_inverse(outside, tau)
    system = tree_util.Partial(
        _preconditioned,
        preconditioner=preconditioner,
        preconditioner_outside=preconditioner_outside,
        **common,
    )
    start = initial - tau * _apply_pixels(
        generator, outside, initial, window_shape, offset
    )
    preconditioned, _ = gmres(
        system,
        rhs / scale,
        x0=start / scale,
        tol=tolerance,
        atol=0.0,
        restart=restart,
        maxiter=maxiter,
        solve_method="incremental",
    )
    solution = scale * _apply_pixels(
        preconditioner, preconditioner_outside, preconditioned, window_shape, offset
    )
    error = jnp.linalg.norm(_operator(solution, **common) - rhs)
    return jnp.where(dark, 0.0, solution), jnp.where(dark, 0.0, error / scale)


@functools.partial(
    jax.jit, static_argnames=("window_shape", "offset", "restart", "maxiter")
)
def _solve(
    rhs,
    initial,
    tolerance,
    tau,
    convolve,
    mask,
    generator,
    outside,
    rate,
    window_shape,
    offset,
    restart,
    maxiter,
):
    """Solve delta one velocity class at a time; return it and the largest class residual.

    The operator does not couple the classes, so each gets its own GMRES: the Krylov basis
    holds one class instead of all (5x less peak memory at 23 classes and no slower,
    benchmarks/README.md) and every class meets the tolerance on its own.
    """
    solve = functools.partial(
        _solve_class,
        tolerance=tolerance,
        tau=tau,
        convolve=convolve,
        mask=mask,
        rate=rate,
        window_shape=window_shape,
        offset=offset,
        restart=restart,
        maxiter=maxiter,
    )
    solution, residual = jax.lax.map(
        lambda fields: solve(*fields),
        (rhs[:, None], initial[:, None], generator[:, None], outside[:, None]),
    )
    return solution[:, 0], jnp.max(residual)


@jax.jit
def _chi(deviation_window, thermal, readout, trace) -> Array:
    """Susceptibility sum_j (readout_j . F_j) / (trace_j . F_j), F = p_th + delta; arrays (n_v, g, *grid)."""
    populations = (
        deviation_window + thermal[None, :, *([None] * (deviation_window.ndim - 2))]
    )
    return jnp.sum(
        jnp.sum(readout * populations, axis=1) / jnp.sum(trace * populations, axis=1),
        axis=0,
    )


def chi_map(
    medium: NonlocalMedium,
    intensity,
    initial: SlabState | None = None,
    tolerance: float = SOLVE_TOLERANCE,
) -> tuple[Array, SlabState]:
    """Nonlocal susceptibility of one slab for a frozen intensity map.

    Args:
        medium: Precomputed medium.
        intensity: I on the grid window, W/m^2: (n_x, n_y) on a plane grid, (n,) on a radial grid.
            Pixels outside the cell use the thermal populations (no vapour there physically).
        initial: Previous slab's state, as the GMRES initial guess; None starts from delta = 0.
        tolerance: Relative residual of the linear solve.

    Returns:
        chi on the window, complex, the intensity's shape; and the SlabState.

    Raises:
        ValueError: If the intensity does not have the window's shape, or the initial state
            the medium's.
        RuntimeError: If GMRES does not reach RESIDUAL_SLACK x tolerance.
    """
    grid, table = medium.grid, medium.table
    window_shape = grid.window_shape()
    box_shape = tuple(grid.box_shape)
    offset = tuple(grid.offset)
    intensity = jnp.asarray(intensity, dtype=float)
    if intensity.shape != window_shape:
        raise ValueError(
            f"intensity shape {intensity.shape} differs from the window {window_shape}"
        )
    else:
        pass
    thermal = jnp.asarray(table.thermal)
    generator, readout, trace, rhs, tau = _slab_data(
        intensity,
        jnp.asarray(table.intensities),
        jnp.asarray(table.generator),
        jnp.asarray(table.readout),
        jnp.asarray(table.trace),
        thermal,
        medium.convolve,
        medium.mask,
        medium.weight,
        window_shape,
        box_shape,
        offset,
    )
    if initial is None:
        guess = jnp.zeros_like(rhs)
    elif initial.deviation.shape == rhs.shape:
        guess = initial.deviation
    else:
        raise ValueError(
            f"initial state shape {initial.deviation.shape} differs from the medium's {rhs.shape}"
        )
    if float(jnp.linalg.norm(rhs)) == 0.0:
        state = SlabState(jnp.zeros_like(rhs), 0.0)
    else:
        solution, residual = _solve(
            rhs,
            guess,
            tolerance,
            tau,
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
        state = SlabState(solution, float(residual))
    if not state.residual <= RESIDUAL_SLACK * tolerance:
        raise RuntimeError(
            f"tier-2 slab solve did not converge: relative residual {state.residual:.3e}"
        )
    else:
        pass
    return _chi(
        crop(state.deviation, window_shape, offset), thermal, readout, trace
    ), state
