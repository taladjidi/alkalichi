"""Tier 2: nonlocal chi(x, y) of a slab from ballistic transport of the ground populations.

Per Doppler class (v_z is kept by collisions; v_perp is independent of v_z), the ground
populations F(r) obey the BGK-closed ballistic balance F = G * [(gamma_c + S(I(r))) F + s] with
G the Skupin kernel at the velocity-randomising rate gamma_c (alkalichi.ballistic) and S, s the
local pumping (alkalichi.pumping). The cell wall re-emits thermal atoms: F = p_th outside the
disk |r| < R, which is exact for a convex cell (docs/explanation/nonlocal.md). With the field
frozen for the slab, the problem is linear in delta = F - p_th:

    delta - m G * [(gamma_c + S) delta] = m G * [m (S p_th + s)],    m = 1 on the disk,

solved by GMRES, right-preconditioned per pixel by (1 - tau S)^-1 with tau the kernel's dwell
time at the beam's scales, with the residual |b - A M y| checked afterwards. chi per pixel is
sum_j (readout_j . F_j) / (trace_j . F_j), as in tier 1.
"""

import functools
import math
import weakref
from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, tree_util
from jax.core import Tracer
from jax.scipy.sparse.linalg import gmres

from alkalichi import cuda, native
from alkalichi.ballistic import (
    PlaneGrid,
    RadialGrid,
    check_plane_box,
    crop,
    embed,
    kernel_multiplier,
)
from alkalichi.constants import CELL_RADIUS
from alkalichi.pumping import PumpingTable, interpolate_rows, interpolation_weights

RADIAL_WALL_MARGIN = 4.0  # mean free paths u / gamma_c a radial grid must reach beyond the wall; max delta chi error at 4 l: 6.8e-6 at w = 2.23 mm, 1.3e-4 at w = 8 mm, 5 W (docs/reference/tier2-accuracy.md)
SOLVE_TOLERANCE = 1e-5  # relative residual; delta chi error 3.9e-6 of max |delta chi| at 5 W, 2.23 mm, -2 GHz, against 1.2e-6 at 1e-6 (docs/reference/tier2-accuracy.md)
KRYLOV_DIMENSION = 30  # GMRES restart length; a class takes 9-20 operator calls to reach SOLVE_TOLERANCE on the owner regime, inside one restart cycle (docs/reference/tier2-accuracy.md)
MAX_RESTARTS = 40  # GMRES outer iterations
RESIDUAL_SLACK = 10.0  # chi_map accepts a reported residual up to 10 x tolerance: "jax" reports the true residual of a GMRES stopped on its Arnoldi estimate, which may sit just above the tolerance; "native" and "cuda" form it from the Arnoldi basis (the true one to rounding, native/cpu/slab_solve.cpp) or recompute the true one after a miss
PIXEL_MATRIX_AXES = 3  # leading axes (n_velocity, n_g, n_g) of a per-pixel generator, before its grid axes
METHODS = (
    "native",
    "cuda",
    "jax",
)  # chi_map solvers: ak_slab_solve of the CPU or the CUDA library (plane grids), or the jitted JAX GMRES
SLAB_LIBRARIES = {
    "native": native,
    "cuda": cuda,
}  # the slab_* wrappers of each library method
LIBRARY_NEEDS = {
    "native": "the native extension",
    "cuda": "the CUDA extension and a CUDA device: build it with ALKALICHI_CUDA=1 uv sync (CUDACXX, "
    "CUDAHOSTCXX exported) and keep them exported for every uv run, or use uv run --no-sync",
}  # what a library method needs, for its ValueError
EXTRAPOLATION_HISTORY = 2  # earlier deviations a SlabState keeps: the quadratic start takes 36-40 operator calls per slab against 57 linear, 99 from the last deviation and 147-148 cold at 128^2 and 256^2 at SOLVE_TOLERANCE, about 2 per velocity class (the first residual and one Arnoldi step) (benchmarks/bench_slab_march.py, benchmarks/README.md "Tier-2 march, initial guess")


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
        slabs: Internal: the slab ids of the library methods ("native", "cuda"), {method: slab
            id}, each created on first use and destroyed with the medium. Not carried by
            dataclasses.replace, copy, deepcopy or pickle: each copy creates its own.
    """

    grid: PlaneGrid | RadialGrid
    table: PumpingTable
    transport: Transport
    convolve: tree_util.Partial
    mask: Array
    outside: Array
    weight: Array
    chi_zero: complex
    slabs: dict = field(init=False, default_factory=dict, repr=False, compare=False)

    @property
    def wavelength(self) -> float:
        """Vacuum wavelength of the line the medium was built for, m."""
        return self.table.wavelength

    def __getstate__(self) -> dict:
        """State for copy, deepcopy and pickle, without the slab: the original's finalizer frees it."""
        return {**self.__dict__, "slabs": {}}


class SlabState(NamedTuple):
    """Solution of one slab, reusable as the next slab's initial guess.

    Attributes:
        deviation: delta = F - p_th: on the box, ``(n_velocity, n_g, *box_shape)``, from method
            "jax"; packed on the cell's pixels in row-major box order, ``(n_velocity, n_g, P)``
            (alkalichi.native.pack), from method "native"; the same on the GPU
            (alkalichi.cuda.DeviceArray) from method "cuda". Every method takes every form.
            n_g counts the table's kept populations: on a reflection-reduced table each is one
            representative sublevel; ``np.einsum("sg,vg...->vs...", table.orbit, delta)`` gives
            every sublevel on the box (PumpingTable).
        residual: Residual |b - A M y| / (tau |m (S - S0) p_th|) of the linear solve (relative
            to the deviation the drive builds in one dwell time tau), the largest over the
            velocity classes; "native" and "cuda" may form it from the last Krylov basis, the
            same to rounding.
        history: Deviations of the slabs before, newest first, at most EXTRAPOLATION_HISTORY, each
            in either form; chi_map starts the next slab from the polynomial through them and
            deviation (see _extrapolation_coefficients).
    """

    deviation: Array | np.ndarray | cuda.DeviceArray
    residual: float
    history: tuple[Array | np.ndarray | cuda.DeviceArray, ...] = ()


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


def _drive_norms(generator, outside, thermal, mask, window_shape, offset) -> Array:
    """|m (S - S0) p_th| on the window per class: generator (n_v, g, h, *grid), outside (n_v, g, h)."""
    dark = outside[..., *([None] * len(offset))]
    drive = crop(mask, window_shape, offset) * jnp.einsum(
        "vgh...,h->vg...", generator - dark, thermal
    )
    return jnp.sqrt(jnp.sum(drive * drive, axis=tuple(range(1, drive.ndim))))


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
    drive,
    *,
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
    delta = M y, and the warm start is y0 = (1 - tau S) delta0. It stops at |b - A M y| <=
    tolerance tau |m (S - S0) p_th| (drive, the class's norm of _drive_norms), the deviation
    the drive builds in one dwell time (the native libraries' reference, which never form |b|). The system is solved for rhs / |rhs|:
    jax GMRES drops Krylov vectors below an absolute threshold, which would leave a class with
    a rounding-level drive unsolved. A zero drive gives delta = 0 and residual 0.
    """
    norm = jnp.linalg.norm(rhs)
    reference = tau * jnp.linalg.norm(drive)
    dark = reference == 0
    scale = jnp.where(norm == 0, 1.0, norm)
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
        tol=0.0,
        atol=tolerance * reference / scale,
        restart=restart,
        maxiter=maxiter,
        solve_method="incremental",
    )
    solution = scale * _apply_pixels(
        preconditioner, preconditioner_outside, preconditioned, window_shape, offset
    )
    error = jnp.linalg.norm(_operator(solution, **common) - rhs)
    return jnp.where(dark, 0.0, solution), jnp.where(
        dark, 0.0, error / jnp.where(dark, 1.0, reference)
    )


@functools.partial(
    jax.jit, static_argnames=("window_shape", "offset", "restart", "maxiter")
)
def _solve(
    rhs,
    initial,
    tolerance,
    tau,
    drive,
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

    drive is |m (S - S0) p_th| per class (_drive_norms), the reference of the stopping test.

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
        (
            rhs[:, None],
            initial[:, None],
            generator[:, None],
            outside[:, None],
            drive[:, None],
        ),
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


def _check_method(grid: PlaneGrid | RadialGrid, method: str) -> None:
    """Raise ValueError unless method is in METHODS and, for a library method, is available on a plane grid."""
    match method:
        case "jax":
            pass
        case "native" | "cuda" if not SLAB_LIBRARIES[method].available():
            raise ValueError(
                f"method {method!r} needs {LIBRARY_NEEDS[method]}; use 'jax'"
            )
        case "native" | "cuda" if not isinstance(grid, PlaneGrid):
            raise ValueError(f"method {method!r} needs a plane grid; use 'jax'")
        case "native" | "cuda":
            pass
        case _:
            raise ValueError(f"unknown method {method!r}; known: {METHODS}")


def _default_method(medium: NonlocalMedium, intensity) -> str:
    """The default solver: native on a plane grid with the extension and a concrete intensity."""
    concrete = not isinstance(intensity, Tracer)
    if concrete and isinstance(medium.grid, PlaneGrid) and native.available():
        return "native"
    else:
        return "jax"


def _converged(state: SlabState, tolerance: float) -> SlabState:
    """state, or RuntimeError if its residual exceeds RESIDUAL_SLACK x tolerance."""
    if not state.residual <= RESIDUAL_SLACK * tolerance:
        raise RuntimeError(
            f"tier-2 slab solve did not converge: relative residual {state.residual:.3e}"
        )
    else:
        return state


def _packed_shape(medium: NonlocalMedium, method: str) -> tuple[int, int, int]:
    """(n_velocity, n_g, P) of a packed deviation, from the medium's slab of library method."""
    shape = SLAB_LIBRARIES[method].slab_shape(_slab(medium, method))
    return (shape.n_velocity, shape.n_ground, shape.pixels)


def _packing_method(deviation) -> str:
    """The library method whose slab gives a packed deviation's shape: "cuda" for a DeviceArray."""
    return "cuda" if isinstance(deviation, cuda.DeviceArray) else "native"


def _state_layout(medium: NonlocalMedium, deviation, box: tuple, method: str) -> str:
    """The form of a state's deviation, "box" or "packed"; ValueError if it fits neither.

    Args:
        medium: The medium the state is used on.
        deviation: SlabState.deviation.
        box: (n_velocity, n_g, *box_shape) of a box state.
        method: Library method whose slab gives the packed shape; it creates no other slab.

    Returns:
        "box" or "packed".
    """
    packs = isinstance(medium.grid, PlaneGrid) and SLAB_LIBRARIES[method].available()
    match tuple(deviation.shape):
        case shape if shape == box:
            return "box"
        case shape if packs and shape == _packed_shape(medium, method):
            return "packed"
        case shape:
            raise ValueError(
                f"initial state shape {shape} fits neither the medium's box {box} nor its packed pixels"
            )


def _slab(medium: NonlocalMedium, method: str = "native") -> int:
    """The slab of library method of a plane medium: created on first use, destroyed with the medium."""
    library = SLAB_LIBRARIES[method]
    if method not in medium.slabs:
        window_x, window_y = medium.grid.window_shape()
        offset_x, offset_y = medium.grid.offset
        slab_id = library.slab_create(
            medium.mask,
            medium.convolve.keywords["multiplier"],
            medium.transport.rate,
            medium.table.intensities,
            medium.table.generator,
            medium.outside,
            (window_x, window_y),
            (offset_x, offset_y),
        )
        medium.slabs[method] = slab_id
        weakref.finalize(medium, library.slab_destroy, slab_id)
    else:
        pass
    return medium.slabs[method]


def _extrapolation_coefficients(count: int) -> tuple[float, ...]:
    """c_k = (-1)^k C(count, k + 1): sum_k c_k s_(n-k) is the polynomial through count points at n + 1.

    Args:
        count: Deviations combined, the newest first: 1 (constant), 2 (linear), 3 (quadratic).

    Returns:
        The coefficients of the newest, second newest, ... deviation.
    """
    return tuple(float((-1) ** k * math.comb(count, k + 1)) for k in range(count))


def _extrapolate(deviations: tuple[Array, ...]) -> Array:
    """Next slab's guess on the box for _solve: sum_k c_k deviations[k], newest first.

    The library methods form theirs with their library's combine (_library_start).

    Args:
        deviations: Deviations of the latest slabs on the box, newest first, JAX arrays of one
            shape.

    Returns:
        The guess: the single deviation itself, or a new array (_extrapolation_coefficients).
    """
    newest, *older = deviations
    if older:
        first, *rest = _extrapolation_coefficients(len(deviations))
        guess = first * newest
        for coefficient, deviation in zip(rest, older, strict=True):
            guess += coefficient * deviation
        return guess
    else:
        return newest


def _deviations(
    initial: SlabState,
) -> tuple[Array | np.ndarray | cuda.DeviceArray, ...]:
    """The deviations a state extrapolates from.

    Args:
        initial: A slab's state; a history longer than EXTRAPOLATION_HISTORY is cut.

    Returns:
        Its deviation and the first EXTRAPOLATION_HISTORY of its history, newest first.
    """
    return (initial.deviation, *initial.history[:EXTRAPOLATION_HISTORY])


def _next_state(
    initial: SlabState | None,
    deviation: Array | np.ndarray | cuda.DeviceArray,
    residual: float,
) -> SlabState:
    """The state of a solved slab.

    Args:
        initial: The state the slab was started from, or None.
        deviation: The slab's solution, box or packed.
        residual: Its relative residual.

    Returns:
        The SlabState, whose history is the initial state's deviations, newest first, up to
        EXTRAPOLATION_HISTORY (references to them, no copy).
    """
    history = () if initial is None else _deviations(initial)[:EXTRAPOLATION_HISTORY]
    return SlabState(deviation, residual, history)


def _packed(
    medium: NonlocalMedium,
    deviation: Array | np.ndarray | cuda.DeviceArray,
    method: str,
) -> np.ndarray:
    """A state's deviation packed on the host for ak_slab_solve.

    Args:
        medium: The plane medium the state is used on.
        deviation: A deviation of the state, box (method "jax") or packed (a library method).
        method: The library method of the solve, whose slab gives the packed shape.

    Returns:
        It packed on the cell's pixels: the array itself if a packed NumPy array, else a new
        array: a host copy of a packed DeviceArray or JAX array (whose host view is read-only),
        packed from the box if boxed. Only the array itself may be the caller's.

    Raises:
        ValueError: If it fits neither form (_state_layout).
    """
    layout = _state_layout(medium, deviation, _box_state_shape(medium), method)
    match layout:
        case "packed" if isinstance(deviation, np.ndarray | cuda.DeviceArray):
            return np.asarray(deviation)
        case "packed":
            return np.array(deviation)
        case _:
            return native.pack(np.asarray(medium.mask), np.asarray(deviation))


def _library_start(library, deviations: tuple):
    """A library method's start from packed deviations, newest first (native or cuda arrays).

    Args:
        library: alkalichi.native or alkalichi.cuda, whose combine takes the deviations.
        deviations: Packed deviations of the latest slabs, newest first, of the library's kind.

    Returns:
        The single deviation itself; else a new array, sum_k c_k deviations[k]
        (_extrapolation_coefficients) formed by library.combine in one pass.
    """
    if len(deviations) == 1:
        return deviations[0]
    else:
        coefficients = _extrapolation_coefficients(len(deviations))
        return library.combine(coefficients, deviations)


def _native_initial(
    medium: NonlocalMedium, initial: SlabState | None
) -> np.ndarray | None:
    """The initial deviation packed on the host, extrapolated there from the state's deviations.

    Args:
        medium: The plane medium the state is used on.
        initial: The previous slab's state, or None.

    Returns:
        None without a state; the state's deviation packed (itself if it is a host packed
        array) without a history; else a new array, sum_k c_k deviations[k] in one pass on the
        CPU library's threads (native.combine).
    """
    if initial is None:
        return None
    else:
        return _library_start(
            native, tuple(_packed(medium, d, "native") for d in _deviations(initial))
        )


def _on_device(
    medium: NonlocalMedium, deviation: Array | np.ndarray | cuda.DeviceArray
) -> cuda.DeviceArray:
    """A state's deviation packed on the GPU.

    Args:
        medium: The plane medium the state is used on.
        deviation: A deviation of the state, box (method "jax") or packed (a library method).

    Returns:
        It packed on the cell's pixels: the array itself if a packed DeviceArray, else packed
        on the host (`_packed`) and uploaded.

    Raises:
        ValueError: If it fits neither form (_state_layout), as with the other methods.
    """
    layout = _state_layout(medium, deviation, _box_state_shape(medium), "cuda")
    if layout == "packed" and isinstance(deviation, cuda.DeviceArray):
        return deviation
    else:
        return cuda.DeviceArray.from_host(_packed(medium, deviation, "cuda"))


def _device_initial(
    medium: NonlocalMedium, initial: SlabState | None
) -> cuda.DeviceArray | None:
    """The initial deviation on the GPU, extrapolated there from the state's deviations.

    Args:
        medium: The plane medium the state is used on.
        initial: The previous slab's state, or None.

    Returns:
        None without a state; the state's deviation itself without a history (uploaded if on
        the host); else a new DeviceArray, sum_k c_k deviations[k] in one device pass
        (cuda.combine). Host deviations are uploaded for the pass and freed after it.
    """
    if initial is None:
        return None
    else:
        return _library_start(
            cuda, tuple(_on_device(medium, d) for d in _deviations(initial))
        )


def _box_state_shape(medium: NonlocalMedium) -> tuple:
    """(n_velocity, n_g, *box_shape) of a box deviation on a plane medium."""
    return (*medium.table.generator.shape[1:3], *medium.grid.box_shape)


def _native_chi_map(
    medium: NonlocalMedium,
    intensity: np.ndarray,
    initial: SlabState | None,
    tolerance: float,
    method: str,
) -> tuple[Array, SlabState]:
    """chi_map by ak_slab_solve of library method: the whole solve and the readout in one call.

    The library interpolates the intensity on the table nodes itself (as interpolation_weights).
    The start is extrapolated by the library ("native" on the host, "cuda" on the GPU); when it
    is a new array, not the state's own deviation, the solution is written over it. The state's
    deviation and history are never written: the caller may keep them.
    """
    table = medium.table
    problem = (
        intensity,
        table.thermal,
        table.readout,
        table.trace,
        tolerance,
        KRYLOV_DIMENSION,
        MAX_RESTARTS,
    )
    match method:
        case "cuda":
            start = _device_initial(medium, initial)
        case _:
            start = _native_initial(medium, initial)
    fresh = initial is not None and start is not initial.deviation
    solution = SLAB_LIBRARIES[method].slab_solve(
        _slab(medium, method), *problem, start, overwrite=fresh
    )
    state = _next_state(initial, solution.deviation, solution.residual)
    return jnp.asarray(solution.chi), _converged(state, tolerance)


def _boxed(
    medium: NonlocalMedium, deviation: Array | np.ndarray | cuda.DeviceArray, box: tuple
) -> Array:
    """A state's deviation on the box for _solve.

    Args:
        medium: The medium the state is used on.
        deviation: A deviation of the state, box (method "jax") or packed (a library method).
        box: (n_velocity, n_g, *box_shape) of a box deviation.

    Returns:
        It on the box: the array itself if boxed, unpacked from the cell's pixels if not.

    Raises:
        ValueError: If it fits neither form (_state_layout).
    """
    if _state_layout(medium, deviation, box, _packing_method(deviation)) == "box":
        return jnp.asarray(deviation)
    else:
        return jnp.asarray(
            native.unpack(np.asarray(medium.mask), np.asarray(deviation))
        )


def _jax_initial(
    medium: NonlocalMedium, initial: SlabState | None, box: tuple
) -> Array:
    """The initial deviation on the box for _solve, extrapolated from the state's deviations."""
    if initial is None:
        return jnp.zeros(box)
    else:
        return _extrapolate(tuple(_boxed(medium, d, box) for d in _deviations(initial)))


def _jax_chi_map(
    medium: NonlocalMedium,
    intensity: Array,
    initial: SlabState | None,
    tolerance: float,
) -> tuple[Array, SlabState]:
    """chi_map by the jitted JAX GMRES of _solve."""
    grid, table = medium.grid, medium.table
    window_shape = grid.window_shape()
    box_shape = tuple(grid.box_shape)
    offset = tuple(grid.offset)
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
    guess = _jax_initial(medium, initial, rhs.shape)
    if float(jnp.linalg.norm(rhs)) == 0.0:
        state = _next_state(initial, jnp.zeros_like(rhs), 0.0)
    else:
        drive = _drive_norms(
            generator, medium.outside, thermal, medium.mask, window_shape, offset
        )
        solution, residual = _solve(
            rhs,
            guess,
            tolerance,
            tau,
            drive,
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
        state = _next_state(initial, solution, float(residual))
    state = _converged(state, tolerance)
    return _chi(
        crop(state.deviation, window_shape, offset), thermal, readout, trace
    ), state


def chi_map(
    medium: NonlocalMedium,
    intensity,
    initial: SlabState | None = None,
    tolerance: float = SOLVE_TOLERANCE,
    method: str | None = None,
) -> tuple[Array, SlabState]:
    """Nonlocal susceptibility of one slab for a frozen intensity map.

    Method "native" runs the whole solve and the readout in one call of the CPU library
    (alkalichi.native.slab_solve, float64), "cuda" in one call of the CUDA library
    (alkalichi.cuda.slab_solve, float64, never picked by default); "jax" is the jitted JAX
    GMRES. All solve the same system to the same tolerance: their chi agree to within
    10 x tolerance of the light-induced change.

    Args:
        medium: Precomputed medium.
        intensity: I on the grid window, W/m^2: (n_x, n_y) on a plane grid, (n,) on a radial grid.
            Pixels outside the cell use the thermal populations (no vapour there physically).
        initial: Previous slab's state; None starts from delta = 0. GMRES starts from the
            polynomial extrapolation through the state's deviation and its history (up to
            EXTRAPOLATION_HISTORY earlier slabs): constant, linear or quadratic in the slab
            index. It saves iterations when successive intensities are a smooth sequence of
            evenly spaced slabs, as in a z march; otherwise it only costs iterations, never
            accuracy: the solve converges to tolerance from any guess. A state of any method is
            accepted, its history may mix methods.
        tolerance: Relative residual of the linear solve.
        method: "native", "cuda" or "jax"; None picks "native" on a plane grid when the
            extension is built (and the intensity is not a JAX tracer), else "jax".

    Returns:
        chi on the window, complex, the intensity's shape; and the SlabState, which holds this
        slab's deviation and up to EXTRAPOLATION_HISTORY earlier ones: 3 deviations, each
        n_velocity x n_g x P float64 with a library method (P the cell's pixels on the box,
        810 693 at 512^2 x 25 um) and n_velocity x n_g x box with "jax". The library methods
        form the extrapolated guess in a new array (in one pass of their library) and write the
        solution over it, never over the caller's state: during a call the caller's state (3)
        and the guess coexist, 4 deviations at peak, beside the Krylov basis of one class at a
        time, (KRYLOV_DIMENSION + 2) n_g P float64 with "native", kept with the medium (a state
        of another method is converted for the call). With "jax" the guess and the new
        deviation are separate: about 5 deviations at peak. Method "cuda" keeps its states on
        the GPU (cuda.DeviceArray): its device peak is 4 deviations, the Krylov basis
        (KRYLOV_DIMENSION + 4) n_g P float64 and the slab; at 512^2 x 25 um (n_velocity 19)
        about 3.5 GiB at n_g = 5 and 5.5 GiB at n_g = 8 (docs/how-to/nonlocal-slab.md).

    Raises:
        ValueError: If the intensity does not have the window's shape, the initial state does
            not fit the medium, or the method is unknown, or "native" or "cuda" without its
            library (or device) or on a radial grid.
        RuntimeError: If GMRES does not reach RESIDUAL_SLACK x tolerance, or "cuda" runs out
            of device memory (the message names the remedies).
    """
    window_shape = medium.grid.window_shape()
    if method is None:
        method = _default_method(medium, intensity)
    else:
        _check_method(medium.grid, method)
    if np.shape(intensity) != window_shape:
        raise ValueError(
            f"intensity shape {np.shape(intensity)} differs from the window {window_shape}"
        )
    elif method in SLAB_LIBRARIES:
        concrete = np.asarray(intensity, dtype=float)
        return _native_chi_map(medium, concrete, initial, tolerance, method)
    else:
        return _jax_chi_map(
            medium, jnp.asarray(intensity, dtype=float), initial, tolerance
        )
