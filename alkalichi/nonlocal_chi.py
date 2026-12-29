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
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, tree_util
from jax.core import Tracer

from alkalichi import cuda, metal, native
from alkalichi.ballistic import (
    PlaneGrid,
    RadialGrid,
    crop,
    plane_grid,
)
from alkalichi.closures import (
    TRAPPING_PHOTON_NODES,
    _check_trapped,
    _photon_side,
    _transfer_chi_map,
    _trapped_chi_map,
    _trapped_chi_maps,
    _two_beam_photon_side,
)
from alkalichi.constants import CELL_RADIUS, ISOTOPES, VELOCITY_CHANGING_CROSS_SECTION
from alkalichi.pumping import (
    TWO_BEAM_LINES,
    PumpingTable,
    TrappedTable,
    TwoBeamTable,
    TwoBeamTrappedTable,
    check_equal_trapping,
    interpolate_grid,
    interpolate_rows,
    interpolation_weights,
)
from alkalichi.rates import (
    ExcitationLoss,
    number_density,
    spin_exchange_rate,
)
from alkalichi.slab import (
    KRYLOV_DIMENSION,
    MAX_RESTARTS,
    SLAB_LIBRARIES,
    TWO_BEAM_WINDOW_SHARE,
    WINDOW_SHARE,
    NonlocalMedium,
    SlabState,
    Transport,
    TwoBeamMedium,
    _chi,
    _intensity_sum,
    _jax_state,
    _library_solve,
    _LibraryProblem,
    _move_grid_last,
    _on_host,
    _slab,
    _slab_data,
    _slab_tables,
    _solve_tolerance,
    _two_beam_restarts,
    _two_beam_slab_data,
    _window,
    box_deviation,
)

SOLVE_TOLERANCE = 1e-5  # relative residual; delta chi error 4.1e-6 to 2.0e-5 of max |delta chi| at 5 W, cold (docs/reference/tier2-accuracy.md, benchmarks/profiles/2026-12-04-sigma-vc.md a); warm 200-slab march 1.3e-5 to 2.1e-5 (benchmarks/profiles/2026-12-03-march-growth.md); not lower: below 3e-6 (DEVICE_MARGIN + STOP_FLOOR) the GPU device acceptance is off, and 1e-6 costs 2.7x the warm 256^2 CUDA march slab (same profile, b and c)


METHODS = (
    "native",
    "cuda",
    "metal",
    "jax",
)  # chi_map solvers: ak_slab_solve of the CPU, CUDA or Metal library, or the jitted JAX GMRES


LIBRARY_NEEDS = {
    "native": "the native extension",
    "cuda": "the CUDA extension and a CUDA device: build it with ALKALICHI_CUDA=1 uv sync (CUDACXX, "
    "CUDAHOSTCXX exported) and keep them exported for every uv run, or use uv run --no-sync",
    "metal": "the Metal extension (built by default on Apple, ALKALICHI_METAL=0 leaves it out), "
    "the native extension and a Metal device",
}  # what a library method needs, for its ValueError


EXCITATION_LOSS_ALONE = (
    "excitation_loss acts in the photon solve of a trapped medium: give trapping"
)


METAL_MIN_BOX_PIXELS = (
    288 * 288
)  # box pixels from which method=None picks "metal" on the Mac: the smallest box measured, 288^2, where Metal is the faster, a march slab 7.4 ms against 17.1 ms "native" (M3 Max, 19 classes, tolerance 1e-5; benchmarks/profiles/2026-12-03-metal-solve.md); not measured below it


TRAPPED_METAL_MIN_BOX_PIXELS = (
    576 * 576
)  # the same for a trapped medium, whose closure solves at a tolerance below metal.DEVICE_MARGIN (float64 state, a residual of every class formed on the CPU): mean of three warm march slabs 0.137 s against 0.097 s "native" at 360^2, 0.157 against 0.138 s at 432^2, 0.194 against 0.244 s at 576^2, 0.304 against 0.467 s at 800^2 (M3 Max, 6 classes, tolerance 1e-5, 2026-12-26; benchmarks/profiles/2026-12-23-closure-method.md)


TRAPPED_TWO_BEAM_METAL_MIN_BOX_PIXELS = (
    400 * 400
)  # the same for a trapped two-beam medium: mean of five warm march slabs 115 ms against 114 "native" at 270^2, 112 against 132 at 400^2, 153 against 200 at 540^2, 208 against 353 at 800^2 (M3 Max, 5 classes, 32 photon nodes, tolerance 1e-5, 150 C, 2026-12-28)


TWO_BEAM_METAL_MIN_BOX_PIXELS = (
    80 * 80
)  # box pixels from which method=None picks "metal" for chi_maps on the Mac: the smallest box measured where Metal is the faster cold and in a march, 16.2 against 27.1 ms a march slab at 80^2, a tie at 64^2 (M3 Max, 19 classes, tolerance 1e-5; benchmarks/profiles/2026-12-05-chi-maps.md "Metal")


METAL_RETRY_STATUSES = (
    "AK_E_MEMORY",
    "AK_E_DEVICE",
)  # ak_status names (backend.h) of a Metal create or solve that found no device memory: the defaulted "metal" retries on "native"


FINE_STENCIL = (
    -2,
    -1,
    0,
    1,
    2,
    3,
)  # box points of the Lagrange interpolation of a fine pixel, from coarse pixel floor(u / f), those on the cell mask only: as native/cpu/slab_fine.h (docs/how-to/nonlocal-slab.md "Read chi out on a finer grid" for its error)


RESTRICTIONS = (
    "sampled",
    "averaged",
)  # restriction of a fine intensity to the solved window's pixels: its value at every f-th pixel, or _averaged


AVERAGE_SIDES = 2  # ends of the centred average of _averaged: it reaches f / AVERAGE_SIDES window pixels each way


AVERAGE_END_WEIGHT = 0.5  # weight of the two end pixels of an even f's average: each is shared with the next coarse pixel, so the weights of every window pixel sum to 1


def default_transport(
    table: PumpingTable | TwoBeamTable,
    cell_radius: float = CELL_RADIUS,
    *,
    velocity_changing_cross_section: float = VELOCITY_CHANGING_CROSS_SECTION,
) -> Transport:
    """Transport at the table's temperature, gamma_c = N_Rb sigma_vc v_rel, v_z kept.

    gamma_c is alkalichi.rates.spin_exchange_rate with sigma_vc at the table's
    temperature, whatever sigma_SE the table was built with;
    velocity_changing_cross_section=SPIN_EXCHANGE_CROSS_SECTION gives the default
    table's R_SE.

    Args:
        table: One-beam or two-beam pumping table, for u and the temperature.
        cell_radius: Inner cell radius, m.
        velocity_changing_cross_section: sigma_vc, m^2; by default
            VELOCITY_CHANGING_CROSS_SECTION, the BGK value that reproduces Rb self-diffusion,
            1.0e-18 (alkalichi.constants).

    Returns:
        The Transport.

    Raises:
        ValueError: Unless sigma_vc > 0 (Transport needs gamma_c > 0).
    """
    rate = spin_exchange_rate(
        table.temperature,
        ISOTOPES[table.isotope].mass,
        number_density(table.temperature),
        velocity_changing_cross_section,
    )
    return Transport(table.speed, float(rate), cell_radius)


def nonlocal_medium(
    grid: PlaneGrid | RadialGrid,
    table: PumpingTable,
    transport: Transport,
    *,
    trapping: TrappedTable | None = None,
    photon_nodes: int = TRAPPING_PHOTON_NODES,
    excitation_loss: ExcitationLoss | None = None,
) -> NonlocalMedium:
    """Precompute the kernel multiplier, the cell mask and the dark-pixel generator.

    Args:
        grid: Plane grid (built with the same cell radius) or radial grid.
        table: Local pumping table.
        transport: Transport parameters.
        trapping: A TrappedTable whose table is table: chi_map then closes the trapping rates
            R_F(r) of each slab by the photon solve on photon_nodes annuli (_trapped_chi_map),
            on a finite cell: a radial grid, or a plane grid whose window holds the cell.
            None: no trapping.
            A table with the excitation transfer (table.transfer) closes its mean fields
            mu on each slab instead (_transfer_chi_map), on a radial or plane grid.
        photon_nodes: Photon-grid nodes of a trapped medium.
        excitation_loss: Collisional loss of the trapped excitation (rates.excitation_loss) in
            the photon solve of a trapped medium (_survival). None: no loss.

    Returns:
        The NonlocalMedium.

    Raises:
        ValueError: If a radial grid does not reach beyond a finite wall, or if a plane grid's box does not hold the window and the cell; with
            trapping, if table is not trapping.table, the cell is not finite, a plane window
            does not hold the cell, or a photon annulus of a plane grid holds no pixel; if
            excitation_loss is given without trapping; if the fixed trapping rates of table
            differ between the ground F (check_equal_trapping).
        NotImplementedError: If table has the excitation transfer and trapping is given.
    """
    check_equal_trapping(table.fixed_trapping)
    if table.transfer is not None and trapping is not None:
        raise NotImplementedError(
            "the excitation transfer is closed without trapping only: build the table from "
            "collision_rates(..., transfer=False) for trapping"
        )
    if trapping is None and excitation_loss is not None:
        raise ValueError(EXCITATION_LOSS_ALONE)
    if trapping is None:
        photon = None
    else:
        _check_trapped(grid, table, transport, trapping)
        photon = _photon_side(
            trapping, photon_nodes, grid, transport.cell_radius
        )._replace(loss=excitation_loss)
    convolve, mask, weight = _grid_parts(grid, transport)
    return NonlocalMedium(
        grid=grid,
        table=table,
        transport=transport,
        convolve=convolve,
        mask=mask,
        outside=jnp.asarray(table.generator[0]),
        weight=weight,
        chi_zero=_chi_zero(table),
        trapping=photon,
    )


def _grid_parts(
    grid: PlaneGrid | RadialGrid, transport: Transport
) -> tuple[tree_util.Partial, Array, Array]:
    """The convolution with G, the cell mask and the area weight of a grid.

    Raises:
        ValueError: If a radial grid does not reach beyond the wall, or a plane grid's box does
            not hold the window and the cell (the grids' ballistic_convolver).
    """
    radius = grid.radius()
    return (
        grid.ballistic_convolver(
            transport.speed, transport.rate, transport.cell_radius
        ),
        jnp.asarray(radius < transport.cell_radius, dtype=float),
        jnp.asarray(radius if isinstance(grid, RadialGrid) else np.ones_like(radius)),
    )


def _chi_zero(table: PumpingTable) -> complex:
    """Total chi at I = 0: the slab solve has zero right-hand side, so populations stay thermal."""
    thermal = np.asarray(table.thermal)
    return complex(np.sum((table.readout[0] @ thermal) / (table.trace[0] @ thermal)))


def _check_method(method: str, transport: Transport) -> None:
    """Raise ValueError unless method is in METHODS and, for a library method, is available and keeps v_z as transport does."""
    match method:
        case _ if transport.axial_redistribution and method != "jax":
            raise ValueError(
                f"method {method!r} keeps v_z through collisions; axial_redistribution needs 'jax'"
            )
        case _ if method not in METHODS:
            raise ValueError(f"unknown method {method!r}; known: {METHODS}")
        case "native" | "cuda" | "metal" if not SLAB_LIBRARIES[method].available():
            raise ValueError(
                f"method {method!r} needs {LIBRARY_NEEDS[method]}; use 'jax'"
            )


def _metal_min_box(medium: "NonlocalMedium | TwoBeamMedium") -> int:
    """Box pixels from which method=None picks "metal" for the medium: its kind's constant."""
    match medium:
        case TwoBeamMedium(trapping=None):
            return TWO_BEAM_METAL_MIN_BOX_PIXELS
        case TwoBeamMedium():
            return TRAPPED_TWO_BEAM_METAL_MIN_BOX_PIXELS
        case NonlocalMedium(trapping=None):
            return METAL_MIN_BOX_PIXELS
        case _:
            return TRAPPED_METAL_MIN_BOX_PIXELS


def _default_method(
    medium: "NonlocalMedium | TwoBeamMedium", intensity, tolerance: float
) -> str:
    """The default solver of a concrete intensity with v_z kept, else "jax".

    On a plane grid "metal" from _metal_min_box(medium) box pixels at a tolerance above
    metal.DEVICE_MARGIN when the Metal library is available; else "native" with the extension,
    on either grid. At the default tolerance a closure solves its slabs below that margin: a
    trapped medium has its own threshold for it, the excitation transfer keeps the general one
    (benchmarks/profiles/2026-12-23-closure-method.md).
    """
    concrete = (
        not isinstance(intensity, Tracer) and not medium.transport.axial_redistribution
    )
    plane = concrete and isinstance(medium.grid, PlaneGrid)
    fits = concrete and isinstance(medium.grid, (PlaneGrid, RadialGrid))
    gpu = (
        plane
        and math.prod(medium.grid.box_shape) >= _metal_min_box(medium)
        and tolerance > metal.DEVICE_MARGIN
        and metal.available()
    )
    match (gpu, fits and native.available()):
        case (True, _):
            return "metal"
        case (False, True):
            return "native"
        case _:
            return "jax"


def _native_chi_map(
    medium: NonlocalMedium,
    intensity,
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[Array | cuda.DeviceArray, SlabState]:
    """chi_map by ak_slab_solve of library method (_library_solve).

    A device intensity ("cuda" only) gives chi on the device, complex128.
    n_threads: host threads of the library solves.
    """
    reduced = _window(medium, method, tolerance, n_threads)
    thermal, readout, trace = _slab_tables(medium, reduced)
    problem = _LibraryProblem(
        intensity=intensity,
        thermal=thermal,
        readout=readout,
        trace=trace,
        tolerance=_solve_tolerance(reduced, tolerance, WINDOW_SHARE),
        krylov_dimension=KRYLOV_DIMENSION,
        max_restarts=MAX_RESTARTS,
    )
    chi, state = _library_solve(
        medium,
        problem,
        initial,
        _intensity_sum(medium.grid, intensity),
        method,
        n_threads=n_threads,
        reduced=reduced,
    )
    chi = _where_given(chi, method, intensity)
    return chi if isinstance(chi, cuda.DeviceArray) else jnp.asarray(chi), state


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
    generator, readout, trace, rhs, tau, drive = _slab_data(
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
    intensity_sum = _intensity_sum(grid, intensity)
    state = _jax_state(
        medium, generator, drive, rhs, tau, initial, intensity_sum, tolerance
    )
    return _chi(
        crop(state.deviation, window_shape, offset), thermal, readout, trace
    ), state


def _fine_factors(
    shape: tuple[int, ...], window_shape: tuple[int, ...]
) -> tuple[int, ...]:
    """Fine pixels per window pixel along each axis: shape = (f_x W_x, f_y W_y), whole f >= 1.

    Raises:
        ValueError: Unless each axis of shape is a whole multiple >= 1 of the window's.
    """
    whole = len(shape) == len(window_shape) and all(
        n >= w and n % w == 0 for n, w in zip(shape, window_shape, strict=True)
    )
    if whole:
        return tuple(n // w for n, w in zip(shape, window_shape, strict=True))
    else:
        raise ValueError(
            f"intensity shape {shape} differs from the window {window_shape} and is not a "
            "whole multiple of it: need (f_x W_x, f_y W_y) with integers f_x, f_y >= 1"
        )


def _fine_axis(
    axis: np.ndarray, box_axis: np.ndarray, offset: int, factor: int
) -> np.ndarray:
    """Fine coordinates of a window axis: window pixel u // f plus (u % f) / f of its spacing, m.

    The fine pixels at u = f i are the window's own coordinates (box_axis[offset + i]), so the fine
    mask agrees with the medium's there; the last f - 1 lie past the window's last pixel.
    """
    fine = np.arange(axis.size * factor)
    step = float(axis[1] - axis[0]) / factor
    return box_axis[offset + fine // factor] + (fine % factor) * step


def fine_mask(
    medium: "NonlocalMedium | TwoBeamMedium", factors: tuple[int, ...]
) -> np.ndarray:
    """The cell on the window f_x x f_y times finer, as chi_map reads chi out on it.

    Fine pixel u of an axis lies u // f window pixels plus (u % f) / f of the spacing from the
    window's first, so every f-th is a window pixel and the last f - 1 lie past the window's
    last pixel.

    Args:
        medium: A medium on a plane grid.
        factors: (f_x, f_y), fine pixels per window pixel along x and y.

    Returns:
        bool [f_x W_x, f_y W_y], indexed [ix, iy]: True inside the cell (radius <
        medium.transport.cell_radius at the fine pixel); factors (1, 1) give the window's mask.

    Raises:
        ValueError: On a radial grid.
    """
    grid = medium.grid
    if not isinstance(grid, PlaneGrid):
        raise ValueError(f"the fine mask (factors {factors}) needs a plane grid")
    else:
        fine_x, fine_y = (
            _fine_axis(axis, box, offset, factor)
            for axis, box, offset, factor in zip(
                (grid.x, grid.y), grid.box_axes(), grid.offset, factors, strict=True
            )
        )
        return np.hypot(fine_x[:, None], fine_y[None, :]) < medium.transport.cell_radius


def _fine_runs(
    medium: "NonlocalMedium | TwoBeamMedium", factors: tuple[int, ...]
) -> np.ndarray:
    """The fine mask as runs [f_x W_x, 2] int32, columns [start, end) of each fine row; cached.

    A disk cut by the window holds one run per row. Kept in medium.slabs by ("runs", f_x, f_y).
    """
    key = ("runs", *factors)
    if key not in medium.slabs:
        inside = fine_mask(medium, factors)
        lit = inside.any(axis=1)
        start = np.where(lit, np.argmax(inside, axis=1), 0)
        end = np.where(lit, inside.shape[1] - np.argmax(inside[:, ::-1], axis=1), 0)
        medium.slabs[key] = np.stack([start, end], axis=1).astype(np.int32)
    return medium.slabs[key]


def _fine_stencil(size: int, factor: int) -> tuple[np.ndarray, np.ndarray]:
    """Stencil window pixels [f W, 6] and fractions [f W] of the fine pixels u of an axis.

    The pixels are u // f + FINE_STENCIL, the fraction t = (u % f) / f.
    """
    fine = np.arange(size * factor)
    return fine[:, None] // factor + np.asarray(FINE_STENCIL), (fine % factor) / factor


def _lagrange_weights(t: Array, valid: Array) -> Array:
    """Weights (..., 6) at t (...) of the Lagrange polynomial through the valid stencil points.

    valid (..., 6) marks the points it goes through; the others get weight 0. As lagrange_weights
    in native/cpu/slab_fine.h, product order included.
    """
    columns = []
    for k, node in enumerate(FINE_STENCIL):
        weight = jnp.ones_like(t)
        for r in (r for r in range(len(FINE_STENCIL)) if r != k):
            other = FINE_STENCIL[r]
            weight = weight * jnp.where(
                valid[..., r], (t - other) / (node - other), 1.0
            )
        columns.append(jnp.where(valid[..., k], weight, 0.0))
    return jnp.stack(columns, axis=-1)


def _fine_deviation(
    medium: "NonlocalMedium | TwoBeamMedium", grid: PlaneGrid, box: Array, factors
) -> Array:
    """The deviation on the fine window (n_velocity, n_g, f_x W_x, f_y W_y), as ak_slab_fine_chi.

    Along x for each box column of the window and the stencil's 5 more, through the stencil rows on
    the mask; then along y through the columns that had one; 0 off the fine mask.
    """
    (rows, t_x), (columns, t_y) = (
        _fine_stencil(size, factor)
        for size, factor in zip(grid.window_shape(), factors, strict=True)
    )
    (offset_x, offset_y), (box_x, box_y) = grid.offset, grid.box_shape
    rows = (offset_x + rows) % box_x
    first, last = FINE_STENCIL[0], FINE_STENCIL[-1]
    tile = (offset_y + np.arange(first, grid.window_shape()[1] + last)) % box_y
    on_mask = np.asarray(medium.mask)[rows[:, None, :], tile[None, :, None]] != 0
    along_x = _lagrange_weights(jnp.asarray(t_x)[:, None], jnp.asarray(on_mask))
    tiled = jnp.einsum(
        "uck,vguck->vguc", along_x, box[:, :, rows[:, None, :], tile[None, :, None]]
    )
    columns = columns - first  # tile index of window column j is j - FINE_STENCIL[0]
    had_tap = on_mask.any(axis=-1)[:, columns]
    along_y = _lagrange_weights(jnp.asarray(t_y)[None, :], jnp.asarray(had_tap))
    deviation = jnp.einsum("uwk,vguwk->vguw", along_y, tiled[:, :, :, columns])
    return deviation * fine_mask(medium, factors)


def _fine_tables(table: PumpingTable, intensity: Array) -> tuple[Array, Array]:
    """Readout and trace at each pixel's intensity, (n_velocity, n_g, *grid), as _slab_data."""
    index, weight = interpolation_weights(jnp.asarray(table.intensities), intensity)
    readout, trace = (
        _move_grid_last(
            interpolate_rows(jnp.asarray(rows), index, weight), intensity.ndim
        )
        for rows in (table.readout, table.trace)
    )
    return readout, trace


def _library_intensities(method: str, *intensities) -> tuple:
    """The intensities a library method reads: device arrays as they are for "cuda" when every map is one, else float64 on the host."""
    if method == "cuda" and all(cuda.on_device(one) for one in intensities):
        return intensities
    else:
        return tuple(np.asarray(_on_host(one), dtype=float) for one in intensities)


def _library_restricted(intensity, factors: tuple[int, ...], restriction: str):
    """_restricted of a library method's intensity, on the device for a device one.

    shortcut: "averaged" averages a device map on the host, one copy each way (13 ms of a 103 ms
    slab at 1024^2, f = 2, RTX 3050), write it into restrict_kernel (native/cuda/fine.cu) once
    that counts.
    """
    if not cuda.on_device(intensity):
        return _restricted(intensity, factors, restriction)
    elif restriction == "sampled":
        fx, fy = factors
        return cuda.restrict(intensity, (fx, fy))
    else:
        # the fine readout's check, before the solve and not after it
        cuda._device_window(intensity, np.shape(intensity))
        host = _restricted(cuda.host_copy(intensity), factors, restriction)
        return cuda.DeviceArray.from_host(host)


def _library_fine_chi(
    medium: "NonlocalMedium | TwoBeamMedium",
    intensity,
    factors: tuple[int, ...],
    deviation,
    tolerance: float,
    method: str,
    n_threads: int,
):
    """The fine readout of a solved slab's packed deviation, by the method's library (SLAB_LIBRARIES).

    The deviation (float32 with "metal" above a tolerance of 2e-6) is interpolated to each fine
    pixel and chi read out there: in one CPU pass that never stores the fine deviation
    (native.slab_fine_chi), in float32 on the GPU (metal.slab_fine_chi), or on the GPU in bands
    of fine rows, in float32 (cuda.slab_fine_chi, whose float64 readout under solver="float64" this
    call never takes; a device intensity gives chi on the device, complex128).

    Args:
        medium: The medium the slab was solved on.
        intensity: The fine intensity, or both beams' stacked.
        factors: Fine pixels per pixel of the medium's window along each axis.
        deviation: The slab's deviation.
        tolerance: The solve's, which picks the reduced slab (_window).
        method: The library method.
        n_threads: Host threads of the library.

    Returns:
        chi on the fine window, or both lines' stacked: on the host, or a cuda.DeviceArray.
    """
    fx, fy = factors
    reduced = _window(medium, method, tolerance, n_threads)
    return SLAB_LIBRARIES[method].slab_fine_chi(
        _slab(medium, method, reduced),
        intensity,
        (fx, fy),
        _fine_runs(medium, factors),
        *_slab_tables(medium, reduced),
        deviation,
        n_threads=n_threads,
    )


def _native_fine_chi_map(
    medium: NonlocalMedium,
    intensity,
    factors: tuple[int, ...],
    restriction: str,
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[Array | cuda.DeviceArray, SlabState]:
    """chi_map of a fine intensity by a library method: the solve on its restriction, the fine readout.

    The slab is solved by method on the intensity restricted to the medium's window
    (_library_restricted), its deviation read out at the fine intensity (_library_fine_chi).
    n_threads: host threads of the library solves.
    """
    coarse = _library_restricted(intensity, factors, restriction)
    _, state = _native_chi_map(
        medium, coarse, initial, tolerance, method, n_threads=n_threads
    )
    chi = _library_fine_chi(
        medium, intensity, factors, state.deviation, tolerance, method, n_threads
    )
    return (chi if isinstance(chi, cuda.DeviceArray) else jnp.asarray(chi)), state


def _jax_fine_chi_map(
    medium: NonlocalMedium,
    intensity: Array,
    factors: tuple[int, ...],
    restriction: str,
    initial: SlabState | None,
    tolerance: float,
) -> tuple[Array, SlabState]:
    """chi_map of a fine intensity by "jax": the reference of _native_fine_chi_map.

    Solves as _jax_chi_map on the intensity restricted to the window (_restricted), then forms the fine deviation
    (_fine_deviation) and reads chi out at the fine intensity. It holds the fine deviation, n_velocity
    n_g f_x W_x f_y W_y float64, and gathers of len(FINE_STENCIL) = 6 times that.
    """
    grid = medium.grid
    assert isinstance(grid, PlaneGrid)  # _solved_medium
    coarse = _restricted(intensity, factors, restriction)
    _, state = _jax_chi_map(medium, coarse, initial, tolerance)
    box = box_deviation(medium, state.deviation)
    deviation = _fine_deviation(medium, grid, box, factors)
    readout, trace = _fine_tables(medium.table, intensity)
    return _chi(deviation, jnp.asarray(medium.table.thermal), readout, trace), state


def chi_map(
    medium: NonlocalMedium,
    intensity,
    initial: SlabState | None = None,
    tolerance: float = SOLVE_TOLERANCE,
    method: str | None = None,
    undersampling: int = 1,
    restriction: str = "sampled",
    *,
    n_threads: int = native.N_THREADS,
) -> tuple[Array | cuda.DeviceArray, SlabState]:
    """Nonlocal susceptibility of one slab for a frozen intensity map.

    Method "native" runs the whole solve and the readout in one call of the CPU library
    (alkalichi.native.slab_solve, float64), on the window alone where the dark rest of the cell
    can be eliminated (alkalichi.window: a plane window inside the cell and away from its wall,
    v_z kept, no trapping and no excitation transfer, WindowSlab.error <= WINDOW_SHARE of the
    tolerance, the solve going to that share too), at a tolerance of WINDOW_TOLERANCE or more, and
    where a march repays the setup (WINDOW_SIZES); "cuda" the same in one call of the CUDA library
    (alkalichi.cuda.slab_solve, never picked by default): float32 GMRES, a class accepted on the
    GPU when its float32 residual plus a measured margin (not a rigorous bound) meets the
    tolerance, else given one float64 residual and float32 corrections until it meets it, a
    correction being accepted by the same margin relative to the residual it corrects and to
    its own size (alkalichi.cuda.configure(certify=True) accepts nothing on the GPU), or float32 alone under
    set_precision("float32"); "metal" in one call of the
    Metal library (alkalichi.metal.slab_solve, the default on the Mac from METAL_MIN_BOX_PIXELS
    box pixels (TRAPPED_METAL_MIN_BOX_PIXELS on a trapped medium) at a tolerance above
    metal.DEVICE_MARGIN): float32 GMRES on the
    Mac GPU, a class accepted there when its float32 residual plus a measured margin (not a
    rigorous bound) meets the tolerance, else its residual formed in float64 on the CPU and
    refined until it meets it, a correction being accepted by the same margin relative to the
    residual it corrects and to its own size (alkalichi.metal.configure(host_check=True) checks every class;
    every class of a radial slab is checked, with no margin);
    its state is on the host as "native"'s, float32 at a tolerance above 2e-6
    (metal.state_dtype); "jax" is the jitted JAX
    GMRES. All solve the same system to the same tolerance: their chi agree to within
    10 x tolerance of the light-induced change.

    On a trapped medium (nonlocal_medium(..., trapping=...)) each call closes the slab's
    trapping rates: a quasi-Newton iteration of slab solves and photon solves
    (_trapped_chi_map). A cold call (no initial state with closed rates) starts from Phi(0) and
    a Jacobian of n_F evaluations (_local_jacobian): 14 evaluations in all at 150 C, -2.5 GHz,
    5 W (radial 128, 32 photon nodes). Pass the previous slab's state as initial: its rates and
    Jacobian start the closure in a few evaluations, unless they leave the residual above
    TRAPPING_CURVED_RESIDUAL (a jump of the power by about a quarter), where the slab starts
    cold. Calls on one medium must not run concurrently: a trapped medium rewrites its slab's
    tables at each evaluation.

    Args:
        medium: Precomputed medium.
        intensity: I on the grid window, W/m^2: (n_x, n_y) on a plane grid, (n,) on a radial grid.
            Pixels outside the cell use the thermal populations (no vapour there physically).
            With "cuda" it may also be a float64 C-contiguous device array of the same shape
            (__cuda_array_interface__, e.g. a CuPy array), which puts chi on the device: the solve
            runs on the stream the interface reports, so work that fills the array on another
            stream must have finished. The closures of a trapped medium and of the excitation
            transfer iterate on the host: they copy it down once.
            On a plane grid it may also be finer than the window, (f_x n_x, f_y n_y) with whole
            f_x, f_y >= 1 (not both 1): the medium is then built on the
            coarse axes X[::f_x], Y[::f_y] of the fine axes X, Y, and fine pixel (u, w) lies at
            window coordinates (u / f_x, w / f_y), the last f - 1 fine pixels of each axis past
            the window's last pixel (undersampling = f builds that coarse medium itself, from the
            medium of the fine axes). The populations are solved on the window from the intensity
            restricted to it (restriction; fine pixel f i is window pixel i); the deviation is
            interpolated to each fine pixel along x, then y, by Lagrange through those of the 6
            nearest box pixels (wrapped on the periodic box) that are inside the cell: quintic
            through 6, down to constant through 1, so pixels next to the wall extrapolate the
            cell's deviation; the last f - 1 fine pixels of each axis take the box beyond the
            window. Without a wall (infinite cell radius) the box is the window, periodic as the
            transport is: the stencils of the first interval and of the last f - 1 fine pixels
            then reach the opposite edge. Near the wall the x-then-y order makes chi of a
            symmetric beam unsymmetric under the exchange of the axes, by no more than the
            interpolation error there. chi is read out there at the fine intensity. Fine pixels
            outside the cell (radius >= R on the fine coordinates) take no deviation: chi of the thermal
            populations at their own intensity, as the same-grid readout does off the cell (so
            f = 1 is bit-identical); it is chi(0) there only where they are dark. "native" does
            the interpolation and the readout in one pass that never stores the fine deviation;
            "metal" does the same on the GPU in float32, as the change of chi from the thermal
            populations at the pixel's table node (3e-7 to 4e-7 of max|chi - chi(0)| from "native"
            at 5 W and 0.01 W, benchmarks/profiles/2026-12-03-metal-solve.md); "cuda" the same on
            the GPU in float32 as "metal", in bands of fine rows (1e-7 to 4e-7 of max|chi - chi(0)|
            from "native"; a device intensity gives chi on the device); "jax" is its plain
            reference (it holds the fine deviation). Error against the solve
            on the fine grid: docs/how-to/nonlocal-slab.md, "Read chi out on a finer grid".
        initial: Previous slab's state; None starts from delta = 0. GMRES starts from the
            extrapolation, one slab ahead, of one, two or three of the last solutions (the
            state's deviation and up to EXTRAPOLATION_HISTORY earlier ones; at most two with
            two beams, TWO_BEAM_HISTORY), plain or scaled by the intensity sums
            (_start_coefficients): the choice that would have come closest to the slab just
            solved, judged on a sample of its entries (_best_start); the first
            slabs take the highest order held, plain. Scaled, each deviation is divided by its
            slab's intensity sum and the start multiplied by this slab's.
            It saves iterations when successive intensities are a smooth
            sequence of evenly spaced slabs, as in a z march; otherwise it costs iterations
            (SlabState.restart starts a new sequence). From any start the solve stops with its
            residual under tolerance; the chi error that leaves depends on the start: 1.3e-5 to
            2.1e-5 of the contrast along a warm NLSE march at tolerance 1e-5, measured at sigma_vc = sigma_SE
            (benchmarks/profiles/2026-12-03-march-growth.md). A state of any method is accepted,
            its history may mix methods. A state only starts the solve and the medium fixes the
            physics: a trapped or transfer medium's state on a bare medium of the same grid gives
            the bare chi and a state without closure, and a bare state on such a medium starts its
            closure cold. With undersampling f > 1 it must be of a call with the same f.
            Without a wall the residual does not fix a class's total population, so chi_map
            divides the populations by it when it has drifted by more than TOTAL_DRIFT (the state's
            history too, chi does not change), and raises when it is below TOTAL_FLOOR.
        tolerance: Relative residual of the linear solve. On a trapped medium the closure's
            tolerance on max |ln Phi_F - ln R_F| is TRAPPING_CLOSURE_SHARE x tolerance; its slab
            solves run at TRAPPING_SLAB_SHARE x tolerance on a radial grid,
            TRAPPING_PLANE_SLAB_SHARE x tolerance on a plane grid, less where the closure
            needs it (_Closure.tighten).
        method: "native", "cuda", "metal" or "jax";
            None picks, with v_z kept, "metal" on a plane grid when its library is built, the
            box has METAL_MIN_BOX_PIXELS (TRAPPED_METAL_MIN_BOX_PIXELS on a trapped medium)
            pixels or more and tolerance > metal.DEVICE_MARGIN,
            else "native" when the extension is built; "jax" otherwise.
        n_threads: Host threads of the library solves (slab_solve and slab_fine_chi of the
            method's library); on a radial grid capped at RADIAL_THREADS. On a
            plane grid a "native" solve of fewer than 512^2 pixels (of the cell, or of
            the window where it is solved alone) leaves the efficiency cores of Apple
            silicon out. "jax" ignores it. The default is native.N_THREADS, one per CPU
            this process may run on.
        undersampling: f, window pixels per solved pixel along each axis: a whole number >= 1
            that divides both window sizes; f > 1 needs a plane grid. The medium on every f-th
            point of the window's axes is built on the first such call and kept on the medium;
            it is solved, and chi read out on the intensity's pixels, as for an intensity f times
            finer than that medium's window, with the same result. 1 solves on the window.
        restriction: One of RESTRICTIONS, how a solve coarser than the intensity takes it:
            "sampled" at every f-th pixel; "averaged" over the pixels within f / 2 of that one
            along each axis (those at f / 2 at half weight), periodic in the window. The readout
            uses the intensity itself with either. "averaged" keeps a beam about one coarse pixel
            wide on its place through a propagation (docs/how-to/nonlocal-slab.md); on one slab
            "sampled" has the lower error. No effect where the intensity is on the solved pixels.

    Returns:
        chi on the window (on the fine window for a finer intensity), complex, the intensity's
        shape: a JAX array, or a complex128 cuda.DeviceArray for a device intensity; and the
        SlabState (on the window, also for a finer intensity), which holds this
        slab's deviation and up to EXTRAPOLATION_HISTORY earlier ones: up to 3 deviations, each
        n_velocity x n_g x P float64 with a library method (P the cell's pixels on the box,
        810 693 at 512^2 x 25 um; float32 with "metal" above 2e-6) and n_velocity x n_g x box
        with "jax". The library methods form the extrapolated guess in a new array (in one pass
        of their library) and write the solution over it, never over the caller's state ("metal"
        forms each class's guess as it solves the class, with no guess array, and writes a new
        one): during a call the caller's state (3) and the guess coexist, 4 deviations at peak
        (3 and the new float32 one with "metal"), beside the Krylov basis of one class at a
        time, (KRYLOV_DIMENSION + 1) n_g P float32 and 3 n_g P float64 with "native", kept
        with the medium (a state of another method is converted for the call). With "native" and
        "cuda" the class starts of a plane grid add one start and top float32 differences per n_g P:
        8 + 4 top bytes with "native" (float64 start; 16 with one beam, 12 with two) and 4 + 4 top
        with "cuda" (float32 start; 12 with one beam, 8 with two). With "jax" the
        guess and the new deviation are separate: about 5 deviations at peak. Method "metal"
        keeps its states on the host and adds, in shared GPU memory, per lane (classes solved at
        once: by default 4, 3 and 2 at 128^2, 256^2 and 512^2, metal.configure) the Krylov basis
        and the starts of one class, (KRYLOV_DIMENSION + 10 + top) n_g P float32 (the pipelined
        steps' look-ahead vector included; top is 2 with one beam, 1 with two), and a
        float32 transform box, beside its slab; its float64 check
        holds one CPU slab. Method "cuda" keeps its states on the GPU
        (cuda.DeviceArray): its device peak is
        4 deviations, the Krylov basis and the slab. With the float64 solver
        (cuda.slab_solve(solver="float64")) the basis is (KRYLOV_DIMENSION + 3) n_g P float64
        (docs/how-to/nonlocal-slab.md); the default's basis is float32, one vector more.

    Raises:
        ValueError: If the intensity is neither the window's shape nor a whole multiple of
            it, or finer than the window on a radial grid; if undersampling is not a whole number
            >= 1 dividing both window sizes, or is above 1 on a radial grid; if restriction is not
            one of RESTRICTIONS; if a device intensity is not
            float64, C-contiguous and of the window's shape (or its multiple); if the
            initial state does not fit the medium, or the method is unknown, or "native",
            "cuda" or "metal" without its library (or device).
        NotImplementedError: If a medium with a closure (trapping or the excitation transfer) gets
            an intensity finer than its window, or undersampling > 1.
        RuntimeError: If GMRES does not reach RESIDUAL_SLACK x tolerance ("metal" and "cuda":
            the tolerance itself, after their float32 corrections; "cuda" under
            set_precision("float32"): RESIDUAL_SLACK x tolerance on its float32 residual), or
            "cuda" runs out of device memory (the message names the remedies), or a trapped
            closure does not converge or finds no step that lowers its residual.

    Notes:
        For an intensity finer than the medium's window the factors are implicit in the shape ratio: nothing records them,
        and the SlabState records neither factor nor fine shape. So the caller must keep:

        - the fine axes X, Y with the medium built on X[::f_x], Y[::f_y]. A medium on X[1::f_x]
          has the same shape and is accepted silently, but shifts chi by one fine pixel; this
          cannot be detected without the axes.
        - len(X) % f_x == 0 and len(Y) % f_y == 0 (else the shape is no whole multiple: ValueError).
        - one medium per state: a state of the same window fits a fine call and a same-shape call
          alike (it lives on the window), but not a medium of another factor, whose window
          differs (ValueError "fits neither").
    """
    solved, factors = _solved_medium(
        medium, np.shape(intensity), undersampling, restriction
    )
    solve = functools.partial(
        _dispatch_chi_map,
        solved,
        intensity,
        factors,
        restriction,
        initial,
        tolerance,
        n_threads=n_threads,
    )
    if method is None:
        return _defaulted(solve, _default_method(solved, intensity, tolerance))
    else:
        _check_method(method, medium.transport)
        return solve(method)


def _dispatch_chi_map(
    medium: NonlocalMedium,
    intensity,
    factors: tuple[int, ...],
    restriction: str,
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[Array | cuda.DeviceArray, SlabState]:
    """chi_map of a checked call: a closure, a library solve or the JAX solve, each bare one with its fine readout.

    medium and factors are _solved_medium's.
    n_threads: host threads of the library solves ("jax" ignores it).
    """
    fine = max(factors) > 1
    if medium.trapping is not None:
        chi, state = _trapped_chi_map(
            medium,
            medium.trapping,
            intensity,
            initial,
            tolerance,
            method,
            n_threads=n_threads,
        )
        return _where_given(chi, method, intensity), state
    elif medium.table.transfer is not None:
        chi, state = _transfer_chi_map(
            medium, intensity, initial, tolerance, method, n_threads=n_threads
        )
        return _where_given(chi, method, intensity), state
    elif method in SLAB_LIBRARIES:
        (intensity,) = _library_intensities(method, intensity)
        solve = (
            functools.partial(
                _native_fine_chi_map, medium, intensity, factors, restriction
            )
            if fine
            else functools.partial(_native_chi_map, medium, intensity)
        )
        return solve(initial, tolerance, method, n_threads=n_threads)
    else:
        traced = jnp.asarray(intensity, dtype=float)
        return (
            _jax_fine_chi_map(medium, traced, factors, restriction, initial, tolerance)
            if fine
            else _jax_chi_map(medium, traced, initial, tolerance)
        )


def _where_given(chi, method: str, *intensities) -> Array | cuda.DeviceArray:
    """Chi where the call's intensities are: on the GPU for "cuda" and device intensities only.

    The closures iterate on the host (the photon side, the mean fields) and a radial grid is laid out on rows there
    (_on_rows): their device intensity is copied down once and chi up once. A plane's is on the GPU already.
    """
    if isinstance(chi, cuda.DeviceArray):
        return chi
    elif method == "cuda" and all(cuda.on_device(one) for one in intensities):
        return cuda.DeviceArray.from_host(chi, np.complex128)
    else:
        return chi


def _lacks_device_memory(error: RuntimeError) -> bool:
    """Whether a library call failed with one of METAL_RETRY_STATUSES (native._status_error's message)."""
    return any(f"({status})" in str(error) for status in METAL_RETRY_STATUSES)


def _defaulted[T](solve: Callable[[str], T], method: str) -> T:
    """solve(method) of a method that _default_method picked: "metal" without device memory retries on "native".

    An explicit method="metal" never comes here, so it still raises.
    """
    try:
        return solve(method)
    except RuntimeError as error:
        if method == "metal" and native.available() and _lacks_device_memory(error):
            return solve("native")
        raise


def two_beam_medium(
    grid: PlaneGrid | RadialGrid,
    table: TwoBeamTable,
    transport: Transport,
    *,
    trapping: TwoBeamTrappedTable | None = None,
    photon_nodes: int = TRAPPING_PHOTON_NODES,
    excitation_loss: ExcitationLoss | None = None,
) -> TwoBeamMedium:
    """Precompute the kernel multiplier, the cell mask and the dark-pixel generator of two beams.

    Args:
        grid: Plane grid (built with the same cell radius) or radial grid.
        table: Two-beam pumping table.
        transport: Transport parameters.
        trapping: A TwoBeamTrappedTable (build_two_beam_trapped_table) whose table is table:
            chi_maps then closes the trapping rates of both lines on each slab
            (_trapped_chi_maps), on a grid as nonlocal_medium's. None: no trapping.
        photon_nodes: Photon-grid nodes of a trapped medium.
        excitation_loss: As nonlocal_medium's: a loss of the 5P3/2 excitation, on the D2 light only.

    Returns:
        The TwoBeamMedium.

    Raises:
        ValueError: As nonlocal_medium.
    """
    if trapping is None and excitation_loss is not None:
        raise ValueError(EXCITATION_LOSS_ALONE)
    if trapping is None:
        photon = None
    else:
        _check_trapped(grid, table, transport, trapping)
        photon = _two_beam_photon_side(
            trapping, photon_nodes, grid, transport.cell_radius, excitation_loss
        )
    convolve, mask, weight = _grid_parts(grid, transport)
    thermal = jnp.asarray(table.thermal)
    zero = jnp.zeros((table.n_velocity, thermal.size))
    trace = jnp.asarray(table.trace[0, 0])
    return TwoBeamMedium(
        grid=grid,
        table=table,
        transport=transport,
        convolve=convolve,
        mask=mask,
        outside=jnp.asarray(table.generator[0, 0]),
        weight=weight,
        chi_zero={
            line: complex(_chi(zero, thermal, jnp.asarray(row[0, 0]), trace))
            for line, row in table.readout.items()
        },
        trapping=photon,
    )


def _native_chi_maps(
    medium: TwoBeamMedium,
    fluid,
    defect,
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[dict[str, Array | cuda.DeviceArray], SlabState]:
    """chi_maps by ak_slab_solve of library method on its two-axis slab (_library_solve).

    Both chi maps come from one allocation [2, Wx, Wy] complex128, in TWO_BEAM_LINES order; two
    device intensities ("cuda" only) give them on the device.
    n_threads: host threads of the library solves.
    """
    reduced = _window(medium, method, tolerance, n_threads)
    thermal, readout, trace = _slab_tables(medium, reduced)
    krylov_dimension, max_restarts = _two_beam_restarts(method, medium.grid)
    problem = _LibraryProblem(
        intensity=_stacked(fluid, defect),
        thermal=thermal,
        readout=readout,
        trace=trace,
        tolerance=_solve_tolerance(reduced, tolerance, TWO_BEAM_WINDOW_SHARE),
        krylov_dimension=krylov_dimension,
        max_restarts=max_restarts,
    )
    intensity_sum = _intensity_sum(medium.grid, fluid, defect)
    chi, state = _library_solve(
        medium,
        problem,
        initial,
        intensity_sum,
        method,
        n_threads=n_threads,
        reduced=reduced,
    )
    return _by_line(_where_given(chi, method, fluid, defect)), state


def _stacked(fluid, defect):
    """Both beams' maps as one [2, *window] array, on the device for two device maps (_library_intensities)."""
    return (
        cuda.stack((fluid, defect))
        if cuda.on_device(fluid)
        else np.stack((fluid, defect))
    )


def _by_line(chi) -> dict[str, Array | cuda.DeviceArray]:
    """A library's [2, *window] chi as TWO_BEAM_LINES names mapped to their maps, views of it on the device."""
    maps = (
        chi.rows()
        if isinstance(chi, cuda.DeviceArray)
        else (jnp.asarray(one) for one in chi)
    )
    return dict(zip(TWO_BEAM_LINES, maps, strict=True))


def _jax_chi_maps(
    medium: TwoBeamMedium,
    fluid: Array,
    defect: Array,
    initial: SlabState | None,
    tolerance: float,
) -> tuple[dict[str, Array | cuda.DeviceArray], SlabState]:
    """chi_maps by the jitted JAX GMRES of _solve: S and its preconditioner held per pixel."""
    grid, table = medium.grid, medium.table
    window_shape = grid.window_shape()
    offset = tuple(grid.offset)
    thermal = jnp.asarray(table.thermal)
    generator, readouts, trace, rhs, tau, drive = _two_beam_slab_data(
        (fluid, defect),
        (jnp.asarray(table.fluid_intensities), jnp.asarray(table.defect_intensities)),
        jnp.asarray(table.generator),
        tuple(jnp.asarray(table.readout[line]) for line in TWO_BEAM_LINES),
        jnp.asarray(table.trace),
        thermal,
        medium.convolve,
        medium.mask,
        medium.weight,
        window_shape,
        tuple(grid.box_shape),
        offset,
    )
    intensity_sum = _intensity_sum(grid, fluid, defect)
    state = _jax_state(
        medium, generator, drive, rhs, tau, initial, intensity_sum, tolerance
    )
    window = crop(state.deviation, window_shape, offset)
    return {
        line: _chi(window, thermal, readout, trace)
        for line, readout in zip(TWO_BEAM_LINES, readouts, strict=True)
    }, state


def _check_undersampling(
    medium: "NonlocalMedium | TwoBeamMedium", undersampling
) -> None:
    """Raise ValueError unless undersampling is a whole f >= 1, 1 or a plane grid's, dividing the window."""
    window_shape = tuple(medium.grid.window_shape())
    whole = isinstance(undersampling, (int, np.integer)) and not isinstance(
        undersampling, bool
    )
    if not whole or undersampling < 1:
        raise ValueError(
            f"undersampling must be a whole number >= 1, got {undersampling!r}"
        )
    elif undersampling > 1 and not isinstance(medium.grid, PlaneGrid):
        raise ValueError(f"undersampling {undersampling} needs a plane grid")
    elif any(size % undersampling for size in window_shape):
        raise ValueError(
            f"undersampling {undersampling} must divide both window sizes {window_shape}"
        )


def _undersampled_medium[M: (NonlocalMedium, TwoBeamMedium)](
    medium: M, undersampling: int
) -> M:
    """The bare medium on every f-th point of its window's axes; kept in medium.slabs by ("undersampling", f).

    Built at compile time: under jax.jit it would hold tracers, and the next eager call would find it.
    """
    key = ("undersampling", undersampling)
    if key not in medium.slabs:
        grid = medium.grid
        assert isinstance(grid, PlaneGrid)  # _check_undersampling
        with jax.ensure_compile_time_eval():
            coarse = plane_grid(
                grid.x[::undersampling],
                grid.y[::undersampling],
                medium.transport.cell_radius,
            )
            medium.slabs[key] = (
                two_beam_medium(coarse, medium.table, medium.transport)
                if isinstance(medium, TwoBeamMedium)
                else nonlocal_medium(coarse, medium.table, medium.transport)
            )
    return medium.slabs[key]


def _solved_medium[M: (NonlocalMedium, TwoBeamMedium)](
    medium: M, shape: tuple[int, ...], undersampling, restriction
) -> tuple[M, tuple[int, ...]]:
    """The medium a call solves on, and the intensity's pixels per pixel of its window along each axis.

    Args:
        medium: The call's medium.
        shape: The intensity's shape: the window's, or a whole multiple of it on a plane grid.
        undersampling: The call's f, a whole number >= 1.
        restriction: One of RESTRICTIONS.

    Returns:
        medium, or for f > 1 the medium on every f-th point of its window (_undersampled_medium);
        and (f shape_x / W_x, f shape_y / W_y), all 1 for a solve without a fine readout.

    Raises:
        ValueError: On a bad undersampling, restriction or shape, or a fine readout on a radial grid.
        NotImplementedError: If a fine readout is asked of a medium with a closure (trapping, or
            the excitation transfer).
    """
    _check_undersampling(medium, undersampling)
    _check_restriction(restriction)
    # a NumPy unsigned integer has no negative shifts (_averaged)
    f = int(undersampling)
    factors = tuple(
        f * finer for finer in _fine_factors(shape, tuple(medium.grid.window_shape()))
    )
    if max(factors) == 1:
        return medium, factors
    elif medium.trapping is not None:
        raise NotImplementedError(
            "a trapped slab has no fine readout (fine intensities are not trapped): use "
            "undersampling = 1 and intensities on the medium's window"
        )
    elif isinstance(medium, NonlocalMedium) and medium.table.transfer is not None:
        raise NotImplementedError(
            "fine intensities do not close the excitation transfer: build the table from "
            "collision_rates(..., transfer=False)"
        )
    elif not isinstance(medium.grid, PlaneGrid):
        raise ValueError(
            f"an intensity finer than the window (factors {factors}) needs a plane grid"
        )
    else:
        return medium if f == 1 else _undersampled_medium(medium, f), factors


def _fine_grid_tables(
    table: TwoBeamTable, fluid: Array, defect: Array
) -> tuple[tuple[Array, ...], Array]:
    """Readouts (TWO_BEAM_LINES) and trace at each pixel's (I_f, I_d), (n_velocity, n_g, *grid).

    Bilinear in (I_f, I_d) (interpolate_grid), as _two_beam_slab_data.
    """
    weights = (
        interpolation_weights(jnp.asarray(table.fluid_intensities), fluid),
        interpolation_weights(jnp.asarray(table.defect_intensities), defect),
    )
    readouts = tuple(
        _move_grid_last(
            interpolate_grid(jnp.asarray(table.readout[line]), *weights), fluid.ndim
        )
        for line in TWO_BEAM_LINES
    )
    trace = _move_grid_last(
        interpolate_grid(jnp.asarray(table.trace), *weights), fluid.ndim
    )
    return readouts, trace


def _check_restriction(restriction) -> None:
    """Raise ValueError unless restriction is one of RESTRICTIONS."""
    if restriction not in RESTRICTIONS:
        raise ValueError(
            f"restriction must be one of {RESTRICTIONS}, got {restriction!r}"
        )


def _averaged_host(intensity: np.ndarray, factor: int, axis: int) -> np.ndarray:
    """_averaged of a host array, summed over strided views.

    Every shift is a slice of the window, the negative ones wrapped by one coarse pixel, where
    jnp.take gathers through an index array. The axis is a whole multiple of factor
    (_check_undersampling).
    """
    window = np.moveaxis(intensity, axis, 0)
    total = np.zeros_like(window[::factor], dtype=np.result_type(intensity, np.float32))
    half = factor // AVERAGE_SIDES
    for shift in range(-half, half + 1):
        weight = AVERAGE_END_WEIGHT if AVERAGE_SIDES * abs(shift) == factor else 1.0
        part = window[shift % factor :: factor]
        if shift < 0:
            total[1:] += weight * part[:-1]
            total[0] += weight * part[-1]
        else:
            total += weight * part
    total /= factor
    return np.moveaxis(total, 0, axis)


def _averaged(intensity, factor: int, axis: int):
    """Mean of intensity about every factor-th pixel of an axis, periodic in the window.

    The pixels within factor / 2 of the coarse one, those at exactly factor / 2 (an even
    factor) at half weight: the weights a window pixel gets from the coarse ones sum to 1,
    so the sum of the averages is the window's sum over factor.
    """
    if isinstance(intensity, np.ndarray):
        return _averaged_host(intensity, factor, axis)
    centres = np.arange(0, intensity.shape[axis], factor)
    half = factor // AVERAGE_SIDES
    total = sum(
        (AVERAGE_END_WEIGHT if AVERAGE_SIDES * abs(shift) == factor else 1.0)
        * jnp.take(intensity, centres + shift, axis=axis, mode="wrap")
        for shift in range(-half, half + 1)
    )
    return total / factor


def _restricted(intensity, factors: tuple[int, ...], restriction: str):
    """A fine intensity on the solved window's pixels, every f_x-th and f_y-th of its own (RESTRICTIONS)."""
    fx, fy = factors
    if restriction == "sampled":
        return intensity[::fx, ::fy]
    return _averaged(_averaged(intensity, fx, 0), fy, 1)


def _native_fine_chi_maps(
    medium: TwoBeamMedium,
    fluid,
    defect,
    factors: tuple[int, ...],
    restriction: str,
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[dict[str, Array | cuda.DeviceArray], SlabState]:
    """chi_maps of fine intensities by a library method: _native_fine_chi_map with both beams.

    Both lines are read out in one pass, with the rows bilinear in (I_f, I_d) at the fine intensities.
    n_threads: host threads of the library solves.
    """
    _, state = _native_chi_maps(
        medium,
        _library_restricted(fluid, factors, restriction),
        _library_restricted(defect, factors, restriction),
        initial,
        tolerance,
        method,
        n_threads=n_threads,
    )
    chi = _library_fine_chi(
        medium,
        _stacked(fluid, defect),
        factors,
        state.deviation,
        tolerance,
        method,
        n_threads,
    )
    return _by_line(chi), state


def _jax_fine_chi_maps(
    medium: TwoBeamMedium,
    fluid: Array,
    defect: Array,
    factors: tuple[int, ...],
    restriction: str,
    initial: SlabState | None,
    tolerance: float,
) -> tuple[dict[str, Array | cuda.DeviceArray], SlabState]:
    """chi_maps of fine intensities by "jax": the reference of _native_fine_chi_maps.

    Solves as _jax_chi_maps on the intensities restricted to the window (_restricted), then forms the fine deviation
    (_fine_deviation) and reads both lines out at the fine intensities. It holds the fine
    deviation, n_velocity n_g f_x W_x f_y W_y float64, both lines' fine readout rows and gathers of
    len(FINE_STENCIL) = 6 times the deviation.
    """
    grid = medium.grid
    assert isinstance(grid, PlaneGrid)  # _solved_medium
    _, state = _jax_chi_maps(
        medium,
        _restricted(fluid, factors, restriction),
        _restricted(defect, factors, restriction),
        initial,
        tolerance,
    )
    box = box_deviation(medium, state.deviation)
    deviation = _fine_deviation(medium, grid, box, factors)
    readouts, trace = _fine_grid_tables(medium.table, fluid, defect)
    thermal = jnp.asarray(medium.table.thermal)
    return {
        line: _chi(deviation, thermal, readout, trace)
        for line, readout in zip(TWO_BEAM_LINES, readouts, strict=True)
    }, state


def chi_maps(
    medium: TwoBeamMedium,
    fluid_intensity,
    defect_intensity,
    initial: SlabState | None = None,
    tolerance: float = SOLVE_TOLERANCE,
    method: str | None = None,
    undersampling: int = 1,
    restriction: str = "sampled",
    *,
    n_threads: int = native.N_THREADS,
) -> tuple[dict[str, Array | cuda.DeviceArray], SlabState]:
    """Nonlocal susceptibilities of both lines of one slab for two frozen intensity maps.

    The slow ground block (TwoBeamTable) of each class is transported and pumped by both
    beams; chi of each line is read out with its own row. Method "native" runs the whole
    solve and both readouts in one call of the CPU
    library (alkalichi.native.slab_solve on a slab of two intensity axes, float64), which
    interpolates S, its preconditioner (but in the table cells where that is a poor inverse of
    1 - tau S: there it inverts the pixel's own) and the readout rows bilinearly in (I_f, I_d)
    per pixel as it goes; "metal" runs the same solve on the Mac GPU in float32
    (alkalichi.metal.slab_solve, chi_map's "metal" scheme: each class accepted on the GPU or
    checked and corrected in float64 on the host); "cuda" on an NVIDIA GPU
    (alkalichi.cuda.slab_solve, chi_map's "cuda" scheme: each class accepted on the GPU or
    checked and corrected in float64 there); "jax" is the jitted JAX GMRES (chi_map's "jax").
    All solve the same system to the same tolerance; "native" and "cuda" on the window alone
    under chi_map's rule, with TWO_BEAM_WINDOW_SIZES and to TWO_BEAM_WINDOW_SHARE of the
    tolerance.

    Finer intensities, undersampling and restriction mean what they do for chi_map: the solve is
    on the coarser grid, and both lines are read out in one pass with the readout rows bilinear in
    (I_f, I_d) at the fine intensities. The error is that of interpolating the deviation: keep the
    coarse pixel at or below half the narrowest beam waist (docs/how-to/nonlocal-slab.md, "Read chi
    out on a finer grid").

    On a trapped medium (two_beam_medium(..., trapping=...)) each call closes the trapping rates of
    both lines and both ground F together, as chi_map closes one line's (_trapped_chi_maps): pass
    the previous slab's state as initial. state.trapping holds them, D2 then D1.

    Memory: "jax" holds S and its preconditioner (1 - tau S)^-1 for every window pixel
    and class, each n_velocity n_s^2 x 8 B per pixel (n_s = 10 on the Zeeman basis): 0.89 GB
    each on a 256 x 256 window with 17 classes, 28 MB each on a 2048-node radial grid.
    "native" holds the preconditioner per table node, n_velocity n_f n_d n_s^2 x 8 B, that
    of the pixels where interpolating it fails (at most n_s^2 x 8 B per window pixel, for
    the class being solved), the state as chi_map's (n_velocity x n_s x P float64 per
    deviation) and the Krylov basis of one class, (TWO_BEAM_KRYLOV_DIMENSION + 1) n_s P
    float32 and 3 n_s P float64. "metal" holds the node tables in float32 on the GPU and,
    per class being solved, chi_map's "metal" Krylov basis (with
    TWO_BEAM_METAL_KRYLOV_DIMENSION in place of KRYLOV_DIMENSION on a plane grid) and
    transform box; on a plane grid also two sets per lane of the pixel inverses (4 B per
    window pixel and n_s^2 x 4 B per pixel where interpolating fails, plus the float64
    copy of one class on the host), on a radial grid one set over all classes. "cuda"
    holds the node tables in float64 on the GPU, its state there and, per class, chi_map's
    "cuda" Krylov basis and transform box, and until the readout the pixel inverses of one
    class (all classes on a radial grid): n_s^2 x 12 B per pixel where interpolating fails.

    Args:
        medium: Precomputed two-beam medium.
        fluid_intensity: I_f on the grid window, W/m^2: (n_x, n_y) on a plane grid, (n,) on a
            radial grid; or f_x x f_y finer than a plane window, as chi_map's. With "cuda" both
            maps may be device arrays, as chi_map's, which puts chi on the device; with one of
            them on the host, the other is copied there.
        defect_intensity: I_d, the same shape.
        initial: Previous slab's state; None starts from delta = 0. It is extrapolated as in
            chi_map, but at most linearly (TWO_BEAM_HISTORY: the state holds up to 2
            deviations), scaled or judged with the intensity sum of both beams; a state of any
            method, of a trapped medium on a bare one and back, and with undersampling f > 1 as in
            chi_map.
        tolerance: Relative residual of the linear solve.
        method: One of METHODS; None picks "metal" from
            TWO_BEAM_METAL_MIN_BOX_PIXELS box pixels (TRAPPED_TWO_BEAM_METAL_MIN_BOX_PIXELS on
            a trapped medium) at a tolerance above metal.DEVICE_MARGIN
            when the Metal library is built, else "native" on either grid when the extension is
            built (and the intensities are not JAX tracers), else "jax"; a picked "metal"
            that finds no device memory (METAL_RETRY_STATUSES) retries on "native". With
            undersampling, the box pixels are the coarse medium's.
        undersampling: f, as chi_map's.
        restriction: As chi_map's.
        n_threads: Host threads of the library solves (as chi_map); "jax" ignores it.

    Returns:
        Line name ("D2", "D1") mapped to chi on the intensities' pixels, complex: JAX arrays, or
        complex128 cuda.DeviceArrays for device intensities (on a bare medium views of one
        [2, n_x, n_y] array); and the
        SlabState (box deviation ``(n_velocity, n_s, *box_shape)`` with "jax", packed on the
        cell's pixels ``(n_velocity, n_s, P)`` or, where chi_map's rule solves the window alone,
        on its own ``(n_velocity, n_s - 1, P)`` with a library method), of the coarse medium
        with undersampling f > 1.

    Raises:
        ValueError: If the two maps differ in shape, or are neither the window's shape nor a whole
            multiple of it; if a device intensity is not float64 and C-contiguous; if the
            initial state does not fit the medium (the coarse one with undersampling), or the
            method is unknown, or a library method without its library or with axial
            redistribution; if undersampling is not a whole number >= 1 dividing both window
            sizes, or is above 1 on a radial grid; or restriction is not one of RESTRICTIONS; on a
            trapped medium, if an intensity is above the table's top node.
        NotImplementedError: On a trapped medium with undersampling > 1 or intensities finer than
            its window.
        RuntimeError: If GMRES does not reach RESIDUAL_SLACK x tolerance ("cuda", "metal":
            the tolerance itself, after their float32 corrections), or the trapping closure does
            not converge (as chi_map).
    """
    shape = np.shape(fluid_intensity)
    if shape != np.shape(defect_intensity):
        raise ValueError(
            f"both intensities must have one shape, the window's shape {tuple(medium.grid.window_shape())} "
            f"or a whole multiple of it, got {shape} and {np.shape(defect_intensity)}"
        )
    solved, factors = _solved_medium(medium, shape, undersampling, restriction)
    solve = functools.partial(
        _dispatch_chi_maps,
        solved,
        fluid_intensity,
        defect_intensity,
        factors,
        restriction,
        initial,
        tolerance,
        n_threads=n_threads,
    )
    if method is None:
        traced = isinstance(defect_intensity, Tracer)  # either map traced: "jax"
        default = _default_method(
            solved, defect_intensity if traced else fluid_intensity, tolerance
        )
        return _defaulted(solve, default)
    else:
        _check_method(method, medium.transport)
        return solve(method)


def _dispatch_chi_maps(
    medium: TwoBeamMedium,
    fluid,
    defect,
    factors: tuple[int, ...],
    restriction: str,
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[dict[str, Array | cuda.DeviceArray], SlabState]:
    """chi_maps of a checked call, as _dispatch_chi_map."""
    fine = max(factors) > 1
    if medium.trapping is not None:
        maps, state = _trapped_chi_maps(
            medium,
            medium.trapping,
            (fluid, defect),
            initial,
            tolerance,
            method,
            n_threads=n_threads,
        )
        return {
            line: _where_given(chi, method, fluid, defect) for line, chi in maps.items()
        }, state
    elif method in SLAB_LIBRARIES:
        beams = _library_intensities(method, fluid, defect)
        solve = (
            functools.partial(
                _native_fine_chi_maps, medium, *beams, factors, restriction
            )
            if fine
            else functools.partial(_native_chi_maps, medium, *beams)
        )
        return solve(initial, tolerance, method, n_threads=n_threads)
    else:
        beams = tuple(jnp.asarray(one, dtype=float) for one in (fluid, defect))
        return (
            _jax_fine_chi_maps(medium, *beams, factors, restriction, initial, tolerance)
            if fine
            else _jax_chi_maps(medium, *beams, initial, tolerance)
        )
