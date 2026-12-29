"""Tier 2: the media and the solve of one slab, which nonlocal_chi and closures share.

A NonlocalMedium or a TwoBeamMedium holds what a slab needs besides its intensity, a SlabState the
solved ground populations that start the next slab. Each velocity class is one linear system
(equations in nonlocal_chi), solved by JAX (_jax_state) or by a library of SLAB_LIBRARIES
(_library_solve).
"""

import functools
import math
import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, tree_util
from jax.scipy.sparse.linalg import gmres

from alkalichi import cuda, metal, native
from alkalichi.ballistic import (
    PlaneGrid,
    RadialGrid,
    crop,
    embed,
)
from alkalichi.pumping import (
    TWO_BEAM_LINES,
    PumpingTable,
    TrappedTable,
    TwoBeamTable,
    TwoBeamTrappedTable,
    interpolate_grid,
    interpolate_rows,
    interpolation_weights,
)
from alkalichi.rates import (
    ExcitationLoss,
)
from alkalichi.window import WindowSlab, window_slab

if TYPE_CHECKING:
    from scipy.interpolate import CubicSpline

RADIAL_ROW = 128  # radial nodes per row of the box a radial grid's "native" slab is laid out on (_on_rows), one pool task of its pixel passes: warm two-beam march slab at 2048 nodes on RADIAL_THREADS 62.6 ms against 63.1 at 192, 76.5 at 256 (M3 Max, 2026-12-11, HODLR convolution: two beams at 150 C, 20 slabs of 1 mm, 145 x 241 table nodes, 19 classes; at 16 threads 256 was fastest, 200 ms against 245 at 64, 214 at 512, 283 at 2048)


RADIAL_THREADS = 10  # pool threads of a radial grid's "native" solve, at most native.N_THREADS: the M3 Max's 4 efficiency cores straggle in its short passes (P = 1858 pixels): warm slab 62.6 ms on 10 against 62.7 on 8, 65.8 on 12, 68.3 on 6, 149.8 on 16 at RADIAL_ROW (same configuration)


RADIAL_LANES = 10  # velocity classes of a radial grid's "native" solve solved at once, one pool thread each (ak_slab_problem lanes), at most RADIAL_THREADS: warm slab_solve 25.0 ms on 10 lanes against 34.8 serial on 10 threads, 24.2 on 12, 23.6 on 14, 23.3 on 16, the longest class the floor (same configuration, 2048 nodes, 2026-12-11); 10 leaves the efficiency cores and two performance cores free


RADIAL_BLOCK_RADIUS = 2e-4  # m; the nodes with r below it are the coarse block of a radial grid's "native" solve (_block_pixels), an exact solve there inside the preconditioner for the slow mode a narrow on-axis beam pumps onto the smallest-r nodes: 0.2 mm = 0.8 u / gamma_c; warm two-beam march slab (radial.py's 80 um defect at 150 C) 217 and 242 operator calls at 2048 and 4096 nodes against 412 and 841 without, 397 and 628 at 0.1 mm, 200 and 221 at 0.4 mm (slower: 68 and 234 ms against 37 and 113, the LU of the larger block); 262 calls at 8192 against 1347 (M3 Max, 2026-12-11)


KRYLOV_DIMENSION = 30  # GMRES restart length; a class takes 16-28 operator calls to reach SOLVE_TOLERANCE cold on the owner regime, inside one restart cycle (21-32 at 1e-6, 19-31 at 2e-6; 9-20 at sigma_vc = sigma_SE) (benchmarks/profiles/2026-12-04-sigma-vc.md a, docs/reference/tier2-accuracy.md)


TWO_BEAM_KRYLOV_DIMENSION = 30  # GMRES restart length of chi_maps's library solves, "metal" on a plane grid excepted (TWO_BEAM_METAL_KRYLOV_DIMENSION). At 15 and sigma_vc = 1.0e-18 m^2 "native" ends a strong 15 um defect (128^2) at 1.49e-5 in 4.9 s, at 30 at 1.16e-5 in 3.8 s (benchmarks/profiles/2026-12-05-krylov-f32.md, last section); a radial march slab takes 4.6 ms at 30 and 6.1 at 15 with "metal" (benchmarks/profiles/2026-12-23-kernel-counters.md, "Restart 15 against 30 on Metal") (M3 Max)


TWO_BEAM_METAL_KRYLOV_DIMENSION = 15  # the same for "metal" on a plane grid, at most native/metal/solve.cpp PIPELINED_RESTART: its steps then read the Krylov basis once instead of twice (above metal.DEVICE_MARGIN; at a tolerance at or below it they are classical at any length). Against 30 a warm march slab takes 5 to 18 % less and a first one 27 to 40 % less at 256^2 and 512^2, sigma_vc = 1.0e-18 and 2.5e-17 m^2 (benchmarks/profiles/2026-12-23-kernel-counters.md, "Restart 15 against 30 on Metal", M3 Max)


TWO_BEAM_METAL_MAX_RESTARTS = 80  # GMRES outer iterations at TWO_BEAM_METAL_KRYLOV_DIMENSION: the steps of MAX_RESTARTS at 30. At 40, 10 of 24 cold strong defects stop at the cap and end on float64 checks and corrections, 8.2 s in all against 7.5 at 80 and 12.7 at restart 30 (same record)


MAX_RESTARTS = 40  # GMRES outer iterations


RESIDUAL_SLACK = 10.0  # chi_map accepts a reported residual up to 10 x tolerance: "jax" reports the true residual of a GMRES stopped on its Arnoldi estimate, which may sit just above it; "native" a bound from its float32 basis (native/cpu/slab_solve.cpp); "cuda" a float32 residual plus its measured margin, or under set_precision("float32") the float32 residual of a float32 solve, with no margin (alkalichi.cuda.slab_solve)


PIXEL_MATRIX_AXES = 3  # leading axes (n_velocity, n_g, n_g) of a per-pixel generator, before its grid axes


WINDOW_SHARE = 0.6  # over the tolerance: the most that a reduced slab's own error (WindowSlab.error) may be, and the residual one beam is solved to (_solve_tolerance)


TWO_BEAM_WINDOW_SHARE = 0.5  # the same residual with two beams: at 0.6 a cold "native" slab (128^2, 170 C, 1e-5) is 1.02 tolerances off the converged cell where the whole cell is 0.82, at 0.5 0.89 (benchmarks/profiles/2026-12-22-window-only.md)


WINDOW_SIZES = {
    "native": (1.9e6, 50_000, math.inf),
    "cuda": (3.4e6, 0, math.inf),
}  # library methods that solve a slab on its window alone where they can: the least unknowns (classes x levels x pixels) and pixels of the whole cell, from which 100 marched slabs repay its setup at tolerance 1e-5, and the loosest tolerance. One beam at -2.5 GHz from 144^2 on an M3 Max, from 192^2 on an RTX 3050 (12.8 mm window; 109 slabs at 192^2 and tolerance 3e-5); "native" marches slower on it at 96^2, 28 500 pixels in the cell (benchmarks/profiles/2026-12-22-window-only.md)


TWO_BEAM_WINDOW_SIZES = {
    "native": (0, 50_000, 1e-5),
    "cuda": (7e6, 0, math.inf),
}  # the same with two beams, in the 12.8 mm window: "native" from 128^2, and not above 1e-5, since at 3e-5 it marches 15 % slower at 128^2 and 8 % slower at 192^2, and one slab in 18 at 256^2 is further from the converged chi than the whole cell's, 1.04 tolerances against 1.01; "cuda" from 15 classes at 128^2 (383 slabs there at 150 C and 3e-5) and 9 at 160^2 (same profile)


WINDOW_TOLERANCE = 2e-6  # below it the whole cell is solved: a choice, not a bound, since WindowSlab.error is never under the measured error in the 60 cases of the same profile


SLAB_LIBRARIES = {
    "native": native,
    "cuda": cuda,
    "metal": metal,
}  # the slab_* wrappers and slab_fine_chi of each library method


EXTRAPOLATION_HISTORY = 2  # earlier deviations a one-beam SlabState keeps, so the start is up to quadratic (the order is picked per slab, _best_start), 3 x_n - 3 x_(n-1) + x_(n-2). Total operator calls, linear -> quadratic, with the intensity-sum scaling, M3 Max, -2.5 GHz, 150 C, tolerance 1e-5, split-step intensities: native 256^2, 3771 -> 3365 (1 mm slabs), 2691 -> 2427 (2 mm, 20 % structure), 1396 -> 1317 (2 mm, 0.2 W); Metal, 1619 -> 1451 (4 mm), 1147 -> 1121 (8 mm) (benchmarks/profiles/2026-12-22-start-order.md)


TWO_BEAM_HISTORY = 1  # the same with two beams, so the start is at most linear (the order is picked per slab), 2 x_n - x_(n-1). Operator calls of slabs 3 on with two earlier deviations (quadratic) against one (linear), Metal, M3 Max, SOLVE_TOLERANCE: 187,030 against 96,948 on the fit's plane two-beam cell (401 slabs, 768^2); 129,124 against 76,500 on a radial pair march (200 slabs, 2048 nodes) (benchmarks/profiles/2026-12-12-plane-metal-profile.md "Warm start"); 3316 against 2670 on slabs 0-39 of NLSE's vortex march, native (benchmarks/profiles/2026-12-22-start-order.md)


START_SCALE_RANGE = 3.0  # a scaled start takes S / S_k in [1/3, 3]: the largest S_k / S of the marches of benchmarks/profiles/2026-12-03-march-growth.md, 1.45 four slabs back at 1 W, times 2; outside it (a jump to another beam, a subnormal sum) the start is unscaled


START_SAMPLE_RUNS = 257  # runs of consecutive entries _sample reads of a deviation, evenly spaced; a prime above any count of velocity classes and of ground populations (up to 145), so it never divides their product and the runs start at many places of the pixel axis, not all on the cell's edge


START_SAMPLE_LENGTH = 16  # entries of a run, 4112 in all: the starts picked cost 0.93 to 1.03 times the operator calls of those picked on 1 entry in 64, and the pick no longer grows with the grid (10 marches, "metal", M3 Max, benchmarks/profiles/2026-12-23-start-pick.md)


START_RULE_HISTORY = 2  # earlier deviations _best_start needs to judge a rule: with one, only the last deviation itself could be judged
TOTAL_PIXELS = 16  # pixels of a class its total population is measured on; the total is smooth over a wall-less cell (within 10 % of its mean on the 256^2 slab of 2026-12-24 whose totals had drifted to -2.8..6.0)
TOTAL_DRIFT = 0.1  # a class total further than this from 1 is brought back to 1; the quadratic start's |c_k| sum to 7, so an unscaled start from kept totals stays above 0.3
TOTAL_FLOOR = 0.1  # a class total smaller than this raises; chi's error grows as 1 / total, here 10 times
DARK_NODE = 0  # first table node, no light: its trace row is the total the transport conserves; with two beams the rows of the other nodes differ (by up to 17.6 on NLSE's vortex_shedding table, 2026-12-24)


@dataclass(frozen=True)
class Transport:
    """Ballistic transport of the ground populations.

    Velocity-changing collisions keep the internal state; spin exchange, the other collision
    channel, resets it and sits in the table's generator S at R_SE. Without
    axial_redistribution a collision redraws v_perp and keeps v_z, so each Doppler class is
    transported on its own (the BGK closure of docs/explanation/nonlocal.md); with it, the
    collision redraws the whole velocity from the Maxwellian, and class j gains
    gamma_c sum_k w_k F_k (w the Doppler weights, normalised) instead of gamma_c F_j, which
    couples the classes: they are solved in one GMRES, whose Krylov basis holds every class
    (about 5x the peak memory of the per-class solve at 23 classes, see _solve).

    Attributes:
        speed: Most probable speed u, m/s; 0 means no transport (tier 1 per pixel).
        rate: Velocity-changing collision rate gamma_c > 0, s^-1.
        cell_radius: Inner cell radius R, m; math.inf for no wall (plane grids only).
        axial_redistribution: Whether a collision also redraws v_z; method "jax" only.
    """

    speed: float
    rate: float
    cell_radius: float
    axial_redistribution: bool = False

    def __post_init__(self) -> None:
        """Raise ValueError unless rate > 0 (G~(0) = 1/gamma_c), speed >= 0 and cell_radius > 0."""
        if not (self.rate > 0 and self.speed >= 0 and self.cell_radius > 0):
            raise ValueError(
                "need rate > 0, speed >= 0 and cell_radius > 0, got "
                f"{self.rate}, {self.speed}, {self.cell_radius}"
            )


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
        slabs: Internal: the slab ids of the library methods ("native", "cuda", "metal"), {method: slab
            id}, each created on first use and destroyed with the medium, the fine masks of
            the fine readouts, {("runs", f_x, f_y): runs}, the undersampled media,
            {("undersampling", f): medium}, and the readout and trace
            tables of method "cuda" on the GPU, {("tables", "cuda", whether reduced): (readout, trace)}, the reduced slab (_reduced) and its library slabs and
            tables, {"window": WindowSlab or None, ("window", method): slab id, ("tables",
            "window"): tables}, the cell's pixel count, {"pixels": P}, the radius-axis slabs of a trapped medium's closure,
            {("trapped", method): slab id}, what closes a trapped plane, {"trapped":
            closures._TrappedPlane} and its fine pixels' distances from the axis, {("radius", f_x, f_y): radius},
            and the slabs and tables of the excitation
            transfer, {("transfer", method): slab id} and {("tables", "transfer"): tables}.
            Not carried by
            dataclasses.replace, copy, deepcopy or pickle: each copy creates its own.
        trapping: The photon side of a trapped medium (nonlocal_medium's trapping), or None:
            no trapping, every path as without the field.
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
    trapping: "PhotonSide | None" = None

    @property
    def wavelength(self) -> float:
        """Vacuum wavelength of the line the medium was built for, m."""
        return self.table.wavelength

    def __getstate__(self) -> dict:
        """State for copy, deepcopy and pickle, without the slab: the original's finalizer frees it."""
        return {**self.__dict__, "slabs": {}}


class StartRule(NamedTuple):
    """How a slab's start is formed from the deviations held.

    Attributes:
        order: Deviations combined, the newest first, 1 to 3 (_extrapolation_coefficients).
        scaled: Whether the combination is scaled by the intensity sums (_start_coefficients).
    """

    order: int
    scaled: bool


class SlabState(NamedTuple):
    """Solution of one slab, reusable as the next slab's initial guess.

    Attributes:
        deviation: delta = F - p_th: on the box, ``(n_velocity, n_g, *box_shape)``, from method
            "jax"; packed on the cell's pixels in row-major box order, ``(n_velocity, n_g, P)``
            (alkalichi.native.pack), from method "native" and, in float32 above a tolerance of
            2e-6, from method "metal"; the same on the GPU (alkalichi.cuda.DeviceArray) from
            method "cuda". Where "native" and "cuda" solve a plane slab on its window alone
            (chi_map), they hold its deviation on the window and window.MARGIN pixels around it,
            in S0's eigenbasis without the conserved sum, ``(n_velocity, n_g - 1, P)``.
            Every method takes every form (from the last one the start of a whole cell is 0 off
            the window); box_deviation gives delta on the box from any. A state serves one grid:
            the window's form has that window's pixels, so another window of the same cell
            refuses it (ValueError), as another box refuses the other forms.
            n_g counts the table's kept slow coordinates (populations; on a TwoBeamTable also
            ground Zeeman coherences): on a reflection-reduced table each is one representative;
            ``np.einsum("sg,vg...->vs...", table.orbit, delta)`` gives every one on the box
            (PumpingTable, TwoBeamTable).
        residual: Residual |b - A M y| / (tau |m (S - S0) p_th|) of the linear solve (relative
            to the deviation the drive builds in one dwell time tau), the largest over the
            velocity classes; "native", "metal" and "cuda" may form it from the last Krylov basis, the
            same to rounding.
        history: Deviations of the slabs before, newest first, at most EXTRAPOLATION_HISTORY
            (TWO_BEAM_HISTORY with two beams), each in any form; chi_map starts the next slab from their extrapolation
            (see _start_coefficients).
        intensity_sums: _intensity_sum of this slab and of the slabs before it, newest first,
            one per deviation held (this slab's and one per history entry): the beams' power up
            to a constant of the grid (the sum of I over a plane window, W/m^2; of r I over the
            radial nodes, W/m). () in a state built without them, whose start is then unscaled
            (_start_coefficients).
        trapping: The closed trapping rates of a trapped medium's slab (TrappingClosure), the
            next slab's start; None without trapping. restart() keeps its rates and
            Jacobian and zeroes its drift: no extrapolation spans the change of spacing.
        transfer: The closed excitation-transfer mean fields of the slab (TransferClosure), the
            next slab's start; restart() keeps its fields and zeroes its drift; None on a table without the transfer.
        start_rule: The start that would have predicted this slab best (_best_start), used for
            the next slab; None (fewer than two earlier deviations, or of another form) takes
            the highest order, plain.

    A state carries a start, never physics: a medium without a closure ignores trapping and transfer
    and returns a state without them, a medium with one starts it cold from a state without.
    """

    deviation: Array | np.ndarray | cuda.DeviceArray
    residual: float
    history: tuple[Array | np.ndarray | cuda.DeviceArray, ...] = ()
    intensity_sums: tuple[float, ...] = ()
    trapping: "TrappingClosure | None" = None
    transfer: "TransferClosure | None" = None
    start_rule: StartRule | None = None

    def restart(self) -> "SlabState":
        """This state as the first slab of a new evenly spaced sequence.

        Call it on the state of the first slab of the new spacing (in NLSE's march, z = 0 then
        the slab middles s/2, 3s/2, ..., the s/2 slab's state, before the 3s/2 slab takes it), so
        that no extrapolation spans the change. An empty history is a supported
        initial: chi_map starts the next slab from the deviation itself, then extrapolates
        again as the new sequence's deviations accrue, and picks the rule again once two earlier
        deviations of the new sequence can be judged (_best_start).

        Returns:
            The state with no history, no start rule and only its own slab's intensity sum
            (the older sums belong to the old spacing); a trapped slab's closure keeps its rates and Jacobian
            and loses its drift (TrappingClosure); a transfer closure keeps its fields and loses its drift (TransferClosure).
        """
        closure = None if self.trapping is None else self.trapping.restart()
        transfer = (
            None
            if self.transfer is None
            else self.transfer._replace(drift=np.zeros_like(self.transfer.drift))
        )
        return self._replace(
            history=(),
            intensity_sums=self.intensity_sums[:1],
            start_rule=None,
            trapping=closure,
            transfer=transfer,
        )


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


def _redistributed(
    deviation, convolve, mask, generator, outside, rate, mixing, window_shape, offset
) -> Array:
    """A delta = delta - m G * [gamma_c sum_k w_k delta_k + S delta], all classes at once.

    mixing holds the normalised Doppler weights w_k: a collision redraws v_z too
    (Transport.axial_redistribution).
    """
    mean = jnp.tensordot(mixing, deviation, axes=1)
    pumped = rate * mean[None] + _apply_pixels(
        generator, outside, deviation, window_shape, offset
    )
    return deviation - mask * convolve(pumped)


def _preconditioned_mixed(
    field, preconditioner, preconditioner_outside, window_shape, offset, **operator
) -> Array:
    """A M y of _redistributed, with M = (1 - tau S)^-1 per class and pixel."""
    return _redistributed(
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


def _drive_norms(drive, mask, window_shape, offset) -> Array:
    """|m (S - S0) p_th| on the window per class: drive (n_v, g, *grid) of _slab_data."""
    masked = crop(mask, window_shape, offset) * drive
    return jnp.sqrt(jnp.sum(masked * masked, axis=tuple(range(1, masked.ndim))))


def _node_drive(generator, thermal, dark=None) -> Array:
    """D_k = (S_k - S0) p_th per node, (*nodes, n_v, g), S0 = dark, else the first node (I = 0).

    Formed per node and then interpolated, its rounding is relative to D, not to S0 p_th,
    which cancels in ((1 - t) S_i + t S_(i+1) - S0) p_th where S ~ S0 (a weak beam); as the
    libraries' drive_table (native/cpu/slab_tables.h).
    """
    if dark is None:
        dark = generator[(0,) * (generator.ndim - 3)]
    return jnp.einsum("...gh,h->...g", generator - dark, thermal)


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
    """Per-pixel generator, readout and trace on the window; right-hand side; dwell time; drive.

    The drive, (n_velocity, n_g, *grid) on the window, is returned last. The drive S p_th + s equals (S - S0) p_th because the dark cell is stationary
    (S0 p_th + s = 0); it interpolates the node drives (S_k - S0) p_th (_node_drive), exactly
    zero in the dark and rounded relative to itself.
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
    drive = _move_grid_last(
        interpolate_rows(_node_drive(generator, thermal), index, weight_node), n_grid
    )
    window_mask = crop(mask, window_shape, offset)
    rhs = mask * convolve(embed(window_mask * drive, box_shape, offset))
    tau = _dwell_time(
        embed(window_mask * intensity, box_shape, offset), convolve, weight
    )
    return pixel_generator, pixel_readout, pixel_trace, rhs, tau, drive


def _drop_far_start(system, rhs, start, reference) -> Array:
    """The warm start y0, or 0 where its residual |b - A M y0| exceeds the reference.

    GMRES stagnates from a start that far off (an absorbed slab started from the brighter
    slab before it) and converges from 0, as the native libraries' solve_class. A zero start
    (cold) skips the operator call.
    """
    far = jax.lax.cond(
        jnp.any(start != 0),
        lambda: jnp.linalg.norm(rhs - system(start)) > reference,
        lambda: jnp.asarray(False),
    )
    return jnp.where(far, 0.0, start)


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
    mixing=None,
):
    """Right-preconditioned GMRES for the delta of the classes in the leading axis.

    With mixing (normalised Doppler weights) the operator is _redistributed and the leading
    axis must hold every class; drive then holds every class's norm.

    GMRES solves A M y = b with M = (1 - tau S)^-1 per pixel, so its residual is the true one;
    delta = M y, and the warm start is y0 = (1 - tau S) delta0. It stops at |b - A M y| <=
    tolerance tau |m (S - S0) p_th| (drive, the class's norm of _drive_norms), the deviation
    the drive builds in one dwell time (the native libraries' reference, which never form |b|). The system is solved for rhs / |rhs|:
    jax GMRES drops Krylov vectors below an absolute threshold, which would leave a class with
    a rounding-level drive unsolved. A zero drive gives delta = 0 and residual 0. A warm
    start whose residual exceeds the reference is dropped (_drop_far_start).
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
    if mixing is None:
        operator, preconditioned_operator = _operator, _preconditioned
    else:
        operator, preconditioned_operator = _redistributed, _preconditioned_mixed
        common["mixing"] = mixing
    preconditioner = _pixel_inverse(generator, tau)
    preconditioner_outside = _pixel_inverse(outside, tau)
    system = tree_util.Partial(
        preconditioned_operator,
        preconditioner=preconditioner,
        preconditioner_outside=preconditioner_outside,
        **common,
    )
    warm = initial - tau * _apply_pixels(
        generator, outside, initial, window_shape, offset
    )
    start = _drop_far_start(system, rhs, warm, reference)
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
    error = jnp.linalg.norm(operator(solution, **common) - rhs)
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


@functools.partial(
    jax.jit, static_argnames=("window_shape", "offset", "restart", "maxiter")
)
def _solve_mixed(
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
    mixing,
    window_shape,
    offset,
    restart,
    maxiter,
):
    """Solve delta of all classes in one GMRES: a collision redraws v_z, which couples them.

    Same arguments as _solve, plus mixing, the normalised Doppler weights; the residual is
    that of the whole system, relative to tau |m (S - S0) p_th| over every class.
    """
    return _solve_class(
        rhs,
        initial,
        generator,
        outside,
        drive,
        tolerance=tolerance,
        tau=tau,
        convolve=convolve,
        mask=mask,
        rate=rate,
        window_shape=window_shape,
        offset=offset,
        restart=restart,
        maxiter=maxiter,
        mixing=mixing,
    )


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


def _converged(medium, state: SlabState, tolerance: float) -> SlabState:
    """The state with its class totals checked (_normalised).

    Raises:
        RuntimeError: If its residual exceeds RESIDUAL_SLACK x tolerance, or a class total is
            lost (_normalised).
    """
    if not state.residual <= RESIDUAL_SLACK * tolerance:
        raise RuntimeError(
            f"tier-2 slab solve did not converge: relative residual {state.residual:.3e}"
        )
    else:
        return _normalised(medium, state)


def _class_totals(table, deviation) -> np.ndarray:
    """Total population trace . (p_th + delta) of each velocity class, exactly 1 in the solution.

    Args:
        table: The medium's pumping table.
        deviation: delta, (n_velocity, n_g, *grid), of any method.

    Returns:
        The mean over the first TOTAL_PIXELS pixels, (n_velocity,).
    """
    classes, states = deviation.shape[:2]
    pixels = math.prod(deviation.shape[2:])
    count = min(TOTAL_PIXELS, pixels)
    if isinstance(deviation, cuda.DeviceArray):
        sample = cuda.copy_runs(deviation, classes * states, pixels, count)
    else:
        flat = np.asarray(deviation).reshape(classes * states, pixels)
        sample = flat[:, :count].astype(np.float64)
    trace = np.asarray(table.trace).reshape(-1, classes, states)[DARK_NODE]
    deviations = sample.reshape(classes, states, count)
    return 1.0 + np.einsum("vg,vgp->v", trace, deviations) / count


def _divided(deviation, thermal: np.ndarray, totals: np.ndarray):
    """(p_th + delta) / total - p_th of each velocity class, in the deviation's own form.

    Computed as delta / total + p_th (1 / total - 1).

    Args:
        deviation: delta, (n_velocity, n_g, *grid), of any method.
        thermal: p_th, (n_g,).
        totals: Total population of each class, (n_velocity,).

    Returns:
        A new array of the deviation's kind, shape and dtype.
    """
    _, _, *grid = deviation.shape
    ones = (1,) * len(grid)
    if isinstance(deviation, cuda.DeviceArray):
        return cuda.DeviceArray.from_host(
            _divided(cuda.host_copy(deviation), thermal, totals)
        )
    else:
        inverse = 1.0 / totals
        scale = inverse.reshape(-1, 1, *ones).astype(deviation.dtype)
        offset = np.outer(inverse - 1.0, thermal).reshape(len(totals), -1, *ones)
        return deviation * scale + offset.astype(deviation.dtype)


def _normalised(medium, state: SlabState) -> SlabState:
    """The state with the total population of every velocity class back at 1.

    Without a wall multiples of a class's populations solve the transport equation too, so the
    linear residual does not fix the total and a warm-started march lets it drift; chi divides
    by it.

    Args:
        medium: One-beam or two-beam medium.
        state: A converged slab's state.

    Returns:
        state as it is on a walled cell or with every total within TOTAL_DRIFT of 1; else the
        deviation and each history entry divided by their own class totals, so that the next
        start extrapolates totals of 1; the residual divided by the smallest total (that of the
        rescaled solution, at most).

    Raises:
        RuntimeError: If a class total is below TOTAL_FLOOR in size, or not finite.
    """
    if math.isfinite(medium.transport.cell_radius):
        return state
    totals = _class_totals(medium.table, state.deviation)
    sizes = np.abs(totals)
    if np.all(np.abs(totals - 1.0) <= TOTAL_DRIFT):
        return state
    elif np.all(np.isfinite(totals) & (sizes >= TOTAL_FLOOR)):
        table, thermal = medium.table, np.asarray(medium.table.thermal)
        # the history stays: dropping it costs 4 % of the march's solve time and moves the exit field by 6e-4 against 3e-5 (41 slabs, sigma_vc 1e-19, Metal, M3 Max, 2026-12-24)
        return state._replace(
            deviation=_divided(state.deviation, thermal, totals),
            residual=state.residual / float(sizes.min()),
            history=tuple(
                _divided(earlier, thermal, _class_totals(table, earlier))
                for earlier in state.history
            ),
        )
    else:
        v = int(np.argmin(np.abs(totals)))
        raise RuntimeError(
            f"slab solve lost the total population of velocity class {v}: {totals[v]:.3g} of 1 (a cell without a wall does not fix it): lower the tolerance or start cold (initial=None)"
        )


def _reduced(medium: "NonlocalMedium | TwoBeamMedium") -> WindowSlab | None:
    """The medium's slab on its window alone (alkalichi.window), None where only the whole cell is solved.

    Kept in medium.slabs by "window" from the first call, without its wall until _window needs it. A trapped
    medium's S varies off the window with the trapping rates, and the excitation transfer
    couples the classes: both need the whole cell.
    """
    if "window" not in medium.slabs:
        table, grid = medium.table, medium.grid
        trapped = getattr(medium, "trapping", None) is not None
        coupled = getattr(table, "transfer", None) is not None
        medium.slabs["window"] = (
            window_slab(
                grid,
                medium.transport,
                np.asarray(medium.convolve.keywords["multiplier"]),
                table.generator,
                table.thermal,
            )
            if isinstance(grid, PlaneGrid) and not trapped and not coupled
            else None
        )
    return medium.slabs["window"]


def _repays_window(
    medium: "NonlocalMedium | TwoBeamMedium", method: str, tolerance: float
) -> bool:
    """Whether library method gains by solving slabs of this size to tolerance on their window alone.

    By size and tolerance, not by a timing: a slab is always solved the same way.
    """
    if method not in WINDOW_SIZES or tolerance < WINDOW_TOLERANCE:
        return False
    shape = _packed_shape(medium)
    two_beams = isinstance(medium, TwoBeamMedium)
    sizes = TWO_BEAM_WINDOW_SIZES if two_beams else WINDOW_SIZES
    unknowns, pixels, loosest = sizes[method]
    return math.prod(shape) >= unknowns and shape[-1] >= pixels and tolerance <= loosest


def _window(
    medium: "NonlocalMedium | TwoBeamMedium",
    method: str,
    tolerance: float,
    n_threads: int = native.N_THREADS,
) -> WindowSlab | None:
    """The reduced slab that library method solves to tolerance, None if it solves the whole cell.

    The whole cell where the window does not repay its setup (_repays_window), and where the
    reduction's own error (WindowSlab.error) is above WINDOW_SHARE of the tolerance: near the wall,
    or at a tight tolerance. n_threads: host threads of the setup, on the first call.
    """
    reduced = _reduced(medium) if _repays_window(medium, method, tolerance) else None
    if reduced is None:
        return None
    bound = WINDOW_SHARE * tolerance
    medium.slabs["window"] = reduced = reduced.with_wall(bound, n_threads)
    return reduced if reduced.wall is not None and reduced.error <= bound else None


def _solve_tolerance(
    reduced: WindowSlab | None, tolerance: float, share: float
) -> float:
    """The residual to solve to: share of the tolerance for a reduced slab (_window), which has an error of its own."""
    return tolerance if reduced is None else share * tolerance


def _two_beam_restarts(method: str, grid: PlaneGrid | RadialGrid) -> tuple[int, int]:
    """(Krylov dimension, largest number of restarts) of a two-beam solve by library method on grid."""
    if method == "metal" and isinstance(grid, PlaneGrid):
        return TWO_BEAM_METAL_KRYLOV_DIMENSION, TWO_BEAM_METAL_MAX_RESTARTS
    return TWO_BEAM_KRYLOV_DIMENSION, MAX_RESTARTS


def _packed_shape(
    medium: "NonlocalMedium | TwoBeamMedium",
) -> tuple[int, int, int]:
    """(n_velocity, n_g, P) of a deviation packed on the cell's P pixels; P is counted once."""
    if "pixels" not in medium.slabs:
        medium.slabs["pixels"] = int(np.count_nonzero(np.asarray(medium.mask)))
    n_velocity, n_ground = medium.outside.shape[:2]
    return (n_velocity, n_ground, medium.slabs["pixels"])


def _window_shape(medium: "NonlocalMedium | TwoBeamMedium") -> tuple[int, ...]:
    """(n_velocity, n_g - 1, P) of a window state's deviation, () without a reduced slab.

    Its pixels are this grid's: a window state of another window in the same cell fits no medium but its own.
    """
    reduced = _reduced(medium)
    return () if reduced is None else reduced.shape(medium.outside.shape[0])


def _state_layout(medium: "NonlocalMedium | TwoBeamMedium", deviation) -> str:
    """The form of a state's deviation: "box", "packed" or "window" (SlabState).

    Raises:
        ValueError: If it fits none.
    """
    box = _box_state_shape(medium)
    match tuple(deviation.shape):
        case shape if shape == box:
            return "box"
        case shape if shape == _packed_shape(medium):
            return "packed"
        case shape if shape[1] == box[1] - 1 and shape == _window_shape(medium):
            return "window"
        case shape:
            raise ValueError(
                f"initial state shape {shape} fits neither the medium's box {box} nor its packed pixels"
            )


def _on_host(array) -> np.ndarray:
    """Array on the host: a device array that is no jax.Array by cuda.host_copy, else np.asarray.

    A jax.Array is read by np.asarray even on a CUDA jaxlib, where it has the interface too:
    JAX's own copy waits for its work.

    shortcut: one device-to-host copy of the array per call (per slab: the intensity sum, and a radial grid's rows), replace both by device work (a reduction with one scalar read back, the padding on the device) when the CUDA library has them.

    Args:
        array: A host or device array.

    Returns:
        The array as a host array.
    """
    return (
        cuda.host_copy(array)
        if cuda.on_device(array) and not isinstance(array, Array)
        else np.asarray(array)
    )


def _on_rows(medium: "NonlocalMedium | TwoBeamMedium", field, fill=0.0):
    """A field (..., n) of a radial medium on its slab's box (..., Bx, By); a plane medium's as is.

    The nodes fill rows of RADIAL_ROW in order, the last row padded with fill (broadcast on
    (..., 1): a dark pixel's entries), so that the
    cell's nodes (r < R, the first ones) are the box's first pixels in row-major order: the
    slab's packed pixels are the nodes of a packed radial deviation, in the same order. On a
    radial grid a device field is copied to the host for the padding (_on_host).
    """
    if isinstance(medium.grid, PlaneGrid):
        return field
    else:
        n = field.shape[-1]
        rows = -(-n // RADIAL_ROW)
        padded = np.empty((*field.shape[:-1], rows * RADIAL_ROW))
        padded[..., :n] = _on_host(field)
        padded[..., n:] = fill
        return padded.reshape(*field.shape[:-1], rows, RADIAL_ROW)


def _off_rows(medium: "NonlocalMedium | TwoBeamMedium", field):
    """Inverse of _on_rows on the window: (..., Bx, By) -> (..., n) for a radial medium."""
    if isinstance(medium.grid, PlaneGrid):
        return field
    else:
        flat = field.reshape(*field.shape[:-2], -1)
        return flat[..., : medium.grid.r.size]


def _slab_schedule(
    medium: "NonlocalMedium | TwoBeamMedium", method: str, n_threads: int
) -> dict:
    """slab_solve's thread and lane keywords: the call's n_threads (capped at RADIAL_THREADS on a radial grid), and RADIAL_LANES for "native" there."""
    match medium.grid:
        case PlaneGrid():
            return {"n_threads": n_threads}
        case _:
            threads = {"n_threads": min(n_threads, RADIAL_THREADS)}
            return (
                (threads | {"lanes": RADIAL_LANES}) if method == "native" else threads
            )


def _slab_geometry(medium: "NonlocalMedium | TwoBeamMedium") -> dict:
    """slab_create's geometry keywords: on a radial grid also its convolution and weight.

    A radial grid is laid out on rows (_on_rows), its window the whole box, box pixel b being
    node b; its convolution is the medium's own HODLR matrix (at CONVOLUTION_RTOL) over the nodes.
    """
    match medium.grid:
        case PlaneGrid():
            return {
                "mask": medium.mask,
                "multiplier": medium.convolve.keywords["multiplier"],
                "window_shape": tuple(medium.grid.window_shape()),
                "offset": tuple(medium.grid.offset),
            }
        case _:
            mask = _on_rows(medium, np.asarray(medium.mask))
            return {
                "mask": mask,
                "multiplier": None,
                "window_shape": mask.shape,
                "offset": (0, 0),
                "convolution": medium.convolve.keywords["matrix"],
                "weight": _on_rows(medium, np.asarray(medium.weight)),
                "block": _block_pixels(medium),
            }


def _block_pixels(medium: "NonlocalMedium | TwoBeamMedium") -> int:
    """The coarse block of a radial medium's slab: its cell nodes with r < RADIAL_BLOCK_RADIUS.

    They are the slab's first pixels (_on_rows); the block stops at the convolution's first
    diagonal block, where its G is stored dense (ak_slab_medium block).
    """
    cell = np.asarray(medium.mask, dtype=bool)
    inside = np.asarray(medium.weight)[cell]  # the weight is r on a radial grid
    leaf = medium.convolve.keywords["matrix"].diagonal.shape[-1]
    return min(int(np.count_nonzero(inside < RADIAL_BLOCK_RADIUS)), leaf)


def _keep_slab(
    medium: "NonlocalMedium | TwoBeamMedium",
    key: str | tuple,
    method: str,
    generator: np.ndarray,
    nodes: np.ndarray | None,
    reduced: WindowSlab | None = None,
    **extra,
) -> int:
    """Create library method's slab with generator, nodes (None: listed nodes) and extra, keep it in medium.slabs[key], destroy it with the medium.

    The slab is the whole cell's, or the medium's reduced one.
    """
    library = SLAB_LIBRARIES[method]
    if reduced is None:
        slab: dict = {
            "rate": medium.transport.rate,
            "generator": generator,
            "outside": np.asarray(medium.outside),
            **_slab_geometry(medium),
        }
    else:
        slab = reduced.slab(generator)
    slab_id = library.slab_create(nodes=nodes, **slab, **extra)
    medium.slabs[key] = slab_id
    weakref.finalize(medium, library.slab_destroy, slab_id)
    return slab_id


def _slab(
    medium: "NonlocalMedium | TwoBeamMedium",
    method: str = "native",
    reduced: WindowSlab | None = None,
) -> int:
    """The slab of library method of a medium: created on first use, destroyed with the medium.

    A two-beam medium's slab has two intensity axes (I_f, I_d). A radial medium's is laid out
    on rows (_slab_geometry). With reduced (_window) it is the slab of the window alone, kept in
    medium.slabs by ("window", method), whose tables are _slab_tables'.
    """
    key = method if reduced is None else ("window", method)
    if key not in medium.slabs:
        table = medium.table
        two_beams = isinstance(table, TwoBeamTable)
        _keep_slab(
            medium,
            key,
            method,
            table.generator,
            table.fluid_intensities if two_beams else table.intensities,
            reduced,
            **({"defect_nodes": table.defect_intensities} if two_beams else {}),
        )
    return medium.slabs[key]


def _slab_tables(
    medium: "NonlocalMedium | TwoBeamMedium", reduced: WindowSlab | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The thermal, readout and trace tables of a medium's slab (_slab), in the basis of reduced.

    The readout of a two-beam medium stacks both lines, [2, ...] in TWO_BEAM_LINES order. Kept
    in medium.slabs by ("tables", "cell") or ("tables", "window") from the first call: the
    stack copies the whole table (212 MB, 5.2 ms a slab on the fit's 145 x 241 nodes, M3 Max,
    10 % of a fit solve).
    """
    key = ("tables", "cell" if reduced is None else "window")
    if key not in medium.slabs:
        table = medium.table
        rows = np.asarray if reduced is None else reduced.rows
        medium.slabs[key] = (
            table.thermal if reduced is None else reduced.thermal,
            np.stack([rows(table.readout[line]) for line in TWO_BEAM_LINES])
            if isinstance(table, TwoBeamTable)
            else rows(table.readout),
            rows(table.trace),
        )
    return medium.slabs[key]


def _extrapolation_coefficients(count: int) -> tuple[float, ...]:
    """c_k = (-1)^k C(count, k + 1): sum_k c_k s_(n-k) is the polynomial through count points at n + 1.

    Args:
        count: Deviations combined, the newest first: 1 (constant), 2 (linear), 3 (quadratic).

    Returns:
        The coefficients of the newest, second newest, ... deviation.
    """
    return tuple(float((-1) ** k * math.comb(count, k + 1)) for k in range(count))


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


def _window_radius(grid: PlaneGrid | RadialGrid) -> np.ndarray:
    """Radius of the grid's window pixels, m, on the window's shape."""
    return np.asarray(crop(grid.radius(), grid.window_shape(), tuple(grid.offset)))


def _intensity_sum(grid: PlaneGrid | RadialGrid, *intensities) -> float:
    """The power of a slab's beams up to a constant of the grid, for _start_coefficients.

    Args:
        grid: The medium's grid.
        *intensities: I of each beam on the grid's window, W/m^2.

    Returns:
        On a plane the sum of I over the window, W/m^2 (the power over the pixel area); on a
        radial grid the sum of r I over the nodes, W/m (the power over 2 pi times the node
        spacing, to the quadrature's error), so that a change of the beam's shape at fixed
        power leaves it unchanged. NumPy's pairwise sum on the host in both cases: a device
        intensity is copied to the host for it (cuda.host_copy), so its sum is the host
        intensity's to the bit.
    """
    if isinstance(grid, RadialGrid):
        return float(sum(np.sum(grid.r * _on_host(x)) for x in intensities))
    else:  # a plane: every pixel has the same area
        return float(sum(np.sum(_on_host(x)) for x in intensities))


def _scalable(order: int, sums: tuple[float, ...]) -> bool:
    """Whether a start of order deviations may be scaled by the intensity sums.

    Args:
        order: Deviations combined.
        sums: S of the slab to start, then the held S_k, newest first.

    Returns:
        True with more than one deviation, a sum per deviation, S finite and positive, and each
        S_k used within START_SCALE_RANGE of S (which also rejects a non-finite, negative, zero
        or subnormal S_k, and bounds each coefficient by START_SCALE_RANGE times the plain one).
    """
    if order > 1 and len(sums) > order:
        intensity_sum = sums[0]
        return (
            math.isfinite(intensity_sum)
            and intensity_sum > 0
            and all(
                x <= START_SCALE_RANGE * intensity_sum <= START_SCALE_RANGE**2 * x
                for x in sums[1 : order + 1]
            )
        )
    else:  # one deviation is the start itself; too few sums
        return False


def _start_coefficients(
    rule: StartRule, intensity_sums: tuple[float, ...], intensity_sum: float
) -> tuple[float, ...]:
    """Unscaled c_k, or c_k S / S_k (the same combination of deviations[k] / S_k, times S).

    In the weak-pumping limit the deviation is linear in the intensity: on a beam of fixed shape
    deviations[k] / S_k is one map, so the scaled start is exact for any power drift, where the
    unscaled start of count deviations misses by ((1 - q) / q)^count of a deviation proportional
    to q^n, q the power ratio of consecutive slabs. On a saturated beam the deviation no
    longer follows the power and the scaled start misses by that much on the other side;
    _best_start measures which was closer. The sums are _intensity_sum's, weighted by r on a
    radial grid: the unweighted sum of the nodes follows the beam's shape near the axis.

    Args:
        rule: Deviations combined and whether they are scaled.
        intensity_sums: S_k of the slab of the newest deviation and of the slabs before it,
            newest first (SlabState.intensity_sums).
        intensity_sum: S of the slab to start.

    Returns:
        The coefficients of the newest, second newest, ... deviation: scaled where the rule
        says so and _scalable allows, else plain.
    """
    plain = _extrapolation_coefficients(rule.order)
    sums = (intensity_sum, *intensity_sums)
    if rule.scaled and _scalable(rule.order, sums):
        return tuple(
            c * intensity_sum / x for c, x in zip(plain, sums[1:], strict=False)
        )
    else:  # a plain rule, or sums that cannot scale it
        return plain


def _start_terms(
    initial: SlabState, held: int, intensity_sum: float
) -> tuple[tuple, tuple[float, ...]]:
    """The deviations a slab's start combines, newest first, and their coefficients.

    Args:
        initial: The previous slab's state.
        held: _history_held of the medium.
        intensity_sum: The started slab's _intensity_sum.

    Returns:
        The deviations of the state's start_rule (the highest order held, plain, without one)
        and their coefficients.
    """
    deviations = _deviations(initial, held)
    order, scaled = initial.start_rule or (len(deviations), False)
    rule = StartRule(min(order, len(deviations)), scaled)
    return deviations[: rule.order], _start_coefficients(
        rule, initial.intensity_sums, intensity_sum
    )


def _sample(deviation: Array | np.ndarray | cuda.DeviceArray) -> np.ndarray:
    """Evenly spaced runs of a deviation's entries, on the host.

    Args:
        deviation: A deviation of any form.

    Returns:
        (runs, length) float64 entries: START_SAMPLE_RUNS runs (fewer for a smaller array)
        evenly spaced over the flat array, of START_SAMPLE_LENGTH entries (fewer where the runs would
        overlap).
    """
    size = math.prod(deviation.shape)
    runs = min(START_SAMPLE_RUNS, size)
    spacing = size // runs
    length = min(START_SAMPLE_LENGTH, spacing)
    if isinstance(deviation, cuda.DeviceArray):
        return cuda.copy_runs(deviation, runs, spacing, length)
    else:
        flat = np.asarray(deviation).reshape(-1)[: runs * spacing]
        return flat.reshape(runs, spacing)[:, :length].astype(np.float64)


def _start_miss(
    solved: np.ndarray,
    earlier: tuple[np.ndarray, ...],
    coefficients: tuple[float, ...],
) -> float:
    """|solved - sum_k c_k earlier[k]|^2 over the samples.

    Args:
        solved: _sample of the solved slab's deviation.
        earlier: _sample of the deviations before it, newest first, at least as many as the
            coefficients.
        coefficients: c_k of a start.

    Returns:
        The squared miss of the start on the sampled entries.
    """
    guess = sum(c * x for c, x in zip(coefficients, earlier, strict=False))
    return float(np.sum((solved - guess) ** 2))


def _best_start(
    deviation: Array | np.ndarray | cuda.DeviceArray,
    earlier: tuple,
    sums: tuple[float, ...],
) -> StartRule | None:
    """The rule whose start would have come closest to a solved slab.

    Args:
        deviation: The solved slab's deviation.
        earlier: The deviations before it, newest first.
        sums: S of the solved slab, then of the earlier ones.

    Returns:
        The rule of the smallest miss on _sample's entries (the lower order, then plain, on a
        tie); None with fewer than two earlier deviations, or if one has another type or shape.
    """
    if len(earlier) < START_RULE_HISTORY or any(
        type(d) is not type(deviation) or d.shape != deviation.shape for d in earlier
    ):
        return None
    else:
        solved = _sample(deviation)
        samples = tuple(_sample(d) for d in earlier)
        rules = [
            StartRule(order, scaled)
            for order in range(1, len(earlier) + 1)
            for scaled in (False, True)
            if not scaled or _scalable(order, sums)
        ]
        return min(
            rules,
            key=lambda rule: _start_miss(
                solved, samples, _start_coefficients(rule, sums[1:], sums[0])
            ),
        )


def _extrapolate(
    deviations: tuple[Array, ...], coefficients: tuple[float, ...]
) -> Array:
    """Next slab's guess on the box for _solve: sum_k c_k deviations[k], newest first.

    The library methods form theirs with their library's combine (_library_start).

    Args:
        deviations: Deviations of the latest slabs on the box, newest first, JAX arrays of one
            shape.
        coefficients: c_k, one per deviation (_start_coefficients).

    Returns:
        The guess: the single deviation itself, or a new array.
    """
    newest, *older = deviations
    if older:
        first, *rest = coefficients
        guess = first * newest
        for coefficient, deviation in zip(rest, older, strict=True):
            guess += coefficient * deviation
        return guess
    else:
        return newest


def _history_held(medium: "NonlocalMedium | TwoBeamMedium") -> int:
    """Earlier deviations a state of the medium keeps, which sets the order of the next start.

    Args:
        medium: One-beam or two-beam medium.

    Returns:
        TWO_BEAM_HISTORY with two beams, else EXTRAPOLATION_HISTORY.
    """
    return (
        TWO_BEAM_HISTORY if isinstance(medium, TwoBeamMedium) else EXTRAPOLATION_HISTORY
    )


def _deviations(
    initial: SlabState, held: int
) -> tuple[Array | np.ndarray | cuda.DeviceArray, ...]:
    """The deviations a state extrapolates from.

    Args:
        initial: A slab's state; a history longer than held is cut.
        held: _history_held of the medium.

    Returns:
        Its deviation and the first held of its history, newest first.
    """
    return (initial.deviation, *initial.history[:held])


def _next_state(
    initial: SlabState | None,
    deviation: Array | np.ndarray | cuda.DeviceArray,
    residual: float,
    intensity_sum: float,
    held: int,
) -> SlabState:
    """The state of a solved slab.

    Args:
        initial: The state the slab was started from, or None.
        deviation: The slab's solution, box or packed.
        residual: Its relative residual.
        intensity_sum: The slab's _intensity_sum.
        held: _history_held of the medium.

    Returns:
        The SlabState, whose history is the initial state's deviations, newest first, up to
        held (references to them, no copy), with the intensity sums of this slab and of the
        history's, and the start rule of the next slab (_best_start).
    """
    if initial is None:
        return SlabState(deviation, residual, (), (intensity_sum,))
    else:
        earlier = _deviations(initial, held)
        sums = (intensity_sum, *initial.intensity_sums[: held + 1])
        return SlabState(
            deviation,
            residual,
            earlier[:held],
            sums[: held + 1],
            start_rule=_best_start(deviation, earlier, sums),
        )


def _on_box(
    medium: "NonlocalMedium | TwoBeamMedium", deviation, layout: str
) -> np.ndarray:
    """A state's deviation of the form layout (_state_layout) on the medium's box, on the host.

    A window state is 0 off its domain there: a start for the whole cell, not its solution.
    """
    match layout:
        case "packed":
            return native.unpack(np.asarray(medium.mask), np.asarray(deviation))
        case "window":
            reduced = _reduced(medium)
            assert reduced is not None  # the layout is the reduced slab's
            return reduced.extend(np.asarray(deviation))
        case _:
            return np.asarray(deviation)


def _packed(
    medium: "NonlocalMedium | TwoBeamMedium",
    deviation: Array | np.ndarray | cuda.DeviceArray,
    reduced: WindowSlab | None = None,
) -> np.ndarray:
    """A state's deviation on the host for ak_slab_solve on the medium's slab, whole or reduced.

    Args:
        medium: The medium the state is used on.
        deviation: A deviation of the state, in any form (_state_layout).
        reduced: The reduced slab solved (_window), None for the whole cell.

    Returns:
        It packed on the cell's pixels, or on the reduced slab's: the array itself if
        a NumPy array of that form, else a new array: a host copy of a DeviceArray or JAX array
        (whose host view is read-only), converted through the box from another form. Only the
        array itself may be the caller's.

    Raises:
        ValueError: If it fits no form (_state_layout).
    """
    layout = _state_layout(medium, deviation)
    if layout == ("packed" if reduced is None else "window"):
        return (
            np.asarray(deviation)
            if isinstance(deviation, np.ndarray | cuda.DeviceArray)
            else np.array(deviation)
        )
    box = _on_box(medium, deviation, layout)
    return (
        native.pack(np.asarray(medium.mask), box)
        if reduced is None
        else reduced.restrict(box)
    )


def _library_start(library, deviations: tuple, coefficients: tuple[float, ...]):
    """A library method's start from packed deviations, newest first (native, metal or cuda arrays).

    Args:
        library: alkalichi.native, alkalichi.metal or alkalichi.cuda, whose combine takes the
            deviations.
        deviations: Packed deviations of the latest slabs, newest first, of the library's kind.
        coefficients: c_k, one per deviation (_start_coefficients).

    Returns:
        The single deviation itself; else sum_k c_k deviations[k] by library.combine: a new
        array formed in one pass, or a metal.Start that metal.slab_solve sums class by class.
    """
    if len(deviations) == 1:
        return deviations[0]
    else:
        return library.combine(coefficients, deviations)


def _on_device(
    medium: "NonlocalMedium | TwoBeamMedium",
    deviation: Array | np.ndarray | cuda.DeviceArray,
    reduced: WindowSlab | None = None,
) -> cuda.DeviceArray:
    """A state's deviation packed on the GPU.

    Args:
        medium: The plane medium the state is used on.
        deviation: A deviation of the state, in any form (_state_layout).
        reduced: The reduced slab solved (_window), None for the whole cell.

    Returns:
        It in the form of the slab: the array itself if a DeviceArray of that form, else
        converted on the host (`_packed`) and uploaded.

    Raises:
        ValueError: If it fits no form (_state_layout), as with the other methods.
    """
    held = "packed" if reduced is None else "window"
    layout = _state_layout(medium, deviation)
    if layout == held and isinstance(deviation, cuda.DeviceArray):
        return deviation
    else:
        return cuda.DeviceArray.from_host(_packed(medium, deviation, reduced))


def _initial(
    medium: "NonlocalMedium | TwoBeamMedium",
    initial: SlabState | None,
    intensity_sum: float,
    library,
    reduced: WindowSlab | None = None,
) -> np.ndarray | metal.Start | cuda.DeviceArray | None:
    """The initial deviation packed where library holds it, extrapolated there from the state's deviations.

    Args:
        medium: The plane medium the state is used on.
        initial: The previous slab's state, or None.
        intensity_sum: The slab's _intensity_sum (_start_coefficients).
        library: alkalichi.native or alkalichi.metal (packed on the host), or alkalichi.cuda
            (on the GPU) (_library_start).
        reduced: The reduced slab solved (_window), None for the whole cell.

    Returns:
        None without a state; the state's deviation packed (itself if it already is in the
        library's form) for a start of one deviation; else sum_k c_k deviations[k]: a new
        array formed in one pass on the CPU library's threads or on the GPU, or a metal.Start
        (library.combine). Host deviations are uploaded for a "cuda" pass and freed after it.
    """
    if initial is None:
        return None
    else:
        deviations, coefficients = _start_terms(
            initial, _history_held(medium), intensity_sum
        )
        held = _on_device if library is cuda else _packed
        return _library_start(
            library,
            tuple(held(medium, d, reduced) for d in deviations),
            coefficients,
        )


def _box_state_shape(medium: "NonlocalMedium | TwoBeamMedium") -> tuple:
    """(n_velocity, n_g, *box_shape) of a box deviation on a plane medium."""
    return (*medium.outside.shape[:2], *medium.grid.box_shape)


class _LibraryProblem(NamedTuple):
    """The arguments of a library's ak_slab_solve, in its order (_library_solve)."""

    intensity: object
    thermal: object
    readout: object
    trace: object
    tolerance: float
    krylov_dimension: int
    max_restarts: int


def _library_solve(
    medium: "NonlocalMedium | TwoBeamMedium",
    problem: _LibraryProblem,
    initial: SlabState | None,
    intensity_sum: float,
    method: str,
    slab: int | None = None,
    fill=0.0,
    n_threads: int = native.N_THREADS,
    reduced: WindowSlab | None = None,
) -> tuple[np.ndarray | cuda.DeviceArray, SlabState]:
    """ak_slab_solve of library method on the medium's slab: the whole solve and the readout in one call.

    The library interpolates the intensity on the table nodes itself (as interpolation_weights).
    The start is extrapolated by the library ("native" and "metal" on the host, "cuda" on the GPU); when it
    is a new array, not the state's own deviation, the solution is written over it. The state's
    deviation and history are never written: the caller may keep them.

    Args:
        medium: The plane medium.
        problem: The library's slab_solve arguments from the intensity to max_restarts.
        initial: The previous slab's state, or None.
        intensity_sum: The slab's _intensity_sum (_start_coefficients).
        method: The library method.
        slab: A slab of the method to solve on with the problem's own readout and trace
            (uploaded by each "cuda" solve), else None for the medium's (_slab) and tables.
        fill: The intensity's entries on a radial box's padding pixels (_on_rows).
        n_threads: Host threads of slab_solve (capped at RADIAL_THREADS on a radial grid).
        reduced: The reduced slab to solve on (_window), whose tables the problem holds, or None.

    Returns:
        The library's chi and the converged state (`_converged`).

    Raises:
        RuntimeError: If the solve does not reach RESIDUAL_SLACK x tolerance, or a class total
            of a wall-less medium is lost (_normalised).
    """
    tolerance = problem.tolerance
    start = _initial(medium, initial, intensity_sum, SLAB_LIBRARIES[method], reduced)
    if method == "cuda" and slab is None:
        problem = _device_tables(medium, problem, reduced)
    fresh = initial is not None and start is not initial.deviation
    solution = SLAB_LIBRARIES[method].slab_solve(
        _slab(medium, method, reduced) if slab is None else slab,
        _on_rows(medium, problem[0], fill),
        *problem[1:],
        initial=start,
        overwrite=fresh,
        **_slab_schedule(medium, method, n_threads),
    )
    state = _next_state(
        initial,
        solution.deviation,
        solution.residual,
        intensity_sum,
        _history_held(medium),
    )
    return _off_rows(medium, solution.chi), _converged(medium, state, tolerance)


def _device_tables(
    medium: "NonlocalMedium | TwoBeamMedium",
    problem: _LibraryProblem,
    reduced: WindowSlab | None,
) -> _LibraryProblem:
    """The solve's problem with the medium's readout and trace tables on the GPU.

    Kept in medium.slabs by ("tables", "cuda", whether reduced) from the first call, so that no
    solve uploads them again (265 MB, 62 ms a slab on the fit's 145 x 241 nodes, RTX 3050).

    Args:
        medium: The medium whose tables problem holds (_native_chi_map, _native_chi_maps).
        problem: cuda.slab_solve's (intensity, thermal, readout, trace, ...) arguments.
        reduced: The reduced slab whose tables (_slab_tables) problem holds, or None.

    Returns:
        problem with readout and trace replaced by their device copies.
    """
    key = ("tables", "cuda", reduced is not None)
    if key not in medium.slabs:
        medium.slabs[key] = (
            cuda.DeviceArray.from_host(problem.readout, np.complex128),
            cuda.DeviceArray.from_host(problem.trace, np.float64),
        )
    readout, trace = medium.slabs[key]
    return problem._replace(readout=readout, trace=trace)


def box_deviation(
    medium: "NonlocalMedium | TwoBeamMedium",
    deviation: Array | np.ndarray | cuda.DeviceArray,
) -> Array:
    """Delta of a state on the medium's box, ``(n_velocity, n_g, *box_shape)``, from any method's form.

    Args:
        medium: The medium the state was solved on.
        deviation: SlabState.deviation, or an entry of its history.

    Returns:
        delta = F - p_th. A slab solved on its window alone (SlabState) holds it on the window
        and window.MARGIN pixels around it: it is 0 beyond, not solved there.

    Raises:
        ValueError: If it fits no form of the medium's states.
    """
    layout = _state_layout(medium, deviation)
    if layout == "box":
        return jnp.asarray(deviation)
    else:
        return jnp.asarray(_on_box(medium, deviation, layout))


def _jax_initial(
    medium: "NonlocalMedium | TwoBeamMedium",
    initial: SlabState | None,
    box: tuple,
    intensity_sum: float,
) -> Array:
    """The initial deviation on the box for _solve, extrapolated from the state's deviations."""
    if initial is None:
        return jnp.zeros(box)
    else:
        deviations, coefficients = _start_terms(
            initial, _history_held(medium), intensity_sum
        )
        return _extrapolate(
            tuple(box_deviation(medium, d) for d in deviations), coefficients
        )


def _jax_state(
    medium: "NonlocalMedium | TwoBeamMedium",
    generator: Array,
    pixel_drive: Array,
    rhs: Array,
    tau: Array,
    initial: SlabState | None,
    intensity_sum: float,
    tolerance: float,
) -> SlabState:
    """Solve a slab by the jitted JAX GMRES, per class (_solve) or coupled (_solve_mixed).

    Args:
        medium: One-beam or two-beam medium.
        generator: Per-pixel S on the window, (n_velocity, n_g, n_g, *window).
        pixel_drive: Per-pixel (S - S0) p_th on the window, (n_velocity, n_g, *window).
        rhs: Right-hand side on the box, (n_velocity, n_g, *box).
        tau: Dwell time of the preconditioner, s.
        initial: Previous slab's state, or None.
        intensity_sum: The slab's _intensity_sum.
        tolerance: Relative residual of the linear solve.

    Returns:
        The converged SlabState.

    Raises:
        RuntimeError: If GMRES does not reach RESIDUAL_SLACK x tolerance, or a class total
            of a wall-less medium is lost (_normalised).
    """
    guess = _jax_initial(medium, initial, rhs.shape, intensity_sum)
    grid = medium.grid
    window_shape = grid.window_shape()
    offset = tuple(grid.offset)
    if float(jnp.linalg.norm(rhs)) == 0.0:
        state = _next_state(
            initial, jnp.zeros_like(rhs), 0.0, intensity_sum, _history_held(medium)
        )
    else:
        drive = _drive_norms(pixel_drive, medium.mask, window_shape, offset)
        arguments = (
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
        )
        if medium.transport.axial_redistribution:
            weights = medium.table.weights
            mixing = jnp.asarray(weights / np.sum(weights))
            solution, residual = _solve_mixed(
                *arguments,
                mixing,
                window_shape,
                offset,
                KRYLOV_DIMENSION,
                MAX_RESTARTS,
            )
        else:
            solution, residual = _solve(
                *arguments, window_shape, offset, KRYLOV_DIMENSION, MAX_RESTARTS
            )
        state = _next_state(
            initial, solution, float(residual), intensity_sum, _history_held(medium)
        )
    return _converged(medium, state, tolerance)


@dataclass(frozen=True)
class TwoBeamMedium:
    """Everything of a two-beam slab solve that does not depend on the intensity maps.

    Attributes:
        grid: Plane or radial grid.
        table: Two-beam pumping table.
        transport: Transport parameters.
        convolve: G * field over the grid's trailing axes (a jax Partial).
        mask: 1 inside the cell, 0 outside, on the box.
        outside: S with both beams off per class, (n_velocity, n_s, n_s), applied off the window.
        weight: Area weight of each box node for inner products: 1 on a plane, r on a radial grid.
        chi_zero: Line name mapped to its total chi with both beams off (thermal state); complex.
        slabs: Internal: method name mapped to its library's slab id, as NonlocalMedium.slabs,
            and the tables of the library methods, {("tables", "cell"): (thermal, readout, trace)}, the
            undersampled media, {("undersampling", f): medium}, the fine masks of the fine
            readouts, {("runs", f_x, f_y): runs}, and the readout and trace tables of method "cuda"
            on the GPU, {("tables", "cuda", whether reduced): (readout, trace)}, and the listed-node
            slabs of a trapped medium's closure, {("trapped", method): slab id}, and what closes a
            trapped plane, {"trapped": closures._TrappedPlane}, and its fine pixels' distances from the
            axis, {("radius", f_x, f_y): radius}.
        trapping: The photon sides of a trapped medium (two_beam_medium's trapping), or None:
            no trapping, every path as without the field.
    """

    grid: PlaneGrid | RadialGrid
    table: TwoBeamTable
    transport: Transport
    convolve: tree_util.Partial
    mask: Array
    outside: Array
    weight: Array
    chi_zero: dict[str, complex]
    slabs: dict = field(init=False, default_factory=dict, repr=False, compare=False)
    trapping: "TwoBeamPhotonSide | None" = None

    @property
    def wavelength(self) -> dict[str, float]:
        """Line name mapped to its vacuum wavelength, m."""
        return self.table.wavelength

    def __getstate__(self) -> dict:
        """State for copy, deepcopy and pickle, without the slab: the original's finalizer frees it."""
        return {**self.__dict__, "slabs": {}}


def _interpolate_listed(values, index, weight) -> Array:
    """Sum over the corners c of weight[c] values[index[c]]: index and weight (corners, *grid) -> (*grid, ...)."""
    table = jnp.asarray(values)
    shares = weight.reshape(weight.shape + (1,) * (table.ndim - 1))
    return jnp.sum(shares * table[index], axis=0)


def _at_pixels(nodes, fields, values) -> Array:
    """The table values at each pixel of a window, its axes last.

    Args:
        nodes: The table's two node axes, or None for one axis that lists nodes.
        fields: The pixels' places on both, or with None the index and the weight of the corners each
            pixel reads, (corners, *window) (the halves of native.listed_nodes).
        values: The table, its node axes first.
    """
    if nodes is None:
        found = _interpolate_listed(values, *fields)
    else:
        weights = (
            interpolation_weights(jnp.asarray(axis), field)
            for axis, field in zip(nodes, fields, strict=True)
        )
        found = interpolate_grid(jnp.asarray(values), *weights)
    return _move_grid_last(found, fields[-1].ndim - (nodes is None))


@functools.partial(jax.jit, static_argnames=("window_shape", "box_shape", "offset"))
def _two_beam_slab_data(
    intensities,
    nodes,
    generator,
    readouts,
    trace,
    thermal,
    convolve,
    mask,
    weight,
    window_shape,
    box_shape,
    offset,
    outside=None,
):
    """Per-pixel generator, readouts and trace on the window; right-hand side; dwell time; drive.

    As _slab_data, with bilinear interpolation in (I_f, I_d) (interpolate_grid). The dwell
    time is that of the drive map |(S - S0) s_th| per pixel, over classes and coordinates: for
    one weak beam it is proportional to the intensity, as in _slab_data, and with two beams
    it weighs each by the pumping it does. S0 is outside, else the first node of both axes
    (a trapped slab passes S(I = 0, R = 0)).

    nodes and intensities are _at_pixels' nodes and fields.
    """
    at_pixels = functools.partial(_at_pixels, nodes, intensities)
    pixel_generator = at_pixels(generator)
    pixel_readouts = tuple(at_pixels(readout) for readout in readouts)
    pixel_trace = at_pixels(trace)
    drive = at_pixels(_node_drive(generator, thermal, outside))
    window_mask = crop(mask, window_shape, offset)
    rhs = mask * convolve(embed(window_mask * drive, box_shape, offset))
    strength = jnp.sqrt(jnp.sum(drive * drive, axis=(0, 1)))
    tau = _dwell_time(
        embed(window_mask * strength, box_shape, offset), convolve, weight
    )
    return pixel_generator, pixel_readouts, pixel_trace, rhs, tau, drive


class PhotonSide(NamedTuple):
    """The photon solve of one line of a trapped medium: everything of it that does not depend on the slab.

    Attributes:
        trapped: The TrappedTable or TwoBeamTrappedTable; its table is the medium's.
        decay_rate: Natural decay rate Gamma of the line, s^-1.
        cell_radius: Wall radius R, m.
        pixels: Radius of each window pixel of the medium's grid, m: (n,) on a radial grid,
            (Wx, Wy) on a plane grid. The slab tables' last node axis.
        radius: Photon-grid nodes r_k, m, _photon_radii(photon_nodes, R), (n_k,).
        nodes: Last node axis of the slab tables: 0, then radius, (n_k + 1,); node 0
            takes the rates of r_1 (interpolation_weights is linear on [0, r_1]).
        absorption: Absorption k_F(nu) of each component (trapping.component_spectra), 1/m.
        emission: Voigt emission weights of each component (trapping.voigt_emission).
        chords: S(s) of each component (trapping.chord_table) up to 2 R W / p_th,F, the
            longest bleached flight: b_F = a_F / p_th,F <= W / p_th,F, a_F <= 1 per atom
            in each class and W the sum of the Doppler weights (table.weights; 1 + 1.3e-6
            from 13 uniform classes, 2.821 at 3).
        transfer: q C[G, F]: component_transfer times q = Gamma / (Gamma + Gamma_loc), the
            share of excited atoms that decay before the table's local rate replaces them.
        thermal: Thermal population p_th,F of each ground F, (n_F,).
        redistributed: p = Gamma_self / (Gamma + Gamma_self): the share of the laser
            excitation's emission that self-broadening collisions redistribute onto the
            line; the rest is Rayleigh light at the laser frequency, not trapped
            (docs/explanation/radiation-trapping.md, The source).
        inside: Flat index in the window of each in-cell pixel (pixels < R): in order.
        loss: Collisional loss of the trapped excitation (_survival); None: no loss.
    """

    trapped: TrappedTable | TwoBeamTrappedTable
    decay_rate: float
    cell_radius: float
    pixels: np.ndarray
    radius: np.ndarray
    nodes: np.ndarray
    absorption: tuple[np.ndarray, ...]
    emission: tuple[np.ndarray, ...]
    chords: "tuple[CubicSpline, ...]"
    transfer: np.ndarray
    thermal: np.ndarray
    redistributed: float
    inside: np.ndarray
    loss: ExcitationLoss | None = None


class TwoBeamPhotonSide(NamedTuple):
    """The photon sides of a trapped two-beam medium, which share their nodes and pixels.

    Attributes:
        trapped: The TwoBeamTrappedTable; its table is the medium's.
        lines: Line name mapped to its PhotonSide, in TWO_BEAM_LINES order; a slab's closure keeps
            the lines whose beam has light in the cell (closures._trapped_chi_maps).
    """

    trapped: TwoBeamTrappedTable
    lines: dict[str, PhotonSide]


class TrappingClosure(NamedTuple):
    """The closed trapping rates of one slab and what the closure took.

    With two beams n_F counts the ground F of both lines, in TWO_BEAM_LINES order: 4. The rates, bleach
    and drift of a line without light in the cell are 0, and jacobian and steps leave its rows out.

    Attributes:
        rates: R_F on the photon nodes, s^-1, (n_F, n_k); the next slab's start.
        bleach: Absorption scale b_F = a_F / p_th,F on the photon nodes, (n_F, n_k).
        residual: Largest |ln Phi_F(R) - ln R_F| over F and photon nodes at rates.
        evaluations: Closure evaluations (one slab solve and one photon side each) on a
            radial grid, the n_F of each _local_jacobian among them.
        slab_seconds: Wall time of the slab tables and solves, s.
        photon_seconds: Wall time of the photon sides, s.
        jacobian: d(ln Phi - ln R) / d ln R at rates, flattened (n_F n_k, n_F n_k):
            `_local_jacobian`, then projected Broyden updates (`_updated`); the next slab's start.
        steps: The steps in ln R whose residual changes jacobian reproduces, oldest first,
            (n_kept, n_F n_k); the next slab's start.
        drift: ln R of this slab minus that of the slab it started from, (n_F, n_k); 0 on a
            slab started cold (_closure_start). The next slab starts from ln R + drift.
        slab: On a plane, the state of the radial slab the rates were closed on, without its closure
            (closures._plane_readings); None on a radial grid.
    """

    rates: np.ndarray
    bleach: np.ndarray
    residual: float
    evaluations: int
    slab_seconds: float
    photon_seconds: float
    jacobian: np.ndarray
    steps: np.ndarray
    drift: np.ndarray
    slab: SlabState | None = None

    def restart(self) -> "TrappingClosure":
        """This closure as the first slab's of a new sequence (SlabState.restart): no drift, its radial slab restarted."""
        slab = None if self.slab is None else self.slab.restart()
        return self._replace(drift=np.zeros_like(self.drift), slab=slab)


class TransferClosure(NamedTuple):
    """The closed excitation-transfer mean fields of one slab and what the closure took.

    Attributes:
        field: Mean fields mu (partner-level populations) on the closure's nodes, (n, n_levels), per atom of
            the Doppler weights (Rates.transfer_field); the next slab's start.
        radius: Radius of the nodes, m, (n,): every in-cell window pixel in row-major order
            (_transfer_pixel_step; the tests pass a per-node step on chosen nodes). A next slab on
            other nodes starts cold.
        intensity: I on the nodes, W/m^2, (n,): a next slab on the same nodes starts from
            field + mu*(I_next) - mu*(I) + drift (_transfer_start).
        drift: The nonlocal remainder field - mu*(I) of this slab minus that of the slab it
            started from, (n, n_levels); 0 on a slab started cold. The next slab starts from
            field + mu*(I_next) - mu*(I) + drift (_transfer_start); SlabState.restart() zeroes it.
        change: max |mu(slab at field) - field| of the last slab solve.
        iterations: Slab solves of the closure.
        seconds: Wall time of the closure, s.
    """

    field: np.ndarray
    radius: np.ndarray
    intensity: np.ndarray
    drift: np.ndarray
    change: float
    iterations: int
    seconds: float
