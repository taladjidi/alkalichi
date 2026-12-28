"""Tier 2 slabs whose rates depend on their own solution: radiation trapping and excitation transfer.

_trapped_chi_map closes the trapping rates R_F(r) of a PhotonSide with the slab solved at them, by
projected Broyden steps in ln R. _transfer_chi_map closes the excited populations mu of the
excitation transfer by Anderson mixing. Both solve their slabs with alkalichi.slab.
"""

import functools
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from alkalichi import native, trapping
from alkalichi.ballistic import (
    PlaneGrid,
    RadialGrid,
    crop,
    embed,
)
from alkalichi.basis import build_basis
from alkalichi.liouvillian import (
    build_superoperators,
    component_transfer,
    ground_projectors,
)
from alkalichi.pumping import (
    PumpingTable,
    TableNodes,
    TransferTerms,
    TrappedSlice,
    TrappedTable,
    interpolate_rows,
    interpolation_weights,
    table_nodes,
    trapped_slice,
)
from alkalichi.rates import (
    excitation_loss_rate,
    redistributed_share,
)
from alkalichi.slab import (
    KRYLOV_DIMENSION,
    MAX_RESTARTS,
    SLAB_LIBRARIES,
    NonlocalMedium,
    PhotonSide,
    SlabState,
    TransferClosure,
    Transport,
    TrappingClosure,
    _chi,
    _dwell_time,
    _history_held,
    _intensity_sum,
    _jax_state,
    _keep_slab,
    _library_solve,
    _LibraryProblem,
    _move_grid_last,
    _next_state,
    _node_drive,
    _on_host,
    _two_beam_slab_data,
    _window_radius,
)

TRAPPING_PHOTON_NODES = 64  # photon-grid annuli of a trapped medium (64-128 suffice; bleached operator 0.3 s at 64 with its own chord table, 0.5 ms with the PhotonSide's, native, benchmarks/profiles/2026-12-22-cylinder-operator.md)


TRAPPING_NODE_STRETCH = 2.5  # dimensionless sinh stretch a of the photon nodes (_photon_radii): spacing a / sinh(a) = 0.41 R / K on the axis, below R / K out to 0.36 R, 2.5 R / K at the wall. The flat annuli of cylinder_operator err to first order in the spacing where the beam varies; record table, -2.5 GHz, 5 W, w 2.23 mm, sigma_vc 1e-18 m^2, 256 radial points: ln R_F2(0) of K 64 sits 0.078 below K 128 on radial_grid's nodes (Bessel zeros, near uniform), 0.025 here; on the photon side alone, a = 0 (uniform) / 1.5 / 2 / 2.5 / 3 shift ln Phi_F2(0) by 0.065 / 0.039 / 0.029 / 0.022 / 0.019 from K 64 to 128, and a = 3 leaves a 256^2 plane annulus without a pixel at K 64


TRAPPING_NODE_MIDPOINT = 0.5  # dimensionless; photon node k = 0..K-1 sits at u_k = (k + 0.5) / K, the middle of its cell in the stretched coordinate u (_photon_radii)


TRAPPING_CLOSURE_ITERATIONS = 80  # quasi-Newton steps of a slab's closure before RuntimeError; the slowest case found takes 48 evaluations (150 C, -0.5 GHz, 0.5 W, radial 128, 32 photon nodes, 2026-12-22)


TRAPPING_CLOSURE_SHARE = 3.0  # closure tolerance, on max |ln Phi - ln R|, over chi_map's tolerance: at 3 the largest error of chi, over max|chi|, against a march at 1e-7 is 1.0e-5 (radial, 5 W), 1.2e-5 (working point), 1.3e-5 (near resonance) and 5.0e-6 (plane 512^2, metal, slab share 1e-2), that of a slab without trapping at the same tolerance 1e-5 being 2.0e-5, 3.1e-5, 4.1e-4 and 3.7e-6; 67, 51, 251 and 554 ms a warm slab against 112, 96, 821 and 599 ms at 1 (M3 Max, 2026-12-26)


TRAPPING_SLAB_SHARE = 1e-2  # slab tolerance over chi_map's tolerance at the start of a trapped closure on a radial grid (_Closure.tighten lowers it): at 1e-7 the slab noise in ln Phi on the record march is 1.9e-7 native (its float32 basis, NATIVE_DEVIATION_FLOOR in tests/test_pumping.py), 2.7e-7 jax, under 1/100 of the closure's 3e-5 (s3-record-native.log, s3-record-jax.log)


TRAPPING_PLANE_SLAB_SHARE = 3e-2  # TRAPPING_SLAB_SHARE of a plane grid: mean of two 100-slab marches at 512^2, 429 ms a slab metal, 513 native, 679 cuda, against 525, 575 and 791 at 1e-2; at 1e-1 464, 594 and 790, 74 of 600 slabs taking more than 6 evaluations (6 at 3e-2, 8 at 1e-2). Near resonance 4.2 s metal and 6.6 s native at both 3e-2 and 1e-2. Error of chi 5.8e-6 against 5.1e-6 of max|chi|, near resonance 8.0e-6 against 5.9e-6. A radial grid near resonance takes 416 ms at 3e-2 against 264 at 1e-2 (M3 Max, RTX 3050 for cuda, 2026-12-26)


TRAPPING_SHARE_STEP = 0.1  # factor of the slab share each time no step lowers the residual (_Closure.tighten)


TRAPPING_SLAB_SHARE_MIN = (
    1e-4  # smallest slab share; a closure that still finds no step raises RuntimeError
)


TRAPPING_RESPONSE_SHIFT = 1e-2  # shift of ln R_F, every node of one F at once, that gives the slab's local response (_local_jacobian)


TRAPPING_JACOBIAN_STEP = (
    1e-4  # difference step in ln R of the photon side alone (_local_jacobian)
)


TRAPPING_STEP_MAX = 3.0  # largest |d ln R| of a closure step: a factor 20 in R


TRAPPING_BACKTRACKS = (
    5  # tries of a closure step, each TRAPPING_BACKTRACK of the last (_descended)
)


TRAPPING_BACKTRACK = 0.5  # factor of each shrinking


TRAPPING_SLOW_STEP = (
    0.25  # ratio of the residual's norms above which a step is slow (_closed_unknowns)
)


TRAPPING_CURVED_RESIDUAL = 0.3  # max |residual| above which a slow step rebuilds the Jacobian. Below it Broyden's updates learn the atoms' transport, which a rebuild would lose: rebuilding there too takes 68 evaluations against 20 (150 C, -2.5 GHz, 5 W, radial 128, 32 photon nodes, native, 2026-12-22); also the residual above which the previous slab's rates are no start (_closure_start): there a cold start takes 5-19 evaluations, the warm one 11-125 or fails (150 C, -2.5 GHz, 5 W state reused at 3.75 W to 0.1 mW or 0.4-1.5 x the waist, 8 to 64 photon nodes); at 100 C, -0.25 GHz and 130 C, -0.5 GHz 7-36 against 10-78 or a failure (native, M3 Max, 2026-12-22)


TRAPPING_NOISE_RESIDUAL = 100.0  # residual over the closure's tolerance (_Closure.goal) below which a failed step is put down to the slab solve's error


TRAPPING_STEPS_KEPT = 40  # closure steps, the earlier slabs' included, whose residual changes the Jacobian goes on reproducing (_updated): a warm slab of a 16-slab march takes 5.0 evaluations with them, 6.3 with the steps of its own slab alone, 7.4 with plain Broyden updates, 4.9 with 100 (150 C, -2.5 GHz, 5 W, radial 256, 64 photon nodes, native, M3 Max, 2026-12-22)


TRAPPING_STEP_SHARE = 0.1  # least share of a step's norm that the projection off the kept steps leaves (_updated); 0.03 takes 4.8 evaluations a slab on that march


TRAPPING_STEP_RANK = 1e-3  # share of a kept step's norm outside the newer ones below which it is no direction of its own (_updated)


TRANSFER_ANDERSON_DEPTH = 3  # earlier iterates in the closure's Anderson mixing


TRANSFER_CLOSURE_ITERATIONS = (
    30  # slab solves of a transfer closure before RuntimeError
)


TRANSFER_SLAB_SHARE = 1e-1  # slab tolerance inside a transfer closure over chi_map's tolerance. With TRANSFER_CLOSURE_SHARE 1, the closed chi's distance to a 10x tighter closure, against a transfer-free slab's at tolerance 1e-5 to one at 1e-7 (of max|chi - chi0|): after an 8-slab march losing 1 % of the power per slab 4.1e-6 against 1.4e-5 (plane 256^2 at 50 um) and 5.9e-6 against 1.4e-5 (radial 1024); cold 1.1e-5 against 4.7e-6 and 1.5e-5 against 1.6e-5; shares 1, 1 give 6.9e-5 after the march on the radial grid. 0.61 s per plane slab against 2.27 s at shares 1e-2, 1e-1 without the drift (native CPU, M3 Max, 150 C, -2.5 GHz, 5 W, 2026-12-17)


TRANSFER_CUDA_PLANE_SLAB_SHARE = 3e-1  # TRANSFER_SLAB_SHARE of a plane grid on cuda, at the default tolerance 1e-5 the smallest share whose slab solves keep the float32 drive solve (tolerance >= 3e-6, cuda.py). 512^2, RTX 3050, mean of a warm slab, two marches each: 363 ms against 487 at 1e-1 (150 C, -2.5 GHz, 5 W, 20 slabs), 2.81 s against 4.08 near resonance (120 C, -0.5 GHz, 0.5 W, 10 slabs). Largest error after the third slab, of max|chi - chi0| against a native march at tolerance 1e-6: 1.4e-5 against 1.3e-5, near resonance 1.0e-5 against 2.9e-6. Not on metal or native: near resonance 4.9e-5 against 4.3e-6 and 2.6e-5 against 1.1e-5 (M3 Max, 15 slabs, 2026-12-28)


TRANSFER_BASE_TERMS = 1  # base terms of a transfer slab's table (native.slab_create n_base): X_i, then its n_levels - 1 slopes dX_i/dd_j (TransferTerms, _transfer_tables)


TRANSFER_CLOSURE_SHARE = 1.0  # closure tolerance over chi_map's tolerance: max |mu(slab at mu) - mu| per atom on the transfer nodes (Doppler weights summing to ~1); measured with TRANSFER_SLAB_SHARE


class _Secant(NamedTuple):
    """The closure's Jacobian d(ln Phi - ln R) / d ln R, (n, n), and the steps in ln R whose residual changes it reproduces, oldest first, (n_kept, n); n = n_F n_k."""

    jacobian: np.ndarray
    steps: np.ndarray


class _Evaluation(NamedTuple):
    """One closure evaluation at unknowns x = ln R: chi, slab state, the photon side's R, d, a and P (_photon_rates), Phi(R) and the bleach."""

    unknowns: np.ndarray
    chi: Array
    state: SlabState
    sources: Sequence[np.ndarray]
    rates: np.ndarray
    bleach: np.ndarray


@dataclass
class _Closure:
    """Mutable record of a slab's closure: its inputs, its latest evaluation, its counters and its tables, overwritten by each evaluation."""

    medium: NonlocalMedium
    photon: PhotonSide
    intensity: np.ndarray
    initial: SlabState | None
    tolerance: float
    method: str
    n_threads: int = native.N_THREADS
    slab_share: float = TRAPPING_SLAB_SHARE
    last: _Evaluation | None = None
    tables: TrappedSlice | None = None
    evaluations: int = 0
    slab_seconds: float = 0.0
    photon_seconds: float = 0.0

    @property
    def goal(self) -> float:
        """The closure's tolerance on max |ln Phi - ln R|."""
        return TRAPPING_CLOSURE_SHARE * self.tolerance

    @functools.cached_property
    def nodes(self) -> TableNodes:
        """The slab-table nodes its pixels read (_used_nodes): they and the intensity are fixed."""
        return _used_nodes(self.medium.table.intensities, self.photon, self.intensity)

    def evaluate(self, unknowns: np.ndarray) -> _Evaluation:
        """The _closure_evaluation at the unknowns, kept as the latest."""
        self.last = _closure_evaluation(self, np.asarray(unknowns, dtype=float))
        return self.last

    def residual(self, unknowns: np.ndarray) -> np.ndarray:
        """The _log_gap of the evaluation at the unknowns."""
        return _log_gap(self.evaluate(unknowns))

    def tighten(self, worst: float) -> None:
        """Lower the slab share by TRAPPING_SHARE_STEP, down to TRAPPING_SLAB_SHARE_MIN.

        Raises:
            RuntimeError: If it is there already; worst is the residual the message gives.
        """
        if self.slab_share <= TRAPPING_SLAB_SHARE_MIN:
            raise RuntimeError(
                f"trapping closure: no step lowers the residual {worst:.3e} "
                f"({self.evaluations} evaluations, slab tolerance "
                f"{self.slab_share * self.tolerance:.0e})"
            )
        self.slab_share = max(
            TRAPPING_SLAB_SHARE_MIN, TRAPPING_SHARE_STEP * self.slab_share
        )


def _photon_side(
    trapped: TrappedTable,
    photon_nodes: int,
    grid: PlaneGrid | RadialGrid,
    cell_radius: float,
    spectra=None,
) -> PhotonSide:
    """The PhotonSide of a TrappedTable on photon_nodes annuli of the cell.

    Args:
        trapped: The TrappedTable.
        photon_nodes: Photon-grid nodes.
        grid: The medium's grid (_check_trapped).
        cell_radius: Wall radius R, m, finite.
        spectra: Component spectra (trapping.component_spectra), ascending F; None computes
            them on the hyperfine basis of the table's isotope and line at its temperature,
            at the rates of the table (trapped.collision).

    Returns:
        The PhotonSide.

    Raises:
        ValueError: If a photon annulus of a plane grid holds no pixel (_annuli).
    """
    table = trapped.table
    basis = build_basis(table.isotope, (table.line,), "hyperfine")
    rates = trapped.collision
    if spectra is None:
        sup = build_superoperators(basis)
        spectra = trapping.component_spectra(basis, sup, table.line, rates)
    thermal = ground_projectors(basis).diagonal(axis1=1, axis2=2) @ np.asarray(
        basis.rho_thermal
    )
    emission = tuple(trapping.voigt_emission(spectrum) for spectrum in spectra)
    radius = _photon_radii(photon_nodes, cell_radius)
    pixels, intervals, inside, starts = _photon_pixels(grid, radius, cell_radius)
    decay_rate = trapped.decay_rate
    reach = 2 * cell_radius * float(np.sum(table.weights))
    return PhotonSide(
        trapped=trapped,
        cell_radius=cell_radius,
        pixels=pixels,
        radius=radius,
        nodes=np.concatenate([[0.0], radius]),
        absorption=tuple(spectrum.absorption for spectrum in spectra),
        emission=emission,
        chords=tuple(
            trapping.chord_table(reach / p, spectrum.absorption, weights)
            for spectrum, weights, p in zip(spectra, emission, thermal, strict=True)
        ),
        transfer=decay_rate
        / (decay_rate + table.local_rate)
        * component_transfer(basis, table.line),
        thermal=thermal,
        redistributed=float(
            redistributed_share(decay_rate, float(rates.self_broadening))
        ),
        intervals=intervals,
        inside=inside,
        starts=starts,
    )


def _photon_pixels(
    grid: PlaneGrid | RadialGrid, radius: np.ndarray, cell_radius: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """PhotonSide.pixels, .intervals, .inside and .starts of a grid on the photon nodes radius.

    Raises:
        ValueError: If a photon annulus of a plane grid holds no pixel (_annuli).
    """
    pixels = _window_radius(grid)
    intervals = _intervals(np.concatenate([[0.0], radius]), pixels)
    inside = np.flatnonzero(pixels < cell_radius)
    if isinstance(grid, RadialGrid):
        return pixels, intervals, inside, None
    else:
        annuli = _annuli(pixels.ravel()[inside], radius, cell_radius)
        counts = np.bincount(annuli, minlength=radius.size)
        starts = np.cumsum(counts) - counts
        return pixels, intervals, inside[np.argsort(annuli, kind="stable")], starts


def _intervals(nodes: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Lower node index of each value's interval on nodes, as interpolation_weights finds it."""
    return np.searchsorted(nodes[1:-1], np.clip(values, 0.0, nodes[-1]), side="right")


def _photon_radii(count: int, cell_radius: float) -> np.ndarray:
    """Photon-node radii r_k = R sinh(a u_k) / sinh(a), u_k = (k + 1/2) / K, graded toward the axis.

    a = TRAPPING_NODE_STRETCH. The annuli (bounds 0, the midpoints, R) are narrowest on the
    axis, where the beam makes the excitation vary and the flat annuli of cylinder_operator
    err to first order in their width.

    Args:
        count: Photon nodes K.
        cell_radius: Wall radius R, m.

    Returns:
        r_k, m, strictly increasing in (0, R), (K,).
    """
    u = (np.arange(count) + TRAPPING_NODE_MIDPOINT) / count
    return (
        cell_radius
        * np.sinh(TRAPPING_NODE_STRETCH * u)
        / np.sinh(TRAPPING_NODE_STRETCH)
    )


def _annuli(pixels: np.ndarray, radius: np.ndarray, cell_radius: float) -> np.ndarray:
    """The photon annulus of each in-cell pixel radius: bounds 0, the midpoints of radius, R.

    Raises:
        ValueError: If an annulus holds no pixel (the grid too coarse for the photon nodes).
    """
    annuli = np.searchsorted((radius[1:] + radius[:-1]) / 2, pixels, side="right")
    counts = np.bincount(annuli, minlength=radius.size)
    if not np.all(counts):
        raise ValueError(
            f"photon annuli {np.flatnonzero(counts == 0).tolist()} of the plane grid hold no "
            f"pixel: use fewer photon_nodes than {radius.size} or a finer grid"
        )
    else:
        return annuli


def _check_trapped(
    grid: PlaneGrid | RadialGrid, table: PumpingTable, transport: Transport, trapped
) -> None:
    """Raise ValueError unless a trapped medium is on trapped.table, of a finite cell, which a plane window holds.

    The photon side reads the slab on the window only: a cell pixel off it would emit nothing.
    """
    radius = grid.radius()
    inside = radius < transport.cell_radius
    window = crop(inside, grid.window_shape(), tuple(grid.offset))
    if table is not trapped.table:
        raise ValueError("a trapped medium needs table = trapping.table")
    elif not math.isfinite(transport.cell_radius):
        raise ValueError("a trapped medium needs a finite cell radius")
    elif np.count_nonzero(window) != np.count_nonzero(inside):
        raise ValueError(
            f"a trapped medium's window must hold the cell: {np.count_nonzero(inside)} cell "
            f"pixels, {np.count_nonzero(window)} of them on the window"
        )


def _axis_rates(rates: np.ndarray) -> np.ndarray:
    """Rates on the photon nodes (n_F, n_k) -> on the slab tables' axis 0, r_1, ..., r_k: (n_F, n_k + 1)."""
    return np.concatenate([rates[:, :1], rates], axis=1)


def _used_nodes(
    intensities: np.ndarray, photon: PhotonSide, intensity: np.ndarray
) -> TableNodes:
    """The nodes of a slab's (I, r) tables that the window pixels read, those outside the cell too (chi is read there).

    Args:
        intensities: Slab-table intensities, W/m^2.
        photon: The PhotonSide: its pixels' radius and the radius nodes.
        intensity: I on the window, W/m^2, of photon.pixels' shape.
    """
    lower = np.zeros((intensities.size, photon.nodes.size), dtype=bool)
    lower[_intervals(intensities, intensity), photon.intervals] = True
    used = lower.copy()
    used[1:] |= lower[:-1]
    used[:, 1:] |= lower[:, :-1]
    used[1:, 1:] |= lower[:-1, :-1]
    used[:2, :2] = True  # a radial box's padding pixels, I = r = 0 (_on_rows)
    return table_nodes(photon.trapped, used)


def _trapped_jax_solve(
    medium: NonlocalMedium,
    defect: tuple[np.ndarray, np.ndarray],
    intensity: np.ndarray,
    tables: TrappedSlice,
    initial: SlabState | None,
    tolerance: float,
) -> tuple[Array, SlabState]:
    """The readouts (R, *window), chi first, and state of the slab of tables on a radius axis by the JAX GMRES (_jax_state).

    The pixel radius is the second node axis (_two_beam_slab_data): defect is the radius of
    each window pixel and the tables' radius nodes (PhotonSide.pixels and .nodes). The drive
    is taken against S0 = medium.outside, as the library's drive_table.
    """
    pixels, nodes = defect
    grid, table = medium.grid, medium.table
    window_shape = grid.window_shape()
    offset = tuple(grid.offset)
    thermal = jnp.asarray(table.thermal)
    n_velocity, n_ground = tables.generator.shape[1:3]
    generator = np.zeros((*tables.readouts.shape[1:3], n_velocity, n_ground, n_ground))
    generator.reshape(-1, n_velocity, n_ground, n_ground)[tables.nodes] = (
        tables.generator
    )
    pixel_generator, pixel_readouts, pixel_trace, rhs, tau, drive = _two_beam_slab_data(
        (jnp.asarray(intensity), jnp.asarray(pixels)),
        (jnp.asarray(table.intensities), jnp.asarray(nodes)),
        generator,
        tuple(tables.readouts),
        tables.trace,
        thermal,
        medium.convolve,
        medium.mask,
        medium.weight,
        window_shape,
        tuple(grid.box_shape),
        offset,
        medium.outside,
    )
    intensity_sum = _intensity_sum(grid, intensity)
    state = _jax_state(
        medium,
        pixel_generator,
        drive,
        rhs,
        tau,
        initial,
        intensity_sum,
        tolerance,
    )
    window = crop(state.deviation, window_shape, offset)
    readings = jnp.stack(
        [_chi(window, thermal, r, pixel_trace) for r in pixel_readouts]
    )
    return readings, state


def _trapped_slab(
    medium: NonlocalMedium, nodes: np.ndarray, tables: TrappedSlice, method: str
) -> int:
    """The radius-axis slab of library method, its S that of tables at their nodes.

    Created on the medium's first closure evaluation (the pixel radius as its defect axis,
    nodes as its radius nodes, the table's own S at every radius) and kept in medium.slabs by
    ("trapped", method); each evaluation replaces S at tables.nodes (slab_set_tables), the
    nodes the pixels read.
    """
    library = SLAB_LIBRARIES[method]
    key = ("trapped", method)
    if key not in medium.slabs:
        generator = np.asarray(medium.table.generator)[:, None]
        _keep_slab(
            medium,
            key,
            method,
            np.broadcast_to(
                generator, (generator.shape[0], nodes.size, *generator.shape[2:])
            ),
            medium.table.intensities,
            defect_nodes=nodes,
        )
    library.slab_set_tables(medium.slabs[key], tables.generator, tables.nodes)
    return medium.slabs[key]


def _trapped_library_solve(
    medium: NonlocalMedium,
    defect: tuple[np.ndarray, np.ndarray],
    intensity: np.ndarray,
    tables: TrappedSlice,
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[Array, SlabState]:
    """The readouts (R, *window), chi first, and state of the slab of the tables by ak_slab_solve of library method (_trapped_slab); defect as _trapped_jax_solve's.

    n_threads: host threads of the slab solve.
    """
    pixels, nodes = defect
    problem = _LibraryProblem(
        intensity=np.stack((intensity, pixels)),
        thermal=medium.table.thermal,
        readout=tables.readouts,
        trace=tables.trace,
        tolerance=tolerance,
        krylov_dimension=KRYLOV_DIMENSION,
        max_restarts=MAX_RESTARTS,
    )
    readings, state = _library_solve(
        medium,
        problem,
        initial,
        _intensity_sum(medium.grid, intensity),
        method,
        _trapped_slab(medium, nodes, tables, method),
        n_threads=n_threads,
    )
    return jnp.asarray(readings), state


def _on_photon_nodes(photon: PhotonSide, reading: np.ndarray) -> np.ndarray:
    """A paired readout on the window at the photon nodes, (2, n_k): the in-cell pixels' annulus mean (plane grid), else linear in r.

    Args:
        photon: The PhotonSide.
        reading: row_F1 + i row_F2 on the window, complex, of photon.pixels' shape.
    """
    values = reading.ravel()[photon.inside]
    rows = (values.real, values.imag)
    if photon.starts is None:
        radius = photon.pixels[photon.inside]
        return np.array([np.interp(photon.radius, radius, v) for v in rows])
    else:
        counts = np.diff(photon.starts, append=photon.inside.size)
        sums = np.add.reduceat(np.array(rows), photon.starts, axis=1, dtype=float)
        return sums / counts


def _survival(photon: PhotonSide, decay: np.ndarray) -> np.ndarray | None:
    """Share w of the excited atoms on the photon nodes that emit instead of losing their excitation.

    w = 1 / (1 + lambda(n) / (Gamma + Gamma_loc)), lambda = excitation_loss_rate at the slab's
    excited fraction n = sum_F d_F: an excited atom decays at Gamma, is replaced at the
    table's local rate, or loses its excitation at lambda. n is the slab's, solved without
    the loss: lambda / Gamma is 4e-3 on the axis of the working point, so the loss enters
    through the photon solve, where it acts at every scattering.

    Args:
        photon: The PhotonSide.
        decay: Emission d_F per atom in units of Gamma on the photon nodes, (n_F, n_k).

    Returns:
        w, (n_k,); None if the photon side has no loss.
    """
    if photon.loss is None:
        return None
    rate = excitation_loss_rate(photon.loss, decay.sum(axis=0))
    trapped = photon.trapped
    return 1 / (1 + rate / (trapped.decay_rate + trapped.table.local_rate))


def _photon_rates(
    photon: PhotonSide,
    rates: np.ndarray,
    decay: np.ndarray,
    uptake: np.ndarray,
    pumped: np.ndarray,
    n_threads: int = native.N_THREADS,
) -> tuple[np.ndarray, np.ndarray]:
    """Phi(R): the rates at which the slab's emission would be absorbed again, and the bleach b_F.

    b_F = a_F / p_th,F bleaches each component's operator. Each F emits
    e = w (p d_L + T^T R a / Gamma) per atom: d_L = d - T^T P / Gamma is the laser's own emission,
    the slab's (d_F, decay rows: its excited atoms, laser and trapping excited, decaying into F)
    less the trapping excitation's, p = photon.redistributed the share of it that
    self-broadening redistributes onto the line (the rest is untrapped Rayleigh light),
    T^T R a / Gamma the light absorbed at the rates R and emitted again, all on the line, T = q C
    the transfer and w the survival (_survival; 1 without photon.loss). The rates are closed
    where this light, absorbed (trapped_rates: g = Gamma M e / a), gives back R.

    g itself is a poor iterate: in a thick vapour nearly all of it is re-emitted trapping light,
    which answers R at once, so that g - R says little on how far R is. ln Phi sums those
    re-emissions: with G the gain of ln g in ln R through one of them (rescattering_gain),
    ln Phi = ln R + (1 - G)^-1 ln(g / R). Phi has the fixed point of g and is positive whatever
    the iterate. The gain takes at most the share d / (T^T R a / Gamma) of the re-emission, which
    an iterate far above the closed rates passes.

    P is the uptake rows weighted by the rate of their table node (pumped), so that it takes the
    interpolation of the decay rows it is subtracted from. It is not R a, R at the photon node
    times a's annulus mean: d - T^T R a / Gamma can be negative where the laser's emission is small.

    At R = 0 there is no logarithm: Phi(0) is the laser's emission alone with every re-emission
    summed (component_holstein_solve of the sources p T^-T d).

    Args:
        photon: The PhotonSide.
        rates: R_F on the photon nodes, s^-1, (n_F, n_k): all positive, or all 0.
        decay: Emission d_F per atom in units of Gamma on the photon nodes, (n_F, n_k).
        uptake: Net uptake a_F per atom on the photon nodes, (n_F, n_k).
        pumped: P_F, the trapping uptake per atom on the photon nodes, s^-1, (n_F, n_k).
        n_threads: Threads of the cylinder operators' line quadrature, at most one per physical core
            is used.

    Returns:
        Phi(R) and b_F, each (n_F, n_k). Phi is nan everywhere if a bleach is not positive: the
        atoms there would amplify the trapped light.
    """
    bleach = uptake / photon.thermal[:, None]
    if np.all(rates == 0) and np.all(bleach > 0):
        return _laser_rates(photon, decay, bleach, n_threads), bleach
    gap, gain = _photon_gap(photon, rates, decay, uptake, pumped, n_threads)
    growth = trapping.dense_solve(np.eye(rates.size) - gain, gap)
    return rates * np.exp(growth.reshape(rates.shape)), bleach


def _laser_rates(
    photon: PhotonSide, decay: np.ndarray, bleach: np.ndarray, n_threads: int
) -> np.ndarray:
    """Phi(0) of _photon_rates from the emission d_F and the bleach b_F at R = 0, (n_F, n_k) each."""
    operators = _photon_operators(photon, bleach, n_threads)
    sources = photon.redistributed * trapping.dense_solve(photon.transfer.T, decay)
    excitation = trapping.component_holstein_solve(
        operators, sources, photon.transfer, _survival(photon, decay)
    )
    return trapping.trapped_rates(
        operators, excitation, bleach, photon.thermal, photon.trapped.decay_rate
    )


def _photon_operators(
    photon: PhotonSide, bleach: np.ndarray, n_threads: int
) -> list[trapping.CylinderOperator]:
    """The collision probabilities of each component at the bleach b_F > 0, (n_F, n_k)."""
    return [
        trapping.cylinder_operator(
            photon.radius,
            photon.cell_radius,
            k,
            e,
            b,
            table=chords,
            n_threads=n_threads,
        )
        for k, e, b, chords in zip(
            photon.absorption, photon.emission, bleach, photon.chords, strict=True
        )
    ]


def _photon_gap(
    photon: PhotonSide,
    rates: np.ndarray,
    decay: np.ndarray,
    uptake: np.ndarray,
    pumped: np.ndarray,
    n_threads: int,
) -> tuple[np.ndarray, np.ndarray]:
    """ln(g / R), (n_F n_k,), and the gain G of _photon_rates, (n_F n_k, n_F n_k), at its arguments, R > 0.

    Both are nan if a bleach is not positive.
    """
    decay_rate, thermal = photon.trapped.decay_rate, photon.thermal
    bleach = uptake / thermal[:, None]
    if np.any(bleach <= 0):
        return np.full(rates.size, np.nan), np.full((rates.size, rates.size), np.nan)
    operators = _photon_operators(photon, bleach, n_threads)
    survival = _survival(photon, decay)
    emitting = np.ones(photon.radius.size) if survival is None else survival
    laser = decay - photon.transfer.T @ pumped / decay_rate
    absorbed = rates * uptake
    rescattered = photon.transfer.T @ absorbed / decay_rate
    emission = emitting * (photon.redistributed * laser + rescattered)
    gross = trapping.trapped_rates(operators, emission, bleach, thermal, decay_rate)
    gain = trapping.rescattering_gain(
        operators,
        photon.transfer,
        absorbed,
        emitting * np.minimum(1.0, decay / rescattered),
        gross * uptake,
    )
    return np.log(gross / rates).ravel(), gain


def _closure_evaluation(closure: _Closure, unknowns: np.ndarray) -> _Evaluation:
    """One evaluation: the slab at R = exp(unknowns), warm from the latest, and its photon side."""
    medium, photon = closure.medium, closure.photon
    rates = np.exp(unknowns).reshape(photon.thermal.size, -1)
    start = (
        closure.initial
        if closure.last is None
        else SlabState(closure.last.state.deviation, closure.last.state.residual)
    )
    clock = time.perf_counter()
    # overwritten in place: np.asarray(readings) below ends every read of the last evaluation's
    closure.tables = tables = trapped_slice(
        photon.trapped,
        _axis_rates(rates),
        closure.nodes,
        closure.tables,
        closure.n_threads,
    )
    arguments = (
        medium,
        (photon.pixels, photon.nodes),
        closure.intensity,
        tables,
        start,
        closure.slab_share * closure.tolerance,
    )
    match closure.method:
        case "jax":
            readings, state = _trapped_jax_solve(*arguments)
        case method:
            readings, state = _trapped_library_solve(
                *arguments, method, n_threads=closure.n_threads
            )
    middle = time.perf_counter()
    sources = (
        rates,
        *(_on_photon_nodes(photon, r) for r in np.asarray(readings)[1:]),
    )
    gross, bleach = _photon_rates(photon, *sources, n_threads=closure.n_threads)
    closure.evaluations += 1
    closure.slab_seconds += middle - clock
    closure.photon_seconds += time.perf_counter() - middle
    return _Evaluation(unknowns, readings[0], state, sources, gross, bleach)


def _closed_start(
    initial: SlabState | None, shape: tuple[int, ...]
) -> TrappingClosure | None:
    """The initial state's TrappingClosure if its rates have shape and are all positive (a lit slab), else None.

    A state on other photon nodes starts cold.
    """
    if (
        initial is None
        or initial.trapping is None
        or initial.trapping.rates.shape != shape
    ):
        return None
    else:
        return initial.trapping if np.all(initial.trapping.rates > 0) else None


def _closure_start(closure: _Closure) -> tuple[_Evaluation, _Secant | None]:
    """The evaluation the closure starts from, its latest, and the Jacobian there if one is known.

    The initial state's closed rates start at ln R + drift (linear in the slab index) with their
    Jacobian and kept steps. Without them, or where they lie above rate_max or leave a residual above
    TRAPPING_CURVED_RESIDUAL or a nan Phi, the start is ln Phi(0). The returned Jacobian None means
    a cold start. Phi(0) is one evaluation at R = 0; where it is 0 everywhere, as without light
    (always then, whatever the initial state), that evaluation, at ln R = -inf, is the start.

    Raises:
        RuntimeError: If Phi(0) is positive on some photon nodes and not on others, or Phi is nan at
            ln Phi(0).
    """
    closed = _closed_start(
        closure.initial,
        (closure.photon.thermal.size, closure.photon.radius.size),
    )
    rate_max = closure.photon.trapped.rate_max
    if closed is not None and np.any(closure.intensity > 0):
        start = (np.log(closed.rates) + closed.drift).ravel()
        if not _above_rate_max(rate_max, start):
            warm = closure.evaluate(start)
            if (
                np.max(np.abs(_log_gap(warm))) <= TRAPPING_CURVED_RESIDUAL
            ):  # False on a nan
                return warm, _Secant(closed.jacobian, closed.steps)
    size = closure.photon.thermal.size * closure.photon.radius.size
    dark = closure.evaluate(np.full(size, -np.inf))
    gross = dark.rates.ravel()
    if np.all(gross == 0):
        return dark, None
    if not np.all(gross > 0):
        raise RuntimeError(
            "trapping closure: Phi(0) is not positive on "
            f"{np.count_nonzero(~(gross > 0))} of {gross.size} photon-node rates"
        )
    cold = closure.evaluate(_below_rate_max(rate_max, np.log(gross)))
    if not np.all(np.isfinite(_log_gap(cold))):
        raise RuntimeError(
            "trapping closure: the atoms amplify the trapped light at the start rates"
        )
    return cold, None


def _below_rate_max(rate_max: float, start: np.ndarray) -> np.ndarray:
    """The start ln R, scaled down where any rate is above rate_max: its largest to TRAPPING_BACKTRACK of it."""
    if _above_rate_max(rate_max, start):
        return start + np.log(TRAPPING_BACKTRACK * rate_max) - np.max(start)
    else:
        return start


def _local_jacobian(closure: _Closure) -> np.ndarray:
    """d(ln Phi - ln R) / d ln R at the latest evaluation, each node's atoms answering the rates of that node alone.

    n_F slab solves, each with ln R_F lowered by TRAPPING_RESPONSE_SHIFT on every node of one F, give the slopes
    of the photon side's sources (R among them) in ln R_F at each node; the photon side alone is then
    differenced, one node at a time. ln Phi = ln R + y with (1 - G) y = ln(g / R) = h (_photon_rates), so
    that a step changes y by (1 - G)^-1 (dh + dG y) to first order: one solve for all the nodes at once.
    The transport of the atoms between nodes is left out: Broyden's updates learn it
    (_closed_unknowns). The latest evaluation stays the one it was.

    Returns:
        The Jacobian, flattened (n_F n_k, n_F n_k).
    """
    at = closure.last
    if at is None:
        raise RuntimeError("trapping closure: no evaluation to differentiate")
    count, size = at.rates.shape
    slopes = []
    for shifted in range(count):
        shift = np.zeros((count, size))
        shift[shifted] = -TRAPPING_RESPONSE_SHIFT
        moved = closure.evaluate(at.unknowns + shift.ravel())
        slopes.append(
            [
                (base - new) / TRAPPING_RESPONSE_SHIFT
                for base, new in zip(at.sources, moved.sources, strict=True)
            ]
        )
    closure.last = at
    clock = time.perf_counter()
    gap, gain = _photon_gap(closure.photon, *at.sources, n_threads=closure.n_threads)
    system = np.eye(count * size) - gain
    growth = trapping.dense_solve(system, gap)
    logs, changes = [], []
    for slope in slopes:
        for node in range(size):
            moved = _moved_sources(at.sources, slope, node)
            new_gap, new_gain = _photon_gap(
                closure.photon, *moved, n_threads=closure.n_threads
            )
            logs.append(np.log(moved[0] / at.sources[0]).ravel())
            changes.append(new_gap - gap + ((new_gain - gain) * growth).sum(axis=1))
    columns = np.stack(logs, axis=1) + trapping.dense_solve(
        system, np.stack(changes, axis=1)
    )
    closure.photon_seconds += time.perf_counter() - clock
    return columns / TRAPPING_JACOBIAN_STEP - np.eye(count * size)


def _moved_sources(
    sources: Sequence[np.ndarray], slopes: Sequence[np.ndarray], node: int
) -> list[np.ndarray]:
    """The photon sources after a step TRAPPING_JACOBIAN_STEP along their slopes at one node, (n_F, n_k) each."""
    moved = [values.copy() for values in sources]
    for values, slope in zip(moved, slopes, strict=True):
        values[:, node] += TRAPPING_JACOBIAN_STEP * slope[:, node]
    return moved


def _closed_unknowns(
    closure: _Closure,
    unknowns: np.ndarray,
    residual: np.ndarray,
    secant: _Secant | None,
) -> tuple[np.ndarray, _Secant]:
    """Quasi-Newton iteration of the closure from ln R and its residual, the latest evaluation; the last one is at the result.

    The Jacobian is the given one (the previous slab's), else _local_jacobian; each step (_descended)
    updates it (_updated). It is built again after a slow step far from the solution
    (TRAPPING_SLOW_STEP, TRAPPING_CURVED_RESIDUAL), and where no step lowers the residual. There,
    if the Jacobian is new or the residual is of the size of the slab solve's error
    (TRAPPING_NOISE_RESIDUAL), the slab solves are also tightened (_Closure.tighten). The closure's
    tolerance is _Closure.goal.

    Returns:
        The closed ln R, and the Jacobian with its kept steps.

    Raises:
        RuntimeError: If the closed rates lie above the table's rate_max, no step lowers the residual at
            the smallest slab share, or max |residual| stays above the closure's tolerance after
            TRAPPING_CLOSURE_ITERATIONS steps.
    """
    fresh = secant is None
    if secant is None:
        secant = _fresh_secant(closure)
    for _ in range(TRAPPING_CLOSURE_ITERATIONS):
        worst = float(np.max(np.abs(residual)))
        if worst <= closure.goal:
            return unknowns, secant
        step, new = _descended(
            closure,
            unknowns,
            residual,
            -trapping.dense_solve(secant.jacobian, residual),
        )
        if new is None:
            if fresh:
                _check_ceiling(closure.photon.trapped.rate_max, unknowns + step, worst)
            if fresh or worst < TRAPPING_NOISE_RESIDUAL * closure.goal:
                closure.tighten(worst)
            residual = closure.residual(unknowns)
            stale = not fresh and np.max(np.abs(residual)) > closure.goal
        else:
            slow = np.linalg.norm(new) > TRAPPING_SLOW_STEP * np.linalg.norm(residual)
            stale = slow and np.max(np.abs(new)) > TRAPPING_CURVED_RESIDUAL
            secant = _updated(secant, step, new - residual)
            unknowns, residual, fresh = unknowns + step, new, False
        if stale:
            secant, fresh = _fresh_secant(closure), True
    worst = float(np.max(np.abs(residual)))
    if worst <= closure.goal:
        return unknowns, secant
    raise RuntimeError(
        f"trapping closure did not converge in {TRAPPING_CLOSURE_ITERATIONS} steps "
        f"({closure.evaluations} evaluations): residual {worst:.3e}"
    )


def _fresh_secant(closure: _Closure) -> _Secant:
    """The _local_jacobian at the latest evaluation, no step kept."""
    jacobian = _local_jacobian(closure)
    return _Secant(jacobian, np.empty((0, jacobian.shape[1])))


def _updated(secant: _Secant, step: np.ndarray, change: np.ndarray) -> _Secant:
    """The Jacobian after a step that changed the residual by change, and the step kept with the others.

    Broyden's rank-one update along the part of the step orthogonal to the newest kept steps, so that
    the Jacobian goes on reproducing the residual changes of those too: Gay and Schnabel's projected
    update (https://doi.org/10.1016/b978-0-12-468660-1.50014-1). The projection stops at the first
    kept step that would leave less than TRAPPING_STEP_SHARE of the step.
    """
    basis, side = np.empty((0, step.size)), step
    for kept in secant.steps[::-1]:
        unit = kept - (basis @ kept) @ basis
        size = np.linalg.norm(unit)
        if size < TRAPPING_STEP_RANK * np.linalg.norm(kept):
            continue
        unit = unit / size
        trial = side - (unit @ side) * unit
        if np.linalg.norm(trial) < TRAPPING_STEP_SHARE * np.linalg.norm(step):
            break
        basis, side = np.vstack((basis, unit)), trial
    missed = change - secant.jacobian @ step
    return _Secant(
        secant.jacobian + np.outer(missed, side) / (side @ step),
        np.vstack((secant.steps, step))[-TRAPPING_STEPS_KEPT:],
    )


def _check_ceiling(rate_max: float, tried: np.ndarray, worst: float) -> None:
    """Raise RuntimeError if the smallest step tried leaves the table: the closed rates are above rate_max.

    worst is the residual the message gives. A nan step (nan Jacobian) says nothing about rate_max.
    """
    if np.all(np.isfinite(tried)) and _above_rate_max(rate_max, tried):
        raise RuntimeError(
            f"trapping closure: the closed rates seem to lie above the trapped table's rate_max {rate_max:.2e} s^-1 "
            f"(residual {worst:.3e} below it): build_trapped_table takes a larger rate_max"
        )


def _above_rate_max(rate_max: float, unknowns: np.ndarray) -> bool:
    """Whether any rate exp(unknowns) is non-finite or above rate_max."""
    with np.errstate(over="ignore"):  # a huge ln R is above rate_max, not an error
        rates = np.exp(unknowns)
    return bool(np.any(~np.isfinite(rates) | (rates > rate_max)))


def _descended(
    closure: _Closure, unknowns: np.ndarray, residual: np.ndarray, step: np.ndarray
) -> tuple[np.ndarray, np.ndarray | None]:
    """The step, capped at TRAPPING_STEP_MAX and shrunk until it lowers the residual's norm, and the residual there.

    A step to rates above rate_max or to a nan Phi shrinks as one that does not lower the norm.

    Returns:
        The last step tried and its residual, the latest evaluation being there; None for the residual if none of
        TRAPPING_BACKTRACKS tries lowers the norm.
    """
    tried = step = step * min(1.0, TRAPPING_STEP_MAX / np.max(np.abs(step)))
    for shrinkings in range(TRAPPING_BACKTRACKS):
        tried = step * TRAPPING_BACKTRACK**shrinkings
        if not _above_rate_max(closure.photon.trapped.rate_max, unknowns + tried):
            new = closure.residual(unknowns + tried)
            if np.linalg.norm(new) < np.linalg.norm(residual):  # False on a nan
                return tried, new
    return tried, None


def _trapped_chi_map(
    medium: NonlocalMedium,
    photon: PhotonSide,
    intensity,
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[Array, SlabState]:
    """chi_map of a trapped medium: the slab's trapping rates closed by the photon solve.

    The unknowns are ln R_F on the photon nodes; each evaluation solves the slab at R (warm
    from the latest evaluation) and the photon side (_photon_rates), the residual being
    ln Phi(R) - ln R. A quasi-Newton iteration (_closed_unknowns) runs from the initial state's
    rates, Jacobian and kept steps, else from Phi(0) and _local_jacobian. The slab solves run at
    TRAPPING_SLAB_SHARE x tolerance on a radial grid, TRAPPING_PLANE_SLAB_SHARE x tolerance on a
    plane grid, less where the closure needs it (_Closure.tighten); the closure runs to
    TRAPPING_CLOSURE_SHARE x tolerance in ln R, and chi and the deviation are those of the
    returned rates.

    Raises:
        RuntimeError: If the closure does not converge in TRAPPING_CLOSURE_ITERATIONS
            steps or finds no step that lowers its residual, Phi(0) is positive only on
            some photon nodes, the closed rates lie above the table's rate_max, or a slab
            solve does not converge.
    """
    intensity = np.asarray(_on_host(intensity), dtype=float)
    share = TRAPPING_SLAB_SHARE if photon.starts is None else TRAPPING_PLANE_SLAB_SHARE
    closure = _Closure(
        medium, photon, intensity, initial, tolerance, method, n_threads, share
    )
    start, secant = _closure_start(closure)
    closed = (
        None if secant is None else _closed_start(initial, start.rates.shape)
    )  # None: started cold
    if np.all(
        np.isneginf(start.unknowns)
    ):  # no light: Phi(0) = 0 is closed, and its slab is the last
        size = start.unknowns.size
        unknowns, secant = (
            start.unknowns,
            _Secant(np.zeros((size, size)), np.empty((0, size))),
        )
    else:
        unknowns, secant = _closed_unknowns(
            closure, start.unknowns, _log_gap(start), secant
        )
    last = closure.last
    if last is None or not np.array_equal(last.unknowns, unknowns):
        raise RuntimeError(
            "trapping closure: the last evaluation is not at the closed rates"
        )
    rates = np.exp(unknowns).reshape(last.rates.shape)
    record = TrappingClosure(
        rates,
        last.bleach,
        _gap(last),
        closure.evaluations,
        closure.slab_seconds,
        closure.photon_seconds,
        secant.jacobian,
        secant.steps,
        np.zeros(rates.shape)
        if closed is None
        else np.log(rates) - np.log(closed.rates),
    )
    state = _next_state(
        initial,
        last.state.deviation,
        last.state.residual,
        _intensity_sum(medium.grid, intensity),
        _history_held(medium),
    )
    return last.chi, state._replace(trapping=record)


def _log_gap(evaluation: _Evaluation) -> np.ndarray:
    """The gap ln Phi(R) - ln R of an evaluation, flattened (n_F n_k,); nan where Phi is."""
    return np.log(evaluation.rates).ravel() - evaluation.unknowns


def _gap(evaluation: _Evaluation) -> float:
    """The largest |ln Phi - ln R| of an evaluation (0 where both are 0, no light)."""
    rates = np.exp(evaluation.unknowns).reshape(evaluation.rates.shape)
    dark = (rates == 0) & (evaluation.rates == 0)
    gap = np.log(np.where(dark, 1.0, evaluation.rates)) - np.log(
        np.where(dark, 1.0, rates)
    )
    return float(np.max(np.abs(gap)))


class _TransferTables(NamedTuple):
    """A transfer table on its term axis, per node [X_i, dX_i/dd_j] (TransferTerms): K = n_levels terms.

    Attributes:
        generator: S, (n_nodes, K, n_velocity, n_g, n_g).
        readouts: chi's readout, then the mean-field rows paired as mu_l + i mu_(l + n_levels / 2),
            (1 + n_levels / 2, n_nodes, K,
            n_velocity, n_g), complex: one slab solve reads chi and mu (as chi, over the trace).
        trace: (n_nodes, K, n_velocity, n_g).
    """

    generator: np.ndarray
    readouts: np.ndarray
    trace: np.ndarray


def _transfer_terms(table: PumpingTable) -> TransferTerms:
    """The table's TransferTerms; ValueError for a table without the excitation transfer."""
    if table.transfer is None:
        raise ValueError(
            "the table has no excitation transfer: build it from collision_rates(..., transfer=True)"
        )
    else:
        return table.transfer


def _tier1_fields(table: PumpingTable, intensity: np.ndarray) -> np.ndarray:
    """mu*(I) of the table (TransferTerms.reference interpolated on its nodes), (n, n_levels)."""
    index, weight = interpolation_weights(table.intensities, intensity)
    reference = _transfer_terms(table).reference
    return np.asarray(interpolate_rows(reference, index, weight))


def _transfer_prior(
    initial: SlabState | None, radius: np.ndarray
) -> TransferClosure | None:
    """The initial state's closure when it closed the same nodes (radius), else None: a cold start."""
    prior = None if initial is None else initial.transfer
    if prior is None or not np.array_equal(prior.radius, radius):
        return None
    else:
        return prior


def _transfer_start(
    table: PumpingTable, prior: TransferClosure | None, intensity: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The closure's first mean fields on its nodes, and those fields without the drift, each (n, n_levels).

    Cold (prior None): mu*(I) of the table, twice. From a prior closure on the same nodes
    (_transfer_prior): moved = prior.field + mu*(I) - mu*(I_prev), the prior field moved by the
    change of the local fixed point, and the start moved + prior.drift: the nonlocal remainder
    mu - mu*(I) extrapolated linearly in the slab index.
    """
    local = _tier1_fields(table, intensity)
    if prior is None:
        return local, local
    else:
        moved = prior.field + local - _tier1_fields(table, prior.intensity)
        return moved + prior.drift, moved


def _anderson(fields: list[np.ndarray], images: list[np.ndarray]) -> np.ndarray:
    """The next closure iterate by type-II Anderson mixing of the latest TRANSFER_ANDERSON_DEPTH + 1 pairs.

    x_{k+1} = g_k - dG gamma, gamma minimising |f_k - dF gamma|, f = g - x; dF and dG hold
    the differences of consecutive pairs (x_k, g_k = mu(slab at x_k)). One pair: g_k.
    """
    held = slice(-(TRANSFER_ANDERSON_DEPTH + 1), None)
    x = np.array([f.ravel() for f in fields[held]])
    g = np.array([i.ravel() for i in images[held]])
    if len(x) == 1:
        return images[-1]
    else:
        residuals = g - x
        gamma = np.linalg.lstsq(
            np.diff(residuals, axis=0).T, residuals[-1], rcond=None
        )[0]
        return (g[-1] - np.diff(g, axis=0).T @ gamma).reshape(images[-1].shape)


def _transfer_tables(medium: NonlocalMedium) -> _TransferTables:
    """The medium's table on its term axis (_TransferTables), kept in medium.slabs by ("tables", "transfer") from the first call."""
    key = ("tables", "transfer")
    if key not in medium.slabs:
        table = medium.table
        terms = _transfer_terms(table)
        half, odd = divmod(terms.reference.shape[-1], 2)
        if odd:
            raise ValueError(
                f"the mean fields pair into complex readouts: need an even number, got {2 * half + 1}"
            )
        rows = terms.rows[..., :half, :] + 1j * terms.rows[..., half:, :]
        readout = np.concatenate([table.readout[:, None], terms.readout], axis=1)
        medium.slabs[key] = _TransferTables(
            np.concatenate([table.generator[:, None], terms.generator], axis=1),
            np.concatenate([readout[None], np.moveaxis(rows, -2, 0)]),
            np.concatenate([table.trace[:, None], terms.trace], axis=1),
        )
    return medium.slabs[key]


def _transfer_slab(medium: NonlocalMedium, method: str) -> int:
    """The term-axis slab of library method, "native", "metal" or "cuda" (_transfer_tables, AK_DEFECT_WEIGHTS) of a medium: created on first use, kept in medium.slabs by ("transfer", method), destroyed with the medium."""
    key = ("transfer", method)
    if key not in medium.slabs:
        _keep_slab(
            medium,
            key,
            method,
            _transfer_tables(medium).generator,
            medium.table.intensities,
            n_base=TRANSFER_BASE_TERMS,
        )
    return medium.slabs[key]


def _transfer_weights(
    table: PumpingTable, intensity: np.ndarray, field: np.ndarray, pixels: np.ndarray
) -> np.ndarray:
    """The term weights of each window pixel at mean fields field on pixels, (2 K, n): a_0, b_0, a_1, ...

    a = (1 - t) (1, d_i) and b = t (1, d_(i+1)), d_i = (mu - mu*_i)[coordinates] at the
    pixel's lower node i of I and weight t (interpolation_weights, the libraries' node lookup):
    the pixel's table is (1 - t) X(I_i, mu) + t X(I_(i+1), mu) of contract_transfer. The
    pixels off `pixels` (out of the cell) take d = 0, X at mu*.

    Args:
        table: The transfer table.
        intensity: I on the window pixels, W/m^2, (n,).
        field: mu on pixels, (len(pixels), n_levels).
        pixels: Indices of the closure's nodes among the window pixels.
    """
    terms = _transfer_terms(table)
    index, weight = (
        np.asarray(a) for a in interpolation_weights(table.intensities, intensity)
    )
    reference = terms.reference.reshape(len(table.intensities), -1)[
        :, terms.coordinates
    ]
    free = field.reshape(len(pixels), -1)[:, terms.coordinates]
    steps = np.zeros((2, intensity.size, len(terms.coordinates)))
    steps[0, pixels] = free - reference[index[pixels]]
    steps[1, pixels] = free - reference[index[pixels] + 1]
    rows = np.concatenate([np.ones((2, intensity.size, 1)), steps], axis=2)
    ends = rows * np.stack([1 - weight, weight])[..., None]  # (2, n, K): a, b
    return np.moveaxis(ends, 0, -1).reshape(intensity.size, -1).T


def _weighted_rows(values, index, weights) -> Array:
    """sum_k a_k values[i, k] + b_k values[i + 1, k] per pixel, values (n_nodes, K, ...), index (*grid), weights (2 K, *grid) -> (*grid, ...)."""
    shape = index.shape + (1,) * (values.ndim - 2)
    return sum(
        weights[2 * k].reshape(shape) * values[index, k]
        + weights[2 * k + 1].reshape(shape) * values[index + 1, k]
        for k in range(values.shape[1])
    )


@functools.partial(
    jax.jit, static_argnames=("window_shape", "box_shape", "offset", "n_base")
)
def _weighted_slab_data(
    intensity,
    weights,
    nodes,
    tables,
    thermal,
    outside,
    convolve,
    mask,
    weight,
    window_shape,
    box_shape,
    offset,
    n_base,
):
    """Per-pixel generator, readouts and trace of a table on a term axis; right-hand side; dwell time; drive.

    As _slab_data, each pixel's table sum_k a_k X[i, k] + b_k X[i + 1, k] (_weighted_rows; the
    libraries' AK_DEFECT_WEIGHTS), tables (generator, readouts, trace) (n_nodes, K, ...) with
    readouts led by a readout axis, weights (2 K, *window). The first n_base terms are bases,
    whose drive is (X - outside) p_th, the rest slopes, X p_th. The dwell time is _slab_data's.
    """
    generator, readouts, trace = tables
    n_grid = len(offset)
    index, _ = interpolation_weights(nodes, intensity)
    node_drive = jnp.concatenate(
        [
            _node_drive(generator[:, :n_base], thermal, outside),
            _node_drive(generator[:, n_base:], thermal, 0.0),
        ],
        axis=1,
    )
    pixel = functools.partial(_weighted_rows, index=index, weights=weights)
    drive = _move_grid_last(pixel(node_drive), n_grid)
    window_mask = crop(mask, window_shape, offset)
    rhs = mask * convolve(embed(window_mask * drive, box_shape, offset))
    tau = _dwell_time(
        embed(window_mask * intensity, box_shape, offset), convolve, weight
    )
    return (
        _move_grid_last(pixel(generator), n_grid),
        _move_grid_last(pixel(jnp.moveaxis(readouts, 0, 2)), n_grid),
        _move_grid_last(pixel(trace), n_grid),
        rhs,
        tau,
        drive,
    )


def _transfer_jax_solve(
    medium: NonlocalMedium,
    intensity: np.ndarray,
    weights: np.ndarray,
    initial: SlabState | None,
    tolerance: float,
) -> tuple[Array, SlabState]:
    """The chis of the transfer readouts (1 + n_levels / 2, *window) and state of a slab at term weights by the JAX GMRES (_weighted_slab_data, _jax_state)."""
    grid = medium.grid
    window_shape = grid.window_shape()
    offset = tuple(grid.offset)
    thermal = jnp.asarray(medium.table.thermal)
    generator, readouts, trace, rhs, tau, drive = _weighted_slab_data(
        jnp.asarray(intensity),
        jnp.asarray(weights),
        jnp.asarray(medium.table.intensities),
        tuple(jnp.asarray(a) for a in _transfer_tables(medium)),
        thermal,
        medium.outside,
        medium.convolve,
        medium.mask,
        medium.weight,
        window_shape,
        tuple(grid.box_shape),
        offset,
        TRANSFER_BASE_TERMS,
    )
    intensity_sum = _intensity_sum(grid, intensity)
    state = _jax_state(
        medium, generator, drive, rhs, tau, initial, intensity_sum, tolerance
    )
    window = crop(state.deviation, window_shape, offset)
    return jnp.stack([_chi(window, thermal, r, trace) for r in readouts]), state


def _transfer_library_solve(
    medium: NonlocalMedium,
    intensity: np.ndarray,
    weights: np.ndarray,
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[np.ndarray, SlabState]:
    """_transfer_jax_solve by library method's ak_slab_solve on the term-axis slab (_transfer_slab), the weights after I on the intensity axis.

    A radial box's padding pixels take I = 0 and the base weight a_0 = 1, so that their base
    weights sum to 1 as AK_DEFECT_WEIGHTS assumes (their chi is dropped).
    n_threads: host threads of the slab solve.
    """
    tables = _transfer_tables(medium)
    fill = np.zeros((1 + weights.shape[0], 1))
    fill[1] = 1.0  # a_0, after I
    problem = _LibraryProblem(
        intensity=np.concatenate([intensity[None], weights]),
        thermal=medium.table.thermal,
        readout=tables.readouts,
        trace=tables.trace,
        tolerance=tolerance,
        krylov_dimension=KRYLOV_DIMENSION,
        max_restarts=MAX_RESTARTS,
    )
    chi, state = _library_solve(
        medium,
        problem,
        initial,
        _intensity_sum(medium.grid, intensity),
        method,
        _transfer_slab(medium, method),
        fill,
        n_threads=n_threads,
    )
    return np.asarray(chi), state


def _transfer_pixel_step(
    medium: NonlocalMedium,
    intensity: np.ndarray,
    field: np.ndarray,
    pixels: np.ndarray,
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[Array, SlabState, np.ndarray]:
    """One slab of the closure with mu per in-cell pixel: chi, the state and mu(slab) on pixels.

    The tables stay; mu sets the term weights (_transfer_weights) of a "native", "metal",
    "cuda" or "jax" solve.
    n_threads: host threads of the slab solve.
    """
    weights = _transfer_weights(medium.table, intensity.ravel(), field, pixels)
    window = weights.reshape(-1, *intensity.shape)
    match method:
        case "jax":
            chi, state = _transfer_jax_solve(
                medium, intensity, window, initial, tolerance
            )
        case library:
            chi, state = _transfer_library_solve(
                medium,
                intensity,
                window,
                initial,
                tolerance,
                library,
                n_threads=n_threads,
            )
    values = np.asarray(chi[1:]).reshape(len(chi) - 1, -1)[:, pixels]
    return (
        jnp.asarray(chi[0]),
        state,
        np.concatenate([values.real.T, values.imag.T], axis=1),
    )


def _transfer_chi_map(
    medium: NonlocalMedium,
    intensity,
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[Array, SlabState]:
    """chi_map of a medium whose table has the excitation transfer: mu closed on the slab.

    Every method closes mu on every in-cell window pixel (_transfer_pixel_step), on a plane or
    radial grid. The closure is _transfer_closure's.
    n_threads: host threads of the closure's slab solves.

    Raises:
        RuntimeError: As _transfer_closure.
    """
    grid = medium.grid
    radius = _window_radius(grid).ravel()
    pixels = np.flatnonzero(radius < medium.transport.cell_radius)
    return _transfer_closure(
        medium,
        np.asarray(_on_host(intensity), dtype=float),
        (initial, tolerance),
        method,
        (_transfer_pixel_step, pixels),
        n_threads=n_threads,
    )


def _transfer_closure(
    medium: NonlocalMedium,
    intensity: np.ndarray,
    start: tuple[SlabState | None, float],
    method: str,
    closure: tuple[Callable, np.ndarray],
    n_threads: int = native.N_THREADS,
) -> tuple[Array, SlabState]:
    """The excitation-transfer closure of one slab: mu on the closure's nodes, Anderson-mixed.

    Each iteration solves the slab at mu (closure's step, at TRANSFER_SLAB_SHARE x tolerance,
    TRANSFER_CUDA_PLANE_SLAB_SHARE x tolerance on a plane grid with method "cuda", warm from the
    last solve) and reads mu back on the nodes; Anderson mixing (_anderson) takes the next mu,
    until max |mu(slab) - mu| <= TRANSFER_CLOSURE_SHARE x tolerance. The start is
    _transfer_start's; the closed mu's distance from the start without its drift is the next slab's drift (TransferClosure). chi and the deviation are those of the returned mu.

    Args:
        medium: The medium.
        intensity: I on the window, W/m^2.
        start: The initial state (or None) and chi_map's tolerance.
        method: The solve's method.
        closure: The step (_transfer_pixel_step; the tests pass a per-node step) and its
            nodes' indices among the window pixels.
        n_threads: Host threads of the closure's slab solves.

    Raises:
        RuntimeError: If the closure does not converge in TRANSFER_CLOSURE_ITERATIONS slab
            solves, or a slab solve does not converge.
    """
    initial, tolerance = start
    step, pixels = closure
    clock = time.perf_counter()
    grid = medium.grid
    radius = _window_radius(grid).ravel()[pixels]
    local = intensity.ravel()[pixels]
    prior = _transfer_prior(initial, radius)
    field, moved = _transfer_start(medium.table, prior, local)
    solve_start, fields, images = initial, [], []
    cuda_plane = method == "cuda" and isinstance(grid, PlaneGrid)
    share = TRANSFER_CUDA_PLANE_SLAB_SHARE if cuda_plane else TRANSFER_SLAB_SHARE
    for iteration in range(1, TRANSFER_CLOSURE_ITERATIONS + 1):
        chi, state, image = step(
            medium,
            intensity,
            field,
            pixels,
            solve_start,
            share * tolerance,
            method,
            n_threads=n_threads,
        )
        change = float(np.max(np.abs(image - field), initial=0.0))
        if change <= TRANSFER_CLOSURE_SHARE * tolerance:
            drift = np.zeros_like(field) if prior is None else field - moved
            record = TransferClosure(
                field,
                radius,
                local,
                drift,
                change,
                iteration,
                time.perf_counter() - clock,
            )
            closed = _next_state(
                initial,
                state.deviation,
                state.residual,
                _intensity_sum(grid, intensity),
                _history_held(medium),
            )
            return chi, closed._replace(transfer=record)
        else:
            fields.append(field)
            images.append(image)
            field = _anderson(fields, images)
            solve_start = SlabState(state.deviation, state.residual)
    raise RuntimeError(
        f"excitation-transfer closure: max |mu(slab) - mu| = {change:.3g} after "
        f"{TRANSFER_CLOSURE_ITERATIONS} slab solves, above "
        f"{TRANSFER_CLOSURE_SHARE * tolerance:.3g}"
    )
