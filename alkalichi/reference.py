"""Tier 3, the reference model: DSMC test atoms carrying full OBE states, and the z-march.

Each test atom flies through the cell (alkalichi.transport) and carries its real density
vector (alkalichi.trajectory), under the field of the current slab
(notes/design/reference_model.md sections 3-4). Over one transport step the path of an atom
is straight between its events, so the step is replayed segment by segment: each segment is
one exact constant-field step, at the Rabi frequency of the local intensity at the segment's
midpoint (exponential midpoint rule, second order: alkalichi.trajectory.advance) and the
Doppler shift -k v_z of the segment. A segment along which the field varies by more than
Sampling.field_tolerance is cut into equal pieces, each one such step at its own midpoint. A wall
hit resets the atom to rho_th (no wall memory); a
collision changes its velocity only (spin exchange is the linear ground relaxation of the
generator). Segments are replayed in rounds by event slot: round 0 advances every atom up to
its first event or the step end, round k only the atoms with at least k events, gathered.
An atom without an event in the step therefore costs one matrix exponential, and an unused
event slot costs none.

Several beams, one per line (ReferenceMedium.beams; co-propagating along +z, polarisations set
by the superoperators, e.g. pumping.TWO_BEAM_POLARISATION): each atom samples every beam's
intensity map at the same midpoint and carries one state under one generator with a drive per
line (alkalichi.trajectory.advance_drives), at the Doppler shift -k_l v_z of each line. Every
beam gets its own chi, from the readout of its line. Intensities, fields and chi carry a leading
beam axis when the caller gives one: an (n_x, n_y) intensity is the one beam of a one-beam
medium, an (n_beams, n_x, n_y) one works for any medium.

Estimator (design section 3.3). After burn_in steps, each of the next samples steps takes one
snapshot per atom at the step end: the atom's chi_i = chi_prefactor * readout_i / Omega_i
per beam, with Omega_i the beam's Rabi frequency over the atom's last segment (its last piece),
binned at the radius of that segment's midpoint. The state at the step end is the exact solution
for that held Omega_i, so its optical coherence belongs to Omega_i and to the midpoint where
Omega_i was sampled. The bin value is the mean of these per-atom ratios over all snapshots in
the bin; every snapshot weighs the same step duration, so this is the average over the atom
time spent in the bin. Atoms with Omega_i = 0 (outside the window, where the field is zero) give
0/0 and are left out of that beam's chi; a bin without any sample is NaN, and chi_on_grid interpolates over the bins that have one. Standard errors come
from ERROR_BATCHES independent batches of atoms (the test atoms only collide with the
background, so different atoms are independent).

z-march (design section 3.2): the intensity of the field at the slab middle drives the slab
relaxation, chi(r) is put on the grid and frozen over the slab, alkalichi.propagation moves
the field to the next slab, and the atoms are carried over (warm start). The field reaches
the slab middle with the chi of the previous slab, which makes the march second order in the
slab length at one relaxation per slab (chi frozen at the entry is first order).
"""

import functools
import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.ndimage import map_coordinates

from alkalichi.ballistic import PlaneGrid
from alkalichi.basis import Basis
from alkalichi.liouvillian import SuperOperators, build_superoperators
from alkalichi.propagation import field_intensity, propagate_slab
from alkalichi.steady import Drive, _check_drives
from alkalichi.susceptibility import (
    Rates,
    check_no_transfer,
    chi_prefactor,
    rabi_frequency,
)
from alkalichi.trajectory import (
    advance_drives,
    readout,
    reset,
    thermal_states,
)
from alkalichi.transport import (
    AXIAL,
    TRANSVERSE_AXES,
    Ensemble,
    EventKind,
    Events,
    Kinetics,
    advance as advance_ensemble,
    thermal_ensemble,
)

MIDPOINT = 0.5  # fraction of a segment where the field is sampled: exponential midpoint rule, O(h^2) (alkalichi.trajectory.advance)
INTERPOLATION_ORDER = 1  # bilinear intensity between window pixels (jax.scipy.ndimage.map_coordinates supports orders 0 and 1)
DARK = 0.0  # W/m^2; intensity outside the window: the field is only known on it
ERROR_BATCHES = 16  # independent atom batches for the standard error; the error estimate's own relative error is 1/sqrt(2 (B - 1)) = 18 % for Gaussian batch means
ANNULUS_MEAN_SQUARE = (
    0.5  # the area mean of r^2 over an annulus a < r < b is (a^2 + b^2) / 2
)
BEAM_MAPS_NDIM = 3  # (n_beams, n_x, n_y)
SINGLE_MAP_NDIM = 2  # (n_x, n_y), one beam
MIN_EDGES = 2  # one radial bin needs two edges
PROBES = 32  # points per segment where each beam's intensity curvature is probed: spacing <= 1 us x 1000 m/s / 31 = 32 um (a fast atom, 3.7 u at 150 C, over one 1 us step), about the curvature length w / 2 of the narrowest defect, 60 um
NO_PIECES = math.inf  # Sampling.field_tolerance of a one-beam medium by default: segments are never cut, one exact step each
AUTO_FIELD_TOLERANCE = 0.5  # Sampling.field_tolerance of a medium of several beams by default: an atom crossing an 80 um defect beam pumps within 9.1e-4 of its swing of the optical-pumping closed form, 8.6e-2 at 1 (tests/test_reference_beams.py, crossing case)
SHARED_RATES = (
    "density",
    "transit",
    "ground_relaxation",
)  # Rates fields of the cell, not of a line: one value over the beams, read from the first
SLAB_MIDDLE = 0.5  # fraction of a slab where its chi is taken; not tunable: only the midpoint rule is O(dz^2) (tests/test_reference.py, saturable absorber against the Lambert-W closed form)


@dataclass(frozen=True, eq=False)
class ReferenceBeam:
    """One beam of a tier-3 medium: its line, detuning and the rates of that line.

    Attributes:
        line: Driven line name.
        detuning: Core detuning Delta of the laser, rad/s (alkalichi.susceptibility.core_detuning).
        rates: Collision rates of the line (collision_rates for it) with transit = 0: the
            atoms leave the beam explicitly. self_broadening and trapping are the line's;
            density and ground_relaxation are those of the cell, the same for every beam.
        wavelength: Vacuum wavelength of the line, m.
        reduced_dipole: Reduced dipole d of the line, C m.
        chi_prefactor: 2 N d^2 / (eps0 hbar), rad/s; chi of an atom is it times readout / Omega.
    """

    line: str
    detuning: float
    rates: Rates
    wavelength: float
    reduced_dipole: float
    chi_prefactor: float

    @property
    def wavenumber(self) -> float:
        """Vacuum wavenumber k = 2 pi / lambda of the line, rad/m."""
        return math.tau / self.wavelength


def reference_beam(
    basis: Basis, line: str, detuning: float, rates: Rates
) -> ReferenceBeam:
    """Build the ReferenceBeam of a line, with the transit rate switched off.

    Args:
        basis: Level basis.
        line: Driven line name.
        detuning: Core detuning Delta, rad/s.
        rates: Collision rates of the line; rates.density sets chi, transit is replaced by 0.

    Returns:
        The ReferenceBeam.

    Raises:
        NotImplementedError: If rates.transfer_field is set
            (only the untrapped one-beam paths model the excitation transfer).
    """
    check_no_transfer(rates, "reference_beam")
    dipole = basis.reduced_dipole[line]
    return ReferenceBeam(
        line=line,
        detuning=float(detuning),
        rates=rates._replace(transit=jnp.zeros(())),
        wavelength=basis.wavelength[line],
        reduced_dipole=dipole,
        chi_prefactor=float(chi_prefactor(rates.density, dipole)),
    )


@dataclass(frozen=True, eq=False)
class ReferenceMedium:
    """Everything of a tier-3 slab that does not depend on the field.

    Hashed by identity (eq=False), so that it is a static jit argument compiled once per medium.
    Two beams: sup = build_superoperators(basis, polarisation=pumping.TWO_BEAM_POLARISATION),
    beams = (reference_beam(basis, "D2", ...), reference_beam(basis, "D1", ...)).

    Attributes:
        sup: Superoperators of the basis, built with the polarisation of every beam.
        beams: One ReferenceBeam per driven line; per-beam arrays follow this order.
        kinetics: Test-atom kinematics.
    """

    sup: SuperOperators
    beams: tuple[ReferenceBeam, ...]
    kinetics: Kinetics

    def __post_init__(self) -> None:
        """Raise ValueError unless the beams are on distinct lines of sup and share SHARED_RATES."""
        _check_drives(self.sup, _drives(self, (0.0,) * len(self.beams), 0.0))
        for name in SHARED_RATES:
            values = {float(getattr(beam.rates, name)) for beam in self.beams}
            if len(values) > 1:
                raise ValueError(
                    f"the beams have {name} {values}: it is the cell's, one value"
                )

    @property
    def beam(self) -> ReferenceBeam:
        """The beam of a one-beam medium; ValueError for several beams."""
        if len(self.beams) != 1:
            raise ValueError(f"{len(self.beams)} beams: pick one from medium.beams")
        else:
            return self.beams[0]

    @property
    def line(self) -> str:
        """Driven line of a one-beam medium."""
        return self.beam.line

    @property
    def detuning(self) -> float:
        """Core detuning of a one-beam medium, rad/s."""
        return self.beam.detuning

    @property
    def rates(self) -> Rates:
        """Collision rates of a one-beam medium, transit = 0."""
        return self.beam.rates

    @property
    def chi_prefactor(self) -> float:
        """Chi prefactor of a one-beam medium, rad/s."""
        return self.beam.chi_prefactor


def _drives(medium: ReferenceMedium, rabi, axial) -> tuple[Drive, ...]:
    """Drives of the beams at Rabi frequencies rabi[l] and Doppler shifts -k_l v_z, v_z = axial."""
    return tuple(
        Drive(
            beam.line,
            beam.detuning - beam.wavenumber * axial,
            beam_rabi,
            beam.rates.self_broadening,
            beam.rates.trapping,
        )
        for beam, beam_rabi in zip(medium.beams, rabi, strict=True)
    )


def reference_medium(
    basis: Basis, line: str, detuning: float, rates: Rates, kinetics: Kinetics
) -> ReferenceMedium:
    """Build the one-beam ReferenceMedium of a basis, with the transit rate switched off.

    The superoperators are the Delta m = 0 sector (build_superoperators default).

    Args:
        basis: Level basis.
        line: Driven line name.
        detuning: Core detuning Delta, rad/s.
        rates: Collision rates; rates.density sets chi, transit is replaced by 0.
        kinetics: Test-atom kinematics (kinetics.density sets the collision rate).

    Returns:
        The ReferenceMedium.
    """
    return ReferenceMedium(
        build_superoperators(basis),
        (reference_beam(basis, line, detuning, rates),),
        kinetics,
    )


@dataclass(frozen=True, eq=False)
class Sampling:
    """Time step, burn-in, averaging length and radial bins of a slab relaxation.

    Attributes:
        step: Transport step h, s; also the interval between estimator snapshots.
        burn_in: Steps run before the estimator starts, >= 0.
        samples: Steps whose end snapshots enter the estimator, >= 1.
        edges: Radial bin edges, m: 1D, increasing, edges[0] = 0.
        field_tolerance: Longest piece of a segment, in units of the curvature length
            l = sqrt(max I / max |d^2 I / ds^2|) of the beam along the segment (w / 2 across
            the centre of a Gaussian beam of waist w), > 0, or None. A segment of length s is
            cut into ceil(s / (field_tolerance l)) equal pieces, l the shortest over the beams,
            with max I the beam's peak on the window and d^2 I / ds^2 the second differences
            of its intensity at PROBES equally spaced points of the segment. When that spacing,
            s / (PROBES - 1), exceeds the shortest curvature length of the window (from the
            pixels' second differences along x and y), the probes cannot resolve the beam and
            that window length is l. The midpoint rule's error, (s / pieces)^2 |d^2 I / ds^2|
            / 24 per unit length, is then at most field_tolerance^2 max I / 24: second order.
            None (default): AUTO_FIELD_TOLERANCE for several beams, NO_PIECES (inf, never
            cut: one exact step per segment, as before pieces existed) for one beam.
    """

    step: float
    burn_in: int
    samples: int
    edges: np.ndarray
    field_tolerance: float | None = None

    def __post_init__(self) -> None:
        """Raise ValueError unless step > 0, burn_in >= 0, samples >= 1, field_tolerance > 0 or None and the edges are valid."""
        edges = np.asarray(self.edges)
        if not (
            self.step > 0
            and self.burn_in >= 0
            and self.samples >= 1
            and (self.field_tolerance is None or self.field_tolerance > 0)
        ):
            raise ValueError(
                f"need step > 0, burn_in >= 0, samples >= 1 and field_tolerance > 0 or None, got "
                f"{self.step}, {self.burn_in}, {self.samples}, {self.field_tolerance}"
            )
        elif edges.ndim != 1 or edges.size < MIN_EDGES:
            raise ValueError(f"edges must be 1D with at least 2 entries, got {edges}")
        elif edges[0] != 0 or not np.all(np.diff(edges) > 0):
            raise ValueError(f"edges must start at 0 and increase, got {edges}")

    @property
    def mean_squares(self) -> np.ndarray:
        """Area mean of r^2 over each radial bin, m^2: where its mean chi is assigned.

        The mean over a bin of a chi linear in r^2 (the profile near the axis of a round
        beam) is chi at this r^2, without a binning bias.
        """
        inner, outer = self.edges[:-1], self.edges[1:]
        return ANNULUS_MEAN_SQUARE * (inner**2 + outer**2)


class Atoms(NamedTuple):
    """Test atoms: kinematics and internal states, carried from step to step and slab to slab.

    Attributes:
        ensemble: Positions and velocities.
        states: Real density vectors, (n_atoms, m).
    """

    ensemble: Ensemble
    states: Array


class Replay(NamedTuple):
    """States at the end of a replayed step, and the field of each atom's last segment.

    Attributes:
        states: Real density vectors at the step end, (n_atoms, m).
        rabi: Rabi frequency Omega of the last segment (its last piece), rad/s, (n_atoms,);
            (n_beams, n_atoms) when the intensity has a beam axis.
        midpoint: (x, y) of the last segment's (last piece's) midpoint, m, (n_atoms, 2).
    """

    states: Array
    rabi: Array
    midpoint: Array


class SlabResult(NamedTuple):
    """chi(r) of one slab and the atoms after it.

    Attributes:
        chi: Mean chi per radial bin, complex (n_bins,); NaN in a bin without a sample.
            (n_beams, n_bins) when the intensity has a beam axis.
        error: Standard error of chi: real part that of Re chi, imaginary part that of Im chi.
        atoms: Atoms at the end of the slab relaxation (warm start of the next one).
    """

    chi: Array
    error: Array
    atoms: Atoms


class MarchResult(NamedTuple):
    """Field after the march and chi(r) of every slab.

    Attributes:
        field: Field envelope at the exit, V/m, complex (n_x, n_y); (n_beams, n_x, n_y) when
            the entry field has a beam axis.
        chi: chi per slab and radial bin, complex (n_slabs, n_bins); (n_slabs, n_beams,
            n_bins) when the entry field has a beam axis.
        error: Standard error of chi, as SlabResult.error, shaped as chi.
        atoms: Atoms at the end of the last slab.
    """

    field: Array
    chi: Array
    error: Array
    atoms: Atoms


class _Window(NamedTuple):
    """Intensities on the grid window (..., n_x, n_y), its first pixel and its spacing (x, y), SI."""

    intensity: Array
    origin: Array
    spacing: Array


class _Segments(NamedTuple):
    """Segments of one step, slot k after event k - 1 (slot 0 from the step start).

    position, velocity: (n_atoms, slots, 3) at the segment start; duration: (n_atoms, slots), s,
    0 for unused slots; wall: (n_atoms, slots), True if the segment ends at a wall hit.
    """

    position: Array
    velocity: Array
    duration: Array
    wall: Array


class _Tally(NamedTuple):
    """Sums of chi and snapshot counts per (beam, batch, bin), or (batch, bin)."""

    sums: Array
    weights: Array


def thermal_atoms(key: Array, n_atoms: int, medium: ReferenceMedium) -> Atoms:
    """Atoms uniform in the cell, Maxwell-Boltzmann velocities, internal states rho_th.

    Args:
        key: PRNG key.
        n_atoms: Number of test atoms.
        medium: The medium.

    Returns:
        The Atoms.
    """
    return Atoms(
        thermal_ensemble(key, n_atoms, medium.kinetics),
        thermal_states(medium.sup, n_atoms),
    )


def _window(intensity, grid: PlaneGrid) -> _Window:
    """Window of intensity maps (..., n_x, n_y) on the grid; ValueError if the map shape differs."""
    if jnp.shape(intensity)[-2:] != grid.window_shape():
        raise ValueError(
            f"intensity shape {jnp.shape(intensity)} differs from the window "
            f"{grid.window_shape()}"
        )
    return _Window(
        jnp.asarray(intensity, dtype=float),
        jnp.array([grid.x[0], grid.y[0]]),
        jnp.array([grid.x[1] - grid.x[0], grid.y[1] - grid.y[0]]),
    )


def _sample_intensity(window: _Window, points: Array) -> Array:
    """Bilinear intensities at points (..., 2), W/m^2, shape (beams..., points...); DARK outside the window."""
    pixel = list(jnp.moveaxis((points - window.origin) / window.spacing, -1, 0))
    shape = jnp.shape(window.intensity)
    maps = jnp.reshape(window.intensity, (-1, *shape[-2:]))
    samples = [
        map_coordinates(
            intensity, pixel, order=INTERPOLATION_ORDER, mode="constant", cval=DARK
        )
        for intensity in maps
    ]
    return jnp.reshape(jnp.stack(samples), (*shape[:-2], *jnp.shape(points)[:-1]))


def _beam_axis(maps, medium: ReferenceMedium) -> tuple[Array, bool]:
    """Return maps (intensities or fields) with a leading beam axis, and whether the caller gave one.

    Raises:
        ValueError: If maps is neither (n_beams, n_x, n_y) nor, for one beam, (n_x, n_y).
    """
    maps = jnp.asarray(maps)
    n_beams = len(medium.beams)
    if maps.ndim == BEAM_MAPS_NDIM and maps.shape[0] == n_beams:
        return maps, True
    elif maps.ndim == SINGLE_MAP_NDIM and n_beams == 1:
        return maps[None], False
    else:
        raise ValueError(
            f"maps of shape {maps.shape} for {n_beams} beams: need (n_beams, n_x, n_y), or "
            "(n_x, n_y) for one beam"
        )


@jax.jit
def _segments(start: Ensemble, events: Events, step) -> _Segments:
    """Lay one step out as segments: slot 0 from the start, slot k from event k - 1."""
    unused = jnp.full_like(events.time[:, :1], jnp.inf)
    begin = jnp.concatenate([jnp.zeros_like(unused), events.time], axis=1)
    end = jnp.minimum(jnp.concatenate([events.time, unused], axis=1), step)
    walls = events.kind == EventKind.WALL
    return _Segments(
        jnp.concatenate([start.position[:, None], events.position], axis=1),
        jnp.concatenate([start.velocity[:, None], events.velocity], axis=1),
        jnp.where(begin < step, end - begin, 0.0),
        jnp.concatenate([walls, jnp.zeros_like(walls[:, :1])], axis=1),
    )


@functools.partial(jax.jit, static_argnames=("medium",))
def _advance_rows(
    replayed: Replay,
    rows,
    slot,
    piece,
    pieces,
    segments: _Segments,
    window: _Window,
    medium: ReferenceMedium,
) -> Replay:
    """Advance the atoms in rows over piece of their segment in slot, cut in pieces[row] parts.

    Rows past the end are padding. A wall at the segment end resets the atom after its last
    piece.
    """
    position = segments.position.at[rows, slot].get(mode="fill", fill_value=0.0)
    velocity = segments.velocity.at[rows, slot].get(mode="fill", fill_value=0.0)
    duration = segments.duration.at[rows, slot].get(mode="fill", fill_value=0.0)
    wall = segments.wall.at[rows, slot].get(mode="fill", fill_value=False)
    length = duration / pieces
    start = (
        position[:, TRANSVERSE_AXES]
        + piece * length[:, None] * velocity[:, TRANSVERSE_AXES]
    )
    midpoint = start + MIDPOINT * length[:, None] * velocity[:, TRANSVERSE_AXES]
    intensity = _sample_intensity(window, midpoint)
    rabi = jnp.stack(
        [
            rabi_frequency(beam_intensity, beam.reduced_dipole)
            for beam_intensity, beam in zip(intensity, medium.beams, strict=True)
        ]
    )
    states = advance_drives(
        replayed.states.at[rows].get(mode="fill", fill_value=0.0),
        _drives(medium, rabi, velocity[:, AXIAL]),
        length,
        sup=medium.sup,
        transit=medium.beams[0].rates.transit,
        ground_relaxation=medium.beams[0].rates.ground_relaxation,
    )
    last = jnp.logical_and(wall, piece == pieces - 1)
    return Replay(
        replayed.states.at[rows].set(reset(states, last, medium.sup), mode="drop"),
        replayed.rabi.at[:, rows].set(rabi, mode="drop"),
        replayed.midpoint.at[rows].set(midpoint, mode="drop"),
    )


def _sharpest(window: _Window) -> Array:
    """1 / l of the window: sqrt(max |d^2 I| / max I) over the beams, along x and y, 1/m."""
    peak = jnp.max(window.intensity, axis=(-2, -1))
    scale = jnp.where(peak > 0, peak, jnp.inf)
    curvatures = [
        jnp.max(jnp.abs(jnp.diff(window.intensity, n=2, axis=axis)), axis=(-2, -1))
        / window.spacing[index] ** 2
        for index, axis in enumerate((-2, -1))
    ]
    return jnp.sqrt(jnp.max(jnp.maximum(*curvatures) / scale))


@jax.jit
def _pieces(rows, slot, segments: _Segments, window: _Window, tolerance) -> Array:
    """Pieces of each row's segment in slot: ceil(s / (tolerance l)), at least 1 (Sampling.field_tolerance).

    Rows past the end are padding (one piece).
    """
    position = segments.position.at[rows, slot].get(mode="fill", fill_value=0.0)
    velocity = segments.velocity.at[rows, slot].get(mode="fill", fill_value=0.0)
    position = position[:, TRANSVERSE_AXES]
    velocity = velocity[:, TRANSVERSE_AXES]
    duration = segments.duration.at[rows, slot].get(mode="fill", fill_value=0.0)
    fraction = jnp.linspace(0.0, 1.0, PROBES)
    probes = (
        position[:, None]
        + fraction[None, :, None] * duration[:, None, None] * velocity[:, None]
    )
    intensity = _sample_intensity(window, probes)
    peak = jnp.max(window.intensity, axis=(-2, -1))
    scale = jnp.where(peak > 0, peak, jnp.inf)[:, None]
    # s / l = s sqrt(max |d^2 I| / (PROBES - 1)^-2 s^-2 / max I), the probe spacing s / (PROBES - 1)
    curvature = jnp.max(jnp.abs(jnp.diff(intensity, n=2, axis=-1)), axis=-1) / scale
    local = (PROBES - 1) * jnp.sqrt(jnp.max(curvature, axis=0))
    # probes farther apart than the window's shortest length miss its beam: that length is l
    window_ratio = duration * jnp.linalg.norm(velocity, axis=-1) * _sharpest(window)
    ratio = jnp.where(window_ratio > PROBES - 1, window_ratio, local)
    return jnp.maximum(1, jnp.ceil(ratio / tolerance)).astype(int)


def _padded_rows(rows: np.ndarray, n_atoms: int) -> Array:
    """Rows padded with the out-of-range index n_atoms to the next power of two.

    Few bucket sizes, so each compiles once; the scatter drops the padding rows.
    """
    size = 1 << (rows.size - 1).bit_length()
    return jnp.asarray(np.concatenate([rows, np.full(size - rows.size, n_atoms)]))


def _replay(
    states,
    start: Ensemble,
    events: Events,
    step: float,
    window: _Window,
    medium,
    tolerance: float | None,
) -> Replay:
    """replay_step on a prepared window of stacked intensities; rabi (n_beams, n_atoms)."""
    tolerance = _field_tolerance(tolerance, medium)
    n_atoms = start.position.shape[0]
    segments = _segments(start, events, step)
    replayed = Replay(
        jnp.asarray(states),
        jnp.zeros((len(medium.beams), n_atoms)),
        start.position[:, TRANSVERSE_AXES],
    )
    counts = np.asarray(events.count)
    for slot in range(int(counts.max(initial=0)) + 1):
        rows = np.flatnonzero(counts >= slot)
        pieces = (
            np.ones(rows.size, dtype=int)
            if math.isinf(tolerance)
            else np.asarray(
                _pieces(_padded_rows(rows, n_atoms), slot, segments, window, tolerance)
            )[: rows.size]
        )
        for piece in range(int(pieces.max())):
            chosen = rows[pieces > piece]
            # every atom in one unpadded round: padding to a power of two would cost up to 2x
            padded = (
                jnp.arange(n_atoms)
                if chosen.size == n_atoms
                else _padded_rows(chosen, n_atoms)
            )
            split = np.ones(padded.size, dtype=int)
            split[: chosen.size] = pieces[pieces > piece]
            replayed = _advance_rows(
                replayed, padded, slot, piece, split, segments, window, medium
            )
    return replayed


def _field_tolerance(tolerance: float | None, medium: ReferenceMedium) -> float:
    """Sampling.field_tolerance with None resolved for the medium's number of beams."""
    if tolerance is not None:
        return tolerance
    else:
        return AUTO_FIELD_TOLERANCE if len(medium.beams) > 1 else NO_PIECES


def _unstacked(replayed: Replay, has_axis: bool) -> Replay:
    """Return replayed with rabi (n_atoms,) for a caller who gave no beam axis."""
    return replayed if has_axis else replayed._replace(rabi=replayed.rabi[0])


def replay_step(
    states,
    start: Ensemble,
    events: Events,
    step: float,
    *,
    intensity,
    grid: PlaneGrid,
    medium: ReferenceMedium,
    field_tolerance: float | None = None,
) -> Replay:
    """Advance the internal states along the paths of one transport step.

    Each segment between events is one exact step of alkalichi.trajectory.advance_drives at
    the Rabi frequency of each beam's bilinear intensity at the segment's midpoint (zero
    outside the window) and at the Doppler shift -k_l v_z of the segment, or field_tolerance
    cuts it into equal pieces, each such a step at its own midpoint (Sampling.field_tolerance);
    a WALL event resets the atom to rho_th, a COLLISION only changes the velocity of the next
    segment.

    Args:
        states: Real density vectors at the step start, (n_atoms, m).
        start: Ensemble at the step start (the one given to alkalichi.transport.advance).
        events: Events of the step.
        step: Step length h, s.
        intensity: Intensity on the grid window, W/m^2: (n_x, n_y) for a one-beam medium,
            or (n_beams, n_x, n_y).
        grid: Plane grid of the intensity.
        medium: The medium.
        field_tolerance: As Sampling.field_tolerance; None (default) is AUTO_FIELD_TOLERANCE
            for several beams, NO_PIECES (never cut) for one.

    Returns:
        The Replay: states at the step end and each atom's last segment; rabi has the beam
        axis of intensity.

    Raises:
        ValueError: If the intensity does not have the window's shape or the beams' count.
    """
    stacked, has_axis = _beam_axis(intensity, medium)
    window = _window(stacked, grid)
    replayed = _replay(states, start, events, step, window, medium, field_tolerance)
    return _unstacked(replayed, has_axis)


def _step(
    medium: ReferenceMedium,
    sampling: Sampling,
    window: _Window,
    atoms: Atoms,
    key: Array,
) -> tuple[Atoms, Replay]:
    """One transport step and its replay."""
    step = sampling.step
    ensemble, events = advance_ensemble(atoms.ensemble, key, step, medium.kinetics)
    replayed = _replay(
        atoms.states,
        atoms.ensemble,
        events,
        step,
        window,
        medium,
        sampling.field_tolerance,
    )
    return Atoms(ensemble, replayed.states), replayed


@functools.partial(jax.jit, static_argnames=("medium",))
def _tally(
    tally: _Tally, replayed: Replay, batch, edges, medium: ReferenceMedium
) -> _Tally:
    """Add one snapshot: each lit atom's chi of each beam to its (beam, batch, bin)."""
    n_bins = edges.size - 1
    bins = jnp.searchsorted(edges, jnp.linalg.norm(replayed.midpoint, axis=-1), "right")
    lit = replayed.rabi > 0
    valid = lit & (bins <= n_bins)
    readouts = jnp.stack(
        [readout(replayed.states, medium.sup, beam.line) for beam in medium.beams]
    )
    prefactors = jnp.array([beam.chi_prefactor for beam in medium.beams])[:, None]
    chi = prefactors * readouts / jnp.where(lit, replayed.rabi, jnp.inf)
    beam = jnp.arange(len(medium.beams))[:, None]
    cell = jnp.where(valid, (beam * ERROR_BATCHES + batch) * n_bins + bins - 1, 0)
    size = tally.weights.size
    sums = jax.ops.segment_sum(
        jnp.where(valid, chi, 0.0).ravel(), cell.ravel(), num_segments=size
    )
    weights = jax.ops.segment_sum(
        valid.astype(float).ravel(), cell.ravel(), num_segments=size
    )
    return _Tally(
        tally.sums + sums.reshape(tally.sums.shape),
        tally.weights + weights.reshape(tally.weights.shape),
    )


def _estimate(tally: _Tally) -> tuple[Array, Array]:
    """Mean chi per bin and its batch-means standard error (ratio estimator), axes (..., batch, bin).

    With S_b, W_b the sum and count of batch b, s_b = W_b / W and m = sum S_b / sum W_b, the
    variance is sum_b s_b^2 (S_b / W_b - m)^2 / (1 - sum_b s_b^2): unbiased for independent
    samples whatever the W_b (an empty batch drops out), and the plain batch-means formula,
    factor B / (B - 1), when the W_b are equal. A bin whose samples all sit in one batch has
    no error estimate: NaN.
    """
    weights = jnp.sum(tally.weights, axis=-2, keepdims=True)
    chi = jnp.sum(tally.sums, axis=-2, keepdims=True) / weights
    batch_chi = jnp.where(tally.weights > 0, tally.sums / tally.weights, chi)
    share = tally.weights / weights
    spread = 1 - jnp.sum(share**2, axis=-2)
    scale = jnp.where(spread > 0, 1 / spread, jnp.nan)
    deviation = batch_chi - chi
    error = jnp.sqrt(scale * jnp.sum(share**2 * deviation.real**2, axis=-2))
    error_imag = jnp.sqrt(scale * jnp.sum(share**2 * deviation.imag**2, axis=-2))
    chi = jnp.squeeze(chi, axis=-2)
    return chi, jax.lax.complex(error, error_imag)


def _check_atoms(atoms: Atoms) -> None:
    """Raise ValueError unless there are at least ERROR_BATCHES atoms."""
    if atoms.states.shape[0] < ERROR_BATCHES:
        raise ValueError(
            f"need at least {ERROR_BATCHES} atoms for the error batches, got "
            f"{atoms.states.shape[0]}"
        )


def relax_slab(
    medium: ReferenceMedium,
    sampling: Sampling,
    grid: PlaneGrid,
    intensity,
    atoms: Atoms,
    key: Array,
) -> SlabResult:
    """Relax the atoms under frozen intensity maps and estimate chi(r) of every beam.

    Runs sampling.burn_in steps, then sampling.samples steps whose end snapshots enter the
    estimator of the module docstring. Warm start: pass the atoms of the previous result.

    Args:
        medium: The medium.
        sampling: Step, burn-in, samples, radial bins and field tolerance.
        grid: Plane grid of the intensity.
        intensity: Intensity on the window, W/m^2: (n_x, n_y) for a one-beam medium, or
            (n_beams, n_x, n_y) in the order of medium.beams.
        atoms: Atoms at the start.
        key: PRNG key.

    Returns:
        The SlabResult; chi and error have the beam axis of intensity.

    Raises:
        ValueError: If the intensity does not have the window's shape or the beams' count,
            or there are fewer than ERROR_BATCHES atoms.
    """
    _check_atoms(atoms)
    stacked, has_axis = _beam_axis(intensity, medium)
    window = _window(stacked, grid)
    keys = jax.random.split(key, sampling.burn_in + sampling.samples)
    for step_key in keys[: sampling.burn_in]:
        atoms, _ = _step(medium, sampling, window, atoms, step_key)
    n_atoms = atoms.states.shape[0]
    shape = (len(medium.beams), ERROR_BATCHES, sampling.edges.size - 1)
    tally = _Tally(jnp.zeros(shape, dtype=complex), jnp.zeros(shape))
    batch = jnp.arange(n_atoms) * ERROR_BATCHES // n_atoms
    edges = jnp.asarray(sampling.edges, dtype=float)
    for step_key in keys[sampling.burn_in :]:
        atoms, replayed = _step(medium, sampling, window, atoms, step_key)
        tally = _tally(tally, replayed, batch, edges, medium)
    chi, error = _estimate(tally)
    return SlabResult(
        chi if has_axis else chi[0], error if has_axis else error[0], atoms
    )


def chi_on_grid(chi, sampling: Sampling, grid: PlaneGrid) -> Array:
    """Radial chi put on the grid window, linear in r^2 between the bins' mean r^2.

    Exact for a chi linear in r^2. Bins without a sample (NaN) are skipped; pixels inside
    the first or beyond the last mean r^2 with a sample take that bin's value.

    Args:
        chi: chi per radial bin, complex (n_bins,), as SlabResult.chi.
        sampling: Sampling whose edges define the bins.
        grid: Plane grid.

    Returns:
        chi on the window, complex (n_x, n_y).

    Raises:
        ValueError: If no bin has a sample.
    """
    values = np.asarray(chi)
    known = np.isfinite(values)
    if not np.any(known):
        raise ValueError("no radial bin holds a sample: no atom saw light")
    square = grid.x[:, None] ** 2 + grid.y[None, :] ** 2
    mean_squares = sampling.mean_squares[known]
    real = np.interp(square, mean_squares, values.real[known])
    imag = np.interp(square, mean_squares, values.imag[known])
    return jax.lax.complex(jnp.asarray(real), jnp.asarray(imag))


def _chi_maps(chi, has_axis: bool, sampling: Sampling, grid: PlaneGrid) -> Array:
    """chi_on_grid of each beam's radial chi, (n_beams, n_x, n_y)."""
    per_beam = chi if has_axis else chi[None]
    return jnp.stack([chi_on_grid(beam_chi, sampling, grid) for beam_chi in per_beam])


def _propagate(fields, chi, grid: PlaneGrid, medium: ReferenceMedium, length) -> Array:
    """propagate_slab of each beam's field with its chi and wavelength, (n_beams, n_x, n_y)."""
    return jnp.stack(
        [
            propagate_slab(field, beam_chi, grid, beam.wavelength, length)
            for field, beam_chi, beam in zip(fields, chi, medium.beams, strict=True)
        ]
    )


def march(
    medium: ReferenceMedium,
    sampling: Sampling,
    grid: PlaneGrid,
    field,
    atoms: Atoms,
    key: Array,
    slab_length: float,
    n_slabs: int,
) -> MarchResult:
    """March the field of every beam through n_slabs slabs, chi of each taken at the slab middle.

    Second order in slab_length at one relaxation per slab. The fields are carried to the
    slab middle with the chi of the previous slab (for the first slab, of a relaxation under
    the entry fields); relax_slab under their intensities gives the slab's chi of each beam,
    and alkalichi.propagation.propagate_slab carries each entry field over slab_length with
    its own chi and wavelength (co-propagating beams along +z). The atoms are carried over.
    Calls: one relax_slab under the entry fields with the first of
    jax.random.split(key, n_slabs + 1), then one per slab with the next key, each starting
    from the atoms the previous one returned.

    Stability of the lag (linearised for a uniform field, scalar recursion of the scheme): the
    lag adds a second mode per slab, the smaller root of lambda^2 - (1 - 3e/2) lambda - e/2,
    e = k dz d(Im chi)/d(ln I). A saturating absorption (e < 0) keeps it in (0, 1/3) at any
    dz; an absorption that grows with the intensity (e > 0) makes it negative, and unstable
    from e = 1, where it reaches -1. The index part of chi does not feed back in a uniform
    field; its feedback through diffraction is not analysed.

    Args:
        medium: The medium.
        sampling: Step, burn-in, samples, radial bins and field tolerance of every relaxation.
        grid: Plane grid of the field.
        field: Entry field envelope, V/m, complex: (n_x, n_y) for a one-beam medium, or
            (n_beams, n_x, n_y) in the order of medium.beams.
        atoms: Atoms at the start.
        key: PRNG key.
        slab_length: Slab length dz, m.
        n_slabs: Number of slabs.

    Returns:
        The MarchResult; its chi and error are those of the slab middles, field, chi and
        error with the beam axis of field.

    Raises:
        ValueError: If the field does not have the beams' count (relax_slab raises on the
            window's shape).
    """
    fields, has_axis = _beam_axis(field, medium)
    starter_key, *slab_keys = jax.random.split(key, n_slabs + 1)
    slab = relax_slab(
        medium, sampling, grid, field_intensity(field), atoms, starter_key
    )
    chi = _chi_maps(slab.chi, has_axis, sampling, grid)
    chis, errors = [], []
    for slab_key in slab_keys:
        middle = _propagate(fields, chi, grid, medium, slab_length * SLAB_MIDDLE)
        intensity = field_intensity(middle if has_axis else middle[0])
        slab = relax_slab(medium, sampling, grid, intensity, slab.atoms, slab_key)
        chi = _chi_maps(slab.chi, has_axis, sampling, grid)
        fields = _propagate(fields, chi, grid, medium, slab_length)
        chis.append(slab.chi)
        errors.append(slab.error)
    return MarchResult(
        fields if has_axis else fields[0],
        jnp.stack(chis),
        jnp.stack(errors),
        slab.atoms,
    )
