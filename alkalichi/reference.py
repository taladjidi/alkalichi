"""Tier 3, the reference model: DSMC test atoms carrying full OBE states, and the z-march.

Each test atom flies through the cell (alkalichi.transport) and carries its real density
vector (alkalichi.trajectory), under the field of the current slab
(notes/design/reference_model.md sections 3-4). Over one transport step the path of an atom
is straight between its events, so the step is replayed segment by segment: each segment is
one exact constant-field step, at the Rabi frequency of the local intensity at the segment's
midpoint (exponential midpoint rule, second order: alkalichi.trajectory.advance) and the
Doppler shift -k v_z of the segment. A wall hit resets the atom to rho_th (no wall memory); a
collision changes its velocity only (spin exchange is the linear ground relaxation of the
generator). Segments are replayed in rounds by event slot: round 0 advances every atom up to
its first event or the step end, round k only the atoms with at least k events, gathered.
An atom without an event in the step therefore costs one matrix exponential, and an unused
event slot costs none.

Estimator (design section 3.3). After burn_in steps, each of the next samples steps takes one
snapshot per atom at the step end: the atom's chi_i = chi_prefactor * readout_i / Omega_i,
with Omega_i the Rabi frequency of its last segment, binned at the radius of that segment's
midpoint. The state at the step end is the exact solution for that held Omega_i, so its optical
coherence belongs to Omega_i and to the midpoint where Omega_i was sampled. The bin value is the
mean of these per-atom ratios over all snapshots in the bin; every snapshot weighs the same step
duration, so this is the average over the atom time spent in the bin. Atoms with Omega_i = 0
(outside the window, where the field is zero) give 0/0 and are left out; a bin without any
sample is NaN, and chi_on_grid interpolates over the bins that have one. Standard errors come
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
from alkalichi.susceptibility import Rates, chi_prefactor, rabi_frequency
from alkalichi.trajectory import (
    advance as advance_states,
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
MIN_EDGES = 2  # one radial bin needs two edges
SLAB_MIDDLE = 0.5  # fraction of a slab where its chi is taken; not tunable: only the midpoint rule is O(dz^2) (tests/test_reference.py, saturable absorber against the Lambert-W closed form)


@dataclass(frozen=True, eq=False)
class ReferenceMedium:
    """Everything of a tier-3 slab that does not depend on the field.

    Hashed by identity (eq=False), so that it is a static jit argument compiled once per medium.

    Attributes:
        sup: Superoperators of the basis.
        line: Driven line name.
        detuning: Core detuning Delta of the laser, rad/s (alkalichi.susceptibility.core_detuning).
        rates: Collision rates with transit = 0: the atoms leave the beam explicitly.
        kinetics: Test-atom kinematics.
        wavelength: Vacuum wavelength of the line, m.
        reduced_dipole: Reduced dipole d of the line, C m.
        chi_prefactor: 2 N d^2 / (eps0 hbar), rad/s; chi of an atom is it times readout / Omega.
    """

    sup: SuperOperators
    line: str
    detuning: float
    rates: Rates
    kinetics: Kinetics
    wavelength: float
    reduced_dipole: float
    chi_prefactor: float

    @property
    def wavenumber(self) -> float:
        """Vacuum wavenumber k = 2 pi / lambda of the line, rad/m."""
        return math.tau / self.wavelength


def reference_medium(
    basis: Basis, line: str, detuning: float, rates: Rates, kinetics: Kinetics
) -> ReferenceMedium:
    """Build the ReferenceMedium of a basis, with the transit rate switched off.

    Args:
        basis: Level basis.
        line: Driven line name.
        detuning: Core detuning Delta, rad/s.
        rates: Collision rates; rates.density sets chi, transit is replaced by 0.
        kinetics: Test-atom kinematics (kinetics.density sets the collision rate).

    Returns:
        The ReferenceMedium.
    """
    dipole = basis.reduced_dipole[line]
    return ReferenceMedium(
        sup=build_superoperators(basis),
        line=line,
        detuning=float(detuning),
        rates=rates._replace(transit=jnp.zeros(())),
        kinetics=kinetics,
        wavelength=basis.wavelength[line],
        reduced_dipole=dipole,
        chi_prefactor=float(chi_prefactor(rates.density, dipole)),
    )


@dataclass(frozen=True, eq=False)
class Sampling:
    """Time step, burn-in, averaging length and radial bins of a slab relaxation.

    Attributes:
        step: Transport step h, s; also the interval between estimator snapshots.
        burn_in: Steps run before the estimator starts, >= 0.
        samples: Steps whose end snapshots enter the estimator, >= 1.
        edges: Radial bin edges, m: 1D, increasing, edges[0] = 0.
    """

    step: float
    burn_in: int
    samples: int
    edges: np.ndarray

    def __post_init__(self) -> None:
        """Raise ValueError unless step > 0, burn_in >= 0, samples >= 1 and the edges are valid."""
        edges = np.asarray(self.edges)
        if not (self.step > 0 and self.burn_in >= 0 and self.samples >= 1):
            raise ValueError(
                f"need step > 0, burn_in >= 0 and samples >= 1, got {self.step}, "
                f"{self.burn_in}, {self.samples}"
            )
        elif edges.ndim != 1 or edges.size < MIN_EDGES:
            raise ValueError(f"edges must be 1D with at least 2 entries, got {edges}")
        elif edges[0] != 0 or not np.all(np.diff(edges) > 0):
            raise ValueError(f"edges must start at 0 and increase, got {edges}")
        else:
            pass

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
        rabi: Rabi frequency Omega of the last segment, rad/s, (n_atoms,).
        midpoint: (x, y) of the last segment's midpoint, m, (n_atoms, 2).
    """

    states: Array
    rabi: Array
    midpoint: Array


class SlabResult(NamedTuple):
    """chi(r) of one slab and the atoms after it.

    Attributes:
        chi: Mean chi per radial bin, complex (n_bins,); NaN in a bin without a sample.
        error: Standard error of chi: real part that of Re chi, imaginary part that of Im chi.
        atoms: Atoms at the end of the slab relaxation (warm start of the next one).
    """

    chi: Array
    error: Array
    atoms: Atoms


class MarchResult(NamedTuple):
    """Field after the march and chi(r) of every slab.

    Attributes:
        field: Field envelope at the exit, V/m, complex (n_x, n_y).
        chi: chi per slab and radial bin, complex (n_slabs, n_bins).
        error: Standard error of chi, as SlabResult.error, (n_slabs, n_bins).
        atoms: Atoms at the end of the last slab.
    """

    field: Array
    chi: Array
    error: Array
    atoms: Atoms


class _Window(NamedTuple):
    """Intensity on the grid window, its first pixel and its spacing (x, y), SI units."""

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
    """Sums of chi and snapshot counts per (batch, bin)."""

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
    """Window of an intensity map on the grid; ValueError if the shapes differ."""
    if jnp.shape(intensity) != grid.window_shape():
        raise ValueError(
            f"intensity shape {jnp.shape(intensity)} differs from the window "
            f"{grid.window_shape()}"
        )
    else:
        pass
    return _Window(
        jnp.asarray(intensity, dtype=float),
        jnp.array([grid.x[0], grid.y[0]]),
        jnp.array([grid.x[1] - grid.x[0], grid.y[1] - grid.y[0]]),
    )


def _sample_intensity(window: _Window, points: Array) -> Array:
    """Bilinear intensity at points (n, 2), W/m^2; DARK outside the window."""
    pixel = (points - window.origin) / window.spacing
    return map_coordinates(
        window.intensity,
        list(pixel.T),
        order=INTERPOLATION_ORDER,
        mode="constant",
        cval=DARK,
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
    segments: _Segments,
    window: _Window,
    medium: ReferenceMedium,
) -> Replay:
    """Advance the atoms in rows over their segment in slot; rows past the end are padding."""
    position = segments.position.at[rows, slot].get(mode="fill", fill_value=0.0)
    velocity = segments.velocity.at[rows, slot].get(mode="fill", fill_value=0.0)
    duration = segments.duration.at[rows, slot].get(mode="fill", fill_value=0.0)
    wall = segments.wall.at[rows, slot].get(mode="fill", fill_value=False)
    midpoint = (
        position[:, TRANSVERSE_AXES]
        + MIDPOINT * duration[:, None] * velocity[:, TRANSVERSE_AXES]
    )
    rabi = rabi_frequency(_sample_intensity(window, midpoint), medium.reduced_dipole)
    states = advance_states(
        replayed.states.at[rows].get(mode="fill", fill_value=0.0),
        rabi,
        -medium.wavenumber * velocity[:, AXIAL],
        duration,
        sup=medium.sup,
        line=medium.line,
        detuning=medium.detuning,
        rates=medium.rates,
    )
    return Replay(
        replayed.states.at[rows].set(reset(states, wall, medium.sup), mode="drop"),
        replayed.rabi.at[rows].set(rabi, mode="drop"),
        replayed.midpoint.at[rows].set(midpoint, mode="drop"),
    )


def _padded_rows(rows: np.ndarray, n_atoms: int) -> Array:
    """Rows padded with the out-of-range index n_atoms to the next power of two.

    Few bucket sizes, so each compiles once; the scatter drops the padding rows.
    """
    size = 1 << (rows.size - 1).bit_length()
    return jnp.asarray(np.concatenate([rows, np.full(size - rows.size, n_atoms)]))


def _replay(
    states, start: Ensemble, events: Events, step: float, window: _Window, medium
) -> Replay:
    """replay_step on a prepared window."""
    n_atoms = start.position.shape[0]
    segments = _segments(start, events, step)
    replayed = Replay(
        jnp.asarray(states), jnp.zeros(n_atoms), start.position[:, TRANSVERSE_AXES]
    )
    replayed = _advance_rows(replayed, jnp.arange(n_atoms), 0, segments, window, medium)
    counts = np.asarray(events.count)
    for slot in range(1, int(counts.max(initial=0)) + 1):
        rows = _padded_rows(np.flatnonzero(counts >= slot), n_atoms)
        replayed = _advance_rows(replayed, rows, slot, segments, window, medium)
    return replayed


def replay_step(
    states,
    start: Ensemble,
    events: Events,
    step: float,
    *,
    intensity,
    grid: PlaneGrid,
    medium: ReferenceMedium,
) -> Replay:
    """Advance the internal states along the paths of one transport step.

    Each segment between events is one exact step of alkalichi.trajectory.advance at the Rabi
    frequency of the bilinear intensity at the segment's midpoint (zero outside the window) and
    at the Doppler shift -k v_z of the segment; a WALL event resets the atom to rho_th, a
    COLLISION only changes the velocity of the next segment.

    Args:
        states: Real density vectors at the step start, (n_atoms, m).
        start: Ensemble at the step start (the one given to alkalichi.transport.advance).
        events: Events of the step.
        step: Step length h, s.
        intensity: Intensity on the grid window, W/m^2, (n_x, n_y).
        grid: Plane grid of the intensity.
        medium: The medium.

    Returns:
        The Replay: states at the step end and each atom's last segment.

    Raises:
        ValueError: If the intensity does not have the window's shape.
    """
    return _replay(states, start, events, step, _window(intensity, grid), medium)


def _step(
    medium: ReferenceMedium, step: float, window: _Window, atoms: Atoms, key: Array
) -> tuple[Atoms, Replay]:
    """One transport step and its replay."""
    ensemble, events = advance_ensemble(atoms.ensemble, key, step, medium.kinetics)
    replayed = _replay(atoms.states, atoms.ensemble, events, step, window, medium)
    return Atoms(ensemble, replayed.states), replayed


@functools.partial(jax.jit, static_argnames=("medium",))
def _tally(
    tally: _Tally, replayed: Replay, batch, edges, medium: ReferenceMedium
) -> _Tally:
    """Add one snapshot: each lit atom's chi to its (batch, bin)."""
    n_bins = edges.size - 1
    bins = jnp.searchsorted(edges, jnp.linalg.norm(replayed.midpoint, axis=-1), "right")
    lit = replayed.rabi > 0
    valid = lit & (bins <= n_bins)
    chi = (
        medium.chi_prefactor
        * readout(replayed.states, medium.sup, medium.line)
        / jnp.where(lit, replayed.rabi, jnp.inf)
    )
    cell = jnp.where(valid, batch * n_bins + bins - 1, 0)
    size = tally.weights.size
    sums = jax.ops.segment_sum(jnp.where(valid, chi, 0.0), cell, num_segments=size)
    weights = jax.ops.segment_sum(valid.astype(float), cell, num_segments=size)
    return _Tally(
        tally.sums + sums.reshape(tally.sums.shape),
        tally.weights + weights.reshape(tally.weights.shape),
    )


def _estimate(tally: _Tally) -> tuple[Array, Array]:
    """Mean chi per bin and its batch-means standard error (ratio estimator).

    With S_b, W_b the sum and count of batch b, s_b = W_b / W and m = sum S_b / sum W_b, the
    variance is sum_b s_b^2 (S_b / W_b - m)^2 / (1 - sum_b s_b^2): unbiased for independent
    samples whatever the W_b (an empty batch drops out), and the plain batch-means formula,
    factor B / (B - 1), when the W_b are equal. A bin whose samples all sit in one batch has
    no error estimate: NaN.
    """
    weights = jnp.sum(tally.weights, axis=0)
    chi = jnp.sum(tally.sums, axis=0) / weights
    batch_chi = jnp.where(tally.weights > 0, tally.sums / tally.weights, chi)
    share = tally.weights / weights
    spread = 1 - jnp.sum(share**2, axis=0)
    scale = jnp.where(spread > 0, 1 / spread, jnp.nan)
    deviation = batch_chi - chi
    error = jnp.sqrt(scale * jnp.sum(share**2 * deviation.real**2, axis=0))
    error_imag = jnp.sqrt(scale * jnp.sum(share**2 * deviation.imag**2, axis=0))
    return chi, jax.lax.complex(error, error_imag)


def _check_atoms(atoms: Atoms) -> None:
    """Raise ValueError unless there are at least ERROR_BATCHES atoms."""
    if atoms.states.shape[0] < ERROR_BATCHES:
        raise ValueError(
            f"need at least {ERROR_BATCHES} atoms for the error batches, got "
            f"{atoms.states.shape[0]}"
        )
    else:
        pass


def relax_slab(
    medium: ReferenceMedium,
    sampling: Sampling,
    grid: PlaneGrid,
    intensity,
    atoms: Atoms,
    key: Array,
) -> SlabResult:
    """Relax the atoms under a frozen intensity map and estimate chi(r).

    Runs sampling.burn_in steps, then sampling.samples steps whose end snapshots enter the
    estimator of the module docstring. Warm start: pass the atoms of the previous result.

    Args:
        medium: The medium.
        sampling: Step, burn-in, samples and radial bins.
        grid: Plane grid of the intensity.
        intensity: Intensity on the window, W/m^2, (n_x, n_y).
        atoms: Atoms at the start.
        key: PRNG key.

    Returns:
        The SlabResult.

    Raises:
        ValueError: If the intensity does not have the window's shape or there are fewer
            than ERROR_BATCHES atoms.
    """
    _check_atoms(atoms)
    window = _window(intensity, grid)
    keys = jax.random.split(key, sampling.burn_in + sampling.samples)
    for step_key in keys[: sampling.burn_in]:
        atoms, _ = _step(medium, sampling.step, window, atoms, step_key)
    n_atoms = atoms.states.shape[0]
    shape = (ERROR_BATCHES, sampling.edges.size - 1)
    tally = _Tally(jnp.zeros(shape, dtype=complex), jnp.zeros(shape))
    batch = jnp.arange(n_atoms) * ERROR_BATCHES // n_atoms
    edges = jnp.asarray(sampling.edges, dtype=float)
    for step_key in keys[sampling.burn_in :]:
        atoms, replayed = _step(medium, sampling.step, window, atoms, step_key)
        tally = _tally(tally, replayed, batch, edges, medium)
    chi, error = _estimate(tally)
    return SlabResult(chi, error, atoms)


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
    else:
        pass
    square = grid.x[:, None] ** 2 + grid.y[None, :] ** 2
    mean_squares = sampling.mean_squares[known]
    real = np.interp(square, mean_squares, values.real[known])
    imag = np.interp(square, mean_squares, values.imag[known])
    return jax.lax.complex(jnp.asarray(real), jnp.asarray(imag))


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
    """March the field through n_slabs slabs, chi of each taken at the slab middle.

    Second order in slab_length at one relaxation per slab. The field is carried to the
    slab middle with the chi of the previous slab (for the first slab, of a relaxation under
    the entry field); relax_slab under that intensity gives the slab's chi, and
    alkalichi.propagation.propagate_slab carries the entry field over slab_length with it.
    The atoms are carried over. Calls: one relax_slab under the entry field with the first
    of jax.random.split(key, n_slabs + 1), then one per slab with the next key, each
    starting from the atoms the previous one returned.

    Stability of the lag (linearised for a uniform field, scalar recursion of the scheme): the
    lag adds a second mode per slab, the smaller root of lambda^2 - (1 - 3e/2) lambda - e/2,
    e = k dz d(Im chi)/d(ln I). A saturating absorption (e < 0) keeps it in (0, 1/3) at any
    dz; an absorption that grows with the intensity (e > 0) makes it negative, and unstable
    from e = 1, where it reaches -1. The index part of chi does not feed back in a uniform
    field; its feedback through diffraction is not analysed.

    Args:
        medium: The medium.
        sampling: Step, burn-in, samples and radial bins of every relaxation.
        grid: Plane grid of the field.
        field: Entry field envelope, V/m, complex (n_x, n_y).
        atoms: Atoms at the start.
        key: PRNG key.
        slab_length: Slab length dz, m.
        n_slabs: Number of slabs.

    Returns:
        The MarchResult; its chi and error are those of the slab middles.
    """
    starter_key, *slab_keys = jax.random.split(key, n_slabs + 1)
    slab = relax_slab(
        medium, sampling, grid, field_intensity(field), atoms, starter_key
    )
    chi = chi_on_grid(slab.chi, sampling, grid)
    chis, errors = [], []
    for slab_key in slab_keys:
        middle = propagate_slab(
            field, chi, grid, medium.wavelength, slab_length * SLAB_MIDDLE
        )
        slab = relax_slab(
            medium, sampling, grid, field_intensity(middle), slab.atoms, slab_key
        )
        chi = chi_on_grid(slab.chi, sampling, grid)
        field = propagate_slab(field, chi, grid, medium.wavelength, slab_length)
        chis.append(slab.chi)
        errors.append(slab.error)
    return MarchResult(field, jnp.stack(chis), jnp.stack(errors), slab.atoms)
