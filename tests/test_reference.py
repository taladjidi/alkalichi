"""Tier-3 reference model: segment replay, chi(r) estimator and z-march against closed forms.

Closed forms: the weak-field two-level atom, chi_v = (N d^2 / (eps0 hbar)) i / (gamma - i(Delta
- k v_z)) per velocity class, and its Maxwell average, the Voigt profile
chi_V = i sqrt(pi) (N d^2 / (eps0 hbar)) w(z) / (k u), z = (Delta + i gamma) / (k u), with w the
Faddeeva function (https://dlmf.nist.gov/7.19); Beer-Lambert power transmission
exp(-k Im chi L) (docs/explanation/susceptibility.md). Tolerances are Z_SCORE standard errors of
the batch estimator plus the stated deterministic bounds.
"""

import dataclasses
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import reference
from alkalichi.ballistic import plane_grid
from alkalichi.constants import (
    HBAR,
    ISOTOPES,
    SPEED_OF_LIGHT,
    SPIN_EXCHANGE_CROSS_SECTION,
    VACUUM_PERMITTIVITY,
)
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import (
    delta_m_sector,
    electron_spin_operators,
    hermitian_maps,
)
from alkalichi.propagation import field_intensity, gaussian_field
from alkalichi.rates import number_density
from alkalichi.reference import (
    ERROR_BATCHES,
    Atoms,
    Sampling,
    SlabResult,
    _estimate,
    _Tally,
    chi_on_grid,
    march,
    reference_medium,
    relax_slab,
    replay_step,
    thermal_atoms,
)
from alkalichi.susceptibility import (
    Rates,
    collision_rates,
    core_detuning,
    rabi_frequency,
    susceptibility,
)
from alkalichi.table import production_basis
from alkalichi.trajectory import advance, readout, thermal_states
from alkalichi.transport import (
    Ensemble,
    EventKind,
    Events,
    advance as advance_ensemble,
    default_kinetics,
    thermal_ensemble,
)
from conftest import D2_DECAY_RATE, D2_REDUCED_DIPOLE, D2_WAVELENGTH
from scipy.special import lambertw, wofz

WAVENUMBER = 2 * math.pi / D2_WAVELENGTH  # rad/m
TEMPERATURE = 423.15  # K; owner cell, 150 C
SELF_BROADENING = (
    2 * math.pi * 100e6
)  # rad/s; test choice: gamma = 3.3e8 s^-1 >> event rates
GAMMA = D2_DECAY_RATE / 2 + SELF_BROADENING / 2  # rad/s; optical coherence decay
DENSITY = (
    1e17  # m^-3; N of the chi prefactor (the collision partners are kinetics.density)
)
DETUNING_DOPPLER = -1.0  # Delta / (k u): one Doppler width below resonance
TRANSIENT_DECAYS = (
    30.0  # exp(-30) = 1e-13: a segment of 30 / rate has forgotten its start
)
Z_SCORE = 4.0  # standard errors allowed per estimate (t with ERROR_BATCHES - 1 dof)
SEED = 0
# Small cell, so that atoms hit the wall often: a window of WINDOW_PIXELS covers the cell.
SMALL_RADIUS = 1e-3  # m
SMALL_HALF_WINDOW = 1.1e-3  # m
WINDOW_PIXELS = 44  # per axis
SMALL_LENGTH = 1e-3  # m; z period of the cell (atoms wrap)
STEP = 1e-6  # s; >> 30 / gamma = 0.09 us
WEAK_INTENSITY = 1e-3  # W/m^2; saturation Omega^2 / (Gamma gamma) = 7e-6
WEAK_ATOMS = 4096
WEAK_EDGES = np.linspace(0.0, SMALL_RADIUS, 5)  # m
WEAK_BURN_IN = 2  # steps; the weak-field two-level atom has no memory past 30 / gamma
WEAK_SAMPLES = 20  # steps
# (a1) one long step: atoms whose last segment lasts TRANSIENT_DECAYS / gamma are steady.
SLOWEST_DECAY = D2_DECAY_RATE / 2  # s^-1; lower bound of every two-level decay rate
PER_ATOM_RTOL = 1e-9  # relative; transient exp(-30) plus round-off, measured 1.2e-12
# (b) saturated two-level, Gaussian beam, collisions off, the wall far from the beam.
SATURATION_PEAK = 3.0  # Omega^2 / (Gamma gamma) on axis
BEAM_WAIST = 0.4e-3  # m
BEAM_RADIUS = 1.6e-3  # m; cell radius
BEAM_HALF_WINDOW = 0.9e-3  # m
BEAM_PIXELS = 144  # per axis: pixel 12.5 um, bilinear error dx^2 / w^2 = 1e-3 of I_0
BEAM_EDGES = np.linspace(0.0, 0.6e-3, 5)  # m
BEAM_STEP = 2e-6  # s; >= 30 / SLOWEST_DECAY = 1.6 us
BEAM_SAMPLES = 15  # steps
MESH_POINTS = 1201  # Doppler nodes; spacing 0.01 u = 0.07 gamma / (k u)
LEGENDRE_NODES = 16  # Gauss-Legendre nodes per radial bin of the tier-1 area average
# (c) a step with many events: open Lambda, collisions 30x denser than the cell's.
DENSE_COLLISIONS = 30.0  # kinetics.density factor
LONG_STEP = 5e-6  # s; ~5 wall flights in R = 1 mm
HAND_ATOMS = 16
LINEAR_INTENSITY = 1e3  # W/m^2 at x = 0
LINEAR_SCALE = 2e-3  # m; I = I_0 (1 + x / scale) > 0 on the window, bilinear-exact
REPLAY_ATOL = 1e-12  # absolute on x; Pade round-off, measured 4.3e-14 (hand and split)
# (d) march at negligible power, a diffracting Gaussian beam (test_propagation SMALL_WAIST).
MARCH_DENSITY = 2e15  # m^-3; k Im chi_V L = 0.9
MARCH_WAIST = 0.2e-3  # m; z_R = k w^2 / 2 = 0.161 m
MARCH_RADIUS = 1.9e-3  # m
MARCH_HALF_WINDOW = (
    2e-3  # m; edge intensity 1e-24 of the peak at 0.2 m (test_propagation)
)
MARCH_PIXELS = 64  # per axis
MARCH_POWER = 1e-9  # W; peak 1.6e-2 W/m^2, saturation 1.1e-4
MARCH_EDGES = np.linspace(0.0, MARCH_RADIUS, 5)  # m
MARCH_SLABS = 4
MARCH_LENGTH = 0.16  # m
MARCH_SAMPLES = 10  # steps per slab
# (f) uniform field through cold closed two-level atoms: a saturable absorber, alpha = alpha_0 / (1 + u).
ORDER_SPEED = (
    1e-2  # m/s; k u / gamma = 2.4e-4, the Doppler shifts change chi by 6e-8 relative
)
ORDER_DETUNING = -1.0  # Delta / gamma
ORDER_SATURATION = 3.0  # u = I / I_s at the entry, I_s the intensity of s = 1 + delta^2
ORDER_DEPTH = 2.0  # alpha_0 L, linear optical depth
ORDER_LENGTH = 0.02  # m
ORDER_SLABS = 4
ORDER_REFINEMENT = 2  # slab-count factor of the finer march
ORDER_ATOMS = 256
ORDER_BURN_IN = 0  # steps: BEAM_STEP alone leaves every atom steady
ORDER_SAMPLES = 1  # steps per slab
ORDER_LORENTZIAN = 1 + ORDER_DETUNING**2  # 1 + delta^2: I_s and alpha_0 scale with it
# dE/dz = -(alpha / 2)(1 + i delta) E: ln(E_out / E_in) per ln(u / u_0)
ORDER_FIELD_PER_LN_INTENSITY = 0.5 * complex(1.0, ORDER_DETUNING)
UNIT_DENSITY = 1.0  # m^-3; _coupling at it is the coupling per atom density
NATURAL_FRACTION = ISOTOPES["Rb87"].abundance  # dimensionless; natural-abundance cell
PREFACTOR_RTOL = (
    1e-14  # relative; chi_prefactor vs 2 eta N_Rb d^2 / (eps0 hbar); measured 0
)
# Error of ln(E_out / E_in), from the scalar recursion of the scheme on d ln u / dz = -alpha_0 / (1 + u):
# 2.1e-3 at 4 slabs and 6.0e-4 at 8 (ratio 3.52); chi frozen at the entry gives 2.6e-2 and 1.4e-2 (1.91).
ORDER_ATOL = 3e-3
ORDER_RATIO_MIN = 3.0
ORDER_RATIO_MAX = 4.5
# (g) march mechanics, relax_slab replaced by a deterministic stub: the MARCH beam (diffracting)
# through a saturable chi lens of its own intensity.
STUB_CHI = (
    4e-6 + 6e-7j
)  # chi at I = 0: (k/2) Re chi L = 2.6 rad, k Im chi L = 0.77 over MARCH_LENGTH
STUB_POWER = 1.0  # W; peak 1.6e7 W/m^2
STUB_SATURATION = 1.6e7  # W/m^2; I_s of the stub chi, the entry peak
STUB_EDGES = np.linspace(0.0, 0.6e-3, 9)  # m; 75 um bins out to 3 waists
STUB_SLABS = (4, 8, 16)  # slab counts over MARCH_LENGTH
STUB_RATIO = (
    3.0,
    4.5,
)  # successive-difference ratio; 4 at second order, measured 3.54 (1.88 with chi from the slab entry)
STUB_STATE_STEP = 1.0  # the stub raises every state by this per call
# (e) standard error against atom count.
SMALL_ATOMS = 1024  # WEAK_ATOMS / 4: the error doubles
ERROR_RATIO = 2.0  # sqrt(WEAK_ATOMS / SMALL_ATOMS)
NOISE_EDGES = np.linspace(0.0, SMALL_RADIUS, 9)  # m; 8 bins x (Re, Im) = 16 ratios
ERROR_SPREAD = 1.0 / math.sqrt(
    ERROR_BATCHES - 1
)  # relative std of one error ratio, sqrt(2) x 1/sqrt(2 (B - 1))
# Production basis, owner beam on a small cell: <S_z> stays zero (B = 0, pi light).
PRODUCTION_ATOMS = ERROR_BATCHES
PRODUCTION_WAIST = 1e-3  # m
PRODUCTION_RADIUS = 2e-3  # m
PRODUCTION_HALF_WINDOW = 2.2e-3  # m
PRODUCTION_PIXELS = 44
PRODUCTION_POWER = 1.0  # W
PRODUCTION_DETUNING = -2e9  # Hz from F=2 -> F'=3
SPIN_ATOL = 1e-11  # absolute on <S_z>; zero by the mirror y -> -y, measured 5.7e-13
PRODUCTION_STEPS = (
    3  # steps of STEP: enough for optical pumping to move the ground state
)
PUMPED_MIN = (
    1e-3  # max |x - x_th| after PRODUCTION_STEPS, measured 0.135: the light acted
)
GRID_TEST_PIXELS = 16  # per axis, chi_on_grid check
DRAWS = 20_000  # synthetic tallies per weight pattern of the error-bar check
IMAG_SPREAD = 2.0  # std of the synthetic Im samples; the Re samples have std 1
EVEN_WEIGHTS = (4.0,) * ERROR_BATCHES  # samples per batch
SPARSE_WEIGHTS = (3.0, 1.0) + (0.0,) * (
    ERROR_BATCHES - 2
)  # two unequal batches, 14 empty
VARIANCE_RTOL = Z_SCORE * math.sqrt(
    2 / DRAWS
)  # the 2-batch variance estimate is chi^2 with 1 dof: relative sd sqrt(2) per draw
PROFILE_AXIS = 2 + 1j  # chi on the axis of the r^2 profile of the chi_on_grid check
PROFILE_CURVATURE = (-3 + 0.5j) * 1e5  # m^-2; its slope in r^2
PROFILE_RTOL = 1e-12  # round-off of the quadrature and the interpolation


def _two_level_medium(basis, kinetics, density=DENSITY):
    """Two-level medium at Delta = DETUNING_DOPPLER k u, SELF_BROADENING, no ground relaxation."""
    doppler_width = WAVENUMBER * kinetics.speed
    rates = Rates(density, SELF_BROADENING, 0.0, 0.0, doppler_width)
    return reference_medium(
        basis, "D2", DETUNING_DOPPLER * doppler_width, rates, kinetics
    )


def _kinetics(radius, **changes):
    """Kinetics of the owner cell with another radius and the given field changes."""
    return dataclasses.replace(
        default_kinetics(TEMPERATURE, SMALL_LENGTH), radius=radius, **changes
    )


def _grid(half_window, pixels, radius):
    """Square window of pixels per side, centred on the axis, x = 0 on a pixel."""
    axis = np.linspace(-half_window, half_window, pixels, endpoint=False)
    return plane_grid(axis, axis, radius)


def _coupling(density):
    """N d^2 / (eps0 hbar), rad/s: chi_v = it i / (gamma - i(Delta - k v))."""
    return density * D2_REDUCED_DIPOLE**2 / (VACUUM_PERMITTIVITY * HBAR)


def _saturation(intensity):
    """Two-level saturation s = Omega^2 / (Gamma gamma) at intensity I, W/m^2."""
    rabi = float(rabi_frequency(intensity, D2_REDUCED_DIPOLE))
    return rabi**2 / (D2_DECAY_RATE * GAMMA)


def _class_chi(detuning, intensity):
    """Two-level chi of the class at Doppler detuning D = Delta - k v_z.

    chi_v = N d^2 / (eps0 hbar gamma) (i - delta) / (1 + delta^2 + s), delta = D / gamma; at
    s = 0 it is N d^2 / (eps0 hbar) i / (gamma - i D).
    """
    delta = detuning / GAMMA
    scale = _coupling(DENSITY) / GAMMA
    return scale * (1j - delta) / (1 + delta**2 + _saturation(intensity))


def _voigt(medium, density=DENSITY):
    """Maxwell average of _class_chi: the Faddeeva Voigt profile."""
    doppler_width = WAVENUMBER * medium.kinetics.speed
    z = (medium.detuning + 1j * GAMMA) / doppler_width
    return 1j * math.sqrt(math.pi) * _coupling(density) * wofz(z) / doppler_width


def _event_rate(kinetics):
    """Mean event rate per atom, s^-1: collisions n sigma <|v - w|> plus walls u / (sqrt(pi) R).

    <|v - w|> = sqrt(2) * 2 u / sqrt(pi) for two Maxwellian atoms; the wall flux of a uniform gas
    is n u / (2 sqrt(pi)) per area and the wall has area 2 / R per volume.
    """
    relative = math.sqrt(2) * 2 * kinetics.speed / math.sqrt(math.pi)
    walls = kinetics.speed / (math.sqrt(math.pi) * kinetics.radius)
    return kinetics.density * kinetics.cross_section * relative + walls


def _weak_bound(kinetics, intensity, density=DENSITY):
    """Bound on the bias of a weak-field bin mean against the Voigt profile.

    Transients: after an event the coherence relaxes to its new class at rate gamma, from a
    deviation of at most 2 max|chi_v| = 2 N d^2 / (eps0 hbar gamma); the age of the last event
    has a density of at most the event rate, so they bias by at most rate * 2 max|chi_v| / gamma.
    Saturation: |chi_v(s) - chi_v(0)| <= s max|chi_v| at the largest intensity.
    """
    largest = _coupling(density) / GAMMA
    return largest * (2 * _event_rate(kinetics) / GAMMA + _saturation(intensity))


def _relax(medium, sampling, grid, intensity, atoms):
    """relax_slab at the test seed."""
    return relax_slab(
        medium, sampling, grid, intensity, atoms, jax.random.key(SEED + 1)
    )


def _within(chi, error, expected, bound):
    """Re and Im of every bin within Z_SCORE errors plus bound of the expected value."""
    deviation = np.asarray(chi) - expected
    error = np.asarray(error)
    return np.all(np.abs(deviation.real) <= Z_SCORE * error.real + bound) and np.all(
        np.abs(deviation.imag) <= Z_SCORE * error.imag + bound
    )


def test_steady_atoms_follow_their_doppler_class(two_level):
    """(a1) After a step, an atom whose last segment is long has chi_v at Delta - k v_z.

    Long: TRANSIENT_DECAYS over the slowest two-level decay, so populations have settled too.
    At sigma_vc = sigma_SE, where most atoms fly that long: at the default sigma_vc the mean
    time between collisions, 0.87 us, is under 30 / SLOWEST_DECAY = 1.6 us and 536 of 4096 do.
    """
    kinetics = _kinetics(SMALL_RADIUS, cross_section=SPIN_EXCHANGE_CROSS_SECTION)
    medium = _two_level_medium(two_level, kinetics)
    grid = _grid(SMALL_HALF_WINDOW, WINDOW_PIXELS, SMALL_RADIUS)
    start = thermal_ensemble(jax.random.key(SEED), WEAK_ATOMS, kinetics)
    end, events = advance_ensemble(start, jax.random.key(SEED + 1), BEAM_STEP, kinetics)
    replayed = replay_step(
        thermal_states(medium.sup, WEAK_ATOMS),
        start,
        events,
        BEAM_STEP,
        intensity=np.full(grid.window_shape(), WEAK_INTENSITY),
        grid=grid,
        medium=medium,
    )
    last_event = np.max(np.where(np.isfinite(events.time), events.time, 0.0), axis=1)
    settled = BEAM_STEP - last_event >= TRANSIENT_DECAYS / SLOWEST_DECAY
    chi = medium.chi_prefactor * readout(replayed.states, medium.sup, "D2")
    chi = np.asarray(chi / replayed.rabi)[settled]
    detuning = medium.detuning - WAVENUMBER * np.asarray(end.velocity[:, 2])[settled]
    expected = _class_chi(detuning, WEAK_INTENSITY)
    assert np.count_nonzero(settled) > WEAK_ATOMS // 2
    assert np.max(np.abs(chi - expected) / np.abs(expected)) <= PER_ATOM_RTOL


def test_weak_field_is_voigt(two_level):
    """(a2) Weak field, walls and collisions on: every bin is the Voigt profile."""
    kinetics = _kinetics(SMALL_RADIUS)
    medium = _two_level_medium(two_level, kinetics)
    grid = _grid(SMALL_HALF_WINDOW, WINDOW_PIXELS, SMALL_RADIUS)
    sampling = Sampling(STEP, WEAK_BURN_IN, WEAK_SAMPLES, WEAK_EDGES)
    atoms = thermal_atoms(jax.random.key(SEED), WEAK_ATOMS, medium)
    intensity = np.full(grid.window_shape(), WEAK_INTENSITY)
    result = _relax(medium, sampling, grid, intensity, atoms)
    bound = _weak_bound(kinetics, WEAK_INTENSITY)
    assert _within(result.chi, result.error, _voigt(medium), bound)


def _area_nodes(edges):
    """Gauss-Legendre nodes in r per bin, (n_bins, LEGENDRE_NODES), and their area weights."""
    nodes, weights = np.polynomial.legendre.leggauss(LEGENDRE_NODES)
    inner, outer = edges[:-1, None], edges[1:, None]
    radius = (inner + outer) / 2 + (outer - inner) / 2 * nodes
    return radius, (outer - inner) / 2 * weights * radius


def _tier1_chi(two_level, medium, intensity):
    """Tier-1 chi(I) of the two-level atom with transit off, on a converged Doppler mesh."""
    return jax.vmap(
        functools.partial(
            susceptibility,
            basis=two_level,
            sup=medium.sup,
            line="D2",
            delta=medium.detuning,
            rates=medium.rates,
            mesh=doppler_mesh(MESH_POINTS),
        )
    )(jnp.asarray(intensity))


def _peak_intensity(rabi):
    """Intensity of Rabi frequency rabi on the two-level line, W/m^2: c eps0 (hbar Omega / d)^2 / 2."""
    field = HBAR * rabi / D2_REDUCED_DIPOLE
    return SPEED_OF_LIGHT * VACUUM_PERMITTIVITY * field**2 / 2


def test_saturated_two_level_is_local(two_level):
    """(b) A closed two-level atom has no ground memory: each bin is the area average of tier 1.

    Collisions off; an atom reaching r <= 0.6 mm in one segment from the wall at 1.6 mm needs
    v_perp >= 2 mm / BEAM_STEP = 1000 m/s, a share exp(-(1000 / u)^2) = 7e-6 of the atoms.
    Bounds: the bilinear intensity is within dx^2 I_0 / w^2 of the Gaussian, and
    |d chi / d s| <= N d^2 / (eps0 hbar gamma) with s = Omega^2 / (Gamma gamma) per class.
    With BEAM_STEP >> 1 / Gamma the state at a step end is steady for the last segment's field,
    so the transit lag of the coherence is zero in the replay.
    """
    kinetics = _kinetics(BEAM_RADIUS, cross_section=0.0)
    medium = _two_level_medium(two_level, kinetics)
    grid = _grid(BEAM_HALF_WINDOW, BEAM_PIXELS, BEAM_RADIUS)
    peak = _peak_intensity(math.sqrt(SATURATION_PEAK * D2_DECAY_RATE * GAMMA))
    radius_squared = grid.x[:, None] ** 2 + grid.y[None, :] ** 2
    intensity = peak * np.exp(-2 * radius_squared / BEAM_WAIST**2)
    sampling = Sampling(BEAM_STEP, 0, BEAM_SAMPLES, BEAM_EDGES)
    atoms = thermal_atoms(jax.random.key(SEED), WEAK_ATOMS, medium)
    result = _relax(medium, sampling, grid, intensity, atoms)
    radius, area = _area_nodes(BEAM_EDGES)
    nodes = peak * np.exp(-2 * radius.ravel() ** 2 / BEAM_WAIST**2)
    local = np.asarray(_tier1_chi(two_level, medium, nodes)).reshape(radius.shape)
    expected = np.sum(area * np.asarray(local), axis=1) / np.sum(area, axis=1)
    pixel = grid.x[1] - grid.x[0]
    slowest = 2 * (BEAM_RADIUS - BEAM_EDGES[-1]) / BEAM_STEP
    bound = (
        _coupling(DENSITY)
        / GAMMA
        * (
            SATURATION_PEAK * pixel**2 / BEAM_WAIST**2
            + 2 * math.exp(-((slowest / kinetics.speed) ** 2))
        )
    )
    assert _within(result.chi, result.error, expected, bound)


def _dense_setup(open_lambda):
    """Open-Lambda medium, small cell with dense collisions, start ensemble and one step's events."""
    base = _kinetics(SMALL_RADIUS)
    kinetics = dataclasses.replace(base, density=base.density * DENSE_COLLISIONS)
    medium = reference_medium(
        open_lambda,
        "D2",
        DETUNING_DOPPLER * WAVENUMBER * kinetics.speed,
        Rates(DENSITY, SELF_BROADENING, 0.0, 0.0, WAVENUMBER * kinetics.speed),
        kinetics,
    )
    start = thermal_ensemble(jax.random.key(SEED), HAND_ATOMS, kinetics)
    _, events = advance_ensemble(start, jax.random.key(SEED + 1), LONG_STEP, kinetics)
    return medium, start, events


def _by_hand(medium, start, events, atom):
    """State of one atom after LONG_STEP and its last midpoint (x, y), segment by segment."""
    step = jax.jit(
        functools.partial(
            advance,
            sup=medium.sup,
            line=medium.line,
            detuning=medium.detuning,
            rates=medium.rates,
        )
    )
    x = thermal_states(medium.sup, 1)
    count = int(events.count[atom])
    for k in range(count + 1):
        begin = 0.0 if k == 0 else float(events.time[atom, k - 1])
        end = LONG_STEP if k == count else float(events.time[atom, k])
        if k == 0:
            position, velocity = start.position[atom], start.velocity[atom]
        else:
            position, velocity = (
                events.position[atom, k - 1],
                events.velocity[atom, k - 1],
            )
        midpoint = np.asarray(position + velocity * (end - begin) / 2)[:2]
        intensity = LINEAR_INTENSITY * (1 + float(midpoint[0]) / LINEAR_SCALE)
        rabi = rabi_frequency(jnp.full(1, intensity), D2_REDUCED_DIPOLE)
        doppler = jnp.full(1, -WAVENUMBER * float(velocity[2]))
        x = step(x, rabi, doppler, end - begin)
        if k < count and int(events.kind[atom, k]) == EventKind.WALL:
            x = thermal_states(medium.sup, 1)
        else:
            pass
    return x[0], midpoint


def test_replay_matches_hand_replay(open_lambda):
    """(c1) replay_step is the path advanced segment by segment, walls reset, field at midpoints."""
    medium, start, events = _dense_setup(open_lambda)
    grid = _grid(SMALL_HALF_WINDOW, WINDOW_PIXELS, SMALL_RADIUS)
    intensity = np.broadcast_to(
        LINEAR_INTENSITY * (1 + grid.x[:, None] / LINEAR_SCALE), grid.window_shape()
    )
    replayed = replay_step(
        thermal_states(medium.sup, HAND_ATOMS),
        start,
        events,
        LONG_STEP,
        intensity=intensity,
        grid=grid,
        medium=medium,
    )
    hands = [_by_hand(medium, start, events, i) for i in range(HAND_ATOMS)]
    hand = np.stack([state for state, _ in hands])
    midpoints = np.stack([midpoint for _, midpoint in hands])
    kinds = np.asarray(events.kind)
    assert np.any(kinds == EventKind.WALL) and np.any(kinds == EventKind.COLLISION)
    np.testing.assert_allclose(replayed.states, hand, rtol=0, atol=REPLAY_ATOL)
    np.testing.assert_allclose(replayed.midpoint, midpoints, rtol=0, atol=REPLAY_ATOL)


def _take(values, source, used, fill):
    """values[atom, source[atom, slot]] where used, fill elsewhere; trailing axes kept."""
    values = np.asarray(values)
    trailing = (1,) * (values.ndim - 2)
    moved = np.take_along_axis(values, source.reshape(source.shape + trailing), 1)
    return np.where(used.reshape(used.shape + trailing), moved, fill)


def _half(events, first):
    """Events of the first (first=True) or second half of LONG_STEP, times from the half's start."""
    time = np.asarray(events.time)
    count = np.asarray(events.count)
    before = np.sum(time < LONG_STEP / 2, axis=1)
    slot = np.arange(time.shape[1])
    shift = np.zeros_like(before) if first else before
    kept = before if first else count - before
    source = np.minimum(slot + shift[:, None], time.shape[1] - 1)
    used = slot < kept[:, None]
    offset = 0.0 if first else LONG_STEP / 2
    kind = np.asarray(events.kind)
    return Events(
        jnp.asarray(_take(time, source, used, np.inf) - offset),
        jnp.asarray(_take(kind, source, used, EventKind.NONE).astype(kind.dtype)),
        jnp.asarray(_take(events.position, source, used, 0.0)),
        jnp.asarray(_take(events.velocity, source, used, 0.0)),
        jnp.asarray(kept.astype(count.dtype)),
    )


def _halfway(start, events):
    """Ensemble at LONG_STEP / 2, flown from the last event before it (z left unwrapped)."""
    time = np.asarray(events.time)
    before = np.sum(time < LONG_STEP / 2, axis=1)
    last = np.maximum(before - 1, 0)[:, None]
    had = before > 0
    position = np.where(
        had[:, None],
        _take(events.position, last, had[:, None], 0.0)[:, 0],
        np.asarray(start.position),
    )
    velocity = np.where(
        had[:, None],
        _take(events.velocity, last, had[:, None], 0.0)[:, 0],
        np.asarray(start.velocity),
    )
    since = LONG_STEP / 2 - _take(time, last, had[:, None], 0.0)[:, 0]
    return Ensemble(
        jnp.asarray(position + velocity * since[:, None]), jnp.asarray(velocity)
    )


def test_split_step_is_the_same_path(open_lambda):
    """(c2) Uniform field: one step of LONG_STEP equals two halves with the events split."""
    medium, start, events = _dense_setup(open_lambda)
    grid = _grid(SMALL_HALF_WINDOW, WINDOW_PIXELS, SMALL_RADIUS)
    intensity = np.full(grid.window_shape(), LINEAR_INTENSITY)
    states = thermal_states(medium.sup, HAND_ATOMS)
    replay = functools.partial(
        replay_step, intensity=intensity, grid=grid, medium=medium
    )
    whole = replay(states, start, events, LONG_STEP)
    first, second = _half(events, True), _half(events, False)
    halves = replay(
        replay(states, start, first, LONG_STEP / 2).states,
        _halfway(start, events),
        second,
        LONG_STEP / 2,
    )
    assert np.any(first.kind == EventKind.WALL) and np.any(
        second.kind == EventKind.WALL
    )
    np.testing.assert_allclose(halves.states, whole.states, rtol=0, atol=REPLAY_ATOL)


def _power(grid, field):
    """Power of a field on the window, W."""
    return float(jnp.sum(field_intensity(field))) * (grid.x[1] - grid.x[0]) ** 2


def test_weak_march_is_beer_lambert(two_level):
    """(d) Negligible power: Beer-Lambert power and the Gaussian beam times exp(i k chi_V L / 2).

    Every medium half-step multiplies |E|^2 by exp(-k Im chi dz) with chi between its bin
    extremes and diffraction is unitary, so ln T lies within k dz sum_s max_bin |Im(chi_s -
    chi_V)| of -k Im chi_V L; the bins are within Z_SCORE errors plus _weak_bound (collisions
    off). The on-axis field gets the same bound on |chi_s - chi_V|, to first order.
    """
    kinetics = _kinetics(MARCH_RADIUS, cross_section=0.0)
    medium = _two_level_medium(two_level, kinetics, MARCH_DENSITY)
    grid = _grid(MARCH_HALF_WINDOW, MARCH_PIXELS, MARCH_RADIUS)
    sampling = Sampling(STEP, 0, MARCH_SAMPLES, MARCH_EDGES)
    entrance = gaussian_field(grid, MARCH_POWER, MARCH_WAIST)
    atoms = thermal_atoms(jax.random.key(SEED), WEAK_ATOMS, medium)
    slab = MARCH_LENGTH / MARCH_SLABS
    result = march(
        medium,
        sampling,
        grid,
        entrance,
        atoms,
        jax.random.key(SEED + 1),
        slab,
        MARCH_SLABS,
    )
    voigt = _voigt(medium, MARCH_DENSITY)
    peak = 2 * MARCH_POWER / (math.pi * MARCH_WAIST**2)
    bound = _weak_bound(kinetics, peak, MARCH_DENSITY)
    error = np.asarray(result.error)
    assert _within(result.chi, error, voigt, bound)
    budget_imag = WAVENUMBER * slab * np.sum(Z_SCORE * error.imag.max(axis=1) + bound)
    budget = WAVENUMBER / 2 * slab * np.sum(Z_SCORE * np.abs(error).max(axis=1) + bound)
    transmission = _power(grid, result.field) / MARCH_POWER
    assert (
        abs(math.log(transmission) + WAVENUMBER * voigt.imag * MARCH_LENGTH)
        <= budget_imag
    )
    rayleigh = WAVENUMBER * MARCH_WAIST**2 / 2
    beam = -1j * rayleigh / (MARCH_LENGTH - 1j * rayleigh)
    expected = beam * np.exp(1j * WAVENUMBER * voigt * MARCH_LENGTH / 2)
    centre = MARCH_PIXELS // 2
    ratio = complex(result.field[centre, centre] / entrance[centre, centre])
    assert abs(np.log(ratio / expected)) <= budget


def _saturable_march(two_level, n_slabs):
    """ln(E_out / E_in) of a uniform field marched through the cold saturable medium of (f)."""
    kinetics = _kinetics(SMALL_RADIUS, cross_section=0.0, speed=ORDER_SPEED)
    density = (
        ORDER_DEPTH
        * GAMMA
        * ORDER_LORENTZIAN
        / (WAVENUMBER * ORDER_LENGTH * _coupling(UNIT_DENSITY))
    )
    rates = Rates(density, SELF_BROADENING, 0.0, 0.0, WAVENUMBER * ORDER_SPEED)
    medium = reference_medium(two_level, "D2", ORDER_DETUNING * GAMMA, rates, kinetics)
    grid = _grid(SMALL_HALF_WINDOW, WINDOW_PIXELS, SMALL_RADIUS)
    rabi = math.sqrt(ORDER_SATURATION * ORDER_LORENTZIAN * D2_DECAY_RATE * GAMMA)
    amplitude = HBAR * rabi / D2_REDUCED_DIPOLE
    result = march(
        medium,
        Sampling(BEAM_STEP, ORDER_BURN_IN, ORDER_SAMPLES, WEAK_EDGES),
        grid,
        jnp.full(grid.window_shape(), amplitude, dtype=complex),
        thermal_atoms(jax.random.key(SEED), ORDER_ATOMS, medium),
        jax.random.key(SEED + 1),
        ORDER_LENGTH / n_slabs,
        n_slabs,
    )
    return complex(jnp.log(result.field[0, 0] / amplitude))


def test_march_is_second_order(two_level):
    """(f) Saturable absorber: u = W(u_0 exp(u_0 - alpha_0 L)), error / 4 when the slabs halve.

    chi = N d^2 / (eps0 hbar gamma) (i - delta) / (1 + delta^2 + s) gives dE/dz = -(alpha / 2)
    (1 + i delta) E with alpha = alpha_0 / (1 + u), so ln u + u = ln u_0 + u_0 - alpha_0 z and
    ln(E_out / E_in) = (1 + i delta) ln(u / u_0) / 2. BEAM_STEP >= 30 / SLOWEST_DECAY: one step
    under a new field leaves every atom steady, so the estimator has no memory of the last slab.
    """
    entry = ORDER_SATURATION
    leaving = float(np.real(lambertw(entry * math.exp(entry - ORDER_DEPTH))))
    expected = ORDER_FIELD_PER_LN_INTENSITY * math.log(leaving / entry)
    coarse = abs(_saturable_march(two_level, ORDER_SLABS) - expected)
    fine = abs(_saturable_march(two_level, ORDER_REFINEMENT * ORDER_SLABS) - expected)
    assert coarse <= ORDER_ATOL
    assert ORDER_RATIO_MIN <= coarse / fine <= ORDER_RATIO_MAX


class _RelaxStub:
    """Relax_slab stand-in for (g): a deterministic chi per bin, and a record of every call.

    chi = STUB_CHI I_s / (I_s + I_bin), I_bin the area mean of the intensity over the pixels
    of the bin; the returned atoms are the given ones with every state raised by one.
    """

    def __init__(self, grid):
        self.radius = np.hypot(grid.x[:, None], grid.y[None, :])
        self.calls = []

    def __call__(self, medium, sampling, grid, intensity, atoms, key) -> SlabResult:
        self.calls.append((np.asarray(intensity), atoms, key))
        n_bins = sampling.edges.size - 1
        bins = np.searchsorted(sampling.edges, self.radius, "right") - 1
        inside = bins < n_bins
        pixels = np.bincount(bins[inside], minlength=n_bins)
        total = np.bincount(
            bins[inside], weights=np.asarray(intensity)[inside], minlength=n_bins
        )
        chi = STUB_CHI * STUB_SATURATION / (STUB_SATURATION + total / pixels)
        raised = Atoms(atoms.ensemble, atoms.states + STUB_STATE_STEP)
        return SlabResult(jnp.asarray(chi), jnp.zeros(n_bins, dtype=complex), raised)


def _stub_march(two_level, monkeypatch, n_slabs):
    """March over MARCH_LENGTH with relax_slab replaced by a _RelaxStub: result and stub."""
    kinetics = _kinetics(MARCH_RADIUS, cross_section=0.0)
    grid = _grid(MARCH_HALF_WINDOW, MARCH_PIXELS, MARCH_RADIUS)
    stub = _RelaxStub(grid)
    monkeypatch.setattr(reference, "relax_slab", stub)
    atoms = Atoms(Ensemble(jnp.zeros((1, 3)), jnp.zeros((1, 3))), jnp.zeros((1, 1)))
    result = march(
        _two_level_medium(two_level, kinetics),
        Sampling(STEP, ORDER_BURN_IN, ORDER_SAMPLES, STUB_EDGES),
        grid,
        gaussian_field(grid, STUB_POWER, MARCH_WAIST),
        atoms,
        jax.random.key(SEED),
        MARCH_LENGTH / n_slabs,
        n_slabs,
    )
    return result, stub


def test_march_calls_and_hand_over(two_level, monkeypatch):
    # (g) n_slabs + 1 relaxations: the first under the entry field, keys split(key, n + 1) in
    # order, and each one starting from the atoms the previous one returned.
    n_slabs = STUB_SLABS[0]
    result, stub = _stub_march(two_level, monkeypatch, n_slabs)
    grid = _grid(MARCH_HALF_WINDOW, MARCH_PIXELS, MARCH_RADIUS)
    entry = field_intensity(gaussian_field(grid, STUB_POWER, MARCH_WAIST))
    keys = jax.random.split(jax.random.key(SEED), n_slabs + 1)
    assert len(stub.calls) == n_slabs + 1
    np.testing.assert_array_equal(stub.calls[0][0], entry)
    for index, (_, atoms, key) in enumerate(stub.calls):
        np.testing.assert_array_equal(
            jax.random.key_data(key), jax.random.key_data(keys[index])
        )
        np.testing.assert_array_equal(atoms.states, index * STUB_STATE_STEP)
    np.testing.assert_array_equal(result.atoms.states, (n_slabs + 1) * STUB_STATE_STEP)
    assert result.chi.shape == (n_slabs, STUB_EDGES.size - 1)


def test_march_with_profile_is_second_order(two_level, monkeypatch):
    # (g) A diffracting Gaussian beam through a saturable chi lens of its own intensity:
    # successive differences of the exit field shrink as dz^2.
    fields = [
        np.asarray(_stub_march(two_level, monkeypatch, n)[0].field) for n in STUB_SLABS
    ]
    ratio = np.linalg.norm(fields[0] - fields[1]) / np.linalg.norm(
        fields[1] - fields[2]
    )
    assert STUB_RATIO[0] <= ratio <= STUB_RATIO[1]


def _weak_error(two_level, n_atoms):
    """Standard errors of the weak-field slab of n_atoms atoms on NOISE_EDGES, Re and Im."""
    kinetics = _kinetics(SMALL_RADIUS)
    medium = _two_level_medium(two_level, kinetics)
    grid = _grid(SMALL_HALF_WINDOW, WINDOW_PIXELS, SMALL_RADIUS)
    sampling = Sampling(STEP, WEAK_BURN_IN, WEAK_SAMPLES, NOISE_EDGES)
    atoms = thermal_atoms(jax.random.key(SEED), n_atoms, medium)
    intensity = np.full(grid.window_shape(), WEAK_INTENSITY)
    error = np.asarray(_relax(medium, sampling, grid, intensity, atoms).error)
    return np.concatenate([error.real, error.imag])


def test_error_scales_as_inverse_sqrt_atoms(two_level):
    """(e) Four times the atoms halve the standard error: mean log ratio ln 2 within Z_SCORE sd."""
    ratio = _weak_error(two_level, SMALL_ATOMS) / _weak_error(two_level, WEAK_ATOMS)
    spread = ERROR_SPREAD / math.sqrt(ratio.size)
    assert abs(np.mean(np.log(ratio)) - math.log(ERROR_RATIO)) <= Z_SCORE * spread


def test_isotope_fraction_sets_the_reference_prefactor():
    """Tier 3 reads eta N_Rb absorbers, 2 eta N_Rb d^2 / (eps0 hbar); its collisions keep N_Rb."""
    basis = production_basis()
    rates = collision_rates(
        basis, "D2", TEMPERATURE, PRODUCTION_WAIST, isotope_fraction=NATURAL_FRACTION
    )
    detuning = core_detuning(basis, PRODUCTION_DETUNING)
    kinetics = _kinetics(PRODUCTION_RADIUS)
    medium = reference_medium(basis, "D2", detuning, rates, kinetics)
    total = float(number_density(TEMPERATURE))
    dipole = basis.reduced_dipole["D2"]
    want = 2 * NATURAL_FRACTION * total * dipole**2 / (VACUUM_PERMITTIVITY * HBAR)
    assert medium.chi_prefactor == pytest.approx(want, rel=PREFACTOR_RTOL)


def test_production_spin_stays_zero():
    """B = 0 and pi light: the mirror y -> -y keeps every atom's <S_z> zero (linear spin exchange exact)."""
    basis = production_basis()
    kinetics = _kinetics(PRODUCTION_RADIUS)
    medium = reference_medium(
        basis,
        "D2",
        core_detuning(basis, PRODUCTION_DETUNING),
        collision_rates(basis, "D2", TEMPERATURE, PRODUCTION_WAIST),
        kinetics,
    )
    grid = _grid(PRODUCTION_HALF_WINDOW, PRODUCTION_PIXELS, PRODUCTION_RADIUS)
    intensity = field_intensity(
        gaussian_field(grid, PRODUCTION_POWER, PRODUCTION_WAIST)
    )
    sampling = Sampling(STEP, 0, PRODUCTION_STEPS, WEAK_EDGES)
    atoms = thermal_atoms(jax.random.key(SEED), PRODUCTION_ATOMS, medium)
    states = np.asarray(_relax(medium, sampling, grid, intensity, atoms).atoms.states)
    size = basis.energy.size
    v, _ = hermitian_maps(size)
    rho = (states @ v[:, delta_m_sector(basis)].T).reshape(-1, size, size)
    _, _, spin_z = electron_spin_operators(basis)
    spin = np.einsum("aij,ji->a", rho, spin_z)
    pumped = np.max(np.abs(states - np.asarray(medium.sup.thermal)))
    assert pumped >= PUMPED_MIN
    assert np.max(np.abs(spin)) <= SPIN_ATOL


@pytest.mark.parametrize(
    ("step", "burn_in", "samples", "edges"),
    [
        (0.0, 0, 1, WEAK_EDGES),
        (STEP, -1, 1, WEAK_EDGES),
        (STEP, 0, 0, WEAK_EDGES),
        (STEP, 0, 1, np.array([0.0])),
        (STEP, 0, 1, np.array([1e-4, 1e-3])),
        (STEP, 0, 1, np.array([0.0, 1e-3, 1e-3])),
    ],
)
def test_sampling_rejects(step, burn_in, samples, edges):
    """Sampling raises on a non-positive step, negative burn-in, no samples or bad edges."""
    with pytest.raises(ValueError):
        Sampling(step, burn_in, samples, edges)


def test_relax_rejects_bad_input(two_level):
    """A window of the wrong shape or fewer atoms than ERROR_BATCHES raise ValueError."""
    medium = _two_level_medium(two_level, _kinetics(SMALL_RADIUS))
    grid = _grid(SMALL_HALF_WINDOW, WINDOW_PIXELS, SMALL_RADIUS)
    sampling = Sampling(STEP, 0, 1, WEAK_EDGES)
    atoms = thermal_atoms(jax.random.key(SEED), ERROR_BATCHES, medium)
    few = Atoms(
        Ensemble(atoms.ensemble.position[:-1], atoms.ensemble.velocity[:-1]),
        atoms.states[:-1],
    )
    good = np.full(grid.window_shape(), WEAK_INTENSITY)
    with pytest.raises(ValueError, match="window"):
        _relax(medium, sampling, grid, good[:-1], atoms)
    with pytest.raises(ValueError, match="atoms"):
        _relax(medium, sampling, grid, good, few)


def test_chi_on_grid_skips_empty_bins():
    """Empty bins are skipped; inside the first and beyond the last mean r^2 chi is clamped."""
    edges = np.array([0.0, 1e-3, 2e-3, 3e-3])
    sampling = Sampling(STEP, 0, 1, edges)
    axis = np.linspace(-4e-3, 4e-3, GRID_TEST_PIXELS, endpoint=False)
    grid = plane_grid(axis, axis, math.inf)
    inner, outer = 1 + 1j, 3 + 3j
    chi = np.asarray(chi_on_grid(np.array([np.nan, inner, outer]), sampling, grid))
    centre = GRID_TEST_PIXELS // 2
    assert chi[centre, centre] == inner
    assert chi[0, 0] == outer
    with pytest.raises(ValueError, match="no radial bin"):
        chi_on_grid(np.full(edges.size - 1, np.nan + 0j), sampling, grid)


def test_chi_on_grid_is_exact_for_r_squared():
    """The area means of a chi linear in r^2 go back to that chi between the bins' mean r^2."""
    edges = np.array([0.0, 1e-3, 1.5e-3, 3e-3])
    sampling = Sampling(STEP, 0, 1, edges)
    axis = np.linspace(-2e-3, 2e-3, GRID_TEST_PIXELS, endpoint=False)
    grid = plane_grid(axis, axis, math.inf)
    radius, weights = _area_nodes(edges)
    means = np.sum(
        weights * (PROFILE_AXIS + PROFILE_CURVATURE * radius**2), axis=1
    ) / np.sum(weights, axis=1)
    square = grid.x[:, None] ** 2 + grid.y[None, :] ** 2
    inside = (square >= sampling.mean_squares[0]) & (
        square <= sampling.mean_squares[-1]
    )
    chi = np.asarray(chi_on_grid(means, sampling, grid))
    assert np.count_nonzero(inside) > GRID_TEST_PIXELS
    np.testing.assert_allclose(
        chi[inside],
        (PROFILE_AXIS + PROFILE_CURVATURE * square)[inside],
        rtol=PROFILE_RTOL,
    )


@pytest.mark.parametrize("weights", [EVEN_WEIGHTS, SPARSE_WEIGHTS])
def test_error_bar_is_unbiased(weights):
    """(e) Mean squared error bar = variance of the bin mean, sigma^2 / W, also with empty batches."""
    rng = np.random.default_rng(SEED)
    counts = np.broadcast_to(np.array(weights)[:, None], (ERROR_BATCHES, DRAWS))
    spread = np.sqrt(counts)  # a batch sum of W_b unit samples has std sqrt(W_b)
    sums = spread * (
        rng.standard_normal(counts.shape)
        + 1j * IMAG_SPREAD * rng.standard_normal(counts.shape)
    )
    _, error = _estimate(_Tally(jnp.asarray(sums), jnp.asarray(counts)))
    expected = 1 / sum(weights)
    assert np.mean(np.asarray(error.real) ** 2) == pytest.approx(
        expected, rel=VARIANCE_RTOL
    )
    assert np.mean(np.asarray(error.imag) ** 2) == pytest.approx(
        IMAG_SPREAD**2 * expected, rel=VARIANCE_RTOL
    )


def test_one_batch_has_no_error_bar():
    """A bin whose samples all sit in one batch gets its chi and a NaN error, not zero."""
    counts = np.zeros((ERROR_BATCHES, 1))
    counts[0] = 5.0
    chi, error = _estimate(_Tally(jnp.asarray(counts * (1 + 2j)), jnp.asarray(counts)))
    assert complex(chi[0]) == 1 + 2j
    assert np.isnan(error.real[0]) and np.isnan(error.imag[0])
