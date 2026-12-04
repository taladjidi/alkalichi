"""Tier 3 with several beams: limits in physical variables of the two-beam reference model.

Long steps against the steady state with transit; each beam alone against the one-beam reference;
uniform beams against the per-atom two-drive steady state at Delta_l - k_l v_z, on the V system
and on the owner's crossed sector with both beams saturating; weak beams against the one-beam chi
and the one-beam march of each line; and the pieces of a segment against the optical-pumping
closed form of an atom crossing a narrow beam, and against their own second-order convergence.
"""

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi.basis import Basis, Level, build_basis
from alkalichi.constants import RB87, SPIN_EXCHANGE_CROSS_SECTION, transition_frequency
from alkalichi.liouvillian import build_superoperators
from alkalichi.propagation import gaussian_field
from alkalichi.pumping import TWO_BEAM_POLARISATION
from alkalichi.reference import (
    NO_PIECES,
    ReferenceMedium,
    Sampling,
    march,
    reference_beam,
    reference_medium,
    relax_slab,
    replay_step,
    thermal_atoms,
)
from alkalichi.steady import Drive, assemble_drives, steady_state
from alkalichi.susceptibility import (
    Rates,
    collision_rates,
    core_detuning,
    rabi_frequency,
)
from alkalichi.trajectory import advance_drives, readout, thermal_states
from alkalichi.transport import (
    Ensemble,
    advance as advance_ensemble,
    thermal_ensemble,
)
from conftest import D2_DECAY_RATE, D2_REDUCED_DIPOLE
from test_reference import (
    BEAM_STEP,
    DENSITY,
    MARCH_DENSITY,
    MARCH_EDGES,
    MARCH_HALF_WINDOW,
    MARCH_LENGTH,
    MARCH_PIXELS,
    MARCH_RADIUS,
    MARCH_WAIST,
    PER_ATOM_RTOL,
    SEED,
    SELF_BROADENING,
    SMALL_HALF_WINDOW,
    SMALL_RADIUS,
    STEP,
    TEMPERATURE,
    TRANSIENT_DECAYS,
    WEAK_ATOMS,
    WEAK_BURN_IN,
    WEAK_EDGES,
    WINDOW_PIXELS,
    _grid,
    _kinetics,
)
from test_two_beam import (
    DEFECT_DETUNING,
    DEFECT_POWER,
    DEFECT_WAIST,
    FLUID_DETUNING,
    FLUID_POWER,
    FLUID_WAIST,
    GAMMA_SELF_RATIO,
    _intensity,
    _v_basis,
)

LINES = (
    "D2",
    "D1",
)  # beam order: fluid first, as alkalichi.pumping.TWO_BEAM_POLARISATION
# (a) advance_drives over a long step against steady_state with transit.
STEADY_TRANSIT = 0.1  # Gamma_t / Gamma_D1
STEADY_TRANSITS = 30.0  # step length in 1 / Gamma_t: transient exp(-30) = 9e-14
STEADY_RABI = {
    "D2": (0.3, 1.0, 3.0),
    "D1": (2.0, 0.5, 1.0),
}  # Omega_l / Gamma_l, per atom
STEADY_DETUNING = {"D2": (-1.0, 0.5, 2.0), "D1": (0.0, -2.0, 1.0)}  # Delta_l / Gamma_l
STEADY_RTOL = 1e-11  # relative; transient plus Pade round-off, measured 1.1e-13
# (b) each beam alone, production crossed basis (512 unknowns) against the one-beam one (106).
ALONE_ATOMS = 16
ALONE_TOLERANCE = 0.5  # Sampling.field_tolerance: both media cut their segments alike
ALONE_RTOL = 1e-9  # relative; rotation of the quantisation axis, measured 1.0e-11 (D2) and 6.2e-12 (D1)
# (c) uniform beams on the V system: settled atoms at their two Doppler classes.
UNIFORM_INTENSITY = {"D2": 30.0, "D1": 10.0}  # W/m^2; Omega_l ~ Gamma_l on both lines
UNIFORM_DETUNING = {"D2": -1.0, "D1": 0.5}  # Delta_l / (k_l u)
# (g) owner basis, both beams lit: atoms on the axis without events against steady_state.
OWNER_INTENSITY = {
    "D2": 3000.0,
    "D1": 1000.0,
}  # W/m^2; Omega_l / Gamma_l = 13 (D2), 5.8 (D1)
OWNER_ATOMS = 16
OWNER_SPEEDS = 2.0  # v_z spans +-OWNER_SPEEDS u
OWNER_STEP = 1e-3  # s; the slowest decay over the classes, 5.9e4 /s with R_SE, gives 30 / it = 0.51 ms
OWNER_RTOL = 5e-8  # relative; Pade squarings lose ||L|| step eps = 1.1e-8, measured 4.9e-9; the default sector is 0.26 off
# (d), (f) weak beams of distinct intensities against the one-beam chi and march of each line.
CROSS_INTENSITY = {
    "D2": 2e-4,
    "D1": 1e-4,
}  # W/m^2, uniform in (d), peak in (f); saturation s_l = Omega_l^2 / (Gamma_l gamma_l) = 1.6e-5 (D2), 4.5e-6 (D1)
CROSS_ATOMS = 1024  # the two estimates share their noise: few atoms suffice
CROSS_SAMPLES = 4  # steps
CROSS_SLABS = 2  # slabs of the (f) march over MARCH_LENGTH
WEAK_CROSS_RTOL = 1e-5  # relative; the other beam empties the ground state by at most s / 2 = 8e-6 (from D2)
# Slowest decay of the driven V system without transit or spin exchange: the D1 coherence,
# Gamma_D1 / 2; 30 of it is 1.6 us < BEAM_STEP.
V_SLOWEST_DECAY_FRACTION = 0.5
# (e) an atom crossing a narrow beam (open Lambda, no collisions): optical pumping closed form.
CROSSING_WAISTS = (
    80e-6,
    20e-6,
)  # m; the owner's defect (60-100 um), and one whose curvature length w / 2 = 10 um is below the probe spacing CROSSING_LENGTH / 31 = 19 um
CROSSING_PEAK = 0.1  # W/m^2; saturation s_0 = 6.9e-4 on axis
CROSSING_SPEED = 100.0  # m/s
CROSSING_LENGTH = (
    600e-6  # m; one segment, +-3.75 waists of the 80 um beam (exp(-28) at the ends)
)
CROSSING_OFFSETS = (0.0, 0.25, 0.5, 1.0)  # y / waist of the four atoms, on pixel rows
CROSSING_HALF_WINDOW = 0.4e-3  # m
CROSSING_PIXELS_PER_WAIST = (
    16  # bilinear along the path only: the offsets sit on pixel rows
)
CROSSING_RADIUS = 1e-3  # m
CROSSING_LINES = (
    "D1",
    "D2",
)  # the wide beam first: pieces from the first beam alone would miss the narrow one
WIDE_WAIST = 2.3e-3  # m; the fluid's, on the spectator D1 line
WIDE_PEAK = 1.0  # W/m^2; lit, but it drives no populated level
CROSSING_FINE = (
    1 / 64
)  # Sampling.field_tolerance of the converged crossing, against the closed form
CROSSING_TOLERANCE = (
    1 / 16
)  # Sampling.field_tolerance whose distance to the converged crossing is checked
CROSSING_PIECES_SHARE = 0.25  # of s_0: largest distance at CROSSING_TOLERANCE; measured 0.18 (80 um), 0.08 (20 um), and 0.73, 0.38 at twice the tolerance
CROSSING_ORDER = 3.0  # least error ratio between twice the tolerance and it; second order gives 4, measured 4.1 (80 um), 4.8 (20 um)
POPULATIONS = (
    3 / 8,
    5 / 8,
)  # thermal F=1, F=2 of the open Lambda (conftest.open_lambda)
DARK_BRANCHING = 0.5  # fraction of the decays from D2 F=2 into the dark F=1


def _steady_readouts(sup, drives, transit):
    """Readout of every drive's line in the steady state of one atom with transit."""
    liouvillian = assemble_drives(sup, drives, transit, 0.0)
    x = steady_state(liouvillian, transit * sup.thermal, sup.trace_row)
    return jnp.stack([x @ sup.readout[drive.line] for drive in drives])


def test_long_step_reaches_the_two_drive_steady_state():
    """(a) With transit, a step of STEADY_TRANSITS / Gamma_t lands on steady_state of both drives."""
    basis = _v_basis()
    sup = build_superoperators(basis)
    transit = STEADY_TRANSIT * basis.decay_rate["D1"]
    drives = tuple(
        Drive(
            line,
            jnp.array(STEADY_DETUNING[line]) * basis.decay_rate[line],
            jnp.array(STEADY_RABI[line]) * basis.decay_rate[line],
            GAMMA_SELF_RATIO * basis.decay_rate[line],
        )
        for line in LINES
    )
    count = len(STEADY_RABI["D2"])
    states = advance_drives(
        thermal_states(sup, count),
        drives,
        STEADY_TRANSITS / transit,
        sup=sup,
        transit=transit,
        ground_relaxation=0.0,
    )
    got = jnp.stack([readout(states, sup, line) for line in LINES], axis=1)
    want = jax.vmap(
        lambda d2, r2, d1, r1: _steady_readouts(
            sup,
            (
                Drive("D2", d2, r2, drives[0].self_broadening),
                Drive("D1", d1, r1, drives[1].self_broadening),
            ),
            transit,
        )
    )(drives[0].detuning, drives[0].rabi, drives[1].detuning, drives[1].rabi)
    np.testing.assert_allclose(got, want, rtol=STEADY_RTOL)


@pytest.mark.parametrize("alone", LINES)
def test_each_beam_alone_is_the_one_beam_reference(alone):
    """(b) Owner beams, the other one dark: the crossed two-beam medium is the one-beam medium.

    Same atoms, events and maps; the crossed sector stores the beam along another atom axis,
    the one-beam sector along z, and the readout of the lit line does not see the rotation.
    """
    basis = build_basis("Rb87", LINES[::-1], "zeeman")
    kinetics = _kinetics(SMALL_RADIUS)
    grid = _grid(SMALL_HALF_WINDOW, WINDOW_PIXELS, SMALL_RADIUS)
    radius2 = grid.x[:, None] ** 2 + grid.y[None, :] ** 2
    beams = {
        "D2": (FLUID_DETUNING, "F2_F3p", FLUID_POWER, FLUID_WAIST),
        "D1": (DEFECT_DETUNING, "D1_F2_F2p", DEFECT_POWER, DEFECT_WAIST),
    }
    detunings = {
        line: core_detuning(basis, hz, reference)
        for line, (hz, reference, _, _) in beams.items()
    }
    maps = {
        line: _intensity(power, waist) * np.exp(-2 * radius2 / waist**2)
        for line, (_, _, power, waist) in beams.items()
    }
    rates = {
        line: collision_rates(basis, line, TEMPERATURE, beams[line][3])
        for line in LINES
    }
    two = ReferenceMedium(
        build_superoperators(basis, polarisation=TWO_BEAM_POLARISATION),
        tuple(
            reference_beam(basis, line, detunings[line], rates[line]) for line in LINES
        ),
        kinetics,
    )
    lit = build_basis("Rb87", (alone,), "zeeman")
    one = reference_medium(
        lit,
        alone,
        detunings[alone],
        collision_rates(lit, alone, TEMPERATURE, beams[alone][3]),
        kinetics,
    )
    start = thermal_ensemble(jax.random.key(SEED), ALONE_ATOMS, kinetics)
    _, events = advance_ensemble(start, jax.random.key(SEED + 1), STEP, kinetics)
    stacked = np.stack([maps[line] * (line == alone) for line in LINES])
    both = replay_step(
        thermal_states(two.sup, ALONE_ATOMS),
        start,
        events,
        STEP,
        intensity=stacked,
        grid=grid,
        medium=two,
        field_tolerance=ALONE_TOLERANCE,
    )
    single = replay_step(
        thermal_states(one.sup, ALONE_ATOMS),
        start,
        events,
        STEP,
        intensity=maps[alone],
        grid=grid,
        medium=one,
        field_tolerance=ALONE_TOLERANCE,
    )
    np.testing.assert_allclose(
        readout(both.states, two.sup, alone),
        readout(single.states, one.sup, alone),
        rtol=ALONE_RTOL,
    )


def _v_medium(kinetics, detunings):
    """Two-beam medium of the V system, Delta_l = detuning[l] k_l u, transit and R_SE off."""
    basis = _v_basis()
    beams = []
    for line in LINES:
        doppler_width = 2 * math.pi / basis.wavelength[line] * kinetics.speed
        rates = Rates(
            DENSITY,
            GAMMA_SELF_RATIO * basis.decay_rate[line],
            0.0,
            0.0,
            doppler_width,
        )
        detuning = detunings[line] * doppler_width
        beams.append(reference_beam(basis, line, detuning, rates))
    return ReferenceMedium(build_superoperators(basis), tuple(beams), kinetics)


def test_uniform_beams_follow_both_doppler_classes():
    """(c) Uniform beams: an atom whose last segment is long has the steady state of its class.

    Its two drives sit at Delta_l - k_l v_z with the Rabi frequencies of the two maps'
    intensities, computed here from UNIFORM_INTENSITY.
    """
    kinetics = _kinetics(SMALL_RADIUS, cross_section=SPIN_EXCHANGE_CROSS_SECTION)
    medium = _v_medium(kinetics, UNIFORM_DETUNING)
    grid = _grid(SMALL_HALF_WINDOW, WINDOW_PIXELS, SMALL_RADIUS)
    start = thermal_ensemble(jax.random.key(SEED), WEAK_ATOMS, kinetics)
    end, events = advance_ensemble(start, jax.random.key(SEED + 1), BEAM_STEP, kinetics)
    intensity = np.stack(
        [np.full(grid.window_shape(), UNIFORM_INTENSITY[line]) for line in LINES]
    )
    replayed = replay_step(
        thermal_states(medium.sup, WEAK_ATOMS),
        start,
        events,
        BEAM_STEP,
        intensity=intensity,
        grid=grid,
        medium=medium,
    )
    slowest = V_SLOWEST_DECAY_FRACTION * min(
        _v_basis().decay_rate[line] for line in LINES
    )
    last_event = np.max(np.where(np.isfinite(events.time), events.time, 0.0), axis=1)
    settled = BEAM_STEP - last_event >= TRANSIENT_DECAYS / slowest
    axial = jnp.asarray(end.velocity[:, 2])[settled]
    basis = _v_basis()
    rabi = [
        rabi_frequency(UNIFORM_INTENSITY[line], basis.reduced_dipole[line])
        for line in LINES
    ]
    want = jax.vmap(
        lambda v: _steady_readouts(
            medium.sup,
            tuple(
                Drive(
                    beam.line,
                    beam.detuning - beam.wavenumber * v,
                    r,
                    beam.rates.self_broadening,
                )
                for beam, r in zip(medium.beams, rabi, strict=True)
            ),
            0.0,
        )
    )(axial)
    got = jnp.stack(
        [readout(replayed.states[settled], medium.sup, line) for line in LINES], axis=1
    )
    assert np.count_nonzero(settled) > WEAK_ATOMS // 2
    np.testing.assert_allclose(got, want, rtol=PER_ATOM_RTOL)


def test_owner_beams_both_lit_reach_the_crossed_steady_state():
    """(g) Owner basis, crossed polarisations, both beams lit and saturating, uniform maps.

    Atoms on the axis with v = (0, 0, v_z) and no collisions keep one segment over the step, and
    land on the steady state of their two drives at Delta_l - k_l v_z with R_SE, built here from
    the crossed sector. Weak beams cannot test the polarisation: the thermal state is isotropic,
    so the weak-field chi is the same in any sector; these beams cross-pump the ground state.
    """
    basis = build_basis("Rb87", LINES[::-1], "zeeman")
    sup = build_superoperators(basis, polarisation=TWO_BEAM_POLARISATION)
    kinetics = _kinetics(SMALL_RADIUS, cross_section=0.0)
    repump = transition_frequency(RB87, "D1", 1, 2) - transition_frequency(
        RB87, "D1", 2, 2
    )
    detunings = {
        "D2": core_detuning(basis, 0.0, "F2_F3p"),
        "D1": core_detuning(basis, repump, "D1_F2_F2p"),
    }
    waists = {"D2": FLUID_WAIST, "D1": DEFECT_WAIST}
    rates = {
        line: collision_rates(basis, line, TEMPERATURE, waists[line])._replace(
            transit=0.0
        )
        for line in LINES
    }
    medium = ReferenceMedium(
        sup,
        tuple(
            reference_beam(basis, line, detunings[line], rates[line]) for line in LINES
        ),
        kinetics,
    )
    axial = np.linspace(-OWNER_SPEEDS, OWNER_SPEEDS, OWNER_ATOMS) * kinetics.speed
    start = Ensemble(
        jnp.zeros((OWNER_ATOMS, 3)).at[:, 2].set(kinetics.length / 2),
        jnp.zeros((OWNER_ATOMS, 3)).at[:, 2].set(axial),
    )
    _, events = advance_ensemble(start, jax.random.key(SEED), OWNER_STEP, kinetics)
    grid = _grid(SMALL_HALF_WINDOW, WINDOW_PIXELS, SMALL_RADIUS)
    intensity = np.stack(
        [np.full(grid.window_shape(), OWNER_INTENSITY[line]) for line in LINES]
    )
    replayed = replay_step(
        thermal_states(medium.sup, OWNER_ATOMS),
        start,
        events,
        OWNER_STEP,
        intensity=intensity,
        grid=grid,
        medium=medium,
    )
    ground_relaxation = rates["D2"].ground_relaxation
    want = []
    for v in axial:
        drives = tuple(
            Drive(
                line,
                detunings[line] - 2 * math.pi / basis.wavelength[line] * v,
                rabi_frequency(OWNER_INTENSITY[line], basis.reduced_dipole[line]),
                rates[line].self_broadening,
            )
            for line in LINES
        )
        x = steady_state(
            assemble_drives(sup, drives, 0.0, ground_relaxation),
            jnp.zeros_like(sup.trace_row),
            sup.trace_row,
        )
        want.append([x @ sup.readout[line] for line in LINES])
    got = jnp.stack(
        [readout(replayed.states, medium.sup, line) for line in LINES], axis=1
    )
    assert not np.any(np.isfinite(events.time))
    np.testing.assert_allclose(got, np.array(want), rtol=OWNER_RTOL)


def test_weak_beams_each_give_their_one_beam_chi():
    """(d) Weak beams, walls and collisions on: each beam's chi is the one-beam chi of its line.

    Same atoms, events and key: the estimates share their noise, and only the other beam's
    saturation, which empties the ground state by s / 2, separates them.
    """
    kinetics = _kinetics(SMALL_RADIUS)
    medium = _v_medium(kinetics, UNIFORM_DETUNING)
    grid = _grid(SMALL_HALF_WINDOW, WINDOW_PIXELS, SMALL_RADIUS)
    sampling = Sampling(STEP, WEAK_BURN_IN, CROSS_SAMPLES, WEAK_EDGES)
    weak = {line: np.full(grid.window_shape(), CROSS_INTENSITY[line]) for line in LINES}
    both = relax_slab(
        medium,
        sampling,
        grid,
        np.stack([weak[line] for line in LINES]),
        thermal_atoms(jax.random.key(SEED), CROSS_ATOMS, medium),
        jax.random.key(SEED + 1),
    )
    assert both.chi.shape == both.error.shape == (len(LINES), WEAK_EDGES.size - 1)
    for chi, beam in zip(both.chi, medium.beams, strict=True):
        one = ReferenceMedium(medium.sup, (beam,), kinetics)
        alone = relax_slab(
            one,
            sampling,
            grid,
            weak[beam.line],
            thermal_atoms(jax.random.key(SEED), CROSS_ATOMS, one),
            jax.random.key(SEED + 1),
        )
        np.testing.assert_allclose(chi, alone.chi, rtol=WEAK_CROSS_RTOL)


def _spectator(open_lambda: Basis) -> Basis:
    """open_lambda plus a D1 level (index 3) that no light couples: a line for the wide beam."""
    real = build_basis("Rb87", ("D1",), "hyperfine")
    size = len(open_lambda.labels) + 1
    pad = ((0, 1), (0, 1))
    jump = np.zeros((size, size))
    jump[1, 3] = 1.0  # never used: level 3 stays empty
    return dataclasses.replace(
        open_lambda,
        lines=("D2", "D1"),
        labels=(*open_lambda.labels, Level("D1", 2, None)),
        excited={**open_lambda.excited, "D1": np.array([3])},
        energy=np.zeros(size),
        pi_dipole={
            "D2": np.pad(open_lambda.pi_dipole["D2"], pad),
            "D1": np.zeros((size, size)),
        },
        decay={
            "D2": tuple(np.pad(lowering, pad) for lowering in open_lambda.decay["D2"]),
            "D1": (jump,),
        },
        rho_thermal=np.append(open_lambda.rho_thermal, 0.0),
        decay_rate={**open_lambda.decay_rate, "D1": real.decay_rate["D1"]},
        reduced_dipole={**open_lambda.reduced_dipole, "D1": real.reduced_dipole["D1"]},
        wavelength={**open_lambda.wavelength, "D1": real.wavelength["D1"]},
    )


def _crossing(basis: Basis, waist, tolerance):
    """F=1 population of four atoms after crossing the narrow D2 beam at CROSSING_OFFSETS."""
    kinetics = _kinetics(CROSSING_RADIUS, cross_section=0.0)
    rates = Rates(DENSITY, SELF_BROADENING, 0.0, 0.0, 1.0)
    medium = ReferenceMedium(
        build_superoperators(basis),
        tuple(reference_beam(basis, line, 0.0, rates) for line in CROSSING_LINES),
        kinetics,
    )
    pixels = round(2 * CROSSING_HALF_WINDOW * CROSSING_PIXELS_PER_WAIST / waist)
    grid = _grid(CROSSING_HALF_WINDOW, pixels, CROSSING_RADIUS)
    radius2 = grid.x[:, None] ** 2 + grid.y[None, :] ** 2
    intensity = np.stack(
        [
            WIDE_PEAK * np.exp(-2 * radius2 / WIDE_WAIST**2),
            CROSSING_PEAK * np.exp(-2 * radius2 / waist**2),
        ]
    )
    offsets = np.array(CROSSING_OFFSETS) * waist
    n = offsets.size
    zeros = np.zeros(n)
    position = np.stack([np.full(n, -CROSSING_LENGTH / 2), offsets, zeros], axis=1)
    velocity = np.stack([np.full(n, CROSSING_SPEED), zeros, zeros], axis=1)
    start = Ensemble(jnp.asarray(position), jnp.asarray(velocity))
    duration = CROSSING_LENGTH / CROSSING_SPEED
    _, events = advance_ensemble(start, jax.random.key(SEED), duration, kinetics)
    replayed = replay_step(
        thermal_states(medium.sup, n),
        start,
        events,
        duration,
        intensity=intensity,
        grid=grid,
        medium=medium,
        field_tolerance=tolerance,
    )
    return np.asarray(replayed.states[:, 0])


@pytest.mark.parametrize("waist", CROSSING_WAISTS)
def test_pieces_reach_the_optical_pumping_closed_form(open_lambda, waist):
    """(e) An atom crossing a narrow beam in one segment is pumped as the rate equation says.

    Weak resonant light excites F=2 at R = Omega^2 / (2 gamma), half the decays land in F=1, so
    P_1 = 3/8 + 5/8 (1 - exp(-A)), A = Omega_0^2 / (4 gamma) exp(-2 y^2 / w^2) w sqrt(pi / 2) / v.
    Saturation lowers R by 1 / (1 + s) >= 1 - s_0, which moves P_1 by at most s_0 of its swing:
    the converged crossing (CROSSING_FINE) is within s_0 of it, measured 0.54 s_0 (80 um) and
    0.81 s_0 (20 um). The pieces converge at second order: at CROSSING_TOLERANCE the crossing is
    within CROSSING_PIECES_SHARE s_0 of the converged one, and the distance grows by
    CROSSING_ORDER or more at twice the tolerance, so half the pieces fail. A wide beam, on a
    line no populated level couples to, is lit first: the narrowest beam must set the pieces.
    """
    basis = _spectator(open_lambda)
    gamma = D2_DECAY_RATE / 2 + SELF_BROADENING / 2
    rabi = float(rabi_frequency(CROSSING_PEAK, D2_REDUCED_DIPOLE))
    offsets = np.array(CROSSING_OFFSETS) * waist
    area = (
        DARK_BRANCHING
        * rabi**2
        / (2 * gamma)
        * np.exp(-2 * offsets**2 / waist**2)
        * waist
        * math.sqrt(math.pi / 2)
        / CROSSING_SPEED
    )
    swing = POPULATIONS[1] * (1 - np.exp(-area))
    saturation = rabi**2 / (D2_DECAY_RATE * gamma)
    fine = _crossing(basis, waist, CROSSING_FINE)
    pieced = np.max(np.abs(_crossing(basis, waist, CROSSING_TOLERANCE) - fine) / swing)
    coarse = np.max(
        np.abs(_crossing(basis, waist, 2 * CROSSING_TOLERANCE) - fine) / swing
    )
    assert np.max(np.abs((fine - POPULATIONS[0]) / swing - 1)) <= saturation
    assert pieced <= CROSSING_PIECES_SHARE * saturation
    assert coarse >= CROSSING_ORDER * pieced


def test_march_carries_each_beam_with_its_own_chi():
    """(f) Weak beams through a thin vapour: the two-beam march is each line's one-beam march.

    Same atoms and keys, so chi and the exit field of each beam differ only by the other
    beam's saturation; each beam is diffracted at its own wavelength with its own chi.
    """
    basis = _v_basis()
    kinetics = _kinetics(MARCH_RADIUS, cross_section=0.0)
    beams = []
    for line in LINES:
        doppler_width = 2 * math.pi / basis.wavelength[line] * kinetics.speed
        rates = Rates(
            MARCH_DENSITY,
            GAMMA_SELF_RATIO * basis.decay_rate[line],
            0.0,
            0.0,
            doppler_width,
        )
        detuning = UNIFORM_DETUNING[line] * doppler_width
        beams.append(reference_beam(basis, line, detuning, rates))
    medium = ReferenceMedium(build_superoperators(basis), tuple(beams), kinetics)
    grid = _grid(MARCH_HALF_WINDOW, MARCH_PIXELS, MARCH_RADIUS)
    # uncut, as the one-beam marches: pieces would follow the other beam's chi
    sampling = Sampling(STEP, 0, CROSS_SAMPLES, MARCH_EDGES, NO_PIECES)
    entrance = {
        line: np.asarray(
            gaussian_field(
                grid, CROSS_INTENSITY[line] * math.pi * MARCH_WAIST**2 / 2, MARCH_WAIST
            )
        )
        for line in LINES
    }
    slab = MARCH_LENGTH / CROSS_SLABS
    both = march(
        medium,
        sampling,
        grid,
        np.stack([entrance[line] for line in LINES]),
        thermal_atoms(jax.random.key(SEED), CROSS_ATOMS, medium),
        jax.random.key(SEED + 1),
        slab,
        CROSS_SLABS,
    )
    assert both.field.shape == (len(LINES), *grid.window_shape())
    assert both.chi.shape == (CROSS_SLABS, len(LINES), MARCH_EDGES.size - 1)
    for index, beam in enumerate(medium.beams):
        one = ReferenceMedium(medium.sup, (beam,), kinetics)
        alone = march(
            one,
            sampling,
            grid,
            entrance[beam.line],
            thermal_atoms(jax.random.key(SEED), CROSS_ATOMS, one),
            jax.random.key(SEED + 1),
            slab,
            CROSS_SLABS,
        )
        np.testing.assert_allclose(both.chi[:, index], alone.chi, rtol=WEAK_CROSS_RTOL)
        np.testing.assert_allclose(
            both.field[index],
            alone.field,
            atol=WEAK_CROSS_RTOL * np.max(np.abs(alone.field)),
        )
