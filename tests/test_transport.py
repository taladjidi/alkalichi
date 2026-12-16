"""V1 and V2 of notes/design/reference_model.md:148-149: DSMC kinematics without light.

Statistical checks use fixed seeds; each tolerance is N_SIGMA standard errors of its
sample (moments, counts, means) or a Kolmogorov-Smirnov p-value above the two-sided
N_SIGMA normal tail.
"""

import dataclasses
import math
from typing import NamedTuple

import jax
import numpy as np
import pytest
from alkalichi.constants import CELL_RADIUS, RB87, SPIN_EXCHANGE_CROSS_SECTION
from alkalichi.rates import number_density, spin_exchange_rate
from alkalichi.transport import (
    AXIAL,
    COMPONENT_SPREAD,
    TRANSVERSE_AXES,
    CollisionModel,
    Ensemble,
    EventKind,
    Events,
    Kinetics,
    advance,
    collide,
    default_kinetics,
    fly,
    hard_sphere_scatter,
    thermal_ensemble,
    wall_emission,
    wall_time,
)
from conftest import OWNER_TEMPERATURE as TEMPERATURE
from scipy import integrate, special, stats

SLAB_LENGTH = 1e-3  # m; any period works, z does not enter the kinematics
N_SIGMA = 5.0  # standard errors allowed on every statistic
P_MIN = math.erfc(N_SIGMA / math.sqrt(2.0))  # two-sided tail beyond N_SIGMA, 5.7e-7
N_ATOMS = 10_000  # test atoms per run
COLLISION_STEP = 5e-6  # s; ~0.5 collisions per atom-step at 150 C
COLLISION_STEPS = 100  # 0.5 ms: ~47 collisions per atom, ~R^2 / D (D = l vbar / 3)
WALL_STEP = 1e-5  # s; ~0.13 wall hits per atom-step
WALL_STEPS = 300  # 3 ms: ~34 wall hits per atom (mean dwell 2R / vbar = 79 us)
FIRST_HIT_BEFORE = 1e-3  # s; start of the first full flights (2e-3 of atoms miss it)
RUN_CAPACITY = 16  # event slots; <= 8 events per atom-step in 1e6 at 5 us (measured)
SEEDS = {"collision": 1, "wall": 2}  # PRNG seeds of the two runs
MEAN_CHORD = 2.0  # mean chord 4V/S of the infinite cylinder, in units of R (Cauchy)
SURVIVAL_SCALE = 2.0  # dwell time scaled as tau = t u / (2R)
HALF = 0.5  # a = 1 / (2 tau^2) in the dwell survival
UNIT_SPEED = 300.0  # m/s; speed of the hand-built cases
OFF_AXIS = 0.6  # transverse offset of a hand-built atom, in units of R
ROUNDING = 1e-12  # relative; float64 rounding of radii and energies
CAPACITY_SMALL = 1  # event slots, overflowed on purpose
OVERFLOW_STEP = 2e-5  # s; ~2 events per atom at sigma_vc = sigma_SE, at most RUN_CAPACITY (asserted)
TINY_NEGATIVE_Z = -1e-20  # m; below half an ulp of SLAB_LENGTH (1.1e-19 / 2)


class Log(NamedTuple):
    """Every event of a run, flattened: one entry per event."""

    atom: np.ndarray
    time: np.ndarray
    kind: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


class Run(NamedTuple):
    """A run: its parameters, final ensemble and event log."""

    kinetics: Kinetics
    duration: float
    ensemble: Ensemble
    log: Log


def _kinetics(cross_section: float) -> Kinetics:
    """Kinetics at the owner temperature with the given sigma_vc."""
    return dataclasses.replace(
        default_kinetics(TEMPERATURE, SLAB_LENGTH), cross_section=cross_section
    )


def _flatten(events: Events, offset: float) -> Log:
    """The used slots of one step's Events, with times from the start of the run."""
    events = jax.tree.map(np.asarray, events)
    used = events.kind != EventKind.NONE
    return Log(
        np.nonzero(used)[0],
        events.time[used] + offset,
        events.kind[used],
        events.position[used],
        events.velocity[used],
    )


def _run(kinetics: Kinetics, step: float, n_steps: int, seed: int) -> Run:
    """Advance a thermal ensemble n_steps times, logging every event."""
    key = jax.random.key(seed)
    ensemble = thermal_ensemble(jax.random.fold_in(key, 0), N_ATOMS, kinetics)
    logs = []
    for index in range(n_steps):
        ensemble, events = advance(
            ensemble, jax.random.fold_in(key, index + 1), step, kinetics, RUN_CAPACITY
        )
        logs.append(_flatten(events, index * step))
    log = Log(*(np.concatenate(field) for field in zip(*logs, strict=True)))
    return Run(kinetics, step * n_steps, jax.tree.map(np.asarray, ensemble), log)


@pytest.fixture(scope="module", params=list(CollisionModel))
def collision_run(request) -> Run:
    """Walls and collisions at sigma_vc = sigma_SE (COLLISION_STEP is sized for it), one run per model."""
    kinetics = dataclasses.replace(
        _kinetics(SPIN_EXCHANGE_CROSS_SECTION), model=request.param
    )
    return _run(kinetics, COLLISION_STEP, COLLISION_STEPS, SEEDS["collision"])


@pytest.fixture(scope="module")
def wall_run() -> Run:
    """Walls only (sigma_vc = 0)."""
    return _run(_kinetics(0.0), WALL_STEP, WALL_STEPS, SEEDS["wall"])


def _counts(log: Log, kind: EventKind) -> np.ndarray:
    """Number of events of one kind per atom over the run."""
    return np.bincount(log.atom[log.kind == kind], minlength=N_ATOMS)


def _count_check(counts: np.ndarray, expected: float) -> None:
    """Total count within N_SIGMA standard errors (from the per-atom spread) of expected."""
    total = counts.sum()
    error = math.sqrt(counts.size) * counts.std(ddof=1)
    assert abs(total - expected) <= N_SIGMA * error, (total, expected, error)


def _mean_speed(kinetics: Kinetics) -> float:
    """Maxwell-Boltzmann mean speed 2 u / sqrt(pi), m/s."""
    return 2.0 * kinetics.speed / math.sqrt(math.pi)


def _check_thermal(kinetics: Kinetics, ensemble: Ensemble) -> None:
    """Each velocity component N(0, u^2/2), speeds Maxwell, density uniform in the cell."""
    spread = kinetics.speed / math.sqrt(2.0)
    velocity = np.asarray(ensemble.velocity)
    mean_error = spread / math.sqrt(N_ATOMS)
    variance_error = spread**2 * math.sqrt(2.0 / (N_ATOMS - 1))
    np.testing.assert_array_less(np.abs(velocity.mean(axis=0)), N_SIGMA * mean_error)
    np.testing.assert_array_less(
        np.abs(velocity.var(axis=0, ddof=1) - spread**2), N_SIGMA * variance_error
    )
    speeds = np.linalg.norm(velocity, axis=1)
    assert stats.kstest(speeds, stats.maxwell(scale=spread).cdf).pvalue > P_MIN
    position = np.asarray(ensemble.position)
    radius = np.linalg.norm(position[:, :2], axis=1)
    assert radius.max() <= kinetics.radius * (1 + ROUNDING)
    assert stats.kstest((radius / kinetics.radius) ** 2, "uniform").pvalue > P_MIN
    z = position[:, 2]
    assert z.min() >= 0 and z.max() < kinetics.length
    assert stats.kstest(z / kinetics.length, "uniform").pvalue > P_MIN


def test_thermal_ensemble_is_thermal():
    """The initial draw is Maxwellian and uniform in the cell."""
    kinetics = default_kinetics(TEMPERATURE, SLAB_LENGTH)
    _check_thermal(kinetics, thermal_ensemble(jax.random.key(12), N_ATOMS, kinetics))


def test_collisions_keep_maxwellian_and_uniform(collision_run):
    """V1: after the run of each model the ensemble is still Maxwellian and uniform."""
    _check_thermal(collision_run.kinetics, collision_run.ensemble)


def test_walls_keep_maxwellian_and_uniform(wall_run):
    """V1: after the walls-only run the ensemble is still Maxwellian and uniform."""
    _check_thermal(wall_run.kinetics, wall_run.ensemble)


def test_collision_rate_is_spin_exchange_rate(collision_run):
    """Every model's mean rate N sigma <|v - w|> equals tier 2's R_SE at sigma_vc = sigma_SE."""
    rate = float(
        spin_exchange_rate(TEMPERATURE, RB87.mass, number_density(TEMPERATURE))
    )
    counts = _counts(collision_run.log, EventKind.COLLISION)
    _count_check(counts, N_ATOMS * collision_run.duration * rate)


def test_wall_flux_is_kinetic_theory(wall_run):
    """V2: wall hits per unit area and time = n vbar / 4 (n = atoms per volume)."""
    kinetics = wall_run.kinetics
    volume = math.pi * kinetics.radius**2 * kinetics.length
    area = 2.0 * math.pi * kinetics.radius * kinetics.length
    flux = N_ATOMS / volume * _mean_speed(kinetics) / 4.0
    counts = _counts(wall_run.log, EventKind.WALL)
    _count_check(counts, flux * area * wall_run.duration)


def test_mean_chord_is_cauchy(wall_run):
    """V2: the 3D chord after each cosine-law emission averages 4V/S = 2R (Cauchy).

    Chord of a ray from the wall with inward normal n: 2R (v.n) |v| / |v_perp|^2.
    """
    radius = wall_run.kinetics.radius
    wall = wall_run.log.kind == EventKind.WALL
    position, velocity = wall_run.log.position[wall], wall_run.log.velocity[wall]
    normal_speed = -np.sum(velocity[:, :2] * position[:, :2], axis=1) / radius
    assert normal_speed.min() > 0
    chord = (
        2.0
        * normal_speed
        * np.linalg.norm(velocity, axis=1)
        / np.sum(velocity[:, :2] ** 2, axis=1)
    )
    error = chord.std(ddof=1) / math.sqrt(chord.size)
    assert abs(chord.mean() - MEAN_CHORD) <= N_SIGMA * error, (chord.mean(), error)


def _dwell_survival(scaled_time):
    """P(dwell > t) of a cosine-law flight across the cylinder, tau = t u / (2R).

    (4 / sqrt(pi)) int_0^{1/tau} x^2 exp(-x^2) sqrt(1 - tau^2 x^2) dx in closed form
    (sqrt(pi) / tau) exp(-a) I_1(a), a = 1 / (2 tau^2). Its mean sqrt(pi) / 2 is the
    rate 1.13 v_rms / D of Sagle 1996 eq. 26 (D = 2R), and it is the "exact" curve of their
    Fig. 6 (https://www.lehigh.edu/~jph7/website/Publications/SagleSaturation.pdf#page=11).
    """
    tau = np.asarray(scaled_time, dtype=float)
    return np.sqrt(np.pi) / tau * special.i1e(HALF / tau**2)


def _first_flights(log: Log) -> tuple[np.ndarray, np.ndarray]:
    """Times of the first and second wall hit of each atom with >= 1 hit, inf if none."""
    wall = log.kind == EventKind.WALL
    atom, time = log.atom[wall], log.time[wall]
    order = np.lexsort((time, atom))
    atom, time = atom[order], time[order]
    first = np.unique(atom, return_index=True)[1]
    has_second = np.append(atom[first[:-1] + 1] == atom[first[:-1]], True)
    has_second[-1] = first[-1] + 1 < atom.size
    second = np.where(has_second, time[np.minimum(first + 1, atom.size - 1)], np.inf)
    return time[first], second


def test_dwell_time_distribution(wall_run):
    """V2: wall-to-wall times of each atom's first full flight against their closed form.

    Flights starting before FIRST_HIT_BEFORE are kept (independent of their length) and
    censored at c = run end - FIRST_HIT_BEFORE: mean of min(T, c) = int_0^c P(T > t) dt,
    and a KS test on min(T, c). Uncensored, the mean is 2R / vbar.
    """
    kinetics = wall_run.kinetics
    first, second = _first_flights(wall_run.log)
    unit = SURVIVAL_SCALE * kinetics.radius / kinetics.speed
    started = first <= FIRST_HIT_BEFORE
    censor = (wall_run.duration - FIRST_HIT_BEFORE) / unit
    dwell = np.minimum((second[started] - first[started]) / unit, censor)
    expected = integrate.quad(_dwell_survival, 0.0, censor)[0]
    error = dwell.std(ddof=1) / math.sqrt(dwell.size)
    assert abs(dwell.mean() - expected) <= N_SIGMA * error, (dwell.mean(), expected)
    np.testing.assert_allclose(
        integrate.quad(_dwell_survival, 0.0, np.inf)[0] * unit,
        2.0 * kinetics.radius / _mean_speed(kinetics),
    )
    assert stats.kstest(dwell, _censored_cdf, args=(censor,)).pvalue > P_MIN


def _censored_cdf(scaled_time, censor: float):
    """CDF of min(T, c) for the scaled dwell time T."""
    return np.where(scaled_time < censor, 1.0 - _dwell_survival(scaled_time), 1.0)


def test_events_are_consistent():
    """Slots hold count events in time order within the step; wall events lie on the wall."""
    kinetics = _kinetics(SPIN_EXCHANGE_CROSS_SECTION)
    ensemble = thermal_ensemble(jax.random.key(3), N_ATOMS, kinetics)
    _, events = advance(
        ensemble, jax.random.key(4), COLLISION_STEP, kinetics, RUN_CAPACITY
    )
    events = jax.tree.map(np.asarray, events)
    used = events.kind != EventKind.NONE
    np.testing.assert_array_equal(used.sum(axis=1), events.count)
    np.testing.assert_array_equal(used[:, 1:] & ~used[:, :-1], False)
    assert np.all(np.isin(events.kind, list(EventKind)))
    assert np.all(np.isinf(events.time[~used]))
    assert np.all((events.time[used] >= 0) & (events.time[used] <= COLLISION_STEP))
    assert np.all(np.diff(np.where(used, events.time, COLLISION_STEP), axis=1) >= 0)
    wall = events.kind == EventKind.WALL
    radius = np.linalg.norm(events.position[wall][:, :2], axis=1)
    np.testing.assert_allclose(radius, kinetics.radius, rtol=ROUNDING)


def test_wall_time_closed_forms():
    """From the centre outward R/v; from the wall inward 2R/v; off axis sqrt(R^2 - x^2)/v; v_perp = 0: inf."""
    position = CELL_RADIUS * np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [OFF_AXIS, 0.0, 0.0], [0.0, 0.0, 0.0]]
    )
    velocity = UNIT_SPEED * np.array(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    expected = (CELL_RADIUS / UNIT_SPEED) * np.array(
        [1.0, 2.0, math.sqrt(1.0 - OFF_AXIS**2), np.inf]
    )
    np.testing.assert_allclose(wall_time(position, velocity, CELL_RADIUS), expected)


def test_wall_emission_points_inward():
    """Re-emitted velocities have a positive component along the inward normal."""
    angle = np.linspace(0.0, 2.0 * np.pi, N_ATOMS, endpoint=False)
    position = np.stack(
        [CELL_RADIUS * np.cos(angle), CELL_RADIUS * np.sin(angle), angle], axis=1
    )
    velocity = wall_emission(jax.random.key(5), position, UNIT_SPEED)
    assert np.all(np.sum(velocity[:, :2] * position[:, :2], axis=1) < 0)


def test_hard_sphere_conserves_energy():
    """Energy is conserved: |v'|^2 + |w'|^2 = |v|^2 + |w|^2 with w' = v + w - v' (momentum)."""
    kinetics = default_kinetics(TEMPERATURE, SLAB_LENGTH)
    pair = thermal_ensemble(jax.random.key(6), N_ATOMS, kinetics).velocity
    velocity, partner = pair[: N_ATOMS // 2], pair[N_ATOMS // 2 :]
    after = hard_sphere_scatter(jax.random.key(7), velocity, partner)
    partner_after = velocity + partner - after
    np.testing.assert_allclose(
        np.sum(after**2 + partner_after**2, axis=1),
        np.sum(velocity**2 + partner**2, axis=1),
        rtol=ROUNDING,
    )


def _beam(model: CollisionModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One collision of a beam along (1, 0, 1) with the model: before, after, accepted."""
    kinetics = dataclasses.replace(
        default_kinetics(TEMPERATURE, SLAB_LENGTH), model=model
    )
    before = np.tile(UNIT_SPEED * np.array([1.0, 0.0, 1.0]), (N_ATOMS, 1))
    after, accepted = collide(jax.random.key(13), jax.numpy.asarray(before), kinetics)
    return before, np.asarray(after), np.asarray(accepted)


def _beam_relative_speed(beam_speed: float, speed: float) -> float:
    """<|v - w|> of a beam at speed V against thermal w, m/s.

    u [(x + 1/(2x)) erf(x) + exp(-x^2) / sqrt(pi)], x = V / u (the mean relative speed of a
    fixed velocity in a Maxwell gas; 2u / sqrt(pi) at x = 0, V at large x).
    """
    x = beam_speed / speed
    return speed * (
        (x + HALF / x) * math.erf(x) + math.exp(-(x**2)) / math.sqrt(math.pi)
    )


def test_hard_sphere_acceptance_is_the_relative_speed():
    # HARD_SPHERE thinning keeps a candidate of a beam at speed V with probability
    # <|v - w|> / (V + w_mean), and leaves the rejected velocities unchanged.
    before, after, accepted = _beam(CollisionModel.HARD_SPHERE)
    kinetics = default_kinetics(TEMPERATURE, SLAB_LENGTH)
    beam_speed = float(np.linalg.norm(before[0]))
    probability = _beam_relative_speed(beam_speed, kinetics.speed) / (
        beam_speed + _mean_speed(kinetics)
    )
    error = math.sqrt(probability * (1.0 - probability) / N_ATOMS)
    assert abs(accepted.mean() - probability) <= N_SIGMA * error, (
        accepted.mean(),
        probability,
    )
    np.testing.assert_array_equal(after[~accepted], before[~accepted])


def _thermal_p(component: np.ndarray, speed: float) -> float:
    """Kolmogorov-Smirnov p-value of one velocity component against the thermal normal."""
    return stats.kstest(component / (COMPONENT_SPREAD * speed), "norm").pvalue


def test_strong_collision_forgets_the_velocity():
    """STRONG: every candidate collides and leaves thermal with all three components."""
    _, after, accepted = _beam(CollisionModel.STRONG)
    speed = default_kinetics(TEMPERATURE, SLAB_LENGTH).speed
    assert accepted.all()
    assert min(_thermal_p(after[:, axis], speed) for axis in range(3)) > P_MIN


def test_transverse_collision_keeps_the_axial_velocity():
    """TRANSVERSE (tier 2's closure): v_x and v_y leave thermal, v_z is untouched."""
    before, after, accepted = _beam(CollisionModel.TRANSVERSE)
    speed = default_kinetics(TEMPERATURE, SLAB_LENGTH).speed
    assert accepted.all()
    np.testing.assert_array_equal(after[:, AXIAL], before[:, AXIAL])
    transverse = after[:, TRANSVERSE_AXES]
    assert min(_thermal_p(transverse[:, axis], speed) for axis in range(2)) > P_MIN


def test_same_key_same_result():
    """The result of advance is a pure function of its key."""
    kinetics = default_kinetics(TEMPERATURE, SLAB_LENGTH)
    ensemble = thermal_ensemble(jax.random.key(8), N_ATOMS, kinetics)
    key = jax.random.key(9)
    first = advance(ensemble, key, COLLISION_STEP, kinetics, RUN_CAPACITY)
    second = advance(ensemble, key, COLLISION_STEP, kinetics, RUN_CAPACITY)
    jax.tree.map(np.testing.assert_array_equal, first, second)


def test_overflow_widens_the_record():
    """An atom with more events than capacity widens the record; the trajectory is unchanged.

    The width is the next power of two of the largest event count, so few widths compile.
    At sigma_vc = sigma_SE, for which OVERFLOW_STEP is sized: at sigma_vc = 2.5e-17 m^2 an atom
    has more than RUN_CAPACITY events in it.
    """
    kinetics = _kinetics(SPIN_EXCHANGE_CROSS_SECTION)
    ensemble = thermal_ensemble(jax.random.key(10), N_ATOMS, kinetics)
    key = jax.random.key(11)
    narrow = advance(ensemble, key, OVERFLOW_STEP, kinetics, CAPACITY_SMALL)
    wide = advance(ensemble, key, OVERFLOW_STEP, kinetics, RUN_CAPACITY)
    events = narrow[1]
    width = events.time.shape[1]
    most = int(events.count.max())
    assert RUN_CAPACITY >= width >= most > CAPACITY_SMALL
    assert width < 2 * most and width & (width - 1) == 0  # the next power of two
    jax.tree.map(np.testing.assert_array_equal, narrow[0], wide[0])
    np.testing.assert_array_equal(events.time, wide[1].time[:, :width])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("speed", 0.0),
        ("radius", -1.0),
        ("length", 0.0),
        ("density", -1.0),
        ("cross_section", -1.0),
    ],
)
def test_kinetics_rejects_bad_values(field, value):
    """Kinetics raises ValueError on a non-physical parameter."""
    with pytest.raises(ValueError, match="need"):
        dataclasses.replace(
            default_kinetics(TEMPERATURE, SLAB_LENGTH), **{field: value}
        )


def test_kinetics_rejects_unknown_model():
    """Kinetics raises ValueError on a model that is not a CollisionModel."""
    with pytest.raises(ValueError, match="collision model"):
        dataclasses.replace(default_kinetics(TEMPERATURE, SLAB_LENGTH), model="bogus")


def test_fly_wraps_a_tiny_negative_z_to_zero():
    # z = -1e-20 m wraps to 0, not to L (jnp.mod rounds L - 1e-20 to L).
    position = jax.numpy.array([[0.0, 0.0, TINY_NEGATIVE_Z]])
    z = fly(position, np.zeros((1, 3)), np.zeros(1), SLAB_LENGTH)[0, AXIAL]
    assert float(z) == 0.0


def test_advance_rejects_bad_step():
    """Advance raises ValueError on step <= 0."""
    kinetics = default_kinetics(TEMPERATURE, SLAB_LENGTH)
    ensemble = Ensemble(np.zeros((1, 3)), np.zeros((1, 3)))
    with pytest.raises(ValueError, match="step"):
        advance(ensemble, jax.random.key(0), 0.0, kinetics)
