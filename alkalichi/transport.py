"""Tier 3 transport: direct-simulation Monte Carlo (DSMC) kinematics of test atoms.

Test atoms fly freely in a cylindrical cell of radius R, periodic in z over a slab of
length L, against a thermal background vapour of density N at the cell temperature
(`notes/design/reference_model.md:87-97 <https://github.com/taladjidi/alkalichi/blob/8a60b7d98e44d4a0e1f0835ffd4e9e9093143599/notes/design/reference_model.md?plain=1#L87-L97>`__).
Over a time step each atom meets two kinds of event:

- Velocity-changing collision: a hard sphere of cross section sigma_vc against a background
  atom of velocity w drawn from the Maxwell-Boltzmann distribution f, at the pair rate
  N sigma_vc |v - w|; the relative velocity is re-drawn isotropically in the centre-of-mass
  frame (equal masses). Sampled exactly by thinning: candidates at the majorant rate
  N sigma_vc (|v| + w_mean), w drawn from (|v| + |w|) f(w), kept with probability
  |v - w| / (|v| + |w|) <= 1. Averaged over f, the rate is N sigma_vc <|v - w|>, which is
  tier 2's gamma_c (alkalichi.rates.spin_exchange_rate with sigma_vc).
  Kinetics.model replaces this by one of two simpler collisions at that mean rate for
  every atom, whatever its speed (CollisionModel): a fresh thermal velocity, or tier 2's
  closure, fresh v_x and v_y with v_z kept. All three keep the vapour thermal.
- Wall hit: the atom is re-emitted from the hit point with the flux-weighted thermal
  distribution (v.n) f(v) on v.n > 0 (cosine law): the speed along the inward normal n
  has density v_n exp(-v_n^2 / u^2), the two tangential components are thermal. A plain
  Maxwellian, or any draw of v_z conditional on the speed, would not keep the vapour
  thermal (audit finding 4,
  `notes/research/audit-2026-12.md:35 <https://github.com/taladjidi/alkalichi/blob/8a60b7d98e44d4a0e1f0835ffd4e9e9093143599/notes/research/audit-2026-12.md?plain=1#L35>`__).

z wraps into [0, L). Light, internal states and wall memory are not part of this module.
Every array is float64 (alkalichi enables jax x64) whatever alkalichi.precision.set_precision,
which only sets the chi solvers.
"""

import functools
import math
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import NamedTuple, assert_never

import jax
import jax.numpy as jnp
from jax import Array

from alkalichi.constants import CELL_RADIUS, RB87, VELOCITY_CHANGING_CROSS_SECTION
from alkalichi.rates import most_probable_speed, number_density

EVENT_CAPACITY = 8  # event slots per atom and step; at 150 C, 1 us steps, sigma_vc = 2.5e-17 m^2 (the default until 2026-12-16): of 50 steps, 0 had an atom with 9 or more events at 1e3 atoms, 27 at 1e5, 50 at 1e6 (seed 0; benchmarks/profiles/2026-12-09-event-capacity.md); at 1.0e-18 m^2, 0 at every count (2026-12-16)
SPACE = 3  # x, y, z
TRANSVERSE_AXES = slice(0, 2)  # x, y components of a position or velocity
AXIAL = 2  # index of the z component
WALL_FREE_COMPONENTS = 2  # thermal components of a wall emission: azimuthal and axial
COMPONENT_SPREAD = math.sqrt(0.5)  # sqrt(k_B T / m) / u: thermal std per component
MEAN_SPEED = 2.0 / math.sqrt(math.pi)  # Maxwell-Boltzmann mean speed / u
MEAN_RELATIVE_SPEED = (
    math.sqrt(2.0) * MEAN_SPEED
)  # <|v - w|> / u of two thermal atoms: v - w is thermal at sqrt(2) u
FLUX_SPEED_EXPONENTIALS = 2  # |w| f(w): (|w|/u)^2 ~ Gamma(2), a sum of 2 exponentials
PAIR_SHARE = 0.5  # equal masses: centre of mass (v + w)/2, half of v - w each
FULL_TURN = 2.0 * math.pi  # rad
POSITION_KEYS = 3  # subkeys of _uniform_positions: radius, angle, z
PARTNER_KEYS = 3  # subkeys of collision_partners: mixture choice, plain f(w), |w| f(w)
COLLISION_KEYS = 3  # subkeys of _hard_sphere_collide: partner, acceptance, scattering
EVENT_KEYS = (
    4  # subkeys of _next_event: the carried key, candidate time, collision, wall
)


class EventKind(IntEnum):
    """Kind of a recorded event; NONE pads the unused slots of Events."""

    NONE = 0
    COLLISION = 1
    WALL = 2


class CollisionModel(StrEnum):
    """What a velocity-changing collision does to a test atom, from tier 3's to tier 2's.

    HARD_SPHERE: pair rate N sigma_vc |v - w| against a thermal partner w, isotropic in the
    centre of mass. STRONG: the mean rate N sigma_vc <|v - w|> for every atom, and a fresh
    thermal velocity. TRANSVERSE: that mean rate, fresh thermal v_x and v_y, v_z kept (the
    closure of tier 2, https://taladjidi.github.io/alkalichi/explanation/nonlocal.html).
    """

    HARD_SPHERE = "hard_sphere"
    STRONG = "strong"
    TRANSVERSE = "transverse"


@dataclass(frozen=True)
class Kinetics:
    """Parameters of the test-atom kinematics, Python floats.

    Kinetics is a static argument of the jitted step: it is hashed by value, and each new
    value (a sweep of sigma_vc, say) compiles the step again.

    Attributes:
        speed: Most probable speed u = sqrt(2 k_B T / m) of the vapour, m/s.
        density: Background number density N_Rb of all Rb atoms (every isotope collides), m^-3.
        cross_section: Velocity-changing cross section sigma_vc, m^2; 0 switches collisions off.
        radius: Inner cell radius R, m.
        length: Slab length L, the period in z, m.
        model: What a collision does; the mean rate is the same for every model.
    """

    speed: float
    density: float
    cross_section: float
    radius: float
    length: float
    model: CollisionModel = CollisionModel.HARD_SPHERE

    def __post_init__(self) -> None:
        """Raise ValueError unless every field is in range and model is a CollisionModel."""
        if self.model not in tuple(CollisionModel):
            raise ValueError(
                f"unknown collision model {self.model!r}; known: {tuple(CollisionModel)}"
            )
        if not (
            self.speed > 0
            and self.radius > 0
            and self.length > 0
            and self.density >= 0
            and self.cross_section >= 0
        ):
            raise ValueError(
                "need speed, radius, length > 0 and density, cross_section >= 0, got "
                f"{self}"
            )


def default_kinetics(temperature: float, length: float) -> Kinetics:
    """Kinetics of the 87Rb cell at temperature T, sigma_vc = VELOCITY_CHANGING_CROSS_SECTION.

    Tier 2's default_transport takes gamma_c from the same cross section (1.0e-18 m^2,
    alkalichi.constants), so both tiers have the same mean collision rate. Sweep sigma_vc
    with dataclasses.replace.

    Args:
        temperature: Cell temperature, K.
        length: Slab length, m.

    Returns:
        The Kinetics.
    """
    return Kinetics(
        speed=float(most_probable_speed(temperature, RB87.mass)),
        density=float(number_density(temperature)),
        cross_section=VELOCITY_CHANGING_CROSS_SECTION,
        radius=CELL_RADIUS,
        length=length,
    )


class Ensemble(NamedTuple):
    """Positions and velocities of the test atoms.

    Attributes:
        position: (n_atoms, 3) x, y, z, m; x^2 + y^2 <= R^2 and 0 <= z < L.
        velocity: (n_atoms, 3) velocity, m/s.
    """

    position: Array
    velocity: Array


class Events(NamedTuple):
    """Events of one step, per atom in time order, padded to a fixed capacity.

    Attributes:
        time: (n_atoms, capacity) time from the start of the step, s; inf in unused slots.
        kind: (n_atoms, capacity) EventKind, int8; NONE in unused slots.
        position: (n_atoms, capacity, 3) position at the event, m (on the wall for WALL).
        velocity: (n_atoms, capacity, 3) velocity just after the event, m/s.
        count: (n_atoms,) number of events of each atom in the step.
    """

    time: Array
    kind: Array
    position: Array
    velocity: Array
    count: Array


class _Flight(NamedTuple):
    """Carry of the event loop of one step: each atom's clock, state and record."""

    time: Array
    position: Array
    velocity: Array
    key: Array
    events: Events


def _isotropic_directions(key: Array, n_atoms: int) -> Array:
    """Unit vectors uniform on the sphere, (n_atoms, 3)."""
    vectors = jax.random.normal(key, (n_atoms, SPACE))
    return vectors / jnp.linalg.norm(vectors, axis=-1, keepdims=True)


def thermal_velocities(key: Array, n_atoms: int, speed: float) -> Array:
    """Maxwell-Boltzmann velocities at most probable speed u, (n_atoms, 3), m/s."""
    return COMPONENT_SPREAD * speed * jax.random.normal(key, (n_atoms, SPACE))


def _uniform_positions(key: Array, n_atoms: int, radius: float, length: float) -> Array:
    """Positions uniform in the cylinder r <= R, 0 <= z < L, (n_atoms, 3), m."""
    radial_key, angle_key, axial_key = jax.random.split(key, POSITION_KEYS)
    r = radius * jnp.sqrt(jax.random.uniform(radial_key, (n_atoms,)))
    angle = FULL_TURN * jax.random.uniform(angle_key, (n_atoms,))
    z = length * jax.random.uniform(axial_key, (n_atoms,))
    return jnp.stack([r * jnp.cos(angle), r * jnp.sin(angle), z], axis=-1)


def thermal_ensemble(key: Array, n_atoms: int, kinetics: Kinetics) -> Ensemble:
    """Stationary state without light: uniform in the cell, Maxwell-Boltzmann velocities.

    Args:
        key: PRNG key.
        n_atoms: Number of test atoms.
        kinetics: Cell and vapour parameters.

    Returns:
        The Ensemble, float64.
    """
    position_key, velocity_key = jax.random.split(key)
    return Ensemble(
        _uniform_positions(position_key, n_atoms, kinetics.radius, kinetics.length),
        thermal_velocities(velocity_key, n_atoms, kinetics.speed),
    )


def wall_time(position: Array, velocity: Array, radius: float) -> Array:
    """Time until each atom reaches the cylinder x^2 + y^2 = R^2, s; inf if v_perp = 0.

    Solves a t^2 + 2 b t + c = 0 for its positive root without cancellation; c is clamped
    to <= 0 so that an atom rounded just outside the wall hits it at once.
    """
    p = position[:, TRANSVERSE_AXES]
    v = velocity[:, TRANSVERSE_AXES]
    a = jnp.sum(v * v, axis=-1)
    b = jnp.sum(p * v, axis=-1)
    c = jnp.minimum(jnp.sum(p * p, axis=-1) - radius**2, 0.0)
    root = jnp.sqrt(b * b - a * c)
    outward = b + root  # > 0 unless the atom sits on the wall moving tangentially
    leaving = jnp.where(outward > 0, -c / jnp.where(outward > 0, outward, 1.0), 0.0)
    returning = (root - b) / jnp.where(a > 0, a, 1.0)
    time = jnp.where(b >= 0, leaving, returning)
    return jnp.where(a > 0, time, jnp.inf)


def wall_emission(key: Array, position: Array, speed: float) -> Array:
    """Cosine-law velocities of atoms re-emitted from wall points, (n_atoms, 3), m/s.

    Inward normal speed u sqrt(E) with E a unit exponential (density v_n exp(-v_n^2/u^2)),
    azimuthal and axial components thermal.
    """
    normal_key, tangent_key = jax.random.split(key)
    n_atoms = position.shape[0]
    outward = position[:, TRANSVERSE_AXES] / jnp.linalg.norm(
        position[:, TRANSVERSE_AXES], axis=-1, keepdims=True
    )
    normal_speed = speed * jnp.sqrt(jax.random.exponential(normal_key, (n_atoms,)))
    tangential = (
        COMPONENT_SPREAD
        * speed
        * jax.random.normal(tangent_key, (n_atoms, WALL_FREE_COMPONENTS))
    )
    azimuth = jnp.stack([-outward[:, 1], outward[:, 0]], axis=-1)
    transverse = -normal_speed[:, None] * outward + tangential[:, :1] * azimuth
    return jnp.concatenate([transverse, tangential[:, 1:]], axis=-1)


def _flux_weighted_velocities(key: Array, n_atoms: int, speed: float) -> Array:
    """Velocities with density proportional to |w| f(w), (n_atoms, 3), m/s."""
    speed_key, direction_key = jax.random.split(key)
    gamma = jnp.sum(
        jax.random.exponential(speed_key, (FLUX_SPEED_EXPONENTIALS, n_atoms)), axis=0
    )
    return (
        speed * jnp.sqrt(gamma)[:, None] * _isotropic_directions(direction_key, n_atoms)
    )


def collision_partners(key: Array, velocity: Array, speed: float) -> Array:
    """Background velocities w drawn from (|v| + |w|) f(w), one per atom, m/s.

    A mixture: f(w) with probability |v| / (|v| + w_mean), else |w| f(w) / w_mean.
    """
    choice_key, plain_key, weighted_key = jax.random.split(key, PARTNER_KEYS)
    n_atoms = velocity.shape[0]
    atom_speed = jnp.linalg.norm(velocity, axis=-1)
    plain = (
        jax.random.uniform(choice_key, (n_atoms,)) * (atom_speed + MEAN_SPEED * speed)
        < atom_speed
    )
    return jnp.where(
        plain[:, None],
        thermal_velocities(plain_key, n_atoms, speed),
        _flux_weighted_velocities(weighted_key, n_atoms, speed),
    )


def hard_sphere_scatter(key: Array, velocity: Array, partner: Array) -> Array:
    """Velocity after an equal-mass hard-sphere collision, isotropic in the centre of mass, m/s."""
    relative_speed = jnp.linalg.norm(velocity - partner, axis=-1, keepdims=True)
    centre = PAIR_SHARE * (velocity + partner)
    return centre + PAIR_SHARE * relative_speed * _isotropic_directions(
        key, velocity.shape[0]
    )


def _hard_sphere_collide(
    key: Array, velocity: Array, speed: float
) -> tuple[Array, Array]:
    """Resolve one hard-sphere collision candidate per atom by thinning.

    Returns:
        The velocity after the candidate (unchanged if rejected), and the accepted mask.
    """
    partner_key, accept_key, scatter_key = jax.random.split(key, COLLISION_KEYS)
    partner = collision_partners(partner_key, velocity, speed)
    bound = jnp.linalg.norm(velocity, axis=-1) + jnp.linalg.norm(partner, axis=-1)
    relative_speed = jnp.linalg.norm(velocity - partner, axis=-1)
    accepted = (
        jax.random.uniform(accept_key, (velocity.shape[0],)) * bound < relative_speed
    )
    scattered = hard_sphere_scatter(scatter_key, velocity, partner)
    return jnp.where(accepted[:, None], scattered, velocity), accepted


def _transverse_redraw(key: Array, velocity: Array, speed: float) -> Array:
    """Velocity with fresh thermal x and y components and its z component kept, m/s."""
    fresh = thermal_velocities(key, velocity.shape[0], speed)
    return fresh.at[:, AXIAL].set(velocity[:, AXIAL])


def collide(key: Array, velocity: Array, kinetics: Kinetics) -> tuple[Array, Array]:
    """Resolve one collision candidate per atom with kinetics.model.

    Returns:
        The velocity after the candidate (unchanged if rejected), and the accepted mask:
        every candidate of the two constant-rate models is a collision.
    """
    n_atoms = velocity.shape[0]
    match kinetics.model:
        case CollisionModel.HARD_SPHERE:
            return _hard_sphere_collide(key, velocity, kinetics.speed)
        case CollisionModel.STRONG:
            return thermal_velocities(key, n_atoms, kinetics.speed), jnp.ones(
                n_atoms, dtype=bool
            )
        case CollisionModel.TRANSVERSE:
            return _transverse_redraw(key, velocity, kinetics.speed), jnp.ones(
                n_atoms, dtype=bool
            )
        case _:
            assert_never(kinetics.model)


def _candidate_speed(velocity: Array, kinetics: Kinetics) -> Array:
    """Speed whose product with N sigma_vc is each atom's candidate rate, m/s.

    The majorant |v| + w_mean of |v - w| for HARD_SPHERE (thinned in _hard_sphere_collide),
    the thermal mean <|v - w|> for the two constant-rate models.
    """
    match kinetics.model:
        case CollisionModel.HARD_SPHERE:
            return jnp.linalg.norm(velocity, axis=-1) + MEAN_SPEED * kinetics.speed
        case CollisionModel.STRONG | CollisionModel.TRANSVERSE:
            return jnp.full(velocity.shape[0], MEAN_RELATIVE_SPEED * kinetics.speed)
        case _:
            assert_never(kinetics.model)


def _candidate_time(key: Array, velocity: Array, kinetics: Kinetics) -> Array:
    """Waiting time to the next collision candidate, s; inf without collisions."""
    rate = (
        kinetics.density * kinetics.cross_section * _candidate_speed(velocity, kinetics)
    )
    waiting = jax.random.exponential(key, (velocity.shape[0],))
    return jnp.where(rate > 0, waiting / jnp.where(rate > 0, rate, 1.0), jnp.inf)


def fly(position: Array, velocity: Array, duration: Array, length: float) -> Array:
    """Free flight over each atom's duration, z wrapped into [0, L), m.

    jnp.mod rounds a tiny negative z to exactly L; that is the same point as 0 on the period.
    """
    moved = position + velocity * duration[:, None]
    wrapped = jnp.mod(moved[:, AXIAL], length)
    return moved.at[:, AXIAL].set(jnp.where(wrapped >= length, 0.0, wrapped))


def _place_on_wall(position: Array, radius: float) -> Array:
    """Project positions radially onto the wall x^2 + y^2 = R^2, m."""
    transverse = position[:, TRANSVERSE_AXES]
    scale = radius / jnp.linalg.norm(transverse, axis=-1, keepdims=True)
    return position.at[:, TRANSVERSE_AXES].set(transverse * scale)


def record(
    events: Events, mask: Array, time: Array, kind: Array, flight: Ensemble
) -> Events:
    """Append one event to the record of the atoms in mask; slots past capacity are dropped."""
    capacity = events.time.shape[1]
    rows = jnp.arange(events.time.shape[0])
    slot = jnp.where(mask, events.count, capacity)
    return Events(
        events.time.at[rows, slot].set(time, mode="drop"),
        events.kind.at[rows, slot].set(kind, mode="drop"),
        events.position.at[rows, slot].set(flight.position, mode="drop"),
        events.velocity.at[rows, slot].set(flight.velocity, mode="drop"),
        events.count + mask,
    )


def _empty_events(n_atoms: int, capacity: int) -> Events:
    """An Events record with every slot unused."""
    return Events(
        jnp.full((n_atoms, capacity), jnp.inf),
        jnp.full((n_atoms, capacity), EventKind.NONE, dtype=jnp.int8),
        jnp.zeros((n_atoms, capacity, SPACE)),
        jnp.zeros((n_atoms, capacity, SPACE)),
        jnp.zeros(n_atoms, dtype=jnp.int32),
    )


def _next_event(flight: _Flight, step: Array, kinetics: Kinetics) -> _Flight:
    """Move every atom to its next event or to the end of the step, and apply the event."""
    key, candidate_key, collide_key, wall_key = jax.random.split(flight.key, EVENT_KEYS)
    remaining = step - flight.time
    to_wall = wall_time(flight.position, flight.velocity, kinetics.radius)
    to_candidate = _candidate_time(candidate_key, flight.velocity, kinetics)
    duration = jnp.minimum(jnp.minimum(to_wall, to_candidate), remaining)
    hits_wall = (to_wall <= to_candidate) & (to_wall < remaining)
    candidate = (to_candidate < to_wall) & (to_candidate < remaining)
    moved = fly(flight.position, flight.velocity, duration, kinetics.length)
    position = jnp.where(
        hits_wall[:, None], _place_on_wall(moved, kinetics.radius), moved
    )
    scattered, accepted = collide(collide_key, flight.velocity, kinetics)
    collided = candidate & accepted
    velocity = jnp.where(
        hits_wall[:, None],
        wall_emission(wall_key, position, kinetics.speed),
        jnp.where(collided[:, None], scattered, flight.velocity),
    )
    time = jnp.where(hits_wall | candidate, flight.time + duration, step)
    kind = jnp.where(hits_wall, EventKind.WALL, EventKind.COLLISION).astype(jnp.int8)
    events = record(
        flight.events, hits_wall | collided, time, kind, Ensemble(position, velocity)
    )
    return _Flight(time, position, velocity, key, events)


def _running(flight: _Flight, step: Array) -> Array:
    """True while some atom has not reached the end of the step."""
    return jnp.any(flight.time < step)


@functools.partial(jax.jit, static_argnames=("kinetics", "capacity"))
def _advance(
    ensemble: Ensemble, key: Array, step: Array, kinetics: Kinetics, capacity: int
) -> tuple[Ensemble, Events]:
    """Jitted body of advance, without the capacity check."""
    n_atoms = ensemble.position.shape[0]
    start = _Flight(
        jnp.zeros(n_atoms),
        ensemble.position,
        ensemble.velocity,
        key,
        _empty_events(n_atoms, capacity),
    )
    end = jax.lax.while_loop(
        functools.partial(_running, step=step),
        functools.partial(_next_event, step=step, kinetics=kinetics),
        start,
    )
    return Ensemble(end.position, end.velocity), end.events


def advance(
    ensemble: Ensemble,
    key: Array,
    step: float,
    kinetics: Kinetics,
    capacity: int = EVENT_CAPACITY,
) -> tuple[Ensemble, Events]:
    """Advance the ensemble by one time step: free flight, collisions and wall hits.

    Every atom is moved event by event to the end of the step; all atoms are vectorised
    in one jax while loop, which runs until the atom with the most events (including
    rejected collision candidates) is done. The record holds capacity events per atom; if
    an atom had more, the step is replayed with the same key and a record as wide as the
    largest count rounded up to a power of two (the trajectories do not depend on the
    record width; the rounding bounds the number of compiled widths), so no event is lost
    and Events may be wider than capacity.

    Args:
        ensemble: State at the start of the step.
        key: PRNG key, used once.
        step: Time step, s.
        kinetics: Cell and vapour parameters.
        capacity: Minimum number of event slots per atom.

    Returns:
        The ensemble at the end of the step, and the step's Events.

    Raises:
        ValueError: If step <= 0.
    """
    if not step > 0:
        raise ValueError(f"need step > 0, got {step}")
    final, events = _advance(ensemble, key, jnp.asarray(step), kinetics, capacity)
    most = int(jnp.max(events.count))
    if most > capacity:
        width = 1 << (most - 1).bit_length()  # next power of two >= most
        final, events = _advance(ensemble, key, jnp.asarray(step), kinetics, width)
    return final, events
