"""Local optical pumping of the ground populations: exact elimination of the fast OBE variables.

Tier 2 (docs/explanation/nonlocal.md) transports the ground Zeeman populations p and treats the rest of
the density matrix (excited populations, optical coherences, ground hyperfine coherences) as
fast and local. In steady state the fast block f of L x + Gamma_loc x_th = 0 follows p exactly:
f = Y p with Y = -D^-1 C, so the populations obey dp/dt = S p + Gamma_loc p_th with the Schur
complement S = A - B D^-1 C of L = [[A, B], [C, D]] (slow rows and columns first). The readout
sum_ge mu_ge rho_eg and the trace of the full state are rows acting on p.

When the basis has magnetic sublevels and the tabulated pumping is symmetric under m -> -m (the
production basis), build_pumping_table keeps one population per mirror pair (5 of the 8 of Rb87):
PumpingTable.orbit maps them back to every sublevel.
"""

import concurrent.futures
import functools
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from alkalichi import native
from alkalichi.basis import Basis
from alkalichi.constants import DEFAULT_DETUNING_REFERENCE, DETUNING_REFERENCES
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import SuperOperators, _superoperators
from alkalichi.rates import most_probable_speed
from alkalichi.steady import assemble_liouvillian
from alkalichi.susceptibility import (
    Rates,
    chi_prefactor,
    collision_rates,
    core_detuning,
    default_velocity_points,
    rabi_frequency,
)
from alkalichi.table import (
    INTENSITY_MAX,
    INTENSITY_MIN,
    check_cell,
    doppler_tolerance,
    production_basis,
    table_intensities,
    table_points,
)

PUMPING_POINTS_PER_DECADE = 64  # log-I nodes per decade; the interpolation error scales as h^2 and was measured at 1e-4 relative chi with 64 per decade (150 C, -2 GHz, w 2.23 mm chi(I) map)
WAIST_FOR_RATES = 1.0  # m; collision_rates needs a waist for Gamma_t, which tier 2 replaces by local_rate
PUMPING_CHUNKS = 8  # node chunks solved on concurrent threads; 70 ms against 321 ms in one call, bit-identical (385 nodes, 23 classes, M3 Max; benchmarks/profiles/2026-12-03-setup-cost.md)
PUMPING_CACHE_SIZE = 8  # tables build_pumping_table keeps on the production basis; about 2.7 MiB each at the defaults (386 nodes, 23 classes, 5 populations: generator 1.7 MiB, plus readout and trace)


class LocalPumping(NamedTuple):
    """Ground-population dynamics of one velocity class at one intensity, on every ground sublevel.

    Attributes:
        generator: S, real (n_g, n_g); dp/dt = S p + Gamma_loc p_th.
        readout: Complex (n_g,); sum_ge mu_ge rho_eg of the full steady state per population.
        trace: Real (n_g,); trace of the full state (ground plus slaved excited) per population.
    """

    generator: Array
    readout: Array
    trace: Array


@dataclass(frozen=True)
class PumpingTable:
    """Local pumping of every Doppler class on intensity nodes [0, I_min, ..., I_max].

    chi of a pixel whose class-j populations are F_j is sum_j (readout_j . F_j) / (trace_j . F_j).

    The n_g kept populations of a class map to its n_sublevels ground sublevels (basis.ground
    order) through orbit: ``orbit @ p`` for one vector such as thermal, and
    ``np.einsum("sg,vg...->vs...", table.orbit, deviation)`` for a SlabState.deviation on the
    box (unpack a packed one first with alkalichi.native.unpack). Row s of the result is the
    sublevel basis.ground[s], labelled basis.labels[basis.ground[s]] (.f, .m); kept column k is
    the row ``orbit[:, k].argmax()``. When the table is reflection-reduced (build_pumping_table),
    each kept component is the population of ONE representative sublevel (the first of its
    m -> -m pair in basis.ground order: m <= 0 in the production basis); its mirror has the same
    value, and the pair's total is twice it. This holds for p, thermal, source, S p and
    SlabState.deviation (alkalichi.nonlocal_chi). The columns of generator, readout and trace
    act on these components with the pair's two columns summed, so readout . p, trace . p and
    chi equal those of the full populations. The solver's relative residual then weights each
    mirror pair once, so SOLVE_TOLERANCE bounds a norm within sqrt(2) of the full one.
    Unreduced, orbit is the identity and n_g = n_sublevels.

    Attributes:
        intensities: Nodes, W/m^2: 0 then logspace(I_min, I_max); (n_nodes,).
        generator: S per node and class, real (n_nodes, n_velocity, n_g, n_g), s^-1.
        readout: chi per population, including chi_prefactor, the Doppler weight and 1/Omega;
            at the I = 0 node it is the exact Omega -> 0 limit. Complex (n_nodes, n_velocity, n_g).
        trace: Trace row per node and class, real (n_nodes, n_velocity, n_g).
        thermal: Thermal ground populations p_th, (n_g,).
        source: Gamma_loc p_th, s^-1 (n_g,).
        orbit: Map from the kept populations to every ground sublevel, (n_sublevels, n_g): 1 at
            a representative and at its mirror, 0 elsewhere; the identity when not reduced.
        local_rate: Gamma_loc, s^-1; 0 when transport replaces transit.
        speed: Most probable speed u = sqrt(2 k_B T / m), m/s.
        spin_exchange_rate: R_SE in the generator, s^-1.
        temperature: Cell temperature, K.
        detuning: Lab detuning from detuning_reference, Hz.
        detuning_reference: Name of the absolute reference of the detuning.
        isotope: Isotope name.
        line: D line name.
        wavelength: Vacuum wavelength of the line, m.
        resolution: Level resolution of the basis.
        n_velocity: Number of Doppler nodes.
    """

    intensities: np.ndarray
    generator: np.ndarray
    readout: np.ndarray
    trace: np.ndarray
    thermal: np.ndarray
    source: np.ndarray
    orbit: np.ndarray
    local_rate: float
    speed: float
    spin_exchange_rate: float
    temperature: float
    detuning: float
    detuning_reference: str
    isotope: str
    line: str
    wavelength: float
    resolution: str
    n_velocity: int


def slow_fast_indices(
    basis: Basis, sup: SuperOperators
) -> tuple[np.ndarray, np.ndarray]:
    """Indices in x of the ground populations (slow) and of every other coordinate (fast).

    The populations are x[:n] in level order (liouvillian.py), so the ground populations sit at
    basis.ground.

    Raises:
        ValueError: If the thermal source has a fast component (it must be ground populations only).
    """
    slow = np.asarray(basis.ground)
    fast = np.setdiff1d(np.arange(sup.thermal.size), slow)
    if np.any(sup.thermal[fast] != 0):
        raise ValueError("thermal source must sit on the ground populations only")
    else:
        return slow, fast


def local_pumping(
    rabi,
    *,
    sup: SuperOperators,
    line: str,
    detuning,
    rates: Rates,
    slow: np.ndarray,
    fast: np.ndarray,
) -> LocalPumping:
    """Exact Schur-complement elimination of the fast variables at one Rabi frequency.

    rates.transit is the local relaxation Gamma_loc applied to every coordinate, as in tier 1.

    Args:
        rabi: Rabi frequency Omega, rad/s.
        sup: Superoperators of the basis.
        line: Driven line.
        detuning: Class detuning Delta, rad/s.
        rates: Collision rates; transit = Gamma_loc.
        slow: Indices of the ground populations in x.
        fast: Indices of the other coordinates in x.

    Returns:
        The LocalPumping of the class.
    """
    liouvillian = assemble_liouvillian(
        sup,
        line,
        detuning,
        rabi,
        rates.self_broadening,
        rates.transit,
        rates.ground_relaxation,
        rates.trapping,
    )
    a = liouvillian[np.ix_(slow, slow)]
    b = liouvillian[np.ix_(slow, fast)]
    c = liouvillian[np.ix_(fast, slow)]
    d = liouvillian[np.ix_(fast, fast)]
    slaved = -jnp.linalg.solve(d, c)
    readout = sup.readout[line]
    return LocalPumping(
        generator=a + b @ slaved,
        readout=readout[slow] + readout[fast] @ slaved,
        trace=sup.trace_row[slow] + sup.trace_row[fast] @ slaved,
    )


def _readout_only(rabi, **kwargs) -> Array:
    """Readout row of local_pumping, for its Omega derivative."""
    return local_pumping(rabi, **kwargs).readout


def zero_field_pumping(**kwargs) -> LocalPumping:
    """local_pumping at Omega = 0, with the readout replaced by its exact derivative d/dOmega.

    The readout vanishes at Omega = 0; its slope is chi per population per unit Omega.
    """
    at_zero = local_pumping(jnp.zeros(()), **kwargs)
    slope = jax.jvp(
        functools.partial(_readout_only, **kwargs), (jnp.zeros(()),), (jnp.ones(()),)
    )[1]
    return LocalPumping(at_zero.generator, slope, at_zero.trace)


def _per_rabi(rabi, **kwargs) -> LocalPumping:
    """local_pumping with the readout divided by Omega (Omega > 0)."""
    local = local_pumping(rabi, **kwargs)
    return LocalPumping(local.generator, local.readout / rabi, local.trace)


def _class_detunings(delta, rates: Rates, velocities) -> Array:
    """Detuning delta - k u x of each Doppler class."""
    return delta - rates.doppler_width * jnp.asarray(velocities)


def _node_pumping(rabi, *, detunings, **kwargs) -> LocalPumping:
    """local_pumping of every class at one Rabi frequency > 0, readout per unit Omega."""
    return jax.vmap(lambda det: _per_rabi(rabi, detuning=det, **kwargs))(detunings)


def _zero_node_pumping(*, detunings, **kwargs) -> LocalPumping:
    """zero_field_pumping of every class."""
    return jax.vmap(lambda det: zero_field_pumping(detuning=det, **kwargs))(detunings)


@functools.partial(jax.jit, static_argnames=("line", "slow", "fast"))
def _node_map(
    rabi, *, detunings, sup: SuperOperators, rates: Rates, line: str, slow, fast
) -> LocalPumping:
    """_node_pumping at each Rabi frequency, compiled once per shape and indices.

    Args:
        rabi: Rabi frequencies of the nodes, rad/s, (n_nodes,).
        detunings: Class detunings, rad/s, (n_velocity,).
        sup: Superoperators of the basis.
        rates: Collision rates; transit = Gamma_loc.
        line: Driven line.
        slow: Indices of the ground populations in x, a tuple (static).
        fast: Indices of the other coordinates in x, a tuple (static).

    Returns:
        The pumping per node and class.
    """
    kwargs = {"sup": sup, "line": line, "rates": rates, "detunings": detunings}
    node = functools.partial(
        _node_pumping, slow=np.asarray(slow), fast=np.asarray(fast), **kwargs
    )
    return jax.lax.map(node, rabi)


@functools.partial(jax.jit, static_argnames=("line", "slow", "fast"))
def _zero_nodes(
    *, detunings, sup: SuperOperators, rates: Rates, line: str, slow, fast
) -> LocalPumping:
    """_zero_node_pumping compiled (eager, its jvp costs 0.85 s on the first call); see _node_map."""
    kwargs = {"sup": sup, "line": line, "rates": rates, "detunings": detunings}
    return _zero_node_pumping(slow=np.asarray(slow), fast=np.asarray(fast), **kwargs)


def _node_chunk(rabi, **kwargs) -> LocalPumping:
    """_node_map on one chunk, waited for: XLA runs a device's calls one at a time."""
    return jax.block_until_ready(_node_map(rabi, **kwargs))


def _concurrent_nodes(rabi, **kwargs) -> LocalPumping:
    """_node_map in PUMPING_CHUNKS equal chunks on as many threads, the last padded with its edge node.

    The worker threads do not inherit thread-local JAX contexts (jax.default_device,
    jax.default_matmul_precision) of the caller: they run on the process defaults.

    Args:
        rabi: Rabi frequencies of the nodes, rad/s, (n_nodes,).
        **kwargs: The other arguments of _node_map.

    Returns:
        The pumping per node and class, as _node_map(rabi, **kwargs).
    """
    n_nodes = rabi.shape[0]
    size = -(-n_nodes // PUMPING_CHUNKS)
    padded = jnp.pad(rabi, (0, size * PUMPING_CHUNKS - n_nodes), mode="edge")
    with concurrent.futures.ThreadPoolExecutor(PUMPING_CHUNKS) as pool:
        chunks = pool.map(
            functools.partial(_node_chunk, **kwargs),
            padded.reshape(PUMPING_CHUNKS, size),
        )
        return jax.tree.map(lambda *c: jnp.concatenate(c)[:n_nodes], *chunks)


def _stack_nodes(
    zero: LocalPumping, nodes: LocalPumping, scale: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generator, readout and trace on [0] + the positive nodes; the readout times scale per class.

    Args:
        zero: Pumping at zero intensity, per class.
        nodes: Pumping at the positive nodes, per node and class.
        scale: chi prefactor times the Doppler weight, per class.

    Returns:
        generator (n_nodes, n_velocity, n_g, n_g), readout and trace (n_nodes, n_velocity, n_g).
    """
    generator = np.concatenate(
        [np.asarray(zero.generator)[None], np.asarray(nodes.generator)]
    )
    readout = scale[:, None] * np.concatenate(
        [np.asarray(zero.readout)[None], np.asarray(nodes.readout)]
    )
    trace = np.concatenate([np.asarray(zero.trace)[None], np.asarray(nodes.trace)])
    return generator, readout, trace


def _ground_reflection(basis: Basis, slow: np.ndarray) -> np.ndarray | None:
    """Permutation m -> -m of the ground populations, (n_g, n_g); None if a level has no m.

    It is the ground-population block of native.reflection: populations map to populations,
    with sign +1.

    Args:
        basis: The basis of the table.
        slow: Indices of the ground populations in the Liouville vector.

    Returns:
        The 0/1 permutation matrix, or None when native.reflection has none for the basis.
    """
    p = native.reflection(basis)
    if p is None:
        return None
    else:
        return p[np.ix_(slow, slow)]


def _is_table_symmetric(
    p: np.ndarray,
    generator: np.ndarray,
    readout: np.ndarray,
    trace: np.ndarray,
    thermal: np.ndarray,
) -> bool:
    """True if p commutes with every tabulated S and fixes the readout and trace rows and p_th.

    Each residual is compared with native.REFLECTION_RTOL times the largest entry of its array,
    over all nodes and classes, as native._is_reflection_symmetric does for the Liouvillian.

    Args:
        p: Ground permutation (n_g, n_g), from _ground_reflection.
        generator: S, (..., n_g, n_g).
        readout: Readout rows, (..., n_g).
        trace: Trace rows, (..., n_g).
        thermal: Thermal populations, (n_g,).
    """
    return (
        native.within_reflection_rtol(p @ generator - generator @ p, generator)
        and native.within_reflection_rtol(readout @ p - readout, readout)
        and native.within_reflection_rtol(trace @ p - trace, trace)
        and native.within_reflection_rtol(p @ thermal - thermal, thermal)
    )


def _reflection_orbit(
    p: np.ndarray | None,
    generator: np.ndarray,
    readout: np.ndarray,
    trace: np.ndarray,
    thermal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Kept populations and orbit basis: native.orbit_basis(p) if the table is symmetric under p.

    Args:
        p: Ground permutation from _ground_reflection, or None for no reduction.
        generator: S, (..., n_g, n_g).
        readout: Readout rows, (..., n_g).
        trace: Trace rows, (..., n_g).
        thermal: Thermal populations, (n_g,).

    Returns:
        Indices of the representatives and the (n_g, n_kept) orbit basis; every population and
        the identity when p is None or the arrays break the symmetry.
    """
    if p is not None and _is_table_symmetric(p, generator, readout, trace, thermal):
        return native.orbit_basis(p)
    else:
        return np.arange(thermal.size), np.eye(thermal.size)


def build_pumping_table(
    temperature: float,
    detuning: float,
    *,
    basis: Basis | None = None,
    detuning_reference: str = DEFAULT_DETUNING_REFERENCE,
    local_rate: float = 0.0,
    rates: Rates | None = None,
    intensity_min: float = INTENSITY_MIN,
    intensity_max: float = INTENSITY_MAX,
    points_per_decade: int = PUMPING_POINTS_PER_DECADE,
    n_velocity: int | None = None,
    use_reflection: bool = True,
) -> PumpingTable:
    """Tabulate the local ground-population pumping of one line on [0] + a log-I grid.

    With use_reflection, a basis with magnetic sublevels whose tabulated S, readout, trace and
    p_th are symmetric under m -> -m (_is_table_symmetric) keeps one population per mirror
    pair: 5 of the 8 of the production basis. chi is unchanged; PumpingTable.orbit maps the
    kept populations back to every sublevel. Otherwise every population is kept, silently:
    table.orbit.shape (n_sublevels, n_g) tells whether the table was reduced.

    Without basis and rates, the table is memoised on the arguments (the PUMPING_CACHE_SIZE
    latest): an equal call returns the same table, whose arrays are read-only.

    Args:
        temperature: Cell temperature, K.
        detuning: Lab detuning from detuning_reference, Hz.
        basis: Level basis; defaults to the production basis (Rb87 D2, Zeeman sector).
        detuning_reference: Name of the absolute reference of the detuning.
        local_rate: Gamma_loc, s^-1: tier-1 style relaxation to thermal of every coordinate.
            0 (default) when transport replaces transit; Gamma_t with transport off is tier 1.
        rates: Rates of the cell; defaults to collision_rates at temperature. Its transit is
            always replaced by local_rate. Pass rates._replace(trapping=R_trap) for a fixed
            radiation-trapping rate (tier 2 has no trapping closure).
            collision_rates(..., isotope_fraction=eta) gives a natural-abundance or
            enriched cell (the table does not record eta).
        intensity_min: Lowest positive node, W/m^2.
        intensity_max: Highest node, W/m^2; intensities above it are clamped.
        points_per_decade: Nodes per decade of intensity.
        n_velocity: Doppler mesh size; defaults to default_velocity_points at the tier-1
            doppler_tolerance, with Gamma_t replaced by local_rate.
        use_reflection: Keep one population per m -> -m pair when the table is symmetric;
            False keeps every sublevel.

    Returns:
        The PumpingTable.

    Raises:
        ValueError: On a non-positive temperature, a non-finite detuning, invalid node
            arguments or a thermal source off the ground populations.
    """
    check_cell(temperature, detuning)
    settings = (
        detuning_reference,
        float(local_rate),
        float(intensity_min),
        float(intensity_max),
        points_per_decade,
        n_velocity,
        use_reflection,
    )
    if basis is None and rates is None:
        return _production_table(float(temperature), float(detuning), *settings)
    else:
        default = production_basis() if basis is None else basis
        return _pumping_table(temperature, detuning, default, rates, *settings)


@functools.lru_cache(maxsize=PUMPING_CACHE_SIZE)
def _production_table(
    temperature: float,
    detuning: float,
    detuning_reference: str,
    local_rate: float,
    intensity_min: float,
    intensity_max: float,
    points_per_decade: int,
    n_velocity: int | None,
    use_reflection: bool,
) -> PumpingTable:
    """_pumping_table on the production basis with collision_rates, memoised; its arrays are read-only."""
    table = _pumping_table(
        temperature,
        detuning,
        production_basis(),
        None,
        detuning_reference,
        local_rate,
        intensity_min,
        intensity_max,
        points_per_decade,
        n_velocity,
        use_reflection,
    )
    for value in vars(table).values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
        else:
            pass  # scalars and names are immutable
    return table


def _pumping_table(
    temperature: float,
    detuning: float,
    basis: Basis,
    rates: Rates | None,
    detuning_reference: str,
    local_rate: float,
    intensity_min: float,
    intensity_max: float,
    points_per_decade: int,
    n_velocity: int | None,
    use_reflection: bool,
) -> PumpingTable:
    """build_pumping_table on a given basis, after check_cell (see there)."""
    n_points = table_points(intensity_min, intensity_max, points_per_decade)
    line = DETUNING_REFERENCES[detuning_reference].line
    delta = core_detuning(basis, detuning, detuning_reference)
    if rates is None:
        rates = collision_rates(basis, line, temperature, WAIST_FOR_RATES)
    else:
        pass
    rates = rates._replace(transit=jnp.asarray(local_rate))
    if n_velocity is None:
        n_velocity = default_velocity_points(
            basis, line, rates, delta, doppler_tolerance(basis.wavelength[line])
        )
    else:
        pass
    sup = _superoperators(basis)
    slow, fast = slow_fast_indices(basis, sup)
    velocities, weights = doppler_mesh(n_velocity)
    positive = table_intensities(intensity_min, intensity_max, n_points)
    kwargs = {
        "sup": sup,
        "line": line,
        "rates": rates,
        "slow": tuple(slow.tolist()),
        "fast": tuple(fast.tolist()),
        "detunings": _class_detunings(delta, rates, velocities),
    }
    rabi = rabi_frequency(jnp.asarray(positive), basis.reduced_dipole[line])
    nodes = _concurrent_nodes(rabi, **kwargs)
    zero = _zero_nodes(**kwargs)
    scale = float(chi_prefactor(rates.density, basis.reduced_dipole[line])) * weights
    generator, readout, trace = _stack_nodes(zero, nodes, scale)
    thermal = np.asarray(sup.thermal[slow])
    p = _ground_reflection(basis, slow) if use_reflection else None
    reps, orbit = _reflection_orbit(p, generator, readout, trace, thermal)
    return PumpingTable(
        intensities=np.concatenate([[0.0], positive]),
        generator=generator[..., reps, :] @ orbit,
        readout=readout @ orbit,
        trace=trace @ orbit,
        thermal=thermal[reps],
        source=local_rate * thermal[reps],
        orbit=orbit,
        local_rate=local_rate,
        speed=float(most_probable_speed(temperature, basis.mass)),
        spin_exchange_rate=float(rates.ground_relaxation),
        temperature=temperature,
        detuning=detuning,
        detuning_reference=detuning_reference,
        isotope=basis.isotope,
        line=line,
        wavelength=float(basis.wavelength[line]),
        resolution=basis.resolution,
        n_velocity=n_velocity,
    )


def interpolation_weights(nodes, intensity) -> tuple[Array, Array]:
    """Lower node index and weight t of each intensity: value = (1 - t) v[i] + t v[i + 1].

    Linear in I on [0, nodes[1]] (exact I = 0 node), linear in log I above, clamped at nodes[-1].

    Args:
        nodes: Table intensities, nodes[0] = 0, then increasing and positive.
        intensity: Intensities, W/m^2, any shape; negative values are treated as 0.

    Returns:
        Index and weight arrays of the intensity's shape.
    """
    nodes = jnp.asarray(nodes)  # numpy or jax nodes (traced inside jit)
    clipped = jnp.clip(jnp.asarray(intensity), 0.0, nodes[-1])
    index = jnp.searchsorted(nodes[1:-1], clipped, side="right")  # interval [i, i + 1]
    first = index == 0
    low = jnp.where(first, nodes[1], nodes[index])
    high = nodes[index + 1]
    linear = clipped / high
    # The log form is 0/0 on the first interval: give it the next one there, so that the
    # untaken branch stays finite and jax.grad of the weight is not NaN.
    span = jnp.log(jnp.where(first, nodes[2], high) / low)
    logarithmic = jnp.log(jnp.maximum(clipped, nodes[1]) / low) / span
    return index, jnp.where(first, linear, logarithmic)


def interpolate_rows(values, index: Array, weight: Array) -> Array:
    """Interpolate per-node values ``(n_nodes, ...)`` at index/weight of shape grid: ``(*grid, ...)``."""
    table = jnp.asarray(values)
    t = weight.reshape(weight.shape + (1,) * (table.ndim - 1))
    return (1 - t) * table[index] + t * table[index + 1]
