"""Local optical pumping of the ground populations: exact elimination of the fast OBE variables.

Tier 2 (docs/explanation/nonlocal.md) transports the ground Zeeman populations p and treats the rest of
the density matrix (excited populations, optical coherences, ground hyperfine coherences) as
fast and local. In steady state the fast block f of L x + Gamma_loc x_th = 0 follows p exactly:
f = Y p with Y = -D^-1 C, so the populations obey dp/dt = S p + Gamma_loc p_th with the Schur
complement S = A - B D^-1 C of L = [[A, B], [C, D]] (slow rows and columns first). The readout
sum_ge mu_ge rho_eg and the trace of the full state are rows acting on p.
"""

import functools
import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from alkalichi.basis import Basis
from alkalichi.constants import DEFAULT_DETUNING_REFERENCE, DETUNING_REFERENCES
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import SuperOperators, build_superoperators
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
    doppler_tolerance,
    production_basis,
    table_intensities,
)

PUMPING_POINTS_PER_DECADE = 64  # log-I nodes per decade; the interpolation error scales as h^2 and was measured at 1e-4 relative chi with 64 per decade (150 C, -2 GHz, w 2.23 mm chi(I) map)
WAIST_FOR_RATES = 1.0  # m; collision_rates needs a waist for Gamma_t, which tier 2 replaces by local_rate


class LocalPumping(NamedTuple):
    """Ground-population dynamics of one velocity class at one intensity.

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

    Attributes:
        intensities: Nodes, W/m^2: 0 then logspace(I_min, I_max); (n_nodes,).
        generator: S per node and class, real (n_nodes, n_velocity, n_g, n_g), s^-1.
        readout: chi per population, including chi_prefactor, the Doppler weight and 1/Omega;
            at the I = 0 node it is the exact Omega -> 0 limit. Complex (n_nodes, n_velocity, n_g).
        trace: Trace row per node and class, real (n_nodes, n_velocity, n_g).
        thermal: Thermal ground populations p_th, (n_g,).
        source: Gamma_loc p_th, s^-1 (n_g,).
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


def _check_nodes(
    intensity_min: float, intensity_max: float, points_per_decade: int
) -> None:
    """Raise ValueError unless 0 < intensity_min < intensity_max and points_per_decade >= 1."""
    if not 0 < intensity_min < intensity_max or points_per_decade < 1:
        raise ValueError(
            "need 0 < intensity_min < intensity_max and points_per_decade >= 1, got "
            f"{intensity_min}, {intensity_max}, {points_per_decade}"
        )
    else:
        pass


def build_pumping_table(
    temperature: float,
    detuning: float,
    *,
    basis: Basis | None = None,
    detuning_reference: str = DEFAULT_DETUNING_REFERENCE,
    local_rate: float = 0.0,
    intensity_min: float = INTENSITY_MIN,
    intensity_max: float = INTENSITY_MAX,
    points_per_decade: int = PUMPING_POINTS_PER_DECADE,
    n_velocity: int | None = None,
) -> PumpingTable:
    """Tabulate the local ground-population pumping of one line on [0] + a log-I grid.

    Args:
        temperature: Cell temperature, K.
        detuning: Lab detuning from detuning_reference, Hz.
        basis: Level basis; defaults to the production basis (Rb87 D2, Zeeman sector).
        detuning_reference: Name of the absolute reference of the detuning.
        local_rate: Gamma_loc, s^-1: tier-1 style relaxation to thermal of every coordinate.
            0 (default) when transport replaces transit; Gamma_t with transport off is tier 1.
        intensity_min: Lowest positive node, W/m^2.
        intensity_max: Highest node, W/m^2; intensities above it are clamped.
        points_per_decade: Nodes per decade of intensity.
        n_velocity: Doppler mesh size; defaults to default_velocity_points at the tier-1
            doppler_tolerance, with Gamma_t replaced by local_rate.

    Returns:
        The PumpingTable.

    Raises:
        ValueError: On invalid node arguments or a thermal source off the ground populations.
    """
    _check_nodes(intensity_min, intensity_max, points_per_decade)
    if basis is None:
        basis = production_basis()
    else:
        pass
    line = DETUNING_REFERENCES[detuning_reference].line
    delta = core_detuning(basis, detuning, detuning_reference)
    rates = collision_rates(basis, line, temperature, WAIST_FOR_RATES)._replace(
        transit=jnp.asarray(local_rate)
    )
    if n_velocity is None:
        n_velocity = default_velocity_points(
            basis, line, rates, delta, doppler_tolerance(basis.wavelength[line])
        )
    else:
        pass
    sup = build_superoperators(basis)
    slow, fast = slow_fast_indices(basis, sup)
    velocities, weights = doppler_mesh(n_velocity)
    kwargs = {
        "sup": sup,
        "line": line,
        "rates": rates,
        "slow": slow,
        "fast": fast,
        "detunings": _class_detunings(delta, rates, velocities),
    }
    n_points = round(points_per_decade * math.log10(intensity_max / intensity_min)) + 1
    positive = table_intensities(intensity_min, intensity_max, n_points)
    rabi = rabi_frequency(jnp.asarray(positive), basis.reduced_dipole[line])
    nodes = jax.lax.map(functools.partial(_node_pumping, **kwargs), rabi)
    zero = _zero_node_pumping(**kwargs)
    scale = float(chi_prefactor(rates.density, basis.reduced_dipole[line])) * weights
    thermal = np.asarray(sup.thermal[slow])
    return PumpingTable(
        intensities=np.concatenate([[0.0], positive]),
        generator=np.concatenate(
            [np.asarray(zero.generator)[None], np.asarray(nodes.generator)]
        ),
        readout=scale[:, None]
        * np.concatenate([np.asarray(zero.readout)[None], np.asarray(nodes.readout)]),
        trace=np.concatenate([np.asarray(zero.trace)[None], np.asarray(nodes.trace)]),
        thermal=thermal,
        source=local_rate * thermal,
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
    low = nodes[index]
    high = nodes[index + 1]
    linear = clipped / high
    logarithmic = jnp.log(
        jnp.maximum(clipped, nodes[1]) / jnp.maximum(low, nodes[1])
    ) / jnp.log(high / jnp.maximum(low, nodes[1]))
    return index, jnp.where(index == 0, linear, logarithmic)


def interpolate_rows(values, index: Array, weight: Array) -> Array:
    """Interpolate per-node values ``(n_nodes, ...)`` at index/weight of shape grid: ``(*grid, ...)``."""
    table = jnp.asarray(values)
    t = weight.reshape(weight.shape + (1,) * (table.ndim - 1))
    return (1 - t) * table[index] + t * table[index + 1]
