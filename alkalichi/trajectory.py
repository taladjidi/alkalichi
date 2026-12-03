"""Internal evolution of tier-3 test atoms: exact constant-field steps of the OBE in real coordinates x.

Each atom carries its real density vector x (alkalichi.liouvillian conventions) and evolves
under the generator of the steady-state solver, dx/dt = L x + Gamma_t x_th, with L from
alkalichi.steady.assemble_liouvillian. Over one step the Rabi frequency and the Doppler
shift of each atom are constant, and the step is the exact exponential of the augmented
generator [[L, Gamma_t x_th], [0, 0]] (degree-13 Padé with scaling and squaring, Higham 2005,
Algorithm 2.3). Tier 3 moves atoms out of the beam explicitly, so it passes rates with
transit = 0, which removes both -Gamma_t and the influx Gamma_t x_th.
"""

import functools

import jax
import jax.numpy as jnp
from jax import Array

from alkalichi.liouvillian import SuperOperators
from alkalichi.steady import assemble_liouvillian
from alkalichi.susceptibility import Rates

# Dimensionless; Higham 2005, Algorithm 2.3 lines 1-5, b_0..b_13 of the [13/13] Padé
# approximant to exp (https://doi.org/10.1137/04061101X, p. 1185).
PADE13_COEFFICIENTS = (
    64764752532480000.0,
    32382376266240000.0,
    7771770303897600.0,
    1187353796428800.0,
    129060195264000.0,
    10559470521600.0,
    670442572800.0,
    33522128640.0,
    1323241920.0,
    40840800.0,
    960960.0,
    16380.0,
    182.0,
    1.0,
)
# Dimensionless; Higham 2005, Table 2.3: largest 1-norm the [13/13] Padé reaches at
# float64 unit roundoff (https://doi.org/10.1137/04061101X, p. 1186).
PADE13_THETA = 5.371920351148152
# Float64 elements of the generator batch held at once; 2**24 elements = 128 MiB, i.e.
# 1465 atoms of the 106-unknown production basis or 50 atoms of the full 576 basis.
CHUNK_ELEMENTS = 2**24
SQUARING_BASE = 2.0  # each squaring doubles the step: exp(A) = exp(A / 2^s)^(2^s)


def thermal_states(sup: SuperOperators, count: int) -> Array:
    """Real density vectors of count atoms in the thermal state rho_th.

    Args:
        sup: Superoperators of the basis.
        count: Number of atoms.

    Returns:
        States, shape (count, m), m the number of real coordinates of the basis.
    """
    return jnp.broadcast_to(jnp.asarray(sup.thermal), (count, sup.thermal.size))


def reset(states, mask, sup: SuperOperators) -> Array:
    """Put the flagged atoms back in the thermal state rho_th (wall hit without memory).

    Args:
        states: Real density vectors, shape (count, m).
        mask: Boolean, shape (count,); True resets the atom.
        sup: Superoperators of the basis.

    Returns:
        States, shape (count, m).
    """
    return jnp.where(jnp.asarray(mask)[:, None], jnp.asarray(sup.thermal), states)


def readout(states, sup: SuperOperators, line: str) -> Array:
    """Per-atom readout sum_ge mu_ge rho_eg, the quantity the chi estimator averages.

    Args:
        states: Real density vectors, shape (count, m).
        sup: Superoperators of the basis.
        line: Driven line name.

    Returns:
        Complex readout, shape (count,), dimensionless: chi of an atom is
        chi_prefactor(density, reduced_dipole) * readout / rabi (alkalichi.susceptibility).
    """
    return states @ sup.readout[line]


def _pade13(matrix) -> tuple[Array, Array]:
    """Odd and even parts U, V of the [13/13] Padé approximant (Higham 2005, Alg. 2.3 lines 17-19)."""
    b = PADE13_COEFFICIENTS
    eye = jnp.eye(matrix.shape[-1])
    m2 = matrix @ matrix
    m4 = m2 @ m2
    m6 = m4 @ m2
    odd = matrix @ (
        m6 @ (b[13] * m6 + b[11] * m4 + b[9] * m2)
        + b[7] * m6
        + b[5] * m4
        + b[3] * m2
        + b[1] * eye
    )
    even = (
        m6 @ (b[12] * m6 + b[10] * m4 + b[8] * m2)
        + b[6] * m6
        + b[4] * m4
        + b[2] * m2
        + b[0] * eye
    )
    return odd, even


def _square(_, matrix) -> Array:
    """One squaring step of the scaling and squaring method; the loop index is unused."""
    return matrix @ matrix


def matrix_exponential(matrix) -> Array:
    """exp(A) of one real square matrix by [13/13] Padé with scaling and squaring.

    Higham 2005, Algorithm 2.3 lines 15-21 (https://doi.org/10.1137/04061101X), without the
    lower-degree branches and the preprocessing: A is scaled by 2^-s with s the smallest
    integer such that ||A / 2^s||_1 <= PADE13_THETA, and the approximant is squared s
    times. Cost 6 + s matrix products and one LU solve. Unlike jax.scipy.linalg.expm, s
    has no cap, and under vmap an atom pays only the largest s of its batch rather than
    every Padé branch and 16 squarings.

    Args:
        matrix: A, shape (n, n).

    Returns:
        exp(A), shape (n, n).
    """
    norm = jnp.max(jnp.sum(jnp.abs(matrix), axis=0))
    squarings = jnp.maximum(0.0, jnp.ceil(jnp.log2(norm / PADE13_THETA)))
    odd, even = _pade13(matrix / SQUARING_BASE**squarings)
    approximant = jnp.linalg.solve(even - odd, even + odd)
    return jax.lax.fori_loop(0, squarings.astype(int), _square, approximant)


def _augmented_generator(
    rabi, detuning, *, sup: SuperOperators, line: str, rates: Rates
) -> Array:
    """[[L, Gamma_t x_th], [0, 0]] of one atom, shape (m + 1, m + 1).

    exp of it times duration maps [x, 1] to [x(duration), 1] under dx/dt = L x + Gamma_t x_th.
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
    size = sup.thermal.size
    return (
        jnp.zeros((size + 1, size + 1))
        .at[:size, :size]
        .set(liouvillian)
        .at[:size, size]
        .set(rates.transit * jnp.asarray(sup.thermal))
    )


def _advance_atom(
    atom: tuple[Array, Array, Array, Array],
    *,
    sup: SuperOperators,
    line: str,
    detuning,
    rates: Rates,
) -> Array:
    """State of one atom (state, rabi, doppler, duration) after its constant-field step."""
    state, rabi, doppler, duration = atom
    generator = _augmented_generator(
        rabi, detuning + doppler, sup=sup, line=line, rates=rates
    )
    propagator = matrix_exponential(duration * generator)
    return propagator[:-1, :-1] @ state + propagator[:-1, -1]


def _chunk_atoms(size: int) -> int:
    """Atoms per lax.map batch, so that one batch of generators holds CHUNK_ELEMENTS floats."""
    return max(1, CHUNK_ELEMENTS // (size + 1) ** 2)


def advance(
    states,
    rabi,
    doppler,
    duration,
    *,
    sup: SuperOperators,
    line: str,
    detuning,
    rates: Rates,
) -> Array:
    """Advance each atom over one step in which its Rabi frequency and Doppler shift are constant.

    The step is exact for the constant field. For a field that varies along the trajectory,
    holding it constant is the exponential midpoint rule (second-order Magnus) when rabi is
    sampled at the middle of the step: local error O(h^3), global O(h^2) in the step h;
    sampled at the start of the step it is first order. The Doppler shift only changes at
    collisions, which end a step, so it adds no error. Atoms run through jax.lax.map in
    batches of CHUNK_ELEMENTS generator elements. Inputs are not checked: a NaN in rabi,
    doppler or duration gives NaN states without an error, since advance runs under jit
    (alkalichi.reference) where it could not raise.


    Args:
        states: Real density vectors, shape (count, m).
        rabi: Rabi frequency Omega of each atom over the step, rad/s, shape (count,).
        doppler: Doppler shift -k v_z of each atom, rad/s, shape (count,).
        duration: Step length h, s; scalar or shape (count,).
        sup: Superoperators of the basis.
        line: Driven line name.
        detuning: Core detuning Delta of the laser, rad/s (core_detuning).
        rates: Collision rates. Tier 3 passes transit = 0 (rates._replace(transit=0.0)),
            since its atoms leave the beam explicitly; a non-zero transit adds -Gamma_t and
            the influx Gamma_t x_th, so that a long step at constant field reaches
            steady_state, as in tier 1.

    Returns:
        States after the step, shape (count, m).
    """
    count, size = jnp.shape(states)
    atoms = (
        jnp.asarray(states),
        jnp.asarray(rabi),
        jnp.asarray(doppler),
        jnp.broadcast_to(jnp.asarray(duration, dtype=float), (count,)),
    )
    step = functools.partial(
        _advance_atom, sup=sup, line=line, detuning=detuning, rates=rates
    )
    return jax.lax.map(step, atoms, batch_size=_chunk_atoms(size))
