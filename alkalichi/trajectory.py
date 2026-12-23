"""Internal evolution of tier-3 test atoms: exact constant-field steps of the OBE in real coordinates x.

Each atom carries its real density vector x (alkalichi.liouvillian conventions) and evolves
under the generator of the steady-state solver, dx/dt = L x + Gamma_t x_th, with L from
alkalichi.steady.assemble_liouvillian. Over one step the Rabi frequency and the Doppler
shift of each atom are constant, and the step is the exact exponential of the augmented
generator [[L, Gamma_t x_th], [0, 0]] (degree-13 Padé with scaling and squaring, Higham 2005,
Algorithm 2.3). Tier 3 moves atoms out of the beam explicitly, so it passes rates with
transit = 0, which removes both -Gamma_t and the influx Gamma_t x_th. Several beams, one per
line, are one generator alkalichi.steady.assemble_drives: advance_drives; advance is its
one-beam case.
"""

import dataclasses
import functools
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from alkalichi.liouvillian import SuperOperators
from alkalichi.steady import Drive, assemble_drives, assemble_liouvillian
from alkalichi.susceptibility import Rates, check_no_transfer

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


def _optical_coordinates(sup: SuperOperators, line: str) -> np.ndarray:
    """Indices of x that the detuning superoperator of line moves: its optical coherences.

    These are the coherences between an excited level of line and any other level. Without
    a field no term of L mixes them with populations, ground or excited coherences
    (tests/test_trajectory.py::test_optical_block_invariant), so the linear response of a
    state with frozen populations is a solve on this block alone.
    """
    return np.flatnonzero(np.any(np.asarray(sup.detuning[line]) != 0, axis=1))


def _excited_populations(sup: SuperOperators, line: str) -> np.ndarray:
    """Indices of x that hold the populations of the excited levels of line.

    The populations are where the trace row is non-zero; the emission rows sum over the
    ground F to the excited population of the line (liouvillian.emission_rows), so that
    their sum is non-zero on its excited populations and exactly zero on the ground ones.
    """
    decay = np.asarray(sup.emission[line]).sum(axis=0)
    return np.flatnonzero((np.asarray(sup.trace_row) != 0) & (decay != 0))


def emission_readout(
    states,
    doppler,
    *,
    sup: SuperOperators,
    line: str,
    detuning,
    rates: Rates,
) -> Array:
    """Per-atom emission susceptibility per unit chi_prefactor: Im chi_em, the counterpart of readout.

    The light an atom emits into the driven mode, as the absorption it would have with its
    excited populations in place of its ground ones: with Im chi it sets the Langevin noise
    a lossy medium adds to the field. The excited populations x_e of the line alone, frozen,
    give the linear response -c per unit Omega, c = L0^-1 R x_e, R = sup.rabi[line] and L0
    the generator without the field at the atom's detuning and rates, on the optical
    coherences (_optical_coordinates); emission = Im(c . readout row) is minus their share
    of the net absorption. This is
    sum_ge |mu_ge|^2 rho_ee L_ge / 2, L_ge = gamma_ge / (gamma_ge^2 + delta_ge^2) the line of
    the pair (g, e): the line shapes and dipoles of the absorption, whose linear response is
    the same sum with rho_gg (tests/test_trajectory.py::test_emission_line_shapes). For a
    two-level atom in its steady state Im chi_em / Im chi = rho_ee / (rho_gg - rho_ee), the
    occupancy of the light it emits. Ground (Raman) and excited coherences, and the Mollow
    line of a saturated atom, are left out. Radiation trapping enters through rates.trapping,
    which widens the lines, and through the populations it gave the states.

    sup must be concrete, not traced: the optical block is picked with numpy.

    Args:
        states: Real density vectors, shape (count, m).
        doppler: Doppler shift -k v_z of each atom, rad/s, shape (count,) or scalar.
        sup: Superoperators of the basis.
        line: Driven line name.
        detuning: Core detuning Delta of the laser, rad/s (core_detuning).
        rates: The collision rates the states were advanced with (advance).

    Returns:
        Emission, shape (count,), s, >= 0: Im chi_em of an atom is
        chi_prefactor(density, reduced_dipole) * emission (alkalichi.susceptibility). Unlike
        readout it is not divided by Omega, so it holds without a field; Im chi of the atom
        (from readout) is net of it.

    Raises:
        NotImplementedError: If rates.transfer_field is set
            (only the untrapped one-beam paths model the excitation transfer).
    """
    check_no_transfer(rates, "emission_readout")
    optical = _optical_coordinates(sup, line)
    excited = _excited_populations(sup, line)
    states = jnp.asarray(states)
    shifts = jnp.broadcast_to(
        jnp.asarray(detuning) + jnp.asarray(doppler), states.shape[:1]
    )
    field_free = assemble_liouvillian(
        sup,
        line,
        0.0,
        0.0,
        rates.self_broadening,
        rates.transit,
        rates.ground_relaxation,
        rates.trapping,
    )[np.ix_(optical, optical)]
    blocks = field_free + shifts[:, None, None] * jnp.asarray(
        sup.detuning[line][np.ix_(optical, optical)]
    )
    source = (
        states[:, excited] @ jnp.asarray(sup.rabi[line][np.ix_(optical, excited)]).T
    )
    coherence = jnp.linalg.solve(blocks, source[..., None])[..., 0]
    return jnp.imag(coherence @ jnp.asarray(sup.readout[line][optical]))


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
    drives: Sequence[Drive], *, sup: SuperOperators, transit, ground_relaxation
) -> Array:
    """[[L, Gamma_t x_th], [0, 0]] of one atom under its drives, shape (m + 1, m + 1).

    exp of it times duration maps [x, 1] to [x(duration), 1] under dx/dt = L x + Gamma_t x_th.
    """
    liouvillian = assemble_drives(sup, drives, transit, ground_relaxation)
    size = sup.thermal.size
    return (
        jnp.zeros((size + 1, size + 1))
        .at[:size, :size]
        .set(liouvillian)
        .at[:size, size]
        .set(transit * jnp.asarray(sup.thermal))
    )


def _advance_atom(
    atom: tuple[Array, tuple[Array, ...], tuple[Array, ...], Array],
    *,
    sup: SuperOperators,
    drives: Sequence[Drive],
    transit,
    ground_relaxation,
) -> Array:
    """State of one atom (state, detunings, rabis, duration) after its constant-field step."""
    state, detunings, rabis, duration = atom
    own = tuple(
        dataclasses.replace(drive, detuning=detuning, rabi=rabi)
        for drive, detuning, rabi in zip(drives, detunings, rabis, strict=True)
    )
    generator = _augmented_generator(
        own, sup=sup, transit=transit, ground_relaxation=ground_relaxation
    )
    propagator = matrix_exponential(duration * generator)
    return propagator[:-1, :-1] @ state + propagator[:-1, -1]


def _chunk_atoms(size: int) -> int:
    """Atoms per lax.map batch, so that one batch of generators holds CHUNK_ELEMENTS floats."""
    return max(1, CHUNK_ELEMENTS // (size + 1) ** 2)


def advance_drives(
    states,
    drives: Sequence[Drive],
    duration,
    *,
    sup: SuperOperators,
    transit,
    ground_relaxation,
) -> Array:
    """Advance each atom over one step in which the field of every drive is constant.

    One generator alkalichi.steady.assemble_drives per atom, one drive per line, each in its
    own rotating frame; the step is exact for the constant fields. For fields that vary along
    the trajectory, holding them constant is the exponential midpoint rule (second-order
    Magnus) when every rabi is sampled at the middle of the step: local error O(h^3), global
    O(h^2) in the step h; sampled at the start of the step it is first order. The Doppler
    shifts only change at collisions, which end a step, so they add no error. Atoms run
    through jax.lax.map in batches of CHUNK_ELEMENTS generator elements. Inputs are not
    checked: a NaN in a rabi, detuning or duration gives NaN states without an error, since
    advance_drives runs under jit (alkalichi.reference) where it could not raise.

    Args:
        states: Real density vectors, shape (count, m).
        drives: One Drive per driven line, sup built with their polarisations. detuning
            (the core detuning plus the atom's Doppler shift -k_l v_z) and rabi are per atom,
            rad/s, shape (count,) or scalar; self_broadening and trapping are scalars.
        duration: Step length h, s; scalar or shape (count,).
        sup: Superoperators of the basis.
        transit: Gamma_t, s^-1. Tier 3 passes 0, since its atoms leave the beams explicitly;
            a non-zero transit adds -Gamma_t and the influx Gamma_t x_th, so that a long step
            at constant fields reaches steady_state, as in tiers 1 and 2.
        ground_relaxation: R_SE, s^-1.

    Returns:
        States after the step, shape (count, m).
    """
    count, size = jnp.shape(states)
    atoms = (
        jnp.asarray(states),
        tuple(jnp.broadcast_to(drive.detuning, (count,)) for drive in drives),
        tuple(jnp.broadcast_to(drive.rabi, (count,)) for drive in drives),
        jnp.broadcast_to(jnp.asarray(duration, dtype=float), (count,)),
    )
    step = functools.partial(
        _advance_atom,
        sup=sup,
        drives=tuple(drives),
        transit=transit,
        ground_relaxation=ground_relaxation,
    )
    return jax.lax.map(step, atoms, batch_size=_chunk_atoms(size))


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

    advance_drives with the one drive of line: see there for the accuracy of the step.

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

    Raises:
        NotImplementedError: If rates.transfer_field is set
            (only the untrapped one-beam paths model the excitation transfer).
    """
    check_no_transfer(rates, "advance")
    drive = Drive(
        line,
        jnp.asarray(detuning) + jnp.asarray(doppler),
        rabi,
        rates.self_broadening,
        rates.trapping,
    )
    return advance_drives(
        states,
        (drive,),
        duration,
        sup=sup,
        transit=rates.transit,
        ground_relaxation=rates.ground_relaxation,
    )
