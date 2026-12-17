"""Liouvillian assembly and trace-normalised steady-state solve in real coordinates x."""

import functools
from collections.abc import Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from jax import Array, tree_util
from jax.typing import ArrayLike

from alkalichi.liouvillian import SuperOperators
from alkalichi.precision import get_precision

SOLVERS = (
    "float64",
    "mixed",
    "float32",
)  # steady_state solvers: float64 LU, float32 LU + refinement, or float32 LU alone
SOLVER_PRECISION = {
    "float64": "float64",
    "mixed": "float64",
    "float32": "float32",
}  # precision each solver delivers; "mixed" reaches float64 accuracy
REFINEMENT_STEPS = 2  # float64 residual corrections of the "mixed" solver; max rel chi error 2.7e-14 with 2, 4.4e-10 with 1 (-2 GHz Zeeman table, benchmarks/precision.py)


def solver_precision(solver: str | None) -> str:
    """Precision a steady_state solver delivers; None follows get_precision(), as in steady_state.

    Raises:
        ValueError: If solver is not None and not in SOLVERS.
    """
    if solver is None:
        return get_precision()
    elif solver in SOLVER_PRECISION:
        return SOLVER_PRECISION[solver]
    else:
        raise ValueError(f"unknown solver {solver!r}; known: {SOLVERS}")


@dataclass(frozen=True)
class Drive:
    """One laser field on one line, with the collisional terms of that line.

    The polarisation of the field is not here: it fixes the invariant sector and the
    readout, so it is set when the superoperators are built
    (build_superoperators(polarisation=...)).

    Attributes:
        line: Driven line, "D1" or "D2".
        detuning: Delta = omega_L - omega_0(line centroid) seen by the atom (Doppler shift
            included), rad/s; scalar or array (batch). From a lab detuning it is
            core_detuning with a reference on this line (D1_F2_F2p or D1_centroid for D1).
        rabi: Omega of the field, rad/s; scalar or array (batch).
        self_broadening: Gamma_self of the line, rad/s.
        trapping: R_trap on the line, s^-1 (liouvillian.trapping_complex): one rate per ground
            F in ascending F, shape (n_F,), or a scalar for the same rate on every F; 0 is off.
    """

    line: str
    detuning: ArrayLike
    rabi: ArrayLike
    self_broadening: ArrayLike
    trapping: ArrayLike = 0.0


tree_util.register_dataclass(
    Drive,
    data_fields=["detuning", "rabi", "self_broadening", "trapping"],
    meta_fields=["line"],
)  # a pytree with a static line, so drives pass through jit and vmap


def _check_drives(sup: SuperOperators, drives: Sequence[Drive]) -> None:
    """Raise ValueError unless there is at least one drive, each on its own line of sup.

    Two fields on one line have no common rotating frame: the steady-state solver refuses
    them (notes/design/solvers.md D-two-fields, check C7).
    """
    lines = [drive.line for drive in drives]
    if not lines:
        raise ValueError("need at least one drive")
    elif len(set(lines)) != len(lines):
        raise ValueError(
            f"two drives on one line {lines}: no common rotating frame (D-two-fields)"
        )
    elif not set(lines) <= set(sup.rabi):
        raise ValueError(f"drives on {lines}, but the basis lines are {list(sup.rabi)}")


def _add_fields(total, sup: SuperOperators, drives: Sequence[Drive]):
    """Return total plus, over the drives, Delta*detuning[line] + Omega*rabi[line], term by term."""
    for drive in drives:
        delta = jnp.asarray(drive.detuning)[..., None, None]
        omega = jnp.asarray(drive.rabi)[..., None, None]
        total = total + delta * sup.detuning[drive.line]
        total = total + omega * sup.rabi[drive.line]
    return total


def _add_self_broadening(total, sup: SuperOperators, drives: Sequence[Drive]):
    """Return total plus, over the drives, Gamma_self*self_broadening[line], term by term."""
    for drive in drives:
        total = total + drive.self_broadening * sup.self_broadening[drive.line]
    return total


def _add_trapping(total, sup: SuperOperators, drives: Sequence[Drive]):
    """Return total plus, over the drives, sum_F R_trap,F*trapping[line][F], term by term."""
    for drive in drives:
        groups = sup.trapping[drive.line]
        rates = jnp.broadcast_to(drive.trapping, groups.shape[:1])
        total = total + jnp.tensordot(rates, groups, axes=1)
    return total


def check_transfer_line(sup: SuperOperators, line: str) -> None:
    """Raise ValueError unless sup has excitation-transfer terms on line."""
    if line not in sup.transfer:
        raise ValueError(
            f"no excitation-transfer terms on {line} in these superoperators: only the "
            "TRANSFER_LINE of a TRANSFER_ISOTOPE Zeeman basis has them (constants.py)"
        )


def _add_transfer(total, sup: SuperOperators, line: str, transfer):
    """Return total plus sum_j c_j*transfer[line][j], c = transfer; total itself if transfer is None.

    Raises:
        ValueError: If transfer is given and sup has no excitation-transfer terms on line.
    """
    if transfer is None:
        return total
    else:
        check_transfer_line(sup, line)
        return total + jnp.tensordot(jnp.asarray(transfer), sup.transfer[line], axes=1)


def assemble_drives(
    sup: SuperOperators, drives: Sequence[Drive], transit, ground_relaxation
) -> Array:
    """Assemble L for one field per line, each in its own rotating frame (liouvillian.py).

    L = constant + sum_l [Delta_l*detuning[l] + Omega_l*rabi[l]] + sum_l Gamma_self,l*self[l]
    + Gamma_t*transit + R_SE*ground + sum_l sum_F R_trap,l,F*trapping[l][F], added term by term in that
    order, so one drive gives the same L bit for bit as assemble_liouvillian always did, and
    R_trap = 0 adds nothing. A line without a drive is never populated and gets no term.

    Args:
        sup: Superoperators of the basis, built with the polarisation of every drive.
        drives: One Drive per driven line; their batch shapes broadcast.
        transit: Gamma_t, rad/s. With two beams, the fluid (wide) beam's rate (owner
            2026-12-04): the narrow defect beam's finite size enters through tier-2 transport
            of the ground populations, since its optical coherences relax locally (an atom
            crosses 80 um in 270 ns, about 10 / Gamma).
        ground_relaxation: R_SE, rad/s.

    Returns:
        Liouvillian of shape (..., N, N), N the size of x.

    Raises:
        ValueError: If drives is empty, two drives share a line, or a line is not in sup.
    """
    _check_drives(sup, drives)
    total = _add_fields(sup.constant, sup, drives)
    total = _add_self_broadening(total, sup, drives)
    total = total + transit * sup.transit + ground_relaxation * sup.ground_relaxation
    return jnp.asarray(_add_trapping(total, sup, drives))


def assemble_liouvillian(
    sup: SuperOperators,
    line: str,
    detuning,
    rabi,
    self_broadening,
    transit,
    ground_relaxation,
    trapping=0.0,
    transfer=None,
) -> Array:
    """Assemble L = constant + Delta*detuning + Omega*rabi + Gamma_self*self + Gamma_t*transit + R_SE*ground + R_trap*trapping.

    One drive: assemble_drives with a single Drive. The trapping term is added last, so
    R_trap = 0 gives the same L bit for bit as without it; the excitation-transfer term
    sum_j c_j*transfer[line][j] is added after it, and only when transfer is not None.

    Args:
        sup: Superoperators of the basis.
        line: Driven line name.
        detuning: Delta, rad/s; scalar or array (batch).
        rabi: Omega, rad/s; scalar or array (batch).
        self_broadening: Gamma_self, rad/s.
        transit: Gamma_t, rad/s.
        ground_relaxation: R_SE, rad/s.
        trapping: R_trap, s^-1, on the driven line, per ground F or a scalar for all (Drive);
            0 is off.
        transfer: Coefficients c_j, s^-1, of the excitation-transfer superoperators
            sup.transfer[line], shape (n_powers * n_levels,) (susceptibility.class_state builds
            them from the Rates); None (default) is off.

    Returns:
        Liouvillian of shape (..., n*n, n*n).

    Raises:
        ValueError: If transfer is given and sup has no excitation-transfer terms on line.
    """
    drive = Drive(line, detuning, rabi, self_broadening, trapping)
    total = assemble_drives(sup, (drive,), transit, ground_relaxation)
    return _add_transfer(total, sup, line, transfer)


def _matvec(matrix, vector) -> Array:
    """Product matrix @ vector over any leading batch axes."""
    return jnp.einsum("...ij,...j->...i", matrix, vector)


def _float32_solve(factors, trans: int, vector) -> Array:
    """Solve with float32 LU factors, for a batch of vectors; the result has vector's dtype."""
    rhs = vector[..., None].astype(jnp.float32)
    return jsl.lu_solve(factors, rhs, trans)[..., 0].astype(vector.dtype)


def _refined_solve(factors, trans: int, steps: int, matvec, rhs) -> Array:
    """Solve matvec(y) = rhs with float32 LU factors, then steps float64 corrections.

    Args:
        factors: (lu, pivots) of the float32 matrix, from jax.scipy.linalg.lu_factor.
        trans: 0 for the matrix, 1 for its transpose (custom_linear_solve transpose_solve).
        steps: Number of float64 residual corrections.
        matvec: Float64 product with the matrix (or its transpose), for the residual.
        rhs: Right-hand side, float64.

    Returns:
        Float64 solution.
    """
    y = _float32_solve(factors, trans, rhs)
    for _ in range(steps):
        y = y + _float32_solve(factors, trans, rhs - matvec(y))
    return y


def _mixed_solve(matrix, rhs, steps: int) -> Array:
    """Solve matrix x = rhs with a float32 LU and steps float64 refinement corrections.

    The LU is of stop_gradient(matrix): custom_linear_solve differentiates through the float64
    matvec (implicit function theorem), so every tangent and cotangent solve, at any order,
    reuses the same factors.
    """
    factors = jsl.lu_factor(jax.lax.stop_gradient(matrix).astype(jnp.float32))
    return jax.lax.custom_linear_solve(
        functools.partial(_matvec, matrix),
        rhs,
        solve=functools.partial(_refined_solve, factors, 0, steps),
        transpose_solve=functools.partial(_refined_solve, factors, 1, steps),
    )


def steady_state(liouvillian, source, trace_row, solver: str | None = None) -> Array:
    """Solve L x = -source with the trace condition trace_row . x = 1.

    Row 0 of L is replaced by trace_row, so the solve needs no branch on Gamma_t and is
    traceable and differentiable. The result is non-finite if the steady state is not unique,
    e.g. Gamma_t = 0 and R_SE = 0 with a dark ground level. There is no check in traced code.

    Args:
        liouvillian: L, shape (..., n*n, n*n).
        source: Gamma_t * thermal, shape (n*n,).
        trace_row: Trace row, shape (n*n,).
        solver: "float64" (LU in float64), "mixed" (LU in float32, then REFINEMENT_STEPS
            float64 residual corrections; faster on GPU) or "float32" (LU in float32 alone).
            None: "float32" if get_precision() is "float32", else "float64".

    Returns:
        Steady-state coordinates x, shape (..., n*n).

    Raises:
        ValueError: If solver is not in SOLVERS.
    """
    matrix = jnp.asarray(liouvillian).at[..., 0, :].set(trace_row)
    rhs = (-jnp.asarray(source)).at[..., 0].set(1.0)
    if solver is None:
        solver = get_precision()
    match solver:
        case "float64":
            return jnp.linalg.solve(matrix, rhs[..., None])[..., 0]
        case "mixed":
            return _mixed_solve(
                matrix, jnp.broadcast_to(rhs, matrix.shape[:-1]), REFINEMENT_STEPS
            )
        case "float32":
            return _mixed_solve(matrix, jnp.broadcast_to(rhs, matrix.shape[:-1]), 0)
        case _:
            raise ValueError(f"unknown solver {solver!r}; known: {SOLVERS}")
