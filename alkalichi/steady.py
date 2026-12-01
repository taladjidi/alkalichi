"""Liouvillian assembly and trace-normalised steady-state solve in real coordinates x."""

import functools

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from jax import Array

from alkalichi.liouvillian import SuperOperators

SOLVERS = (
    "float64",
    "mixed",
)  # steady_state solvers: float64 LU, or float32 LU + refinement
REFINEMENT_STEPS = 2  # float64 residual corrections of the "mixed" solver; max rel chi error 2.7e-14 with 2, 4.4e-10 with 1 (-2 GHz Zeeman table, benchmarks/precision.py)


def assemble_liouvillian(
    sup: SuperOperators,
    line: str,
    detuning,
    rabi,
    self_broadening,
    transit,
    ground_relaxation,
) -> Array:
    """Assemble L = constant + Delta*detuning + Omega*rabi + Gamma_self*self + Gamma_t*transit + R_SE*ground.

    Args:
        sup: Superoperators of the basis.
        line: Driven line name.
        detuning: Delta, rad/s; scalar or array (batch).
        rabi: Omega, rad/s; scalar or array (batch).
        self_broadening: Gamma_self, rad/s.
        transit: Gamma_t, rad/s.
        ground_relaxation: R_SE, rad/s.

    Returns:
        Liouvillian of shape (..., n*n, n*n).
    """
    delta = jnp.asarray(detuning)[..., None, None]
    omega = jnp.asarray(rabi)[..., None, None]
    return jnp.asarray(
        sup.constant
        + delta * sup.detuning[line]
        + omega * sup.rabi[line]
        + self_broadening * sup.self_broadening[line]
        + transit * sup.transit
        + ground_relaxation * sup.ground_relaxation
    )


def _matvec(matrix, vector) -> Array:
    """Product matrix @ vector over any leading batch axes."""
    return jnp.einsum("...ij,...j->...i", matrix, vector)


def _float32_solve(factors, trans: int, vector) -> Array:
    """Solve with float32 LU factors, for a batch of vectors; the result has vector's dtype."""
    rhs = vector[..., None].astype(jnp.float32)
    return jsl.lu_solve(factors, rhs, trans)[..., 0].astype(vector.dtype)


def _refined_solve(factors, trans: int, matvec, rhs) -> Array:
    """Solve matvec(y) = rhs with float32 LU factors, then REFINEMENT_STEPS float64 corrections.

    Args:
        factors: (lu, pivots) of the float32 matrix, from jax.scipy.linalg.lu_factor.
        trans: 0 for the matrix, 1 for its transpose (custom_linear_solve transpose_solve).
        matvec: Float64 product with the matrix (or its transpose), for the residual.
        rhs: Right-hand side, float64.

    Returns:
        Float64 solution.
    """
    y = _float32_solve(factors, trans, rhs)
    for _ in range(REFINEMENT_STEPS):
        y = y + _float32_solve(factors, trans, rhs - matvec(y))
    return y


def _mixed_solve(matrix, rhs) -> Array:
    """Solve matrix x = rhs with a float32 LU and float64 iterative refinement.

    The LU is of stop_gradient(matrix): custom_linear_solve differentiates through the float64
    matvec (implicit function theorem), so every tangent and cotangent solve, at any order,
    reuses the same factors.
    """
    factors = jsl.lu_factor(jax.lax.stop_gradient(matrix).astype(jnp.float32))
    return jax.lax.custom_linear_solve(
        functools.partial(_matvec, matrix),
        rhs,
        solve=functools.partial(_refined_solve, factors, 0),
        transpose_solve=functools.partial(_refined_solve, factors, 1),
    )


def steady_state(liouvillian, source, trace_row, solver: str = "float64") -> Array:
    """Solve L x = -source with the trace condition trace_row . x = 1.

    Row 0 of L is replaced by trace_row, so the solve needs no branch on Gamma_t and is
    traceable and differentiable. The result is non-finite if the steady state is not unique,
    e.g. Gamma_t = 0 and R_SE = 0 with a dark ground level. There is no check in traced code.

    Args:
        liouvillian: L, shape (..., n*n, n*n).
        source: Gamma_t * thermal, shape (n*n,).
        trace_row: Trace row, shape (n*n,).
        solver: "float64" (LU in float64) or "mixed" (LU in float32, then REFINEMENT_STEPS
            float64 residual corrections; faster on GPU).

    Returns:
        Steady-state coordinates x, shape (..., n*n).

    Raises:
        ValueError: If solver is not in SOLVERS.
    """
    matrix = jnp.asarray(liouvillian).at[..., 0, :].set(trace_row)
    rhs = (-jnp.asarray(source)).at[..., 0].set(1.0)
    if solver == "float64":
        return jnp.linalg.solve(matrix, rhs[..., None])[..., 0]
    elif solver == "mixed":
        return _mixed_solve(matrix, jnp.broadcast_to(rhs, matrix.shape[:-1]))
    else:
        raise ValueError(f"unknown solver {solver!r}; known: {SOLVERS}")
