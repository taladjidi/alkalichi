"""Liouvillian assembly and trace-normalised steady-state solve in real coordinates x."""

import functools

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from jax import Array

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


def assemble_liouvillian(
    sup: SuperOperators,
    line: str,
    detuning,
    rabi,
    self_broadening,
    transit,
    ground_relaxation,
    trapping=0.0,
) -> Array:
    """Assemble L = constant + Delta*detuning + Omega*rabi + Gamma_self*self + Gamma_t*transit + R_SE*ground + R_trap*trapping.

    The trapping term is added last, so R_trap = 0 gives the same L bit for bit as without it.

    Args:
        sup: Superoperators of the basis.
        line: Driven line name.
        detuning: Delta, rad/s; scalar or array (batch).
        rabi: Omega, rad/s; scalar or array (batch).
        self_broadening: Gamma_self, rad/s.
        transit: Gamma_t, rad/s.
        ground_relaxation: R_SE, rad/s.
        trapping: R_trap, s^-1, on the driven line (liouvillian.trapping_complex); 0 is off.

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
        + trapping * sup.trapping[line]
    )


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
        solver = "float32" if get_precision() == "float32" else "float64"
    else:
        pass
    if solver == "float64":
        return jnp.linalg.solve(matrix, rhs[..., None])[..., 0]
    elif solver == "mixed":
        return _mixed_solve(
            matrix, jnp.broadcast_to(rhs, matrix.shape[:-1]), REFINEMENT_STEPS
        )
    elif solver == "float32":
        return _mixed_solve(matrix, jnp.broadcast_to(rhs, matrix.shape[:-1]), 0)
    else:
        raise ValueError(f"unknown solver {solver!r}; known: {SOLVERS}")
