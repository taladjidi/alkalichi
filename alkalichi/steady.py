"""Liouvillian assembly and trace-normalised steady-state solve in real coordinates x."""

import jax.numpy as jnp
from jax import Array

from alkalichi.liouvillian import SuperOperators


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


def steady_state(liouvillian, source, trace_row) -> Array:
    """Solve L x = -source with the trace condition trace_row . x = 1.

    Row 0 of L is replaced by trace_row, so the solve needs no branch on Gamma_t and is
    traceable and differentiable. The result is non-finite if the steady state is not unique,
    e.g. Gamma_t = 0 and R_SE = 0 with a dark ground level. There is no check in traced code.

    Args:
        liouvillian: L, shape (..., n*n, n*n).
        source: Gamma_t * thermal, shape (n*n,).
        trace_row: Trace row, shape (n*n,).

    Returns:
        Steady-state coordinates x, shape (..., n*n).
    """
    matrix = jnp.asarray(liouvillian).at[..., 0, :].set(trace_row)
    rhs = (-jnp.asarray(source)).at[..., 0].set(1.0)
    return jnp.linalg.solve(matrix, rhs[..., None])[..., 0]
