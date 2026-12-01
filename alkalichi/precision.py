"""Global precision of the chi pipeline: "float64" (default) or "float32", to test 32-bit runs."""

import contextlib
from collections.abc import Generator

import jax

PRECISIONS = ("float64", "float32")  # global precisions; see set_precision

_precision = "float64"


def set_precision(precision: str) -> None:
    """Set the precision the solver defaults follow; it is read when a computation is traced.

    "float64": float64-accurate solvers (f64 on CPU, df64 on GPU).
    "float32": plain float32 with no refinement (the LU in the JAX path; every hot kernel
    in the native ones). The setting is process-wide and not thread-safe, like jax.config;
    do not call it under a jax trace. A change clears every JAX cache (not AOT executables).

    Raises:
        ValueError: If precision is not in PRECISIONS.
    """
    global _precision
    if precision in PRECISIONS:
        if precision != _precision:
            jax.clear_caches()  # traced computations baked the old precision in
        else:
            pass  # same precision, nothing to clear
        _precision = precision
    else:
        raise ValueError(f"unknown precision {precision!r}; known: {PRECISIONS}")


def get_precision() -> str:
    """The current global precision, "float64" or "float32"."""
    return _precision


@contextlib.contextmanager
def using_precision(precision: str) -> Generator[None]:
    """Set the global precision inside a with block and restore the previous one on exit."""
    previous = _precision
    set_precision(precision)
    try:
        yield
    finally:
        set_precision(previous)
