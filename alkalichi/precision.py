"""Global precision of the chi pipeline: "float64" (default) or "float32", to test 32-bit runs."""

import contextlib
from collections.abc import Generator

PRECISIONS = ("float64", "float32")  # global precisions; see set_precision

_precision = "float64"


def set_precision(precision: str) -> None:
    """Set the precision the solver defaults follow; it is read when a computation is traced.

    "float64": the double-precision solvers (f64 on CPU and CUDA, df64 on Metal).
    "float32": every hot kernel in plain float32, with no refinement.
    The setting is process-wide and not thread-safe, like jax.config.

    Raises:
        ValueError: If precision is not in PRECISIONS.
    """
    global _precision
    if precision in PRECISIONS:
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
