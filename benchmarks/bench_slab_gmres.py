"""Operator calls per velocity class of one cold tier-2 slab, per GMRES preconditioner, as one JSON line.

Usage: uv run python benchmarks/bench_slab_gmres.py --window 64 --pixel 187.5e-6 [--tolerance 1e-6]
       uv run python benchmarks/bench_slab_gmres.py --radial 2048 --waist 1e-4 --power 0.56
The working point of bench_slab_stages.py (150 C, -2.5 GHz, default table; --full-table keeps the
8 ground populations) under a Gaussian beam of --power and --waist. Each velocity class is solved
alone from delta = 0 by chi_map's JAX GMRES (nonlocal_chi._solve, restart KRYLOV_DIMENSION, at
most MAX_RESTARTS cycles) with the right preconditioner M = (1 - tau S)^-1 per pixel at three
values of tau: "dwell" (chi_map's own, the dwell time of the beam) and "collision" (1 / gamma_c,
i.e. M = (1 - S / gamma_c)^-1). tau = 0 (M = 1) is not measured: solve_classes stops at
tolerance * tau * |drive| = 0, so it runs every restart (1242 calls per class, residual 0.0) and
measures nothing. The calls of a class are its operator
applications counted on the host: GMRES's initial residual and chi_map's final true residual
included. "residual" is the largest relative residual over the classes, so a class that did not
reach --tolerance shows there.
"""

import argparse
import json
import platform

import jax
import jax.numpy as jnp
import numpy as np
from alkalichi.ballistic import RadialGrid
from alkalichi.nonlocal_chi import (
    KRYLOV_DIMENSION,
    MAX_RESTARTS,
    SOLVE_TOLERANCE,
    _drive_norms,
    _solve as solve_classes,
)
from bench_slab_stages import (
    _CALLS,
    DETUNING,
    PIXEL,
    POWER,
    T_OWNER,
    WAIST,
    WINDOW,
    _counted,
    _medium,
    _slab,
    gaussian_intensity,
)
from jax import tree_util

PRECONDITIONERS = (
    "dwell",
    "collision",
)  # tau of M = (1 - tau S)^-1: chi_map's dwell time, 1 / gamma_c


def _arguments() -> argparse.Namespace:
    """Command-line arguments of the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--window", type=int, default=WINDOW, help="pixels per side of a plane window"
    )
    parser.add_argument("--pixel", type=float, default=PIXEL, help="plane pixel, m")
    parser.add_argument(
        "--radial",
        type=int,
        default=0,
        help="nodes of a radial grid instead of a plane window",
    )
    parser.add_argument("--power", type=float, default=POWER, help="beam power, W")
    parser.add_argument(
        "--waist", type=float, default=WAIST, help="1/e^2 intensity radius, m"
    )
    parser.add_argument(
        "--tolerance", type=float, default=SOLVE_TOLERANCE, help="relative residual"
    )
    parser.add_argument(
        "--full-table",
        action="store_true",
        help="keep all 8 ground populations (build_pumping_table use_reflection=False)",
    )
    return parser.parse_args()


def _beam(grid, power: float, waist: float) -> np.ndarray:
    """Gaussian beam 2 P / (pi w^2) exp(-2 r^2 / w^2) on the grid's window, W/m^2."""
    if isinstance(grid, RadialGrid):
        radius_squared = np.asarray(grid.r) ** 2
    else:
        radius_squared = grid.x[:, None] ** 2 + grid.y[None, :] ** 2
    return gaussian_intensity(radius_squared, power, waist)


def _class_calls(
    medium, slab, shapes, drive, tau: float, velocity: int, tolerance: float
):
    """Operator calls and relative residual of the cold solve of one velocity class."""
    generator, _, _, rhs, _ = slab
    window_shape, _, offset = shapes
    one = slice(velocity, velocity + 1)
    counted = tree_util.Partial(_counted, inner=medium.convolve)
    _CALLS[0] = 0
    _, residual = solve_classes(rhs[one], jnp.zeros_like(rhs[one]), tolerance, tau, drive[one], counted, medium.mask, generator[one],
                                jnp.asarray(medium.outside)[one], medium.transport.rate, window_shape, offset,
                                KRYLOV_DIMENSION, MAX_RESTARTS)  # fmt: skip
    jax.block_until_ready(residual)
    jax.effects_barrier()
    return _CALLS[0], float(residual)


def _preconditioner_calls(
    medium, slab, shapes, drive, tau: float, tolerance: float
) -> dict:
    """Calls of every velocity class and the largest residual, for one tau."""
    n_velocity = int(slab[3].shape[0])
    solves = [
        _class_calls(medium, slab, shapes, drive, tau, velocity, tolerance)
        for velocity in range(n_velocity)
    ]
    calls = [count for count, _ in solves]
    return {
        "calls": calls,
        "min": min(calls),
        "max": max(calls),
        "total": sum(calls),
        "residual": max(residual for _, residual in solves),
    }


def main() -> None:
    """Solve each class with each preconditioner and print the calls and the configuration."""
    args = _arguments()
    medium, _ = _medium(
        argparse.Namespace(
            radial=args.radial,
            window=args.window,
            pixel=args.pixel,
            dtype="float64",
            full_table=args.full_table,
        )
    )
    grid = medium.grid
    shapes = (grid.window_shape(), tuple(grid.box_shape), tuple(grid.offset))
    slab = _slab(medium, _beam(grid, args.power, args.waist), shapes)
    dwell = float(slab[4])
    window_shape, _, offset = shapes
    drive = _drive_norms(slab[0], jnp.asarray(medium.outside), jnp.asarray(medium.table.thermal), medium.mask,
                         window_shape, offset)  # fmt: skip
    taus = dict(zip(PRECONDITIONERS, (dwell, 1.0 / medium.transport.rate), strict=True))
    print(json.dumps({
        "machine": platform.machine(), "jax": jax.__version__, "temperature_k": T_OWNER, "detuning_hz": DETUNING,
        "power_w": args.power, "waist_m": args.waist, "radial_nodes": args.radial or None,
        "window": list(shapes[0]), "box": list(shapes[1]), "pixel_m": None if args.radial else args.pixel,
        "n_velocity": int(slab[3].shape[0]), "n_ground": int(slab[3].shape[1]), "restart": KRYLOV_DIMENSION,
        "max_restarts": MAX_RESTARTS, "tolerance": args.tolerance, "tau_s": taus,
        "preconditioners": {name: _preconditioner_calls(medium, slab, shapes, drive, tau, args.tolerance)
                            for name, tau in taus.items()},
    }))  # fmt: skip


if __name__ == "__main__":
    main()
