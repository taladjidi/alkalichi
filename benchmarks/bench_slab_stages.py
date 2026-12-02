"""Stage times, flop and byte counts and peak memory of one tier-2 slab (chi_map), as one JSON line.

Usage: uv run python benchmarks/bench_slab_stages.py --window 256 --pixel 50e-6 [--backend cuda]
       uv run python benchmarks/bench_slab_stages.py --radial 2048
The slab is solved cold (delta = 0), then again at WARM_FACTOR of the power from the cold state,
as a z-march does. The stages are timed apart on one velocity class, warm, best of --repeats:
"matvec" is one preconditioned operator, "pass" one Gram-Schmidt pass of the jax GMRES against
its restart + 1 basis columns. The stages run alone on arrays that stay in cache, so their rates
are upper bounds on what the solve sees. "rest" is the solve minus its counted matvecs and window
inverses: the Gram-Schmidt passes (one or two per iteration), the reads and writes of basis
columns, the Givens updates, the products of the warm start and of the solution, and the loop.
The flop and byte counts are nominal (each array read or written once, a radix-2 transform).
The memory peaks are high-water marks of the process: the slab solve is the difference between
"peak_after_setup" and "peak_after_cold_solve".
"""

import argparse
import functools
import json
import math
import platform
import resource
import time

import jax
import jax.numpy as jnp
import numpy as np
from alkalichi.ballistic import RadialGrid, plane_grid, radial_grid
from alkalichi.nonlocal_chi import (
    KRYLOV_DIMENSION,
    MAX_RESTARTS,
    RESIDUAL_SLACK,
    SOLVE_TOLERANCE,
    _apply_pixels,
    _pixel_inverse,
    _preconditioned,
    _slab_data,
    _solve as solve_classes,
    default_transport,
    nonlocal_medium,
)
from alkalichi.pumping import build_pumping_table
from jax import tree_util

T_OWNER = 423.15  # K; owner 2026-12-01 (absorption-line fit)
WAIST = 2.23e-3  # m; 1/e^2 intensity radius, owner 2026-12-01
DETUNING = -2.5e9  # Hz from F2_F3p; owner working point 2026-12-02
POWER = 5.0  # W; owner working point 2026-12-02
PEAK = 2 * POWER / (math.pi * WAIST**2)  # W/m^2; on-axis intensity of the Gaussian beam
DECAY_AREA = WAIST**2 / 2  # m^2; I = PEAK exp(-r^2 / DECAY_AREA)
WINDOW = 128  # pixels per side of the default plane window
PIXEL = 100e-6  # m; default plane pixel, 22 per waist
REPEATS = 3  # timed calls per stage
WARM_FACTOR = 0.99  # power of the second slab over the first; about what a 0.5 mm slab absorbs near the entrance (1.5 % at alpha = 30 /m)
PLATFORMS = {
    "cpu": "cpu",
    "cuda": "cuda,cpu",
}  # jax_platforms per backend; jax.debug.callback needs a host device
DEVICE_PLATFORM = {
    "cpu": "cpu",
    "cuda": "gpu",
}  # platform of the first jax device per backend
RADIUS_MAX = 26e-3  # m; radial grid: cell radius 12.7 mm + 4 mean free paths (3.0 mm at 150 C) + margin
RSS_UNIT = {"Darwin": 1, "Linux": 1024}  # bytes per ru_maxrss unit (getrusage(2))
REAL_BYTES = {"float64": 8, "float32": 4}  # bytes per real number
GIGA = 1e9  # flops per GFLOP, bytes per GB
GIB = 2**30  # bytes per GiB, for the memory peaks
MS = 1e3  # ms per s
FMA = 2  # flops of one multiply-add
WINDOW_PRODUCTS = (
    2  # g x g products on the window in _apply_pixels: generator and outside
)
BOX_UPDATES = 4  # elementwise box operations of _operator beside the products: rate x, +, mask x, -
TRANSFORMS = 2  # transforms per convolution: forward and inverse
SWEEPS = (
    2  # basis sweeps of one Gram-Schmidt pass: the dot products and the combination
)
INVERSES = 1  # window-sized _pixel_inverse calls per class and solve; the one of the outside is a single matrix
PIXEL_COPIES = 3  # window arrays of g numbers moved by _apply_pixels beside the matrices: crop, correction, embed
FFT_FLOPS = 2.5  # real flops per point and per log2(points) of a real FFT: half of the 5 N log2 N of a radix-2 complex one (N/2 log2 N butterflies of 10 flops); nominal on a 5-smooth box
INVERSE_FLOPS = (
    8 / 3
)  # flops per g^3 of jnp.linalg.inv, solve(a, eye): LU 2/3 + two triangular solves of g columns, 1 each
_CALLS = [0]  # convolutions run by the counting solve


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
    parser.add_argument(
        "--backend", default="cpu", choices=sorted(PLATFORMS), help="JAX platform"
    )
    parser.add_argument(
        "--dtype",
        default="float64",
        choices=sorted(REAL_BYTES),
        help="float32 is an experiment: tier 2 is float64",
    )
    parser.add_argument("--repeats", type=int, default=REPEATS)
    return parser.parse_args()


def _best(function, *args, repeats: int) -> float:
    """Shortest wall time of function(*args) in s, after one untimed call that compiles it."""
    jax.block_until_ready(function(*args))
    seconds = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(function(*args))
        seconds.append(time.perf_counter() - start)
    return min(seconds)


def _tick(_) -> None:
    """Count one convolution."""
    _CALLS[0] += 1


def _counted(field, inner):
    """inner(field), reported to _tick each time it runs."""
    jax.debug.callback(_tick, field.ravel()[0])
    return inner(field)


def _project(basis, vector):
    """One classical Gram-Schmidt pass as jax GMRES does it: vector - basis (basis^T vector)."""
    return vector - basis @ jnp.einsum("...n,...->n", basis, vector)


def _medium(args: argparse.Namespace):
    """The medium and the Gaussian intensity on its window; the table is always built in float64."""
    table = build_pumping_table(T_OWNER, DETUNING)
    transport = default_transport(table)
    jax.config.update("jax_enable_x64", args.dtype == "float64")
    if args.radial:
        grid = radial_grid(args.radial, RADIUS_MAX)
        radius_squared = np.asarray(grid.r) ** 2
    else:
        x = (np.arange(args.window) - args.window / 2) * args.pixel
        grid = plane_grid(x, x, transport.cell_radius)
        radius_squared = x[:, None] ** 2 + x[None, :] ** 2
    return nonlocal_medium(grid, table, transport), PEAK * np.exp(
        -radius_squared / DECAY_AREA
    )


def _slab(medium, intensity, shapes):
    """_slab_data of the medium for one intensity map."""
    table = medium.table
    return _slab_data(
        jnp.asarray(intensity), jnp.asarray(table.intensities), jnp.asarray(table.generator), jnp.asarray(table.readout),
        jnp.asarray(table.trace), jnp.asarray(table.thermal), medium.convolve, medium.mask, medium.weight, *shapes,
    )  # fmt: skip


def _solve(medium, slab, initial, convolve, shapes):
    """The linear solve of chi_map with its defaults, for a given convolution."""
    generator, _, _, rhs, tau = slab
    window_shape, _, offset = shapes
    return solve_classes(rhs, initial, SOLVE_TOLERANCE, tau, convolve, medium.mask, generator, jnp.asarray(medium.outside),
                         medium.transport.rate, window_shape, offset, KRYLOV_DIMENSION, MAX_RESTARTS)  # fmt: skip


def _counted_calls(medium, slab, initial, shapes) -> int:
    """Convolutions of one solve: every operator application of every class."""
    _CALLS[0] = 0
    jax.block_until_ready(
        _solve(
            medium,
            slab,
            initial,
            tree_util.Partial(_counted, inner=medium.convolve),
            shapes,
        )
    )
    jax.effects_barrier()
    return _CALLS[0]


def _stage_times(medium, slab, shapes, repeats: int) -> dict[str, float]:
    """Seconds of each stage on one velocity class."""
    generator, _, _, rhs, tau = slab
    window_shape, _, offset = shapes
    one, field, outside = generator[:1], rhs[:1], jnp.asarray(medium.outside)[:1]
    inverse = jax.jit(_pixel_inverse)
    pixels = jax.jit(
        functools.partial(_apply_pixels, window_shape=window_shape, offset=offset)
    )
    matvec = jax.jit(
        functools.partial(_preconditioned, window_shape=window_shape, offset=offset)
    )
    operator = {"convolve": medium.convolve, "mask": medium.mask, "generator": one, "outside": outside,
                "rate": medium.transport.rate}  # fmt: skip
    preconditioner, preconditioner_outside = inverse(one, tau), inverse(outside, tau)
    basis = jnp.broadcast_to(field[..., None], (*field.shape, KRYLOV_DIMENSION + 1)) + 0
    return {
        "inverse": _best(inverse, one, tau, repeats=repeats),
        "convolve": _best(jax.jit(medium.convolve), field, repeats=repeats),
        "pixels": _best(pixels, one, outside, field, repeats=repeats),
        "matvec": _best(functools.partial(matvec, **operator), field, preconditioner, preconditioner_outside, repeats=repeats),
        "pass": _best(jax.jit(_project), basis, field, repeats=repeats),
    }  # fmt: skip


def _convolve_counts(grid, n_ground: int, convolve) -> tuple[float, float]:
    """Flops and numbers moved by one convolution of n_ground fields."""
    box = math.prod(grid.box_shape)
    if isinstance(grid, RadialGrid):  # every stored factor read once and multiplied
        stored = sum(
            leaf.size for leaf in tree_util.tree_leaves(convolve.keywords["matrix"])
        )
        flops = FMA * n_ground * stored
        moved = stored + FMA * n_ground * box
    else:
        flops = n_ground * (TRANSFORMS * FFT_FLOPS * box * math.log2(box) + box)
        moved = TRANSFORMS * FMA * n_ground * box
    return flops, moved


def _counts(grid, n_ground: int, columns: int, convolve) -> dict[str, dict[str, float]]:
    """Flops and numbers moved (each array read or written once) of each stage on one class.

    With g = n_ground, W window nodes, B box nodes and K = columns of the Krylov basis: pixels is
    WINDOW_PRODUCTS g x g products on the window and one on the box; a matvec is two of them, a
    convolution and BOX_UPDATES box updates; a pass is K dot products and a K-term combination.
    """
    window, box = math.prod(grid.window_shape()), math.prod(grid.box_shape)
    convolve, convolve_moved = _convolve_counts(grid, n_ground, convolve)
    pixels = (
        FMA * n_ground**2 * (WINDOW_PRODUCTS * window + box) + FMA * n_ground * window
    )
    pixels_moved = (
        n_ground**2 * window + FMA * n_ground * box + PIXEL_COPIES * n_ground * window
    )
    return {
        "inverse": {"flops": INVERSE_FLOPS * n_ground**3 * window, "moved": FMA * n_ground**2 * window},
        "convolve": {"flops": convolve, "moved": convolve_moved},
        "pixels": {"flops": pixels, "moved": pixels_moved},
        "matvec": {"flops": FMA * pixels + convolve + BOX_UPDATES * n_ground * box,
                   "moved": FMA * pixels_moved + convolve_moved + BOX_UPDATES * n_ground * box},
        "pass": {"flops": (SWEEPS * FMA * columns + 1) * n_ground * box, "moved": SWEEPS * (columns + 1) * n_ground * box},
    }  # fmt: skip


def _significant(value: float) -> float:
    """Value to four significant digits, for the JSON line."""
    return float(f"{value:.4g}")


def _peak_bytes() -> dict[str, float | None]:
    """Peak host RSS and peak device memory in use since the process started, GiB (None: no device figure)."""
    stats = jax.local_devices()[0].memory_stats()
    host = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * RSS_UNIT[platform.system()]
    )
    device = None if stats is None else _significant(stats["peak_bytes_in_use"] / GIB)
    return {"host_gib": _significant(host / GIB), "device_gib": device}


def _rates(
    times: dict[str, float], counts: dict[str, dict[str, float]], real_bytes: int
) -> dict[str, dict[str, float]]:
    """ms, GFLOP/s and GB/s of each stage."""
    return {
        name: {
            "ms": _significant(MS * seconds),
            "gflops": _significant(counts[name]["flops"] / seconds / GIGA),
            "gb_per_s": _significant(real_bytes * counts[name]["moved"] / seconds / GIGA),
        }
        for name, seconds in times.items()
    }  # fmt: skip


def _timed_solve(medium, slab, initial, shapes, repeats: int) -> dict[str, float]:
    """Wall time of the whole solve, its operator count and residual."""
    seconds = _best(
        _solve, medium, slab, initial, medium.convolve, shapes, repeats=repeats
    )
    _, residual = _solve(medium, slab, initial, medium.convolve, shapes)
    return {"s": _significant(seconds), "operator_calls": _counted_calls(medium, slab, initial, shapes),
            "residual": float(residual)}  # fmt: skip


def _split(
    solve: dict[str, float], times: dict[str, float], n_velocity: int
) -> dict[str, float]:
    """The solve with its time outside the counted matvecs and inverses, and its calls per class."""
    counted = (
        solve["operator_calls"] * times["matvec"]
        + INVERSES * n_velocity * times["inverse"]
    )
    return {**solve, "rest_s": _significant(solve["s"] - counted),
            "calls_per_class": _significant(solve["operator_calls"] / n_velocity)}  # fmt: skip


def main() -> None:
    """Time the slab solve and its stages and print them with the configuration."""
    args = _arguments()
    jax.config.update("jax_platforms", PLATFORMS[args.backend])
    medium, intensity = _medium(args)
    grid = medium.grid
    shapes = (grid.window_shape(), tuple(grid.box_shape), tuple(grid.offset))
    slab = _slab(medium, intensity, shapes)
    assert jax.local_devices()[0].platform == DEVICE_PLATFORM[args.backend], (
        jax.local_devices()
    )
    n_velocity, n_ground = (int(n) for n in slab[3].shape[:2])
    after_setup = _peak_bytes()
    cold = _timed_solve(medium, slab, jnp.zeros_like(slab[3]), shapes, args.repeats)
    after_solve = _peak_bytes()
    state, _ = _solve(medium, slab, jnp.zeros_like(slab[3]), medium.convolve, shapes)
    warm = _timed_solve(
        medium,
        _slab(medium, WARM_FACTOR * intensity, shapes),
        state,
        shapes,
        args.repeats,
    )
    assert (
        max(cold["residual"], warm["residual"]) <= RESIDUAL_SLACK * SOLVE_TOLERANCE
    ), (cold, warm)
    times = _stage_times(medium, slab, shapes, args.repeats)
    print(json.dumps({
        "machine": platform.machine(), "backend": args.backend, "device": str(jax.local_devices()[0]), "jax": jax.__version__,
        "dtype": str(slab[3].dtype), "window": list(shapes[0]), "box": list(shapes[1]), "pixel_m": None if args.radial else args.pixel,
        "n_velocity": n_velocity, "n_ground": n_ground, "restart": KRYLOV_DIMENSION, "power_w": POWER, "detuning_hz": DETUNING,
        "slab_data_ms": _significant(MS * _best(_slab, medium, intensity, shapes, repeats=args.repeats)),
        "cold": _split(cold, times, n_velocity), "warm": _split(warm, times, n_velocity),
        "stages_one_class": _rates(times, _counts(grid, n_ground, KRYLOV_DIMENSION + 1, medium.convolve), REAL_BYTES[args.dtype]),
        "peak_after_setup": after_setup, "peak_after_cold_solve": after_solve,
    }))  # fmt: skip


if __name__ == "__main__":
    main()
