"""Stage times, flop and byte counts and peak memory of one tier-2 slab (chi_map), as one JSON line.

Usage: uv run python benchmarks/bench_slab_stages.py --window 256 --pixel 50e-6 [--backend cuda]
       uv run python benchmarks/bench_slab_stages.py --radial 2048
       uv run python benchmarks/bench_slab_stages.py --window 512 --pixel 25e-6 --method native
--full-table keeps the 8 ground populations the table reduces to 5 by default (n_ground).
--tolerance is the relative residual of every solve (default chi_map's SOLVE_TOLERANCE); the
JSON line records it.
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

--method native times chi_map's native solve (alkalichi.native.slab_solve) instead, without
building any JAX array of the box: wall s cold and warm (best of --repeats), operator calls, the
solver's stage ms, and the bandwidth of the operator (stage bytes of bench_slab_native.py, per
call) and of the vector sweeps (bytes the library counts) against --ceiling. --method cuda
does the same with the CUDA library (alkalichi.cuda.slab_solve): stage ms are GPU ms, the
device memory is polled with cudaMemGetInfo (CUDART) in untimed solves, the slab's and the
peaks of a cold solve and of a warm one with its input held, against their closed forms, and
the CPU-only fields (threads, call bytes, operator and solve bandwidths, ceiling, host memory
closed form) are null.
"""

import argparse
import ctypes
import functools
import json
import math
import os
import pathlib
import platform
import resource
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np
from alkalichi import (
    cuda,
    metal,
    native,
    slab as slab_module,
)
from alkalichi.ballistic import RadialGrid, plane_grid, radial_grid
from alkalichi.nonlocal_chi import (
    METHODS,
    SOLVE_TOLERANCE,
    default_transport,
    nonlocal_medium,
)
from alkalichi.pumping import build_pumping_table
from alkalichi.slab import (
    KRYLOV_DIMENSION,
    MAX_RESTARTS,
    RESIDUAL_SLACK,
    _apply_pixels,
    _drive_norms,
    _pixel_inverse,
    _preconditioned,
    _slab_data,
    _solve as solve_classes,
)
from jax import tree_util
from reference_common import T_OWNER, WAIST

DETUNING = -2.5e9  # Hz from F2_F3p; owner working point 2026-12-02
POWER = 5.0  # W; owner working point 2026-12-02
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
RADIUS_MAX = 26e-3  # m; radial grid, beyond the cell wall (12.7 mm)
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
CEILING = (
    172.0  # GB/s; Mac f64 triad on 16 threads (benchmarks/README.md "Machines", peak.c)
)
REAL, COMPLEX, INDEX = 8, 16, 4  # bytes of a double, an fftw_complex, an int32
SINGLE = 4  # bytes of a float
NATIVE_STAGES = (
    "rows",
    "columns",
    "update",
    "sweeps",
    "setup",
    "readout",
)  # AK_SLAB_SOLVE_STAGES, backend.h
CUDA_STAGES = (
    "pump",
    "convolve",
    "drain",
    "sweeps",
    "setup",
    "readout",
)  # AK_SLAB_SOLVE_STAGES of the CUDA library: STAGE_PUMP, _CONVOLVE, _DRAIN (native/cuda/slab.h)
METAL_STAGES = (
    "gpu",
    "host",
    "checks",
    "exposed",
    "setup",
    "readout",
)  # AK_SLAB_SOLVE_STAGES of the Metal library (native/include/alkalichi/metal.h)
STAGE_NAMES = {
    "native": NATIVE_STAGES,
    "cuda": CUDA_STAGES,
    "metal": METAL_STAGES,
}  # stage_ms labels per library
CUDA_EXTRA_VECTORS = 3  # g P vectors of a CUDA solve beside the restart + 1 basis ones: EXTRA_VECTORS, native/cuda/solve.cu
NATIVE_START_BYTES = (
    8 + 4 * 2
)  # per g P, plane slab, native: a float64 start and START_ORDER = 2 float32 differences (native/cpu/class_starts.h); this benchmark's media have one beam (two: order 1)
CUDA_START_BYTES = (
    4 + 4 * 2
)  # per g P, plane slab, cuda (mixed): a float32 start and START_ORDER = 2 float32 differences
MAX_RESTART = 4096  # AK_SLAB_MAX_RESTART, native/include/alkalichi/backend.h
RADIAL_RESTART = 32  # longest Krylov cycle, native/cpu/radial_control.h
CUDART = (
    pathlib.Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    / "lib64"
    / "libcudart.so"
)  # CUDA runtime for cudaMemGetInfo; CUDA_HOME, else the toolkit's default prefix
POLL_S = 5e-4  # s between two cudaMemGetInfo of a device peak; a solve's arrays live for seconds
MIB = 2**20  # bytes per MiB, for the device memory
_CALLS = [0]  # convolutions run by the counting solve


def add_medium_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the grid, table and solver options shared by the slab benchmarks."""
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
        "--full-table",
        action="store_true",
        help="keep all 8 ground populations (build_pumping_table use_reflection=False)",
    )
    parser.add_argument(
        "--tolerance", type=float, default=SOLVE_TOLERANCE, help="relative residual"
    )


def _arguments() -> argparse.Namespace:
    """Command-line arguments of the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_medium_arguments(parser)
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
    parser.add_argument(
        "--method",
        default="jax",
        choices=[
            m for m in METHODS if m != "metal"
        ],  # metal: bench_slab_march.py (its stage_ms are not these passes)
        help="chi_map solver",
    )
    parser.add_argument("--threads", type=int, default=native.N_THREADS)
    parser.add_argument(
        "--restart",
        type=int,
        default=KRYLOV_DIMENSION,
        help="GMRES restart of the library methods (jax path keeps KRYLOV_DIMENSION)",
    )
    parser.add_argument(
        "--ceiling", type=float, default=CEILING, help="memory bandwidth, GB/s"
    )
    args = parser.parse_args()
    if args.method != "jax":  # the jax path ignores --restart (KRYLOV_DIMENSION)
        if not 1 <= args.restart <= MAX_RESTART:
            parser.error(f"--restart must be in [1, {MAX_RESTART}]")
        if args.radial and args.restart > RADIAL_RESTART:
            parser.error(f"--restart must be at most {RADIAL_RESTART} on a radial slab")
    return args


def best_seconds(
    function, *args, repeats: int, warmup: bool = True, block: bool = True
) -> float:
    """Shortest wall time of function(*args) in s over repeats calls.

    warmup runs one untimed call first (it compiles); block waits for the JAX result inside the timing.
    """
    finish = jax.block_until_ready if block else _identity
    if warmup:
        finish(function(*args))
    seconds = []
    for _ in range(repeats):
        start = time.perf_counter()
        finish(function(*args))
        seconds.append(time.perf_counter() - start)
    return min(seconds)


def _identity(value):
    return value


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


def _medium(
    window: int,
    pixel: float,
    *,
    radial: int = 0,
    full_table: bool = False,
    dtype: str = "float64",
):
    """The medium and the Gaussian intensity on its window; the table is always built in float64."""
    table = build_pumping_table(T_OWNER, DETUNING, use_reflection=not full_table)
    transport = default_transport(table)
    jax.config.update("jax_enable_x64", dtype == "float64")
    if radial:
        grid = radial_grid(radial, RADIUS_MAX)
    else:
        x = (np.arange(window) - window / 2) * pixel
        grid = plane_grid(x, x, transport.cell_radius)
    return nonlocal_medium(grid, table, transport), _beam(grid, POWER, WAIST)


def _slab(medium, intensity, shapes):
    """_slab_data of the medium for one intensity map."""
    table = medium.table
    return _slab_data(
        jnp.asarray(intensity), jnp.asarray(table.intensities), jnp.asarray(table.generator), jnp.asarray(table.readout),
        jnp.asarray(table.trace), jnp.asarray(table.thermal), medium.convolve, medium.mask, medium.weight, *shapes,
    )  # fmt: skip


def _solve(medium, slab, initial, convolve, shapes, tolerance: float):
    """The linear solve of chi_map to the relative residual tolerance, for a given convolution."""
    generator, _, _, rhs, tau, pixel_drive = slab
    window_shape, _, offset = shapes
    drive = _drive_norms(pixel_drive, medium.mask, window_shape, offset)
    return solve_classes(rhs, initial, tolerance, tau, drive, convolve, medium.mask, generator, jnp.asarray(medium.outside),
                         medium.transport.rate, window_shape, offset, KRYLOV_DIMENSION, MAX_RESTARTS)  # fmt: skip


def _counted_calls(medium, slab, initial, shapes, tolerance: float) -> int:
    """Convolutions of one solve: every operator application of every class."""
    _CALLS[0] = 0
    jax.block_until_ready(
        _solve(
            medium,
            slab,
            initial,
            tree_util.Partial(_counted, inner=medium.convolve),
            shapes,
            tolerance,
        )
    )
    jax.effects_barrier()
    return _CALLS[0]


def _stage_times(medium, slab, shapes, repeats: int) -> dict[str, float]:
    """Seconds of each stage on one velocity class."""
    generator, _, _, rhs, tau, _ = slab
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
        "inverse": best_seconds(inverse, one, tau, repeats=repeats),
        "convolve": best_seconds(jax.jit(medium.convolve), field, repeats=repeats),
        "pixels": best_seconds(pixels, one, outside, field, repeats=repeats),
        "matvec": best_seconds(functools.partial(matvec, **operator), field, preconditioner, preconditioner_outside, repeats=repeats),
        "pass": best_seconds(jax.jit(_project), basis, field, repeats=repeats),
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


def peak_rss_bytes() -> int:
    """Peak resident set size of the process, bytes."""
    return (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * RSS_UNIT[platform.system()]
    )


def chi_error(chi, reference, chi_zero) -> float:
    """Max |chi - reference| / max |reference - chi_zero|."""
    reference = np.asarray(reference)
    return float(
        np.abs(np.asarray(chi) - reference).max() / np.abs(reference - chi_zero).max()
    )


def gaussian_intensity(r_squared, power: float, waist: float):
    """Gaussian beam intensity 2 P / (pi w^2) exp(-2 r^2 / w^2), W/m^2, at r^2 (m^2)."""
    return 2 * power / (math.pi * waist**2) * np.exp(-2 * r_squared / waist**2)


def _beam(grid, power: float, waist: float) -> np.ndarray:
    """Gaussian beam 2 P / (pi w^2) exp(-2 r^2 / w^2) on the grid's window, W/m^2."""
    if isinstance(grid, RadialGrid):
        radius_squared = np.asarray(grid.r) ** 2
    else:
        radius_squared = grid.x[:, None] ** 2 + grid.y[None, :] ** 2
    return gaussian_intensity(radius_squared, power, waist)


def _peak_bytes() -> dict[str, float | None]:
    """Peak host RSS and peak device memory in use since the process started, GiB (None: no device figure)."""
    stats = jax.local_devices()[0].memory_stats()
    device = None if stats is None else _significant(stats["peak_bytes_in_use"] / GIB)
    return {"host_gib": _significant(peak_rss_bytes() / GIB), "device_gib": device}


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


def _timed_solve(
    medium, slab, initial, shapes, args: argparse.Namespace
) -> dict[str, float]:
    """Wall time of the whole solve (best of args.repeats), its operator count and residual."""
    solve = (medium, slab, initial, medium.convolve, shapes, args.tolerance)
    seconds = best_seconds(_solve, *solve, repeats=args.repeats)
    _, residual = _solve(*solve)
    return {"s": _significant(seconds), "operator_calls": _counted_calls(medium, slab, initial, shapes, args.tolerance),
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


def lit_rows(mask) -> int:
    """Box rows from the mask's first to its last: those of the native slab's spectrum."""
    rows = np.flatnonzero(np.asarray(mask).any(axis=1))
    return int(rows[-1] - rows[0]) + 1


def stage_bytes(
    n_ground: int, box: tuple[int, int], rows: int, pixels: int, window: int
) -> list[int]:
    """Nominal bytes of the three passes of one native operator call (bench_slab_native.py)."""
    spectrum = n_ground * rows * (box[1] // 2 + 1)
    tables = (INDEX + REAL) * window
    return [
        REAL * n_ground * pixels + COMPLEX * spectrum + tables,
        2 * COMPLEX * spectrum + REAL * box[0] * (box[1] // 2 + 1),
        COMPLEX * spectrum + 2 * REAL * n_ground * pixels + tables,
    ]


def _native_solve(
    medium,
    intensity,
    initial,
    method: str,
    threads: int,
    tolerance: float = SOLVE_TOLERANCE,
    *,
    restart: int = KRYLOV_DIMENSION,
) -> native.SlabSolution:
    """chi_map's solve of library method, with the counts and stage times chi_map drops.

    Args:
        medium: A plane medium.
        intensity: I on its window, W/m^2.
        initial: Packed start (host or device array, or a metal.Start), or None for cold.
        method: "native", "cuda" or "metal".
        threads: Pool size of "native" and "metal" (host passes, float64 checks); unused by "cuda".
        tolerance: Relative residual of the solve.
        restart: GMRES restart length.

    Returns:
        The library's SlabSolution.
    """
    reduced = slab_module._window(medium, method, tolerance)
    arguments = (
        slab_module._slab(medium, method, reduced), intensity, *slab_module._slab_tables(medium, reduced),
        slab_module._solve_tolerance(reduced, tolerance, slab_module.WINDOW_SHARE), restart,
        MAX_RESTARTS, initial,
    )  # fmt: skip
    match method:
        case "cuda":
            return cuda.slab_solve(*arguments)
        case "metal":
            return metal.slab_solve(*arguments, threads)
        case _:
            return native.slab_solve(*arguments, threads)


def _native_timed(
    medium, intensity, initial, args
) -> tuple[native.SlabSolution, float]:
    """The solution of the fastest of --repeats native solves and its wall s (keeps one other)."""
    best, best_s = None, math.inf
    for _ in range(args.repeats):
        start = time.perf_counter()
        solution = _native_solve(
            medium,
            intensity,
            initial,
            args.method,
            args.threads,
            args.tolerance,
            restart=args.restart,
        )
        seconds = time.perf_counter() - start
        if seconds < best_s:
            best, best_s = solution, seconds
        else:
            del (
                solution
            )  # a slower run: free its deviation before the next solve allocates one
    assert best is not None, "--repeats must be at least 1"
    return best, best_s


def _native_summary(
    solution: native.SlabSolution,
    seconds: float,
    call_bytes: int | None,
    ceiling: float,
    stages: tuple[str, ...],
) -> dict:
    """Wall s, calls, residual, stage ms and bandwidths of one library solve.

    Args:
        solution: The solve's SlabSolution.
        seconds: Its wall time.
        call_bytes: Nominal bytes of one CPU operator call, or None (CUDA): the operator, solve
            and ceiling figures are then null.
        ceiling: Memory bandwidth, GB/s.
        stages: Labels of solution.stage_ms (STAGE_NAMES).

    Returns:
        The JSON fields of the solve.
    """
    sweeps_rate = solution.sweep_bytes / (solution.stage_ms[3] / MS) / GIGA
    summary = {
        "s": _significant(seconds), "operator_calls": solution.operator_calls, "residual": solution.residual,
        "stage_ms": dict(zip(stages, (_significant(x) for x in solution.stage_ms), strict=True)),
        "sweeps_gb_s": _significant(sweeps_rate),
    }  # fmt: skip
    if call_bytes is None:
        return {
            **summary,
            "operator_gb_s": None,
            "solve_gb_s": None,
            "ceiling_share": None,
        }
    else:
        operator_s = solution.stage_ms[:3].sum() / MS
        operator_rate = solution.operator_calls * call_bytes / operator_s / GIGA
        total_rate = (
            (solution.operator_calls * call_bytes + solution.sweep_bytes)
            / seconds
            / GIGA
        )
    return {
        **summary,
        "operator_gb_s": _significant(operator_rate),
        "solve_gb_s": _significant(total_rate),
        "ceiling_share": _significant(total_rate / ceiling),
    }


def _native_memory_gib(
    box: tuple[int, int],
    packed_shape: tuple[int, int, int],
    threads: int,
    restart: int = KRYLOV_DIMENSION,
) -> float:
    """Closed form of the native solve's memory beside the medium, GiB.

    The Krylov mapping (restart + 1 float32 and 3 float64 vectors of g P), the output
    deviation (V g P), the class starts (NATIVE_START_BYTES per g P), the spectrum (g Bx H complex) and the per-thread scratch (g rows of
    By, a band of 8 x Bx complex), on the solved slab's box. An upper bound: the mapping's pages past the deepest
    Arnoldi cycle stay untouched.
    """
    n_velocity, n_ground, pixels = packed_shape
    box_x, box_y = box
    basis = (restart + 1) * REAL_BYTES["float32"]
    vectors = (basis + (3 + n_velocity) * REAL + NATIVE_START_BYTES) * n_ground * pixels
    spectrum = n_ground * box_x * (box_y // 2 + 1) * COMPLEX
    scratch = threads * (n_ground * box_y * REAL + 8 * box_x * COMPLEX)
    return _significant((vectors + spectrum + scratch) / GIB)


@functools.cache
def _cudart() -> ctypes.CDLL:
    """The CUDA runtime at CUDART, loaded once."""
    return ctypes.CDLL(str(CUDART))


def _gpu_used() -> int:
    """Device bytes in use (total - free of cudaMemGetInfo), all processes."""
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    status = _cudart().cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total))
    if status != 0:
        raise RuntimeError(f"cudaMemGetInfo failed with cudaError {status}")
    else:
        return total.value - free.value


class GpuPeak:
    """Context manager: the largest _gpu_used() while it is open, polled every POLL_S.

    Attributes:
        peak: Largest bytes in use seen.
    """

    def __enter__(self) -> "GpuPeak":
        """Start polling."""
        self.peak = _gpu_used()
        self._open = True
        self._thread = threading.Thread(target=self._poll)
        self._thread.start()
        return self

    def _poll(self) -> None:
        """Record the bytes in use until __exit__."""
        while self._open:
            self.peak = max(self.peak, _gpu_used())
            time.sleep(POLL_S)

    def __exit__(self, *exception) -> None:
        """Stop polling."""
        self._open = False
        self._thread.join()


def _gpu_memory(
    medium, intensity, before: int, tolerance: float, restart: int = KRYLOV_DIMENSION
) -> dict[str, float]:
    """Device MiB of the CUDA slab and of an untimed cold and warm solve, with closed forms.

    Args:
        medium: A plane medium whose CUDA slab exists.
        intensity: The cold slab's intensity; the warm one is WARM_FACTOR of it.
        before: _gpu_used() before the slab was created.
        tolerance: Relative residual of both solves.
        restart: GMRES restart length of both solves.

    Returns:
        "slab" (after creation - before), "cold_peak" and "warm_peak_with_input" (above the
        slab), and their closed forms: the float64 deviation V g P, the restart + 1 +
        CUDA_EXTRA_VECTORS float32 vectors of g P and, on a plane slab, the class starts
        (CUDA_START_BYTES per g P), plus one more deviation held warm.
    """
    after_slab = _gpu_used()
    with GpuPeak() as cold_peak:
        cold = _native_solve(
            medium, intensity, None, "cuda", 0, tolerance, restart=restart
        )
    with GpuPeak() as warm_peak:
        _native_solve(
            medium,
            WARM_FACTOR * intensity,
            cold.deviation,
            "cuda",
            0,
            tolerance,
            restart=restart,
        )
    n_velocity, n_ground, pixels = cold.deviation.shape
    vector = n_ground * pixels * REAL
    basis = (restart + 1 + CUDA_EXTRA_VECTORS) * SINGLE
    cold_form = n_ground * pixels * (n_velocity * REAL + basis)
    if not isinstance(medium.grid, RadialGrid):
        cold_form += CUDA_START_BYTES * n_ground * pixels
    return {
        "slab": _significant((after_slab - before) / MIB),
        "cold_peak": _significant((cold_peak.peak - after_slab) / MIB),
        "warm_peak_with_input": _significant((warm_peak.peak - after_slab) / MIB),
        "cold_closed_form": _significant(cold_form / MIB),
        "warm_closed_form": _significant((cold_form + n_velocity * vector) / MIB),
    }


def _native_main(args: argparse.Namespace) -> None:
    """Time chi_map's native solve cold and warm and print one JSON line."""
    medium, intensity = _medium(
        args.window,
        args.pixel,
        radial=args.radial,
        full_table=args.full_table,
        dtype=args.dtype,
    )
    intensity = slab_module._on_rows(
        medium, np.asarray(intensity)
    )  # a radial slab's layout
    grid = medium.grid
    window_shape = grid.window_shape()
    on_gpu = args.method == "cuda"
    before = _gpu_used() if on_gpu else 0
    reduced = slab_module._window(medium, args.method, args.tolerance)
    slab_module._slab(medium, args.method, reduced)
    # the slab solved: the cell's, or the window's alone
    mask = medium.mask if reduced is None else reduced.mask
    box_shape = tuple(grid.box_shape if reduced is None else mask.shape)
    gpu_mib = (
        _gpu_memory(medium, intensity, before, args.tolerance, args.restart)
        if on_gpu
        else None
    )
    after_setup = _peak_bytes()
    cold, cold_s = _native_timed(medium, intensity, None, args)
    after_solve = _peak_bytes()
    warm, warm_s = _native_timed(medium, WARM_FACTOR * intensity, cold.deviation, args)
    assert max(cold.residual, warm.residual) <= RESIDUAL_SLACK * args.tolerance, (
        cold,
        warm,
    )
    shape = cold.deviation.shape
    call_bytes = (
        None
        if on_gpu or args.radial  # plane FFT byte model
        else sum(
            stage_bytes(
                shape[1],
                box_shape,
                lit_rows(mask),
                shape[2],
                math.prod(window_shape),
            )
        )
    )
    stages = STAGE_NAMES[args.method]
    print(json.dumps({
        "method": args.method, "machine": platform.machine(), "system": platform.system(), "cpu_count": os.cpu_count(),
        "threads": None if on_gpu else args.threads, "load_average": [_significant(x) for x in os.getloadavg()],
        "window": list(window_shape), "box": list(box_shape), "whole_cell": reduced is None, "pixel_m": args.pixel, "pixels": shape[2],
        "n_velocity": shape[0], "n_ground": shape[1], "restart": args.restart, "tolerance": args.tolerance,
        "power_w": POWER, "detuning_hz": DETUNING, "tau_s": cold.tau, "call_bytes": call_bytes,
        "ceiling_gb_s": None if on_gpu else args.ceiling,
        "cold": _native_summary(cold, cold_s, call_bytes, args.ceiling, stages),
        "warm": _native_summary(warm, warm_s, call_bytes, args.ceiling, stages),
        "peak_after_setup": after_setup, "peak_after_cold_solve": after_solve,
        "memory_closed_form_gib": None if on_gpu or args.radial else _native_memory_gib(box_shape, shape, args.threads, args.restart),
        "gpu_mib": gpu_mib,
    }))  # fmt: skip


def main() -> None:
    """Time the slab solve and its stages and print them with the configuration."""
    args = _arguments()
    jax.config.update("jax_platforms", PLATFORMS[args.backend])
    if args.method != "jax":
        _native_main(args)
        return
    medium, intensity = _medium(
        args.window,
        args.pixel,
        radial=args.radial,
        full_table=args.full_table,
        dtype=args.dtype,
    )
    grid = medium.grid
    shapes = (grid.window_shape(), tuple(grid.box_shape), tuple(grid.offset))
    slab = _slab(medium, intensity, shapes)
    assert jax.local_devices()[0].platform == DEVICE_PLATFORM[args.backend], (
        jax.local_devices()
    )
    n_velocity, n_ground = (int(n) for n in slab[3].shape[:2])
    after_setup = _peak_bytes()
    cold = _timed_solve(medium, slab, jnp.zeros_like(slab[3]), shapes, args)
    after_solve = _peak_bytes()
    state, _ = _solve(
        medium, slab, jnp.zeros_like(slab[3]), medium.convolve, shapes, args.tolerance
    )
    warm = _timed_solve(
        medium, _slab(medium, WARM_FACTOR * intensity, shapes), state, shapes, args
    )
    assert max(cold["residual"], warm["residual"]) <= RESIDUAL_SLACK * args.tolerance, (
        cold,
        warm,
    )
    times = _stage_times(medium, slab, shapes, args.repeats)
    print(json.dumps({
        "machine": platform.machine(), "backend": args.backend, "device": str(jax.local_devices()[0]), "jax": jax.__version__,
        "dtype": str(slab[3].dtype), "window": list(shapes[0]), "box": list(shapes[1]), "pixel_m": None if args.radial else args.pixel,
        "n_velocity": n_velocity, "n_ground": n_ground, "restart": KRYLOV_DIMENSION, "tolerance": args.tolerance,
        "power_w": POWER, "detuning_hz": DETUNING,
        "slab_data_ms": _significant(MS * best_seconds(_slab, medium, intensity, shapes, repeats=args.repeats)),
        "cold": _split(cold, times, n_velocity), "warm": _split(warm, times, n_velocity),
        "stages_one_class": _rates(times, _counts(grid, n_ground, KRYLOV_DIMENSION + 1, medium.convolve), REAL_BYTES[args.dtype]),
        "peak_after_setup": after_setup, "peak_after_cold_solve": after_solve,
    }))  # fmt: skip


if __name__ == "__main__":
    main()
