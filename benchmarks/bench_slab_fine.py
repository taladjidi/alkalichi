"""Cost of chi_map on an intensity finer than the window: the coarse solve and the fine readout.

Usage: uv run python benchmarks/bench_slab_fine.py --fine 1024 --pixel 12.5e-6 --factor 4
       uv run python benchmarks/bench_slab_fine.py --fine 2048 --pixel 6.25e-6 --factor 2 --readout-only
       uv run python benchmarks/bench_slab_fine.py --fine 512 --pixel 25e-6 --factor 2 --same-grid

One JSON line. The medium is built on the fine axes [::factor] (cell radius CELL_RADIUS) and lit
by the owner's Gaussian on the fine grid. "solve" is native.slab_solve on the coarse intensity,
cold and warm (from the cold deviation at WARM_FACTOR of the power, as a z-march): wall s, operator
calls, stage ms (its own window readout included). "readout" is native.slab_fine_chi alone (the
fused interpolation and readout) at each of --threads, best of --repeats, with its nominal flops
and bytes against the Mac's ceilings: share = max(flops / peak, bytes / triad) / wall.
"call" is the whole chi_map by --method ("native", or "metal": GPU solve and GPU readout),
cold and warm. With --method metal, "gpu_readout" is metal.slab_fine_chi alone (float32 on the GPU,
host float64 in, host complex128 out) at each of --threads (host threads of its conversions), best
of --repeats, and its error against the CPU readout of the same deviation,
max |chi_gpu - chi_cpu| / max |chi_cpu - chi_zero|. --readout-only skips the solve and the call and times
the readout on a constant deviation (its cost does not depend on the values): for windows whose
solve does not fit in memory. --same-grid also solves the fine grid itself (chi_map, cold and
warm) and reports its error against the fine readout.
"""

import argparse
import json
import math
import os
import platform
import resource
import subprocess
import time

import numpy as np
from alkalichi import metal, native
from alkalichi.ballistic import plane_grid
from alkalichi.nonlocal_chi import (
    CELL_RADIUS,
    KRYLOV_DIMENSION,
    MAX_RESTARTS,
    SOLVE_TOLERANCE,
    _fine_runs,
    _slab,
    chi_map,
    default_transport,
    nonlocal_medium,
)
from alkalichi.pumping import build_pumping_table

TEMPERATURE = 423.15  # K; owner regime, 150 C (benchmarks/bench_slab_stages.py)
DETUNING = -2e9  # Hz from F=2 -> F'=3 (benchmarks/bench_slab_stages.py)
POWER = 5.0  # W; owner working point
WAIST = 2.23e-3  # m; owner beam
WARM_FACTOR = (
    0.9  # power of the warm slab against the cold one (benchmarks/bench_slab_stages.py)
)
FLOPS_PER_THREAD = (
    52.8e9  # f64 FMA peak of one M3 Max core, low end (benchmarks/README.md:43)
)
FLOPS_PEAK = 628e9  # f64 FMA peak on 12 threads, low end (benchmarks/README.md:43)
TRIAD = 172e9  # B/s; STREAM triad on 16 threads (benchmarks/README.md:43)
COLUMN_CHUNK = (
    32  # coarse columns per pool task; mirrors native/cpu/slab_fine.cpp:21 COLUMN_CHUNK
)
TAPS = 6  # Lagrange taps per axis; mirrors native/cpu/slab_fine.h:24 FINE_TAPS
FLOPS_PER_ELEMENT = 16  # chi_pixel per population of one fine pixel: 1 add + 3 x (5 for a weighted row times F, accumulated) (native/cpu/slab_pixel.h:119-122)
FLOPS_PER_VELOCITY = 4  # chi_pixel per velocity class of one fine pixel: 2 divisions, 2 adds (native/cpu/slab_pixel.h:124-125)
BYTES_PER_FINE_PIXEL = 24.0  # B; the intensity read (8) and chi written (complex, 16)
BYTES_PER_DEVIATION = 8.0  # B; one float64 of the packed deviation, read once
RSS_UNIT = {"Darwin": 1, "Linux": 1024}  # bytes per ru_maxrss unit (getrusage(2))
DEVIATION_FILL = (
    1e-3  # constant deviation of --readout-only (any finite value costs the same)
)


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fine", type=int, required=True, help="fine pixels per side")
    parser.add_argument("--pixel", type=float, required=True, help="fine pixel, m")
    parser.add_argument(
        "--factor", type=int, required=True, help="fine pixels per coarse one"
    )
    parser.add_argument("--threads", type=int, nargs="+", default=[native.N_THREADS])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--readout-only", action="store_true")
    parser.add_argument("--same-grid", action="store_true")
    parser.add_argument(
        "--method",
        choices=["native", "metal"],
        default="native",
        help='chi_map method of "call"',
    )
    return parser.parse_args()


def _significant(x: float) -> float:
    return float(f"{x:.4g}")


def _peak_rss() -> int:
    return (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * RSS_UNIT[platform.system()]
    )


def _intensity(x: np.ndarray, power: float) -> np.ndarray:
    radius = np.hypot(x[:, None], x[None, :])
    return 2 * power / (math.pi * WAIST**2) * np.exp(-2 * radius**2 / WAIST**2)


def _nominal(
    medium, factor: int, runs: np.ndarray, n_pixels: int
) -> tuple[float, float]:
    """Flops and bytes of one fine readout (each array touched once, the deviation read once)."""
    n_e = medium.table.n_velocity * medium.table.thermal.size
    on_mask = int((runs[:, 1] - runs[:, 0]).sum())
    tile = 2 * TAPS * n_e * (COLUMN_CHUNK + TAPS - 1) / (COLUMN_CHUNK * factor)
    flops = on_mask * (2 * TAPS * n_e + tile) + n_pixels * (
        FLOPS_PER_ELEMENT * n_e + FLOPS_PER_VELOCITY * medium.table.n_velocity
    )
    pixels = int(np.count_nonzero(np.asarray(medium.mask)))
    return flops, BYTES_PER_FINE_PIXEL * n_pixels + BYTES_PER_DEVIATION * n_e * pixels


def _readout(medium, intensity, factor, deviation, threads, repeats) -> dict:
    table, runs = medium.table, _fine_runs(medium, (factor, factor))
    flops, nbytes = _nominal(medium, factor, runs, intensity.size)
    arguments = (
        _slab(medium),
        intensity,
        (factor, factor),
        runs,
        table.thermal,
        table.readout,
    )
    result = {"gflop": _significant(flops / 1e9), "gbyte": _significant(nbytes / 1e9)}
    for n_threads in threads:
        best = math.inf
        for _ in range(repeats):
            start = time.perf_counter()
            native.slab_fine_chi(*arguments, table.trace, deviation, n_threads)
            best = min(best, time.perf_counter() - start)
        peak = min(FLOPS_PEAK, n_threads * FLOPS_PER_THREAD)
        bound = max(flops / peak, nbytes / TRIAD)
        result[str(n_threads)] = {
            "s": _significant(best),
            "gflop_s": _significant(flops / best / 1e9),
            "ns_per_pixel": _significant(best / intensity.size * 1e9 * n_threads),
            "roofline_share": _significant(bound / best),
        }
    return result


def _gpu_readout(medium, intensity, factor, deviation, threads, repeats) -> dict:
    """metal.slab_fine_chi at each thread count, best of repeats, and its error against the CPU's."""
    table, runs = medium.table, _fine_runs(medium, (factor, factor))
    arguments = (
        intensity, (factor, factor), runs, table.thermal, table.readout, table.trace, deviation,
    )  # fmt: skip
    result = {}
    for n_threads in threads:
        best = math.inf
        for _ in range(repeats):
            start = time.perf_counter()
            chi = metal.slab_fine_chi(_slab(medium, "metal"), *arguments, n_threads)
            best = min(best, time.perf_counter() - start)
        result[str(n_threads)] = {"s": _significant(best)}
    reference = native.slab_fine_chi(_slab(medium), *arguments)
    error = np.abs(chi - reference).max() / np.abs(reference - medium.chi_zero).max()
    result["error_vs_cpu"] = _significant(error)
    return result


def _solve(medium, intensity, initial) -> tuple[dict, np.ndarray]:
    table = medium.table
    start = time.perf_counter()
    solution = native.slab_solve(
        _slab(medium), intensity, table.thermal, table.readout, table.trace,
        SOLVE_TOLERANCE, KRYLOV_DIMENSION, MAX_RESTARTS, initial,
    )  # fmt: skip
    seconds = time.perf_counter() - start
    stages = [_significant(x) for x in solution.stage_ms]
    return {
        "s": _significant(seconds),
        "operator_calls": solution.operator_calls,
        "stage_ms": stages,
    }, solution.deviation


def _call(medium, intensity, method) -> tuple[dict, np.ndarray]:
    start = time.perf_counter()
    chi, state = chi_map(medium, intensity, method=method)
    cold = time.perf_counter() - start
    start = time.perf_counter()
    chi_map(medium, WARM_FACTOR * intensity, initial=state, method=method)
    warm = time.perf_counter() - start
    return {"cold_s": _significant(cold), "warm_s": _significant(warm)}, np.asarray(chi)


def main() -> None:
    args = _arguments()
    table = build_pumping_table(TEMPERATURE, DETUNING)
    fine_x = (np.arange(args.fine) - (args.fine - 1) / 2) * args.pixel
    x = fine_x[:: args.factor]
    medium = nonlocal_medium(
        plane_grid(x, x, CELL_RADIUS), table, default_transport(table)
    )
    intensity = _intensity(fine_x, POWER)
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    record = {
        "machine": platform.machine(), "system": platform.system(), "cpu_count": os.cpu_count(),
        "commit": commit, "precision": "float64", "fine": args.fine, "pixel": args.pixel,
        "factor": args.factor, "window": list(medium.grid.window_shape()),
        "box": list(medium.grid.box_shape), "cell_pixels": int(np.count_nonzero(medium.mask)),
        "n_e": table.n_velocity * table.thermal.size, "tolerance": SOLVE_TOLERANCE,
        "load_average": [_significant(x) for x in os.getloadavg()], "method": args.method,
    }  # fmt: skip
    if args.readout_only:
        shape = (table.n_velocity, table.thermal.size, record["cell_pixels"])
        deviation = np.full(shape, DEVIATION_FILL)
    else:
        coarse = intensity[:: args.factor, :: args.factor]
        record["solve_cold"], deviation = _solve(medium, coarse, None)
        record["solve_warm"], _ = _solve(medium, WARM_FACTOR * coarse, deviation)
        record["call"], chi = _call(medium, intensity, args.method)
    if args.method == "metal":
        record["gpu_readout"] = _gpu_readout(
            medium, intensity, args.factor, deviation, args.threads, args.repeats
        )
    else:
        pass
    record["readout"] = _readout(
        medium, intensity, args.factor, deviation, args.threads, args.repeats
    )
    if args.same_grid:
        fine = nonlocal_medium(
            plane_grid(fine_x, fine_x, CELL_RADIUS), table, default_transport(table)
        )
        record["same_grid"], reference = _call(fine, intensity, args.method)
        error = np.abs(chi - reference).max() / np.abs(reference - fine.chi_zero).max()
        record["same_grid"]["error"] = _significant(error)
        record["same_grid"]["solve_cold"], _ = _solve(fine, intensity, None)
    else:
        pass
    record["peak_rss"] = _peak_rss()
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
