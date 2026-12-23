"""Operator calls and seconds of tier-2 march slabs against their initial guess, as one JSON line.

Usage: uv run python benchmarks/bench_slab_march.py --window 256 [--slabs 6] [--threads 16]
       [--full-table] [--method cuda|metal] [--host-check] [--certify] [--power 1]
The working point and the 12.8 mm window side are bench_slab_stages.py's (pixel = WINDOW * PIXEL
/ window); --power sets the first slab's power (bench_slab_stages.POWER by default). A Gaussian
beam whose power is multiplied by --power-drift and whose waist by
--waist-drift from one slab to the next is marched with chi_map (--method, "native", "cuda" or "metal"),
each slab started from the state of the one before. Every slab whose state holds
EXTRAPOLATION_HISTORY earlier deviations is also solved by the method's slab_solve cold and from
the start chi_map builds out of the state with its history cut to 0, 1 and 2 entries
("previous", "linear", "quadratic"): operator calls, wall s, the library's stage ms
(STAGE_NAMES), the classes that ended on a formed residual, those whose residual was formed in
float64 ("checked_classes": with "cuda", all of them with --certify, which turns the device
acceptance off) and the sweep GB of each solve, and the s to form the start (one pass of the
library's combine: on the CPU library's threads with "native", on the GPU with "cuda"; the new
array's page faults included; with "metal" the start is summed inside the solve, so it is in "s" and
this is next to nothing). One timed solve each: on a loaded machine the calls are the robust number.
With "cuda" each row also gives the device MiB in use at the peak of the chi_map call that solves
the slab above the use before the march (the march's own step: 3 held deviations
(EXTRAPOLATION_HISTORY + 1), the start the solution overwrites, the Krylov basis and the slab),
polled with cudaMemGetInfo. With "metal" each solve also gives the library's costs
(metal.slab_stats): command buffers waited for, float64 checks, refinement passes, GPU ms, check ms
and their exposed part, and the classes checked in float64 ("host_checked"; all of them
with --host-check, which turns the device acceptance off).
"""

import argparse
import functools
import json
import os
import platform
import time

import numpy as np
from alkalichi import cuda, metal, native
from alkalichi.nonlocal_chi import (
    SOLVE_TOLERANCE,
    chi_map,
)
from alkalichi.slab import (
    EXTRAPOLATION_HISTORY,
    KRYLOV_DIMENSION,
    RESIDUAL_SLACK,
    SlabState,
    _device_initial,
    _intensity_sum,
    _native_initial,
    _slab,
    _window,
)
from bench_slab_stages import (
    DETUNING,
    MIB,
    PIXEL,
    POWER,
    STAGE_NAMES,
    T_OWNER,
    WAIST,
    WINDOW,
    GpuPeak,
    _gpu_used,
    _medium,
    _native_solve,
    _significant,
    gaussian_intensity,
    peak_rss_bytes,
)

SLABS = 6  # intensities of the march: the last 3 hold a full history and are measured
POWER_DRIFT = 0.99  # power ratio of consecutive slabs, as after 1 % absorption (tests/test_slab_solve_native.py)
WAIST_DRIFT = 1.01  # waist ratio of consecutive slabs, as after 1 % diffraction (tests/test_slab_solve_native.py)
GUESSES = (
    "previous",
    "linear",
    "quadratic",
)  # start from 0, 1, 2 earlier deviations held
STARTS = {
    "native": _native_initial,
    "cuda": _device_initial,
    "metal": functools.partial(_native_initial, library=metal),
}  # per method, how chi_map forms the start from a state


def _arguments() -> argparse.Namespace:
    """Command-line arguments of the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=int, default=WINDOW, help="pixels per side")
    parser.add_argument("--slabs", type=int, default=SLABS, help="intensities marched")
    parser.add_argument(
        "--power", type=float, default=POWER, help="first slab's beam power, W"
    )
    parser.add_argument("--power-drift", type=float, default=POWER_DRIFT)
    parser.add_argument("--waist-drift", type=float, default=WAIST_DRIFT)
    parser.add_argument("--threads", type=int, default=native.N_THREADS)
    parser.add_argument(
        "--method", default="native", choices=sorted(STARTS), help="chi_map solver"
    )
    parser.add_argument(
        "--full-table", action="store_true", help="keep the 8 ground populations"
    )
    parser.add_argument(
        "--tolerance", type=float, default=SOLVE_TOLERANCE, help="relative residual"
    )
    parser.add_argument(
        "--whole-cell",
        action="store_true",
        help="solve the whole cell where the window alone would do",
    )
    parser.add_argument(
        "--host-check", action="store_true", help="metal: check every class in float64"
    )
    parser.add_argument(
        "--certify", action="store_true", help="cuda: certify every class in float64"
    )
    return parser.parse_args()


def _intensity(grid, power: float, waist: float) -> np.ndarray:
    """Gaussian beam 2 P / (pi w^2) exp(-2 r^2 / w^2) on the window, W/m^2."""
    radius_squared = grid.x[:, None] ** 2 + grid.y[None, :] ** 2
    return gaussian_intensity(radius_squared, power, waist)


def _timed(
    medium, intensity, initial, method: str, threads: int, tolerance: float
) -> dict:
    """Operator calls, wall s and the library's stage ms of one solve from initial (None: cold)."""
    start = time.perf_counter()
    solution = _native_solve(medium, intensity, initial, method, threads, tolerance)
    seconds = time.perf_counter() - start
    assert solution.residual <= RESIDUAL_SLACK * tolerance, solution.residual
    stages = (_significant(x) for x in solution.stage_ms)
    row = {
        "operator_calls": solution.operator_calls, "formed_classes": solution.formed_classes,
        "checked_classes": solution.checked_classes, "s": _significant(seconds),
        "stage_ms": dict(zip(STAGE_NAMES[method], stages, strict=True)), "sweep_gb": _significant(solution.sweep_bytes / 1e9),
        "residual": solution.residual,
    }  # fmt: skip
    # the CPU and CUDA libraries report no more than the base row
    if method == "metal":
        stats = metal.slab_stats(_slab(medium, "metal"))
        row["metal"] = {
            name: _significant(getattr(stats, name)) for name, _ in metal.Stats._fields_
        } | {"host_checked": stats.host_checked}
    return row


def _guesses(
    medium, intensity, state: SlabState, method: str, threads: int, tolerance: float
) -> dict:
    """Cold, and from chi_map's start with the state's history cut to 0, 1 and 2 entries."""
    row = {"cold": _timed(medium, intensity, None, method, threads, tolerance)}
    for held, name in enumerate(GUESSES):
        begin = time.perf_counter()
        cut = state._replace(history=state.history[:held], start_rule=None)
        initial = STARTS[method](
            medium,
            cut,
            _intensity_sum(medium.grid, intensity),
            reduced=_window(medium, method, tolerance),
        )
        start_s = time.perf_counter() - begin
        row[name] = {
            **_timed(medium, intensity, initial, method, threads, tolerance),
            "start_s": _significant(start_s),
        }
        del initial  # free the start before the next one is formed
    return row


def _step(
    medium, intensity, state, method: str, base: int, tolerance: float
) -> tuple[SlabState, float | None]:
    """chi_map's next state, and with "cuda" its device peak in MiB above base bytes (else None)."""
    if method == "cuda":
        with GpuPeak() as peak:
            _, state = chi_map(medium, intensity, state, tolerance, method)
        return state, _significant((peak.peak - base) / MIB)
    else:
        _, state = chi_map(medium, intensity, state, tolerance, method)
        return state, None


def main() -> None:
    """March --slabs slabs, compare the starts of the measured ones, print one JSON line."""
    args = _arguments()
    # host_check is the Metal solve's, certify the CUDA solve's
    if args.method == "metal":
        metal.configure(host_check=args.host_check)
    elif args.method == "cuda":
        cuda.configure(certify=args.certify)
    pixel = WINDOW * PIXEL / args.window
    medium, _ = _medium(
        argparse.Namespace(
            radial=0,
            window=args.window,
            pixel=pixel,
            dtype="float64",
            full_table=args.full_table,
        )
    )
    grid = medium.grid
    if args.whole_cell:
        medium.slabs["window"] = None
    begin = time.perf_counter()
    reduced = _window(medium, args.method, args.tolerance)
    window_s = time.perf_counter() - begin
    _slab(medium, args.method, reduced)
    slab_s = time.perf_counter() - begin - window_s
    state, rows = None, []
    base = (
        _gpu_used() if args.method == "cuda" else 0
    )  # before the slab: the peaks include it
    for slab in range(args.slabs):
        power = args.power * args.power_drift**slab
        waist = WAIST * args.waist_drift**slab
        intensity = _intensity(grid, power, waist)
        # while the history is still filling, no guesses are measured
        if state is not None and len(state.history) == EXTRAPOLATION_HISTORY:
            rows.append({
                "slab": slab, **_guesses(medium, intensity, state, args.method, args.threads, args.tolerance),
            })  # fmt: skip
        state, peak_mib = _step(
            medium, intensity, state, args.method, base, args.tolerance
        )
        # a slab only marched, not measured, has no row
        if rows and rows[-1]["slab"] == slab:
            rows[-1]["chi_map_gpu_peak_mib"] = peak_mib
    n_velocity, n_ground, pixels = state.deviation.shape
    print(json.dumps({
        "machine": platform.machine(), "system": platform.system(), "cpu_count": os.cpu_count(),
        "method": args.method, "certify": args.certify, "threads": None if args.method == "cuda" else args.threads, "load_average": [_significant(x) for x in os.getloadavg()],
        "whole_cell": reduced is None, "window_setup_s": _significant(window_s), "slab_setup_s": _significant(slab_s), "peak_rss": peak_rss_bytes(),
        "window": list(grid.window_shape()), "box": list(grid.box_shape), "pixel_m": pixel, "pixels": pixels,
        "V": n_velocity, "g": n_ground, "restart": KRYLOV_DIMENSION, "tolerance": args.tolerance,
        "temperature_k": T_OWNER, "detuning_hz": DETUNING, "power_w": args.power, "waist_m": WAIST,
        "power_drift": args.power_drift, "waist_drift": args.waist_drift, "slabs": rows,
    }))  # fmt: skip


if __name__ == "__main__":
    main()
