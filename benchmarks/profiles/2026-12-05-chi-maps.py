"""Profile of the two-beam chi_maps solve, NLSE NonlocalChi's call once per slab.

Usage (repo root, the package installed; one JSON line per measured call on stdout):
    python benchmarks/profiles/2026-12-05-chi-maps.py march --window 256 --slabs 4
    python benchmarks/profiles/2026-12-05-chi-maps.py march --window 256 --slabs 4 --method metal
    python benchmarks/profiles/2026-12-05-chi-maps.py threads --window 256 \
        --threads 1,2,4,8,16
    python benchmarks/profiles/2026-12-05-chi-maps.py threads --window 256 \
        --threads 16 --restart 15
    python benchmarks/profiles/2026-12-05-chi-maps.py onebeam --window 256 --slabs 4

"march" times the fixed costs (table build, medium, slab creation; cold and warm), two
solves from delta = 0, then a march of --slabs solves each started from the state
before (as NonlocalChi calls chi_maps), both powers x MARCH_FACTOR per slab, with
chi_maps' --method ("native", "cuda" or "metal"). Each chi_maps call is split into the slab
creation, the start (extrapolation), the library call (its six stage_ms, named as the
library's report; "metal"'s overlap, so their rest is no remainder), the next state and
the Python around them. "threads" repeats the cold solve's library call at each thread count, with
the Krylov dimension --restart (the same operator calls at any thread count: the
reductions are in a fixed order). "onebeam" runs chi_map ("native") of the fluid beam
alone on the same grid, the reference of the two-beam cost. A build carrying the
AKPROF timers of 2026-12-05-chi-maps-timers.patch also prints one "AKPROF" line per
library call on stderr. Peak memory is the process's maximum resident set, GB.
"""

import argparse
import json
import math
import os
import platform
import resource
import time

import numpy as np
from alkalichi import (
    cuda,
    metal,
    native,
    slab as slab_module,
)
from alkalichi.ballistic import plane_grid
from alkalichi.nonlocal_chi import (
    SOLVE_TOLERANCE,
    TWO_BEAM_LINES,
    chi_map,
    chi_maps,
    default_transport,
    nonlocal_medium,
    two_beam_medium,
)
from alkalichi.pumping import build_pumping_table, build_two_beam_table
from alkalichi.slab import (
    MAX_RESTARTS,
    TWO_BEAM_KRYLOV_DIMENSION,
)

TEMPERATURE = 423.15  # K; 150 C, owner's regime (HANDOFF.md)
FLUID_DETUNING = -2.5e9  # Hz from F2_F3p; owner's working point (HANDOFF.md)
DEFECT_DETUNING = 2e9  # Hz from D1_F2_F2p; benchmarks/bench_two_beam.py
FLUID_POWER = 5.0  # W; owner's working point
FLUID_WAIST = 2.23e-3  # m; 1/e^2 intensity radius, owner's working point
DEFECT_POWER = 0.09  # W; benchmarks/bench_two_beam.py (90 mW at 80 um)
DEFECT_WAIST = 80e-6  # m; benchmarks/bench_two_beam.py
WINDOW_SIDE = 12.8e-3  # m; bench_slab_stages.py's window (128 x 100 um)
CELL_RADIUS = math.inf  # m; wall-less: the box is the window (NLSE how-to)
MARCH_FACTOR = 0.99  # power ratio of successive slabs (bench_slab_stages WARM_FACTOR)
COLD_SOLVES = 2  # solves from delta = 0 after the first call
TABLE_BUILDS = 2  # the first is cold (compilation), the second warm
RSS_UNIT = {"Darwin": 1, "Linux": 1024}  # bytes per ru_maxrss unit (getrusage(2))
GIGA = 1e9  # bytes per GB
BASIS_REAL = 4  # bytes per entry of the native solve's Krylov basis: float32 (native/cpu/slab_solve.cpp)
MS = 1e3  # ms per s
STAGES = (
    "rows",
    "columns",
    "update",
    "sweeps",
    "setup",
    "readout",
)  # native.SLAB_SOLVE_STAGES
METAL_STAGES = (
    "gpu",
    "host_solve",
    "checks",
    "checks_waited",
    "setup",
    "readout",
)  # stage_ms of the Metal library's ak_slab_solve (native/include/alkalichi/metal.h)


def _arguments() -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("march", "threads", "onebeam"))
    parser.add_argument("--window", type=int, default=256, help="pixels per side")
    parser.add_argument(
        "--slabs", type=int, default=4, help="march slabs after the cold ones"
    )
    parser.add_argument(
        "--method",
        choices=("native", "cuda", "metal"),
        default="native",
        help="march's method",
    )
    parser.add_argument("--threads", default="", help="comma-separated thread counts")
    parser.add_argument("--repeats", type=int, default=2, help="calls per thread count")
    parser.add_argument(
        "--restart",
        type=int,
        default=TWO_BEAM_KRYLOV_DIMENSION,
        help="Krylov dimension",
    )
    return parser.parse_args()


def _peak_gb() -> float:
    """Maximum resident set of the process so far, GB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak * RSS_UNIT[platform.system()] / GIGA


def _emit(record: dict) -> None:
    """Print one JSON line with the load average and the peak memory."""
    record = {**record, "load": os.getloadavg(), "peak_gb": round(_peak_gb(), 3)}
    print(json.dumps(record), flush=True)


def _gaussian(axis: np.ndarray, power: float, waist: float, scale: float) -> np.ndarray:
    """Gaussian beam intensity 2 P / (pi w^2) exp(-2 r^2 / w^2) on [ix, iy], W/m^2."""
    r2 = axis[:, None] ** 2 + axis[None, :] ** 2
    return scale * 2 * power / (math.pi * waist**2) * np.exp(-2 * r2 / waist**2)


def _axis(window: int) -> np.ndarray:
    """Pixel centres of the window, m."""
    pixel = WINDOW_SIDE / window
    return (np.arange(window) - window / 2 + 0.5) * pixel


def _timed(function, *args, **kwargs):
    """Result and wall seconds of one call."""
    start = time.perf_counter()
    result = function(*args, **kwargs)
    return result, time.perf_counter() - start


class Probes:
    """Wall seconds and last SlabSolution of the functions chi_maps calls, by name."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}
        self.solution = None

    def wrap(self, owner, name: str) -> None:
        """Replace owner.name by a timed wrapper."""
        original = getattr(owner, name)
        setattr(owner, name, _probe(self, name, original))

    def take(self) -> tuple[dict[str, float], object]:
        """The seconds and solution since the last take; resets them."""
        seconds, solution = self.seconds, self.solution
        self.seconds, self.solution = {}, None
        return seconds, solution


def _probe(probes: Probes, name: str, original):
    """A wrapper of original that adds its wall time to probes.seconds[name]."""

    def timed(*args, **kwargs):
        result, seconds = _timed(original, *args, **kwargs)
        probes.seconds[name] = probes.seconds.get(name, 0.0) + seconds
        if name == "slab_solve":
            probes.solution = result
        return result

    return timed


def _install_probes() -> Probes:
    """Time slab_create, slab_solve (each library) and the Python steps of _library_solve."""
    probes = Probes()
    for library in (native, cuda, metal):
        probes.wrap(library, "slab_create")
        probes.wrap(library, "slab_solve")
    for name in ("_native_initial", "_device_initial", "_next_state", "_converged"):
        probes.wrap(slab_module, name)
    return probes


def _call_record(
    label: str, wall: float, probes: Probes, stages: tuple[str, ...] = STAGES
) -> dict:
    """One chi_maps (or chi_map) call split into its parts, s and ms; stages names stage_ms."""
    seconds, solution = probes.take()
    stage_ms = dict(zip(stages, map(float, solution.stage_ms), strict=True))
    solve = seconds["slab_solve"]
    accounted = sum(v for v in seconds.values())
    return {
        "call": label,
        "wall_s": round(wall, 4),
        "slab_create_s": round(seconds.get("slab_create", 0.0), 4),
        "start_s": round(
            seconds.get("_native_initial", 0.0) + seconds.get("_device_initial", 0.0), 4
        ),
        "solve_s": round(solve, 4),
        "stage_ms": {k: round(v, 2) for k, v in stage_ms.items()},
        "native_other_ms": round(solve * MS - sum(stage_ms.values()), 2),
        "state_s": round(seconds["_next_state"] + seconds["_converged"], 4),
        "python_other_s": round(wall - accounted, 4),
        "operator_calls": solution.operator_calls,
        "formed_classes": solution.formed_classes,
        "residual": solution.residual,
        "tau_s": solution.tau,
        "sweep_gb": solution.sweep_bytes / GIGA,
    }


def _two_beam_setup(window: int) -> tuple:
    """Table and medium (cold and warm builds timed) and the slab's two intensities."""
    for build in range(TABLE_BUILDS):
        table, seconds = _timed(
            build_two_beam_table,
            TEMPERATURE,
            FLUID_DETUNING,
            DEFECT_DETUNING,
            cache=False,
        )
        _emit({"call": f"table_build_{build}", "wall_s": round(seconds, 3)})
    axis = _axis(window)
    grid = plane_grid(axis, axis, CELL_RADIUS)
    transport = default_transport(table, CELL_RADIUS)
    for build in range(TABLE_BUILDS):
        medium, seconds = _timed(two_beam_medium, grid, table, transport)
        _emit({"call": f"medium_{build}", "wall_s": round(seconds, 3)})
    fluid = _gaussian(axis, FLUID_POWER, FLUID_WAIST, 1.0)
    defect = _gaussian(axis, DEFECT_POWER, DEFECT_WAIST, 1.0)
    return table, grid, medium, fluid, defect


def _shape_record(medium, table, method: str) -> dict:
    """Sizes of method's slab: the closed forms of the CPU library's memory use, GB."""
    library = slab_module.SLAB_LIBRARIES[method]
    shape = library.slab_shape(slab_module._slab(medium, method))
    n_f, n_d = len(table.fluid_intensities), len(table.defect_intensities)
    g, v, p = shape.n_ground, shape.n_velocity, shape.pixels
    real = 8
    basis = (TWO_BEAM_KRYLOV_DIMENSION + 1) * BASIS_REAL
    return {
        "call": "shape",
        "box": list(medium.grid.box_shape),
        "pixels": p,
        "n_ground": g,
        "n_velocity": v,
        "nodes": [n_f, n_d],
        "tables_gb": 2 * n_f * n_d * v * g * g * real / GIGA,
        "krylov_gb": (basis + 2 * real) * g * p / GIGA,
        "deviation_gb": v * g * p * real / GIGA,
    }


def _march(window: int, slabs: int, method: str, probes: Probes) -> None:
    """Fixed costs, cold solves, then a warm march of method, one JSON line each."""
    table, _, medium, fluid, defect = _two_beam_setup(window)
    stages = METAL_STAGES if method == "metal" else STAGES
    state = None
    for solve in range(1 + COLD_SOLVES):
        (_, state), wall = _timed(chi_maps, medium, fluid, defect, method=method)
        _emit(_call_record(f"cold_{solve}", wall, probes, stages))
    _emit(_shape_record(medium, table, method))
    for slab in range(1, slabs + 1):
        scale = MARCH_FACTOR**slab
        (_, state), wall = _timed(
            chi_maps,
            medium,
            scale * fluid,
            scale * defect,
            initial=state,
            method=method,
        )
        _emit(_call_record(f"march_{slab}", wall, probes, stages))


def _threads(
    window: int, counts: list[int], repeats: int, restart: int, probes: Probes
) -> None:
    """The cold solve's library call at each thread count, Krylov dimension restart."""
    table, _, medium, fluid, defect = _two_beam_setup(window)
    chi_maps(medium, fluid, defect, method="native")
    probes.take()
    problem = (
        np.stack((fluid, defect)),
        table.thermal,
        np.stack([table.readout[line] for line in TWO_BEAM_LINES]),
        table.trace,
        SOLVE_TOLERANCE,
        restart,
        MAX_RESTARTS,
    )
    slab_id = slab_module._slab(medium)
    for count in counts:
        for repeat in range(repeats):
            solution, wall = _timed(
                native.slab_solve, slab_id, *problem, n_threads=count
            )
            probes.take()
            stage_ms = dict(zip(STAGES, map(float, solution.stage_ms), strict=True))
            _emit(
                {
                    "call": f"threads_{count}_{repeat}",
                    "threads": count,
                    "restart": restart,
                    "solve_s": round(wall, 4),
                    "stage_ms": {k: round(v, 2) for k, v in stage_ms.items()},
                    "operator_calls": solution.operator_calls,
                    "residual": solution.residual,
                    "sweep_gb": solution.sweep_bytes / GIGA,
                }
            )


def _onebeam(window: int, slabs: int, probes: Probes) -> None:
    """chi_map of the fluid beam alone on the same grid: cold solves, a warm march."""
    table, seconds = _timed(build_pumping_table, TEMPERATURE, FLUID_DETUNING)
    _emit({"call": "pumping_table", "wall_s": round(seconds, 3)})
    axis = _axis(window)
    grid = plane_grid(axis, axis, CELL_RADIUS)
    medium = nonlocal_medium(grid, table, default_transport(table, CELL_RADIUS))
    fluid = _gaussian(axis, FLUID_POWER, FLUID_WAIST, 1.0)
    state = None
    for solve in range(1 + COLD_SOLVES):
        (_, state), wall = _timed(chi_map, medium, fluid, method="native")
        _emit(_call_record(f"onebeam_cold_{solve}", wall, probes))
    for slab in range(1, slabs + 1):
        scaled = MARCH_FACTOR**slab * fluid
        (_, state), wall = _timed(
            chi_map, medium, scaled, initial=state, method="native"
        )
        _emit(_call_record(f"onebeam_march_{slab}", wall, probes))


def main() -> None:
    """Run the chosen mode."""
    args = _arguments()
    probes = _install_probes()
    _emit(
        {
            "call": "config",
            "mode": args.mode,
            "method": args.method,
            "window": args.window,
            "pixel_um": WINDOW_SIDE / args.window * 1e6,
            "threads": native.N_THREADS,
            "machine": platform.platform(),
        }
    )
    match args.mode:
        case "march":
            _march(args.window, args.slabs, args.method, probes)
        case "threads":
            counts = [int(c) for c in args.threads.split(",")]
            _threads(args.window, counts, args.repeats, args.restart, probes)
        case "onebeam":
            _onebeam(args.window, args.slabs, probes)


if __name__ == "__main__":
    main()
