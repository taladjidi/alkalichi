"""Wall time and peak RSS of one tier-2 slab (chi_map) at the owner cell, as one JSON line.

Usage: uv run python benchmarks/bench_slab.py --window 128 [--n-velocity 23] [--repeats 3]
    [--full-table]
The first wall time includes tracing and compilation; the later ones are the per-slab cost.
"""

import argparse
import json
import platform
import resource
import time

import jax
import numpy as np
from alkalichi.ballistic import plane_grid
from alkalichi.nonlocal_chi import chi_map, default_transport, nonlocal_medium
from alkalichi.propagation import field_intensity, gaussian_field
from alkalichi.pumping import build_pumping_table

T_OWNER = 423.15  # K; owner 2026-12-01
WAIST = 2.23e-3  # m; owner 2026-12-01
DETUNING = -2e9  # Hz from F2_F3p; owner production detuning
POWER = 5.0  # W; upper owner power, the slowest GMRES of the range
PIXEL = 100e-6  # m; window pixel, 22 per waist
WINDOW = 128  # pixels per side: 12.8 mm, inside the 25.4 mm cell
REPEATS = 3  # solves of the same slab; the first compiles
SECONDS_DIGITS = 3  # decimals of the printed wall times
GIB = 2**30  # bytes per GiB
GIB_DIGITS = 2  # decimals of the printed peak RSS
RSS_UNIT = {"Darwin": 1, "Linux": 1024}  # bytes per ru_maxrss unit (getrusage(2))


def _arguments() -> argparse.Namespace:
    """Command-line arguments of the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=int, default=WINDOW, help="pixels per side")
    parser.add_argument("--n-velocity", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument(
        "--full-table",
        action="store_true",
        help="keep all 8 ground populations (build_pumping_table use_reflection=False)",
    )
    return parser.parse_args()


def main() -> None:
    """Solve the same slab args.repeats times and print the configuration and wall times."""
    args = _arguments()
    velocity = {} if args.n_velocity is None else {"n_velocity": args.n_velocity}
    table = build_pumping_table(
        T_OWNER, DETUNING, use_reflection=not args.full_table, **velocity
    )
    transport = default_transport(table)
    x = (np.arange(args.window) - args.window / 2) * PIXEL
    grid = plane_grid(x, x, transport.cell_radius)
    medium = nonlocal_medium(grid, table, transport)
    intensity = field_intensity(gaussian_field(grid, POWER, WAIST))
    seconds = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        chi, state = chi_map(medium, intensity)
        chi.block_until_ready()
        seconds.append(round(time.perf_counter() - start, SECONDS_DIGITS))
    peak = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * RSS_UNIT[platform.system()]
    )
    print(
        json.dumps(
            {
                "machine": platform.machine(),
                "jax": jax.__version__,
                "window": args.window,
                "box": list(grid.box_shape),
                "n_velocity": table.n_velocity,
                "n_ground": table.thermal.size,
                "power_w": POWER,
                "residual": float(state.residual),
                "seconds": seconds,
                "peak_rss_gb": round(peak / GIB, GIB_DIGITS),
            }
        )
    )


if __name__ == "__main__":
    main()
