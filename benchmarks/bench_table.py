"""Wall time of build_chi_table at the owner cell, printed as one JSON line with its configuration.

Usage: uv run python benchmarks/bench_table.py --devices 16 [--detuning -2e9] [--backend cuda] [--method direct]
The wall time includes tracing and compilation, as a user's first call does.
"""

import argparse
import json
import os
import platform
import time

T_OWNER = 423.15  # K; owner 2026-12-01
WAIST = 2.23e-3  # m; owner 2026-12-01
DETUNING = -2e9  # Hz from F2_F3p; owner production detuning


def _arguments() -> argparse.Namespace:
    """Command-line arguments of the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="cpu", help="JAX platform: cpu or cuda")
    parser.add_argument("--devices", type=int, default=1, help="CPU devices")
    parser.add_argument("--detuning", type=float, default=DETUNING, help="Hz")
    parser.add_argument("--points-per-decade", type=int, default=512)
    parser.add_argument("--n-velocity", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--solver", default=None, help="float64, mixed or float32")
    parser.add_argument("--method", default=None, help="poles or direct")
    parser.add_argument("--repeats", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    """Build the table args.repeats times and print the configuration and wall times."""
    args = _arguments()
    os.environ["JAX_PLATFORMS"] = args.backend
    import jax

    jax.config.update("jax_num_cpu_devices", args.devices)
    from alkalichi.table import build_chi_table

    walls = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        table = build_chi_table(
            T_OWNER,
            WAIST,
            args.detuning,
            points_per_decade=args.points_per_decade,
            n_velocity=args.n_velocity,
            batch_size=args.batch_size,
            solver=args.solver,
            method=args.method,
        )
        walls.append(time.perf_counter() - start)
    device = jax.devices()[0]
    record = {
        "machine": platform.machine(),
        "processor": platform.processor(),
        "jax": jax.__version__,
        "device": device.device_kind,
        "devices": len(jax.devices()),
        "detuning": args.detuning,
        "n_points": table.n_points,
        "n_velocity": table.n_velocity,
        "solver": table.solver,
        "method": table.method,
        "batch_size": table.batch_size,
        "walls": walls,
        "chi_last": str(table.chi[-1]),
    }
    print(json.dumps(record))


if __name__ == "__main__":
    main()
