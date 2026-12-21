"""Wall time of build_trapped_table at the owner cell and the process's peak memory, printed as one JSON line with its configuration.

Usage: uv run python benchmarks/bench_trapped_table.py [--detuning=-0.25e9] [--count 21] [--repeats 3]
The first wall time includes tracing and compilation; the peak covers the whole process.
"""

import argparse
import json
import os
import platform
import resource
import time

import jax
from alkalichi import native, pumping
from reference_common import T_OWNER

DETUNING = -2.5e9  # Hz from F2_F3p
RSS_UNIT = {"Darwin": 1, "Linux": 1024}  # bytes per ru_maxrss unit (getrusage(2))


def _arguments() -> argparse.Namespace:
    """Command-line arguments of the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detuning", type=float, default=DETUNING, help="Hz")
    parser.add_argument("--count", type=int, default=pumping.TRAPPING_NODES)
    parser.add_argument("--repeats", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    """Build the table args.repeats times and print the configuration, wall times and peak memory."""
    args = _arguments()
    walls = []
    for _ in range(args.repeats):
        pumping._production_table.cache_clear()  # the R = 0 table is built each time
        start = time.perf_counter()
        trapped = pumping.build_trapped_table(T_OWNER, args.detuning, count=args.count)
        walls.append(time.perf_counter() - start)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    record = {
        "machine": platform.machine(),
        "jax": jax.__version__,
        "native": native.available(),
        "load": os.getloadavg()[0],
        "temperature": T_OWNER,
        "detuning": args.detuning,
        "decay_shape": trapped.decay.shape,
        "walls": walls,
        "peak_mib": peak * RSS_UNIT[platform.system()] / 2**20,
    }
    print(json.dumps(record))


if __name__ == "__main__":
    main()
