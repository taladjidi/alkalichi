"""transport.advance at EVENT_CAPACITY 4 against 8, interleaved in one process.

    uv run python benchmarks/profiles/2026-12-09-event-capacity.py [cpu|cuda]

Two copies of one thermal ensemble take the same keys, one per capacity, so they
follow the same trajectories (the record width does not change them). A step whose
widest atom exceeds the capacity is replayed by advance: that is the cost counted.
One JSON line per ensemble size: replayed steps and seconds per step, per capacity.
"""

import json
import os
import platform
import sys
import time

import jax
from alkalichi import transport

TEMPERATURE = 423.15  # K, bench_transport.py's T_OWNER
LENGTH = 1e-3  # m, bench_transport.py's slab
STEP = 1e-6  # s, bench_transport.py's step
STEPS = 50  # timed steps per capacity, bench_transport.py's count
SEED = 0
CAPACITIES = (4, 8)
WARM_WIDTHS = (4, 8, 16, 32)  # record widths compiled before the timing
ATOMS = (1_000, 100_000, 1_000_000)
MS = 1e3  # ms per s
LOAD_DIGITS = 2  # decimals of a printed load average
WARM_KEY = 1  # fold_in index of the warm-up steps; 0 is the ensemble
FIRST_TIMED_KEY = 2  # fold_in index of the first timed step
DIGITS = 3  # decimals of a printed ms
PLATFORM_ARGUMENT = 1  # argv index of the JAX platform


def timed_step(ensemble, key, kinetics, capacity):
    """Advance once; return the ensemble, the seconds and the record width."""
    start = time.perf_counter()
    ensemble, events = transport.advance(ensemble, key, STEP, kinetics, capacity)
    jax.block_until_ready(ensemble)
    return ensemble, time.perf_counter() - start, events.kind.shape[1]


def compare(atoms, kinetics, key):
    """Return the per-capacity replay count and ms per step for one ensemble size."""
    first = transport.thermal_ensemble(key, atoms, kinetics)
    for width in WARM_WIDTHS:
        timed_step(first, jax.random.fold_in(key, WARM_KEY), kinetics, width)
    ensembles = dict.fromkeys(CAPACITIES, first)
    seconds = dict.fromkeys(CAPACITIES, 0.0)
    replays = dict.fromkeys(CAPACITIES, 0)
    widest = 0
    for i in range(STEPS):
        order = (CAPACITIES, CAPACITIES[::-1])[i % len(CAPACITIES)]
        for capacity in order:
            ensembles[capacity], elapsed, width = timed_step(
                ensembles[capacity],
                jax.random.fold_in(key, i + FIRST_TIMED_KEY),
                kinetics,
                capacity,
            )
            seconds[capacity] += elapsed
            replays[capacity] += width > capacity
            widest = max(widest, width)
    return {
        "atoms": atoms,
        "widest_record": widest,
        "replayed_steps": replays,
        "ms_per_step": {c: round(MS * s / STEPS, DIGITS) for c, s in seconds.items()},
    }


def main():
    """Print the configuration, then one line per ensemble size."""
    jax.config.update("jax_platforms", sys.argv[PLATFORM_ARGUMENT])
    kinetics = transport.default_kinetics(TEMPERATURE, LENGTH)
    key = jax.random.key(SEED)
    print(json.dumps({
        "machine": platform.machine(), "cpu_count": os.cpu_count(),
        "load_average": [round(x, LOAD_DIGITS) for x in os.getloadavg()], "jax": jax.__version__,
        "device": jax.devices()[0].device_kind, "steps": STEPS, "step_s": STEP,
        "temperature_k": TEMPERATURE, "length_m": LENGTH,
    }), flush=True)  # fmt: skip
    for atoms in ATOMS:
        print(json.dumps(compare(atoms, kinetics, key)), flush=True)


if __name__ == "__main__":
    main()
