"""Throughput of tier 3's atom transport (transport.advance), as one JSON line.

Usage: uv run python benchmarks/bench_transport.py [--atoms 100000] [--step 1e-6] [--steps 50]
    [--prng threefry2x32|rbg|unsafe_rbg] [--backend cpu|cuda]
A thermal ensemble of --atoms atoms in the default 87Rb cell (150 C, default_kinetics: hard-sphere
velocity-changing collisions at the default sigma_vc, cell radius CELL_RADIUS, slab --length) is advanced
--steps times by --step s after one step that compiles. Each step draws a new key and includes
advance's capacity check (and its replay when an atom has more than EVENT_CAPACITY events).
"""

import argparse
import json
import os
import platform
import time

import jax
from alkalichi import transport

T_OWNER = 423.15  # K; owner 2026-12-01
LENGTH = (
    1e-3  # m; slab length of the earlier figure, 1.17e6 atom-steps/s (README "Tier 3")
)
ATOMS = 100_000  # atoms of the earlier figure
STEP = 1e-6  # s; step of the earlier figure
STEPS = 50  # timed steps
PRNG = "threefry2x32"  # JAX's default PRNG implementation
SEED = 0  # ensemble and step keys
FIRST_TIMED_KEY = (
    2  # fold_in index of the first timed step: 0 is the ensemble, 1 the warm-up
)
MS = 1e3  # ms per s


def _arguments() -> argparse.Namespace:
    """Command-line arguments of the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="cpu", help="JAX platform: cpu or cuda")
    parser.add_argument("--atoms", type=int, default=ATOMS, help="atoms")
    parser.add_argument("--step", type=float, default=STEP, help="time step, s")
    parser.add_argument("--steps", type=int, default=STEPS, help="timed steps")
    parser.add_argument("--length", type=float, default=LENGTH, help="slab length, m")
    parser.add_argument("--prng", default=PRNG, help="jax.random.key impl")
    return parser.parse_args()


def main() -> None:
    """Advance the ensemble and print the configuration and the throughput."""
    args = _arguments()
    jax.config.update("jax_platforms", args.backend)
    kinetics = transport.default_kinetics(T_OWNER, args.length)
    key = jax.random.key(SEED, impl=args.prng)
    ensemble = transport.thermal_ensemble(key, args.atoms, kinetics)
    ensemble, _ = transport.advance(
        ensemble, jax.random.fold_in(key, FIRST_TIMED_KEY - 1), args.step, kinetics
    )
    jax.block_until_ready(ensemble)
    most = 0
    start = time.perf_counter()
    for i in range(args.steps):
        ensemble, events = transport.advance(
            ensemble, jax.random.fold_in(key, i + FIRST_TIMED_KEY), args.step, kinetics
        )
        most = max(most, events.kind.shape[1])
    jax.block_until_ready(ensemble)
    seconds = time.perf_counter() - start
    print(json.dumps({
        "machine": platform.machine(), "system": platform.system(), "cpu_count": os.cpu_count(),
        "load_average": [round(x, 2) for x in os.getloadavg()], "jax": jax.__version__,
        "device": jax.devices()[0].device_kind, "prng": args.prng, "temperature_k": T_OWNER,
        "length_m": args.length, "radius_m": kinetics.radius, "collision_model": str(kinetics.model),
        "atoms": args.atoms, "step_s": args.step, "steps": args.steps,
        "capacity": transport.EVENT_CAPACITY, "widest_record": most,
        "ms_per_step": MS * seconds / args.steps, "atom_steps_per_s": args.atoms * args.steps / seconds,
    }))  # fmt: skip


if __name__ == "__main__":
    main()
