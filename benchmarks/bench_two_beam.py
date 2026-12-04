"""Wall time of batched steady-state solves, one beam and two beams, by sector size N.

Usage: uv run python benchmarks/bench_two_beam.py [--batch 256] [--repeats 5] [--solver float64]
Prints one JSON line per configuration: the sector size N, the batch of velocity classes and
the median wall time of one jitted assemble_drives + steady_state call after compilation.
The configurations are the one-beam D2 basis (Delta m = 0), and the D1+D2 basis with parallel
beams (Delta m = 0), crossed beams (half-turn sector) and crossed beams unrestricted.
"""

import argparse
import functools
import json
import platform
import time

import jax
import jax.numpy as jnp
import numpy as np
from alkalichi.basis import build_basis
from alkalichi.liouvillian import build_full_superoperators, build_superoperators
from alkalichi.steady import Drive, assemble_drives, steady_state
from alkalichi.susceptibility import (
    collision_rates,
    core_detuning,
    rabi_frequency,
    velocity_class_drives,
)

ISOTOPE = "Rb87"
TEMPERATURE = 423.15  # K; 150 C, owner (swimmer experiment, arXiv 2512.09028)
FLUID_INTENSITY = 6.0e5  # W/m^2; 5 W at w = 2.3 mm, 2 P / (pi w^2) (owner 2026-12-04)
FLUID_WAIST = 2.3e-3  # m; owner 2026-12-04
FLUID_DETUNING = -8e9  # Hz from F2_F3p; owner 2026-12-04
DEFECT_INTENSITY = 9.0e6  # W/m^2; 90 mW at w = 80 um, 2 P / (pi w^2)
DEFECT_WAIST = 80e-6  # m; middle of the owner's 60-100 um
DEFECT_DETUNING = 2e9  # Hz from D1_F2_F2p; arXiv 2512.09028
VELOCITY_SPAN = 3.0  # classes spread over |velocity| <= 3 u
CONFIGS = (  # label, lines, lab polarisations (beams along z), unrestricted
    ("D2", ("D2",), {"D2": "x"}, False),
    ("D1+D2 parallel", ("D1", "D2"), {"D2": "x", "D1": "x"}, False),
    ("D1+D2 crossed", ("D1", "D2"), {"D2": "x", "D1": "y"}, False),
    ("D1+D2 crossed full", ("D1", "D2"), {"D2": "x", "D1": "y"}, True),
)


def _arguments() -> argparse.Namespace:
    """Command-line arguments of the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=256, help="velocity classes")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--solver", default="float64", help="float64, mixed or float32")
    return parser.parse_args()


def _drives(basis):
    """Rest-frame drives of the reference case on the lines of the basis, and their widths."""
    fluid = collision_rates(basis, "D2", TEMPERATURE, FLUID_WAIST)
    drives = [
        Drive(
            "D2",
            core_detuning(basis, FLUID_DETUNING, "F2_F3p"),
            rabi_frequency(FLUID_INTENSITY, basis.reduced_dipole["D2"]),
            fluid.self_broadening,
        )
    ]
    widths = {"D2": fluid.doppler_width}
    if "D1" in basis.lines:
        defect = collision_rates(basis, "D1", TEMPERATURE, DEFECT_WAIST)
        drives.append(
            Drive(
                "D1",
                core_detuning(basis, DEFECT_DETUNING, "D1_F2_F2p"),
                rabi_frequency(DEFECT_INTENSITY, basis.reduced_dipole["D1"]),
                defect.self_broadening,
            )
        )
        widths["D1"] = defect.doppler_width
    else:
        pass
    return tuple(drives), widths, fluid


def _solve(velocity, *, sup, drives, widths, rates, solver):
    """Steady states x of a batch of velocity classes."""
    shifted = velocity_class_drives(drives, widths, velocity)
    liouvillian = assemble_drives(sup, shifted, rates.transit, rates.ground_relaxation)
    return steady_state(liouvillian, rates.transit * sup.thermal, sup.trace_row, solver)


def main() -> None:
    """Time each configuration and print one JSON line per configuration."""
    args = _arguments()
    velocity = jnp.linspace(-VELOCITY_SPAN, VELOCITY_SPAN, args.batch)
    for label, lines, polarisation, full in CONFIGS:
        basis = build_basis(ISOTOPE, lines, "zeeman")
        build = build_full_superoperators if full else build_superoperators
        sup = build(basis, polarisation=polarisation)
        drives, widths, rates = _drives(basis)
        solve = jax.jit(
            functools.partial(
                _solve,
                sup=sup,
                drives=drives,
                widths=widths,
                rates=rates,
                solver=args.solver,
            )
        )

        solve(velocity).block_until_ready()
        times = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            solve(velocity).block_until_ready()
            times.append(time.perf_counter() - start)
        print(
            json.dumps(
                {
                    "config": label,
                    "N": int(sup.constant.shape[0]),
                    "batch": args.batch,
                    "solver": args.solver,
                    "median_s": float(np.median(times)),
                    "per_class_us": float(np.median(times)) / args.batch * 1e6,
                    "backend": jax.default_backend(),
                    "machine": platform.machine(),
                    "processor": platform.processor(),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
