"""Error of the "mixed" solver against "float64" on the owner table, against the phase budget.

Usage: uv run python benchmarks/precision.py [--devices 16] [--backend cpu]
"""

import argparse
import math
import os
from unittest import mock

import numpy as np

WAIST = 2.23e-3  # m; owner 2026-12-01
DETUNINGS = (-2e9, -5e9)  # Hz from F2_F3p; owner production and far detunings


def _arguments() -> argparse.Namespace:
    """Command-line arguments of the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="cpu", help="JAX platform: cpu or cuda")
    parser.add_argument("--devices", type=int, default=1, help="CPU devices")
    return parser.parse_args()


def main() -> None:
    """Print max |delta chi|, its phase over CELL_LENGTH and the chi_zero error per detuning."""
    args = _arguments()
    os.environ["JAX_PLATFORMS"] = (
        args.backend if args.backend == "cpu" else f"{args.backend},cpu"
    )  # cpu stays reachable for jax.devices("cpu")
    import jax

    jax.config.update("jax_num_cpu_devices", args.devices)
    from alkalichi import native
    from alkalichi.steady import REFINEMENT_STEPS
    from alkalichi.table import CELL_LENGTH, PHASE_TARGET, build_chi_table
    from reference_common import T_OWNER

    print(
        f"jax {jax.__version__}, {jax.devices()[0].device_kind}, steps {REFINEMENT_STEPS}"
    )
    for detuning in DETUNINGS:
        # the direct method, as without the native extension: its JAX solvers are what this benchmark compares
        with mock.patch.object(native, "available", return_value=False):
            double = build_chi_table(T_OWNER, WAIST, detuning, solver="float64")
            mixed = build_chi_table(T_OWNER, WAIST, detuning, solver="mixed")
        k = 2 * math.pi / double.wavelength
        error = np.abs(mixed.chi - double.chi)
        relative = np.max(error / np.abs(double.chi))
        zero = abs(mixed.chi_zero - double.chi_zero) / abs(double.chi_zero)
        phase = k * CELL_LENGTH * np.max(error) / 2
        print(
            f"{detuning / 1e9:+.0f} GHz, n_velocity {double.n_velocity}: max |dchi| {np.max(error):.3e},"
            f" max rel {relative:.3e}, chi_zero rel {zero:.3e},"
            f" phase {phase:.3e} rad (target {PHASE_TARGET:.3e})"
        )


if __name__ == "__main__":
    main()
