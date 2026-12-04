"""Throughput and step error of tier 3's internal evolution (trajectory.advance), as one JSON line.

Usage: uv run python benchmarks/bench_trajectory.py [--basis sector|full] [--atoms 10000]
    [--step 1e-7] [--repeats 3] [--backend cpu|cuda]
One jitted trajectory.advance of --atoms atoms over one step of --step s at the owner cell
(150 C, -2 GHz, transit off as tier 3 passes it), from the thermal state: Rabi frequencies
uniform in [0, Omega(peak)] of the 5 W, 2.23 mm beam, Doppler shifts Maxwellian. Wall s is the
best of --repeats calls after one that compiles. "flop_per_atom_step" is nominal: 2 m^3 per
matrix product of the [13/13] Pade with its squarings and 8/3 m^3 for its LU solve, m the
augmented size, at the most squarings of the checked atoms. Accuracy: the step of REFERENCE_ATOMS
atoms against exp(L h) [x, 1] by eigendecomposition (NumPy), max |dx|.
"""

import argparse
import functools
import json
import math
import os
import platform
import time

import jax
import jax.numpy as jnp
import numpy as np
from alkalichi import trajectory
from alkalichi.liouvillian import build_full_superoperators, build_superoperators
from alkalichi.steady import Drive
from alkalichi.susceptibility import collision_rates, core_detuning, rabi_frequency
from alkalichi.table import production_basis

T_OWNER = 423.15  # K; owner 2026-12-01
WAIST = 2.23e-3  # m; owner 2026-12-01
DETUNING = -2e9  # Hz from F2_F3p; owner production detuning
POWER = 5.0  # W; upper owner power
PEAK_INTENSITY = 2 * POWER / (math.pi * WAIST**2)  # W/m^2; on-axis Gaussian, 64 W/cm^2
LINE = "D2"  # driven line
ATOMS = (
    10_000  # atoms per step; the earlier figure, 4.4e3 atom-steps/s (README "Tier 3")
)
STEP = 1e-7  # s; step of the earlier figure
REPEATS = 3  # timed calls, best kept
REFERENCE_ATOMS = 8  # atoms checked against the eigendecomposition
SEED = 0  # atom draws
LU_SOLVE_CUBES = 8 / 3  # LU (2/3 m^3) and m right-hand sides (2 m^3), in units of m^3
PRODUCT_CUBES = 2  # flop of one m x m matrix product, in units of m^3
PADE13_PRODUCTS = 6  # matrix products of the [13/13] Pade (Higham 2005, Algorithm 2.3)
BASES = {
    "sector": build_superoperators,
    "full": build_full_superoperators,
}  # production basis (106 real unknowns) or the full density matrix (576)
GIGA = 1e9  # flop per GFLOP
MS = 1e3  # ms per s


def _arguments() -> argparse.Namespace:
    """Command-line arguments of the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="cpu", help="JAX platform: cpu or cuda")
    parser.add_argument("--basis", default="sector", choices=sorted(BASES))
    parser.add_argument("--atoms", type=int, default=ATOMS, help="atoms per step")
    parser.add_argument("--step", type=float, default=STEP, help="step h, s")
    parser.add_argument("--repeats", type=int, default=REPEATS, help="timed calls")
    return parser.parse_args()


def _best_seconds(function, arguments: tuple, repeats: int) -> float:
    """Best wall time of repeats calls after a warm-up call, s."""
    jax.block_until_ready(function(*arguments))
    best = math.inf
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(function(*arguments))
        best = min(best, time.perf_counter() - start)
    return best


def _eigen_reference(
    generator: np.ndarray, state: np.ndarray, step: float
) -> np.ndarray:
    """exp(generator step) [state, 1] by eigendecomposition, without the last coordinate."""
    values, vectors = np.linalg.eig(generator * step)
    propagator = (vectors * np.exp(values)) @ np.linalg.inv(vectors)
    return (propagator @ np.append(state, 1.0)).real[:-1]


def _atoms(rates, peak_rabi: float, count: int) -> tuple[jax.Array, jax.Array]:
    """Rabi frequencies uniform in [0, peak_rabi] and Maxwellian Doppler shifts, rad/s."""
    rng = np.random.default_rng(SEED)
    rabi = peak_rabi * rng.uniform(0.0, 1.0, count)
    spread = float(rates.doppler_width) / math.sqrt(2)  # k sqrt(k_B T / m)
    return jnp.asarray(rabi), jnp.asarray(spread * rng.standard_normal(count))


def _step_error(out, rabi, doppler, step: float, model: dict) -> tuple[float, int]:
    """Max |dx| of the first REFERENCE_ATOMS atoms against the eigendecomposition, and squarings."""
    sup, rates, delta = model["sup"], model["rates"], model["delta"]
    errors, squarings = [], 0
    for k in range(REFERENCE_ATOMS):
        generator = np.asarray(
            trajectory._augmented_generator(
                (
                    Drive(
                        LINE,
                        delta + doppler[k],
                        rabi[k],
                        rates.self_broadening,
                        rates.trapping,
                    ),
                ),
                sup=sup,
                transit=rates.transit,
                ground_relaxation=rates.ground_relaxation,
            )
        )
        norm = np.abs(generator * step).sum(axis=0).max()
        squarings = max(squarings, math.ceil(math.log2(norm / trajectory.PADE13_THETA)))
        reference = _eigen_reference(generator, np.asarray(sup.thermal), step)
        errors.append(np.abs(out[k] - reference).max())
    return float(max(errors)), squarings


def main() -> None:
    """Time one step of the atoms and print the configuration, rate and step error."""
    args = _arguments()
    jax.config.update("jax_platforms", args.backend)
    jax.config.update("jax_enable_x64", True)
    basis = production_basis()
    sup = BASES[args.basis](basis)
    rates = collision_rates(basis, LINE, T_OWNER, WAIST)._replace(transit=0.0)
    delta = core_detuning(basis, DETUNING)
    peak = float(rabi_frequency(PEAK_INTENSITY, basis.reduced_dipole[LINE]))
    rabi, doppler = _atoms(rates, peak, args.atoms)
    states = trajectory.thermal_states(sup, args.atoms)
    advance = jax.jit(
        functools.partial(
            trajectory.advance, sup=sup, line=LINE, detuning=delta, rates=rates
        )
    )
    seconds = _best_seconds(advance, (states, rabi, doppler, args.step), args.repeats)
    out = np.asarray(advance(states, rabi, doppler, args.step))
    model = {"sup": sup, "rates": rates, "delta": delta}
    error, squarings = _step_error(out, rabi, doppler, args.step, model)
    size = sup.thermal.size + 1
    flop = (PRODUCT_CUBES * (PADE13_PRODUCTS + squarings) + LU_SOLVE_CUBES) * size**3
    print(json.dumps({
        "machine": platform.machine(), "system": platform.system(), "cpu_count": os.cpu_count(),
        "load_average": [round(x, 2) for x in os.getloadavg()], "jax": jax.__version__,
        "device": jax.devices()[0].device_kind, "basis": args.basis, "unknowns": size - 1,
        "temperature_k": T_OWNER, "detuning_hz": DETUNING, "peak_intensity_w_m2": PEAK_INTENSITY,
        "atoms": args.atoms, "step_s": args.step, "repeats": args.repeats, "squarings": squarings,
        "ms": MS * seconds, "atom_steps_per_s": args.atoms / seconds, "flop_per_atom_step": flop,
        "gflops": flop * args.atoms / seconds / GIGA, "max_error_vs_eig": error,
    }))  # fmt: skip


if __name__ == "__main__":
    main()
