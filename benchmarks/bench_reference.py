"""Wall time and chi(r) of one tier-3 slab (relax_slab) at the owner regime, beside tier 2.

Usage: uv run python benchmarks/bench_reference.py [--atoms 100000] [--burn-in 40] [--samples 20]
    [--step 1e-6] [--full-table] [--collisions hard_sphere|strong|transverse|none]
Prints the configuration, then the wall times (tier 3 includes its compilation) and, per radial
bin, tier-3 chi with its standard error beside the area average of tier 2's chi_map over the
same bin. The default run is 6e6 atom-steps: 25 min on an Apple M3 Max CPU (3.9e3 atom-steps/s
on the production basis, measured 2026-12-02 at the defaults with other jobs running);
--atoms 4096 is 2.5e5 atom-steps, about 60 s at that rate. --collisions degrades tier 3's
collisions toward tier 2's closure (alkalichi.transport.CollisionModel; none: sigma_vc = 0).
"""

import argparse
import dataclasses
import json
import platform
import time

import jax
import numpy as np
from alkalichi.ballistic import plane_grid
from alkalichi.constants import CELL_RADIUS
from alkalichi.nonlocal_chi import chi_map, default_transport, nonlocal_medium
from alkalichi.propagation import field_intensity, gaussian_field
from alkalichi.pumping import build_pumping_table
from alkalichi.reference import Sampling, reference_medium, relax_slab, thermal_atoms
from alkalichi.susceptibility import collision_rates, core_detuning
from alkalichi.table import production_basis
from alkalichi.transport import CollisionModel, default_kinetics

T_OWNER = 423.15  # K; owner 2026-12-01
WAIST = 2.23e-3  # m; owner 2026-12-01
DETUNING = -2.5e9  # Hz from F2_F3p; owner working point 2026-12-02 (~150 rad at 5 W)
POWER = 5.0  # W; owner working point 2026-12-02
PIXEL = 100e-6  # m; window pixel, 22 per waist (benchmarks/bench_slab_stages.py)
WINDOW = 128  # pixels per side: 12.8 mm, inside the 25.4 mm cell; edge I = 7e-8 I_0
LINE = "D2"  # driven line
ATOMS = 100_000  # test atoms of the default run
STEP = 1e-6  # s; transport step, >> 1 / Gamma = 26 ns
BURN_IN = 40  # steps; 40 us from cold (NOTES)
SAMPLES = 20  # estimator steps
LENGTH = 0.2  # m; owner cell length, the z period of the test atoms
BINS = 12  # radial bins of chi(r)
BIN_RANGE = 3.0  # outer edge / waist: I = 1.5e-8 I_0 beyond
SEED = 0  # thermal_atoms key
TRANSPORT_SEED = 1  # relax_slab key
MM_PER_M = 1e3
TIME_DIGITS = 2  # decimals of the printed wall times, s
NO_COLLISIONS = "none"  # --collisions value for sigma_vc = 0
COLLISIONS = (*(model.value for model in CollisionModel), NO_COLLISIONS)


def _arguments() -> argparse.Namespace:
    """Command-line arguments of the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atoms", type=int, default=ATOMS)
    parser.add_argument(
        "--burn-in", type=int, default=BURN_IN, help="steps before the estimator"
    )
    parser.add_argument("--samples", type=int, default=SAMPLES, help="estimator steps")
    parser.add_argument(
        "--step",
        type=float,
        default=STEP,
        help="transport step, s (halve it with"
        " doubled --burn-in and --samples to check the step error)",
    )
    parser.add_argument(
        "--full-table",
        action="store_true",
        help="tier 2 keeps all 8 ground populations (build_pumping_table use_reflection=False)",
    )
    parser.add_argument(
        "--collisions",
        default=COLLISIONS[0],
        choices=COLLISIONS,
        help="tier 3's velocity-changing collisions: hard spheres, a fresh thermal velocity"
        " at the mean rate, tier 2's closure (v_x, v_y fresh, v_z kept), or none",
    )
    return parser.parse_args()


def _bin_means(values: np.ndarray, radius: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Mean of a window map over the pixels of each radial bin."""
    index = np.digitize(radius, edges) - 1
    return np.array([values[index == b].mean() for b in range(edges.size - 1)])


def _kinetics(collisions: str):
    """Tier 3's kinetics for a --collisions value: a CollisionModel, or sigma_vc = 0."""
    kinetics = default_kinetics(T_OWNER, LENGTH)
    if collisions == NO_COLLISIONS:
        return dataclasses.replace(kinetics, cross_section=0.0)
    else:
        return dataclasses.replace(kinetics, model=CollisionModel(collisions))


def _configuration(args: argparse.Namespace) -> dict:
    """The run's configuration, printed before and with the wall times."""
    return {
        "machine": platform.machine(),
        "devices": str(jax.devices()),
        "temperature_K": T_OWNER,
        "waist_m": WAIST,
        "detuning_Hz": DETUNING,
        "power_W": POWER,
        "window": WINDOW,
        "pixel_m": PIXEL,
        "atoms": args.atoms,
        "step_s": args.step,
        "burn_in_steps": args.burn_in,
        "sample_steps": args.samples,
        "atom_steps": args.atoms * (args.burn_in + args.samples),
        "full_table": args.full_table,
        "collisions": args.collisions,
    }


def _tier3(args: argparse.Namespace, grid, intensity, edges: np.ndarray):
    """relax_slab from cold at the owner regime, and its wall time with compilation, s."""
    basis = production_basis()
    medium = reference_medium(
        basis=basis,
        line=LINE,
        detuning=core_detuning(basis, DETUNING),
        rates=collision_rates(basis, LINE, T_OWNER, WAIST),
        kinetics=_kinetics(args.collisions),
    )
    sampling = Sampling(
        step=args.step, burn_in=args.burn_in, samples=args.samples, edges=edges
    )
    start = time.perf_counter()
    atoms = thermal_atoms(jax.random.key(SEED), args.atoms, medium)
    result = relax_slab(
        medium=medium,
        sampling=sampling,
        grid=grid,
        intensity=intensity,
        atoms=atoms,
        key=jax.random.key(TRANSPORT_SEED),
    )
    result.chi.block_until_ready()
    return result, time.perf_counter() - start


def _tier2(full_table: bool, grid, intensity):
    """chi_map of the same slab, and its wall time with the table build, s."""
    start = time.perf_counter()
    table = build_pumping_table(T_OWNER, DETUNING, use_reflection=not full_table)
    chi, _ = chi_map(nonlocal_medium(grid, table, default_transport(table)), intensity)
    chi.block_until_ready()
    return chi, time.perf_counter() - start


def main() -> None:
    """Relax one slab from cold under the owner beam and print chi(r) beside tier 2."""
    args = _arguments()
    x = (np.arange(WINDOW) - WINDOW / 2) * PIXEL
    grid = plane_grid(x, x, CELL_RADIUS)
    intensity = field_intensity(gaussian_field(grid, POWER, WAIST))
    edges = np.linspace(0.0, BIN_RANGE * WAIST, BINS + 1)
    config = _configuration(args)
    print(json.dumps(config))
    result, tier3_seconds = _tier3(args, grid, intensity, edges)
    tier2, tier2_seconds = _tier2(args.full_table, grid, intensity)
    timing = {
        "tier3_wall_s": round(tier3_seconds, TIME_DIGITS),
        "tier3_atom_steps_per_s": round(config["atom_steps"] / tier3_seconds),
        "tier2_wall_s": round(tier2_seconds, TIME_DIGITS),
    }
    print(json.dumps(config | timing))
    radius = np.hypot(x[:, None], x[None, :])
    tier2_bins = _bin_means(np.asarray(tier2), radius, edges)
    print("r_in_mm r_out_mm Re_chi3 sRe Im_chi3 sIm Re_chi2 Im_chi2")
    for b in range(BINS):
        chi, error = complex(result.chi[b]), complex(result.error[b])
        print(
            f"{edges[b] * MM_PER_M:.3f} {edges[b + 1] * MM_PER_M:.3f} {chi.real:.5e} "
            f"{error.real:.1e} {chi.imag:.5e} {error.imag:.1e} "
            f"{tier2_bins[b].real:.5e} {tier2_bins[b].imag:.5e}"
        )


if __name__ == "__main__":
    main()
