"""Tier-3 chi(r) of both beams of the two-beam reference case on one slab, beside tier 2.

Usage: uv run --no-sync python benchmarks/bench_reference_beams.py [--atoms 4096]
    [--burn-in 10] [--samples 20] [--step 1e-6] [--field-tolerance 0.5]
    [--collisions hard_sphere|strong|transverse|none]
Fluid on D2 and defect on D1 (docs/research/checks/two_beam_reference.py), co-propagating with
crossed polarisations, in a small cell of radius CELL_RADIUS so that the defect's bins hold
enough test atoms: tier 3 (relax_slab, two beams on the 512-unknown crossed sector, segments
cut by --field-tolerance) beside tier 2 (build_two_beam_table, chi_maps) on the same window,
the same cell and the same beams. Prints the configuration, the wall times (tier 3 includes
its compilation, tier 2 its table build) and, per beam and radial bin, tier-3 chi with its
standard error beside the area mean of tier 2's chi over the bin's pixels. Cost: 63 matrix
exponentials/s of the 512-unknown generator on an Apple M3 Max CPU (measured 2026-12-04 on
128 atoms, one constant-field step of 1 us each), and 3.35 of them per atom-step in this cell at the default
field tolerance (2.47 segments, measured on 8192 atoms): the default 1.2e5 atom-steps take
about 1.8 h there. An RTX 3050 has 1/64-rate float64, slower than that CPU. --atoms 64
--burn-in 1 --samples 1 is a smoke run.
"""

import argparse
import dataclasses
import json
import platform
import time

import jax
import numpy as np
from alkalichi.ballistic import plane_grid
from alkalichi.basis import build_basis
from alkalichi.liouvillian import build_superoperators
from alkalichi.nonlocal_chi import chi_maps, default_transport, two_beam_medium
from alkalichi.propagation import field_intensity, gaussian_field
from alkalichi.pumping import (
    TWO_BEAM_LINES,
    TWO_BEAM_POLARISATION,
    build_two_beam_table,
)
from alkalichi.reference import (
    ReferenceMedium,
    Sampling,
    reference_beam,
    relax_slab,
    thermal_atoms,
)
from alkalichi.susceptibility import collision_rates, core_detuning
from bench_reference import COLLISIONS, _bin_means, _kinetics

jax.config.update("jax_enable_x64", True)

T_OWNER = 423.15  # K; owner 2026-12-01, 150 C
BEAMS = {  # line: (Hz from the reference transition, reference, W, waist m); owner 2026-12-04
    "D2": (-8e9, "F2_F3p", 5.0, 2.3e-3),  # fluid
    "D1": (2e9, "D1_F2_F2p", 90e-3, 80e-6),  # defect
}
CELL_RADIUS = 0.5e-3  # m; small cell: the bins inside the defect's 80 um hold (r / R)^2 of the atoms
PIXEL = 8e-6  # m; a tenth of the defect waist
WINDOW = 128  # pixels per side: 1.02 mm, the whole cell
ATOMS = 4096  # test atoms of the default run
STEP = 1e-6  # s; transport step, >> 1 / Gamma = 26 ns
BURN_IN = 10  # steps; 10 us, about 6 wall-to-wall flights of 2 R / u = 3.4 us
SAMPLES = 20  # estimator steps
FIELD_TOLERANCE = 0.5  # Sampling.field_tolerance; the default with two beams; an atom crossing an 80 um beam lands within 9.1e-4 of the pumping closed form at 0.5, 8.6e-2 at 1 (tests/test_reference_beams.py case)
BINS = 20  # radial bins of chi(r), 25 um each
SEED = 0  # thermal_atoms key
TRANSPORT_SEED = 1  # relax_slab key
UM_PER_M = 1e6
TIME_DIGITS = 2  # decimals of the printed wall times, s


def _arguments() -> argparse.Namespace:
    """Command-line arguments of the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atoms", type=int, default=ATOMS)
    parser.add_argument(
        "--burn-in", type=int, default=BURN_IN, help="steps before the estimator"
    )
    parser.add_argument("--samples", type=int, default=SAMPLES, help="estimator steps")
    parser.add_argument("--step", type=float, default=STEP, help="transport step, s")
    parser.add_argument(
        "--field-tolerance",
        type=float,
        default=FIELD_TOLERANCE,
        help="Sampling.field_tolerance (inf: one step per segment)",
    )
    parser.add_argument(
        "--collisions",
        default=COLLISIONS[0],
        choices=COLLISIONS,
        help="tier 3's velocity-changing collisions, as benchmarks/bench_reference.py",
    )
    return parser.parse_args()


def _configuration(args: argparse.Namespace) -> dict:
    """The run's configuration, printed before and with the wall times."""
    return {
        "machine": platform.machine(),
        "devices": str(jax.devices()),
        "temperature_K": T_OWNER,
        "beams": BEAMS,
        "cell_radius_m": CELL_RADIUS,
        "window": WINDOW,
        "pixel_m": PIXEL,
        "atoms": args.atoms,
        "step_s": args.step,
        "burn_in_steps": args.burn_in,
        "sample_steps": args.samples,
        "atom_steps": args.atoms * (args.burn_in + args.samples),
        "field_tolerance": args.field_tolerance,
        "collisions": args.collisions,
    }


def _tier3(args: argparse.Namespace, grid, intensity, edges: np.ndarray):
    """relax_slab of both beams from cold, and its wall time with compilation, s."""
    basis = build_basis("Rb87", ("D1", "D2"), "zeeman")
    beams = tuple(
        reference_beam(
            basis,
            line,
            core_detuning(basis, BEAMS[line][0], BEAMS[line][1]),
            collision_rates(basis, line, T_OWNER, BEAMS[line][3]),
        )
        for line in TWO_BEAM_LINES
    )
    medium = ReferenceMedium(
        build_superoperators(basis, polarisation=TWO_BEAM_POLARISATION),
        beams,
        dataclasses.replace(_kinetics(args.collisions), radius=CELL_RADIUS),
    )
    sampling = Sampling(
        args.step, args.burn_in, args.samples, edges, args.field_tolerance
    )
    start = time.perf_counter()
    atoms = thermal_atoms(jax.random.key(SEED), args.atoms, medium)
    result = relax_slab(
        medium, sampling, grid, intensity, atoms, jax.random.key(TRANSPORT_SEED)
    )
    result.chi.block_until_ready()
    return result, time.perf_counter() - start


def _tier2(grid, intensity):
    """chi_maps of the same slab, line name to chi, and its wall time with the table build, s."""
    start = time.perf_counter()
    table = build_two_beam_table(T_OWNER, BEAMS["D2"][0], BEAMS["D1"][0])
    medium = two_beam_medium(grid, table, default_transport(table, CELL_RADIUS))
    chi, _ = chi_maps(medium, *intensity)
    for value in chi.values():
        value.block_until_ready()
    return chi, time.perf_counter() - start


def main() -> None:
    """Relax one two-beam slab from cold and print chi(r) of each beam beside tier 2."""
    args = _arguments()
    x = (np.arange(WINDOW) - WINDOW / 2) * PIXEL
    grid = plane_grid(x, x, CELL_RADIUS)
    intensity = np.stack(
        [
            np.asarray(field_intensity(gaussian_field(grid, power, waist)))
            for _, _, power, waist in (BEAMS[line] for line in TWO_BEAM_LINES)
        ]
    )
    edges = np.linspace(0.0, CELL_RADIUS, BINS + 1)
    config = _configuration(args)
    print(json.dumps(config))
    result, tier3_seconds = _tier3(args, grid, intensity, edges)
    tier2, tier2_seconds = _tier2(grid, intensity)
    timing = {
        "tier3_wall_s": round(tier3_seconds, TIME_DIGITS),
        "tier3_atom_steps_per_s": round(config["atom_steps"] / tier3_seconds),
        "tier2_wall_s": round(tier2_seconds, TIME_DIGITS),
    }
    print(json.dumps(config | timing))
    radius = np.hypot(x[:, None], x[None, :])
    print("line r_in_um r_out_um Re_chi3 sRe Im_chi3 sIm Re_chi2 Im_chi2")
    for index, line in enumerate(TWO_BEAM_LINES):
        tier2_bins = _bin_means(np.asarray(tier2[line]), radius, edges)
        for b in range(BINS):
            chi = complex(result.chi[index, b])
            error = complex(result.error[index, b])
            print(
                f"{line} {edges[b] * UM_PER_M:.0f} {edges[b + 1] * UM_PER_M:.0f} "
                f"{chi.real:.5e} {error.real:.1e} {chi.imag:.5e} {error.imag:.1e} "
                f"{tier2_bins[b].real:.5e} {tier2_bins[b].imag:.5e}"
            )


if __name__ == "__main__":
    main()
