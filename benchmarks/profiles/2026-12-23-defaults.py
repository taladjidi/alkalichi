"""Timings of one checkout at its defaults: import, table builds and slab marches.

Usage (repo root, the package installed):
    uv run python benchmarks/profiles/2026-12-23-defaults.py <label> <method[,method]>

The methods are among native, metal and cuda; the results are in
2026-12-23-defaults.md. One JSON line is printed per build or march, tagged with
<label>. With "cuda" among the methods, the import time, the -2.5/-2 GHz two-beam
table and the radial march are skipped.
"""

import json
import subprocess
import sys
import time
from functools import partial

import numpy as np
from alkalichi import nonlocal_chi
from alkalichi.ballistic import plane_grid, radial_grid
from alkalichi.pumping import (
    build_pumping_table,
    build_trapped_table,
    build_two_beam_table,
)
from alkalichi.table import build_chi_table

TEMPERATURE = 423.15  # K
WAIST = 2.23e-3  # m
POWER = 5.0  # W
WINDOW = 12.8e-3  # m
SLABS = 10  # slabs per march
DEFECT_POWER = 0.14  # W
DEFECT_WAIST = 1e-3  # m
FLUID_DETUNING = -3.6423e9  # Hz
DEFECT_DETUNING = 2.5036e9  # Hz
ONE_BEAM_DETUNING = -2.5e9  # Hz
SECOND_DEFECT_DETUNING = -2.0e9  # Hz, beside ONE_BEAM_DETUNING
CHI_DETUNINGS_GHZ = (-2.0, 0.0)  # GHz
TRAPPED_DETUNINGS_GHZ = (-2.5, -0.25)  # GHz
GHZ = 1e9  # Hz
SIDES = (128, 256, 512)  # pixels
RADIAL_NODES = 1024  # nodes
SLAB_FACTOR = 0.99  # intensity of a slab over the one before
MARCHES = 3  # runs, the best is kept
BUILDS = 3  # repeats after the first
IMPORTS = 5  # fresh interpreters, the best is kept
SETTLED = 4  # first slab of the march median
RADIAL_EXTENT = 2  # radial grid radius, in cell radii
MS_PER_S = 1e3  # ms/s
MS_DECIMALS = 2  # decimals of the repeat and march times


def timed(function, *args, **kwargs):
    """Return the result of the call and its wall time in ms."""
    start = time.perf_counter()
    result = function(*args, **kwargs)
    return result, MS_PER_S * (time.perf_counter() - start)


def report(**row):
    """Print one JSON line."""
    print(json.dumps(row), flush=True)


def time_table(label, name, build, *args, repeats=BUILDS, **kwargs):
    """Time the first build and the best repeat, report them, return the table."""
    result, first = timed(build, *args, **kwargs)
    again = [timed(build, *args, **kwargs)[1] for _ in range(repeats)]
    report(
        label=label,
        table=name,
        first_ms=round(first, 1),
        again_ms=round(min(again), MS_DECIMALS),
    )
    return result


def gaussian(r2, power, waist):
    """Return the intensity (W/m^2) of a Gaussian beam at squared radius r2."""
    return 2 * power / (np.pi * waist**2) * np.exp(-2 * r2 / waist**2)


def one_beam_medium(x, table, transport):
    """Build the one-beam medium on the square plane grid of axis x."""
    grid = plane_grid(x, x, transport.cell_radius)
    return nonlocal_chi.nonlocal_medium(grid, table, transport)


def two_beam_medium(x, table, transport):
    """Build the two-beam medium, with no wall, on the square plane grid of axis x."""
    grid = plane_grid(x, x, np.inf)
    return nonlocal_chi.two_beam_medium(grid, table, transport)


def solve_one(medium, intensities, factor, state, method):
    """Solve one slab of the one-beam march and return its state."""
    (fluid,) = intensities
    chi, state = nonlocal_chi.chi_map(medium, factor * fluid, state, method=method)
    np.asarray(chi)
    return state


def solve_both(medium, intensities, factor, state, method):
    """Solve one slab of the two-beam march and return its state."""
    fluid, defect = intensities
    chi, state = nonlocal_chi.chi_maps(
        medium, factor * fluid, factor * defect, state, method=method
    )
    for value in chi.values() if isinstance(chi, dict) else chi:
        np.asarray(value)
    return state


def march(label, name, side, method, build, solve, intensities):
    """March the slabs on a fresh medium MARCHES times and report the best times."""
    runs = []
    for _ in range(MARCHES):
        medium, built = timed(build)
        state, walls = None, []
        for k in range(SLABS):
            state, ms = timed(solve, medium, intensities, SLAB_FACTOR**k, state, method)
            walls.append(ms)
        runs.append((built, walls[0], float(np.median(walls[SETTLED:]))))
    built, cold, warm = np.min(runs, axis=0)
    report(
        label=label,
        slab=name,
        side=side,
        method=method,
        classes=int(state.deviation.shape[0]),
        medium_ms=round(built, 1),
        cold_ms=round(cold, 1),
        march_ms=round(warm, MS_DECIMALS),
    )


def main():
    """Time the import, the table builds and the marches named on the command line."""
    label, methods = sys.argv[1], sys.argv[2].split(",")
    if "cuda" not in methods:
        command = [sys.executable, "-c", "import alkalichi.nonlocal_chi"]
        imports = [timed(subprocess.run, command)[1] for _ in range(IMPORTS)]
        report(label=label, table="import nonlocal_chi", again_ms=round(min(imports)))
    for ghz in CHI_DETUNINGS_GHZ:
        time_table(
            label,
            f"chi(I) {ghz} GHz",
            build_chi_table,
            TEMPERATURE,
            WAIST,
            ghz * GHZ,
        )
    one_beam = time_table(
        label,
        "pumping -2.5 GHz",
        build_pumping_table,
        TEMPERATURE,
        ONE_BEAM_DETUNING,
        cache=False,
    )
    for ghz in TRAPPED_DETUNINGS_GHZ:
        time_table(
            label,
            f"trapped {ghz} GHz",
            build_trapped_table,
            TEMPERATURE,
            ghz * GHZ,
            repeats=1,
            cache=False,
        )
    two = time_table(
        label,
        "two-beam -3.64/+2.50 GHz",
        build_two_beam_table,
        TEMPERATURE,
        FLUID_DETUNING,
        DEFECT_DETUNING,
        cache=False,
    )
    if "cuda" not in methods:
        time_table(
            label,
            "two-beam -2.5/-2 GHz",
            build_two_beam_table,
            TEMPERATURE,
            ONE_BEAM_DETUNING,
            SECOND_DEFECT_DETUNING,
            cache=False,
            repeats=1,
        )
    transport = nonlocal_chi.default_transport(one_beam)
    transport_two = nonlocal_chi.default_transport(two, cell_radius=np.inf)
    for side in SIDES:
        x = (np.arange(side) - side / 2) * WINDOW / side
        r2 = x[:, None] ** 2 + x[None, :] ** 2
        fluid = gaussian(r2, POWER, WAIST)
        defect = gaussian(r2, DEFECT_POWER, DEFECT_WAIST)
        for method in methods:
            march(
                label,
                "one beam",
                side,
                method,
                partial(one_beam_medium, x, one_beam, transport),
                solve_one,
                (fluid,),
            )
            march(
                label,
                "two beams",
                side,
                method,
                partial(two_beam_medium, x, two, transport_two),
                solve_both,
                (fluid, defect),
            )
    if "cuda" not in methods:
        grid = radial_grid(RADIAL_NODES, RADIAL_EXTENT * transport.cell_radius)
        march(
            label,
            "one beam radial",
            RADIAL_NODES,
            "native",
            partial(nonlocal_chi.nonlocal_medium, grid, one_beam, transport),
            solve_one,
            (gaussian(grid.r**2, POWER, WAIST),),
        )


if __name__ == "__main__":
    main()
