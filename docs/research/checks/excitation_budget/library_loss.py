"""Working-point check of the library excitation loss against the prototype (closure_loss.out).

    uv run --no-sync python docs/research/checks/excitation_budget/library_loss.py <table.pkl>

<table.pkl> is closure_table.py's pickle. Cold closures at the record working point (closure_loss.py's grid and beam): stock, the full
loss, pooling + Penning alone, fine structure alone. Prototype rows to compare: "no loss"
-7.439 / -6.411, "all, D1 all lost" -7.140 / -5.734 (R_F(0) 1.601e7 / 1.549e8, Im chi(0) 2.3065e-6).
"""

import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from alkalichi.ballistic import radial_grid
from alkalichi.constants import RB87, SPEED_OF_LIGHT
from alkalichi.nonlocal_chi import chi_map, default_transport, nonlocal_medium
from alkalichi.rates import excitation_loss, number_density
from budget import TEMPERATURE, beam
from closure_loss import METHOD, PHOTON_NODES, RADIAL_EXTENT, RADIAL_NODES, phase_rates


def main():
    trapped = pickle.loads(Path(sys.argv[1]).read_bytes())
    grid = radial_grid(RADIAL_NODES, RADIAL_EXTENT)
    radius = np.asarray(grid.r)
    intensity = beam(radius)
    wavenumber = 2 * np.pi * RB87.lines[trapped.table.line].frequency / SPEED_OF_LIGHT
    full = excitation_loss(TEMPERATURE, RB87, number_density(TEMPERATURE))
    print(full, flush=True)
    cases = {
        "stock": None,
        "all": full,
        "pooling + Penning": full._replace(fine_structure=0.0),
        "fine structure": full._replace(pooling=0.0),
    }
    print("| case | R_F(0), s^-1 | axis, rad/mm | 2 mm | axis - 2 mm | Im chi(0), 1e-6 | evaluations | wall, s |")
    print("|" + "---|" * 8, flush=True)
    for done, (name, loss) in enumerate(cases.items(), start=1):
        medium = nonlocal_medium(
            grid,
            trapped.table,
            default_transport(trapped.table),
            trapping=trapped,
            photon_nodes=PHOTON_NODES,
            excitation_loss=loss,
        )
        clock = time.perf_counter()
        chi, state = chi_map(medium, intensity, None, method=METHOD)
        wall = time.perf_counter() - clock
        chi = np.asarray(chi)
        axis, probe = phase_rates(chi, radius, wavenumber)
        rates = state.trapping.rates[:, 0]
        print(
            f"| {name} | {rates[0]:.4e} / {rates[1]:.4e} | {axis:.4f} | {probe:.4f} | "
            f"{axis - probe:.4f} | {1e6 * chi.imag[0]:.4f} | {state.trapping.evaluations} | {wall:.1f} |",
            flush=True,
        )
        print(f"closure {done}/{len(cases)} done in {wall:.0f} s", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
