"""M0 D n5s: one march at the working point (87Rb, 150 C, -2.5 GHz from F2_F3p, 5 W, w 2.23 mm,
K 64, record table n_v 19); per slab: wall, evaluations, chi on the grid, ln R, the excited
fraction n_e on the photon nodes, Gamma_self / Gamma_self(N) and p there.

    uv run --no-sync python measure.py <table.pkl> <radial|plane> <points> <method> <warm> <out.npz> [--stock]
"""
import pickle
import sys
import time

import numpy as np
from alkalichi import closures, slab
from alkalichi.ballistic import plane_grid, radial_grid
from alkalichi.constants import CELL_RADIUS
from alkalichi.nonlocal_chi import chi_map, default_transport, nonlocal_medium
from alkalichi.pumping import trapped_slice
from alkalichi.rates import redistributed_share

POWER = 5.0  # W
WAIST = 2.23e-3  # m
RADIAL_EXTENT = 25e-3  # m (convergence.py RADIAL_EXTENT)
POWER_RATIO = 0.99  # warm slabs (s3_record.py)
PHOTON_NODES = 64


def gaussian(r, power):
    return 2 * power / (np.pi * WAIST**2) * np.exp(-2 * r**2 / WAIST**2)


def excited(medium, intensity, state):
    """n_e per atom on the photon nodes at the closed state (sum_F of the decay rows)."""
    photon = medium.trapping
    closed = state.trapping
    rates = closed.rates
    extra = getattr(closed, "broadening", None)
    if extra is None:
        tables = trapped_slice(photon.trapped, closures._axis_rates(rates))[:3]
        (decay,) = closures._contracted_rows(photon, rates, (photon.trapped.decay,))
    else:
        tables = slab._slab_tables(photon, rates, extra)[:3]
        (decay,) = closures._contracted_rows(photon, rates, extra, (photon.trapped.decay,))
    (values,) = closures._node_values(medium, photon, intensity, (state.deviation, tables), (decay,))
    return values.sum(axis=0), extra


def main():
    path, kind, points, method, warm, out = sys.argv[1:7]
    points, warm = int(points), int(warm)
    trapped = pickle.loads(open(path, "rb").read())
    transport = default_transport(trapped.table)
    if kind == "radial":
        grid = radial_grid(points, RADIAL_EXTENT)
        radius = np.asarray(grid.r)
    else:
        x = np.linspace(-CELL_RADIUS, CELL_RADIUS, points)
        grid = plane_grid(x, x, CELL_RADIUS)
        radius = np.hypot(x[:, None], x[None, :])
    medium = nonlocal_medium(grid, trapped.table, transport, trapping=trapped, photon_nodes=PHOTON_NODES)
    gamma = trapped.decay_rate
    gamma_self = float(trapped.collision.self_broadening)
    print(f"Gamma {gamma:.6e} Gamma_self(N) {gamma_self:.6e} p(N) {redistributed_share(gamma, gamma_self):.5f}", flush=True)
    state, arrays = None, {"radius": radius, "photon_radius": medium.trapping.radius}
    for index in range(1 + warm):
        intensity = gaussian(radius, POWER * POWER_RATIO**index)
        clock = time.perf_counter()
        chi, state = chi_map(medium, intensity, state, method=method)
        wall = time.perf_counter() - clock
        closed = state.trapping
        n_e, extra = excited(medium, intensity, state)
        ratio = np.ones_like(n_e) if extra is None else np.exp(np.asarray(extra))
        p = redistributed_share(gamma, gamma_self * ratio)
        print(
            f"slab {index} wall {wall:.2f} s evals {closed.evaluations} slab {closed.slab_seconds:.2f} "
            f"photon {closed.photon_seconds:.2f} residual {closed.residual:.2e} lnR0 {np.log(closed.rates[:, 0])} "
            f"n_e(0) {n_e[0]:.4f} n_e(R) {n_e[-1]:.4f} max {n_e.max():.4f} ratio(0) {ratio[0]:.4f} p(0) {p[0]:.4f}",
            flush=True,
        )
        arrays |= {f"chi{index}": np.asarray(chi), f"lnR{index}": np.log(closed.rates), f"ne{index}": n_e,
                   f"ratio{index}": ratio, f"wall{index}": wall, f"evals{index}": closed.evaluations}
    np.savez_compressed(out, **arrays)


main()
