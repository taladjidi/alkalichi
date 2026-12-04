"""chi error vs GMRES tolerance at sigma_vc = 2.5e-17 m^2 (patched default_transport), 87Rb 150 C, 5 W, cold.

Usage: uv run python benchmarks/profiles/2026-12-04-sigma-vc-tolerance.py [case ...]   (C1..C5; default all)
Error = max|dchi - dchi_ref| / max|dchi_ref|, dchi = chi - chi(dark), reference tolerance 1e-10.
Calls: operator calls per velocity class (min-max over classes), counted as benchmarks/bench_slab_gmres.py
(_class_calls, JAX GMRES with the counting convolution, same tolerance) -- also for the native cases (same system).
Time: wall time of a second identical chi_map call after a warm-up call (jit/library setup excluded).
"""

# ruff: noqa: E402, I001
import math
import os
import platform
import sys
import time

sys.path.insert(0, os.path.join(os.getcwd(), "benchmarks"))
import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
from alkalichi.constants import VELOCITY_CHANGING_CROSS_SECTION
from alkalichi.ballistic import plane_grid, radial_grid
from alkalichi.nonlocal_chi import (
    KRYLOV_DIMENSION,
    chi_map,
    default_transport,
    nonlocal_medium,
)
from alkalichi.pumping import build_pumping_table
import jax.numpy as jnp
from bench_slab_gmres import _class_calls
from bench_slab_stages import _drive_norms, _slab

T = 423.15  # K, 150 C
POWER = 5.0  # W
RADIUS = 25e-3  # m, docs/reference/tier2-accuracy.md:59-61
PIXEL = 100e-6  # m
WINDOW = 128  # pixels per side
REFERENCE = 1e-10
TOLERANCES = (1e-4, 1e-5, 2e-6, 1e-6, 1e-7, 1e-8)
CASES = {  # name: (kind, waist m, detuning Hz, nodes, table intensity_max W/m^2)
    "C1": ("radial", 2.23e-3, -2e9, 512, 1e8),
    "C2": ("radial", 2.23e-3, -2.5e9, 512, 1e8),
    "C3": ("plane", 2.23e-3, -2e9, WINDOW, 1e8),
    "C4": ("plane", 2.23e-3, -2.5e9, WINDOW, 1e8),
    "C5": (
        "radial",
        0.1e-3,
        -2.5e9,
        2048,
        1e12,
    ),  # peak 3.2e11 W/m^2 needs a wider table
}


def build(kind, waist, detuning, nodes, imax):
    table = build_pumping_table(T, detuning, intensity_min=1.0, intensity_max=imax)
    transport = default_transport(table)
    if kind == "radial":
        grid = radial_grid(nodes, RADIUS)
        r2 = np.asarray(grid.r) ** 2
    else:
        x = (np.arange(nodes) - nodes / 2) * PIXEL
        grid = plane_grid(x, x, transport.cell_radius)
        r2 = x[:, None] ** 2 + x[None, :] ** 2
    intensity = 2 * POWER / (math.pi * waist**2) * np.exp(-2 * r2 / waist**2)
    return nonlocal_medium(grid, table, transport), intensity


def run(name):
    kind, waist, detuning, nodes, imax = CASES[name]
    method = "native" if kind == "plane" else "jax"
    medium, intensity = build(kind, waist, detuning, nodes, imax)
    grid = medium.grid
    shapes = (grid.window_shape(), tuple(grid.box_shape), tuple(grid.offset))
    slab = _slab(medium, intensity, shapes)
    drive = _drive_norms(
        slab[0],
        jnp.asarray(medium.outside),
        jnp.asarray(medium.table.thermal),
        medium.mask,
        shapes[0],
        shapes[2],
    )
    dark = np.asarray(chi_map(medium, np.zeros_like(intensity), method=method)[0])
    ref = (
        np.asarray(chi_map(medium, intensity, tolerance=REFERENCE, method=method)[0])
        - dark
    )
    print(
        f"# {name} {kind} w={waist} det={detuning} nodes={nodes} method={method} sigma_vc={VELOCITY_CHANGING_CROSS_SECTION:g}",
        flush=True,
    )
    for tol in TOLERANCES:
        chi_map(medium, intensity, tolerance=tol, method=method)  # warm-up
        t0 = time.perf_counter()
        chi = (
            np.asarray(chi_map(medium, intensity, tolerance=tol, method=method)[0])
            - dark
        )
        dt = time.perf_counter() - t0
        err = np.abs(chi - ref).max() / np.abs(ref).max()
        counts = [
            _class_calls(medium, slab, shapes, drive, float(slab[4]), v, tol)[0]
            for v in range(int(slab[3].shape[0]))
        ]
        print(
            f"ROW {name} tol={tol:g} err={err:.3e} calls={min(counts)}-{max(counts)} (restart {KRYLOV_DIMENSION}) time={dt:.2f}s",
            flush=True,
        )


if __name__ == "__main__":
    print(
        "machine",
        platform.machine(),
        platform.platform(),
        "cpus",
        os.cpu_count(),
        "jax",
        jax.__version__,
        jax.devices(),
        flush=True,
    )
    for name in sys.argv[1:] or CASES:
        try:
            run(name)
        except (
            Exception
        ) as exc:  # record non-convergence, do not change solver constants
            print(f"FAIL {name}: {type(exc).__name__}: {exc}", flush=True)
