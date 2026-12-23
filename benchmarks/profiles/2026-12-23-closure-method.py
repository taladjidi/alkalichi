"""Metal against native for chi_map on trapped and transfer plane media.

The closures solve their slabs below metal.DEVICE_MARGIN, where the METAL_MIN_BOX_PIXELS timings do not apply.
Per medium, box and round: a cold slab, then SLABS - 1 warm ones (power x RATIO a slab). One JSON line per slab.
Run: python benchmarks/profiles/2026-12-23-closure-method.py [pixels ...] > closure_methods.jsonl
"""

import json
import os
import sys
import time

import numpy as np
from alkalichi.ballistic import plane_grid
from alkalichi.constants import CELL_RADIUS
from alkalichi.nonlocal_chi import chi_map, default_transport, nonlocal_medium
from alkalichi.pumping import build_pumping_table, build_trapped_table
from alkalichi.susceptibility import collision_rates
from alkalichi.table import production_basis

TEMPERATURE, DETUNING = 423.15, -2.5e9  # K, Hz: the working point
WAIST, POWER, RATIO = 2.23e-3, 5.0, 0.97  # m, W, power ratio of consecutive slabs
PIXELS = (
    [int(n) for n in sys.argv[1:]] or [160, 272]
)  # a side of a window as wide as the cell: boxes of 360^2 and 576^2 (137, box 288^2, leaves photon annuli of the default 64 nodes empty)
SLABS, ROUNDS = 4, 2
METHODS = ("native", "metal")


def media(pixels):
    """(name, medium) of the trapped and the transfer medium on a window as wide as the cell."""
    x = (
        (np.arange(pixels) - pixels // 2) * 2 * CELL_RADIUS / (pixels - 1)
    )  # a pixel on the axis, or the first photon annulus is empty
    grid = plane_grid(x, x, CELL_RADIUS)
    yield (
        "trapped",
        x,
        nonlocal_medium(
            grid, TRAPPED.table, default_transport(TRAPPED.table), trapping=TRAPPED
        ),
    )
    yield "transfer", x, nonlocal_medium(grid, TRANSFER, default_transport(TRANSFER))


def march(name, medium, x, method, turn):
    """March SLABS slabs and print a line for each; the chi of the last one."""
    beam = (
        2
        * POWER
        / (np.pi * WAIST**2)
        * np.exp(-2 * (x[:, None] ** 2 + x[None, :] ** 2) / WAIST**2)
    )
    state = None
    for slab in range(SLABS):
        start = time.perf_counter()
        chi, state = chi_map(medium, RATIO**slab * beam, state, method=method)
        chi = np.asarray(chi)
        seconds = time.perf_counter() - start
        print(
            json.dumps(
                {
                    "medium": name,
                    "box": medium.grid.box_shape,
                    "method": method,
                    "round": turn,
                    "slab": slab,
                    "seconds": round(seconds, 4),
                    "residual": float(state.residual),
                    "load": round(os.getloadavg()[0], 1),
                    "elapsed_s": round(time.time() - BEGUN),
                }
            ),
            flush=True,
        )
    return chi


BEGUN = time.time()
TRAPPED = build_trapped_table(TEMPERATURE, DETUNING)
TRANSFER = build_pumping_table(
    TEMPERATURE,
    DETUNING,
    rates=collision_rates(production_basis(), "D2", TEMPERATURE, WAIST, transfer=True),
)
print(
    json.dumps(
        {
            "tables_s": round(time.time() - BEGUN, 1),
            "pixels": PIXELS,
            "slabs": SLABS,
            "rounds": ROUNDS,
        }
    ),
    flush=True,
)
for pixels in PIXELS:
    for name, x, medium in media(pixels):
        for turn in range(ROUNDS):
            order = METHODS if turn % 2 == 0 else METHODS[::-1]
            last = {method: march(name, medium, x, method, turn) for method in order}
            contrast = np.max(np.abs(last["native"] - medium.chi_zero))
            print(
                json.dumps(
                    {
                        "medium": name,
                        "box": medium.grid.box_shape,
                        "round": turn,
                        "chi_difference": float(
                            np.max(np.abs(last["metal"] - last["native"])) / contrast
                        ),
                    }
                ),
                flush=True,
            )
