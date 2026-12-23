"""Constants, window grid and timing record shared by bench_reference.py and bench_reference_beams.py."""

import numpy as np
from alkalichi.ballistic import plane_grid

T_OWNER = 423.15  # K; owner 2026-12-01, 150 C
WAIST = 2.23e-3  # m; 1/e^2 intensity radius, owner 2026-12-01
STEP = 1e-6  # s; transport step, >> 1 / Gamma = 26 ns
SEED = 0  # thermal_atoms key
TRANSPORT_SEED = 1  # relax_slab key
TIME_DIGITS = 2  # decimals of the printed wall times, s


def make_grid(window: int, pixel: float, cell_radius: float):
    """Plane window of `window` pixels of `pixel` m per side, in a cell of `cell_radius` m.

    Returns the pixel coordinates x, m, and the grid.
    """
    x = (np.arange(window) - window / 2) * pixel
    return x, plane_grid(x, x, cell_radius)


def timing_record(
    config: dict, tier3_seconds: float, tier2_seconds: float
) -> dict[str, float]:
    """Wall times of both tiers, and tier 3's atom-steps per second."""
    return {
        "tier3_wall_s": round(tier3_seconds, TIME_DIGITS),
        "tier3_atom_steps_per_s": round(config["atom_steps"] / tier3_seconds),
        "tier2_wall_s": round(tier2_seconds, TIME_DIGITS),
    }
