"""A weak beam's deviation is linear in its intensity on every slab method.

delta = F - p_th is analytic in I with delta(0) = 0, so delta(a I_1) / a tends to the linear
response as a -> 0 (I_1 the first positive table node; the tables interpolate linearly in I on
[0, I_1], pumping.interpolation_weights). A drive formed as ((1 - t) S_i + t S_(i+1) - S0) p_th
rounds at eps |S0 p_th| per pixel, an error relative to delta that grows as 1 / a; the drive
interpolated from node drives (S_k - S0) p_th formed in float64 rounds relative to itself.
"""

import functools

import numpy as np
import pytest
from alkalichi import native
from alkalichi.ballistic import plane_grid
from alkalichi.constants import CELL_RADIUS
from alkalichi.nonlocal_chi import (
    chi_map,
    chi_maps,
    two_beam_medium,
)
from alkalichi.pumping import build_two_beam_table
from alkalichi.slab import (
    Transport,
)
from conftest import (
    OWNER_TEMPERATURE as TEMPERATURE,
    needs_cuda,
    needs_metal,
    plane_medium,
)

STRONG = 1e-8  # of the first positive node; delta / a off its limit by the O(a) term, ~0.8 a per class: 7e-9 to 9e-9 against WEAK, measured (M3 Max, RTX 3050)
WEAK = 1e-9  # of the first positive node; the cancelling drive ((1 - t) S_i + t S_(i+1) - S0) p_th of e13af42 puts delta / a 1.7e-1 to 3.5e-1 (one beam) and 2.3e-5 to 6.4e-5 (two beams) off on every method (M3 Max, RTX 3050)
TIGHT_TOLERANCE = (
    1e-11  # relative GMRES residual: the solve's own error far below LINEAR_RTOL
)
LINEAR_RTOL = 1e-6  # max over classes of |delta(WEAK) / WEAK - delta(STRONG) / STRONG| / max |delta(STRONG) / STRONG|; measured 7.0e-9 to 8.8e-9 on every method, one and two beams (M3 Max, RTX 3050)
ONE_BEAM_WINDOW = 32  # pixels per side (conftest.plane_medium)
FLUID_DETUNING = (
    -8e9
)  # Hz from F2_F3p; owner 2026-12-04 (as tests/test_two_beam_table.py)
DEFECT_DETUNING = 2e9  # Hz from D1_F2_F2p; owner 2026-12-04
LOCAL_RATE = 1e4  # s^-1; Gamma_loc, any positive value
FLUID_RANGE = (1e3, 1e6)  # W/m^2; first and last positive fluid nodes
DEFECT_RANGE = (1e3, 1e5)  # W/m^2; first and last positive defect nodes
N_VELOCITY = 3  # Doppler nodes; linearity holds at any count
PLANE_HALF_WIDTH = 1e-3  # m; half width of the two-beam window
TWO_BEAM_POINTS = 16  # pixels per side of that window
METHODS = [
    pytest.param(
        "native",
        marks=pytest.mark.skipif(
            not native.available(), reason="native extension not built"
        ),
    ),
    "jax",
    pytest.param("metal", marks=needs_metal),
    pytest.param("cuda", marks=needs_cuda),
]


def _linearity_error(deviation) -> float:
    """Max over classes of |delta(WEAK) / WEAK - delta(STRONG) / STRONG| over max |delta(STRONG) / STRONG|.

    deviation(a): the slab's deviation at a times the first positive node(s), in any layout.
    """
    strong, weak = (np.asarray(deviation(a), dtype=float) / a for a in (STRONG, WEAK))
    n_velocity = strong.shape[0]
    scale = np.abs(strong).reshape(n_velocity, -1).max(axis=1)
    error = np.abs(weak - strong).reshape(n_velocity, -1).max(axis=1)
    driven = scale > 0
    return float(np.max(error[driven] / scale[driven]))


@functools.cache
def _two_beam_table():
    return build_two_beam_table(
        TEMPERATURE,
        FLUID_DETUNING,
        DEFECT_DETUNING,
        local_rate=LOCAL_RATE,
        fluid_range=FLUID_RANGE,
        defect_range=DEFECT_RANGE,
        points_per_decade=1,
        n_velocity=N_VELOCITY,
    )


def _one_beam_deviation(a, medium, node, method):
    shape = medium.grid.window_shape()
    intensity = np.full(shape, a * node)
    _, state = chi_map(medium, intensity, tolerance=TIGHT_TOLERANCE, method=method)
    return state.deviation


def _two_beam_deviation(a, medium, fluid, defect, method):
    shape = medium.grid.window_shape()
    _, state = chi_maps(
        medium,
        np.full(shape, a * fluid),
        np.full(shape, a * defect),
        tolerance=TIGHT_TOLERANCE,
        method=method,
    )
    return state.deviation


@pytest.mark.parametrize("method", METHODS)
def test_weak_beam_deviation_is_linear(method):
    medium, _ = plane_medium(ONE_BEAM_WINDOW)
    node = float(medium.table.intensities[1])
    deviation = functools.partial(
        _one_beam_deviation, medium=medium, node=node, method=method
    )
    assert _linearity_error(deviation) < LINEAR_RTOL


@pytest.mark.parametrize("method", METHODS)
def test_weak_beams_deviation_is_linear(method):
    table = _two_beam_table()
    x = np.linspace(-PLANE_HALF_WIDTH, PLANE_HALF_WIDTH, TWO_BEAM_POINTS)
    medium = two_beam_medium(
        plane_grid(x, x, CELL_RADIUS),
        table,
        Transport(table.speed, table.spin_exchange_rate, CELL_RADIUS),
    )
    fluid, defect = (
        float(nodes[1]) for nodes in (table.fluid_intensities, table.defect_intensities)
    )
    deviation = functools.partial(
        _two_beam_deviation, medium=medium, fluid=fluid, defect=defect, method=method
    )
    assert _linearity_error(deviation) < LINEAR_RTOL
