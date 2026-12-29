import dataclasses
import functools
import inspect
import math
import re
from types import SimpleNamespace
from typing import Any
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import (
    closures as closures_module,
    cuda,
    native,
    nonlocal_chi,
    slab as slab_module,
    trapping,
)
from alkalichi.ballistic import kernel, plane_grid, radial_grid
from alkalichi.basis import build_basis
from alkalichi.closures import (
    TRAPPING_CLOSURE_SHARE,
    TRAPPING_NODE_STRETCH,
    TRAPPING_PHOTON_NODES,
    TRAPPING_PLANE_SLAB_SHARE,
    TRAPPING_RADIAL_NODES,
    TRAPPING_RADIAL_REACH,
    TRAPPING_SLAB_SHARE,
    TRAPPING_SLAB_SHARE_MIN,
    TRAPPING_STEP_MAX,
    _closed_start,
    _closed_unknowns,
    _descended,
    _local_jacobian,
    _photon_radii,
    _photon_side,
    _survival,
    _trapped_library_solve,
    _trapped_slab,
    _used_nodes,
)
from alkalichi.constants import (
    BOLTZMANN,
    ISOTOPES,
    RB87,
    SPIN_EXCHANGE_CROSS_SECTION,
    VELOCITY_CHANGING_CROSS_SECTION,
)
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.nonlocal_chi import (
    CELL_RADIUS,
    SOLVE_TOLERANCE,
    _chi_zero,
    chi_map,
    default_transport,
    nonlocal_medium,
)
from alkalichi.pumping import (
    WAIST_FOR_RATES,
    TrappedTable,
    build_pumping_table,
    build_trapped_table,
    build_two_beam_table,
    interpolation_weights,
    production_basis,
    trapped_slice,
)
from alkalichi.rates import (
    ExcitationLoss,
    excitation_loss,
    excitation_loss_rate,
    number_density,
)
from alkalichi.slab import (
    EXTRAPOLATION_HISTORY,
    KRYLOV_DIMENSION,
    MAX_RESTARTS,
    RADIAL_THREADS,
    RESIDUAL_SLACK,
    SLAB_LIBRARIES,
    START_SAMPLE_LENGTH,
    START_SAMPLE_RUNS,
    START_SCALE_RANGE,
    TWO_BEAM_HISTORY,
    SlabState,
    StartRule,
    Transport,
    TrappingClosure,
    _best_start,
    _deviations,
    _drive_norms,
    _extrapolate,
    _extrapolation_coefficients,
    _intensity_sum,
    _library_start,
    _next_state,
    _sample,
    _slab_data,
    _solve,
    _start_coefficients,
)
from alkalichi.susceptibility import (
    collision_rates,
    core_detuning,
    trapping_fixed_point,
)
from conftest import (
    CHI_SLACK,
    D2_WAVELENGTH,
    OWNER_DETUNING as DETUNING,
    OWNER_TEMPERATURE as TEMPERATURE,
    OWNER_WAIST as WAIST,
    OWNER_WINDOW_WIDTH,
    RADIAL_METHODS,
    START_RTOL,
    TRANSIT_N_VELOCITY as N_VELOCITY,
    TRANSIT_NODES as NODES,
    always_reduced,
    chi_error,
    gaussian,
    needs_cuda,
    needs_metal,
    needs_native,
    tier1,
    transit_rate,
    transit_table,
)
from jax import tree_util
from scipy import integrate, interpolate, linalg, special

PLANE_METHODS = [
    pytest.param(
        "native",
        marks=needs_native,
    ),
    pytest.param("cuda", marks=needs_cuda),
    "jax",
]  # chi_map solvers of a plane grid
FAR_START_METHODS = [
    *PLANE_METHODS,
    pytest.param("metal", marks=needs_metal),
]  # every chi_map solver of a radial grid
CLOSURE_METHOD = (
    "native" if native.available() else "jax"
)  # solver of the tests whose subject does not depend on it
CONSERVATION_RTOL = {
    "jax": 1e-11,
    "native": 2e-6,
}  # max |1^T orbit delta| / max |delta| at tolerance 1e-10; native: its float32 Krylov basis (unit roundoff 6.0e-8), measured 6.8e-7 (M3 Max)
WALL_LESS_TOLERANCE = 1e-6  # relative residual of the wall-less total tests
WALL_LESS_TOTAL_ATOL = 7e-6  # max |class total - 1| after a start with totals 3, 3, 2, about 5 times the largest of native 2.3e-7, jax 3.3e-15, metal 1.3e-6 (M3 Max, 2026-12-24)
WALL_LESS_CHI_RTOL = 1.6e-6  # max |chi - cold chi| / max |chi - chi(0)| after that start, about 5 times the largest of native 1.1e-14, jax 1.7e-14, metal 3.2e-7 (M3 Max, 2026-12-24)
WALL_LESS_WINDOW = 2e-3  # m; side of the wall-less plane
WALL_LESS_PIXELS = 16  # pixels per side of the wall-less plane
WALL_LESS_WAIST = 0.5e-3  # m; 1/e^2 radius of its beam
WALL_LESS_START_TOTAL = (
    3.0  # class total of the drifted start and of its newest history entry
)
WALL_LESS_OLDEST_TOTAL = 2.0  # class total of the start's oldest history entry
AXIAL_VELOCITY = 7  # Doppler nodes of the axial test: with 3 the outer weights are 4e-16 and redrawing v_z changes nothing
AXIAL_NODE = 2  # table node (1e4 W/m^2) of the axial test
REACH_CROSS_SECTION = (
    1.0e-18  # m^2; sigma_vc of the grid-reach test, the owner's (M0 B, 2026-12-15)
)
REACH_TEMPERATURES = (
    333.15,
    TEMPERATURE,
)  # K; 60 C (l = u / gamma_c = 1.86 m) and 150 C (6.21 mm) at REACH_CROSS_SECTION
REACH_GRIDS = (
    (1024, 16e-3),
    (2048, 32e-3),
)  # nodes, m; NLSE's grid radius, 3.3 mm beyond the wall, and twice it, both at 15.6 um spacing
REACH_BEAM = (5.0, 8e-3)  # W, m; the wide beam of docs/reference/tier2-accuracy.md
REACH_INNER = 1e-3  # m; compared on r < R - 1 mm, clear of the wall layer the two node sets interpolate differently
REACH_TOLERANCE = 5e-5  # max |delta chi(16 mm) - delta chi(32 mm)| / max |delta chi|; measured 6.2e-6 at 60 C and 9.6e-6 at 150 C (native, RTX box, 2026-12-16), two solves at SOLVE_TOLERANCE (each 4.1e-6 to 2.0e-5); without the long flights 16 mm misses by 6.9e-3 and 1.7e-1 at w = 8 mm
AXIAL_MIN_SHIFT = (
    1e-3  # redrawing v_z moves chi by more than this of |chi - chi(0)|; measured 5.9e-3
)

CONSERVING_TABLE = build_pumping_table(
    TEMPERATURE,
    DETUNING,
    intensity_min=NODES[0],
    intensity_max=NODES[1],
    points_per_decade=1,
    n_velocity=N_VELOCITY,
)
AXIAL_TABLE = build_pumping_table(
    TEMPERATURE,
    DETUNING,
    local_rate=transit_rate(),
    intensity_min=NODES[0],
    intensity_max=NODES[1],
    points_per_decade=1,
    n_velocity=AXIAL_VELOCITY,
)
RADIAL = radial_grid(256, 25e-3)  # m; reaches 12.3 mm beyond the wall
POLYNOMIAL = (
    0.5,
    -2.0,
    3.0,
)  # coefficients of k^0, k^1, k^2 in the slab index k; exact in binary
MARCH_DRIFT = 0.99  # power ratio of consecutive slabs of the radial march, as after 1 % absorption
MARCH_SLABS = (
    7  # intensities of the radial march: the first 6 solved in turn, the 7th compared
)
WARM_RTOL = (
    1e-9  # chi from any start against the cold chi, at _convolutions' tolerance 1e-10
)
OUT_OF_TABLE_SLOPE = 0.1  # residual slope below the threshold of _OutOfTableClosure
SECANT_SEED = (
    0  # default_rng seed of the projected-update tests' matrices, steps and changes
)
SECANT_SIZE = 6  # unknowns of the linear-map test, as many as its steps
SECANT_STEP_SPREAD = 0.2  # random part of its steps eye + spread x uniform[0, 1): independent, none near another
SECANT_MAP_ATOL = 1e-10  # Jacobian after SECANT_SIZE steps vs the linear map: rounding
SECANT_KEPT_SIZE = 3  # unknowns of the kept-steps test
SECANT_REPEAT_RTOL = 1e-12  # jacobian @ step vs the change of a repeated step: rounding
LINEAR_MAP = (
    (-1.0, 0.2),
    (0.2, -0.8),
)  # residual Jacobian of _LinearClosure: well conditioned and negative definite, as the closure's
LINEAR_ROOT = (0.0, 0.5)  # ln R root of _LinearClosure
LINEAR_RATE_MAX = math.exp(10.0)  # s^-1; rate_max far above its roots
LINEAR_FLOOR = 5 * SOLVE_TOLERANCE  # slab solve's error of the noise test
LINEAR_OFFSET = (1.0, 0.0)  # ln R from the root to the noise test's start
LINEAR_CEILING_EXCESS = 1.0  # ln R of the out-of-table root above ln rate_max
LINEAR_CEILING_DEPTH = 1.0  # ln R of that test's start below ln rate_max
FAR_RATE_FACTOR = 1e12  # on the closed rates of a warm start above rate_max
FAR_POWER_RATIO = (
    2e-4  # dimensionless; power of the far-start slab over its state's, 5 W to 1 mW
)
LINEAR_STEEP = 10.0  # dimensionless; on LINEAR_MAP as a given Jacobian: the first step covers a tenth of the way
LOCAL_COLLISION_RATE = 1e5  # s^-1; velocity-changing collision rate of _local_jacobians, no effect at speed 0
WRONG_STATE_WINDOW = (
    8  # pixels per side of the plane window of the wrong-shape state test
)
WRONG_STATE_HALF_WIDTH = (
    1e-3  # m; half width of that window, as test_uniform_beam_with_transport_is_tier1
)
BEAM_SUM = (
    5.0 / 100e-6**2
)  # W/m^2, intensity summed over the window: 5 W on 100 um pixels, as NLSE's march
ABSORBED_RATIO = 0.93  # power ratio of consecutive slabs of the 1 W, -2 GHz NLSE march at slab 5 (benchmarks/profiles/2026-12-03-march-growth.md)
SUM_RTOL = (
    1e-14  # coefficients against their closed form: rounding of a few products of q
)
SUM_ATOL = (
    1e-15  # 1 - sum c_k of the plain start: rounding of 3 - 3 + 1, exact in binary
)
RISING_SUMS = (
    125.0,
    200.0,
    320.0,
)  # S, S / q, S / q^2 of a solved slab and the two before it at q = 5/8: exact in binary, both ratios within START_SCALE_RANGE
BASIS = np.array(
    [1.0, -2.0, 3.0, 5.0]
)  # entries of a small deviation: integers, so polynomials in the slab index are exact
SAMPLE_SHAPE = (
    64,
    4,
    1001,
)  # (V, g, P): V g a multiple of 64; P coprime to the runs' step of 4 pixels, so no run repeats a pixel
CUT_PIXELS = 1  # pixels cut off the last box axis of the wrong-shape state
POWER_SUM_RTOL = 1e-3  # _intensity_sum of two Gaussians of one power, waists WAIST and 2 WAIST, on RADIAL: 2.2e-4 apart (r-weighted quadrature, measured 2026-12-12, M3 Max); their unweighted sums are in the ratio 0.504
SHAPE_RATIO_ATOL = 0.01  # the unweighted sums' ratio is 0.504, measured 2026-12-12
UNWEIGHTED_RATIO = 0.5  # the unweighted sums' ratio of the wide to the narrow Gaussian, to SHAPE_RATIO_ATOL
FAR_START_TEMPERATURE = 453.15  # K; 180 C, the NLSE march whose absorbed slabs did not converge warm (2026-12-13)
FAR_START_DETUNING = -1e9  # Hz from F=2 -> F'=3, that march's
FAR_START_BEAM = (5.0, 1e-3)  # W, m; that march's power and waist
FAR_START_TOP = 1.5  # table's top node over the peak intensity, as that march's
FAR_START_VELOCITIES = 3  # Doppler nodes; the stagnation shows at any count
FAR_START_WINDOW = np.linspace(
    -4e-3, 4e-3, 64
)  # m; plane window axis of the far-start test: 4 waists each side
FAR_START_RATIO = 1e-24  # absorbed slab's intensity over the bright one's on RADIAL: 3e-18 W/m^2 at the peak, as that march's slab (4.4e-18); from the bright state b102bff did not converge with native (relative residual 1.6e6 to 3.6e6), jax (1.6e-3 to 2.8e-2), cuda or metal (RTX 3050 box, M3 Max, 2026-12-13)
FAR_START_PLANE_RATIO = 1e-20  # that of the FAR_START_WINDOW plane: from 1e-24 the Metal plane solve fails cold, its far wings at 1e-32 W/m^2 near float32's range; b102bff did not converge warm at 1e-20 with native (6.4e3), jax (3.2e-3), cuda or metal (2026-12-13)
PLANE_AXIS = np.linspace(
    -1e-3, 1e-3, 4
)  # m; a 4 x 4 window, any size does: only the sum's order is tested
TRAPPED_COUNT = 21  # Chebyshev nodes per rate of the trapped tests' table; the JAX slab stalls at 3.7e-5 with 5 (s3-smoke.log)
TRAPPED_VELOCITIES = 13  # Doppler nodes; their weights sum to 1 + 1e-4 (3.4 at 3, which stretches the chord tables)
TRAPPED_GRID: dict[str, Any] = {
    "intensity_min": 1e3,
    "intensity_max": 1e6,
    "points_per_decade": 1,
    "trapping_points_per_decade": 1,
}  # W/m^2; coarse and full grid share the nodes, so a node intensity reads no interpolation
WALLED_RADIAL = radial_grid(
    64, 25e-3
)  # m; walled grid of the NaN test, reaches beyond the wall
TRAPPED_PIXELS = radial_grid(64, 25e-3)  # m; radial grid of the trapped tests
LOCAL_NODES = (1, 2, 3)  # table nodes (1e3, 1e4, 1e5 W/m^2) of the local-limit test
LOCAL_RTOL = 2e-4  # closed R vs trapping_fixed_point; measured 1.8e-5, 8.6e-6, 2.8e-5 at the LOCAL_NODES with p = 0.632, native, jax and metal alike (closure tolerance 1e-5 on ln Phi - ln R; p2-tests.log, 2026-12-15)
SURVIVAL_RTOL = 1e-12  # _survival vs its closed form in the same variables (dropping Gamma_loc moves it by 8e-5)
LOCAL_LOSS_SCALE = 30.0  # on the fine_structure and pooling of excitation_loss in the local-limit test, so that 1 - w (2.5e-2) is far above LOCAL_RTOL
CLOSURE_LOSS_SCALE = 1.0  # the library loss itself in the plane and warm-march tests; measured native 2026-12-17 (~/plane_loss_measure.log): plane vs radial ln R 0.619 and Phi 0.0610 (a plane medium without the loss misses Phi by 0.51), warm vs cold ln R 2.8e-5, evaluations 14, 6, 3 (the last two: 2026-12-22, native, M3 Max)
THIN_SCALE = 1e-8  # absorption scale of the thin-vapour test: k0 R ~ 1e-4
THIN_PHOTON_NODES = 16  # photon nodes of the thin-vapour test
THIN_RTOL = 3e-5  # closed R vs first flight; measured 9.3e-6 (O(k R) 7e-6 from 7.3e-4 at scale 1e-6, and the closure tolerance; s3-limits-emission.log)
REDISTRIBUTED = 0.6319  # docs/explanation/radiation-trapping.md, The source (p = 0.63 at 150 C); Gamma 3.8118e7, Gamma_self 6.5441e7 s^-1 measured 2026-12-13
TRAPPED_POWER = 5.0  # W; the record beam
MARCH_PHOTON_NODES = 8  # photon nodes of the warm-march test: its cold slab takes 13-14 evaluations (2026-12-22, native, jax and metal, M3 Max)
WARM_MARCH_SLABS = 3  # slabs of the warm-march test
WARM_MARCH_EVALUATIONS = 8  # most evaluations of a warm slab of that march: 2 above the 6 measured (slabs 2 and 3: 6 and 3-4; native, jax and metal, with and without the loss, 2026-12-22, M3 Max)
MARCH_POWER_RATIO = (
    0.97  # power ratio of its consecutive slabs, as after 3 % absorption
)
WARM_CLOSURE_ATOL = (
    5 * SOLVE_TOLERANCE
)  # ln R of a warm closure vs a cold one; each closes Phi(R) - R to SOLVE_TOLERANCE, which bounds R - R* only up to the map's gain: measured at most 2.84e-5 native, 4.0e-5 jax, 3.44e-5 metal (with and without the loss; 2026-12-22, M3 Max)
DRIFT = 0.1  # ln R drift of the restart test
PLANE_PIXELS = (
    64  # pixels per side of the plane trapped tests, over the cell's diameter
)
PLANE_RATES_ATOL = 3e-4  # plane vs radial closed ln R at PLANE_PIXELS; measured 8.5e-5, native, jax and metal, with and without the loss (M3 Max, 2026-12-29); each closes to 3e-5
PLANE_CHI_ERROR = 2e-3  # chi of a round beam on the plane vs on the radial grid that closed it; measured 5.3e-4, native, jax and metal (M3 Max, 2026-12-29)
CUT_HALF_WIDTH = (
    8e-3  # m; half the window of the cut-window test, in a cell of radius CELL_RADIUS
)
REDUCED_HALF_WIDTH = 5e-3  # m; half the window of the test that starts a trapped slab from a bare one solved on its window alone
CUT_CHI_ERROR = 2e-5  # chi of a cut window vs the same pixels of the whole cell; measured 5.1e-7 metal, 1.0e-9 native; 1.6e-3 on a 10.5 mm window whose pixels outside take no trapped light (M3 Max, 2026-12-29)
JACOBIAN_OFFSET = 0.5  # dimensionless; ln R of the Jacobian test over the closed rates
JACOBIAN_STEP = 1e-3  # dimensionless; central-difference step in ln R of that test
JACOBIAN_ATOL = 1e-2  # _local_jacobian vs central differences on one annulus; first-order differences at shifts 1e-2 and 1e-4: measured 3.1e-3, native and jax (2026-12-22, M3 Max)
RESUM_RTOL = 5e-5  # closed rates vs the resummed laser light: the closure's 1e-5 times the resummation's gain; measured at most 2.3e-5 native and jax, 2.1e-5 metal, under 4e-7 at a closure tolerance of 3.3e-7 (2026-12-22, M3 Max)
LOCAL_SLAB_RATE = 1e-3  # R / Gamma on the axis of the F = 1 rates of the local-slab closure's test point
LOCAL_SLAB_RATE_RATIOS = (
    1.0,
    1.7,
)  # dimensionless; those rates' factor on each F, so that F and node differ
LOCAL_SLAB_LASER = (
    1e-3  # laser-excited emission per atom on the axis, units of Gamma, of that closure
)
LOCAL_SLAB_UPTAKE_RIPPLE = 0.05  # dimensionless; P = R a (1 + ripple cos k) over the nodes k, so that P is not R a, as the interpolation of a real grid
LOCAL_SLAB_NEWTON_STEPS = (
    20  # Newton steps of that closure's fixed point from the test point
)
LOCAL_SLAB_RESIDUAL_ATOL = 1e-12  # ln Phi - ln R at the solved fixed point
FIXED_POINT_RTOL = 1e-9  # resummed laser light vs the fixed point of ln Phi = ln R
NEAR_RESONANCE_TEMPERATURE = (
    373.15  # K; 100 C, where the difference Jacobian of 635ac13 failed on finer grids
)
NEAR_RESONANCE_DETUNING = -0.25e9  # Hz from F = 2 -> F' = 3, that slab's
NEAR_RESONANCE_VELOCITIES = 13  # Doppler nodes of the near-resonance test
NEAR_RESONANCE_PHOTON_NODES = 16  # photon nodes of that test
NEAR_RESONANCE_EVALUATIONS = 24  # most evaluations of that test: twice the 12 measured (2026-12-22, native, M3 Max); 635ac13 took 42
GRADED_AXIS_SPACING = 0.5  # photon-node spacing on the axis, in R / K, the graded nodes stay below: a / sinh(a) = 0.41 at TRAPPING_NODE_STRETCH 2.5, 1 on uniform nodes
ABUNDANCE_RTOL = 1e-14  # photon-side absorption at the natural-abundance rates vs eta times the pure cell's: rounding, measured 4.0e-16 (first F component; p1-rates, 2026-12-17)
NODE_RTOL = 1e-14  # r_1 vs its closed form: rounding
PHOTON_ESCAPE_RTOL = 1e-5  # uniform-source escape on the photon nodes vs the line integral (tests/test_trapping.py ESCAPE_RTOL); measured 1.47e-6 / 1.25e-6 (F components) at K 64 on the tests table (8.7e-7 / 7.2e-7 on radial_grid's nodes; p1-s3, 2026-12-17)
PHOTON_ESCAPE_QUAD_RTOL = (
    1e-10  # scipy quad epsrel of that line integral (tests/test_trapping.py)
)
PHOTON_ESCAPE_QUAD_LIMIT = (
    200  # scipy quad subintervals of that line integral (tests/test_trapping.py)
)
PHOTON_NODES_ATOL = 0.04  # ln of the axis reabsorption M n of a Gaussian source of waist WAIST at TRAPPING_PHOTON_NODES vs twice as many; measured 0.0253 / 0.0236 (F components) on the graded nodes, 0.0617 / 0.0570 on radial_grid's (tests table, p1-s3, 2026-12-17): the flat annuli err to first order in the spacing inside the beam
SET_TABLES_RATES = (
    1e4,
    1e5,
)  # s^-1; uniform trapping rates of the two tables of the set_tables test
SET_TABLES_POWER_RATIO = 0.03  # second solve's power over the first's in the poisoned-node test: other intensity nodes are read
EXTRAPOLATORS = [
    pytest.param((jnp, _extrapolate), id="jax"),
    pytest.param(
        (np, functools.partial(_library_start, native)),
        id="native",
        marks=needs_native,
    ),
]  # (array module, extrapolation) of each method's start: _solve's on the box, ak_combine's packed


def _method_array(values: np.ndarray, method: str):
    """The array values as a deviation of method: a DeviceArray for "cuda", a JAX array for "jax", else NumPy."""
    match method:
        case "cuda":
            return cuda.DeviceArray.from_host(values)
        case "jax":
            return jnp.asarray(values)
        case _:
            return values


@pytest.mark.parametrize("method", PLANE_METHODS)
def test_no_transport_is_tier1_per_pixel(method):
    x = np.linspace(-1e-3, 1e-3, 4)
    grid = plane_grid(x, x, math.inf)
    medium = nonlocal_medium(grid, transit_table(), Transport(0.0, 1e5, math.inf))
    intensity = np.array(transit_table().intensities)[[0, 1, 2, 3]][:, None] * np.ones(
        4
    )
    chi, state = chi_map(medium, intensity, tolerance=1e-12, method=method)
    expected = [tier1(float(i)) for i in intensity[:, 0]]
    np.testing.assert_allclose(
        np.asarray(chi), np.array(expected)[:, None] * np.ones(4), rtol=1e-10
    )
    assert state.residual <= 1e-11


@pytest.mark.parametrize("method", PLANE_METHODS)
def test_uniform_beam_with_transport_is_tier1(method):
    x = np.linspace(-1e-3, 1e-3, 8)
    grid = plane_grid(x, x, math.inf)
    transport = Transport(
        transit_table().speed, transit_table().spin_exchange_rate, math.inf
    )
    medium = nonlocal_medium(grid, transit_table(), transport)
    intensity = float(transit_table().intensities[2])
    chi, _ = chi_map(medium, np.full((8, 8), intensity), tolerance=1e-12, method=method)
    np.testing.assert_allclose(np.asarray(chi), tier1(intensity), rtol=1e-10)


def _wall_less_table():
    """transit_table with local_rate=0, as a transit rate in S would fix the total."""
    return build_pumping_table(
        TEMPERATURE,
        DETUNING,
        intensity_min=NODES[0],
        intensity_max=NODES[1],
        points_per_decade=1,
        n_velocity=N_VELOCITY,
    )


def _wall_less_plane():
    """A medium on a plane without a wall and a Gaussian beam's intensity (W/m^2) on it."""
    x = np.linspace(-WALL_LESS_WINDOW / 2, WALL_LESS_WINDOW / 2, WALL_LESS_PIXELS)
    grid = plane_grid(x, x, math.inf)
    table = _wall_less_table()
    transport = Transport(table.speed, table.spin_exchange_rate, math.inf)
    medium = nonlocal_medium(grid, table, transport)
    return medium, _wall_less_beam(x[:, None] ** 2 + x[None, :] ** 2)


def _wall_less_beam(squared_radius: np.ndarray) -> np.ndarray:
    """The Gaussian intensity (W/m^2) of the wall-less tests at squared radius (m^2)."""
    peak = float(_wall_less_table().intensities[2])
    return peak * np.exp(-2 * squared_radius / WALL_LESS_WAIST**2)


def _nan_problem(grid_kind: str):
    """A medium on a "plane" without a wall or a "radial" walled cell, and an intensity with one NaN."""
    match grid_kind:
        case "plane":
            medium, intensity = _wall_less_plane()
            intensity[WALL_LESS_PIXELS // 2, WALL_LESS_PIXELS // 2] = math.nan
        case _:
            table = _wall_less_table()
            medium = nonlocal_medium(WALLED_RADIAL, table, default_transport(table))
            intensity = _wall_less_beam(WALLED_RADIAL.r**2)
            intensity[0] = math.nan
    return medium, intensity


def _with_total(deviation: np.ndarray, total: float) -> np.ndarray:
    """The host deviation whose class totals are total: total (p_th + delta) - p_th."""
    thermal = np.asarray(_wall_less_table().thermal).reshape(
        1, -1, *([1] * (deviation.ndim - 2))
    )
    return (total * (thermal + deviation) - thermal).astype(deviation.dtype)


def _totals(deviation) -> np.ndarray:
    """The trace . (p_th + delta) of each class at every pixel, (n_velocity, n_pixels)."""
    host = np.asarray(deviation)
    host = host.reshape(*host.shape[:2], -1)
    populations = host + np.asarray(_wall_less_table().thermal)[None, :, None]
    return np.einsum("vg,vgp->vp", np.asarray(_wall_less_table().trace)[0], populations)


@pytest.mark.parametrize("method", FAR_START_METHODS)
def test_wall_less_total_population_is_restored(method):
    """The start's deviation and history have class totals 3, 3 and 2.

    Its quadratic extrapolation (3, -3, 1) then has totals 3 x 3 - 3 x 3 + 2 = 2.
    """
    medium, intensity = _wall_less_plane()
    cold, state = chi_map(
        medium, intensity, tolerance=WALL_LESS_TOLERANCE, method=method
    )
    deviation = np.asarray(state.deviation)
    drifted, oldest = (
        _method_array(_with_total(deviation, total), method)
        for total in (WALL_LESS_START_TOTAL, WALL_LESS_OLDEST_TOTAL)
    )
    chi, state = chi_map(
        medium,
        intensity,
        initial=SlabState(drifted, 0.0, history=(drifted, oldest)),
        tolerance=WALL_LESS_TOLERANCE,
        method=method,
    )
    total_error = max(
        np.max(np.abs(_totals(d) - 1.0)) for d in (state.deviation, *state.history)
    )
    chi_scale = np.max(np.abs(np.asarray(cold) - _chi_zero(medium.table)))
    error = np.max(np.abs(np.asarray(chi) - np.asarray(cold))) / chi_scale
    assert len(state.history) == EXTRAPOLATION_HISTORY
    assert total_error <= WALL_LESS_TOTAL_ATOL
    assert error <= WALL_LESS_CHI_RTOL


@pytest.mark.parametrize("method", FAR_START_METHODS)
def test_wall_less_lost_total_population_raises(method):
    medium, intensity = _wall_less_plane()
    _, state = chi_map(medium, intensity, tolerance=WALL_LESS_TOLERANCE, method=method)
    lost = _with_total(np.asarray(state.deviation), 0.0)
    with pytest.raises(RuntimeError, match="total population"):
        chi_map(
            medium,
            intensity,
            initial=SlabState(_method_array(lost, method), 0.0),
            tolerance=WALL_LESS_TOLERANCE,
            method=method,
        )


@pytest.mark.parametrize("grid_kind", ["plane", "radial"])
@pytest.mark.parametrize("method", FAR_START_METHODS)
def test_nan_intensity_raises(method, grid_kind):
    medium, intensity = _nan_problem(grid_kind)
    with pytest.raises(RuntimeError, match="residual"):
        chi_map(medium, intensity, tolerance=WALL_LESS_TOLERANCE, method=method)


def test_dark_cell_is_linear_chi():
    medium = nonlocal_medium(
        RADIAL, transit_table(), default_transport(transit_table())
    )
    chi, _ = chi_map(medium, np.zeros(RADIAL.r.size))
    np.testing.assert_allclose(np.asarray(chi), tier1(0.0), rtol=1e-12)
    no_light = nonlocal_medium(
        RADIAL, CONSERVING_TABLE, default_transport(CONSERVING_TABLE)
    )
    _, state = chi_map(no_light, np.zeros(RADIAL.r.size))
    np.testing.assert_array_equal(np.asarray(state.deviation), 0.0)
    np.testing.assert_allclose(np.asarray(chi), medium.chi_zero, rtol=1e-14)


@needs_native
def test_chi_map_forwards_n_threads_to_the_library():
    """n_threads reaches slab_solve (capped at RADIAL_THREADS on a radial grid) and slab_fine_chi; "jax" takes it too and ignores it."""
    medium = nonlocal_medium(
        RADIAL, CONSERVING_TABLE, default_transport(CONSERVING_TABLE)
    )
    with mock.patch.object(native, "slab_solve", wraps=native.slab_solve) as spy:
        chi, _ = chi_map(medium, np.zeros(RADIAL.r.size), method="native", n_threads=1)
    assert spy.call_args.kwargs["n_threads"] == 1
    np.testing.assert_allclose(np.asarray(chi), medium.chi_zero, rtol=1e-14)
    with mock.patch.object(native, "slab_solve", wraps=native.slab_solve) as spy:
        chi_map(medium, np.zeros(RADIAL.r.size), method="native", n_threads=999)
    assert spy.call_args.kwargs["n_threads"] == RADIAL_THREADS
    chi_map(medium, np.zeros(RADIAL.r.size), method="jax", n_threads=1)
    x = np.linspace(-1e-3, 1e-3, 4)
    plane = nonlocal_medium(
        plane_grid(x, x, math.inf), transit_table(), Transport(0.0, 1e5, math.inf)
    )
    with (
        mock.patch.object(native, "slab_solve", wraps=native.slab_solve) as solve,
        mock.patch.object(native, "slab_fine_chi", wraps=native.slab_fine_chi) as fine,
    ):
        chi, _ = chi_map(plane, np.zeros((8, 8)), method="native", n_threads=2)
    assert solve.call_args.kwargs["n_threads"] == 2
    assert fine.call_args.kwargs["n_threads"] == 2
    np.testing.assert_allclose(np.asarray(chi), plane.chi_zero, rtol=1e-14)


def test_medium_exposes_chi_zero_and_wavelength():
    medium = nonlocal_medium(
        RADIAL, transit_table(), default_transport(transit_table())
    )
    assert isinstance(medium.chi_zero, complex)
    np.testing.assert_allclose(medium.chi_zero, tier1(0.0), rtol=1e-12)
    assert medium.wavelength == pytest.approx(D2_WAVELENGTH, rel=1e-9)


@pytest.mark.parametrize("method", RADIAL_METHODS)
def test_radial_state_holds_the_weighted_sum(method):
    """chi_map's state on a radial grid holds the sum of r I over the nodes, with every method."""
    medium = nonlocal_medium(
        RADIAL, CONSERVING_TABLE, default_transport(CONSERVING_TABLE)
    )
    intensity = gaussian(RADIAL.r, 1.0, WAIST)
    _, state = chi_map(medium, intensity, method=method)
    assert state.intensity_sums == (float(np.sum(RADIAL.r * intensity)),)


@pytest.mark.parametrize("method", RADIAL_METHODS)
def test_ground_population_is_conserved(method):
    medium = nonlocal_medium(
        RADIAL, CONSERVING_TABLE, default_transport(CONSERVING_TABLE)
    )
    _, state = chi_map(
        medium, gaussian(RADIAL.r, 1.0, WAIST), tolerance=1e-10, method=method
    )
    deviation = np.asarray(state.deviation)
    # The total of every sublevel is 1^T orbit delta: weight each kept population by its multiplicity.
    total = np.einsum("g,vg...->v...", CONSERVING_TABLE.orbit.sum(axis=0), deviation)
    assert np.abs(total).max() <= CONSERVATION_RTOL[method] * np.abs(deviation).max()
    match method:
        case "jax":
            np.testing.assert_array_equal(deviation[..., RADIAL.r >= CELL_RADIUS], 0.0)
        case _:  # the library's state holds the cell's nodes only
            assert deviation.shape[-1] == np.count_nonzero(RADIAL.r < CELL_RADIUS)


CONVOLUTIONS = [0]  # host-side count of kernel convolutions, one per GMRES matvec


def _count_convolution():
    CONVOLUTIONS[0] += 1


def _counting_convolve(field, inner):
    """inner(field), counting each call on the host."""
    jax.debug.callback(_count_convolution)
    return inner(field)


def _convolutions(medium, intensity, initial):
    """chi_map ("jax") at tolerance 1e-10 and the number of kernel convolutions it took."""
    CONVOLUTIONS[0] = 0
    chi, state = chi_map(
        medium, intensity, initial=initial, tolerance=1e-10, method="jax"
    )
    jax.effects_barrier()
    return chi, state, CONVOLUTIONS[0]


def test_warm_start_and_nonconvergence():
    medium = nonlocal_medium(
        RADIAL, CONSERVING_TABLE, default_transport(CONSERVING_TABLE)
    )
    counting = dataclasses.replace(
        medium,
        convolve=tree_util.Partial(_counting_convolve, inner=medium.convolve),
    )
    intensity = gaussian(RADIAL.r, 1.0, WAIST)
    chi, state, cold = _convolutions(counting, intensity, None)
    # next slab: 1 % less power, as after absorption; the same slab again
    _, _, warm = _convolutions(counting, 0.99 * intensity, state)
    again, repeat, same = _convolutions(counting, intensity, state)
    assert warm < cold
    assert same < warm
    np.testing.assert_allclose(np.asarray(again), np.asarray(chi), rtol=1e-9)
    assert repeat.residual <= 1e-9
    with pytest.raises(RuntimeError, match="did not converge"):
        chi_map(medium, intensity, tolerance=1e-30)


@functools.cache
def _far_start_table():
    """The table of the 180 C, -1 GHz march, cut to 1 node a decade."""
    return build_pumping_table(
        FAR_START_TEMPERATURE,
        FAR_START_DETUNING,
        intensity_max=FAR_START_TOP * gaussian(0.0, *FAR_START_BEAM),
        points_per_decade=1,
        n_velocity=FAR_START_VELOCITIES,
    )


def _far_start_medium(grid: str):
    """The far-start test's medium on RADIAL or on the FAR_START_WINDOW plane, and its radii."""
    table = _far_start_table()
    match grid:
        case "radial":
            return nonlocal_medium(RADIAL, table, default_transport(table)), RADIAL.r
        case "plane":
            x = FAR_START_WINDOW
            medium = nonlocal_medium(
                plane_grid(x, x, CELL_RADIUS), table, default_transport(table)
            )
            return medium, np.hypot(*np.meshgrid(x, x, indexing="ij"))
        case _:
            raise ValueError(f"no far-start grid {grid!r}")


@pytest.mark.parametrize(
    ("grid", "ratio"), [("radial", FAR_START_RATIO), ("plane", FAR_START_PLANE_RATIO)]
)
@pytest.mark.parametrize("method", FAR_START_METHODS)
def test_absorbed_slab_converges_from_the_bright_slabs_state(method, grid, ratio):
    """A slab absorbed to ratio of the one before converges from that slab's state.

    Its start, the bright deviation, leaves a residual far above tau |m (S - S0) p_th|, from
    which GMRES stagnates: every solver drops such a start for y = 0, and the slab converges to
    the chi of no state.
    """
    medium, radius = _far_start_medium(grid)
    bright = gaussian(radius, *FAR_START_BEAM)
    _, state = chi_map(medium, bright, method=method)
    cold_chi, _ = chi_map(medium, ratio * bright, method=method)
    chi, absorbed = chi_map(medium, ratio * bright, state, method=method)
    np.testing.assert_array_equal(np.asarray(chi), np.asarray(cold_chi))
    assert absorbed.residual <= SOLVE_TOLERANCE


@pytest.mark.parametrize("extrapolator", EXTRAPOLATORS)
def test_extrapolation_is_exact_on_polynomials(extrapolator):
    """Count deviations on a polynomial of degree count - 1 in k extrapolate to its next value.

    Counts 1 to 3, the orders a state's history allows.
    """
    module, extrapolate = extrapolator
    for count in range(1, EXTRAPOLATION_HISTORY + 2):
        values = np.polynomial.polynomial.polyval(
            np.arange(count + 1), POLYNOMIAL[:count]
        )
        newest_first = tuple(module.full(2, values[k]) for k in reversed(range(count)))
        guess = extrapolate(newest_first, _extrapolation_coefficients(count))
        np.testing.assert_array_equal(np.asarray(guess), values[count])
    single = module.ones(2)
    assert extrapolate((single,), (1.0,)) is single


def _absorbed_sums(ratio: float, count: int) -> tuple[float, ...]:
    """Intensity sums of `count` slabs before one of BEAM_SUM, each `ratio` of the one before.

    Args:
        ratio: Power ratio q of consecutive slabs.
        count: Slabs before, newest first.

    Returns:
        BEAM_SUM / q^k for k = 1 .. count, W/m^2.
    """
    return tuple(BEAM_SUM / ratio**k for k in range(1, count + 1))


@pytest.mark.parametrize(
    ("count", "expected"),
    (
        (2, (2 * ABSORBED_RATIO, -(ABSORBED_RATIO**2))),
        (3, (3 * ABSORBED_RATIO, -3 * ABSORBED_RATIO**2, ABSORBED_RATIO**3)),
    ),
)  # c_k S / S_k with S_k = S / q^(k+1)
def test_start_coefficients_scale_by_the_intensity_sums_or_fall_back(count, expected):
    """c_k q^(k+1) on a scaled rule with a sum per deviation, finite, positive and in range.

    Else, on a plain rule, and for a single deviation (the start is then the deviation
    itself), the unscaled c_k.
    """
    plain = _extrapolation_coefficients(count)
    rule = StartRule(count, True)
    held = _absorbed_sums(ABSORBED_RATIO, count)
    scaled = _start_coefficients(rule, held, BEAM_SUM)
    np.testing.assert_allclose(scaled, expected, rtol=SUM_RTOL)
    assert _start_coefficients(StartRule(count, False), held, BEAM_SUM) == plain
    assert _start_coefficients(
        StartRule(1, True), held, BEAM_SUM
    ) == _extrapolation_coefficients(1)
    dark, far = 0.0, BEAM_SUM * START_SCALE_RANGE**2
    fallbacks = {
        "no sums": ((), BEAM_SUM),
        "a sum short": (held[: count - 1], BEAM_SUM),
        "dark slab": ((held[0], dark, *held[2:]), BEAM_SUM),
        "negative": ((held[0], -held[1], *held[2:]), BEAM_SUM),
        "inf": ((held[0], math.inf, *held[2:]), BEAM_SUM),
        "nan": ((held[0], math.nan, *held[2:]), BEAM_SUM),
        "subnormal": ((held[0], math.ulp(dark), *held[2:]), BEAM_SUM),
        "out of range": ((held[0], far, *held[2:]), BEAM_SUM),
        "dark next": (held, dark),
    }
    for name, (sums, next_sum) in fallbacks.items():
        assert _start_coefficients(rule, sums, next_sum) == plain, name


def test_restart_drops_the_history_and_the_rule():
    """A restarted state starts from its deviation alone, with only its own slab's sum.

    Marching on from it, the rule is None after one more slab (one earlier deviation) and set
    after two.
    """
    deviation = np.ones(2)
    state = SlabState(
        deviation,
        0.0,
        (deviation,) * EXTRAPOLATION_HISTORY,
        _absorbed_sums(ABSORBED_RATIO, EXTRAPOLATION_HISTORY + 1),
        start_rule=StartRule(2, True),
    )
    restarted = state.restart()
    assert _deviations(restarted, EXTRAPOLATION_HISTORY) == (deviation,)
    assert restarted.intensity_sums == state.intensity_sums[:1]
    assert restarted.start_rule is None
    rules = []
    for slab in range(2):
        restarted = _next_state(
            restarted,
            deviation,
            0.0,
            BEAM_SUM * ABSORBED_RATIO**slab,
            EXTRAPOLATION_HISTORY,
        )
        rules.append(restarted.start_rule)
    assert rules[0] is None
    assert rules[1] is not None


@pytest.mark.parametrize("count", (TWO_BEAM_HISTORY + 1, EXTRAPOLATION_HISTORY + 1))
def test_scaled_start_misses_a_saturated_deviation_by_the_closed_form(count):
    """Saturation, a constant deviation: the plain start is exact, the scaled one misses.

    sum_k c_k q^(k+1) = 1 - (1 - q)^count of the constant, count deviations combined.
    """
    sums = _absorbed_sums(ABSORBED_RATIO, count)
    for scaled, miss in ((True, (1 - ABSORBED_RATIO) ** count), (False, 0.0)):
        coefficients = _start_coefficients(StartRule(count, scaled), sums, BEAM_SUM)
        assert 1 - sum(coefficients) == pytest.approx(miss, rel=SUM_RTOL, abs=SUM_ATOL)


def _polynomial_deviations(degree: int) -> list[np.ndarray]:
    """Deviations of a polynomial of `degree` in the slab index times BASIS.

    They are of consecutive slabs: the EXTRAPOLATION_HISTORY + 1 a start may combine, and the next.
    """
    return [
        BASIS * np.polyval(POLYNOMIAL[: degree + 1][::-1], n)
        for n in range(EXTRAPOLATION_HISTORY + 2)
    ]


@pytest.mark.parametrize("degree", (0, 1, 2))
def test_best_start_takes_the_order_of_a_polynomial_march(degree):
    """Deviations of a degree in the slab index at constant sums: order degree + 1, plain.

    With the two earlier deviations of a two-beam history the order is at most 2.
    """
    *earlier, solved = _polynomial_deviations(degree)
    sums = (BEAM_SUM,) * 4
    newest_first = tuple(earlier[::-1])
    assert _best_start(solved, newest_first, sums) == StartRule(degree + 1, False)
    two_beam = _best_start(solved, newest_first[:2], sums[:3])
    assert two_beam == StartRule(min(degree + 1, 2), False)


def test_best_start_scales_deviations_proportional_to_the_sums():
    """Deviations proportional to sums falling as q: a scaled start of order 2 is exact."""
    solved, *earlier = (BASIS * x for x in RISING_SUMS)
    assert _best_start(solved, tuple(earlier), RISING_SUMS) == StartRule(2, True)


@pytest.mark.parametrize("bad", (0.0, BEAM_SUM * START_SCALE_RANGE**2))
def test_best_start_stays_plain_without_usable_sums(bad):
    """A dark sum, or one out of START_SCALE_RANGE: no scaled rule is judged."""
    solved, *earlier = (BASIS * x for x in RISING_SUMS)
    sums = (BEAM_SUM, bad, BEAM_SUM)
    assert not _best_start(solved, tuple(earlier), sums).scaled


def test_best_start_needs_two_earlier_deviations_of_the_same_form():
    """None with one earlier deviation, or with one of another shape."""
    sums = (BEAM_SUM,) * 3
    assert _best_start(BASIS, (BASIS,), sums[:2]) is None
    assert _best_start(BASIS, (BASIS, BASIS[:-1]), sums) is None


def test_sample_runs_spread_over_the_pixels():
    """The runs' first entries take distinct pixels leaving no gap above P / runs + 1.

    An array of fewer entries than runs is returned whole.
    """
    pixels = SAMPLE_SHAPE[-1]
    deviation = np.broadcast_to(np.arange(pixels, dtype=np.float64), SAMPLE_SHAPE)
    sample = _sample(deviation)
    assert sample.shape == (
        START_SAMPLE_RUNS,
        min(START_SAMPLE_LENGTH, deviation.size // START_SAMPLE_RUNS),
    )
    firsts = np.unique(sample[:, 0])
    assert firsts.size == START_SAMPLE_RUNS
    gaps = np.diff(np.concatenate(([0.0], firsts, [pixels])))
    assert gaps.max() <= math.ceil(pixels / START_SAMPLE_RUNS + 1)
    small = np.arange(START_SAMPLE_RUNS - 1, dtype=np.float32)
    np.testing.assert_array_equal(_sample(small).ravel(), small)


def _counted_start(medium, intensity, initial):
    """_convolutions, and the start chi_map handed to _solve (its argument `initial`)."""
    with mock.patch.object(slab_module, "_solve", wraps=_solve) as spy:
        chi, state, convolutions = _convolutions(medium, intensity, initial)
    call = inspect.signature(_solve).bind(*spy.call_args.args, **spy.call_args.kwargs)
    return chi, state, convolutions, np.asarray(call.arguments["initial"])


def _start_error(start, state, rule, intensity_sum) -> float:
    """Relative error of start against sum_k c_k s_(n-k) of the rule's deviations (max norms).

    Args:
        start: The start chi_map handed its solver.
        state: The state it started from.
        rule: StartRule of the start.
        intensity_sum: The started slab's _intensity_sum: c_k from _start_coefficients.

    Returns:
        max |start - expected| / max |expected|.
    """
    deviations = (state.deviation, *state.history[: rule.order - 1])
    coefficients = _start_coefficients(rule, state.intensity_sums, intensity_sum)
    expected = sum(
        c * np.asarray(d) for c, d in zip(coefficients, deviations, strict=True)
    )
    return np.abs(start - expected).max() / np.abs(expected).max()


def test_intensity_sum_follows_the_power_not_the_shape():
    """On a radial grid the sum is weighted by r, on a plane it is the plain sum.

    Two Gaussians of one power, the second twice as wide: the same sum on RADIAL within
    POWER_SUM_RTOL, where the unweighted sum of the nodes halves; twice the power doubles it.
    """
    narrow, wide = (gaussian(RADIAL.r, 1.0, width) for width in (WAIST, 2 * WAIST))
    power = _intensity_sum(RADIAL, narrow)
    assert abs(_intensity_sum(RADIAL, wide) / power - 1) <= POWER_SUM_RTOL
    assert abs(np.sum(wide) / np.sum(narrow) - UNWEIGHTED_RATIO) < SHAPE_RATIO_ATOL
    assert _intensity_sum(RADIAL, narrow, narrow) == 2 * power
    plane = plane_grid(PLANE_AXIS, PLANE_AXIS, math.inf)
    window = np.random.default_rng(0).random(plane.window_shape())
    assert _intensity_sum(plane, window, window) == float(
        np.sum(window) + np.sum(window)
    )


def test_radial_march_extrapolates_the_initial_guess():
    """The radial grid (method "jax") starts from the extrapolation too; chi stays the cold chi.

    Kernel convolutions of the 7th slab, measured on this commit: 95 cold, 71 from the last
    deviation, 52 linear, 38 quadratic.
    """
    medium = nonlocal_medium(
        RADIAL, CONSERVING_TABLE, default_transport(CONSERVING_TABLE)
    )
    counting = dataclasses.replace(
        medium,
        convolve=tree_util.Partial(_counting_convolve, inner=medium.convolve),
    )
    *earlier, last = (
        gaussian(RADIAL.r, MARCH_DRIFT**k, WAIST) for k in range(MARCH_SLABS)
    )
    intensity_sum = _intensity_sum(RADIAL, last)
    state = None
    for intensity in earlier:
        _, state, _ = _convolutions(counting, intensity, state)
    reference, _, cold = _convolutions(counting, last, None)
    counts = []
    for held in range(EXTRAPOLATION_HISTORY + 1):
        cut = state._replace(history=state.history[:held], start_rule=None)
        chi, _, convolutions, start = _counted_start(counting, last, cut)
        rule = StartRule(held + 1, False)
        assert _start_error(start, state, rule, intensity_sum) <= START_RTOL
        np.testing.assert_allclose(
            np.asarray(chi), np.asarray(reference), rtol=WARM_RTOL
        )
        counts.append(convolutions)
    previous, *extrapolated = counts
    assert max(extrapolated) < previous < cold
    longer = state._replace(history=(*state.history, state.deviation), start_rule=None)
    *_, start = _counted_start(counting, last, longer)
    rule = StartRule(EXTRAPOLATION_HISTORY + 1, False)
    assert _start_error(start, state, rule, intensity_sum) <= START_RTOL


WEAK_DRIVE = (
    1e-18  # scale of one class's right-hand side; below the 2.2e-16 GMRES threshold
)
LOOSE_TOLERANCE = 1e-2  # relative residual; the classes stop at different residuals
WEAK_SLACK = 10.0  # weak class's max error over tolerance x its scale at sigma_vc = sigma_SE: 2.4 measured at 1e-6, 1.8 at 1e-5 (M3 Max)


def _solve_scaled(medium, intensity, drive, tolerance, initial):
    """Deviation and residual of _solve with class v's right-hand side times drive[v]."""
    grid, table = medium.grid, medium.table
    window_shape, offset = grid.window_shape(), tuple(grid.offset)
    generator, _, _, rhs, tau, pixel_drive = _slab_data(
        jnp.asarray(intensity),
        jnp.asarray(table.intensities),
        jnp.asarray(table.generator),
        jnp.asarray(table.readout),
        jnp.asarray(table.trace),
        jnp.asarray(table.thermal),
        medium.convolve,
        medium.mask,
        medium.weight,
        window_shape,
        tuple(grid.box_shape),
        offset,
    )
    scale = jnp.asarray(drive).reshape(-1, *([1] * (rhs.ndim - 1)))
    norms = _drive_norms(pixel_drive, medium.mask, window_shape, offset)
    solution, residual = _solve(
        scale * rhs,
        jnp.zeros_like(rhs) if initial is None else initial,
        tolerance,
        tau,
        jnp.asarray(drive) * norms,
        medium.convolve,
        medium.mask,
        generator,
        medium.outside,
        medium.transport.rate,
        window_shape,
        offset,
        KRYLOV_DIMENSION,
        MAX_RESTARTS,
    )
    return np.asarray(solution), float(residual)


def test_weak_and_dark_classes_are_solved_per_class():
    """A class with a 1e-18 drive is solved to scale; a dark class is exactly 0, warm start or not.

    At sigma_vc = sigma_SE, where WEAK_SLACK was measured: at sigma_vc = 2.5e-17 m^2 the weak
    class's error is 81 x tolerance x its scale (the reference class carries the same error).
    """
    transport = default_transport(
        CONSERVING_TABLE, velocity_changing_cross_section=SPIN_EXCHANGE_CROSS_SECTION
    )
    medium = nonlocal_medium(RADIAL, CONSERVING_TABLE, transport)
    intensity = gaussian(RADIAL.r, 1.0, WAIST)
    reference, _ = _solve_scaled(
        medium, intensity, (1.0, 1.0, 1.0), SOLVE_TOLERANCE, None
    )
    solution, residual = _solve_scaled(
        medium, intensity, (1.0, WEAK_DRIVE, 0.0), SOLVE_TOLERANCE, reference
    )
    assert residual <= RESIDUAL_SLACK * SOLVE_TOLERANCE
    np.testing.assert_allclose(solution[0], reference[0], rtol=1e-9)
    np.testing.assert_allclose(
        solution[1],
        WEAK_DRIVE * reference[1],
        atol=WEAK_SLACK * SOLVE_TOLERANCE * WEAK_DRIVE * np.abs(reference[1]).max(),
    )
    np.testing.assert_array_equal(solution[2], 0.0)


def test_residual_is_the_worst_class():
    """The reported residual is the largest of the per-class residuals."""
    medium = nonlocal_medium(
        RADIAL, CONSERVING_TABLE, default_transport(CONSERVING_TABLE)
    )
    intensity = gaussian(RADIAL.r, 1.0, WAIST)
    alone = [
        _solve_scaled(medium, intensity, only, LOOSE_TOLERANCE, None)[1]
        for only in np.eye(N_VELOCITY)
    ]
    _, together = _solve_scaled(
        medium, intensity, np.ones(N_VELOCITY), LOOSE_TOLERANCE, None
    )
    assert min(alone) < 0.9 * max(alone)
    assert together == pytest.approx(max(alone), rel=1e-12)


def _reach_delta_chi(table, nodes, radius_max):
    """The change delta chi = chi - chi(I = 0) of REACH_BEAM on a radial grid, as a cubic spline of r."""
    grid = radial_grid(nodes, radius_max)
    transport = default_transport(
        table, velocity_changing_cross_section=REACH_CROSS_SECTION
    )
    medium = nonlocal_medium(grid, table, transport)
    chi, _ = chi_map(medium, gaussian(grid.r, *REACH_BEAM))
    delta = np.asarray(chi) - medium.chi_zero
    return interpolate.CubicSpline(grid.r, delta)


@pytest.mark.parametrize("temperature", REACH_TEMPERATURES)
def test_radial_delta_chi_does_not_depend_on_the_grid_reach(temperature):
    # the long flights are integrated in free space: a grid 3.3 mm past the wall gives the
    # delta chi of one 19.3 mm past it, at l = 0.5 to 570 times the gap
    table = build_pumping_table(
        temperature,
        DETUNING,
        intensity_min=NODES[0],
        intensity_max=NODES[1],
        points_per_decade=1,
        n_velocity=N_VELOCITY,
    )
    radius = np.linspace(0.0, CELL_RADIUS - REACH_INNER, 400)
    near, far = (
        _reach_delta_chi(table, nodes, radius_max)(radius)
        for nodes, radius_max in REACH_GRIDS
    )
    assert np.abs(near - far).max() <= REACH_TOLERANCE * np.abs(far).max()


def test_rejects_bad_shapes_and_grids():
    transport = default_transport(CONSERVING_TABLE)
    medium = nonlocal_medium(RADIAL, CONSERVING_TABLE, transport)
    with pytest.raises(ValueError, match="window"):
        chi_map(medium, np.zeros(RADIAL.r.size + 1))
    with pytest.raises(ValueError, match="beyond"):
        nonlocal_medium(radial_grid(16, 10e-3), CONSERVING_TABLE, transport)
    with pytest.raises(ValueError, match="beyond"):
        nonlocal_medium(radial_grid(64, CELL_RADIUS), CONSERVING_TABLE, transport)
    with pytest.raises(ValueError, match="beyond"):
        nonlocal_medium(RADIAL, CONSERVING_TABLE, Transport(1.0, 1.0, math.inf))
    window = np.linspace(-1e-3, 1e-3, 8)
    with pytest.raises(ValueError, match="hold the cell"):
        nonlocal_medium(
            plane_grid(window, window, math.inf), CONSERVING_TABLE, transport
        )
    state = chi_map(medium, np.zeros(RADIAL.r.size))[1]
    short = state._replace(deviation=state.deviation[..., :-1])
    with pytest.raises(ValueError, match="initial state shape"):
        chi_map(medium, np.zeros(RADIAL.r.size), initial=short)


@pytest.mark.parametrize("method", PLANE_METHODS)
def test_wrong_shape_state_raises_one_message_for_every_method(method):
    # A deviation of neither the box's nor the packed shape, in the method's own array type.
    x = np.linspace(-WRONG_STATE_HALF_WIDTH, WRONG_STATE_HALF_WIDTH, WRONG_STATE_WINDOW)
    transport = Transport(
        transit_table().speed, transit_table().spin_exchange_rate, math.inf
    )
    medium = nonlocal_medium(plane_grid(x, x, math.inf), transit_table(), transport)
    box = (*transit_table().generator.shape[1:3], *medium.grid.box_shape)
    short = (*box[:-1], box[-1] - CUT_PIXELS)
    wrong = SlabState(_method_array(np.zeros(short), method), SOLVE_TOLERANCE, ())
    expected = (
        f"initial state shape {short} fits neither the medium's box {box} "
        "nor its packed pixels"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(expected)}$"):
        chi_map(medium, np.zeros(medium.grid.window_shape()), wrong, method=method)


@pytest.mark.parametrize(
    "fields",
    [
        (1.0, 0.0, CELL_RADIUS),
        (-1.0, 1.0, CELL_RADIUS),
        (1.0, 1.0, 0.0),
        (math.nan, 1.0, CELL_RADIUS),
    ],
)
def test_transport_rejects_unphysical_fields(fields):
    with pytest.raises(ValueError, match="need rate > 0, speed >= 0"):
        Transport(*fields)


@pytest.mark.parametrize("method", PLANE_METHODS)
def test_off_centre_window_sees_the_wall_on_the_cell_axis(method):
    # Both windows sit on the same 0.2 mm lattice and get boxes of the same size centred on the
    # cell axis, hence the same periodic cell: chi agrees where they overlap. A box centred on the
    # shifted window ends at x = -10.4 mm and cuts the cell (measured 6e-8 relative mismatch).
    spacing = 0.2e-3
    centred = np.arange(60) * spacing - 6e-3
    shifted = np.arange(60) * spacing - 2e-3  # x in [-2, 9.8] mm
    transport = default_transport(CONSERVING_TABLE)
    chis = []
    for x in (centred, shifted):
        grid = plane_grid(x, x, CELL_RADIUS)
        box_x, _ = grid.box_axes()
        assert box_x[0] <= -CELL_RADIUS and box_x[-1] >= CELL_RADIUS
        medium = nonlocal_medium(grid, CONSERVING_TABLE, transport)
        intensity = gaussian(np.hypot(x[:, None], x[None, :]), 0.05, 0.5e-3)
        chis.append(
            np.asarray(chi_map(medium, intensity, tolerance=1e-10, method=method)[0])
        )
    overlap = slice(20, 60), slice(0, 40)  # centred[20:] == shifted[:40]
    np.testing.assert_allclose(centred[overlap[0]], shifted[overlap[1]], atol=1e-15)
    np.testing.assert_allclose(
        chis[1][overlap[1], overlap[1]], chis[0][overlap[0], overlap[0]], rtol=1e-9
    )


@pytest.mark.parametrize("method", PLANE_METHODS)
def test_plane_window_matches_radial_grid_in_production(method):
    # Production path: default table (10 Doppler classes, 64 nodes per decade), 64^2 window of
    # 12 mm in the padded box with the wall at CELL_RADIUS, against the radial grid.
    # Measured max |d chi_plane - d chi_radial| / max |d chi_radial| at 0.5 W and 5 W: 3.4e-5 and 2.5e-5 at the
    # default sigma_vc, 3.3e-5 and 2.3e-5 at sigma_SE, 3.3e-5 and 2.7e-5 at 2.5e-17 m^2 (box, p9c-docs-plane.log, 2026-12-16).
    table = build_pumping_table(TEMPERATURE, DETUNING)
    transport = default_transport(table)
    x = (np.arange(64) - 31.5) * (OWNER_WINDOW_WIDTH / 64)
    plane = nonlocal_medium(plane_grid(x, x, CELL_RADIUS), table, transport)
    radial_nodes = radial_grid(1024, 25e-3)
    radial = nonlocal_medium(radial_nodes, table, transport)
    radius = np.hypot(x[:, None], x[None, :])
    dark_plane = np.asarray(chi_map(plane, np.zeros((64, 64)), method=method)[0])
    dark_radial = np.asarray(chi_map(radial, np.zeros(radial_nodes.r.size))[0])
    for power in (0.5, 5.0):
        plane_chi = np.asarray(
            chi_map(plane, gaussian(radius, power, WAIST), method=method)[0]
        )
        radial_chi = np.asarray(
            chi_map(radial, gaussian(radial_nodes.r, power, WAIST))[0]
        )
        reference = radial_chi - dark_radial
        on_window = np.interp(radius, radial_nodes.r, reference.real) + 1j * np.interp(
            radius, radial_nodes.r, reference.imag
        )
        error = np.abs(plane_chi - dark_plane - on_window).max()
        assert error <= 3e-4 * np.abs(reference).max()


HYPERFINE = build_basis("Rb87", ("D2",), "hyperfine")
WEAK_PEAK = 1e-3  # W/m^2; << the first table node, so the response is linear
SOURCE_WAIST = 0.5e-3  # m


def _weighted_source(source_radius, radius, speed, rate):
    if source_radius == 0.0:
        return 0.0
    else:
        return (
            2
            * math.pi
            * source_radius
            * kernel(source_radius, speed, rate)
            * math.exp(-2 * (radius - source_radius) ** 2 / SOURCE_WAIST**2)
            * special.i0e(4 * radius * source_radius / SOURCE_WAIST**2)
        )


def _ballistic_gaussian(radius, speed, rate):
    """Closed form G * exp(-2 r^2 / w^2) by real-space quadrature."""
    split = radius + 5 * SOURCE_WAIST
    points = [radius] if radius > 0 else None
    args = (radius, speed, rate)
    near, _ = integrate.quad(
        _weighted_source, 0.0, split, args=args, limit=500, points=points
    )
    far, _ = integrate.quad(_weighted_source, split, np.inf, args=args, limit=500)
    return near + far


def test_weak_beam_follows_ballistic_green_function():
    # Hyperfine basis: S0 = R_SE (p_th 1^T - 1); with gamma_c = R_SE (sigma_vc = sigma_SE, set
    # here: not the default), (gamma_c + S0) delta = 0 for 1^T delta = 0, so
    # delta = m G * [I S1 p_th] exactly at first order in I.
    table = build_pumping_table(
        TEMPERATURE,
        DETUNING,
        basis=HYPERFINE,
        intensity_min=1.0,
        intensity_max=10.0,
        points_per_decade=1,
        n_velocity=N_VELOCITY,
    )
    transport = default_transport(
        table, velocity_changing_cross_section=SPIN_EXCHANGE_CROSS_SECTION
    )
    medium = nonlocal_medium(RADIAL, table, transport)
    profile = np.exp(-2 * RADIAL.r**2 / SOURCE_WAIST**2)
    _, state = chi_map(medium, WEAK_PEAK * profile, tolerance=1e-12)
    slope = (
        (table.generator[1] - table.generator[0]) @ table.thermal / table.intensities[1]
    )
    nodes = [
        0,
        int(np.searchsorted(RADIAL.r, 0.5e-3)),
        int(np.searchsorted(RADIAL.r, 2e-3)),
    ]
    spread = np.array(
        [
            _ballistic_gaussian(RADIAL.r[i], transport.speed, transport.rate)
            for i in nodes
        ]
    )
    expected = WEAK_PEAK * slope[:, :, None] * spread
    np.testing.assert_allclose(
        np.asarray(state.deviation)[..., nodes],
        expected,
        rtol=1e-5,
        atol=1e-5 * np.abs(expected).max(),
    )


def test_velocity_changing_default_sets_the_collision_rate():
    """gamma_c = N_Rb sigma_vc v_rel at the default sigma_vc; sigma_SE gives the table's R_SE bitwise."""
    transport = default_transport(CONSERVING_TABLE)
    assert transport.rate == pytest.approx(
        CONSERVING_TABLE.spin_exchange_rate
        * VELOCITY_CHANGING_CROSS_SECTION
        / SPIN_EXCHANGE_CROSS_SECTION,
        rel=1e-15,
    )
    assert not transport.axial_redistribution
    spin_exchange = default_transport(
        CONSERVING_TABLE, velocity_changing_cross_section=SPIN_EXCHANGE_CROSS_SECTION
    )
    assert spin_exchange.rate == CONSERVING_TABLE.spin_exchange_rate
    with pytest.raises(ValueError, match="rate"):
        default_transport(CONSERVING_TABLE, velocity_changing_cross_section=0.0)


def test_default_transport_ignores_the_tables_cross_section():
    """gamma_c = N_Rb sigma_vc sqrt(16 k_B T / (pi m)) whatever sigma_SE built the table."""
    detunings = (-8e9, 2e9)  # Hz from F2_F3p and D1_F2_F2p
    kwargs = {
        "fluid_range": NODES,
        "defect_range": NODES,
        "points_per_decade": 1,
        "n_velocity": N_VELOCITY,
        "cache": False,
    }
    default = build_two_beam_table(TEMPERATURE, *detunings, **kwargs)
    doubled = build_two_beam_table(
        TEMPERATURE,
        *detunings,
        spin_exchange_cross_section=2 * SPIN_EXCHANGE_CROSS_SECTION,
        **kwargs,
    )
    rate = default_transport(doubled).rate
    assert rate == pytest.approx(default_transport(default).rate, rel=1e-15)
    closed_form = (
        float(number_density(TEMPERATURE))
        * VELOCITY_CHANGING_CROSS_SECTION
        * math.sqrt(16 * BOLTZMANN * TEMPERATURE / (math.pi * RB87.mass))
    )
    assert rate == pytest.approx(closed_form, rel=1e-12)


def _redistributed_tier1(table, node, rate):
    """Uniform beam, infinite cell: gamma_c (delta_j - sum_k w_k delta_k) - S_j delta_j = (S_j - S0_j) p_th."""
    generator = np.asarray(table.generator[node])
    n_velocity, n_g = generator.shape[:2]
    weights = doppler_mesh(n_velocity)[1]
    mixing = np.kron(
        np.eye(n_velocity) - np.outer(np.ones(n_velocity), weights / weights.sum()),
        np.eye(n_g),
    )
    system = rate * mixing - linalg.block_diag(*generator)
    thermal = np.asarray(table.thermal)
    drive = np.einsum("vgh,h->vg", generator - np.asarray(table.generator[0]), thermal)
    populations = thermal + np.linalg.solve(system, drive.ravel()).reshape(
        n_velocity, n_g
    )
    readout, trace = np.asarray(table.readout[node]), np.asarray(table.trace[node])
    return complex(
        np.sum(np.sum(readout * populations, 1) / np.sum(trace * populations, 1))
    )


def _uniform_chi(table, axial):
    """Susceptibility of a uniform beam at table node AXIAL_NODE on an infinite plane, method "jax"."""
    x = np.linspace(-1e-3, 1e-3, 8)
    transport = Transport(
        table.speed, table.spin_exchange_rate, math.inf, axial_redistribution=axial
    )
    medium = nonlocal_medium(plane_grid(x, x, math.inf), table, transport)
    intensity = float(table.intensities[AXIAL_NODE])
    chi, _ = chi_map(medium, np.full((8, 8), intensity), tolerance=1e-12)
    return np.asarray(chi), medium.chi_zero


def test_axial_redistribution_of_a_uniform_beam_is_the_coupled_local_solve():
    """A collision redraws v_z too: the classes couple through gamma_c sum_k w_k delta_k."""
    per_class, chi_zero = _uniform_chi(AXIAL_TABLE, axial=False)
    chi, _ = _uniform_chi(AXIAL_TABLE, axial=True)
    pumped = np.abs(per_class - chi_zero).max()
    assert np.abs(chi - per_class).max() > AXIAL_MIN_SHIFT * pumped
    expected = _redistributed_tier1(
        AXIAL_TABLE, AXIAL_NODE, AXIAL_TABLE.spin_exchange_rate
    )
    np.testing.assert_allclose(chi, expected, rtol=0, atol=1e-10 * pumped)


@pytest.mark.parametrize("method", ["native", "metal", "cuda"])
def test_axial_redistribution_needs_jax(method):
    x = np.linspace(-1e-3, 1e-3, 4)
    transport = Transport(
        CONSERVING_TABLE.speed, CONSERVING_TABLE.spin_exchange_rate, math.inf, True
    )
    medium = nonlocal_medium(plane_grid(x, x, math.inf), CONSERVING_TABLE, transport)
    with pytest.raises(ValueError, match="axial_redistribution needs 'jax'"):
        chi_map(medium, np.ones((4, 4)), method=method)


def _trapped_table(temperature, detuning, n_velocity):
    """The trapped tests' TrappedTable, its local rate the transit at WAIST."""
    local_rate = float(
        collision_rates(production_basis(), "D2", temperature, WAIST).transit
    )
    return build_trapped_table(
        temperature,
        detuning,
        count=TRAPPED_COUNT,
        local_rate=local_rate,
        n_velocity=n_velocity,
        **TRAPPED_GRID,
    )


@pytest.fixture(scope="module")
def trapped():
    """TrappedTable at 150 C, -2.5 GHz on a 3-decade grid, local rate the transit at WAIST."""
    return _trapped_table(TEMPERATURE, DETUNING, TRAPPED_VELOCITIES)


def test_excitation_loss_needs_trapping():
    """An excitation loss without trapping has no photon solve to act in: ValueError."""
    loss = excitation_loss(TEMPERATURE, RB87, number_density(TEMPERATURE))
    with pytest.raises(ValueError, match="excitation_loss"):
        nonlocal_medium(
            RADIAL,
            transit_table(),
            default_transport(transit_table()),
            excitation_loss=loss,
        )


@pytest.mark.parametrize("method", RADIAL_METHODS)
def test_untrapped_medium_has_no_closure(method):
    medium = nonlocal_medium(
        RADIAL, transit_table(), default_transport(transit_table())
    )
    _, state = chi_map(medium, np.full(RADIAL.r.size, 1e4), method=method)
    assert medium.trapping is None
    assert state.trapping is None


def _trapped_medium(trapped, grid, photon_nodes=MARCH_PHOTON_NODES, loss=None):
    """A trapped medium of the trapped tests' cell on a grid."""
    return nonlocal_medium(
        grid,
        trapped.table,
        default_transport(trapped.table),
        trapping=trapped,
        photon_nodes=photon_nodes,
        excitation_loss=loss,
    )


def _trapped_plane(trapped, pixels, photon_nodes=MARCH_PHOTON_NODES, loss=None):
    """A trapped medium on a pixels^2 plane window over the cell, and the trapped tests' beam on it; loss as nonlocal_medium's excitation_loss."""
    x = np.linspace(-CELL_RADIUS, CELL_RADIUS, pixels)
    medium = _trapped_medium(trapped, plane_grid(x, x, CELL_RADIUS), photon_nodes, loss)
    return medium, gaussian(np.hypot(x[:, None], x[None, :]), TRAPPED_POWER, WAIST)


def _trapped_radial(trapped):
    """A trapped medium on TRAPPED_PIXELS, and the trapped tests' beam on it."""
    return _trapped_medium(trapped, TRAPPED_PIXELS), gaussian(
        TRAPPED_PIXELS.r, TRAPPED_POWER, WAIST
    )


@needs_native
def test_trapping_closure_forwards_n_threads(trapped):
    """n_threads reaches every native call of the trapping closure."""
    with (
        mock.patch.object(
            native, "contract_rates", wraps=native.contract_rates
        ) as contract,
        mock.patch.object(native, "cylinder_flux", wraps=native.cylinder_flux) as flux,
        mock.patch.object(native, "slab_solve", wraps=native.slab_solve) as solve,
    ):
        chi_map(*_trapped_radial(trapped), method="native", n_threads=2)
    for spy in (contract, flux, solve):
        assert spy.call_args_list
        assert all(call.kwargs["n_threads"] == 2 for call in spy.call_args_list)


def test_trapped_medium_rejects_another_table_and_an_open_cell(trapped):
    transport = default_transport(trapped.table)
    with pytest.raises(ValueError, match=r"table = trapping\.table"):
        nonlocal_medium(TRAPPED_PIXELS, transit_table(), transport, trapping=trapped)
    x = np.linspace(-1e-3, 1e-3, 4)
    with pytest.raises(ValueError, match="finite cell radius"):
        nonlocal_medium(
            plane_grid(x, x, math.inf),
            trapped.table,
            dataclasses.replace(transport, cell_radius=math.inf),
            trapping=trapped,
        )


def test_trapped_medium_rejects_a_fine_intensity(trapped):
    medium, intensity = _trapped_plane(trapped, PLANE_PIXELS)
    with pytest.raises(NotImplementedError, match="fine intensities"):
        chi_map(medium, np.ones(tuple(2 * n for n in intensity.shape)), method="jax")
    with pytest.raises(NotImplementedError, match="undersampling = 1"):
        chi_map(medium, intensity, method="jax", undersampling=2)


@pytest.mark.parametrize("method", FAR_START_METHODS)
@pytest.mark.parametrize("scale", (None, CLOSURE_LOSS_SCALE))
def test_plane_trapping_closes_to_the_radial_rates(trapped, method, scale):
    """A round beam's plane slab closes to the rates of a radial slab, and has its chi.

    The radial slab takes the beam itself, the plane one the azimuthal mean of its pixels. The
    radial medium is built on its own, on the radial grid the plane closure is to use. With the
    excitation loss on both the same holds.
    """
    loss = _scaled_loss(trapped, scale)
    medium, intensity = _trapped_plane(trapped, PLANE_PIXELS, loss=loss)
    grid = radial_grid(TRAPPING_RADIAL_NODES, TRAPPING_RADIAL_REACH * CELL_RADIUS)
    radial = _trapped_medium(trapped, grid, loss=loss)
    r = radial.grid.r
    want, closed = chi_map(
        radial,
        gaussian(r, TRAPPED_POWER, WAIST),
        method=method if method == "jax" else "native",
    )
    chi, state = chi_map(medium, intensity, method=method)
    assert closed.trapping is not None and state.trapping is not None
    np.testing.assert_allclose(
        np.log(state.trapping.rates),
        np.log(closed.trapping.rates),
        rtol=0,
        atol=PLANE_RATES_ATOL,
    )
    pixels = np.hypot(medium.grid.x[:, None], medium.grid.y[None, :])
    cell = pixels < CELL_RADIUS - 2 * (r[1] - r[0])  # the wall lies between two nodes
    want = np.interp(pixels[cell], r, np.asarray(want))
    assert chi_error(np.asarray(chi)[cell], want, medium.chi_zero) <= PLANE_CHI_ERROR


@pytest.mark.parametrize("method", FAR_START_METHODS)
def test_trapped_window_that_cuts_the_cell(trapped, method):
    """A window without the cell's edge gives the chi of the whole cell on its pixels: the beam is dark outside it."""
    whole, intensity = _trapped_plane(trapped, PLANE_PIXELS)
    x = whole.grid.x
    kept = np.flatnonzero(np.abs(x) < CUT_HALF_WIDTH)
    cut = _trapped_medium(trapped, plane_grid(x[kept], x[kept], CELL_RADIUS))
    part = np.ix_(kept, kept)
    want, _ = chi_map(whole, intensity, method=method)
    chi, state = chi_map(cut, intensity[part], method=method)
    assert chi_error(chi, np.asarray(want)[part], whole.chi_zero) <= CUT_CHI_ERROR
    warm, _ = chi_map(cut, intensity[part], state, method=method)
    assert chi_error(warm, chi, whole.chi_zero) <= CHI_SLACK * SOLVE_TOLERANCE


@needs_native
def test_trapped_slab_starts_from_a_bare_window_state(monkeypatch):
    """A trapped plane medium takes the state of a bare one solved on its window alone."""
    table = build_trapped_table(
        TEMPERATURE,
        DETUNING,
        count=TRAPPED_COUNT,
        local_rate=0.0,  # a bare medium with a local rate has no reduced slab
        n_velocity=TRAPPED_VELOCITIES,
        **TRAPPED_GRID,
    )
    x = np.linspace(-CELL_RADIUS, CELL_RADIUS, PLANE_PIXELS)
    x = x[np.abs(x) < REDUCED_HALF_WIDTH]
    grid = plane_grid(x, x, CELL_RADIUS)
    intensity = gaussian(np.hypot(x[:, None], x[None, :]), TRAPPED_POWER, WAIST)
    bare = nonlocal_medium(grid, table.table, default_transport(table.table))
    with monkeypatch.context() as patch:
        patch.setattr(nonlocal_chi, "_window", always_reduced)
        _, state = chi_map(bare, intensity, method="native")
    assert state.deviation.shape[1] == bare.outside.shape[1] - 1
    medium = _trapped_medium(table, grid)
    cold, _ = chi_map(medium, intensity, method="native")
    warm, _ = chi_map(medium, intensity, state, method="native")
    assert chi_error(warm, cold, medium.chi_zero) <= CHI_SLACK * SOLVE_TOLERANCE
    cropped = state._replace(deviation=state.deviation[..., :-1])
    with pytest.raises(ValueError, match="fits neither"):
        chi_map(medium, intensity, cropped, method="native")


def test_tighten_stops_at_the_smallest_share(trapped):
    """The slab tolerance drops tenfold while no step lowers the residual, down to a floor, then raises."""
    medium, intensity = _trapped_plane(trapped, PLANE_PIXELS)
    assert medium.trapping is not None
    closure = closures_module._Closure(
        medium, medium.trapping, intensity, None, SOLVE_TOLERANCE, CLOSURE_METHOD
    )
    assert closure.slab_share == TRAPPING_SLAB_SHARE
    closure.tighten(1.0)
    closure.tighten(1.0)
    assert closure.slab_share == pytest.approx(TRAPPING_SLAB_SHARE_MIN)
    with pytest.raises(RuntimeError, match="no step lowers"):
        closure.tighten(1.0)


@pytest.mark.parametrize("plane", [False, True], ids=["radial", "plane"])
def test_closure_tolerances_follow_the_grid(trapped, plane):
    """The closure runs to its share of chi_map's tolerance, its slab solves to their own; a plane slab's one solve to the plane's."""
    medium, intensity = (
        _trapped_plane(trapped, PLANE_PIXELS) if plane else _trapped_radial(trapped)
    )
    with mock.patch.object(
        closures_module, "_slab_readings", wraps=closures_module._slab_readings
    ) as solve:
        chi_map(medium, intensity, method=CLOSURE_METHOD)
    closure = solve.call_args_list[0].args[0]
    assert closure.goal == TRAPPING_CLOSURE_SHARE * SOLVE_TOLERANCE
    shares = [call.args[0].slab_share for call in solve.call_args_list]
    assert shares[0] == TRAPPING_SLAB_SHARE
    if plane:
        assert shares.count(TRAPPING_PLANE_SLAB_SHARE) == 1
        assert shares[-1] == TRAPPING_PLANE_SLAB_SHARE
    else:
        assert TRAPPING_PLANE_SLAB_SHARE not in shares


def _local_jacobians(trapped, method):
    """_local_jacobian on one photon annulus and the central differences of the residual there, (2, 2) each."""
    intensity = np.full(
        TRAPPED_PIXELS.r.size, float(trapped.table.intensities[LOCAL_NODES[0]])
    )
    medium = nonlocal_medium(
        TRAPPED_PIXELS,
        trapped.table,
        Transport(0.0, LOCAL_COLLISION_RATE, CELL_RADIUS),
        trapping=trapped,
        photon_nodes=1,
    )
    _, state = chi_map(medium, intensity, method=method)
    assert medium.trapping is not None and state.trapping is not None
    closure = closures_module._Closure(
        medium, medium.trapping, intensity, None, SOLVE_TOLERANCE, method
    )
    unknowns = np.log(state.trapping.rates).ravel() + JACOBIAN_OFFSET
    closure.evaluate(unknowns)
    local = _local_jacobian(closure)
    return local, _central_differences(closure, unknowns)


def _central_differences(closure, unknowns):
    """Derivatives d residual / d ln R of the closure at unknowns by central differences, (n, n)."""
    columns = [
        (closure.residual(unknowns + step) - closure.residual(unknowns - step))
        / (2 * JACOBIAN_STEP)
        for step in JACOBIAN_STEP * np.eye(unknowns.size)
    ]
    return np.stack(columns, axis=1)


def test_local_jacobian_is_the_full_one_on_one_annulus(trapped):
    """With no transport and one annulus the atoms answer only their node's rates: the local Jacobian is d(ln Phi - ln R) / d ln R."""
    local, differences = _local_jacobians(trapped, CLOSURE_METHOD)
    np.testing.assert_allclose(local, differences, rtol=0, atol=JACOBIAN_ATOL)


class _LocalSlabClosure:
    """A closure whose slab answers each photon node's rates alone, in closed form."""

    def __init__(self, photon):
        self.photon = photon
        self.n_threads = native.N_THREADS
        self.last = None
        self.photon_seconds = 0.0

    def evaluate(self, unknowns):
        photon = self.photon
        decay_rate = photon.trapped.decay_rate
        rates = np.exp(unknowns).reshape(photon.thermal.size, -1)
        uptake = photon.thermal[:, None] / (1 + rates / decay_rate)
        ripple = 1 + LOCAL_SLAB_UPTAKE_RIPPLE * np.cos(np.arange(photon.radius.size))
        pumped = ripple * rates * uptake
        laser = LOCAL_SLAB_LASER * np.exp(-2 * (photon.radius / WAIST) ** 2)
        decay = laser + photon.transfer.T @ pumped / decay_rate
        sources = (rates, decay, uptake, pumped)
        gross, bleach = closures_module._photon_rates(photon, *sources)
        self.last = closures_module._Evaluation(
            unknowns, None, None, sources, gross, bleach
        )
        return self.last

    def residual(self, unknowns):
        return np.log(self.evaluate(unknowns).rates).ravel() - unknowns


def _local_slab(trapped):
    """A _LocalSlabClosure on the trapped radial medium's photon side, and its test point ln R."""
    photon = _photon_side(trapped, MARCH_PHOTON_NODES, TRAPPED_PIXELS, CELL_RADIUS)
    profile = np.exp(-2 * (photon.radius / WAIST) ** 2)
    rates = LOCAL_SLAB_RATE * photon.trapped.decay_rate * profile
    unknowns = np.log(np.outer(LOCAL_SLAB_RATE_RATIOS, rates)).ravel()
    return _LocalSlabClosure(photon), unknowns


def test_local_jacobian_orders_components_and_nodes(trapped):
    """Each F and node answers its own rates: the local Jacobian is the full one, row and column in the rates' order."""
    closure, unknowns = _local_slab(trapped)
    start = closure.evaluate(unknowns)
    local = _local_jacobian(closure)
    assert closure.last is start
    np.testing.assert_allclose(
        local,
        _central_differences(closure, unknowns),
        rtol=0,
        atol=JACOBIAN_ATOL,
    )


def _newton_closed(closure, unknowns):
    """The ln R that Newton's method with central differences reaches from unknowns."""
    for _ in range(LOCAL_SLAB_NEWTON_STEPS):
        residual = closure.residual(unknowns)
        if np.max(np.abs(residual)) <= LOCAL_SLAB_RESIDUAL_ATOL:
            break
        jacobian = _central_differences(closure, unknowns)
        unknowns = unknowns - np.linalg.solve(jacobian, residual)
    return unknowns


def test_photon_rates_keep_the_resummed_fixed_point(trapped):
    """The fixed point of ln Phi = ln R is that of the laser light with every re-emission summed."""
    closure, unknowns = _local_slab(trapped)
    closed = _newton_closed(closure, unknowns)
    np.testing.assert_allclose(
        closure.residual(closed), 0.0, rtol=0, atol=LOCAL_SLAB_RESIDUAL_ATOL
    )
    rates, *_ = closure.last.sources
    np.testing.assert_allclose(
        _resum_laser_light(closure.photon, closure.last.sources, closure.last.bleach),
        rates,
        rtol=FIXED_POINT_RTOL,
    )


def test_photon_rates_reject_an_amplifying_bleach(trapped):
    """One annulus whose atoms amplify the trapped light leaves no rates anywhere."""
    closure, unknowns = _local_slab(trapped)
    rates, decay, uptake, pumped = closure.evaluate(unknowns).sources
    uptake = uptake.copy()
    uptake[1, 2] *= -1
    phi, _ = closures_module._photon_rates(closure.photon, rates, decay, uptake, pumped)
    assert np.all(np.isnan(phi))


def _resum_laser_light(photon, sources, bleach):
    """The rates of the laser light alone with every re-emission summed, from the photon sources at the bleach, (n_F, n_k)."""
    _, decay, _, pumped = sources
    decay_rate = photon.trapped.decay_rate
    laser = photon.redistributed * (
        np.linalg.solve(photon.transfer.T, decay) - pumped / decay_rate
    )
    operators = [
        trapping.cylinder_operator(photon.radius, CELL_RADIUS, k, e, b, table=chords)
        for k, e, b, chords in zip(
            photon.absorption, photon.emission, bleach, photon.chords, strict=True
        )
    ]
    excitation = trapping.component_holstein_solve(
        operators, laser, photon.transfer, _survival(photon, decay)
    )
    return trapping.trapped_rates(
        operators, excitation, bleach, photon.thermal, decay_rate
    )


def _resummed_rates(trapped, method, scale):
    """The rates of the laser light alone with every re-emission summed, at the closed state, and the closed rates, (n_F, n_k) each."""
    medium = nonlocal_medium(
        TRAPPED_PIXELS,
        trapped.table,
        default_transport(trapped.table),
        trapping=trapped,
        photon_nodes=MARCH_PHOTON_NODES,
        excitation_loss=_scaled_loss(trapped, scale),
    )
    beam = gaussian(TRAPPED_PIXELS.r, TRAPPED_POWER, WAIST)
    _, state = chi_map(medium, beam, method=method)
    photon = medium.trapping
    assert photon is not None and state.trapping is not None
    closure = closures_module._Closure(
        medium, photon, beam, None, SOLVE_TOLERANCE, method
    )
    evaluation = closure.evaluate(np.log(state.trapping.rates).ravel())
    rates = _resum_laser_light(photon, evaluation.sources, evaluation.bleach)
    return rates, state.trapping.rates


@pytest.mark.parametrize("scale", (None, CLOSURE_LOSS_SCALE))
def test_closed_rates_resum_the_laser_light(trapped, scale):
    """At the closed rates, summing every re-emission of the laser light alone gives those rates back."""
    resummed, closed = _resummed_rates(trapped, CLOSURE_METHOD, scale)
    np.testing.assert_allclose(resummed, closed, rtol=RESUM_RTOL)


def _near_resonance_slab(n_velocity, photon_nodes, method):
    """The state of a cold 5 W slab at 100 C, -0.25 GHz on the radial grid."""
    table = _trapped_table(
        NEAR_RESONANCE_TEMPERATURE, NEAR_RESONANCE_DETUNING, n_velocity
    )
    medium = nonlocal_medium(
        TRAPPED_PIXELS,
        table.table,
        default_transport(table.table),
        trapping=table,
        photon_nodes=photon_nodes,
    )
    beam = gaussian(TRAPPED_PIXELS.r, TRAPPED_POWER, WAIST)
    return chi_map(medium, beam, method=method)[1]


def test_trapping_closes_near_resonance():
    """A thick vapour near resonance, where trapping light dominates the rates, closes from a cold start."""
    state = _near_resonance_slab(
        NEAR_RESONANCE_VELOCITIES, NEAR_RESONANCE_PHOTON_NODES, CLOSURE_METHOD
    )
    assert state.trapping is not None
    assert state.trapping.residual <= TRAPPING_CLOSURE_SHARE * SOLVE_TOLERANCE
    assert state.trapping.evaluations <= NEAR_RESONANCE_EVALUATIONS


@needs_cuda
def test_cuda_trapped_plane_matches_native(trapped):
    """A cold trapped slab, closes to the native chi with method "cuda". Catches a wrong chi or a NaN, not a slow start (tests/test_slab_cuda.py test_own_state_costs_one_call_per_class counts the calls)."""
    medium, intensity = _trapped_plane(trapped, PLANE_PIXELS)
    reference, _ = chi_map(medium, intensity, method="native")
    chi, _ = chi_map(medium, intensity, method="cuda")
    assert chi_error(chi, reference, medium.chi_zero) < CHI_SLACK * SOLVE_TOLERANCE


class _OutOfTableClosure:
    """Residual OUT_OF_TABLE_SLOPE x unknowns, raising ValueError above rate_max."""

    def __init__(self, rate_max):
        self.photon = SimpleNamespace(trapped=SimpleNamespace(rate_max=rate_max))
        self.evaluations = 0
        self.goal = SOLVE_TOLERANCE

    def residual(self, unknowns):
        self.evaluations += 1
        if np.all(
            np.exp(np.asarray(unknowns, dtype=float)) <= self.photon.trapped.rate_max
        ):
            return OUT_OF_TABLE_SLOPE * np.asarray(unknowns, dtype=float)
        raise ValueError("rate above rate_max")


def test_closure_converged_by_its_last_step_returns(monkeypatch):
    """A closure that meets its tolerance on the last allowed step is converged, not failed."""
    monkeypatch.setattr(closures_module, "TRAPPING_CLOSURE_ITERATIONS", 1)
    closure = _OutOfTableClosure(math.e**2)
    jacobian = np.array([[OUT_OF_TABLE_SLOPE]])
    unknowns, _ = _closed_unknowns(
        closure,
        np.array([1.0]),
        closure.residual(np.array([1.0])),
        closures_module._Secant(jacobian, np.empty((0, 1))),
    )
    np.testing.assert_array_equal(unknowns, [0.0])


def test_descended_shrinks_through_an_out_of_table_step():
    """A step above rate_max shrinks, as one to a nan Phi does; rate_max = e, so ln 1 is the edge."""
    closure = _OutOfTableClosure(math.e)
    found = _descended(closure, np.array([0.0]), np.array([1.0]), np.array([2.0]))
    assert found[1] is not None
    np.testing.assert_array_equal(found[0], [1.0])
    np.testing.assert_array_equal(found[1], [0.1])


def test_descended_caps_the_step():
    """No step moves ln R by more than TRAPPING_STEP_MAX."""
    closure = _OutOfTableClosure(math.exp(10.0))
    found = _descended(closure, np.array([0.0]), np.array([1.0]), np.array([8.0]))
    assert found[1] is not None
    np.testing.assert_array_equal(found[0], [TRAPPING_STEP_MAX])


def test_descended_gives_up_above_rate_max():
    """Every shrinking of a step stays above rate_max: no step, and no slab solve there."""
    closure = _OutOfTableClosure(math.exp(0.05))
    found = _descended(closure, np.array([0.0]), np.array([1.0]), np.array([3.0]))
    assert found[1] is None
    assert closure.evaluations == 0


def test_updated_jacobian_is_the_linear_map_after_n_steps():
    """Residual A x: n independent secant conditions fix the Jacobian at A; plain Broyden updates miss it."""
    rng = np.random.default_rng(SECANT_SEED)
    linear = rng.random((SECANT_SIZE, SECANT_SIZE))
    identity = np.eye(SECANT_SIZE)
    steps = identity + SECANT_STEP_SPREAD * rng.random((SECANT_SIZE, SECANT_SIZE))
    secant = closures_module._Secant(identity, np.empty((0, SECANT_SIZE)))
    for step in steps:
        secant = closures_module._updated(secant, step, linear @ step)
    np.testing.assert_allclose(secant.jacobian, linear, rtol=0, atol=SECANT_MAP_ATOL)


def test_updated_keeps_the_newest_steps():
    """TRAPPING_STEPS_KEPT steps stay, the newest last; a repeated step still gives its change."""
    rng = np.random.default_rng(SECANT_SEED)
    steps = rng.random((closures_module.TRAPPING_STEPS_KEPT + 1, SECANT_KEPT_SIZE))
    secant = closures_module._Secant(
        np.eye(SECANT_KEPT_SIZE), np.empty((0, SECANT_KEPT_SIZE))
    )
    for step in steps:
        secant = closures_module._updated(secant, step, rng.random(SECANT_KEPT_SIZE))
    np.testing.assert_array_equal(secant.steps, steps[1:])
    change = rng.random(SECANT_KEPT_SIZE)
    repeated = closures_module._updated(secant, secant.steps[-1], change)
    np.testing.assert_allclose(
        repeated.jacobian @ secant.steps[-1], change, rtol=SECANT_REPEAT_RTOL
    )


class _LinearClosure:
    """Residual LINEAR_MAP (x - root), no smaller in max norm than floor, the slab solve's error."""

    def __init__(self, root, rate_max, floor):
        self.root = np.asarray(root, dtype=float)
        self.floor = floor
        self.photon = SimpleNamespace(trapped=SimpleNamespace(rate_max=rate_max))
        self.goal = SOLVE_TOLERANCE
        self.evaluations = 0
        self.tightenings = 0

    def residual(self, unknowns):
        self.evaluations += 1
        residual = np.array(LINEAR_MAP) @ (unknowns - self.root)
        if np.max(np.abs(residual)) < self.floor:
            return np.full(residual.shape, self.floor)
        else:
            return residual

    def tighten(self, worst):
        self.tightenings += 1
        self.floor *= closures_module.TRAPPING_SHARE_STEP


def _closed_linear(monkeypatch, closure, start, jacobian):
    """_closed_unknowns of a _LinearClosure from the start and the Jacobian (None: built); the ln R and the Jacobians built."""
    build = mock.Mock(return_value=np.array(LINEAR_MAP))
    monkeypatch.setattr(closures_module, "_local_jacobian", build)
    secant = (
        None
        if jacobian is None
        else closures_module._Secant(jacobian, np.empty((0, start.size)))
    )
    unknowns, _ = _closed_unknowns(closure, start, closure.residual(start), secant)
    return unknowns, build.call_count


def test_closure_rebuilds_a_wrong_jacobian(monkeypatch):
    """A given Jacobian of the wrong sign finds no step: one rebuild, then the root."""
    closure = _LinearClosure(LINEAR_ROOT, LINEAR_RATE_MAX, 0.0)
    start = closure.root + LINEAR_OFFSET
    unknowns, builds = _closed_linear(
        monkeypatch, closure, start, -np.array(LINEAR_MAP)
    )
    np.testing.assert_allclose(unknowns, LINEAR_ROOT, rtol=0, atol=SOLVE_TOLERANCE)
    assert builds == 1


def test_closure_rebuilds_after_a_slow_step_far_from_the_root(monkeypatch):
    """A too steep Jacobian's first step is slow above TRAPPING_CURVED_RESIDUAL: one rebuild, then the root."""
    closure = _LinearClosure(LINEAR_ROOT, LINEAR_RATE_MAX, 0.0)
    start = closure.root + LINEAR_OFFSET
    unknowns, builds = _closed_linear(
        monkeypatch, closure, start, LINEAR_STEEP * np.array(LINEAR_MAP)
    )
    np.testing.assert_allclose(unknowns, LINEAR_ROOT, rtol=0, atol=SOLVE_TOLERANCE)
    assert builds == 1


def test_check_ceiling_ignores_a_nan_step():
    """A nan step says nothing about rate_max; rates above it raise, naming it."""
    closures_module._check_ceiling(LINEAR_RATE_MAX, np.full(2, np.nan), 1.0)
    above = np.full(2, math.log(LINEAR_RATE_MAX) + LINEAR_CEILING_EXCESS)
    with pytest.raises(RuntimeError, match="rate_max"):
        closures_module._check_ceiling(LINEAR_RATE_MAX, above, 1.0)


def test_below_rate_max_scales_all_rates_together():
    """A start above rate_max: its largest rate goes to TRAPPING_BACKTRACK of rate_max, the ratios stay; one below is kept."""
    start = np.array(LINEAR_ROOT)
    np.testing.assert_array_equal(
        closures_module._below_rate_max(LINEAR_RATE_MAX, start), start
    )
    above = start + math.log(LINEAR_RATE_MAX)
    top = math.log(closures_module.TRAPPING_BACKTRACK * LINEAR_RATE_MAX)
    np.testing.assert_allclose(
        closures_module._below_rate_max(LINEAR_RATE_MAX, above),
        start - np.max(start) + top,
        rtol=1e-12,
    )


def test_closure_tightens_at_the_slab_error_without_a_rebuild(monkeypatch):
    """A residual stuck at the slab solve's error tightens once and keeps its Jacobian."""
    closure = _LinearClosure(LINEAR_ROOT, LINEAR_RATE_MAX, LINEAR_FLOOR)
    start = closure.root + LINEAR_OFFSET
    unknowns, builds = _closed_linear(monkeypatch, closure, start, np.array(LINEAR_MAP))
    np.testing.assert_allclose(unknowns, LINEAR_ROOT, rtol=0, atol=SOLVE_TOLERANCE)
    assert closure.tightenings == 1
    assert builds == 0


def test_closure_reports_rates_above_rate_max_without_tightening(monkeypatch):
    """A root above ln rate_max: RuntimeError naming rate_max, the slab solves left as they are."""
    edge = math.log(LINEAR_RATE_MAX)
    closure = _LinearClosure(
        np.full(2, edge + LINEAR_CEILING_EXCESS), LINEAR_RATE_MAX, 0.0
    )
    start = np.full(2, edge - LINEAR_CEILING_DEPTH)
    with pytest.raises(RuntimeError, match="rate_max"):
        _closed_linear(monkeypatch, closure, start, None)
    assert closure.tightenings == 0


def _cold_closed(trapped):
    """The test beam's cold slab on the radial grid: medium, intensity and state."""
    medium, intensity = _trapped_radial(trapped)
    _, state = chi_map(medium, intensity, method=CLOSURE_METHOD)
    return medium, intensity, state


def test_warm_start_out_of_the_table_closes_to_the_cold_rates(trapped):
    """Closed rates far above rate_max are dropped: the slab starts cold and closes to the cold rates."""
    medium, intensity, state = _cold_closed(trapped)
    cold = state.trapping
    assert cold is not None
    far = state._replace(trapping=cold._replace(rates=cold.rates * FAR_RATE_FACTOR))
    _, warm = chi_map(medium, intensity, far, method=CLOSURE_METHOD)
    assert warm.trapping is not None
    np.testing.assert_allclose(
        np.log(warm.trapping.rates),
        np.log(cold.rates),
        rtol=0,
        atol=WARM_CLOSURE_ATOL,
    )
    assert not np.any(warm.trapping.drift)


class _NanFirst:
    """_photon_rates whose first call returns nan rates with the true bleach."""

    def __init__(self, photon_rates):
        self.photon_rates = photon_rates
        self.calls = 0

    def __call__(self, *arguments, **keywords):
        rates, bleach = self.photon_rates(*arguments, **keywords)
        self.calls += 1
        return np.full_like(rates, np.nan) if self.calls == 1 else rates, bleach


def test_warm_start_with_a_nan_phi_starts_cold(trapped, monkeypatch):
    """A warm start whose Phi is nan falls back to the cold start."""
    medium, intensity, state = _cold_closed(trapped)
    cold = state.trapping
    assert cold is not None
    monkeypatch.setattr(
        closures_module, "_photon_rates", _NanFirst(closures_module._photon_rates)
    )
    _, warm = chi_map(medium, intensity, state, method=CLOSURE_METHOD)
    assert warm.trapping is not None
    np.testing.assert_allclose(
        np.log(warm.trapping.rates),
        np.log(cold.rates),
        rtol=0,
        atol=WARM_CLOSURE_ATOL,
    )


def test_warm_start_far_from_the_solution_starts_cold(trapped):
    """A state reused at FAR_POWER_RATIO of its power costs one evaluation over a cold start, with no drift."""
    medium, intensity, state = _cold_closed(trapped)
    far = intensity * FAR_POWER_RATIO
    _, cold = chi_map(medium, far, method=CLOSURE_METHOD)
    _, warm = chi_map(medium, far, state, method=CLOSURE_METHOD)
    assert cold.trapping is not None and warm.trapping is not None
    np.testing.assert_allclose(
        np.log(warm.trapping.rates),
        np.log(cold.trapping.rates),
        rtol=0,
        atol=WARM_CLOSURE_ATOL,
    )
    assert warm.trapping.evaluations <= cold.trapping.evaluations + 1
    assert not np.any(warm.trapping.drift)


@pytest.mark.parametrize("radial", [False, True], ids=["plane", "radial"])
@pytest.mark.parametrize("method", [m for m in FAR_START_METHODS if m != "jax"])
def test_set_tables_solves_as_a_fresh_slab(trapped, method, radial):
    """The solve reads no node but those slab_set_tables replaced, and solves as a fresh slab.

    Every node of the live slab's S is NaN before the second solve, and its readouts and
    trace are NaN at the nodes outside _used_nodes; the fresh medium solves the same tables
    unpoisoned. The second solve is at another power, so its nodes are others than the
    first's.
    """
    medium, intensity = (
        _trapped_radial(trapped) if radial else _trapped_plane(trapped, PLANE_PIXELS)
    )
    photon = medium.trapping
    assert photon is not None
    intensities = (intensity, intensity * SET_TABLES_POWER_RATIO)
    first, second = (
        trapped_slice(
            trapped,
            np.full((photon.thermal.size, photon.nodes.size), rate),
            _used_nodes(medium.table.intensities, photon, power),
        )
        for rate, power in zip(SET_TABLES_RATES, intensities, strict=True)
    )
    assert np.setdiff1d(second.nodes, first.nodes).size > 0
    pixels = (photon.pixels, photon.nodes)
    _trapped_library_solve(
        medium, pixels, intensities[0], first, None, SOLVE_TOLERANCE, method
    )
    created = medium.slabs[("trapped", method)]
    n_nodes = medium.table.intensities.size * photon.nodes.size
    generator = medium.table.generator
    SLAB_LIBRARIES[method].slab_set_tables(
        created,
        np.full((n_nodes, *generator.shape[1:]), np.nan),
        np.arange(n_nodes),
    )
    unread = np.ones(n_nodes, dtype=bool)
    unread[second.nodes] = False
    readouts, trace = second.readouts.copy(), second.trace.copy()
    readouts.reshape(len(readouts), n_nodes, -1)[:, unread] = np.nan
    trace.reshape(n_nodes, -1)[unread] = np.nan
    readings, state = _trapped_library_solve(
        medium,
        pixels,
        intensities[1],
        second._replace(readouts=readouts, trace=trace),
        None,
        SOLVE_TOLERANCE,
        method,
    )
    assert medium.slabs[("trapped", method)] == created
    fresh, _ = (
        _trapped_radial(trapped) if radial else _trapped_plane(trapped, PLANE_PIXELS)
    )
    fresh_readings, fresh_state = _trapped_library_solve(
        fresh, pixels, intensities[1], second, None, SOLVE_TOLERANCE, method
    )
    assert np.all(np.isfinite(readings))
    np.testing.assert_array_equal(readings, fresh_readings)
    np.testing.assert_array_equal(state.deviation, fresh_state.deviation)


@pytest.mark.parametrize("method", [m for m in FAR_START_METHODS if m != "jax"])
def test_set_tables_refuses_nodes_outside_the_table(trapped, method):
    """Nodes off the table or a wrong block count are refused; the slab solves as before."""
    medium, intensity = _trapped_plane(trapped, PLANE_PIXELS)
    photon = medium.trapping
    assert photon is not None
    tables = trapped_slice(
        trapped,
        np.full((photon.thermal.size, photon.nodes.size), SET_TABLES_RATES[0]),
        _used_nodes(medium.table.intensities, photon, intensity),
    )
    arguments = ((photon.pixels, photon.nodes), intensity, tables, None)
    readings, state = _trapped_library_solve(
        medium, *arguments, SOLVE_TOLERANCE, method
    )
    created = medium.slabs[("trapped", method)]
    n_nodes = medium.table.intensities.size * photon.nodes.size
    block = np.zeros((1, *medium.table.generator.shape[1:]))
    library = SLAB_LIBRARIES[method]
    for node in (n_nodes, -1):
        with pytest.raises(RuntimeError, match="AK_E_SHAPE"):
            library.slab_set_tables(created, block, np.array([node]))
    with pytest.raises(ValueError):
        library.slab_set_tables(created, np.repeat(block, 2, axis=0), np.array([0]))
    library.slab_set_tables(created, block[:0], np.array([], dtype=np.int64))
    again, again_state = _trapped_library_solve(
        medium, *arguments, SOLVE_TOLERANCE, method
    )
    np.testing.assert_array_equal(again, readings)
    np.testing.assert_array_equal(again_state.deviation, state.deviation)


@pytest.mark.parametrize("method", [m for m in FAR_START_METHODS if m != "jax"])
def test_set_tables_before_the_first_solve(trapped, method):
    """Nodes replaced before a slab's first solve, which forms its drives from them."""
    medium, intensity = _trapped_plane(trapped, PLANE_PIXELS)
    photon = medium.trapping
    assert photon is not None
    nodes = _used_nodes(medium.table.intensities, photon, intensity)
    first, second = (
        trapped_slice(
            trapped, np.full((photon.thermal.size, photon.nodes.size), rate), nodes
        )
        for rate in SET_TABLES_RATES
    )
    created = _trapped_slab(medium, photon.nodes, first, method)
    SLAB_LIBRARIES[method].slab_set_tables(created, second.generator, second.nodes)
    arguments = ((photon.pixels, photon.nodes), intensity)
    # no node left to replace: the solve reads those replaced above
    kept = second._replace(generator=second.generator[:0], nodes=second.nodes[:0])
    readings, state = _trapped_library_solve(
        medium, *arguments, kept, None, SOLVE_TOLERANCE, method
    )
    fresh, _ = _trapped_plane(trapped, PLANE_PIXELS)
    fresh_readings, fresh_state = _trapped_library_solve(
        fresh, *arguments, second, None, SOLVE_TOLERANCE, method
    )
    np.testing.assert_array_equal(readings, fresh_readings)
    np.testing.assert_array_equal(state.deviation, fresh_state.deviation)


@pytest.mark.parametrize("radial", [False, True], ids=["plane", "radial"])
def test_used_nodes_are_the_corners_of_each_pixel(trapped, radial):
    """_used_nodes: the four nodes interpolation_weights reads at each pixel, and the [:2, :2] corner."""
    medium, _ = (
        _trapped_radial(trapped) if radial else _trapped_plane(trapped, PLANE_PIXELS)
    )
    photon = medium.trapping
    assert photon is not None
    intensities = medium.table.intensities
    intensity = np.random.default_rng(0).uniform(
        0.0, intensities[-1], photon.pixels.shape
    )
    intensity.flat[:3] = 0.0, intensities[2], 2 * intensities[-1]
    i = np.asarray(interpolation_weights(intensities, intensity)[0])
    k = np.asarray(interpolation_weights(photon.nodes, photon.pixels)[0])
    expected = np.zeros((intensities.size, photon.nodes.size), dtype=bool)
    for di in (0, 1):
        for dk in (0, 1):
            expected[i + di, k + dk] = True
    expected[:2, :2] = True
    nodes = _used_nodes(intensities, photon, intensity)
    np.testing.assert_array_equal(
        np.stack([nodes.intensity, nodes.radius]), np.stack(np.nonzero(expected))
    )


@pytest.mark.parametrize("method", FAR_START_METHODS)
@pytest.mark.parametrize("node", LOCAL_NODES)
def test_uniform_local_trapping_is_tier_one(trapped, node, method):
    """No transport, uniform beam, one photon annulus: the closed rates are tier 1's fixed point.

    The one-annulus operator makes the trapping local, R_F a_F = (1 - g_F) Gamma e_F with g_F
    its escape factor at the closed bleach and e_F the emission with the Rayleigh share p;
    trapping_fixed_point solves the same balance at f_F = 1 - g_F, with its own default p.
    """
    intensity = float(trapped.table.intensities[node])
    transport = Transport(0.0, 1e5, CELL_RADIUS)
    medium = nonlocal_medium(
        TRAPPED_PIXELS, trapped.table, transport, trapping=trapped, photon_nodes=1
    )
    _, state = chi_map(medium, np.full(TRAPPED_PIXELS.r.size, intensity), method=method)
    photon, closure = medium.trapping, state.trapping
    assert photon is not None and closure is not None
    escape = [
        trapping.escape_factor(
            trapping.cylinder_operator(photon.radius, CELL_RADIUS, k, e, b)
        )
        for k, e, b in zip(
            photon.absorption, photon.emission, closure.bleach, strict=True
        )
    ]
    basis = production_basis()
    rates = collision_rates(basis, "D2", TEMPERATURE, WAIST_FOR_RATES)._replace(
        transit=jnp.asarray(trapped.table.local_rate)
    )
    fixed = trapping_fixed_point(
        intensity,
        factor=jnp.asarray(1 - np.array(escape)),
        basis=basis,
        sup=build_superoperators(basis),
        line="D2",
        delta=core_detuning(basis, DETUNING),
        rates=rates,
        mesh=tuple(jnp.asarray(a) for a in doppler_mesh(TRAPPED_VELOCITIES)),
    )
    np.testing.assert_allclose(
        closure.rates[:, 0], np.asarray(fixed.rate), rtol=LOCAL_RTOL
    )


def _scaled_loss(trapped: TrappedTable, scale: float | None) -> ExcitationLoss | None:
    """The excitation_loss of the trapped table's vapour with fine_structure and pooling times scale; None for None."""
    if scale is None:
        return None
    base = excitation_loss(
        TEMPERATURE, ISOTOPES[trapped.table.isotope], number_density(TEMPERATURE)
    )
    return base._replace(
        fine_structure=scale * base.fine_structure, pooling=scale * base.pooling
    )


@pytest.mark.parametrize("scale", (None, LOCAL_LOSS_SCALE))
def test_local_trapping_scales_only_the_laser_emission(trapped, scale):
    """One annulus, p < 1: R_F a_F = (1 - g_F) Gamma e_F with e = p d + (1 - p) T^T (R a / Gamma).

    d is the slab's emission and a its uptake on the closed state, T the transfer, g_F the
    escape factor at the closed bleach. Only the laser emission d - T^T (R a / Gamma) takes the
    share p; the trapping-excited emission T^T (R a / Gamma) stays whole. This is
    the tier-1 balance of test_uniform_local_trapping_is_tier_one. With an excitation loss, e
    takes the survival w = 1 / (1 + lambda(n) / (Gamma + Gamma_loc)) at the slab's excited
    fraction n = sum_F d_F (lambda itself is checked in tests/test_rates.py: at this intensity
    n is small and the fine-structure term carries it).
    """
    intensity = float(trapped.table.intensities[LOCAL_NODES[0]])
    transport = Transport(0.0, 1e5, CELL_RADIUS)
    loss = _scaled_loss(trapped, scale)
    medium = nonlocal_medium(
        TRAPPED_PIXELS,
        trapped.table,
        transport,
        trapping=trapped,
        photon_nodes=1,
        excitation_loss=loss,
    )
    uniform = np.full(TRAPPED_PIXELS.r.size, intensity)
    _, state = chi_map(medium, uniform, method="jax")
    photon, closure = medium.trapping, state.trapping
    assert photon is not None and closure is not None
    rates = closure.rates
    evaluation = closures_module._Closure(
        medium, photon, uniform, None, SOLVE_TOLERANCE, "jax"
    ).evaluate(np.log(rates).ravel())
    _, decay, uptake, _ = evaluation.sources
    share = photon.redistributed
    emission = (
        share * decay
        + (1 - share) * photon.transfer.T @ (rates * uptake) / trapped.decay_rate
    )
    if loss is None:
        survival = 1.0
    else:
        survival = 1 / (
            1
            + excitation_loss_rate(loss, decay.sum(axis=0))
            / (trapped.decay_rate + trapped.table.local_rate)
        )
    escape = np.array(
        [
            trapping.escape_factor(
                trapping.cylinder_operator(photon.radius, CELL_RADIUS, k, e, b)
            )
            for k, e, b in zip(
                photon.absorption, photon.emission, closure.bleach, strict=True
            )
        ]
    )
    np.testing.assert_allclose(
        rates * uptake,
        (1 - escape)[:, None] * trapped.decay_rate * survival * emission,
        rtol=LOCAL_RTOL,
    )


def test_survival_is_the_emitting_share(trapped):
    """Ground-state vapour (n = 0), lambda = k_fs: w = (Gamma + Gamma_loc) / (Gamma + Gamma_loc + k_fs); None without a loss."""
    assert trapped.table.local_rate > 0
    photon = _photon_side(trapped, 1, TRAPPED_PIXELS, CELL_RADIUS)
    decay = np.zeros((photon.thermal.size, 1))
    assert _survival(photon, decay) is None
    loss = _scaled_loss(trapped, LOCAL_LOSS_SCALE)
    assert loss is not None
    emitting = trapped.decay_rate + trapped.table.local_rate
    np.testing.assert_allclose(
        _survival(photon._replace(loss=loss), decay),
        emitting / (emitting + loss.fine_structure),
        rtol=SURVIVAL_RTOL,
    )


def test_thin_vapour_trapping_is_first_flight(trapped):
    """At k0 R << 1 each photon is absorbed at most once: R_F = p Gamma M_F d_F / p_th,F, d the emission."""
    basis = build_basis("Rb87", ("D2",), "hyperfine")
    spectra = trapping.component_spectra(
        basis,
        build_superoperators(basis),
        "D2",
        collision_rates(basis, "D2", TEMPERATURE, WAIST_FOR_RATES),
    )
    thin = [
        spectrum._replace(absorption=THIN_SCALE * spectrum.absorption)
        for spectrum in spectra
    ]
    transport = default_transport(trapped.table)
    medium = dataclasses.replace(
        nonlocal_medium(TRAPPED_PIXELS, trapped.table, transport),
        trapping=_photon_side(
            trapped, THIN_PHOTON_NODES, TRAPPED_PIXELS, CELL_RADIUS, thin
        ),
    )
    intensity = np.asarray(gaussian(TRAPPED_PIXELS.r, TRAPPED_POWER, WAIST))
    _, state = chi_map(medium, intensity, method="jax")
    photon, closure = medium.trapping, state.trapping
    assert photon is not None and closure is not None
    rates = closure.rates
    evaluation = closures_module._Closure(
        medium, photon, intensity, None, SOLVE_TOLERANCE, "jax"
    ).evaluate(np.log(rates).ravel())
    emission = evaluation.sources[1]
    first = np.array(
        [
            trapping.reabsorbed(
                trapping.cylinder_operator(photon.radius, CELL_RADIUS, k, e), d
            )
            for k, e, d in zip(
                photon.absorption, photon.emission, emission, strict=True
            )
        ]
    )
    assert photon.redistributed == pytest.approx(REDISTRIBUTED, rel=1e-3)
    np.testing.assert_allclose(
        rates,
        photon.redistributed * trapped.decay_rate * first / photon.thermal[:, None],
        rtol=THIN_RTOL,
    )


def test_photon_radii_are_graded_toward_the_axis():
    """r_1 = R sinh(a / 2K) / sinh(a); r_k strictly increasing in (0, R), spaced below R / 2K on the axis."""
    count = TRAPPING_PHOTON_NODES
    radius = _photon_radii(count, CELL_RADIUS)
    stretch = TRAPPING_NODE_STRETCH
    assert radius[0] == pytest.approx(
        CELL_RADIUS * math.sinh(stretch / (2 * count)) / math.sinh(stretch),
        rel=NODE_RTOL,
    )
    assert radius[0] > 0 and radius[-1] < CELL_RADIUS
    assert np.all(np.diff(radius) > 0)
    assert radius[1] - radius[0] < GRADED_AXIS_SPACING * CELL_RADIUS / count


def _chord_flight(y, absorption, emission):
    """S of the full chord at impact parameter y of the cell."""
    chord = 2 * math.sqrt(max(CELL_RADIUS**2 - y**2, 0.0))
    return float(trapping.flight_integral(np.array([chord]), absorption, emission)[0])


def test_uniform_source_escape_on_the_photon_nodes(trapped):
    """Escape of a uniform source on the photon annuli = (1 / (pi R^2)) int_{-R}^{R} S(2 sqrt(R^2 - y^2)) dy."""
    photon = _photon_side(trapped, TRAPPING_PHOTON_NODES, TRAPPED_PIXELS, CELL_RADIUS)
    for absorption, emission, chords in zip(
        photon.absorption, photon.emission, photon.chords, strict=True
    ):
        operator = trapping.cylinder_operator(
            photon.radius, CELL_RADIUS, absorption, emission, table=chords
        )
        got = operator.area @ operator.escape / operator.area.sum()
        want = integrate.quad(
            _chord_flight,
            -CELL_RADIUS,
            CELL_RADIUS,
            args=(absorption, emission),
            epsabs=0,
            epsrel=PHOTON_ESCAPE_QUAD_RTOL,
            limit=PHOTON_ESCAPE_QUAD_LIMIT,
        )[0] / (math.pi * CELL_RADIUS**2)
        assert got == pytest.approx(want, rel=PHOTON_ESCAPE_RTOL)


def _axis_reabsorption(photon, radius) -> np.ndarray:
    """Log of (M n)(r_1) per component: n = s + M n of the source s = exp(-2 r^2 / WAIST^2) on radius."""
    source = np.exp(-2 * radius**2 / WAIST**2)
    values = []
    for absorption, emission, chords in zip(
        photon.absorption, photon.emission, photon.chords, strict=True
    ):
        operator = trapping.cylinder_operator(
            radius, CELL_RADIUS, absorption, emission, table=chords
        )
        excitation = trapping.holstein_solve(operator, source)
        values.append(math.log(trapping.reabsorbed(operator, excitation)[0]))
    return np.array(values)


def test_photon_nodes_resolve_the_beam(trapped):
    """The axis reabsorption of a beam-shaped source moves by < PHOTON_NODES_ATOL from K to 2K photon nodes.

    The flat annuli of cylinder_operator err to first order in their width where the source
    varies: the graded nodes are fine where the beam is (waist WAIST over R = CELL_RADIUS).
    """
    count = TRAPPING_PHOTON_NODES
    photon = _photon_side(trapped, count, TRAPPED_PIXELS, CELL_RADIUS)
    fine = _photon_radii(2 * count, CELL_RADIUS)
    np.testing.assert_allclose(
        _axis_reabsorption(photon, photon.radius),
        _axis_reabsorption(photon, fine),
        rtol=0,
        atol=PHOTON_NODES_ATOL,
    )


def test_photon_side_takes_the_rates_of_its_table(trapped):
    """Absorbers at the natural abundance eta of the Rb atoms: k_F(nu) = eta times the pure cell's (the widths do not move)."""
    fraction = ISOTOPES[trapped.table.isotope].abundance
    natural = collision_rates(
        production_basis(),
        "D2",
        TEMPERATURE,
        WAIST_FOR_RATES,
        isotope_fraction=fraction,
    )
    natural = natural._replace(
        trapping=trapped.collision.trapping, transit=trapped.collision.transit
    )
    pure = _photon_side(trapped, THIN_PHOTON_NODES, TRAPPED_PIXELS, CELL_RADIUS)
    diluted = _photon_side(
        dataclasses.replace(trapped, collision=natural),
        THIN_PHOTON_NODES,
        TRAPPED_PIXELS,
        CELL_RADIUS,
    )
    for got, want in zip(diluted.absorption, pure.absorption, strict=True):
        np.testing.assert_allclose(got, fraction * want, rtol=ABUNDANCE_RTOL)


def test_restart_keeps_the_trapping_closure_and_drops_its_drift():
    rates = np.ones((2, 3))
    closure = TrappingClosure(
        rates,
        rates,
        0.0,
        1,
        0.0,
        0.0,
        np.eye(6),
        np.empty((0, 6)),
        np.full((2, 3), DRIFT),
    )
    ring = SlabState(np.ones(2), 0.0, history=(np.ones(2),), intensity_sums=(1.0, 1.0))
    closure = closure._replace(slab=ring)
    restarted = SlabState(np.ones(2), 0.0, trapping=closure).restart().trapping
    assert restarted is not None and restarted.slab is not None
    for got, want in zip(restarted[:-2], closure[:-2], strict=True):
        np.testing.assert_array_equal(got, want)
    assert not np.any(restarted.drift)
    assert restarted.slab.history == ()  # a plane's radial slab restarts with it


def test_closed_start_is_cold_on_other_photon_nodes():
    rates = np.ones((2, 3))
    closure = TrappingClosure(
        rates, rates, 0.0, 1, 0.0, 0.0, np.eye(6), np.empty((0, 6)), rates
    )
    state = SlabState(np.ones(2), 0.0, trapping=closure)
    assert _closed_start(state, (2, 4)) is None
    assert _closed_start(state, (2, 3)) is closure


@pytest.mark.parametrize("method", FAR_START_METHODS)
@pytest.mark.parametrize("scale", (None, CLOSURE_LOSS_SCALE))
def test_warm_trapped_march_closes_in_fewer_evaluations(trapped, method, scale):
    """Each slab started from the last one's rates, Jacobian and drift closes as a cold start does.

    A dark slab after them has no trapping, as a cold dark slab. The same with the excitation loss.
    """
    medium = nonlocal_medium(
        TRAPPED_PIXELS,
        trapped.table,
        default_transport(trapped.table),
        trapping=trapped,
        photon_nodes=MARCH_PHOTON_NODES,
        excitation_loss=_scaled_loss(trapped, scale),
    )
    state, closures = None, []
    tolerance = SOLVE_TOLERANCE / TRAPPING_CLOSURE_SHARE  # closes at SOLVE_TOLERANCE
    for slab in range(WARM_MARCH_SLABS):
        intensity = gaussian(
            TRAPPED_PIXELS.r, TRAPPED_POWER * MARCH_POWER_RATIO**slab, WAIST
        )
        _, state = chi_map(medium, intensity, state, method=method, tolerance=tolerance)
        closures.append(state.trapping)
    _, cold = chi_map(medium, intensity, method=method, tolerance=tolerance)
    _, dark = chi_map(
        medium,
        np.zeros(TRAPPED_PIXELS.r.size),
        state,
        method=method,
        tolerance=tolerance,
    )
    assert cold.trapping is not None and dark.trapping is not None
    assert all(c is not None and c.residual <= SOLVE_TOLERANCE for c in closures)
    first, *warm = [c.evaluations for c in closures if c is not None]
    assert max(warm) < first
    assert warm[-1] <= WARM_MARCH_EVALUATIONS
    last = closures[-1]
    assert last is not None and np.all(last.drift != 0)
    assert len(last.steps) > last.evaluations  # the earlier slabs' steps are kept
    np.testing.assert_allclose(
        np.log(last.rates), np.log(cold.trapping.rates), rtol=0, atol=WARM_CLOSURE_ATOL
    )
    assert not np.any(dark.trapping.rates)
