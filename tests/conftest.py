"""Bases shared by the superoperator tests, and the slab tests' operator residual and medium.

Hand-built two-level, uncoupled, open-Lambda and two-pair bases; operator_residuals, the residual
the slab tests check the libraries' reported residual against; synthetic_case, the synthetic slab
medium of the CPU, CUDA and Metal slab tests, with class_reference, their A M y of one class; destroy,
the library's ak_plan_destroy, which only the tests call.
"""

import dataclasses
import functools
import math
import os
import pathlib
import shutil
import subprocess
from math import pi

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import (
    cuda,
    disk_cache,
    metal,
    native,
    nonlocal_chi,
    slab as slab_module,
)
from alkalichi.ballistic import _rfft_convolve, plane_grid, radial_grid
from alkalichi.basis import Basis, Level, build_basis
from alkalichi.constants import (
    HBAR,
    ISOTOPES,
    VACUUM_PERMITTIVITY,
    VELOCITY_CHANGING_CROSS_SECTION,
)
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.nonlocal_chi import (
    CELL_RADIUS,
    SOLVE_TOLERANCE,
    chi_map,
    chi_maps,
    default_transport,
    nonlocal_medium,
    two_beam_medium,
)
from alkalichi.pumping import (
    TWO_BEAM_LINES,
    build_pumping_table,
    build_two_beam_table,
    interpolate_rows,
    interpolation_weights,
)
from alkalichi.slab import (
    KRYLOV_DIMENSION,
    MAX_RESTARTS,
    SLAB_LIBRARIES,
    _drive_norms,
    _move_grid_last,
    _operator,
    _pixel_inverse,
    _preconditioned,
    _slab,
    _slab_data,
)
from alkalichi.susceptibility import (
    collision_rates,
    core_detuning,
    linear_susceptibility,
    susceptibility,
)
from alkalichi.table import production_basis
from jax import tree_util

os.environ[disk_cache.CACHE_ENV] = (
    ""  # the suite neither reads nor writes the user's table cache; the cache tests point it at tmp_path
)

TEST_CPU_DEVICES = (
    4  # CPU devices, so build_chi_table splits its intensities in the tests
)
jax.config.update("jax_num_cpu_devices", TEST_CPU_DEVICES)

COMPILER = os.environ.get("CXX") or shutil.which(
    "c++"
)  # builds the tests/native drivers
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
D2_DECAY_RATE = 2 * pi * 6.0666e6  # rad/s; Steck Rb87 Table 3
D2_REDUCED_DIPOLE = 3.58424e-29  # C m; Steck Rb87 Table 3
D2_WAVELENGTH = 780.241209686e-9  # m; Steck Rb87 Table 3
OWNER_TEMPERATURE = 423.15  # K; owner regime, 150 C
OWNER_WAIST = 2.23e-3  # m; owner beam waist
OWNER_DETUNING = -2e9  # Hz from F=2 -> F'=3
BASELINE_ENV = "ALKALICHI_CPU_BASELINE"  # BASELINE_ON: baseline kernels on an AVX2 CPU, the library's own LU on macOS (native/cpu/isa.h)
BASELINE_ON = "1"  # BASELINE_ON in native/cpu/isa.h; any other value keeps AVX2
OWNER_POWER = 5.0  # W; owner working point
SKUPIN_CROSS_SECTION = 2.5e-17  # m^2; total Rb-Rb cross section of Skupin et al., PRL 98, 263902 (2007), p. 2 (https://arxiv.org/pdf/physics/0612200v1#page=2), the default sigma_vc from 2026-12-04 to 2026-12-16: tests calibrated there pin it
OWNER_WINDOW_WIDTH = (
    12e-3  # m; plane window of the slab tests, box 150^2 at 64, 300^2 at 128
)
CHI_SLACK = 10.0  # max |d chi| / max |chi - chi_zero| over the tolerance of the slab tests; measured 0.51 radial, 0.023 native, 0.008 jax
DARK_CHI_RTOL = 1e-14  # chi of a dark slab against chi_zero: delta = 0 exactly
NUMBER_DENSITY = 1e19  # m^-3; test atomic density of the steady and trajectory tests
RB87_MASS = 1.44316089500e-25  # kg; Steck Rb87 Table 1
SHORT_RESTART = 3  # Krylov dimension of a restart-cycle test: 264 calls cold at 32^2 (189 at KRYLOV_DIMENSION), about 3 cycles a class
RESIDUAL_ATOL = 1e-14  # |reported - max_v operator_residuals|: 4.4e-17 measured (M3 Max, formed and operator ends), 230 x margin
STATUS_POLES = 0  # ak_class_status AK_CLASS_POLES in backend.h: poles valid
STATUS_FALLBACK = 1  # AK_CLASS_FALLBACK: LU at every node (NaN for a non-finite class)
SLAB_MAX_RESTART = 4096  # AK_SLAB_MAX_RESTART in backend.h: largest Krylov dimension
SMALL_WINDOW = 32  # pixels per side of the window of the cheap slab tests
REDUCED_WINDOW = 64  # pixels per side of the slab tests that solve the window alone (alkalichi.window): at 32 its error is above the default tolerance's share
WARM_FACTOR = 0.99  # power of the next slab, as after 1 % absorption
WARM_CALL_SHARE = 0.5  # operator calls of a solve started from its own solution, over the cold solve's; measured cold and warm counts: 61 and 1 "native", 83 and 7 "metal" (regression test of tests/test_two_beam_table.py), 697 and 193 "metal" plane, 998 and 17 "metal" radial (match test of tests/test_slab_metal.py) (M3 Max, 2026-12-24); "metal" starts from an approximate M^-1, so it needs more calls than "native"; a wrong start costs a cold solve's calls (1199 of 998 with tau negated, radial)
BROKEN_ENTRY = (
    1,
    0,
)  # (kx, ky) multiplier index moved by one ulp; its mirror (-1, 0) is not
RADIAL_EXTENT = 25e-3  # m; radius of the one-beam radial grids
RADIAL_POINTS_CASES = (
    64,
    1024,
)  # nodes of the one-beam radial tests: one 64-row leaf, and two 512-row leaves (hierarchical.LEAF_SIZE)
TWO_BEAM_POINTS = (
    2048  # nodes of the radial two-beam march: the fit's grid (profile_radial.py)
)
TWO_BEAM_RADIUS = 14e-3  # m; its radius (radial.py RADIUS)
TWO_BEAM_DETUNINGS = (
    -4e9,
    2.5e9,
)  # Hz; fluid and defect lines of profile_radial.py's table
OFF_RESONANCE = (
    -3.6423e9,
    2.5036e9,
)  # Hz from F2_F3p and D1_F2_F2p; NLSE's vortex shedding
TWO_BEAM_FLUID_RANGE = (1e3, 3e6)  # W/m^2; its fluid axis (radial.py FLUID_TOP)
TWO_BEAM_DEFECT_RANGE = (1e3, 3e8)  # W/m^2; its defect axis (radial.py DEFECT_TOP)
TWO_BEAM_VELOCITIES = 3  # Doppler nodes: enough classes for the batched solve
TWO_BEAM_FLUID = (4.5, 1.7e-3)  # W, m; radial.py FLUID_POWER, FLUID_WAIST
TWO_BEAM_DEFECT = (
    0.1,
    80e-6,
)  # W, m; radial.py DEFECT_WAIST at profile_radial.py's 0.1 W: it pumps the coarse block's nodes
TWO_BEAM_ABSORPTION = 0.97  # power ratio of consecutive slabs
TWO_BEAM_SLABS = 3  # slabs of the march: the cold one, then 2 warm
STALL_MESH = {
    "fluid_range": (1e3, 8e6),
    "defect_range": (1e1, 2e7),
    "points_per_decade": 4,
    "n_velocity": 129,
}  # W/m^2; a two-beam mesh too coarse for M interpolated from the node inverses
# Even-to-odd coupling rank r of a fixture (test_native test_min_rank_between_fixtures)
UNCOUPLED_RANK = 0  # no dipole: below MIN_RANK = 1 (native/cpu/checks.cpp)
TWO_LEVEL_RANK = 1  # MIN_RANK
ATOM_RESONANCE = None  # low-rank detuning parameter of Delta = 0 (lab_detuning)
# Synthetic slab medium (synthetic_case)
SYNTHETIC_SEED = 20261202  # random S, multiplier, I and rhs
SYNTHETIC_BOX = (9, 12)  # box: non-square, even and odd sides
SYNTHETIC_WINDOW = ((4, 5), (2, 6))  # window shape and offset in the box, off-centre
SYNTHETIC_RUNS = (
    (0, 0), (3, 8), (1, 11), (0, 12), (0, 12), (2, 10), (4, 9), (5, 6), (0, 0),
)  # fmt: skip
# mask run [start, end) of each box row: empty and full rows, the window partly off the mask
SYNTHETIC_INTENSITIES = (0.0, 1.0, 10.0, 100.0)  # W/m^2; table nodes
# g = 3 runs the pixel kernels' generic path (G = 0 of with_ground, native/cpu/slab_pixel.h)
SYNTHETIC_CLASSES, SYNTHETIC_GROUND = 2, 3
SYNTHETIC_NODES = len(SYNTHETIC_INTENSITIES)
SYNTHETIC_RATE_SCALE = (
    2.0  # s^-1; entries of S at the nodes and of S0 uniform in [-2, 0]
)
SYNTHETIC_MULTIPLIER = (0.1, 1.0)  # range of the uniform convolution multiplier
SYNTHETIC_MAX_INTENSITY = (
    120.0  # W/m^2; window I uniform in [0, 120], past the last node
)
SYNTHETIC_TAU = 0.3  # s; dwell time
SYNTHETIC_RATE = 0.7  # s^-1; transport rate
LOOKUP_INTENSITIES = (
    0.0, 0.25, float("nan"), 1.0, float("inf"), 5.0, 10.0, 31.6, float("-inf"), 99.999, 100.0,
    100.001, -0.0, 1e300, -1.0, -1e-300, 1e-300, 0.999999, 1.000001, 9.99999,
)  # fmt: skip
# W/m^2: 20 = the 4 x 5 synthetic window; on its nodes 0, 1, 10, 100: I = 0 and -0.0, the first
# interval, every node, the log intervals, past the last node, negative I and -inf (read as 0),
# +inf (the last node) and NaN (index n - 2, weight NaN: backend.h ak_slab_prepare)
LOOKUP_NODE_COUNTS = (
    2,
    3,
    SYNTHETIC_NODES,
)  # table sizes of the lookup tests: one linear interval, one log interval, all
# Two-axis synthetic slab (two_axis_case)
DEFECT_NODES = (0.0, 5.0, 50.0)  # W/m^2; I_d nodes of the two-axis synthetic slab
DEFECT_OVERSHOOT = (
    1.3  # of the last defect node: the largest I_d, so a clamped pixel exists
)
TABLE_SPREAD = (
    0.4  # relative change of S between two defect nodes: distinct blocks, same scale
)
# Synthetic solve problem (synthetic_problem)
SYNTHETIC_THERMAL = (0.5, 1.0)  # range of the uniform p_th
SYNTHETIC_TOLERANCE = 1e-10  # relative residual of the synthetic solves
# range of the uniform trace vectors: readout denominators away from 0
SYNTHETIC_TRACE = (1.0, 2.0)
# max |chi_gpu - chi_native| / max |chi_native| of the synthetic solves; measured 2.7e-8 (Metal,
# two axes: float32 weights) and 1.0e-9 (Metal, one axis), M3 Max 2026-12-09; a shifted node or a
# wrong weight moves a pixel's readout by O(1)
SYNTHETIC_CHI_RTOL = 1e-6
# lookup_case arguments: one axis on LOOKUP_NODE_COUNTS nodes; two axes
LOOKUP_CASES = (*LOOKUP_NODE_COUNTS, None)
LOOKUP_CASE_IDS = (*(f"nodes-{n}" for n in LOOKUP_NODE_COUNTS), "two-axes")
START_RTOL = 1e-14  # max |start - sum c_k s_k| / max |sum c_k s_k|: rounding, sum |c_k| = 3 for the linear start's (2, -1), times eps 2.2e-16 = 6.7e-16; measured with the quadratic's (3, -3, 1), sum 7: 0 with the plain c_k, 7e-16 with the scaled ones (M3 Max)
CONFIGS = [
    (isotope, lines)
    for isotope in ("Rb87", "Rb85")
    for lines in (("D1",), ("D2",), ("D1", "D2"))
]
TWO_LEVEL_SATURATION = (1e-3, 1, 1e3)  # Omega^2 / (Gamma gamma)
TWO_LEVEL_DETUNING = (0, 0.5, -3, -600)  # D / gamma
OPEN_LAMBDA_FACTOR = 5 / 8  # dimensionless; thermal weight of the driven ground level
NATURAL_FRACTION = ISOTOPES["Rb87"].abundance  # dimensionless; natural-abundance cell
NO_TRANSPORT_RATE = 1e5  # s^-1; gamma_c of a Transport at speed 0, any positive value
GAMMA_SELF_RATIO = 0.5  # Gamma_self / Gamma of each line in the v_basis V system

FLUID_DETUNING = -8e9  # Hz from F2_F3p; owner 2026-12-04 (the growth test: 2026-12-05)
DEFECT_DETUNING = 2e9  # Hz from D1_F2_F2p; owner 2026-12-04 (the growth test: 2026-12-05); arXiv 2512.09028 (+2 GHz blue), owner reference
LOCAL_RATE = 1e4  # s^-1; Gamma_loc, any positive value (the transit term then enters, and a uniform beam has one steady state)
POWER_DRIFT = (
    0.99  # power ratio of consecutive slabs of the march tests, as after 1 % absorption
)
WAIST_DRIFT = 1.01  # waist ratio of consecutive slabs of the march tests, as after 1 % diffraction
COMBINE_COEFFICIENTS = (
    3.0,
    -3.0,
    1.0,
    0.5,
)  # native.COMBINE_MAX_TERMS terms; the quadratic's coefficients (exact in float32)
TAU_RTOL = 1e-12  # relative; dwell time, CUDA against native and native against slab._dwell_time (rounding of the sums)
ALIGN_OFFSET = 4  # bytes; a pointer off the ABI's 8-byte alignment
MEMORY_ERROR = "ak_slab_create failed with status 8 (AK_E_MEMORY)"  # native._status_error's message for Metal out of device memory
RETRY_RTOL = (
    1e-12  # relative to max |chi - chi_0|; the retry is the "native" call itself
)
RADIAL_INTENSITY_ARGUMENT = 1  # a GPU slab_solve's positional index of the intensity
RADIAL_TOLERANCE_ARGUMENT = (
    5  # and of the tolerance (slab_id, intensity, thermal, readout, trace, tolerance)
)
RADIAL_MAX_RESTARTS_ARGUMENT = (
    7  # and of max_restarts (..., tolerance, restart, max_restarts)
)


needs_native = pytest.mark.skipif(
    not native.available(), reason="native extension not built"
)
RADIAL_METHODS = [
    pytest.param(
        "native",
        marks=needs_native,
    ),
    "jax",
]  # chi_map solvers of a radial grid
needs_cuda = pytest.mark.skipif(
    not (cuda.available() and native.available()),
    reason="CUDA extension, CUDA device or native extension missing; build with "
    "ALKALICHI_CUDA=1 uv sync (CUDACXX, CUDAHOSTCXX exported) and keep them exported for every "
    "uv run, or use uv run --no-sync",
)
needs_metal = pytest.mark.skipif(
    not (metal.available() and native.available()),
    reason="Metal extension, Metal device or native extension missing (built by default on Apple)",
)
DRIVE_SCALES = (
    1e-15,
    1e-18,
    1e-21,
    1e-38,
)  # factors on every class's S and S0 (scaled_drive); unscaled on Metal at 1e-18 the 32^2 plane medium took 641 calls against 161 at 1e-15 (float32 squares below FLT_MIN), and at 1e-21 returned delta = 0 (native/cpu/gmres_control.h device_scale); on CUDA at 1e-38 (FLT_MIN) the unscaled 32^2 plane medium took 180 calls against 161 at 1e-15 and left a true residual of 3.9e-4 against the 1e-5 tolerance (float32 drive entries underflow, device_bound accepted a zero residual; RTX 3050, fcc993a)
SCALE_CALLS_RTOL = (
    0.05  # operator calls at any DRIVE_SCALES over those at the first, relative
)
TRANSIT_NODES = (
    1e3,
    1e5,
)  # W/m^2; intensity range of the tier-1 comparison table, 1 node per decade
TRANSIT_N_VELOCITY = (
    3  # Doppler nodes of the tier-1 comparison; the limits hold at any count
)


class InterfaceOnly:
    """Stands for a CuPy array: the interface and shape chi_map reads, no implicit host conversion."""

    def __init__(self, array):
        self.array = array

    @property
    def shape(self):
        """The wrapped array's shape."""
        return self.array.shape

    @property
    def __cuda_array_interface__(self):
        """The wrapped array's interface."""
        return self.array.__cuda_array_interface__

    def __array__(self, dtype=None, copy=None):
        """Refuse the implicit host conversion, as CuPy does."""
        raise TypeError("Implicit conversion to a NumPy array is not allowed.")


def build_driver(binary, *arguments):
    """Compile arguments (flags, includes, sources, in that order) into binary; skip without a C++ compiler."""
    if COMPILER is None:
        pytest.skip("no C++ compiler")
    subprocess.run([COMPILER, *arguments, "-o", str(binary)], check=True)
    return binary


@functools.cache
def slab_table(n_velocity=None, use_reflection=True):
    """Production pumping table at the owner regime (n_velocity classes, the default's if None)."""
    return build_pumping_table(
        OWNER_TEMPERATURE,
        OWNER_DETUNING,
        n_velocity=n_velocity,
        use_reflection=use_reflection,
    )


def plane_medium(
    window,
    n_velocity=None,
    cross_section=VELOCITY_CHANGING_CROSS_SECTION,
    use_reflection=True,
):
    """Plane medium of a window of OWNER_WINDOW_WIDTH at sigma_vc = cross_section (m^2), and the window's radius."""
    table = slab_table(n_velocity, use_reflection)
    x = (np.arange(window) - (window - 1) / 2) * (OWNER_WINDOW_WIDTH / window)
    transport = default_transport(table, velocity_changing_cross_section=cross_section)
    medium = nonlocal_medium(plane_grid(x, x, CELL_RADIUS), table, transport)
    return medium, np.hypot(x[:, None], x[None, :])


def always_reduced(medium, method, tolerance, n_threads=native.N_THREADS):
    """slab_module._window at any size, tolerance and error."""
    reduced = slab_module._reduced(medium)
    if reduced is None or method not in slab_module.WINDOW_SIZES:
        return None
    medium.slabs["window"] = reduced = reduced.with_wall(math.inf, n_threads)
    return reduced


def never_reduced(medium, method, tolerance, n_threads=native.N_THREADS):
    """slab_module._window of a medium solved on its whole cell."""
    return None


@pytest.fixture(params=["cell", "window"])
def slab_pixels(request, monkeypatch):
    """Pixels per side of a plane_medium whose "native" and "cuda" slabs are the whole cell's, then the window's alone."""
    match request.param:
        case "cell":
            monkeypatch.setattr(nonlocal_chi, "_window", never_reduced)
            return SMALL_WINDOW
        case _:
            monkeypatch.setattr(nonlocal_chi, "_window", always_reduced)
            return REDUCED_WINDOW


def radial_medium(
    points, cross_section=VELOCITY_CHANGING_CROSS_SECTION, n_velocity=None
):
    """A one-beam medium on a radial grid of points nodes over RADIAL_EXTENT at sigma_vc = cross_section (m^2), and its radius; n_velocity classes, the default's if None."""
    table = slab_table(n_velocity)
    grid = radial_grid(points, RADIAL_EXTENT)
    transport = default_transport(table, velocity_changing_cross_section=cross_section)
    return nonlocal_medium(grid, table, transport), grid.r


def library_solve(
    library, medium, intensity, initial=None, restart=KRYLOV_DIMENSION, **options
):
    """library.slab_solve of chi_map's problem on the medium's slab of that library.

    options: keywords of cuda.slab_solve (solver); max_restarts, else MAX_RESTARTS; tolerance,
    else SOLVE_TOLERANCE.
    """
    table = medium.table
    method = {cuda: "cuda", metal: "metal"}.get(library, "native")
    max_restarts = options.pop("max_restarts", MAX_RESTARTS)
    tolerance = options.pop("tolerance", SOLVE_TOLERANCE)
    return library.slab_solve(
        _slab(medium, method), intensity, table.thermal, table.readout, table.trace, tolerance, restart,
        max_restarts, initial, **options,
    )  # fmt: skip


@functools.cache
def _tier1_inputs() -> dict:
    """Production basis, superoperators, rates, mesh and detuning of tier-1 chi(I) at the owner's waist."""
    basis = production_basis()
    rates = collision_rates(basis, "D2", OWNER_TEMPERATURE, OWNER_WAIST)
    return {
        "basis": basis,
        "sup": build_superoperators(basis),
        "line": "D2",
        "delta": core_detuning(basis, OWNER_DETUNING),
        "rates": rates,
        "mesh": tuple(jnp.asarray(a) for a in doppler_mesh(TRANSIT_N_VELOCITY)),
    }


def transit_rate() -> float:
    """Transit rate (1/s) of the owner's waist."""
    return float(_tier1_inputs()["rates"].transit)


@functools.cache
def transit_table():
    """Pumping table with the transit rate of the owner's waist: a nonlocal medium without transport is tier 1 on it."""
    return build_pumping_table(
        OWNER_TEMPERATURE,
        OWNER_DETUNING,
        local_rate=transit_rate(),
        intensity_min=TRANSIT_NODES[0],
        intensity_max=TRANSIT_NODES[1],
        points_per_decade=1,
        n_velocity=TRANSIT_N_VELOCITY,
    )


def tier1(intensity):
    """Tier-1 chi(I) at the owner's waist; chi(0) is the exact linear limit."""
    kwargs = _tier1_inputs()
    if intensity == 0.0:
        return complex(linear_susceptibility(**kwargs))
    else:
        return complex(susceptibility(intensity, **kwargs))


def chi_from_readout(readout_x, rabi):
    """Susceptibility chi = 2 N d^2 / (eps0 hbar) * readout / Omega of a D2 readout."""
    return (
        2
        * NUMBER_DENSITY
        * D2_REDUCED_DIPOLE**2
        / (VACUUM_PERMITTIVITY * HBAR)
        * readout_x
        / rabi
    )


def gaussian(radius, power, waist):
    """Intensity (W/m^2) of a Gaussian beam of power (W) and waist (m) at radius (m)."""
    return 2 * power / (pi * waist**2) * np.exp(-2 * radius**2 / waist**2)


def two_beam_march(method):
    """Chi of each slab of a radial two-beam march whose narrow defect beam sits on the axis."""
    table = build_two_beam_table(
        OWNER_TEMPERATURE, *TWO_BEAM_DETUNINGS, fluid_range=TWO_BEAM_FLUID_RANGE,
        defect_range=TWO_BEAM_DEFECT_RANGE, points_per_decade=1, n_velocity=TWO_BEAM_VELOCITIES,
    )  # fmt: skip
    grid = radial_grid(TWO_BEAM_POINTS, TWO_BEAM_RADIUS)
    medium = two_beam_medium(grid, table, default_transport(table))
    maps, state = [], None
    for k in range(TWO_BEAM_SLABS):
        drop = TWO_BEAM_ABSORPTION**k
        fluid = gaussian(grid.r, TWO_BEAM_FLUID[0] * drop, TWO_BEAM_FLUID[1])
        defect = gaussian(grid.r, TWO_BEAM_DEFECT[0] * drop, TWO_BEAM_DEFECT[1])
        chi, state = chi_maps(medium, fluid, defect, state, method=method)
        assert state.residual <= SOLVE_TOLERANCE
        maps.append(chi)
    return medium, maps


def chi_error(chi, reference, chi_zero):
    """Largest |chi - reference| over the largest |reference - chi_zero|."""
    reference = np.asarray(reference)
    return (
        np.abs(np.asarray(chi) - reference).max() / np.abs(reference - chi_zero).max()
    )


def contrast_error(chi, reference, chi_zero):
    """The largest |chi - reference| over the largest |reference - chi_zero|, per line."""
    return {
        line: np.abs(np.asarray(chi[line]) - np.asarray(reference[line])).max()
        / np.abs(np.asarray(reference[line]) - chi_zero[line]).max()
        for line in TWO_BEAM_LINES
    }


def scaled_drive(medium, scale):
    """The medium with every class's S and S0 times scale: its drive scales by it.

    For scale << 1, A ~ 1 - tau G * gamma_c whatever the scale.
    """
    table = medium.table
    return dataclasses.replace(
        medium,
        table=dataclasses.replace(table, generator=table.generator * scale),
        outside=medium.outside * scale,
    )


def keep_solve(solutions, solve, *args, **kwargs):
    """Call solve and keep its solution in solutions."""
    solutions.append(solve(*args, **kwargs))
    return solutions[-1]


def solved_cold(medium, intensity, method):
    """The library's SlabSolution of chi_map's cold solve, its deviation on the host."""
    library = SLAB_LIBRARIES[method]
    solutions = []
    solve = library.slab_solve
    # setattr: ty types the library as a union of modules, whose slab_solve signatures differ
    setattr(library, "slab_solve", functools.partial(keep_solve, solutions, solve))
    try:
        chi_map(medium, intensity, method=method)
    finally:
        setattr(library, "slab_solve", solve)
    (solved,) = solutions
    return solved._replace(deviation=np.asarray(solved.deviation))


def assert_drive_scale_free(medium, intensity, method):
    """A solve costs the same at every DRIVE_SCALES and meets the tolerance in float64 there."""
    calls = []
    for scale in DRIVE_SCALES:
        scaled = scaled_drive(medium, scale)
        solved = solved_cold(scaled, intensity, method)
        true = operator_residuals(scaled, intensity, solved.deviation)
        assert true.max() <= SOLVE_TOLERANCE, scale
        calls.append(solved.operator_calls)
    assert calls == pytest.approx([calls[0]] * len(calls), rel=SCALE_CALLS_RTOL)


def destroy(plan_id: int) -> int:
    """Destroy a plan and drop its cache entry; returns the ak_status of ak_plan_destroy."""
    lib = native._library()
    status = int(lib.ak_plan_destroy(plan_id))
    for key in [k for k, entry in native._PLANS.items() if entry[2] == plan_id]:
        del native._PLANS[key]
    return status


def _basis(labels, ground, excited, pi_dipole, jumps, thermal) -> Basis:
    """Build a hyperfine D2 Basis with all energies zero and the given level data."""
    return Basis(
        isotope="Rb87",
        resolution="hyperfine",
        lines=("D2",),
        labels=labels,
        ground=np.array(ground),
        excited={"D2": np.array(excited)},
        energy=np.zeros(len(labels)),
        pi_dipole={"D2": np.array(pi_dipole, dtype=float)},
        decay={"D2": tuple(np.array(jump, dtype=float) for jump in jumps)},
        rho_thermal=np.array(thermal, dtype=float),
        decay_rate={"D2": D2_DECAY_RATE},
        reduced_dipole={"D2": D2_REDUCED_DIPOLE},
        wavelength={"D2": D2_WAVELENGTH},
        mass=RB87_MASS,
    )


def operator_residuals(medium, intensity, deviation) -> np.ndarray:
    """|b - A delta| / (tau |m (S - S0) p_th|) per velocity class, all by method "jax".

    The libraries' reference (slab_solve.cpp): the deviation the drive builds in one dwell time.
    """
    grid, table = medium.grid, medium.table
    window_shape, offset = grid.window_shape(), tuple(grid.offset)
    generator, _, _, rhs, tau, pixel_drive = _slab_data(
        np.asarray(intensity), table.intensities, table.generator, table.readout, table.trace,
        table.thermal, medium.convolve, medium.mask, medium.weight, window_shape,
        tuple(grid.box_shape), offset,
    )  # fmt: skip
    box = native.unpack(np.asarray(medium.mask), np.asarray(deviation))
    applied = _operator(
        box, medium.convolve, medium.mask, generator, medium.outside,
        medium.transport.rate, window_shape, offset,
    )  # fmt: skip
    classes = rhs.shape[0]
    error = np.asarray(applied - rhs).reshape(classes, -1)
    drive = _drive_norms(pixel_drive, medium.mask, window_shape, offset)
    return np.linalg.norm(error, axis=1) / (float(tau) * np.asarray(drive))


def window_residuals(medium, intensity, deviation) -> np.ndarray:
    """operator_residuals of a deviation on the window alone (one beam), its system applied in NumPy.

    a = R [(S - S0) a + drive] in the scaled basis of WindowSlab: R of each level by its multiplier
    and its wall core, on the slab's box.
    """
    grid, table = medium.grid, medium.table
    tau = _slab_data(
        np.asarray(intensity), table.intensities, table.generator, table.readout, table.trace,
        table.thermal, medium.convolve, medium.mask, medium.weight, grid.window_shape(),
        tuple(grid.box_shape), tuple(grid.offset),
    )[4]  # fmt: skip
    reduced = slab_module._reduced(medium)
    slab = reduced.slab(table.generator)
    parts, box = slab["reduction"], slab["mask"].shape
    n_modes = parts.wall_x.shape[1]
    lit = tuple(
        slice(o, o + n)
        for o, n in zip(slab["offset"], slab["window_shape"], strict=True)
    )
    domain = tuple(slice(s.stop - s.start) for s in reduced.domain)
    index, weight = interpolation_weights(table.intensities, jnp.asarray(intensity))
    generator, drive = (
        np.asarray(interpolate_rows(jnp.asarray(nodes), index, weight))
        for nodes in (slab["generator"], parts.drive)
    )
    field = np.zeros((*np.shape(deviation)[:2], *box))
    field[(..., *domain)] = np.reshape(
        deviation, (*np.shape(deviation)[:2], *(s.stop for s in domain))
    )
    source = np.zeros_like(field)
    source[(..., *lit)] = np.einsum(
        "xyvlk,vkxy->vlxy", generator, field[(..., *lit)]
    ) + np.moveaxis(drive, (0, 1), (2, 3))
    image = np.fft.irfft2(parts.multipliers[parts.level] * np.fft.rfft2(source), s=box)
    modes = np.einsum("vlxy,xa,yb->vlab", source, parts.wall_x, parts.wall_y)
    modes = np.einsum(
        "lij,vlj->vli", parts.core[parts.level], modes.reshape(*modes.shape[:2], -1)
    ).reshape(*modes.shape[:2], n_modes, n_modes)
    image += np.einsum("vlab,xa,yb->vlxy", modes, parts.wall_x, parts.wall_y)
    error = (image - field)[(..., *domain)].reshape(len(field), -1)
    norms = np.linalg.norm(np.moveaxis(drive, 2, 0).reshape(len(field), -1), axis=1)
    return np.linalg.norm(error, axis=1) / (float(tau) * norms)


def slab_residuals(medium, intensity, deviation) -> np.ndarray:
    """The true residuals of a state's deviation in the system it solves, the window's or the cell's."""
    on_window = slab_module._state_layout(medium, deviation) == "window"
    residuals = window_residuals if on_window else operator_residuals
    return residuals(medium, intensity, deviation)


def class_reference(y, case, velocity):
    """A M y of one class, M interpolated from the node inverses; y (g, *box) -> (g, *box)."""
    v = slice(velocity, velocity + 1)
    outside = case["outside"][v]
    return np.asarray(
        _preconditioned(
            jnp.asarray(y)[None], case["preconditioner"][v], _pixel_inverse(outside, case["tau"]),
            case["window_shape"], case["offset"], convolve=case["convolve"], mask=case["mask"],
            generator=case["generator"][v], outside=outside, rate=case["rate"],
        )[0]
    )  # fmt: skip


def node_preconditioner(nodes, generator, intensity, tau):
    """(1 - tau S_k)^-1 at every node, interpolated per window pixel: (V, g, g, *window)."""
    index, weight = interpolation_weights(nodes, intensity)
    node_inverse = jax.vmap(_pixel_inverse, in_axes=(0, None))(generator, tau)
    return (
        _move_grid_last(interpolate_rows(node_inverse, index, weight), 2),
        index,
        weight,
    )


def probe_classes(case) -> list[int]:
    """The first and last class, and those with the largest and least pumping at the top node."""
    pumping = np.linalg.norm(
        np.asarray(case["nodes"])[-1] - np.asarray(case["outside"]), axis=(1, 2)
    )
    return sorted(
        {0, len(pumping) - 1, int(np.argmax(pumping)), int(np.argmin(pumping))}
    )


@functools.cache
def synthetic_case() -> dict:
    """Synthetic medium: non-square box, empty and full rows, window partly off the mask, random S0."""
    rng = np.random.default_rng(SYNTHETIC_SEED)
    box_x, box_y = SYNTHETIC_BOX
    (window_shape, offset) = SYNTHETIC_WINDOW
    mask = np.zeros(SYNTHETIC_BOX)
    for x, (start, end) in enumerate(SYNTHETIC_RUNS):
        mask[x, start:end] = 1.0
    shape = (SYNTHETIC_CLASSES, SYNTHETIC_GROUND, SYNTHETIC_GROUND)
    nodes_s = -rng.uniform(0.0, SYNTHETIC_RATE_SCALE, (SYNTHETIC_NODES, *shape))
    outside = -rng.uniform(0.0, SYNTHETIC_RATE_SCALE, shape)
    multiplier = rng.uniform(*SYNTHETIC_MULTIPLIER, (box_x, box_y // 2 + 1))
    nodes = np.array(SYNTHETIC_INTENSITIES)
    intensity = jnp.asarray(rng.uniform(0.0, SYNTHETIC_MAX_INTENSITY, window_shape))
    index, weight = interpolation_weights(nodes, intensity)
    generator = _move_grid_last(
        interpolate_rows(jnp.asarray(nodes_s), index, weight), 2
    )
    preconditioner, _, _ = node_preconditioner(
        nodes, jnp.asarray(nodes_s), intensity, SYNTHETIC_TAU
    )
    rhs = rng.standard_normal((SYNTHETIC_CLASSES, SYNTHETIC_GROUND, *SYNTHETIC_BOX))
    return {
        "window_shape": window_shape, "offset": offset, "mask": jnp.asarray(mask),
        "convolve": tree_util.Partial(_rfft_convolve, multiplier=jnp.asarray(multiplier)),
        "multiplier": multiplier, "rate": SYNTHETIC_RATE, "nodes": nodes_s, "outside": jnp.asarray(outside),
        "generator": generator, "preconditioner": preconditioner, "tau": SYNTHETIC_TAU,
        "intensities": nodes, "intensity": np.asarray(intensity), "index": index, "weight": weight,
        "rhs": jnp.asarray(rhs * mask),
    }  # fmt: skip


@functools.cache
def two_axis_case() -> dict:
    """The synthetic case with a defect axis: generator [n_nodes, n_d, V, g, g], I = [I_f, I_d]."""
    case = synthetic_case()
    rng = np.random.default_rng(SYNTHETIC_SEED)
    single = np.asarray(case["nodes"])
    generator = np.stack(
        [single * (1 + TABLE_SPREAD * k) for k in range(len(DEFECT_NODES))], axis=1
    )
    defect = rng.uniform(0.0, DEFECT_OVERSHOOT * DEFECT_NODES[-1], case["window_shape"])
    return {
        **case,
        "nodes": generator,
        "intensity": np.stack([np.asarray(case["intensity"]), defect]),
        "defect_nodes": np.array(DEFECT_NODES),
    }


def even_case(case) -> dict:
    """A synthetic case with m(kx, ky) replaced by (m(kx, ky) + m(-kx, ky)) / 2, even to the bit.

    The CUDA and Metal slabs need an even multiplier (native._check_even).
    """
    multiplier = np.asarray(case["multiplier"])
    even = np.mean([multiplier, np.roll(multiplier[::-1], 1, axis=0)], axis=0)
    convolve = tree_util.Partial(_rfft_convolve, multiplier=jnp.asarray(even))
    return {**case, "multiplier": even, "convolve": convolve}


def synthetic_problem(case) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random p_th [g], readout [node axes..., V, g] (complex) and trace of a synthetic case's slab.

    Drawn from SYNTHETIC_SEED for the case's table shape, so every library reads the same problem.
    """
    rng = np.random.default_rng(SYNTHETIC_SEED)
    rows = np.shape(case["nodes"])[:-1]  # node axes, V, g
    if "reduction" in case:
        rows = (*rows[:-1], rows[-1] + 1)
    thermal = rng.uniform(*SYNTHETIC_THERMAL, rows[-1])
    readout = rng.standard_normal(rows) + 1j * rng.standard_normal(rows)
    return thermal, readout, rng.uniform(*SYNTHETIC_TRACE, rows)


def lookup_case(count: int | None) -> dict:
    """An even synthetic case whose solve reads the node lookup's branches and the generic g path.

    Args:
        count: One intensity axis on the first count nodes, window I = LOOKUP_INTENSITIES with
            those a solve cannot take set to 0 (NaN, +-inf and 1e300, at which the dwell time
            <I, G * I> / <I, I> is not finite; the clamps of +-inf and 1e300 are those of 100.001
            and -1.0); None: two_axis_case.

    Returns:
        The case, with the even multiplier of even_case.
    """
    if count is None:
        return even_case(two_axis_case())
    case = even_case(synthetic_case())
    window = np.array(LOOKUP_INTENSITIES)
    finite = np.where(np.abs(window) <= SYNTHETIC_MAX_INTENSITY, window, 0.0)
    return {
        **case,
        "intensities": np.asarray(case["intensities"])[:count],
        "nodes": np.asarray(case["nodes"])[:count],
        "intensity": finite.reshape(case["window_shape"]),
    }


def synthetic_unknowns(case) -> int:
    """Unknowns of one class of a synthetic case's slab, g P: a Krylov dimension that never restarts."""
    return np.shape(case["nodes"])[-1] * int(np.count_nonzero(case["mask"]))


def synthetic_solve(library, case, **options):
    """library.slab_solve of a synthetic case's problem on a slab of its own, destroyed on return.

    The slab has two intensity axes if case holds "defect_nodes", and is a reduced one if it holds
    "reduction" (native.Reduction). options: keywords of the
    library's slab_solve (solver).
    """
    reduced = {"reduction": case["reduction"]} if "reduction" in case else {}
    slab_id = library.slab_create(
        np.asarray(case["mask"]), np.asarray(case["multiplier"]), case["rate"],
        np.asarray(case["intensities"]), np.asarray(case["nodes"]), np.asarray(case["outside"]),
        case["window_shape"], case["offset"], defect_nodes=case.get("defect_nodes"), **reduced,
    )  # fmt: skip
    try:
        return library.slab_solve(
            slab_id, np.asarray(case["intensity"]), *synthetic_problem(case), SYNTHETIC_TOLERANCE,
            synthetic_unknowns(case), MAX_RESTARTS, **options,
        )  # fmt: skip
    finally:
        library.slab_destroy(slab_id)


@pytest.fixture
def two_level() -> Basis:
    """Two-level atom: ground F=1 (index 0) and D2 F=1 (index 1)."""
    labels = (Level("ground", 1, None), Level("D2", 1, None))
    jump = np.zeros((2, 2))
    jump[0, 1] = 1
    return _basis(labels, [0], [1], [[0, 1], [1, 0]], [jump], [1, 0])


@pytest.fixture
def uncoupled(two_level) -> Basis:
    """The two-level atom without its dipole: the light couples nothing (r = 0)."""
    dipole = {line: np.zeros_like(d) for line, d in two_level.pi_dipole.items()}
    return dataclasses.replace(two_level, pi_dipole=dipole)


def lab_detuning(basis: Basis, detuning: float | None) -> float:
    """Lab detuning in Hz from F2_F3p; ATOM_RESONANCE gives the one of Delta = 0 for basis.

    A hand-built basis has all its energies at 0, so the lab 0 Hz is not its resonance.
    """
    if detuning is ATOM_RESONANCE:
        return -float(core_detuning(basis, 0.0, "F2_F3p")) / (2 * pi)
    else:
        return detuning


@pytest.fixture
def open_lambda() -> Basis:
    """Open Lambda: ground F=1 and F=2 (indices 0, 1) decaying to D2 F=2 (index 2)."""
    labels = (Level("ground", 1, None), Level("ground", 2, None), Level("D2", 2, None))
    pi_dipole = np.zeros((3, 3))
    pi_dipole[1, 2] = pi_dipole[2, 1] = 1
    first = np.zeros((3, 3))
    first[0, 2] = np.sqrt(1 / 2)
    second = np.zeros((3, 3))
    second[1, 2] = np.sqrt(1 / 2)
    return _basis(labels, [0, 1], [2], pi_dipole, [first, second], [3 / 8, 5 / 8, 0])


@pytest.fixture
def two_pairs() -> Basis:
    """Zeeman basis of two closed two-level pairs: ground m=-1, +1 (indices 0, 1) to D2 m=-1, +1 (2, 3)."""
    labels = tuple(
        Level(manifold, 1, m) for manifold in ("ground", "D2") for m in (-1, 1)
    )
    pi_dipole = np.zeros((4, 4))
    jumps = []
    for g, e in ((0, 2), (1, 3)):
        pi_dipole[g, e] = pi_dipole[e, g] = 1
        jump = np.zeros((4, 4))
        jump[g, e] = 1
        jumps.append(jump)
    basis = _basis(labels, [0, 1], [2, 3], pi_dipole, jumps, [1 / 2, 1 / 2, 0, 0])
    return dataclasses.replace(basis, resolution="zeeman")


@pytest.fixture(scope="session")
def v_basis() -> Basis:
    """Hyperfine V system: ground g (0), a on D1 (1), b on D2 (2), unit dipoles."""
    real = build_basis("Rb87", ("D1", "D2"), "hyperfine")
    labels = (Level("ground", 1, None), Level("D1", 1, None), Level("D2", 1, None))
    dipole = {}
    decay = {}
    for line, e in (("D1", 1), ("D2", 2)):
        d = np.zeros((3, 3))
        d[0, e] = d[e, 0] = 1.0
        dipole[line] = d
        jump = np.zeros((3, 3))
        jump[0, e] = 1.0
        decay[line] = (jump,)
    return Basis(
        isotope="Rb87",
        resolution="hyperfine",
        lines=("D1", "D2"),
        labels=labels,
        ground=np.array([0]),
        excited={"D1": np.array([1]), "D2": np.array([2])},
        energy=np.zeros(3),
        pi_dipole=dipole,
        decay=decay,
        rho_thermal=np.array([1.0, 0.0, 0.0]),
        decay_rate=real.decay_rate,
        reduced_dipole=real.reduced_dipole,
        wavelength=real.wavelength,
        mass=real.mass,
    )


def record_lit_radial_solve(
    monkeypatch,
    library,
    points=RADIAL_POINTS_CASES[0],
    cross_section=VELOCITY_CHANGING_CROSS_SECTION,
    n_velocity=None,
):
    """Run a lit radial chi_map of `points` nodes at sigma_vc = `cross_section` (`n_velocity` classes, the default's if None) on `library` (cuda or metal) and return the medium (it owns the slab), solve, its slab_solve call (args, kwargs) and the state."""
    medium, radius = radial_medium(points, cross_section, n_velocity)
    calls = []
    solve = library.slab_solve
    monkeypatch.setattr(
        library, "slab_solve", lambda *a, **k: calls.append((a, k)) or solve(*a, **k)
    )
    method = {cuda: "cuda", metal: "metal"}[library]
    intensity = gaussian(radius, OWNER_POWER, OWNER_WAIST)
    _, state = chi_map(medium, intensity, method=method)
    monkeypatch.setattr(library, "slab_solve", solve)
    args, kwargs = calls[0]
    return medium, solve, args, kwargs, state


def replaced(args, index, value):
    """The tuple args with args[index] replaced by value."""
    return (*args[:index], value, *args[index + 1 :])


def no_memory(*_arguments, **_keywords):
    """Stand for a library's slab_create when the device is out of memory."""
    raise RuntimeError(MEMORY_ERROR)
