"""Bases shared by the superoperator tests, and the slab tests' operator residual and medium.

Hand-built two-level, uncoupled, open-Lambda and two-pair bases; operator_residuals, the residual
the slab tests check the libraries' reported residual against; synthetic_case, the synthetic slab
medium of the CPU and CUDA slab tests, with class_reference, their A M y of one class; direct and
destroy, the library's ak_direct and ak_plan_destroy, which only the tests call.
"""

import ctypes
import dataclasses
import functools
import os
import pathlib
import shutil
import subprocess
from math import pi

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import cuda, metal, native
from alkalichi.ballistic import _rfft_convolve, plane_grid
from alkalichi.basis import Basis, Level, build_basis
from alkalichi.constants import (
    HBAR,
    VACUUM_PERMITTIVITY,
    VELOCITY_CHANGING_CROSS_SECTION,
)
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.nonlocal_chi import (
    CELL_RADIUS,
    KRYLOV_DIMENSION,
    MAX_RESTARTS,
    SOLVE_TOLERANCE,
    _drive_norms,
    _move_grid_last,
    _operator,
    _pixel_inverse,
    _preconditioned,
    _slab,
    _slab_data,
    default_transport,
    nonlocal_medium,
)
from alkalichi.pumping import (
    build_pumping_table,
    interpolate_rows,
    interpolation_weights,
)
from alkalichi.susceptibility import (
    collision_rates,
    core_detuning,
    linear_susceptibility,
    susceptibility,
)
from alkalichi.table import production_basis
from jax import tree_util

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
OWNER_POWER = 5.0  # W; owner working point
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
LOOKUP_ATOL = 1e-15  # weight vs interpolation_weights (libm vs XLA log); measured 2.2e-16, 2 ulp, on 512^2 uniform I (M3 Max)
GAMMA_SELF_RATIO = 0.5  # Gamma_self / Gamma of each line in the v_basis V system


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
TRANSIT_NODES = (
    1e3,
    1e5,
)  # W/m^2; intensity range of the tier-1 comparison table, 1 node per decade
TRANSIT_N_VELOCITY = (
    3  # Doppler nodes of the tier-1 comparison; the limits hold at any count
)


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


def chi_error(chi, reference, chi_zero):
    """Largest |chi - reference| over the largest |reference - chi_zero|."""
    reference = np.asarray(reference)
    return (
        np.abs(np.asarray(chi) - reference).max() / np.abs(reference - chi_zero).max()
    )


def direct(
    plan_id: int,
    theta: np.ndarray,
    dtheta: np.ndarray | None = None,
    *,
    precision: str = "float64",
) -> tuple[np.ndarray, np.ndarray | None]:
    """Readout of the reduced system at each theta row, and its tangents along dtheta.

    theta is [B, N_TERMS] and dtheta is [n_dir, B, N_TERMS] (directions first), float64.
    Returns complex128 readout [B] and dreadout [n_dir, B] (None without dtheta). A zero or
    non-finite pivot propagates NaN into the readout; no per-system status (ABI v3).
    """
    theta = np.require(theta, dtype=np.float64, requirements=native.HOST_LAYOUT)
    tangents = (
        None
        if dtheta is None
        else np.require(dtheta, dtype=np.float64, requirements=native.HOST_LAYOUT)
    )
    native._check_direct_shapes(theta, tangents)
    code = native._precision_code(precision)
    lib = native._library()
    batch = theta.shape[0]
    n_dir = 0 if tangents is None else tangents.shape[0]
    readout = np.empty((batch, native.COMPLEX_PARTS), dtype=np.float64)
    dreadout = (
        None
        if tangents is None
        else np.empty((n_dir, batch, native.COMPLEX_PARTS), dtype=np.float64)
    )
    context = native._Context(None, native.AK_HOST, native.N_THREADS, code, 0.0)
    status = int(
        lib.ak_direct(
            plan_id,
            ctypes.pointer(context),
            batch,
            theta.ctypes.data,
            n_dir,
            None if tangents is None else tangents.ctypes.data,
            readout.ctypes.data,
            None if dreadout is None else dreadout.ctypes.data,
        )
    )
    if status != native.AK_OK:
        raise native._status_error("ak_direct", status)
    out = readout.view(np.complex128)[:, 0]
    dout = None if dreadout is None else dreadout.view(np.complex128)[..., 0]
    return out, dout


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
    generator, _, _, rhs, tau = _slab_data(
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
    drive = _drive_norms(
        generator,
        medium.outside,
        medium.table.thermal,
        medium.mask,
        window_shape,
        offset,
    )
    return np.linalg.norm(error, axis=1) / (float(tau) * np.asarray(drive))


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


def two_axis_create_status(lib) -> int:
    """ak_slab_create of library lib (CUDA or Metal) on the synthetic medium with a second intensity axis."""
    case = synthetic_case()
    arrays = [
        np.ascontiguousarray(case[k], dtype=np.float64)
        for k in ("mask", "multiplier", "intensities", "nodes", "outside")
    ] + [np.array([0.0, 1.0])]  # the I_d nodes
    mask, multiplier, nodes, generator, outside, defect = (
        a.ctypes.data for a in arrays
    )
    medium = native._SlabMedium(
        *SYNTHETIC_BOX, *case["window_shape"], *case["offset"], SYNTHETIC_CLASSES, SYNTHETIC_GROUND,
        SYNTHETIC_NODES, len(arrays[-1]), case["rate"], mask, multiplier, nodes, defect, generator, outside,
    )  # fmt: skip
    out = ctypes.c_int64(-1)
    return int(lib.ak_slab_create(ctypes.pointer(medium), ctypes.pointer(out)))


def two_readout_solve_status(lib, slab_id: int, context) -> int:
    """ak_slab_solve of library lib on slab slab_id with n_readouts = 2 (the CPU library's only); arrays are dummies."""
    dummy = np.zeros(SYNTHETIC_GROUND)
    problem = native._SlabProblem(*(dummy.ctypes.data,) * 4, 1e-6, 1, 1, 2)
    return int(
        lib.ak_slab_solve(
            slab_id,
            ctypes.pointer(context),
            ctypes.pointer(problem),
            None,
            dummy.ctypes.data,
            dummy.ctypes.data,
            ctypes.pointer(native._SlabReport()),
        )
    )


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
