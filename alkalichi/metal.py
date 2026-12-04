"""Metal backend of the tier-2 plane slab solve: the library _alkalichi_metal, float32 on the GPU.

The library (native/metal) is built on Apple by default (``ALKALICHI_METAL=0 uv sync`` leaves it
out). Each class is solved by restarted GMRES in float32 on the GPU. A class whose float32
residual (the one GMRES ended on: formed from its Krylov basis, or the operator's) plus a measured
margin (native/metal/solve.cpp DEVICE_MARGIN, 1e-6) is within the tolerance is accepted there and
reports that sum: a measured bound, not a rigorous one, which holds only as far as the measured
cases reach (benchmarks/profiles/2026-12-03-metal-solve.md). Any other class, and
every class with ``configure(host_check=True)``, has its residual b - A delta formed in float64
on the CPU through the native library's slab (overlapped with the GPU's next class) and gets up
to REFINEMENTS correction solves; it reports that float64 residual, and `slab_solve` raises if
it stays above the tolerance (no RESIDUAL_SLACK).
`available()` is False without the library, without the native library (it supplies the float64
check), without a Metal device, or for another ABI version; nothing selects it automatically
(nonlocal_chi.chi_map method "metal"). The slab functions mirror alkalichi.native's, with their
own slab ids; every array is a host array, float64 as native's, but the deviation (the state):
float32 at a tolerance above DEVICE_MARGIN (`state_dtype`), where the solution is the device's
float32 one. `combine` gives a lazy march start that `slab_solve` sums class by class.
`slab_fine_chi` reads chi out
on a finer grid in float32 on the GPU (within 3.8e-7 of max|chi - chi_zero| of
native.slab_fine_chi on the same deviation, as measured).
"""

import ctypes
import functools
import pathlib
import warnings
from typing import NamedTuple

import numpy as np

from alkalichi import native

LIBRARY = "_alkalichi_metal"  # CMake target of native/metal, PREFIX ""
REFINEMENTS = 3  # AK_METAL_REFINEMENTS in native/include/alkalichi/metal.h: correction solves per class
LANES = 4  # AK_METAL_LANES in native/include/alkalichi/metal.h: classes solved at once at most
GRID_LANES = 0  # ak_metal_options.lanes: the lanes by the grid (metal.h)
DEVICE_MARGIN = 1e-6  # native/metal/solve.cpp DEVICE_MARGIN: above it the 1.3e-7 at most the float32 rounding of a solution adds to its residual (9.8 times under it, benchmarks/profiles/2026-12-03-metal-solve.md "Drive") leaves the tolerance reachable, so the state is float32
CPU_ENTRIES = (
    "ak_slab_create",
    "ak_slab_destroy",
    "ak_slab_prepare",
    "ak_slab_apply",
)  # the CPU library's functions ak_metal_set_cpu takes, in ak_metal_cpu's order

_SLABS: dict[int, native._SlabShape] = {}  # shapes of the live Metal slabs, by id


class _Cpu(ctypes.Structure):
    """Mirror of ak_metal_cpu in native/include/alkalichi/metal.h: the CPU library's slab functions."""

    _fields_ = [
        (name.removeprefix("ak_slab_"), ctypes.c_void_p) for name in CPU_ENTRIES
    ]


class Options(ctypes.Structure):
    """Mirror of ak_metal_options (metal.h): process-wide settings of the Metal solve.

    Attributes:
        overlap: 1 checks class v on the CPU while the GPU solves v + 1; 0 checks after each class.
        check_threads: Threads of the float64 check; 0 uses the call's n_threads.
        inner_scale: The float32 stopping tolerance over the tolerance, >= 1 (> 1 forces
            refinements).
        lanes: Classes solved at once, each by its own host thread, 1 to LANES, or GRID_LANES
            (by the grid, metal.h); at most one per class; overlap 0 uses 1.
        host_check: 1 checks every class in float64 on the CPU; 0 accepts a class on the device
            when its float32 residual is below the tolerance by the measured margin.
    """

    _fields_ = [
        ("overlap", ctypes.c_int32),
        ("check_threads", ctypes.c_int32),
        ("inner_scale", ctypes.c_double),
        ("lanes", ctypes.c_int32),
        ("host_check", ctypes.c_int32),
    ]


class Stats(ctypes.Structure):
    """Mirror of ak_metal_stats (metal.h): costs of a slab's last solve."""

    _fields_ = [
        ("round_trips", ctypes.c_int64),
        ("checks", ctypes.c_int64),
        ("refinements", ctypes.c_int64),
        ("gpu_ms", ctypes.c_double),
        ("check_ms", ctypes.c_double),
        ("exposed_ms", ctypes.c_double),
        ("convert_ms", ctypes.c_double),
        ("wall_ms", ctypes.c_double),
        ("device_mb", ctypes.c_double),
        ("worst_class", ctypes.c_int64),
    ]

    @property
    def host_checked(self) -> int:
        """Classes checked in float64 on the CPU: one check per such class plus one per refinement."""
        return self.checks - self.refinements


def _declare(lib: ctypes.CDLL) -> None:
    """Set the ctypes signatures of the library's functions (alkalichi/metal.h)."""
    native._declare_slab(lib)
    native._declare_fine_chi(lib)
    lib.ak_metal_device_count.argtypes = ()
    lib.ak_metal_device_count.restype = ctypes.c_int32
    lib.ak_metal_set_cpu.argtypes = (ctypes.POINTER(_Cpu),)
    lib.ak_metal_set_cpu.restype = ctypes.c_int
    lib.ak_metal_configure.argtypes = (ctypes.POINTER(Options),)
    lib.ak_metal_configure.restype = ctypes.c_int
    lib.ak_metal_slab_stats.argtypes = (ctypes.c_int64, ctypes.POINTER(Stats))
    lib.ak_metal_slab_stats.restype = ctypes.c_int
    lib.ak_metal_slab_solve_from.argtypes = (
        ctypes.c_int64,
        ctypes.POINTER(native._Context),
        ctypes.POINTER(native._SlabProblem),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(native._SlabReport),
    )
    lib.ak_metal_slab_solve_from.restype = ctypes.c_int


def _bind_cpu(lib: ctypes.CDLL) -> bool:
    """Pass the CPU library's slab functions to lib; False without the CPU library."""
    if not native.available():
        return False
    else:
        cpu = native._library()
        addresses = [
            ctypes.cast(getattr(cpu, name), ctypes.c_void_p).value
            for name in CPU_ENTRIES
        ]
        return lib.ak_metal_set_cpu(ctypes.pointer(_Cpu(*addresses))) == native.AK_OK


def _warn_abi(path: pathlib.Path, found: int | None) -> None:
    """Warn that the library at path is not used: it reports ABI version found, not ABI_VERSION."""
    reported = "no ABI version" if found is None else f"ABI version {found}"
    warnings.warn(
        f"Metal library {path} reports {reported}, alkalichi expects {native.ABI_VERSION}: "
        "it is not used, so method 'metal' is unavailable; rebuild it "
        "(uv sync --reinstall-package alkalichi)",
        UserWarning,
    )


@functools.cache
def _load() -> ctypes.CDLL | None:
    """The Metal library with the CPU check bound, or None if it is not built, fails to load, has another ABI, lacks the CPU library or a device."""
    path = native._library_path(LIBRARY)
    if path is None:
        return None
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as error:
        warnings.warn(
            f"Metal library {path} does not load ({error}): method 'metal' is unavailable",
            UserWarning,
        )
        return None
    found = native._abi_version(lib, "ak_metal_abi_version")
    if found != native.ABI_VERSION:
        _warn_abi(path, found)
        return None  # stale build: its structs and symbols may not match alkalichi.native's
    else:
        _declare(lib)
    if lib.ak_metal_device_count() > 0 and _bind_cpu(lib):
        return lib
    else:
        return None


def available() -> bool:
    """True iff the Metal library is built, loads, matches ABI_VERSION, sees a device and has the CPU library."""
    return _load() is not None


def _library() -> ctypes.CDLL:
    """The loaded Metal library; RuntimeError if it is not available."""
    lib = _load()
    if lib is None:
        raise RuntimeError("Metal extension not built or no Metal device")
    else:
        return lib


def _context(n_threads: int = native.N_THREADS, state=np.float64) -> native._Context:
    """ak_context of the Metal calls: host memory, the state's precision (the device copies are the library's)."""
    return native._Context(
        None, native.AK_HOST, n_threads, native.PRECISIONS[np.dtype(state).name], 0.0
    )


def state_dtype(tolerance: float) -> type:
    """The dtype of `slab_solve`'s deviation at tolerance: float32 above DEVICE_MARGIN, else float64."""
    return np.float32 if tolerance > DEVICE_MARGIN else np.float64


class Start(NamedTuple):
    """A march start sum_k coefficients[k] arrays[k] that `slab_solve` forms class by class.

    Each class's start is summed in float64 into the device's float32 buffer as the class is
    solved (ak_metal_slab_solve_from): no start array, no pass before the solve.
    """

    coefficients: tuple[float, ...]
    arrays: tuple


def combine(coefficients: tuple[float, ...], arrays: tuple) -> Start:
    """The `Start` sum_k coefficients[k] arrays[k], formed by `slab_solve` (native.combine's role)."""
    return Start(tuple(coefficients), tuple(arrays))


def configure(
    overlap: bool = True,
    check_threads: int = 0,
    inner_scale: float = 1.0,
    lanes: int = GRID_LANES,
    host_check: bool = False,
) -> None:
    """Set the process-wide options of the Metal solve (ak_metal_configure).

    Args:
        overlap: Check class v on the CPU while the GPU solves v + 1; False checks after each class.
        check_threads: Threads of the float64 check; 0 uses each call's n_threads.
        inner_scale: The float32 stopping tolerance over the tolerance, >= 1; above 1 the float32
            solve stops early and the float64 check sends classes to refinement (tests).
        lanes: Classes solved at once, each by its own host thread so that one's round trip hides
            behind another's GPU work, 1 to LANES; GRID_LANES (the default) takes 4 up to a class
            vector length g P of 506341, 3 up to 2026471, else 2: the fastest of 2 to 4 measured
            on the M3 Max at g P = 253065, 1013105 and 4053465 (windows of 128^2, 256^2 and 512^2
            at 5 ground states), the bounds being their geometric means (native/metal/solve.cpp
            GRID_LANES). Never more than the velocity classes; overlap=False uses
            1. Each lane holds its own Krylov basis and transform box on the device.
        host_check: Check every class in float64 on the CPU (the residual is then certified); False
            accepts a class on the device when the float32 residual its GMRES ended on (formed
            from its Krylov basis, or the operator's) plus the measured margin (1e-6;
            native/metal/solve.cpp DEVICE_MARGIN; measured, not rigorous) is within the tolerance,
            and reports that sum as its residual.

    Raises:
        RuntimeError: If the library is not available or rejects the options (AK_E_SHAPE for
            inner_scale < 1, check_threads < 0 or lanes outside 0 to LANES).
    """
    options = Options(int(overlap), check_threads, inner_scale, lanes, int(host_check))
    native._check_status(
        "ak_metal_configure", _library().ak_metal_configure(ctypes.pointer(options))
    )


def slab_stats(slab_id: int) -> Stats:
    """Costs of a Metal slab's last solve (ak_metal_slab_stats): round trips, checks, refinements, ms, MB.

    Raises:
        RuntimeError: If the library is not available or the slab is unknown (AK_E_PLAN).
    """
    stats = Stats()
    native._check_status(
        "ak_metal_slab_stats",
        _library().ak_metal_slab_stats(slab_id, ctypes.pointer(stats)),
    )
    return stats


def _check_even(multiplier: np.ndarray) -> None:
    """Raise ValueError unless the rfft2 multiplier [Bx, By // 2 + 1] is even, m(-k) = m(k)."""
    mirror = (-np.arange(multiplier.shape[0])) % multiplier.shape[0]
    if not np.array_equal(multiplier, multiplier[mirror]):
        raise ValueError(
            "the Metal slab needs an even multiplier, m(-kx, ky) = m(kx, ky), as kernel_multiplier's"
        )
    else:
        pass


def slab_create(
    mask,
    multiplier,
    rate: float,
    nodes,
    generator,
    outside,
    window_shape: tuple[int, int],
    offset: tuple[int, int],
) -> int:
    """Create the operator A M y of one plane slab medium on the GPU (ak_slab_create).

    Args are those of native.slab_create; the multiplier must be even, m(-k) = m(k), as
    kernel_multiplier's.

    Returns:
        The slab id of the Metal library; free it with `slab_destroy`.

    Raises:
        ValueError: If the arrays' shapes do not fit together or the multiplier is not even.
        RuntimeError: If the library is not available, or ak_slab_create fails (status named).
    """
    even = np.asarray(multiplier, dtype=np.float64)
    _check_even(even)
    return native._create_slab(
        _library(),
        _SLABS,
        (mask, even, rate, nodes, generator, outside, window_shape, offset),
    )


def slab_shape(slab_id: int) -> native._SlabShape:
    """Shapes of a live Metal slab; ValueError for an unknown id."""
    return native._registered_shape(_SLABS, slab_id)


def slab_prepare(slab_id: int, tau: float, intensity) -> None:
    """Set the dwell time and the node interpolation of a Metal slab (ak_slab_prepare), as native.slab_prepare."""
    native._prepare_slab(
        native._SlabCall(_library(), _context(), slab_id),
        slab_shape(slab_id).window_shape,
        tau,
        intensity,
    )


def slab_interpolation(slab_id: int) -> tuple[np.ndarray, np.ndarray]:
    """The window's interpolation of a Metal slab's last prepare or solve, as native.slab_interpolation."""
    return native._slab_interpolation(
        _library(), slab_shape(slab_id).window_shape, slab_id, native._check_status
    )


def slab_apply(
    slab_id: int, velocity: int, packed, n_threads: int = native.N_THREADS
) -> tuple[np.ndarray, np.ndarray]:
    """A M y of one velocity class in float32 on the GPU, y and the result float64 on the host.

    Args:
        slab_id: From `slab_create`, after `slab_prepare`.
        velocity: Class index v.
        packed: y packed on the mask [g, P] (native.pack).
        n_threads: Host threads of the float32 conversions.

    Returns:
        A M y packed [g, P] (float32 rounding, about 4e-7 of its maximum), and the stage ms:
        [0] the GPU ms of the whole operator, [1] and [2] 0.

    Raises:
        ValueError: If the slab is unknown or packed is not [g, P].
        RuntimeError: If ak_slab_apply fails (status named).
    """
    shape = slab_shape(slab_id)
    y = np.require(packed, dtype=np.float64, requirements=native.HOST_LAYOUT)
    native._check_packed((shape.n_ground, shape.pixels), y.shape)
    out = np.empty_like(y)
    stage_ms = native._apply_slab(
        _library(),
        _context(n_threads),
        slab_id,
        velocity,
        y.ctypes.data,
        out.ctypes.data,
    )
    return out, stage_ms


def _terms(initial, state) -> list[np.ndarray]:
    """The host arrays of a `slab_solve` initial (none, itself, or a Start's), of dtype state.

    Raises:
        ValueError: If a Start's counts or shapes do not fit native.combine's.
    """
    if initial is None:
        return []
    elif isinstance(initial, Start):
        terms = [
            np.require(a, dtype=state, requirements=native.HOST_LAYOUT)
            for a in initial.arrays
        ]
        native._check_combine(len(initial.coefficients), [t.shape for t in terms])
        return terms
    else:
        return [np.require(initial, dtype=state, requirements=native.HOST_LAYOUT)]


def _solve_from(
    call: native._SlabCall,
    problem: native._SlabProblem,
    coefficients: tuple[float, ...],
    terms: list[np.ndarray],
    outputs: tuple[np.ndarray, np.ndarray],
) -> native._SlabReport:
    """ak_metal_slab_solve_from of call from sum_k coefficients[k] terms[k] into (deviation, chi).

    Raises:
        RuntimeError: From call.check if it fails.
    """
    deviation, chi = outputs
    pointers, weights = native._combine_terms(
        coefficients, [t.ctypes.data for t in terms]
    )
    report = native._SlabReport()
    status = call.lib.ak_metal_slab_solve_from(
        call.slab_id,
        ctypes.pointer(call.context),
        ctypes.pointer(problem),
        pointers,
        weights,
        len(terms),
        deviation.ctypes.data,
        chi.ctypes.data,
        ctypes.pointer(report),
    )
    call.check("ak_metal_slab_solve_from", int(status))
    return report


def slab_solve(
    slab_id: int,
    intensity,
    thermal,
    readout,
    trace,
    tolerance: float,
    restart: int,
    max_restarts: int,
    initial=None,
    n_threads: int = native.N_THREADS,
    *,
    overwrite: bool = False,
) -> native.SlabSolution:
    """Solve every velocity class of a plane slab on the GPU, accepted or checked, and read chi out.

    Args are those of native.slab_solve (ak_slab_solve of the Metal library); the arrays stay
    on the host. n_threads drives the host passes and the float64 checks. initial may also be a
    `Start`, whose arrays are never written. The initial (a Start's arrays) and the returned
    deviation are `state_dtype(tolerance)` (an initial of another dtype is converted first, then
    never overwritten).

    Returns:
        The SlabSolution: its residual is the largest class residual, at most the tolerance: the
        float64 |b - A delta| over the reference tau |m (S - S0) p_th| (as native's) of a class
        checked on the CPU, the float32 one GMRES ended on plus the measured margin (1e-6; not
        a rigorous bound) of a class accepted on the device (`configure`
        host_check=True checks every class);
        operator_calls the float32 GPU applications (the float64 ones are `slab_stats`.checks),
        stage_ms as in native/include/alkalichi/metal.h.

    Raises:
        ValueError, RuntimeError: As native.slab_solve.
        RuntimeError: If a checked class's float64 residual still exceeds the tolerance after REFINEMENTS
            correction solves; the message names the class and its residual.
    """
    shape = slab_shape(slab_id)
    state = state_dtype(tolerance)
    terms = _terms(initial, state)
    start = terms[0] if len(terms) == 1 and not isinstance(initial, Start) else None
    problem = native._slab_problem(
        shape,
        terms[0].shape if terms else None,
        (intensity, thermal, readout, trace),
        (tolerance, restart, max_restarts),
    )
    deviation = native._solution_buffer(shape, start, overwrite, state)
    chi = np.empty(shape.window_shape, dtype=np.complex128)
    call = native._SlabCall(_library(), _context(n_threads, state), slab_id)
    if isinstance(initial, Start):
        report = _solve_from(
            call, problem.struct, initial.coefficients, terms, (deviation, chi)
        )
    else:
        report = native._solve_slab(
            call,
            problem.struct,
            None if start is None else start.ctypes.data,
            deviation.ctypes.data,
            chi.ctypes.data,
        )
    if not report.residual <= tolerance:
        stats = slab_stats(slab_id)
        raise RuntimeError(
            f"Metal slab solve not certified: class {stats.worst_class} keeps a float64 residual "
            f"{report.residual:.3e} > tolerance {tolerance:.1e} after {REFINEMENTS} refinements"
        )
    else:
        return native._slab_solution(chi, deviation, report)


def slab_fine_chi(
    slab_id: int,
    intensity,
    factors: tuple[int, int],
    runs,
    thermal,
    readout,
    trace,
    deviation,
    n_threads: int = native.N_THREADS,
) -> np.ndarray:
    """`native.slab_fine_chi` on the GPU: the fine readout in float32, chi in complex128.

    The host narrows the deviation of the window's stencil rows and columns and the fine
    intensity to float32; the device interpolates the deviation to each fine pixel and reads out
    the change of chi from the thermal populations at the pixel's lower table node (node tables
    formed in float64), which the host adds back in float64 (alkalichi/metal.h).

    Args:
        slab_id: From `slab_create`; it need not be prepared.
        intensity: I on the fine window [fx Wx, fy Wy], W/m^2.
        factors: (fx, fy) >= 1, fine pixels per window pixel along x and y.
        runs: The fine mask [fx Wx, 2]: fine columns [start, end) of each fine row in the cell.
        thermal: p_th [g].
        readout: Readout vectors at the table nodes [n_nodes, V, g], complex.
        trace: Trace vectors at the table nodes [n_nodes, V, g].
        deviation: The slab's deviation packed [V, g, P] (`slab_solve`), float32 or float64
            (any other dtype is taken as float64).
        n_threads: Host threads of the conversions; clamped to [1, the pool's].

    Returns:
        chi [fx Wx, fy Wy], complex128.

    Raises:
        ValueError: If the slab is unknown, a factor is below 1 or an array does not fit.
        RuntimeError: If ak_slab_fine_chi fails (status named), e.g. a run outside the fine row.
    """
    state = np.float32 if np.asarray(deviation).dtype == np.float32 else np.float64
    deviation = np.require(deviation, dtype=state, requirements=native.HOST_LAYOUT)
    fine, kept = native._slab_fine(
        slab_shape(slab_id),
        factors,
        (intensity, runs, thermal, readout, trace),
        deviation,
    )
    chi = np.empty(kept[0].shape, dtype=np.complex128)
    status = int(
        _library().ak_slab_fine_chi(
            slab_id,
            ctypes.pointer(_context(n_threads, state)),
            ctypes.pointer(fine),
            deviation.ctypes.data,
            chi.ctypes.data,
        )
    )
    native._check_status("ak_slab_fine_chi", status)
    return chi


def slab_destroy(slab_id: int) -> int:
    """Destroy a Metal slab (and its CPU check slabs) and drop its shapes; returns the ak_status."""
    return native._destroy_slab(_library(), _SLABS, slab_id)
