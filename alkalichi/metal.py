"""Metal backend of the tier-2 plane slab solve: the library _alkalichi_metal, float32 on the GPU.

The library (native/metal) is built on Apple by default (``ALKALICHI_METAL=0 uv sync`` leaves it
out). Each class is solved by restarted GMRES in float32 on the GPU. A class whose float32
residual (the one GMRES ended on: formed from its Krylov basis, or the operator's) plus a measured
margin (native/cpu/gmres_control.h DEVICE_MARGIN, 2e-6) is within the tolerance is accepted there and
reports that sum: a measured bound, not a rigorous one, which holds only as far as the measured
cases reach (benchmarks/profiles/2026-12-03-metal-solve.md). Any other class, and
every class with ``configure(host_check=True)``, has its residual b - A delta formed in float64
on the CPU through the native library's slab (overlapped with the GPU's next class) and gets up
to REFINEMENTS correction solves; it reports that float64 residual, and `slab_solve` raises if
it stays above the tolerance (no RESIDUAL_SLACK). At a tolerance of DEVICE_MARGIN or less, a class
with a start has the float64 residual r of that start formed first and is solved once in float32
for its correction. A corrected float64 state is accepted when the correction's float32 residual
plus that margin times max(1, |e|), e the correction of unit right-hand side, times |r|, is within
the tolerance: one float64 application a class for a start close enough, else the class is checked
and corrected again. `available()` is False without the library, without the native library (it
supplies the float64 check), without a Metal device, or for another ABI version; chi_map and
chi_maps pick it for method=None (nonlocal_chi._default_method). The slab functions mirror
alkalichi.native's solve path (create, solve, fine readout, destroy), with their own slab ids; every
array is a host array, float64 as native's, but the deviation (the state): float32 at a tolerance
above DEVICE_MARGIN (`state_dtype`), where the solution is the device's float32 one. `combine` gives
a lazy march start that `slab_solve` sums class by class. `slab_fine_chi` reads chi out on a finer
grid in float32 on the GPU (within 3.8e-7 of max|chi - chi_zero| of native.slab_fine_chi on the same
deviation, as measured). `slab_solve_device` and `slab_fine_chi_device` take the per-slab arrays in
caller-owned `MetalBuffer` objects (shared MTLBuffers) instead of host arrays; the table arrays stay
host arrays.
"""

import ctypes
import functools
import warnings
from typing import NamedTuple

import numpy as np

from alkalichi import native

LIBRARY = "_alkalichi_metal"  # CMake target of native/metal, PREFIX ""
REFINEMENTS = 3  # AK_METAL_REFINEMENTS in native/include/alkalichi/metal.h: correction solves per class
LANES = 4  # AK_METAL_LANES in native/include/alkalichi/metal.h: classes solved at once at most
GRID_LANES = 0  # ak_metal_options.lanes: the lanes by the grid (metal.h)
DEVICE_MARGIN = 2e-6  # native/cpu/gmres_control.h DEVICE_MARGIN: above it the 1.64e-6 at most that r64 - r32 reaches at 10 ground states (1.22 times under it, 2280 one- and two-beam classes, 2026-12-05-chi-maps.md "Device margin at g = 10") leaves the tolerance reachable, so the state is float32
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


class _MetalBuffer(ctypes.Structure):
    """Mirror of ak_metal_buffer in native/include/alkalichi/metal.h: a shared MTLBuffer handle."""

    _fields_ = [("buffer", ctypes.c_void_p)]


class Options(ctypes.Structure):
    """Mirror of ak_metal_options (metal.h): process-wide settings of the Metal solve.

    Attributes:
        overlap: 1 checks class v on the CPU while the GPU solves v + 1; 0 checks after each class.
        check_threads: Threads of the float64 check; 0 uses the call's n_threads.
        inner_scale: The float32 stopping tolerance over the tolerance, >= 1 (> 1 forces
            refinements; the corrections do not take it).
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
    """Mirror of ak_metal_stats (metal.h): costs of a slab's last solve.

    `checks` counts the float64 operator applications, `refinements` the correction solves of
    classes that failed their check.
    """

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
    lib.ak_metal_buffer_create.argtypes = (ctypes.c_int64, ctypes.POINTER(_MetalBuffer))
    lib.ak_metal_buffer_create.restype = ctypes.c_int
    lib.ak_metal_buffer_release.argtypes = (ctypes.POINTER(_MetalBuffer),)
    lib.ak_metal_buffer_release.restype = ctypes.c_int
    lib.ak_metal_buffer_ptr.argtypes = (ctypes.POINTER(_MetalBuffer),)
    lib.ak_metal_buffer_ptr.restype = ctypes.c_void_p
    lib.ak_metal_buffer_copy_from_host.argtypes = (
        ctypes.POINTER(_MetalBuffer),
        ctypes.c_void_p,
        ctypes.c_int64,
    )
    lib.ak_metal_buffer_copy_from_host.restype = ctypes.c_int
    lib.ak_metal_buffer_copy_to_host.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(_MetalBuffer),
        ctypes.c_int64,
    )
    lib.ak_metal_buffer_copy_to_host.restype = ctypes.c_int
    lib.ak_slab_solve_device.argtypes = (
        ctypes.c_int64,
        ctypes.POINTER(native._Context),
        ctypes.POINTER(native._SlabProblem),
        ctypes.POINTER(_MetalBuffer),
        ctypes.POINTER(_MetalBuffer),
        ctypes.POINTER(_MetalBuffer),
        ctypes.POINTER(native._SlabReport),
    )
    lib.ak_slab_solve_device.restype = ctypes.c_int
    lib.ak_slab_fine_chi_device.argtypes = (
        ctypes.c_int64,
        ctypes.POINTER(native._Context),
        ctypes.POINTER(native._SlabFine),
        ctypes.POINTER(_MetalBuffer),
        ctypes.POINTER(_MetalBuffer),
    )
    lib.ak_slab_fine_chi_device.restype = ctypes.c_int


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
        native._warn_abi(
            "Metal library",
            path,
            found,
            "method 'metal' is unavailable",
            "uv sync --reinstall-package alkalichi",
        )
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


class MetalBuffer:
    """A caller-owned shared MTLBuffer (ak_metal_buffer_*): host-visible, filled in place by the device calls.

    The buffer's contents are unified memory, so `slab_solve_device` / `slab_fine_chi_device`
    read and write them without a copy; `ptr` is the address `problem->intensity` /
    `fine->intensity` takes. Use as a context manager or release explicitly; a released buffer
    is not reused.
    """

    def __init__(self, nbytes: int):
        if nbytes <= 0:
            raise ValueError(f"MetalBuffer nbytes must be positive, got {nbytes}")
        self._handle = _MetalBuffer()
        native._check_status(
            "ak_metal_buffer_create",
            _library().ak_metal_buffer_create(
                int(nbytes), ctypes.pointer(self._handle)
            ),
        )
        self._nbytes = int(nbytes)
        self._released = False

    @property
    def nbytes(self) -> int:
        """The buffer's size in bytes, as created."""
        return self._nbytes

    @property
    def ptr(self) -> int:
        """The contents address (ak_metal_buffer_ptr); RuntimeError if released or unknown."""
        if self._released:
            raise RuntimeError("MetalBuffer is released")
        address = _library().ak_metal_buffer_ptr(ctypes.pointer(self._handle))
        if address is None:
            raise RuntimeError("MetalBuffer handle is not registered")
        return int(address)

    def copy_from_host(self, array) -> None:
        """Copy a C-contiguous host array of exactly `nbytes` into the buffer."""
        array = np.ascontiguousarray(array)
        if array.nbytes != self._nbytes:
            raise ValueError(
                f"array has {array.nbytes} bytes, buffer has {self._nbytes}"
            )
        native._check_status(
            "ak_metal_buffer_copy_from_host",
            _library().ak_metal_buffer_copy_from_host(
                ctypes.pointer(self._handle), array.ctypes.data, array.nbytes
            ),
        )

    def copy_to_host(self, dtype, shape) -> np.ndarray:
        """Read the buffer into a new array of `dtype` and `shape` (whose nbytes must match)."""
        array = np.empty(shape, dtype=dtype)
        if array.nbytes != self._nbytes:
            raise ValueError(
                f"array has {array.nbytes} bytes, buffer has {self._nbytes}"
            )
        native._check_status(
            "ak_metal_buffer_copy_to_host",
            _library().ak_metal_buffer_copy_to_host(
                array.ctypes.data, ctypes.pointer(self._handle), array.nbytes
            ),
        )
        return array

    def release(self) -> None:
        """Release the buffer (idempotent); the handle is cleared."""
        if not self._released:
            native._check_status(
                "ak_metal_buffer_release",
                _library().ak_metal_buffer_release(ctypes.pointer(self._handle)),
            )
            self._released = True

    def __enter__(self) -> "MetalBuffer":
        """Enter the context, returning the buffer."""
        return self

    def __exit__(self, *exc) -> None:
        """Exit the context, releasing the buffer; a release error does not mask an in-flight one."""
        try:
            self.release()
        except Exception:
            if not exc[0]:
                raise

    def __del__(self):
        """Best-effort release of a forgotten buffer (the registry entry would otherwise leak)."""
        try:
            self.release()
        except Exception:
            pass


class DeviceSlabSolution(NamedTuple):
    """Result of `slab_solve_device`: `native.SlabSolution` without chi and deviation, which stay in the caller's buffers."""

    residual: float
    tau: float
    operator_calls: int
    formed_classes: int
    checked_classes: int
    sweep_bytes: int
    stage_ms: np.ndarray


def _check_device_buffer(buffer, nbytes: int, name: str) -> None:
    """Raise TypeError / ValueError unless `buffer` is a MetalBuffer of at least `nbytes` bytes."""
    if not isinstance(buffer, MetalBuffer):
        raise TypeError(f"{name} must be a MetalBuffer, got {type(buffer).__name__}")
    if buffer.nbytes < nbytes:
        raise ValueError(f"{name} has {buffer.nbytes} bytes, the slab needs {nbytes}")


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
            vector length g P of 506341, 3 up to 2026471, else 2: the fastest of 2 to 4 measured on
            the M3 Max at g P = 253065, 1013105 and 4053465 (windows of 128^2, 256^2 and 512^2 at 5
            ground states), the bounds being their geometric means (native/metal/solve.cpp
            GRID_LANES). Above 2026471 a cold start or a single initial takes 1, faster than 2 at
            512^2 (but 2 for a single initial at a tolerance of 2e-6 or less with a float64 state
            and no host_check, where no class starts from another). From either, each class starts
            from the ones solved before it on its lane, so there the lanes change the solution
            within the tolerance; from a `Start` of 2 arrays or more they do not. Never more than
            the velocity classes; overlap=False uses 1. Each lane holds its own Krylov basis and
            transform box on the device.
        host_check: Check every class in float64 on the CPU (the residual is then certified); False
            accepts a class on the device when the float32 residual its GMRES ended on (formed
            from its Krylov basis, or the operator's) plus the measured margin (2e-6;
            native/cpu/gmres_control.h DEVICE_MARGIN; measured, not rigorous) is within the tolerance,
            and reports that sum as its residual; and a correction of a float64 state when the
            same sum, the margin times max(1, |e|) for a correction |r| e, times the float64
            residual |r| it corrects is. A radial slab, always checked in float64, raises
            RuntimeError (AK_E_SHAPE) while this is set.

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


def slab_create(
    mask,
    multiplier,
    rate: float,
    nodes,
    generator,
    outside,
    window_shape: tuple[int, int],
    offset: tuple[int, int],
    *,
    defect_nodes=None,
    convolution=None,
    weight=None,
    block=0,
    n_base=0,
) -> int:
    """Create the operator A M y of one slab medium on the GPU (ak_slab_create).

    Args are those of native.slab_create; a plane slab's multiplier must be even, m(-k) = m(k),
    as kernel_multiplier's. A radial slab (a convolution, multiplier None) needs leaves of a
    multiple of 64 pixels and g * block <= 2048 (else AK_E_SHAPE).

    Returns:
        The slab id of the Metal library; free it with `slab_destroy`.

    Raises:
        ValueError: If the arrays' shapes do not fit together, the multiplier is not even or
            n_base < 0.
        RuntimeError: If the library is not available, or ak_slab_create fails (status named).
    """
    if multiplier is not None:
        multiplier = np.asarray(multiplier, dtype=np.float64)
        native._check_even(multiplier, "Metal")
    return native._create_slab(
        _library(),
        _SLABS,
        (mask, multiplier, rate, nodes, generator, outside, window_shape, offset),
        defect_nodes=defect_nodes,
        convolution=convolution,
        weight=weight,
        block=block,
        n_base=n_base,
    )


def slab_set_tables(slab_id: int, generator, nodes) -> None:
    """Replace S at given nodes of a live Metal slab and its float32 copy (native.slab_set_tables)."""
    native._set_tables(_library(), _SLABS, slab_id, generator, nodes)


def slab_shape(slab_id: int) -> native._SlabShape:
    """Shapes of a live Metal slab; ValueError for an unknown id."""
    return native._registered_shape(_SLABS, slab_id)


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


def _check_certified(slab_id: int, report, tolerance: float) -> None:
    """Raise RuntimeError unless the float64 residual of report is within tolerance."""
    if not report.residual <= tolerance:
        stats = slab_stats(slab_id)
        raise RuntimeError(
            f"Metal slab solve not certified: class {stats.worst_class} keeps a residual "
            f"{report.residual:.3e} > tolerance {tolerance:.1e} (float64, after {REFINEMENTS} refinements)"
        )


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
    """Solve every velocity class of a slab on the GPU, accepted or checked, and read chi out.

    Args are those of native.slab_solve (ak_slab_solve of the Metal library); the arrays stay
    on the host. n_threads drives the host passes and the float64 checks. initial may also be a
    `Start`, whose arrays are never written. The initial (a Start's arrays) and the returned
    deviation are `state_dtype(tolerance)` (an initial of another dtype is converted first, then
    never overwritten).

    Returns:
        The SlabSolution: its residual is the largest class residual, at most the tolerance: the
        float64 |b - A delta| over the reference tau |m (S - S0) p_th| (as native's) of a class
        checked on the CPU (every class of a radial slab), the float32 one GMRES ended on plus
        the measured margin (2e-6; not a rigorous bound) of a plane class accepted on the device,
        or the same sum, the margin times max(1, |e|) for a correction |r| e, times the float64
        residual |r| a correction started from (`configure` host_check=True checks every plane
        class);
        operator_calls the float32 GPU applications (the float64 ones are `slab_stats`.checks),
        stage_ms as in native/include/alkalichi/metal.h.

    Raises:
        ValueError, RuntimeError: As native.slab_solve.
        RuntimeError: If a class's float64 residual still exceeds the tolerance after REFINEMENTS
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
    readouts = problem.arrays[2].shape[: -len(shape.node_shape) - 2]  # () or (R,)
    chi = np.empty((*readouts, *shape.window_shape), dtype=np.complex128)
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
    _check_certified(slab_id, report, tolerance)
    return native._slab_solution(chi, deviation, report)


def slab_solve_device(
    slab_id: int,
    intensity: MetalBuffer,
    thermal,
    readout,
    trace,
    tolerance: float,
    restart: int,
    max_restarts: int,
    initial: MetalBuffer | None = None,
    *,
    deviation: MetalBuffer,
    chi: MetalBuffer,
    n_threads: int = native.N_THREADS,
) -> DeviceSlabSolution:
    """`slab_solve` with intensity, initial, deviation and chi in device buffers (ak_slab_solve_device).

    The caller allocates the buffers once and reuses them; intensity (float64) is copied in and
    deviation (the state's precision) and chi (complex128) are filled in place. Plane slabs only.
    thermal, readout and trace stay host arrays, as in `slab_solve`. `initial` is a single
    device deviation buffer (None is a cold start); a `Start` is not taken.

    Returns:
        The DeviceSlabSolution: chi and deviation stay in the caller's buffers, read back with
        `MetalBuffer.copy_to_host`.

    Raises:
        ValueError: If a buffer's size does not fit the slab.
        RuntimeError: If ak_slab_solve_device fails (status named), or a class's float64 residual
            still exceeds the tolerance after REFINEMENTS correction solves.
    """
    shape = slab_shape(slab_id)
    state = state_dtype(tolerance)
    _check_device_buffer(
        intensity,
        np.dtype(np.float64).itemsize * int(np.prod(shape.intensity_shape)),
        "intensity",
    )
    if initial is not None:
        _check_device_buffer(
            initial,
            np.dtype(state).itemsize * shape.n_velocity * shape.n_ground * shape.pixels,
            "initial",
        )
    problem = native._slab_problem(
        shape,
        None,
        (np.empty(shape.intensity_shape, dtype=np.float64), thermal, readout, trace),
        (tolerance, restart, max_restarts),
    )
    problem.struct.intensity = intensity.ptr
    _check_device_buffer(
        deviation,
        np.dtype(state).itemsize * shape.n_velocity * shape.n_ground * shape.pixels,
        "deviation",
    )
    _check_device_buffer(
        chi,
        np.dtype(np.complex128).itemsize
        * problem.struct.n_readouts
        * shape.window_shape[0]
        * shape.window_shape[1],
        "chi",
    )
    report = native._SlabReport()
    status = int(
        _library().ak_slab_solve_device(
            slab_id,
            ctypes.pointer(_context(n_threads, state)),
            ctypes.pointer(problem.struct),
            None if initial is None else ctypes.pointer(initial._handle),
            ctypes.pointer(deviation._handle),
            ctypes.pointer(chi._handle),
            ctypes.pointer(report),
        )
    )
    native._check_status("ak_slab_solve_device", status)
    _check_certified(slab_id, report, tolerance)
    return DeviceSlabSolution(
        float(report.residual),
        float(report.tau),
        int(report.operator_calls),
        int(report.formed_classes),
        int(report.checked_classes),
        int(report.sweep_bytes),
        np.array(report.stage_ms),
    )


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
    *,
    window: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """`native.slab_fine_chi` on the GPU: the fine readout in float32, chi in complex128.

    The host narrows the deviation of the window's stencil rows and columns and the fine
    intensity to float32; the device interpolates the deviation to each fine pixel and reads out
    the change of chi from the thermal populations at the pixel's lower table node (node tables
    formed in float64), which the host adds back in float64 (alkalichi/metal.h).

    Args:
        slab_id: From `slab_create`; it need not be prepared.
        intensity: I on the fine window [fx Wx, fy Wy], W/m^2; [2, fx Wx, fy Wy] (I_f, I_d)
            for a slab of two intensity axes, [8, fx Wx, fy Wy] for one of listed nodes (as
            native.slab_fine_chi).
        factors: (fx, fy) >= 1, fine pixels per window pixel along x and y.
        runs: The fine mask [fx Wx, 2]: fine columns [start, end) of each fine row in the cell.
        thermal: p_th [g].
        readout: Readout vectors at the table nodes [node axes..., V, g], complex, or R tables
            [R, node axes..., V, g] (as native.slab_fine_chi).
        trace: Trace vectors at the table nodes [node axes..., V, g].
        deviation: The slab's deviation packed [V, g, P] (`slab_solve`), float32 or float64
            (any other dtype is taken as float64).
        n_threads: Host threads of the conversions; clamped to [1, the pool's].
        window: As native.slab_fine_chi.

    Returns:
        chi [fx Wx, fy Wy], or [R, fx Wx, fy Wy] for R tables, complex128.

    Raises:
        ValueError: If the slab is unknown, a factor is below 1 or an array does not fit.
        RuntimeError: If ak_slab_fine_chi fails (status named), e.g. a run outside the fine row.
    """
    state = np.float32 if np.asarray(deviation).dtype == np.float32 else np.float64
    deviation = np.require(deviation, dtype=state, requirements=native.HOST_LAYOUT)
    shape = slab_shape(slab_id)
    fine, _kept, chi_shape = native._slab_fine(
        shape, factors, (intensity, runs, thermal, readout, trace), deviation, window
    )  # _kept holds what fine points to until return
    chi = np.empty(chi_shape, dtype=np.complex128)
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


def slab_fine_chi_device(
    slab_id: int,
    intensity: MetalBuffer,
    factors: tuple[int, int],
    runs,
    thermal,
    readout,
    trace,
    deviation: MetalBuffer,
    chi: MetalBuffer,
    n_threads: int = native.N_THREADS,
) -> None:
    """`slab_fine_chi` with intensity, deviation and chi in device buffers (ak_slab_fine_chi_device).

    The deviation's state precision is inferred from its buffer size (float32 or float64), as
    `slab_fine_chi` infers it from the deviation's dtype. Plane slabs only; runs, thermal,
    readout and trace stay host arrays.

    Raises:
        ValueError: If a buffer's size does not fit the slab.
        RuntimeError: If ak_slab_fine_chi_device fails (status named).
    """
    shape = slab_shape(slab_id)
    fine_shape = native._fine_shape(shape, factors, None)
    _check_device_buffer(
        intensity, np.dtype(np.float64).itemsize * int(np.prod(fine_shape)), "intensity"
    )
    if not isinstance(deviation, MetalBuffer):
        raise TypeError(
            f"deviation must be a MetalBuffer, got {type(deviation).__name__}"
        )
    packed = shape.n_velocity * shape.n_ground * shape.pixels
    if deviation.nbytes == np.dtype(np.float32).itemsize * packed:
        state = np.float32
    elif deviation.nbytes == np.dtype(np.float64).itemsize * packed:
        state = np.float64
    else:
        raise ValueError(
            f"deviation has {deviation.nbytes} bytes, the slab needs "
            f"{np.dtype(np.float32).itemsize * packed} (float32) or "
            f"{np.dtype(np.float64).itemsize * packed} (float64)"
        )
    fine, _kept, chi_shape = native._slab_fine(
        shape,
        factors,
        (np.empty(fine_shape, dtype=np.float64), runs, thermal, readout, trace),
        np.empty((shape.n_velocity, shape.n_ground, shape.pixels), dtype=state),
        None,
    )
    fine.intensity = intensity.ptr
    _check_device_buffer(
        chi,
        np.dtype(np.complex128).itemsize * int(np.prod(chi_shape)),
        "chi",
    )
    status = int(
        _library().ak_slab_fine_chi_device(
            slab_id,
            ctypes.pointer(_context(n_threads, state)),
            ctypes.pointer(fine),
            ctypes.pointer(deviation._handle),
            ctypes.pointer(chi._handle),
        )
    )
    native._check_status("ak_slab_fine_chi_device", status)


def slab_destroy(slab_id: int) -> int:
    """Destroy a Metal slab (and its CPU check slabs) and drop its shapes; returns the ak_status."""
    return native._destroy_slab(_library(), _SLABS, slab_id)
