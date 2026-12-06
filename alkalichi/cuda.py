"""CUDA backend of the tier-2 plane slab solve: the optional library _alkalichi_cuda.

The library (native/cuda) is built only on request: ``ALKALICHI_CUDA=1 uv sync`` with the CUDA
toolkit (CUDACXX and CUDAHOSTCXX pick nvcc and its host compiler; CUDAARCHS defaults to the
build machine's GPU). Keep ALKALICHI_CUDA=1 (and CUDACXX, CUDAHOSTCXX) exported for every later
``uv run``, or use ``uv run --no-sync``: uv keys the build on ALKALICHI_CUDA and rebuilds without
the library when it is unset. `available()` is False without the library, without a CUDA device,
or for another ABI version; nothing selects it automatically (nonlocal_chi.chi_map method
"cuda"). The slab functions mirror alkalichi.native's, with their own slab ids. The solve's
deviation stays on the device as a `DeviceArray`: `np.asarray` copies it to the host,
`DeviceArray.from_host` uploads a host array. `slab_fine_chi` reads chi out on the device for
an intensity finer than the window, and `restrict` samples a device intensity to the window.
The solve runs in float32 with each class accepted
on a measured margin or certified in float64 ("mixed", the default of the global precision
float64, as the dense GPU solver's; `configure(certify=True)` certifies every class), in float32
alone ("float32", the default of the global precision float32), or in float64. The fine readout
follows the same solver name: float32 under "mixed" and "float32", float64 under "float64";
every other call is float64.
"""

import ctypes
import functools
import math
import weakref

import jax.numpy as jnp
import numpy as np

from alkalichi import native
from alkalichi.table import default_solver

LIBRARY = "_alkalichi_cuda"  # CMake target of native/cuda, PREFIX ""
AK_DEVICE = 3  # ak_memory AK_DEVICE in native/include/alkalichi/backend.h
TO_DEVICE = (
    1  # ak_cuda_copy direction in native/include/alkalichi/cuda.h: host to device
)
TO_HOST = 0  # ak_cuda_copy direction: device to host
AK_E_MEMORY = native.AK_STATUS_NAMES.index("AK_E_MEMORY")  # ak_status in backend.h
AK_E_CONVERGE = native.AK_STATUS_NAMES.index("AK_E_CONVERGE")  # ak_status in backend.h
SOLVER_PRECISIONS = {
    **native.PRECISIONS,
    "mixed": 2,
}  # slab_solve's solvers (steady.SOLVER_PRECISION names): ak_precision, AK_MIXED in backend.h
CUDA_ARRAY_INTERFACE = 3  # __cuda_array_interface__ version (numba.readthedocs.io)
DEVICE_INTENSITY = np.dtype(np.float64)  # what slab_solve reads from a device intensity
OUT_OF_MEMORY = (
    "out of GPU memory: start chi_map without the extrapolation history "
    "(state._replace(history=())), keep the default reflection-reduced pumping table "
    "(build_pumping_table(..., use_reflection=True)), or use a smaller window"
)  # the remedies of AK_E_MEMORY, largest saving first (docs/how-to/nonlocal-slab.md)

_SLABS: dict[int, native._SlabShape] = {}  # shapes of the live CUDA slabs, by id


class Options(ctypes.Structure):
    """Mirror of ak_cuda_options (cuda.h): process-wide settings of the CUDA solve.

    Attributes:
        certify: 1 forms every "mixed" class's residual in float64; 0 accepts a class on the
            device when its float32 residual is below the tolerance by the measured margin.
    """

    _fields_ = [("certify", ctypes.c_int32)]


def _declare(lib: ctypes.CDLL) -> None:
    """Set the ctypes signatures of the library's functions (alkalichi/cuda.h)."""
    native._declare_slab(lib)
    lib.ak_cuda_device_count.argtypes = ()
    lib.ak_cuda_device_count.restype = ctypes.c_int32
    lib.ak_cuda_alloc.argtypes = (ctypes.c_int64, ctypes.POINTER(ctypes.c_void_p))
    lib.ak_cuda_alloc.restype = ctypes.c_int
    lib.ak_cuda_free.argtypes = (ctypes.c_void_p,)
    lib.ak_cuda_free.restype = ctypes.c_int
    lib.ak_cuda_copy.argtypes = (
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int32,
    )
    lib.ak_cuda_copy.restype = ctypes.c_int
    lib.ak_cuda_combine.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int64,
    )
    lib.ak_cuda_combine.restype = ctypes.c_int
    lib.ak_cuda_configure.argtypes = (ctypes.POINTER(Options),)
    lib.ak_cuda_configure.restype = ctypes.c_int
    native._declare_fine_chi(lib)
    lib.ak_cuda_restrict.argtypes = (
        ctypes.POINTER(native._Context),
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    )
    lib.ak_cuda_restrict.restype = ctypes.c_int


@functools.cache
def _load() -> ctypes.CDLL | None:
    """The CUDA library, or None if it is not built, fails to load, has another ABI or sees no device."""
    path = native._library_path(LIBRARY)
    if path is None:
        return None
    try:
        lib = ctypes.CDLL(str(path))
    except OSError:  # no CUDA runtime or driver on this machine
        return None
    found = native._abi_version(lib, "ak_cuda_abi_version")
    if found != native.ABI_VERSION:
        native._warn_abi(
            "CUDA library",
            path,
            found,
            "method 'cuda' is unavailable",
            "ALKALICHI_CUDA=1 uv sync --reinstall-package alkalichi",
        )
        return None  # stale build: its structs and symbols may not match alkalichi.native's
    else:
        _declare(lib)
    return lib if lib.ak_cuda_device_count() > 0 else None


def available() -> bool:
    """True iff the CUDA library is built, loads, matches ABI_VERSION and sees a CUDA device."""
    return _load() is not None


def _library() -> ctypes.CDLL:
    """The loaded CUDA library; RuntimeError if it is not available."""
    lib = _load()
    if lib is None:
        raise RuntimeError("CUDA extension not built or no CUDA device")
    else:
        return lib


def _check(function: str, status: int) -> None:
    """Raise RuntimeError naming function unless status is AK_OK; out of memory names the remedies."""
    match status:
        case native.AK_OK:
            pass
        case _ if status == AK_E_MEMORY:
            raise RuntimeError(f"{function}: {OUT_OF_MEMORY}")
        case _ if status == AK_E_CONVERGE:
            raise RuntimeError(
                f"{function} did not converge: a velocity class stays above the tolerance after "
                "the float32 corrections of its float64 residual; loosen the tolerance or use "
                "method 'native' (cuda.slab_solve(solver='float64') solves in float64)"
            )
        case _:
            raise native._status_error(function, status)


def _free(address: int) -> None:
    """Free device memory of ak_cuda_alloc (a finalizer: errors are ignored)."""
    _library().ak_cuda_free(address)


class DeviceArray:
    """A C-contiguous float64 (or complex128) array in device memory, freed once unreachable.

    It owns its memory (one device allocation, freed when the array is collected or at
    interpreter exit): destroying the slab that filled it leaves it valid.

    Not copyable or picklable (copy, deepcopy and pickle raise TypeError): a copy would share the
    device memory without owning it. Copy it to the host with np.asarray first, or view it on the
    device through its __cuda_array_interface__ (cupy.asarray, torch.as_tensor, ...), which keeps
    it alive.

    Attributes:
        shape: The array's shape.
        dtype: float64, or complex128 (chi of a device intensity).
        address: Device address of the first element.
    """

    def __init__(self, shape: tuple[int, ...], dtype=np.float64) -> None:
        """Allocate an uninitialised array of shape.

        Args:
            shape: The array's shape.
            dtype: Its element type.

        Raises:
            RuntimeError: If the CUDA library is not available or ak_cuda_alloc fails (out of
                memory names the remedies).
        """
        self.shape = tuple(int(n) for n in shape)
        self.dtype = np.dtype(dtype)
        out = ctypes.c_void_p()
        _check(
            "ak_cuda_alloc",
            int(_library().ak_cuda_alloc(self.nbytes, ctypes.byref(out))),
        )
        self.address = int(out.value or 0)
        weakref.finalize(self, _free, self.address)

    @property
    def nbytes(self) -> int:
        """Bytes of the array."""
        return int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize

    @classmethod
    def from_host(cls, values) -> "DeviceArray":
        """A device copy of the host array values, as float64.

        Args:
            values: Any array-like.

        Returns:
            The new DeviceArray.

        Raises:
            RuntimeError: If the CUDA library is not available or the copy fails.
        """
        host = np.require(values, dtype=np.float64, requirements=native.HOST_LAYOUT)
        array = cls(host.shape)
        _check(
            "ak_cuda_copy",
            int(
                _library().ak_cuda_copy(
                    array.address, host.ctypes.data, array.nbytes, TO_DEVICE
                )
            ),
        )
        return array

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        """A host copy (np.asarray); ValueError for copy=False, as no host view exists."""
        if copy is False:
            raise ValueError("a DeviceArray has no host view; copy it with np.asarray")
        else:
            host = np.empty(self.shape, dtype=self.dtype)
        _check(
            "ak_cuda_copy",
            int(
                _library().ak_cuda_copy(
                    host.ctypes.data, self.address, self.nbytes, TO_HOST
                )
            ),
        )
        return host if dtype is None else host.astype(dtype, copy=False)

    def __jax_array__(self):
        """A JAX array of a host copy: jnp.asarray reads this before __cuda_array_interface__.

        shortcut: copies through the host even under a CUDA jaxlib; read the interface instead
        once JAX runs the slab on the GPU.
        """
        return jnp.asarray(self.__array__())

    @property
    def __cuda_array_interface__(self) -> dict:
        """CUDA array interface version 3: C-contiguous, writable, its work complete (no stream)."""
        return {
            "shape": self.shape,
            "typestr": self.dtype.str,
            "data": (self.address, False),
            "version": CUDA_ARRAY_INTERFACE,
            "strides": None,
            "stream": None,
        }

    def __reduce_ex__(self, protocol):
        """Refuse copy, deepcopy and pickle: a copy would share the device memory it frees."""
        raise TypeError(
            "a DeviceArray cannot be copied or pickled; copy it to the host with np.asarray first"
        )


def combine(
    coefficients: tuple[float, ...], arrays: tuple[DeviceArray, ...]
) -> DeviceArray:
    """sum_k coefficients[k] arrays[k] on the device, in one new array (ak_cuda_combine).

    Args:
        coefficients: One per array, at most native.COMBINE_MAX_TERMS.
        arrays: DeviceArrays of one shape.

    Returns:
        The combination, a new DeviceArray.

    Raises:
        ValueError: If the counts differ or are outside [1, native.COMBINE_MAX_TERMS], or the
            shapes differ.
        RuntimeError: If ak_cuda_combine fails (out of memory names the remedies).
    """
    native._check_combine(len(coefficients), [a.shape for a in arrays])
    out = DeviceArray(arrays[0].shape)
    pointers, weights = native._combine_terms(coefficients, [a.address for a in arrays])
    elements = out.nbytes // out.dtype.itemsize
    _check(
        "ak_cuda_combine",
        int(
            _library().ak_cuda_combine(
                out.address, pointers, weights, len(arrays), elements
            )
        ),
    )
    return out


def _context(
    precision: int = native.PRECISIONS["float64"], stream: int | None = None
) -> native._Context:
    """ak_context of the CUDA calls: device memory, a stream (None: legacy default), an ak_precision."""
    return native._Context(stream, AK_DEVICE, native.N_THREADS, precision, 0.0)


def on_device(array) -> bool:
    """True iff array is in device memory: it has a __cuda_array_interface__."""
    return hasattr(array, "__cuda_array_interface__")


def _device_window(array, window_shape: tuple[int, ...]) -> tuple[int, int | None]:
    """Address and stream of a device intensity (__cuda_array_interface__) of the window.

    The stream is the interface's: 1 the legacy default stream, 2 the per-thread one, else a
    cudaStream_t, None for none; ak_slab_solve runs on it, after the producer's work.

    Raises:
        ValueError: Unless the array is float64, C-contiguous, unmasked and of window_shape.
    """
    interface = array.__cuda_array_interface__
    shape = tuple(interface["shape"])
    strides = interface.get("strides")
    contiguous = strides is None or tuple(strides) == tuple(
        DEVICE_INTENSITY.itemsize * math.prod(window_shape[axis + 1 :])
        for axis in range(len(window_shape))
    )
    if (
        np.dtype(interface["typestr"]) != DEVICE_INTENSITY
        or shape != tuple(window_shape)
        or not contiguous
        or interface.get("mask") is not None
    ):
        raise ValueError(
            f"a device intensity must be float64, C-contiguous and unmasked, of the window's "
            f"shape {tuple(window_shape)}; got {interface['typestr']} {shape}, strides {strides}"
        )
    else:
        return int(interface["data"][0]), interface.get("stream")


def _solver_precision(solver: str | None) -> int:
    """ak_precision of a slab_solve solver; None follows the global precision ("mixed" or "float32").

    Raises:
        ValueError: If solver is not None and not in SOLVER_PRECISIONS.
    """
    name = default_solver("gpu") if solver is None else solver
    if name in SOLVER_PRECISIONS:
        return SOLVER_PRECISIONS[name]
    else:
        raise ValueError(f"unknown solver {name!r}; known: {tuple(SOLVER_PRECISIONS)}")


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
) -> int:
    """Create the operator A M y of one plane slab medium on the GPU (ak_slab_create).

    Args:
        mask: Cell mask [Bx, By], 0 or 1, one run of 1s per row.
        multiplier: Kernel multiplier on the rfft2 grid [Bx, By // 2 + 1], unnormalised; even,
            m(-k) = m(k), as kernel_multiplier's.
        rate: Velocity-randomising rate gamma_c, s^-1.
        nodes: Table intensities [n_nodes], W/m^2: 0, then increasing and finite
            (PumpingTable.intensities; TwoBeamTable.fluid_intensities).
        generator: S at the table nodes [n_nodes, V, g, g], or [n_nodes, n_defect, V, g, g]
            with defect_nodes.
        outside: S0 per class [V, g, g], applied off the window.
        window_shape: (Wx, Wy).
        offset: Box index of the window's first pixel.
        defect_nodes: The second intensity axis I_d [n_defect], W/m^2, as nodes
            (TwoBeamTable.defect_intensities); None for one axis (native.slab_create).

    Returns:
        The slab id of the CUDA library; free it with `slab_destroy`.

    Raises:
        ValueError: If the arrays' shapes do not fit together or the multiplier is not even.
        RuntimeError: If the library is not available, or ak_slab_create fails (status named;
            AK_E_SHAPE for nodes that do not start at 0 or are not increasing and finite; out
            of device memory names the remedies).
    """
    even = np.asarray(multiplier, dtype=np.float64)
    native._check_even(even, "CUDA")
    return native._create_slab(
        _library(),
        _SLABS,
        (mask, even, rate, nodes, generator, outside, window_shape, offset),
        _check,
        defect_nodes=defect_nodes,
    )


def slab_shape(slab_id: int) -> native._SlabShape:
    """Shapes of a live CUDA slab.

    Args:
        slab_id: From `slab_create`.

    Returns:
        Its window, velocity classes, ground states, mask pixels and table nodes.

    Raises:
        ValueError: For an id `slab_create` did not return or that was destroyed.
    """
    return native._registered_shape(_SLABS, slab_id)


def slab_prepare(slab_id: int, tau: float, intensity) -> None:
    """Set the dwell time and the node interpolation of a CUDA slab (ak_slab_prepare).

    Args:
        slab_id: From `slab_create`.
        tau: Dwell time, s (nonlocal_chi._dwell_time).
        intensity: I on the window [Wx, Wy], or [2, Wx, Wy] (I_f, I_d) for a slab of two
            axes, W/m^2, on the host; the GPU interpolates it on the slab's nodes as
            pumping.interpolation_weights.

    Raises:
        ValueError: If the slab is unknown or intensity is not [Wx, Wy].
        RuntimeError: If ak_slab_prepare fails (status named; out of device memory names the
            remedies).
    """
    native._prepare_slab(
        native._SlabCall(_library(), _context(), slab_id, _check),
        slab_shape(slab_id).intensity_shape,
        tau,
        intensity,
    )


def slab_interpolation(slab_id: int) -> tuple[np.ndarray, np.ndarray]:
    """The window's interpolation of a CUDA slab's last prepare or solve, on the host.

    Args:
        slab_id: From `slab_create`, after `slab_prepare` or `slab_solve`.

    Returns:
        The lower table node of each window pixel [Wx, Wy] (int32) and the weight t of the
        upper one [Wx, Wy]; with two intensity axes the flat node i n_defect + k and the
        weights [2, Wx, Wy]; as native.slab_interpolation.

    Raises:
        ValueError: If the slab is unknown.
        RuntimeError: If ak_slab_interpolation fails (status named): AK_E_PLAN before a prepare.
    """
    return native._slab_interpolation(_library(), slab_shape(slab_id), slab_id, _check)


def slab_apply(slab_id: int, velocity: int, packed) -> tuple[np.ndarray, np.ndarray]:
    """A M y of one velocity class on the GPU, y and the result on the host.

    Args:
        slab_id: From `slab_create`, after `slab_prepare`.
        velocity: Class index v.
        packed: y packed on the mask [g, P] (native.pack).

    Returns:
        A M y packed [g, P], and the GPU ms of the SLAB_STAGES passes.

    Raises:
        ValueError: If the slab is unknown or packed is not [g, P].
        RuntimeError: If ak_slab_apply fails (status named).
    """
    shape = slab_shape(slab_id)
    native._check_packed((shape.n_ground, shape.pixels), np.shape(packed))
    y = DeviceArray.from_host(packed)
    out = DeviceArray(y.shape)
    stage_ms = native._apply_slab(
        _library(), _context(), slab_id, velocity, y.address, out.address
    )
    return np.asarray(out), stage_ms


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
    *,
    overwrite: bool = False,
    solver: str | None = None,
) -> native.SlabSolution:
    """Solve every velocity class of a plane slab on the GPU and read chi out (ak_slab_solve).

    Args:
        slab_id: From `slab_create`; this call prepares it (tau and the interpolation from the
            intensity, as `slab_prepare`).
        intensity: I on the window [Wx, Wy], or [2, Wx, Wy] (I_f, I_d) for a slab of two
            axes, W/m^2: a host array, or a float64 C-contiguous device array
            (__cuda_array_interface__). The solve runs on the stream that
            interface reports and has finished on return (chi reports no stream): work that
            fills the intensity on another stream must have finished before the call.
        thermal: p_th [g].
        readout: Readout vectors at the table nodes [node axes..., V, g], complex (node axes
            (n_nodes,) or (n_nodes, n_defect)); or R tables [R, node axes..., V, g], whose chi
            are [R, Wx, Wy] (native.slab_solve).
        trace: Trace vectors at the table nodes [node axes..., V, g].
        tolerance: Relative residual of each class.
        restart: Krylov dimension, at most AK_SLAB_MAX_RESTART (backend.h).
        max_restarts: Restarts at most.
        initial: Previous deviation packed [V, g, P], a DeviceArray (used in place) or a host
            array (uploaded), or None to start from 0.
        overwrite: Write the deviation over initial's device memory (one deviation less at the
            device peak); initial then holds the solution. Ignored without initial.
        solver: "mixed" (float32 GMRES aiming a measured margin, 2e-6, below the tolerance; a
            class whose float32 residual plus that margin meets the tolerance is accepted on the
            device and reports that sum: measured, not rigorous (`configure`); any other class,
            as every class at a tolerance under 3e-6, is certified by a float64 residual and
            corrected in float32 until it meets the tolerance), "float32" (float32 GMRES alone,
            its own residual reported) or "float64"; None follows the global precision:
            "float32" under set_precision("float32"), else "mixed".

    Returns:
        The SlabSolution; its deviation is a DeviceArray (initial itself with overwrite), chi a
        host array, or a complex128 DeviceArray for a device intensity.

    Raises:
        ValueError: If the slab is unknown, an array does not fit the slab (checked before any
            device allocation) or the solver is unknown.
        RuntimeError: If ak_slab_solve fails (status named; out of memory names the remedies), or
            a "mixed" class stays above the tolerance after its corrections. A NaN residual is
            returned, not raised.
    """
    precision = _solver_precision(solver)
    shape = slab_shape(slab_id)
    device = on_device(intensity)
    address, stream = (
        _device_window(intensity, shape.intensity_shape) if device else (None, None)
    )
    problem = native._slab_problem(
        shape,
        None if initial is None else tuple(np.shape(initial)),
        (
            np.empty(shape.intensity_shape) if device else intensity,
            thermal,
            readout,
            trace,
        ),
        (tolerance, restart, max_restarts),
    )  # a device intensity: an unread host stand-in checks the shape, its address is replaced
    if device:
        problem.struct.intensity = address
    start = (
        initial
        if initial is None or isinstance(initial, DeviceArray)
        else DeviceArray.from_host(initial)
    )
    deviation = (
        start
        if overwrite and start is not None
        else DeviceArray((shape.n_velocity, shape.n_ground, shape.pixels))
    )
    readouts = problem.arrays[2].shape[: -len(shape.node_shape) - 2]  # () or (R,)
    if device:
        chi = DeviceArray((*readouts, *shape.window_shape), np.complex128)
        chi_address = chi.address
    else:
        host_chi = np.empty((*readouts, *shape.window_shape), dtype=np.complex128)
        chi, chi_address = host_chi, host_chi.ctypes.data
    report = native._solve_slab(
        native._SlabCall(_library(), _context(precision, stream), slab_id, _check),
        problem.struct,
        None if start is None else start.address,
        deviation.address,
        chi_address,
    )
    return native._slab_solution(chi, deviation, report)


def configure(certify: bool = False) -> None:
    """Set the process-wide options of the CUDA solve (ak_cuda_configure), read by each solve.

    Args:
        certify: Form every "mixed" class's residual in float64 and correct it in float32 until
            it meets the tolerance (the residual is then certified); False accepts a class on the
            device when its float32 residual plus the measured margin (2e-6:
            native/cuda/solve.cu DEVICE_MARGIN; measured, not rigorous) is within the
            tolerance, and reports that sum as its residual.

    Raises:
        RuntimeError: If the library is not available or rejects the options.
    """
    _check(
        "ak_cuda_configure",
        _library().ak_cuda_configure(ctypes.pointer(Options(int(certify)))),
    )


def slab_destroy(slab_id: int) -> int:
    """Destroy a CUDA slab and drop its shapes; returns the ak_status of ak_slab_destroy."""
    return native._destroy_slab(_library(), _SLABS, slab_id)


def restrict(intensity, factors: tuple[int, int]) -> DeviceArray:
    """A device intensity at every f-th fine pixel, intensity[::fx, ::fy] (ak_cuda_restrict).

    Args:
        intensity: A float64 C-contiguous device array (__cuda_array_interface__) whose shape
            is a whole multiple of factors; read on the stream its interface reports.
        factors: (fx, fy) >= 1.

    Returns:
        The window pixels [rows / fx, columns / fy], a new DeviceArray, complete on return.

    Raises:
        ValueError: If the array is not on the device, a factor is below 1, the shape is no
            whole multiple of factors, or the array is not float64, C-contiguous and unmasked.
        RuntimeError: If ak_cuda_restrict fails (status named).
    """
    if not on_device(intensity):
        raise ValueError("need a device array (__cuda_array_interface__) to restrict")
    shape = tuple(intensity.__cuda_array_interface__["shape"])
    if (
        len(shape) != len(factors)
        or min(factors) < 1
        or any(n % f for n, f in zip(shape, factors, strict=True))
    ):
        raise ValueError(
            f"need a 2-d intensity whose shape is a whole multiple of factors >= 1, "
            f"got {shape} and {factors}"
        )
    else:
        window = (shape[0] // factors[0], shape[1] // factors[1])
    address, stream = _device_window(intensity, shape)
    coarse = DeviceArray(window)
    _check(
        "ak_cuda_restrict",
        int(
            _library().ak_cuda_restrict(
                ctypes.pointer(_context(stream=stream)),
                address,
                *window,
                *factors,
                coarse.address,
            )
        ),
    )
    return coarse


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
    solver: str | None = None,
):
    """Susceptibility on a window fx x fy times finer than the slab's, on the GPU (ak_slab_fine_chi).

    As native.slab_fine_chi, in the precision of the solver named (ak_slab_fine_chi in
    alkalichi/cuda.h). "float64": chi agrees with the CPU library's of the same deviation to
    rounding (up to 2e-15 of max |chi - chi_zero| measured at 5 W, 1.2e-13 at 0.01 W). "mixed" and "float32": the interpolation
    and the readout in float32, chi as chi_ref(0) plus its change in float32 (the Metal
    library's scheme), within 1e-6 of max |chi - chi_zero| of the CPU library's (the tests'
    bound, tests/test_slab_fine.py).

    Args:
        slab_id: From `slab_create`; it need not be prepared.
        intensity: I on the fine window [fx Wx, fy Wy], W/m^2: a host array, or a float64
            C-contiguous device array (__cuda_array_interface__), read on the stream its
            interface reports (as `slab_solve`).
        factors: (fx, fy) >= 1, fine pixels per window pixel along x and y.
        runs: The fine mask [fx Wx, 2]: fine columns [start, end) of each fine row in the cell.
        thermal: p_th [g].
        readout: Readout vectors at the table nodes [n_nodes, V, g], complex.
        trace: Trace vectors at the table nodes [n_nodes, V, g].
        deviation: The slab's deviation packed [V, g, P]: a DeviceArray (`slab_solve`), or a
            host array (uploaded).
        n_threads: Unused (the device ignores ctx->n_threads, alkalichi/cuda.h); the parameter
            of native's and metal's `slab_fine_chi`, so nonlocal_chi.SLAB_LIBRARIES calls all alike.
        solver: The solve's precision, as `slab_solve`'s: "float64" reads out in float64,
            "mixed" and "float32" in float32; None follows the global precision ("mixed" or
            "float32": float32).

    Returns:
        chi [fx Wx, fy Wy], complex128, a host array, or a DeviceArray for a device intensity.

    Raises:
        ValueError: If the slab is unknown, a factor is below 1, an array does not fit or the
            solver is unknown.
        RuntimeError: If ak_slab_fine_chi fails (status named; out of memory names the
            remedies), e.g. a run outside the fine row.
    """
    precision = _solver_precision(solver)
    shape = slab_shape(slab_id)
    fine_shape = (
        factors[0] * shape.window_shape[0],
        factors[1] * shape.window_shape[1],
    )
    device = on_device(intensity)
    address, stream = _device_window(intensity, fine_shape) if device else (None, None)
    packed = (
        deviation
        if isinstance(deviation, DeviceArray)
        else np.require(deviation, dtype=np.float64, requirements=native.HOST_LAYOUT)
    )
    fine, _kept = native._slab_fine(
        shape,
        factors,
        (np.empty(fine_shape) if device else intensity, runs, thermal, readout, trace),
        packed,
    )  # _kept holds what fine points to until return; a device intensity: an unread host
    # stand-in checks the shape, its address is replaced
    if device:
        fine.intensity = address
        chi = DeviceArray(fine_shape, np.complex128)
        chi_address = chi.address
    else:
        chi = np.empty(fine_shape, dtype=np.complex128)
        chi_address = chi.ctypes.data
    on_gpu = (
        packed if isinstance(packed, DeviceArray) else DeviceArray.from_host(packed)
    )
    _check(
        "ak_slab_fine_chi",
        int(
            _library().ak_slab_fine_chi(
                slab_id,
                ctypes.pointer(_context(precision, stream)),
                ctypes.pointer(fine),
                on_gpu.address,
                chi_address,
            )
        ),
    )
    return chi
