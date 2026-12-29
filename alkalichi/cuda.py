"""CUDA backend of the tier-2 plane slab solve: the optional library _alkalichi_cuda.

The library (native/cuda) is built only on request: ``ALKALICHI_CUDA=1 uv sync`` with the CUDA
toolkit (CUDACXX and CUDAHOSTCXX pick nvcc and its host compiler; CUDAARCHS defaults to the
build machine's GPU). Keep ALKALICHI_CUDA=1 (and CUDACXX, CUDAHOSTCXX) exported for every later
``uv run``, or use ``uv run --no-sync``: uv keys the build on ALKALICHI_CUDA and rebuilds without
the library when it is unset. `available()` is False without the library, without a CUDA device,
or for another ABI version; nothing selects it automatically (nonlocal_chi.chi_map method
"cuda"). The slab functions mirror alkalichi.native's solve path (create, solve, fine readout,
destroy), with their own slab ids. The solve's
deviation stays on the device as a `DeviceArray`: `np.asarray` copies it to the host,
`DeviceArray.from_host` uploads a host array. `slab_fine_chi` reads chi out on the device for
an intensity finer than the window, and `restrict` samples a device intensity to the window.
The solve runs in float32 with each class accepted
on a measured margin, or corrected in float32 from one float64 residual ("mixed", the default
of the global precision float64, as the dense GPU solver's; `configure(certify=True)` accepts
nothing on the device and judges every class in float64), in float32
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
        certify: 1 accepts nothing on the device: every "mixed" class is judged by its float64
            residual; 0 accepts a class or its correction on a measured margin.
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
    lib.ak_cuda_copy_runs.argtypes = (
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
    )
    lib.ak_cuda_copy_runs.restype = ctypes.c_int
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
                "the corrections of its float64 residual; loosen the tolerance or use method "
                "'native' (cuda.slab_solve(solver='float64') solves in float64)"
            )
        case _:
            raise native._status_error(function, status)


def _free(address: int) -> None:
    """Free device memory of ak_cuda_alloc (a finalizer: errors are ignored)."""
    _library().ak_cuda_free(address)


class DeviceArray:
    """A C-contiguous float64 (or complex128) array in device memory, freed once unreachable.

    It owns its memory (one device allocation, freed when the array is collected or at
    interpreter exit): destroying the slab that filled it leaves it valid. A view (rows) holds
    its owner instead.

    Not copyable or picklable (copy, deepcopy and pickle raise TypeError): a copy would share the
    device memory without owning it. Copy it to the host with np.asarray first, or view it on the
    device through its __cuda_array_interface__ (cupy.asarray, torch.as_tensor, ...), which keeps
    it alive.

    Attributes:
        shape: The array's shape.
        dtype: float64, or complex128 (chi of a device intensity).
        address: Device address of the first element.
        owner: The array whose memory a view shows, else None.
    """

    owner: "DeviceArray | None" = None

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
    def from_host(cls, values, dtype=np.float64) -> "DeviceArray":
        """A device copy of the host array values, as dtype.

        Args:
            values: Any array-like.
            dtype: float64 or complex128.

        Returns:
            The new DeviceArray.

        Raises:
            RuntimeError: If the CUDA library is not available or the copy fails.
        """
        host = np.require(values, dtype=dtype, requirements=native.HOST_LAYOUT)
        array = cls(host.shape, dtype)
        _check(
            "ak_cuda_copy",
            int(
                _library().ak_cuda_copy(
                    array.address, host.ctypes.data, array.nbytes, TO_DEVICE
                )
            ),
        )
        return array

    def rows(self) -> tuple["DeviceArray", ...]:
        """The sub-arrays along the first axis, views that keep this array's memory alive."""
        shape = self.shape[1:]
        stride = math.prod(shape) * self.dtype.itemsize
        return tuple(
            _view(self, shape, self.address + row * stride)
            for row in range(self.shape[0])
        )

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        """A host copy (np.asarray); ValueError for copy=False, as no host view exists."""
        if copy is False:
            raise ValueError("a DeviceArray has no host view; copy it with np.asarray")
        host = host_copy(self)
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


def _view(owner: DeviceArray, shape: tuple[int, ...], address: int) -> DeviceArray:
    """A DeviceArray of owner's dtype at address in its memory: it holds owner and frees nothing."""
    view = object.__new__(DeviceArray)
    view.shape, view.dtype, view.address = shape, owner.dtype, address
    view.owner = owner
    return view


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
            shapes differ, or an array is not float64.
        RuntimeError: If ak_cuda_combine fails (out of memory names the remedies).
    """
    native._check_combine(len(coefficients), [a.shape for a in arrays])
    if any(a.dtype != np.float64 for a in arrays):
        raise ValueError("combine takes float64 DeviceArrays")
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


def copy_runs(array: DeviceArray, runs: int, spacing: int, length: int) -> np.ndarray:
    """Runs of consecutive entries of a device array on the host (ak_cuda_copy_runs).

    Args:
        array: A float64 DeviceArray, read flat.
        runs: Number of runs.
        spacing: Entries from one run's start to the next's.
        length: Entries of a run, at most spacing.

    Returns:
        A new (runs, length) float64 array.

    Raises:
        ValueError: If the array is not float64, or runs * spacing exceeds its elements.
        RuntimeError: If ak_cuda_copy_runs fails.
    """
    elements = array.nbytes // array.dtype.itemsize
    if array.dtype != np.float64 or runs * spacing > elements:
        raise ValueError(
            f"copy_runs takes a float64 DeviceArray of at least {runs * spacing} "
            f"elements, got {array.dtype} of {elements}"
        )
    out = np.empty((runs, length))
    _check(
        "ak_cuda_copy_runs",
        int(
            _library().ak_cuda_copy_runs(
                out.ctypes.data, array.address, runs, spacing, length
            )
        ),
    )
    return out


def _context(
    precision: int = native.PRECISIONS["float64"],
    stream: int | None = None,
    n_threads: int = native.N_THREADS,
) -> native._Context:
    """ak_context of the CUDA calls: device memory, a stream (None: legacy default), an ak_precision, host threads."""
    return native._Context(stream, AK_DEVICE, n_threads, precision, 0.0)


def on_device(array) -> bool:
    """True iff array is in device memory: it has a __cuda_array_interface__."""
    return hasattr(array, "__cuda_array_interface__")


def host_copy(array) -> np.ndarray:
    """A host copy of a device array (__cuda_array_interface__), by ak_cuda_copy.

    The copy is a blocking cudaMemcpy on the legacy default stream, which waits for the work
    of blocking streams.
    shortcut: a producer on a non-blocking stream is not waited for, synchronise the
    interface's stream once ak_cuda_copy takes an ak_context.

    Args:
        array: A C-contiguous, unmasked device array of any dtype.

    Returns:
        A new host array of the array's shape and dtype.

    Raises:
        ValueError: If the array is not C-contiguous or is masked.
        RuntimeError: If ak_cuda_copy fails (status named).
    """
    interface = array.__cuda_array_interface__
    shape, dtype = tuple(interface["shape"]), np.dtype(interface["typestr"])
    if (
        not _c_contiguous(shape, interface.get("strides"), dtype.itemsize)
        or interface.get("mask") is not None
    ):
        raise ValueError(
            f"a device array must be C-contiguous and unmasked to be copied to the host; "
            f"got {shape}, strides {interface.get('strides')}"
        )
    else:
        host = np.empty(shape, dtype)
    _check(
        "ak_cuda_copy",
        int(
            _library().ak_cuda_copy(
                host.ctypes.data, int(interface["data"][0]), host.nbytes, TO_HOST
            )
        ),
    )
    return host


def _c_contiguous(shape: tuple[int, ...], strides, itemsize: int) -> bool:
    """Whether __cuda_array_interface__ strides (None: C-contiguous) are those of a C-contiguous shape."""
    return strides is None or tuple(strides) == tuple(
        itemsize * math.prod(shape[axis + 1 :]) for axis in range(len(shape))
    )


def _device_table(table, dtype) -> tuple[np.ndarray, int | None]:
    """A slab_solve table as `native._slab_problem` checks it, and its device address.

    Args:
        table: A host array, or a device array (__cuda_array_interface__) of dtype,
            C-contiguous and unmasked, written before the call (it is read on the solve's stream).
        dtype: The table's dtype.

    Returns:
        (table, None) for a host table; for a device one, an unread host stand-in of its shape
        (np.empty: no page is touched) and its address.

    Raises:
        ValueError: If a device table is not of dtype, C-contiguous and unmasked.
    """
    if not on_device(table):
        return table, None
    interface = table.__cuda_array_interface__
    shape, strides = tuple(interface["shape"]), interface.get("strides")
    if (
        np.dtype(interface["typestr"]) != np.dtype(dtype)
        or not _c_contiguous(shape, strides, np.dtype(dtype).itemsize)
        or interface.get("mask") is not None
    ):
        raise ValueError(
            f"a device table must be {np.dtype(dtype)}, C-contiguous and unmasked; got "
            f"{interface['typestr']} {shape}, strides {strides}"
        )
    else:
        return np.empty(shape, dtype), int(interface["data"][0])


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
    if (
        np.dtype(interface["typestr"]) != DEVICE_INTENSITY
        or shape != tuple(window_shape)
        or not _c_contiguous(shape, strides, DEVICE_INTENSITY.itemsize)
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
    convolution=None,
    weight=None,
    block=0,
    n_base=0,
    reduction: native.Reduction | None = None,
) -> int:
    """Create the operator A M y of one slab medium on the GPU (ak_slab_create).

    Args:
        mask: Cell mask [Bx, By], 0 or 1, one run of 1s per row.
        multiplier: Kernel multiplier on the rfft2 grid [Bx, By // 2 + 1], unnormalised; even,
            m(-k) = m(k), as kernel_multiplier's; None for a radial slab (convolution).
        rate: Velocity-randomising rate gamma_c, s^-1.
        nodes: Table intensities [n_nodes], W/m^2: 0, then increasing and finite
            (PumpingTable.intensities; TwoBeamTable.fluid_intensities); None for a slab of
            listed nodes (native.slab_create).
        generator: S at the table nodes [n_nodes, V, g, g], or [n_nodes, n_defect, V, g, g]
            with defect_nodes.
        outside: S0 per class [V, g, g], applied off the window.
        window_shape: (Wx, Wy).
        offset: Box index of the window's first pixel.
        defect_nodes: The second intensity axis I_d [n_defect], W/m^2, as nodes
            (TwoBeamTable.defect_intensities); None for one axis (native.slab_create).
        convolution: A radial slab's G * in HODLR form over the box pixels
            (native.slab_create); its leaves a multiple of 64 pixels.
        weight: Its dwell time's area weight on the box [Bx, By], or None.
        block: Its coarse block's pixels, the first ones, g * block <= 2048.
        n_base: With n_base >= 1, a slab of per-pixel term weights (AK_DEFECT_WEIGHTS,
            native.slab_create); 0 for node interpolation.
        reduction: The wall and the convolutions of a slab of the mask's pixels alone
            (native.slab_create), or None; its multipliers even.

    Returns:
        The slab id of the CUDA library; free it with `slab_destroy`.

    Raises:
        ValueError: If the arrays' shapes do not fit together, the multiplier is not even or
            n_base < 0.
        RuntimeError: If the library is not available, or ak_slab_create fails (status named;
            AK_E_SHAPE for nodes that do not start at 0 or are not increasing and finite; out
            of device memory names the remedies).
    """
    if multiplier is not None:
        multiplier = np.asarray(multiplier, dtype=np.float64)
        native._check_even(multiplier, "CUDA")
    if reduction is not None:
        for level in reduction.multipliers:
            native._check_even(np.asarray(level), "CUDA")
    return native._create_slab(
        _library(),
        _SLABS,
        (mask, multiplier, rate, nodes, generator, outside, window_shape, offset),
        _check,
        defect_nodes=defect_nodes,
        convolution=convolution,
        weight=weight,
        block=block,
        n_base=n_base,
        reduction=reduction,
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
    n_threads: int = native.N_THREADS,
) -> native.SlabSolution:
    """Solve every velocity class of a slab on the GPU and read chi out (ak_slab_solve).

    Args:
        slab_id: From `slab_create`; this call prepares it (tau and the interpolation from the
            intensity, as native.slab_prepare).
        intensity: I on the window [Wx, Wy], or [2, Wx, Wy] (I_f, I_d) for a slab of two
            axes, [1 + 2K, Wx, Wy] (I, then the term weights) for one of term weights, or
            native.listed_nodes for one of listed nodes (native.slab_solve), W/m^2: a host array, or a float64 C-contiguous device array
            (__cuda_array_interface__). The solve runs on the stream that
            interface reports and has finished on return (chi reports no stream): work that
            fills the intensity on another stream must have finished before the call.
        thermal: p_th [g].
        readout: Readout vectors at the table nodes [node axes..., V, g], complex (node axes
            (n_nodes,) or (n_nodes, n_defect)); or R tables [R, node axes..., V, g], whose chi
            are [R, Wx, Wy] (native.slab_solve). A host array (uploaded on every call), or a
            complex128 C-contiguous device array (__cuda_array_interface__, read as it is).
        trace: Trace vectors at the table nodes [node axes..., V, g]: a host array, or a
            float64 C-contiguous device array.
        tolerance: Relative residual of each class.
        restart: Krylov dimension, at most AK_SLAB_MAX_RESTART (backend.h); on a radial slab
            at most native/cpu/radial_control.h RADIAL_RESTART (32).
        max_restarts: Restarts at most.
        initial: Previous deviation packed [V, g, P], a DeviceArray (used in place) or a host
            array (uploaded), or None to start from 0.
        overwrite: Write the deviation over initial's device memory (one deviation less at the
            device peak); initial then holds the solution. Ignored without initial.
        solver: "mixed" (float32 GMRES aiming a measured margin, 2e-6, below the tolerance; a
            class whose float32 residual plus that margin meets the tolerance is accepted on the
            device and reports that sum: measured, not rigorous (`configure`); any other class,
            as every class at a tolerance under 3e-6 (which has no float32 drive solve), gets a
            float64 residual and float32 corrections until it meets the tolerance, accepted on
            the same margin or judged in float64), "float32" (float32 GMRES alone,
            its own residual reported) or "float64"; None follows the global precision:
            "float32" under set_precision("float32"), else "mixed". On a radial slab every
            class is solved in float32 ("float64": in float64), checked in float64 and corrected
            (no margin): the reported residual is the float64 one.
        n_threads: Host threads of the node inverses and of a radial slab's dwell time.

    Returns:
        The SlabSolution; its deviation is a DeviceArray (initial itself with overwrite), chi a
        host array, or a complex128 DeviceArray for a device intensity.

    Raises:
        ValueError: If the slab is unknown, an array does not fit the slab (checked before any
            device allocation) or the solver is unknown.
        RuntimeError: If ak_slab_solve fails (status named; out of memory names the remedies), or
            a "mixed" class (any class on a radial slab) stays above the tolerance after its
            corrections. A NaN residual is returned, not raised, on a plane slab.
    """
    precision = _solver_precision(solver)
    shape = slab_shape(slab_id)
    device = on_device(intensity)
    address, stream = (
        _device_window(intensity, shape.intensity_shape) if device else (None, None)
    )
    # new names: readout and trace keep a temporary device table alive until the solve returns
    readout_host, readout_address = _device_table(readout, np.complex128)
    trace_host, trace_address = _device_table(trace, np.float64)
    problem = native._slab_problem(
        shape,
        None if initial is None else tuple(np.shape(initial)),
        (
            np.empty(shape.intensity_shape) if device else intensity,
            thermal,
            readout_host,
            trace_host,
        ),
        (tolerance, restart, max_restarts),
    )  # a device array: an unread host stand-in checks the shape, its address is replaced
    if device:
        problem.struct.intensity = address
    if readout_address is not None:
        problem.struct.readout = readout_address
    if trace_address is not None:
        problem.struct.trace = trace_address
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
        native._SlabCall(
            _library(), _context(precision, stream, n_threads), slab_id, _check
        ),
        problem.struct,
        None if start is None else start.address,
        deviation.address,
        chi_address,
    )
    return native._slab_solution(chi, deviation, report)


def configure(certify: bool = False) -> None:
    """Set the process-wide options of the CUDA solve (ak_cuda_configure), read by each solve.

    Args:
        certify: Accept nothing on the device: every "mixed" class gets a float64 residual and
            float32 corrections until a float64 residual meets the tolerance (the residual is
            then certified); False accepts a class on the
            device when its float32 residual plus the measured margin (2e-6:
            native/cpu/gmres_control.h DEVICE_MARGIN; measured, not rigorous) is within the
            tolerance, and reports that sum as its residual.

    Raises:
        RuntimeError: If the library is not available or rejects the options.
    """
    _check(
        "ak_cuda_configure",
        _library().ak_cuda_configure(ctypes.pointer(Options(int(certify)))),
    )


def slab_set_tables(slab_id: int, generator, nodes) -> None:
    """Replace S at given nodes of a live CUDA slab and its device copies (native.slab_set_tables)."""
    native._set_tables(_library(), _SLABS, slab_id, generator, nodes, _check)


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
    coarse = DeviceArray(window)
    _restrict_into(coarse, intensity, factors)
    return coarse


def _restrict_into(
    coarse: DeviceArray, intensity, factors: tuple[int, int] = (1, 1)
) -> None:
    """Fill coarse with every f-th pixel of a device intensity (ak_cuda_restrict), a copy at factors (1, 1).

    A one-dimensional array counts as one column.
    """
    address, stream = _device_window(
        intensity,
        (factors[0] * coarse.shape[0], *(factors[1] * n for n in coarse.shape[1:])),
    )
    _check(
        "ak_cuda_restrict",
        int(
            _library().ak_cuda_restrict(
                ctypes.pointer(_context(stream=stream)),
                address,
                coarse.shape[0],
                math.prod(coarse.shape[1:]),
                *factors,
                coarse.address,
            )
        ),
    )


def stack(intensities: tuple) -> DeviceArray:
    """Device intensities of one shape as one device array, along a new first axis (np.stack).

    Args:
        intensities: Float64 C-contiguous device arrays (__cuda_array_interface__), each read on
            the stream its interface reports.

    Returns:
        ``[len(intensities), *shape]``, a new DeviceArray, complete on return.

    Raises:
        ValueError: If an array is not float64, C-contiguous, unmasked and of the first's shape.
        RuntimeError: If ak_cuda_alloc or ak_cuda_restrict fails (status named).
    """
    shape = tuple(intensities[0].__cuda_array_interface__["shape"])
    stacked = DeviceArray((len(intensities), *shape))
    for row, intensity in zip(stacked.rows(), intensities, strict=True):
        _restrict_into(row, intensity)
    return stacked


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
        intensity: I on the fine window [fx Wx, fy Wy], W/m^2, or [2, fx Wx, fy Wy] (I_f, I_d)
            for a slab of two intensity axes, [8, fx Wx, fy Wy] for one of listed nodes (as
            native.slab_fine_chi): a host array, or a
            float64 C-contiguous device array (__cuda_array_interface__), read on the stream
            its interface reports (as `slab_solve`).
        factors: (fx, fy) >= 1, fine pixels per window pixel along x and y.
        runs: The fine mask [fx Wx, 2]: fine columns [start, end) of each fine row in the cell.
        thermal: p_th [g].
        readout: Readout vectors at the table nodes [node axes..., V, g], complex, or R tables
            [R, node axes..., V, g] (as native.slab_fine_chi).
        trace: Trace vectors at the table nodes [node axes..., V, g].
        deviation: The slab's deviation packed [V, g, P]: a DeviceArray (`slab_solve`), or a
            host array (uploaded).
        n_threads: Unused (the device ignores ctx->n_threads, alkalichi/cuda.h); the parameter
            of native's and metal's `slab_fine_chi`, so slab.SLAB_LIBRARIES calls all alike.
        window: As native.slab_fine_chi.
        solver: The solve's precision, as `slab_solve`'s: "float64" reads out in float64,
            "mixed" and "float32" in float32; None follows the global precision ("mixed" or
            "float32": float32).

    Returns:
        chi [fx Wx, fy Wy], or [R, fx Wx, fy Wy] for R tables, complex128, a host array, or a
        DeviceArray for a device intensity.

    Raises:
        ValueError: If the slab is unknown, a factor is below 1, an array does not fit or the
            solver is unknown.
        RuntimeError: If ak_slab_fine_chi fails (status named; out of memory names the
            remedies), e.g. a run outside the fine row.
    """
    precision = _solver_precision(solver)
    shape = slab_shape(slab_id)
    fine_shape = native._fine_shape(shape, factors, window)
    device = on_device(intensity)
    address, stream = _device_window(intensity, fine_shape) if device else (None, None)
    packed = (
        deviation
        if isinstance(deviation, DeviceArray)
        else np.require(deviation, dtype=np.float64, requirements=native.HOST_LAYOUT)
    )
    fine, _kept, chi_shape = native._slab_fine(
        shape,
        factors,
        (np.empty(fine_shape) if device else intensity, runs, thermal, readout, trace),
        packed,
        window,
    )  # _kept holds what fine points to until return; a device intensity: an unread host
    # stand-in checks the shape, its address is replaced
    if device:
        fine.intensity = address
        chi = DeviceArray(chi_shape, np.complex128)
        chi_address = chi.address
    else:
        chi = np.empty(chi_shape, dtype=np.complex128)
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
