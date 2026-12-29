"""Native CPU backend: ABI system arrays of the reflection-reduced Liouvillian, and plans.

The shared library is optional. It is built by scikit-build-core from native/ and loaded through ctypes;
`available()` is False when it is missing or reports another ABI_VERSION (with a warning naming both). Every array is built here in
NumPy and handed to ak_plan_create.
`pole_susceptibility` is the JAX entry point: traceable, forward-mode differentiable through theta.
The pole kernels need an even-to-odd coupling of rank r >= `min_rank()` (MIN_RANK = 1 in
native/cpu/checks.cpp): a basis whose light couples no level (r = 0) has no pole. `poles`, `table`,
`pole_sums`, `pole_sums_jvp` and `pole_susceptibility` raise ValueError below it.
`slab_create`, `slab_prepare`, `slab_apply`, `slab_solve` and `slab_destroy` wrap the tier-2 plane or
radial slab operator (ak_slab_* in backend.h), on vectors packed on the cell mask by `pack` and
`unpack`; alkalichi.metal and alkalichi.cuda wrap theirs through the same private helpers.
`combine` forms a linear combination of host arrays on the library's threads (ak_combine), as a
march start.
`cylinder_flux` is the line quadrature of trapping.cylinder_operator (ak_cylinder_flux).
`solve` is a dense linear solve on the calling thread (ak_solve).
"""

import ctypes
import enum
import functools
import importlib
import importlib.metadata
import math
import os
import pathlib
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as sl
from jax.core import Tracer

from alkalichi.basis import Basis, Level
from alkalichi.hierarchical import HierarchicalMatrix
from alkalichi.liouvillian import (
    SuperOperators,
    delta_m_sector,
    hermitian_maps,
    to_real,
)
from alkalichi.steady import Drive, solver_precision
from alkalichi.susceptibility import (
    Rates,
    check_no_transfer,
    chi_prefactor,
    rabi_frequency,
)

if TYPE_CHECKING:
    from scipy.interpolate import CubicSpline

    from alkalichi.cuda import DeviceArray

# threads; one per CPU this process may run on (affinity; os.cpu_count before Python 3.13)
N_THREADS = getattr(os, "process_cpu_count", os.cpu_count)() or 1
ID_RTOL = 1e-12  # relative; ID residual measured 8.3e-15
LIBRARY = "_alkalichi_cpu"  # CMake target, PREFIX ""
FFI_TABLE = "alkalichi_cpu_table"  # XLA FFI handler symbol in native/cpu/ffi.cpp
FFI_TABLE_JVP = "alkalichi_cpu_table_jvp"  # its tangent variant, same file
FFI_PUMPING = "alkalichi_cpu_pumping"  # batched pumping elimination (native/cpu/pumping.cpp), same file
LIBRARY_SUFFIXES = (".so", ".dylib")  # Linux, macOS
REFLECTION_RTOL = 1e-12  # relative; commutation measured 4.3e-17
LAPACK_ROUTINES = (
    "dgeev",
    "zgetrf",
    "zgetrs",
    "zgecon",
    "dgetrf",
)  # cython_lapack; the geev path of the pole setup (native/cpu/poles.cpp), the coarse block of a radial slab solve on macOS only (slab_solve.cpp)
N_TERMS = (
    6  # theta = (1, Delta, Omega, Gamma_self, Gamma_t, R_SE): steady.py term order
)
RABI_TERM = 2  # index of the Rabi term (Omega) in the term order


class PumpingMode(enum.IntEnum):
    """What pumping_nodes computes for an item (PumpingMode in native/cpu/pumping.h)."""

    CORRECTED = 0  # the generator (A + BY) K^-1 and its rows
    PLAIN = 1  # K = 1: the plain Schur complement A + BY and its rows
    SKIP = 2  # nothing: generator and rows 0, growth -inf


ABI_VERSION = 41  # AK_ABI_VERSION in native/include/alkalichi/backend.h
AK_STATUS_NAMES = (
    "AK_OK",
    "AK_E_SHAPE",
    "AK_E_ALIGN",
    "AK_E_MEMORY",
    "AK_E_DEVICE",
    "AK_E_PLAN",
    "AK_E_LAPACK",
    "AK_E_ARG",
    "AK_E_CONVERGE",
)  # ak_status in backend.h, indexed by value
AK_OK = 0  # ak_status AK_OK in backend.h
AK_E_LAPACK = (
    6  # ak_status AK_E_LAPACK in backend.h: an exactly singular matrix, from ak_solve
)
AK_HOST = 0  # ak_memory AK_HOST in backend.h
STATUS_SINGULAR = (
    2  # ak_class_status AK_CLASS_SINGULAR in backend.h: singular sector block, NaN
)
COMPLEX_PARTS = 2  # doubles per readout entry (re, im); ABI readout [.][2]
MATRIX_NDIM = 2  # theta is [B, N_TERMS]
TENSOR_NDIM = 3  # dtheta is [n_dir, B, N_TERMS]
PRECISIONS = {"float64": 0, "float32": 1}  # ak_precision AK_F64, AK_F32 in backend.h
DEAD_DEGREE = 1 << 30  # sentinel degree of eliminated states in min_degree_order
LIVE_PER_ACCUMULATOR = 2  # live values per readout accumulator
SLAB_STAGES = 3  # AK_SLAB_STAGES in backend.h: stage_ms entries of ak_slab_apply
SLAB_TABLE_NDIM = 4  # generator node table [n_nodes, V, g, g]
SLAB_MAX_LEVELS = 16  # AK_SLAB_MAX_LEVELS in backend.h: convolution levels
AK_DEFECT_INTERPOLATE = (
    0  # ak_slab_medium defect_mode in backend.h: nodes of I_d, or one axis
)
AK_DEFECT_WEIGHTS = 1  # ak_slab_medium defect_mode in backend.h: per-pixel term weights
AK_DEFECT_LISTED = (
    2  # ak_slab_medium defect_mode in backend.h: the caller lists each pixel's nodes
)
CORNERS = 4  # nodes a pixel of an AK_DEFECT_LISTED slab reads (native/cpu/slab_pixel.h CORNERS)
SIMPLEX_AXES = 3  # AK_SIMPLEX_AXES in backend.h: node axes of the tables whose CORNERS nodes used_nodes lists
HODLR_HALVES = (
    2  # halves of a pair at every level of a HierarchicalMatrix (hierarchical.py)
)
SLAB_SOLVE_STAGES = (
    6  # AK_SLAB_SOLVE_STAGES in backend.h: stage_ms entries of ak_slab_solve
)
COMBINE_MAX_TERMS = 4  # AK_COMBINE_MAX_TERMS in backend.h: arrays of one combine (native, metal or cuda)
SPLINE_TERMS = 4  # AK_SPLINE_TERMS in backend.h: coefficients of a cubic per interval
KNOT_ATOL = 1e-6  # of a knot spacing: distance of cylinder_flux's knots from uniform ones; ak_cylinder_flux finds the interval by division, and a cubic continued so far past its knot misses the next one by its cube, 1e-18
HOST_LAYOUT = (
    "C",
    "A",
)  # np.require flags of every host array the library reads or writes: C-contiguous and aligned (AK_E_ALIGN off 8 bytes, backend.h)
UNIT_INTENSITY = 1.0  # W/m^2; intensity_slope = chi_prefactor * Omega(UNIT_INTENSITY)^2 * cubic, Omega^2 linear in I

PoleSums = tuple[jax.Array, jax.Array, jax.Array]  # complex chi sums [N], slope, cubic


class _System(ctypes.Structure):
    """Mirror of ak_system in native/include/alkalichi/backend.h."""

    _fields_ = [
        ("n", ctypes.c_int32),
        ("nnz", ctypes.c_int32),
        ("row", ctypes.c_void_p),
        ("col", ctypes.c_void_p),
        ("values", ctypes.c_void_p),
        ("rhs", ctypes.c_void_p),
        ("readout", ctypes.c_void_p),
        ("order", ctypes.c_void_p),
        ("n_even", ctypes.c_int32),
        ("n_odd", ctypes.c_int32),
        ("even", ctypes.c_void_p),
        ("odd", ctypes.c_void_p),
        ("rank_eo", ctypes.c_int32),
        ("rank_oe", ctypes.c_int32),
        ("p_e", ctypes.c_void_p),
        ("q_e", ctypes.c_void_p),
        ("p_o", ctypes.c_void_p),
        ("q_o", ctypes.c_void_p),
    ]


_SYSTEM_POINTERS = (
    "row",
    "col",
    "values",
    "rhs",
    "readout",
    "order",
    "even",
    "odd",
    "p_e",
    "q_e",
    "p_o",
    "q_o",
)


class _Context(ctypes.Structure):
    """Mirror of ak_context in native/include/alkalichi/backend.h."""

    _fields_ = [
        ("stream", ctypes.c_void_p),
        ("memory", ctypes.c_int),
        ("n_threads", ctypes.c_int32),
        ("precision", ctypes.c_int),
        ("cond_max", ctypes.c_double),
    ]


class _SlabMedium(ctypes.Structure):
    """Mirror of ak_slab_medium in native/include/alkalichi/backend.h."""

    _fields_ = [
        ("box_x", ctypes.c_int32),
        ("box_y", ctypes.c_int32),
        ("window_x", ctypes.c_int32),
        ("window_y", ctypes.c_int32),
        ("offset_x", ctypes.c_int32),
        ("offset_y", ctypes.c_int32),
        ("n_velocity", ctypes.c_int32),
        ("n_ground", ctypes.c_int32),
        ("n_nodes", ctypes.c_int32),
        ("n_defect_nodes", ctypes.c_int32),
        ("rate", ctypes.c_double),
        ("mask", ctypes.c_void_p),
        ("multiplier", ctypes.c_void_p),
        ("nodes", ctypes.c_void_p),
        ("defect_nodes", ctypes.c_void_p),
        ("generator", ctypes.c_void_p),
        ("outside", ctypes.c_void_p),
        ("convolution", ctypes.c_void_p),
        ("weight", ctypes.c_void_p),
        ("levels", ctypes.c_int32),
        ("leaf", ctypes.c_int32),
        ("ranks", ctypes.c_int32 * SLAB_MAX_LEVELS),
        ("block", ctypes.c_int32),
        ("defect_mode", ctypes.c_int32),
        ("n_base", ctypes.c_int32),
        ("reduction", ctypes.c_void_p),
    ]


class _SlabReduction(ctypes.Structure):
    """Mirror of ak_slab_reduction in native/include/alkalichi/backend.h."""

    _fields_ = [
        ("n_levels", ctypes.c_int32),
        ("n_modes", ctypes.c_int32),
        ("level", ctypes.c_void_p),
        ("multiplier", ctypes.c_void_p),
        ("wall_x", ctypes.c_void_p),
        ("wall_y", ctypes.c_void_p),
        ("wall_core", ctypes.c_void_p),
        ("drive", ctypes.c_void_p),
    ]


class Reduction(NamedTuple):
    """The arrays of ak_slab_reduction (`slab_create` reduction; alkalichi/window.py forms them).

    Attributes:
        level: Level of each component [g], int32.
        multipliers: One multiplier per level [L, Bx, By // 2 + 1], unnormalised.
        wall_x: The wall's q modes along x [Bx, q], 0 off the mask's rows.
        wall_y: Those along y [By, q].
        core: The wall's part between products of modes [L, q^2, q^2].
        drive: The drive at the table nodes [n_nodes, [n_defect,] V, g].
    """

    level: np.ndarray
    multipliers: np.ndarray
    wall_x: np.ndarray
    wall_y: np.ndarray
    core: np.ndarray
    drive: np.ndarray


class _SlabProblem(ctypes.Structure):
    """Mirror of ak_slab_problem in native/include/alkalichi/backend.h."""

    _fields_ = [
        ("intensity", ctypes.c_void_p),
        ("thermal", ctypes.c_void_p),
        ("readout", ctypes.c_void_p),
        ("trace", ctypes.c_void_p),
        ("tolerance", ctypes.c_double),
        ("restart", ctypes.c_int32),
        ("max_restarts", ctypes.c_int32),
        ("n_readouts", ctypes.c_int32),
        ("lanes", ctypes.c_int32),
    ]


class _SlabReport(ctypes.Structure):
    """Mirror of ak_slab_report in native/include/alkalichi/backend.h."""

    _fields_ = [
        ("residual", ctypes.c_double),
        ("tau", ctypes.c_double),
        ("operator_calls", ctypes.c_int64),
        ("formed_classes", ctypes.c_int64),
        ("checked_classes", ctypes.c_int64),
        ("sweep_bytes", ctypes.c_int64),
        ("stage_ms", ctypes.c_double * SLAB_SOLVE_STAGES),
    ]


class _SlabFine(ctypes.Structure):
    """Mirror of ak_slab_fine in native/include/alkalichi/backend.h."""

    _fields_ = [
        ("factor_x", ctypes.c_int32),
        ("factor_y", ctypes.c_int32),
        ("n_readouts", ctypes.c_int32),
        ("first_x", ctypes.c_int64),
        ("first_y", ctypes.c_int64),
        ("window_x", ctypes.c_int64),
        ("window_y", ctypes.c_int64),
        ("intensity", ctypes.c_void_p),
        ("runs", ctypes.c_void_p),
        ("thermal", ctypes.c_void_p),
        ("readout", ctypes.c_void_p),
        ("trace", ctypes.c_void_p),
    ]


class _RateContraction(ctypes.Structure):
    """Mirror of ak_rate_contraction in native/include/alkalichi/backend.h."""

    _fields_ = [
        ("n_stored", ctypes.c_int64),
        ("n_functions", ctypes.c_int64),
        ("n_columns", ctypes.c_int64),
        ("width", ctypes.c_int64),
        ("count", ctypes.c_int64),
        ("n_terms", ctypes.c_int64),
        ("n_base", ctypes.c_int64),
        ("n_out", ctypes.c_int64),
        ("table", ctypes.c_void_p),
        ("functions", ctypes.c_void_p),
        ("starts", ctypes.c_void_p),
        ("columns", ctypes.c_void_p),
        ("rows", ctypes.c_void_p),
        ("weights", ctypes.c_void_p),
        ("base", ctypes.c_void_p),
        ("base_row", ctypes.c_void_p),
        ("out_row", ctypes.c_void_p),
        ("table_precision", ctypes.c_int32),
        ("out_precision", ctypes.c_int32),
        ("n_threads", ctypes.c_int32),
    ]


class _PixelLookup(ctypes.Structure):
    """Mirror of ak_pixel_lookup in native/include/alkalichi/backend.h."""

    _fields_ = [
        ("n_nodes", ctypes.c_int64 * SIMPLEX_AXES),
        ("nodes", ctypes.c_void_p * SIMPLEX_AXES),
        ("n_axes", ctypes.c_int32),
        ("n_sets", ctypes.c_int32),
        ("n_threads", ctypes.c_int32),
        ("pixels", ctypes.POINTER(ctypes.c_int64)),
        ("values", ctypes.POINTER(ctypes.c_void_p)),
    ]


class SlabSolution(NamedTuple):
    """Result of `slab_solve`.

    Attributes:
        chi: Susceptibility on the window [Wx, Wy], complex; on the GPU from alkalichi.cuda for a
            device intensity.
        deviation: delta = F - p_th packed on the mask [V, g, P]; on the GPU from alkalichi.cuda.
        residual: Largest |b - A M y| / (tau |m (S - S0) p_th|) over the classes (relative to the
            deviation the drive builds in one dwell time): by the operator, or formed from the
            last cycle's float32 basis plus a bound of its rounding (at least the true one) when
            that met the tolerance; for a CUDA
            "mixed" or Metal plane class accepted on the device, its float32 residual plus the
            measured margin, or for a corrected start the bound of correction_bound
            (native/cpu/gmres_control.h; alkalichi.cuda.configure, alkalichi.metal.configure).
        tau: Dwell time, s.
        operator_calls: A M y calls over all classes.
        formed_classes: Classes that ended on their formed residual, without a closing
            operator call. Always 0 on Metal's pipelined steps, which close every class on
            the operator's true residual.
        checked_classes: Classes whose residual was formed in float64 (CUDA "mixed": corrected
            starts included, their correction accepted on the device or not); 0 from the CPU
            and Metal libraries.
        sweep_bytes: Bytes the vector sweeps read and write, each vector once a sweep, padding
            of the component stride included (4 per float32 basis entry, 8 per float64 one).
        stage_ms: Wall ms of the SLAB_SOLVE_STAGES stages (backend.h); solved on lanes > 1,
            the classes' stages are thread ms summed over the lanes.
    """

    chi: "np.ndarray | DeviceArray"
    deviation: "np.ndarray | DeviceArray"
    residual: float
    tau: float
    operator_calls: int
    formed_classes: int
    checked_classes: int
    sweep_bytes: int
    stage_ms: np.ndarray


class _SlabShape(NamedTuple):
    """What the wrappers check the arrays of one slab against.

    Attributes:
        window_shape: (Wx, Wy).
        n_velocity: Velocity classes V.
        n_ground: Ground states g.
        pixels: Mask pixels P, the length of a packed component.
        n_nodes: Table nodes of the generator; the per-node arrays of a solve must have as many.
        n_defect: Nodes of the second intensity axis I_d; 1 for a slab of one axis. With weights,
            the K terms per node.
        weights: Whether the slab is of AK_DEFECT_WEIGHTS (`slab_create`'s n_base).
        reduced: Whether it was made with a `Reduction`.
        listed: Whether it is of AK_DEFECT_LISTED (`slab_create` without nodes).
    """

    window_shape: tuple[int, int]
    n_velocity: int
    n_ground: int
    pixels: int
    n_nodes: int
    n_defect: int = 1
    weights: bool = False
    reduced: bool = False
    listed: bool = False

    @property
    def n_table(self) -> int:
        """Columns of the thermal, readout and trace rows: g, or g + 1 on a reduced slab."""
        return self.n_ground + self.reduced

    @property
    def node_shape(self) -> tuple[int, ...]:
        """The node axes of the tables: (n_nodes,), or (n_nodes, n_defect) with two axes or terms."""
        one_axis = self.n_defect == 1 and not self.weights
        return (self.n_nodes,) if one_axis else (self.n_nodes, self.n_defect)

    @property
    def intensity_shape(self) -> tuple[int, ...]:
        """The window intensity of a prepare or solve: [Wx, Wy], [2, Wx, Wy], [1 + 2K, Wx, Wy] or [8, Wx, Wy].

        [2, Wx, Wy] is (I_f, I_d) with two axes; [1 + 2K, Wx, Wy] is I, then the weights a_k, b_k
        of nodes i and i + 1, with weights; [8, Wx, Wy] is `listed_nodes`.
        """
        if self.listed:
            axes = 2 * CORNERS
        elif self.weights:
            axes = 1 + 2 * self.n_defect
        else:
            axes = len(self.node_shape)
        return self.window_shape if axes == 1 else (axes, *self.window_shape)


_SLABS: dict[int, _SlabShape] = {}  # shapes of the live slabs, by id


class _Lapack(ctypes.Structure):
    """ctypes mirror of ak_lapack: the LAPACK addresses in LAPACK_ROUTINES order."""

    _fields_ = [(name, ctypes.c_void_p) for name in LAPACK_ROUTINES]


def _library_path(name: str) -> pathlib.Path | None:
    """Path of the installed shared library `name`, or None if the package or the file is absent."""
    try:
        files = importlib.metadata.distribution("alkalichi").files
    except importlib.metadata.PackageNotFoundError:
        return None
    if files is None:
        return None
    suffixed = {name + suffix for suffix in LIBRARY_SUFFIXES}
    for entry in files:
        if entry.name in suffixed:
            path = pathlib.Path(entry.locate())
            return path if path.exists() else None
    return None


def _capsule_address(capsule: object) -> int:
    """Raw address held by a PyCapsule; its name is read from the capsule."""
    get_name = ctypes.pythonapi.PyCapsule_GetName
    get_name.restype = ctypes.c_char_p
    get_name.argtypes = (ctypes.py_object,)
    get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    get_pointer.restype = ctypes.c_void_p
    get_pointer.argtypes = (ctypes.py_object, ctypes.c_char_p)
    return int(get_pointer(capsule, get_name(capsule)))


def _declare(lib: ctypes.CDLL) -> None:
    """Set the ctypes signatures of the functions called from Python."""
    lib.ak_plan_create.argtypes = (
        ctypes.POINTER(_System),
        ctypes.POINTER(ctypes.c_int64),
    )
    lib.ak_plan_create.restype = ctypes.c_int
    lib.ak_plan_destroy.argtypes = (ctypes.c_int64,)
    lib.ak_plan_destroy.restype = ctypes.c_int
    lib.ak_cpu_set_lapack.argtypes = (ctypes.POINTER(_Lapack),)
    lib.ak_cpu_set_lapack.restype = ctypes.c_int
    lib.ak_cpu_plan_rank_oe.argtypes = (ctypes.c_int64,)
    lib.ak_cpu_plan_rank_oe.restype = ctypes.c_int64
    lib.ak_cpu_min_rank.argtypes = ()
    lib.ak_cpu_min_rank.restype = ctypes.c_int32
    lib.ak_cpu_avx2_selected.argtypes = ()
    lib.ak_cpu_avx2_selected.restype = ctypes.c_int32
    lib.ak_poles.argtypes = (
        ctypes.c_int64,
        ctypes.POINTER(_Context),
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    lib.ak_poles.restype = ctypes.c_int
    lib.ak_table.argtypes = (
        ctypes.c_int64,
        ctypes.POINTER(_Context),
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    lib.ak_table.restype = ctypes.c_int
    lib.ak_combine.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_int64,
    )
    lib.ak_combine.restype = ctypes.c_int
    lib.ak_cylinder_flux.argtypes = (
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
    )
    lib.ak_cylinder_flux.restype = ctypes.c_int
    lib.ak_contract_rates.argtypes = (
        ctypes.POINTER(_RateContraction),
        ctypes.c_void_p,
    )
    lib.ak_contract_rates.restype = ctypes.c_int
    lib.ak_used_nodes.argtypes = (
        ctypes.POINTER(_PixelLookup),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    )
    lib.ak_used_nodes.restype = ctypes.c_int
    lib.ak_solve.argtypes = (
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    lib.ak_solve.restype = ctypes.c_int
    lib.ak_slab_prepare.argtypes = (
        ctypes.c_int64,
        ctypes.POINTER(_Context),
        ctypes.c_double,
        ctypes.c_void_p,
    )
    lib.ak_slab_prepare.restype = ctypes.c_int
    lib.ak_slab_apply.argtypes = (
        ctypes.c_int64,
        ctypes.POINTER(_Context),
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    lib.ak_slab_apply.restype = ctypes.c_int
    _declare_slab(lib)
    _declare_fine_chi(lib)


def _declare_fine_chi(lib: ctypes.CDLL) -> None:
    """Set the ctypes signature of ak_slab_fine_chi (backend.h; the Metal and CUDA libraries' too)."""
    lib.ak_slab_fine_chi.argtypes = (
        ctypes.c_int64,
        ctypes.POINTER(_Context),
        ctypes.POINTER(_SlabFine),
        ctypes.c_void_p,
        ctypes.c_void_p,
    )
    lib.ak_slab_fine_chi.restype = ctypes.c_int


def _declare_slab(lib: ctypes.CDLL) -> None:
    """Set the ctypes signatures of the ak_slab_* functions the CPU, CUDA and Metal libraries share (backend.h)."""
    lib.ak_slab_create.argtypes = (
        ctypes.POINTER(_SlabMedium),
        ctypes.POINTER(ctypes.c_int64),
    )
    lib.ak_slab_create.restype = ctypes.c_int
    lib.ak_slab_destroy.argtypes = (ctypes.c_int64,)
    lib.ak_slab_destroy.restype = ctypes.c_int
    lib.ak_slab_set_tables.argtypes = (
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
    )
    lib.ak_slab_set_tables.restype = ctypes.c_int
    lib.ak_slab_solve.argtypes = (
        ctypes.c_int64,
        ctypes.POINTER(_Context),
        ctypes.POINTER(_SlabProblem),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(_SlabReport),
    )
    lib.ak_slab_solve.restype = ctypes.c_int


def _cython_lapack():
    """The scipy cython_lapack module (a compiled module without type stubs)."""
    return importlib.import_module("scipy.linalg.cython_lapack")


def _bind_lapack(lib: ctypes.CDLL) -> bool:
    """Pass the scipy LAPACK routines to the library; True if it accepted all of them."""
    addresses = [
        _capsule_address(_cython_lapack().__pyx_capi__[name])
        for name in LAPACK_ROUTINES
    ]
    routines = _Lapack(*addresses)
    return lib.ak_cpu_set_lapack(ctypes.pointer(routines)) == AK_OK


def _abi_version(lib: ctypes.CDLL, symbol: str = "ak_cpu_abi_version") -> int | None:
    """ABI version library lib reports by function symbol; None for a build that predates it."""
    try:
        version = getattr(lib, symbol)
    except AttributeError:
        return None
    else:
        version.argtypes = ()
        version.restype = ctypes.c_int32
        return int(version())


def _warn_abi(
    kind: str, path: pathlib.Path, found: int | None, consequence: str, rebuild: str
) -> None:
    """Warn that the library at path is not used: it reports ABI version found, not ABI_VERSION."""
    reported = "no ABI version" if found is None else f"ABI version {found}"
    warnings.warn(
        f"{kind} {path} reports {reported}, alkalichi expects {ABI_VERSION}: "
        f"it is not used, so {consequence}; rebuild it ({rebuild})",
        UserWarning,
    )


def _check_even(multiplier: np.ndarray, backend: str) -> None:
    """Raise ValueError unless the rfft2 multiplier [Bx, By // 2 + 1] is even, m(-k) = m(k)."""
    mirror = (-np.arange(multiplier.shape[0])) % multiplier.shape[0]
    if not np.array_equal(multiplier, multiplier[mirror]):
        raise ValueError(
            f"the {backend} slab needs an even multiplier, m(-kx, ky) = m(kx, ky), as kernel_multiplier's"
        )


@functools.cache
def _load() -> ctypes.CDLL | None:
    """The CPU library with LAPACK bound, or None if it is not installed, fails to load, has another ABI or lacks LAPACK.

    Every cause but a library that is not installed issues a UserWarning.
    """
    path = _library_path(LIBRARY)
    if path is None:
        return None
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as error:
        warnings.warn(
            f"native library {path} does not load ({error}): build_chi_table uses the direct method",
            UserWarning,
        )
        return None
    found = _abi_version(lib)
    if found != ABI_VERSION:
        _warn_abi(
            "native library",
            path,
            found,
            "build_chi_table uses the direct method",
            "uv sync --reinstall-package alkalichi",
        )
        return None  # stale build: its structs and symbols may not match _System, _Context, _declare
    else:
        _declare(lib)
    if not _bind_lapack(lib):
        warnings.warn(
            f"native library {path} refused scipy's LAPACK routines: build_chi_table uses the direct method",
            UserWarning,
        )
        return None
    _register_ffi(lib)
    return lib


def _register_ffi(lib: ctypes.CDLL) -> None:
    """Register the XLA FFI handlers."""
    for name in (FFI_TABLE, FFI_TABLE_JVP, FFI_PUMPING):
        jax.ffi.register_ffi_target(
            name, jax.ffi.pycapsule(getattr(lib, name)), platform="cpu"
        )


def available() -> bool:
    """True iff the CPU library is installed, loads, matches ABI_VERSION and has its LAPACK routines bound."""
    return _load() is not None


def _library() -> ctypes.CDLL:
    """The loaded CPU library; RuntimeError if it is not available."""
    lib = _load()
    if lib is None:
        raise RuntimeError("native extension not built")
    else:
        return lib


def _status_error(function: str, code: int) -> RuntimeError:
    """RuntimeError naming the failed C function and its ak_status, by value and name."""
    name = AK_STATUS_NAMES[code] if 0 <= code < len(AK_STATUS_NAMES) else "unknown"
    return RuntimeError(f"{function} failed with status {code} ({name})")


def _check_status(function: str, status: int) -> None:
    """Raise _status_error(function, status) unless status is AK_OK."""
    if status != AK_OK:
        raise _status_error(function, status)


def _precision_code(precision: str) -> int:
    """ak_precision value of a precision name; ValueError if it is not in PRECISIONS."""
    if precision not in PRECISIONS:
        raise ValueError(f"unknown precision {precision!r}; known: {tuple(PRECISIONS)}")
    else:
        return PRECISIONS[precision]


def _level_signs(labels: tuple[Level, ...]) -> np.ndarray:
    """s_a = (-1)^F_a, times -1 on ground levels."""
    return np.array(
        [
            (-1.0) ** level.f * (-1.0 if level.manifold == "ground" else 1.0)
            for level in labels
        ]
    )


def _mirrored(level: Level) -> Level:
    """The level with -m; the caller has checked that m is set."""
    if level.m is None:
        raise ValueError("reflection needs magnetic sublevels")
    return Level(level.manifold, level.f, -level.m)


def reflection(basis: Basis) -> np.ndarray | None:
    """Real x-space matrix of the reflection m -> -m with level signs; None if any level has no m."""
    labels = basis.labels
    if any(level.m is None for level in labels):
        return None
    n = len(labels)
    pi = np.array([labels.index(_mirrored(level)) for level in labels])
    u = np.zeros((n, n))
    u[pi, np.arange(n)] = _level_signs(labels)
    v, w = hermitian_maps(n)
    keep = delta_m_sector(basis)
    return to_real(np.kron(u, u), v, w)[np.ix_(keep, keep)]


def orbit_basis(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Representatives (ascending, reps[0] == 0) and orbit basis [n_x, n_kept] of the signed permutation p."""
    n = len(p)
    seen = np.zeros(n, dtype=bool)
    reps: list[int] = []
    cols: list[np.ndarray] = []
    for i in range(n):
        if seen[i]:
            continue
        j = int(np.nonzero(p[:, i])[0][0])
        sigma = p[j, i]
        seen[i] = seen[j] = True
        if j == i and sigma < 0:
            continue  # fixed with sign -1: zero in every symmetric solution
        reps.append(i)
        col = np.zeros(n)
        col[i] = 1.0
        if j != i:
            col[j] = sigma
        cols.append(col)
    return np.array(reps, dtype=np.int64), np.array(cols).T


def within_reflection_rtol(residual: np.ndarray, scale: np.ndarray) -> bool:
    """max|residual| <= REFLECTION_RTOL * max|scale|."""
    return float(np.max(np.abs(residual), initial=0.0)) <= REFLECTION_RTOL * float(
        np.max(np.abs(scale), initial=0.0)
    )


def _is_reflection_symmetric(p: np.ndarray, sup: SuperOperators, line: str) -> bool:
    """True if p commutes with the raw term matrices and fixes the thermal, trace and readout vectors."""
    terms = [
        np.asarray(t, dtype=float)
        for t in (
            sup.constant,
            sup.detuning[line],
            sup.rabi[line],
            sup.self_broadening[line],
            sup.transit,
            sup.ground_relaxation,
        )
    ]
    thermal = np.asarray(sup.thermal, dtype=float)
    trace = np.asarray(sup.trace_row, dtype=float)
    readout = np.asarray(sup.readout[line])
    commute = all(within_reflection_rtol(p @ t - t @ p, t) for t in terms)
    fixed = (
        within_reflection_rtol(p @ thermal - thermal, thermal)
        and within_reflection_rtol(trace @ p - trace, trace)
        and within_reflection_rtol(readout @ p - readout, readout)
    )
    return commute and fixed


def _doppler_ratio(width: float, lead_width: float) -> float:
    """k_l / k_lead from the two Doppler widths k u; 0 when neither line has a Doppler shift.

    Raises:
        ValueError: If only the lead line has no Doppler width: theta cannot carry the shift.
    """
    match (lead_width != 0.0, width == 0.0):
        case (True, _):
            return width / lead_width
        case (False, True):
            return 0.0
        case _:
            raise ValueError(
                f"the lead drive has no Doppler width but another line has {width} rad/s"
            )


def _drive_terms(
    sup: SuperOperators, drives: Sequence[Drive], doppler_widths: Mapping[str, float]
) -> np.ndarray:
    """(6, n, n) term matrices of drives seen by one velocity class; drives[0] leads.

    theta is the lead's velocity_theta row: Delta_lead - k_lead u x, Gamma_self,lead,
    Gamma_t, R_SE. Drive l sees Delta_l - k_l u x = rho_l (Delta_lead - k_lead u x) +
    (Delta_l - rho_l Delta_lead), rho_l = k_l / k_lead, so term 1 is sum_l rho_l detuning[l]
    and term 0 adds (Delta_l - rho_l Delta_lead) detuning[l] + Gamma_self,l self[l] of every
    other drive. Term 2 is sum_l drive.rabi * rabi[l]: with drive.rabi the components
    Omega_l / s of a direction, theta's Omega is the length s along that ray. The lead's
    self_broadening is theta's. One drive with rabi 1 gives the one-line terms bit for bit.
    Row 0 is zero except the trace row of term 0.

    Raises:
        ValueError: If a drive has radiation trapping (no pole term carries it), or by
            _doppler_ratio.
    """
    if any(np.any(np.asarray(drive.trapping, dtype=float) != 0.0) for drive in drives):
        raise ValueError("the pole terms have no radiation-trapping term")
    else:
        lead = drives[0]
    lead_width = float(doppler_widths[lead.line])
    constant = np.asarray(sup.constant, dtype=float)
    detuning = np.asarray(sup.detuning[lead.line], dtype=float)
    rabi = np.asarray(lead.rabi, dtype=float) * np.asarray(
        sup.rabi[lead.line], dtype=float
    )
    for drive in drives[1:]:
        ratio = _doppler_ratio(float(doppler_widths[drive.line]), lead_width)
        line_detuning = np.asarray(sup.detuning[drive.line], dtype=float)
        constant = (
            constant
            + (
                np.asarray(drive.detuning, dtype=float)
                - ratio * np.asarray(lead.detuning, dtype=float)
            )
            * line_detuning
            + np.asarray(drive.self_broadening, dtype=float)
            * np.asarray(sup.self_broadening[drive.line], dtype=float)
        )
        detuning = detuning + ratio * line_detuning
        rabi = rabi + np.asarray(drive.rabi, dtype=float) * np.asarray(
            sup.rabi[drive.line], dtype=float
        )
    terms = np.stack(
        [
            constant,
            detuning,
            rabi,
            np.asarray(sup.self_broadening[lead.line], dtype=float),
            np.asarray(sup.transit, dtype=float),
            np.asarray(sup.ground_relaxation, dtype=float),
        ]
    )
    terms[:, 0, :] = 0.0
    terms[0, 0, :] = np.asarray(sup.trace_row, dtype=float)
    return terms


def _term_matrices(sup: SuperOperators, line: str) -> np.ndarray:
    """(6, n, n) term matrices of one driven line in steady.py order (_drive_terms of one drive)."""
    return _drive_terms(sup, (Drive(line, 0.0, 1.0, 0.0),), {line: 0.0})


def _term_rhs(thermal: np.ndarray) -> np.ndarray:
    """(6, n) with b = sum_p theta_p rhs_p: rhs_0 = e_0 (trace condition), rhs_4 = -thermal with entry 0 zeroed."""
    rhs = np.zeros((N_TERMS, thermal.size))
    rhs[0, 0] = 1.0
    rhs[4] = -thermal
    rhs[4, 0] = 0.0
    return rhs


def _propagate(
    colour: np.ndarray, stack: list[int], neighbours: np.ndarray, expected: int
) -> None:
    """Give uncoloured neighbours `expected`; raise if a coloured neighbour disagrees."""
    for j in neighbours:
        if colour[j] < 0:
            colour[j] = expected
            stack.append(int(j))
        elif colour[j] != expected:
            raise ValueError("no field-parity split: conflicting colours")


def _flood(
    colour: np.ndarray, same: np.ndarray, cross: np.ndarray, stack: list[int]
) -> None:
    """Colour the component of the states on the stack: non-Rabi edges keep the colour, Rabi edges flip it."""
    while stack:
        i = stack.pop()
        _propagate(colour, stack, np.nonzero(same[i])[0], colour[i])
        _propagate(colour, stack, np.nonzero(cross[i])[0], 1 - colour[i])


def _colour(same: np.ndarray, cross: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """2-colouring: the seed components first (seeds coloured 0), then every other component from its lowest state."""
    colour = np.full(same.shape[0], -1)
    colour[seeds] = 0
    _flood(colour, same, cross, [int(s) for s in seeds])
    for start in range(colour.size):
        if colour[start] < 0:
            colour[start] = 0
            _flood(colour, same, cross, [start])
    return colour


def parity_split(terms: np.ndarray, rhs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Even and odd state indices from the field-parity 2-colouring.

    The source-touched states are coloured even first. Each component left uncoloured is then coloured from its
    lowest state, starting at even, so a component with no source state is split the same way. A conflict inside
    one component raises ValueError.
    """
    same = np.any(terms[[0, 1, 3, 4, 5]] != 0, axis=0)
    same = same | same.T
    cross = terms[RABI_TERM] != 0
    cross = cross | cross.T
    colour = _colour(same, cross, np.nonzero(np.any(rhs != 0, axis=0))[0])
    return np.nonzero(colour == 0)[0], np.nonzero(colour == 1)[0]


def interpolative(block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Columns P (pivoted, sorted) and factor Q with block ~= P Q, residual within ID_RTOL relative."""
    _, pivots = sl.qr(block, mode="r", pivoting=True)
    rank = int(np.linalg.matrix_rank(block))
    columns = block[:, np.sort(pivots[:rank])]
    factor = np.linalg.lstsq(columns, block, rcond=None)[0]
    scale = float(np.max(np.abs(block), initial=0.0))
    residual = float(np.max(np.abs(columns @ factor - block), initial=0.0))
    if residual > ID_RTOL * scale:
        raise ValueError(
            f"interpolative decomposition residual {residual} exceeds ID_RTOL"
        )
    return columns, factor


def min_degree_order(pattern: np.ndarray) -> np.ndarray:
    """Greedy minimum-degree elimination order of pattern | pattern.T | I, ties to the lowest index."""
    n = pattern.shape[0]
    graph = pattern | pattern.T | np.eye(n, dtype=bool)
    alive = np.ones(n, dtype=bool)
    order: list[int] = []
    for _ in range(n):
        degree = np.where(alive, graph[:, alive].sum(1), DEAD_DEGREE)
        k = int(np.argmin(degree))
        order.append(k)
        neighbours = np.nonzero(graph[k] & alive)[0]
        neighbours = neighbours[neighbours != k]
        graph[np.ix_(neighbours, neighbours)] = True
        alive[k] = False
    return np.array(order)


def _filled(pattern: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Filled pattern of the elimination order (fill-in of every pivot step), in permuted positions."""
    n = len(order)
    f = pattern[np.ix_(order, order)].copy()
    for k in range(n):
        rows = np.nonzero(f[k + 1 :, k])[0] + k + 1
        cols = np.nonzero(f[k, k + 1 :])[0] + k + 1
        f[np.ix_(rows, cols)] = True
    return f


def _predecessors(f: np.ndarray) -> list[set[int]]:
    """For each position, the earlier positions it shares a filled entry with."""
    s = f | f.T
    return [{int(j) for j in np.nonzero(s[k, :k])[0]} for k in range(f.shape[0])]


def _step_cost(
    k: int,
    f: np.ndarray,
    aug: np.ndarray,
    done: np.ndarray,
    touched: np.ndarray,
    acc: np.ndarray,
) -> int:
    """Live values added by pivot k minus those it retires."""
    n = f.shape[0]
    rows = [int(i) for i in np.nonzero(f[:, k])[0] if not done[i] and i != k]
    cols = [int(j) for j in np.nonzero(aug[k])[0] if j == n or (not done[j] and j != k)]
    new = (
        sum(1 for i in rows for j in cols if not touched[i, j])
        + sum(1 for i in rows if not touched[i, k])
        + sum(1 for j in cols if not touched[k, j])
        + LIVE_PER_ACCUMULATOR * sum(1 for j in cols if j < n and not acc[j])
    )
    gone = (
        sum(1 for i in rows if touched[i, k])
        + sum(1 for j in cols if touched[k, j])
        + LIVE_PER_ACCUMULATOR * int(acc[k])
    )
    return new - gone


def _mark_step(
    k: int,
    f: np.ndarray,
    aug: np.ndarray,
    done: np.ndarray,
    touched: np.ndarray,
    acc: np.ndarray,
) -> None:
    """Record the live entries touched by pivot k once it is done."""
    n = f.shape[0]
    rows = [int(i) for i in np.nonzero(f[:, k])[0] if not done[i]]
    cols = [int(j) for j in np.nonzero(aug[k])[0] if j == n or not done[j]]
    for i in rows:
        for j in cols:
            touched[i, j] = True
    for j in cols:
        if j < n:
            acc[j] = True


def _greedy_sequence(f: np.ndarray, pred: list[set[int]]) -> list[int]:
    """Topological order of the filled DAG, picking the ready position that adds the fewest live values."""
    n = f.shape[0]
    aug = np.concatenate([f, np.ones((n, 1), dtype=bool)], 1)
    done = np.zeros(n, dtype=bool)
    touched = np.zeros((n, n + 1), dtype=bool)
    acc = np.zeros(n, dtype=bool)
    seq: list[int] = []
    for _ in range(n):
        ready = [k for k in range(n) if not done[k] and all(done[j] for j in pred[k])]
        k = min((_step_cost(c, f, aug, done, touched, acc), c) for c in ready)[1]
        seq.append(k)
        done[k] = True
        _mark_step(k, f, aug, done, touched, acc)
    return seq


def live_order(pattern: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Reorder `order` topologically without changing its fill, to lower the live-value count."""
    n = len(order)
    f = _filled(pattern | np.eye(n, dtype=bool), order)
    return np.asarray(order)[_greedy_sequence(f, _predecessors(f))]


def _pack(
    terms: np.ndarray,
    rhs: np.ndarray,
    readout: np.ndarray,
    pattern: np.ndarray,
    order: np.ndarray,
    even: np.ndarray,
    odd: np.ndarray,
) -> dict[str, np.ndarray]:
    """ABI arrays of a reduced system: union COO pattern, parity factors and readout (re, im)."""
    row, col = np.nonzero(pattern)
    rabi = terms[RABI_TERM]
    p_e, q_e = interpolative(rabi[np.ix_(even, odd)])
    p_o, q_o = interpolative(rabi[np.ix_(odd, even)])
    return {
        "terms": terms,
        "rhs": np.require(rhs, dtype=np.float64, requirements=HOST_LAYOUT),
        "readout": np.require(
            np.stack([readout.real, readout.imag], axis=1),
            dtype=np.float64,
            requirements=HOST_LAYOUT,
        ),
        "row": row.astype(np.int32),
        "col": col.astype(np.int32),
        "values": np.require(
            terms[:, row, col], dtype=np.float64, requirements=HOST_LAYOUT
        ),
        "order": order.astype(np.int32),
        "even": even.astype(np.int32),
        "odd": odd.astype(np.int32),
        "p_e": np.require(p_e, dtype=np.float64, requirements=HOST_LAYOUT),
        "q_e": np.require(q_e, dtype=np.float64, requirements=HOST_LAYOUT),
        "p_o": np.require(p_o, dtype=np.float64, requirements=HOST_LAYOUT),
        "q_o": np.require(q_o, dtype=np.float64, requirements=HOST_LAYOUT),
    }


class SystemStructure(NamedTuple):
    """Union sparsity pattern, elimination order and field-parity split of a term stack."""

    pattern: np.ndarray
    order: np.ndarray
    even: np.ndarray
    odd: np.ndarray


def system_structure(terms: np.ndarray, rhs: np.ndarray) -> SystemStructure:
    """SystemStructure of terms (6, n, n) and rhs (6, n): what _pack needs besides the values."""
    pattern = np.any(terms != 0, axis=0)
    even, odd = parity_split(terms, rhs)
    return SystemStructure(
        pattern, live_order(pattern, min_degree_order(pattern)), even, odd
    )


def system_arrays(
    sup: SuperOperators, line: str, basis: Basis
) -> dict[str, np.ndarray]:
    """ABI arrays of the system for one driven line, reflection-reduced when the symmetry holds."""
    terms = _term_matrices(sup, line)
    rhs = _term_rhs(np.asarray(sup.thermal, dtype=float))
    readout = np.asarray(sup.readout[line], dtype=complex)
    p = reflection(basis)
    if p is not None and _is_reflection_symmetric(p, sup, line):
        reps, orbit = orbit_basis(p)
        terms = terms[:, reps, :] @ orbit
        rhs = rhs[:, reps]
        readout = readout @ orbit
    return _pack(terms, rhs, readout, *system_structure(terms, rhs))


def _system_struct(arrays: dict[str, np.ndarray]) -> _System:
    """Ctypes ak_system pointing at the arrays, which the caller keeps alive for the call."""
    system = _System(
        n=arrays["order"].size,
        nnz=arrays["row"].size,
        n_even=arrays["even"].size,
        n_odd=arrays["odd"].size,
        rank_eo=arrays["p_e"].shape[1],
        rank_oe=arrays["p_o"].shape[1],
    )
    for name in _SYSTEM_POINTERS:
        setattr(system, name, arrays[name].ctypes.data)
    return system


def _create_plan(arrays: dict[str, np.ndarray]) -> tuple[int, int]:
    """Call ak_plan_create; returns (status, plan id)."""
    lib = _library()
    system = _system_struct(arrays)
    out = ctypes.c_int64(0)
    status = lib.ak_plan_create(ctypes.pointer(system), ctypes.pointer(out))
    return int(status), int(out.value)


_PLANS: dict[tuple[int, str], tuple[SuperOperators, Basis, int]] = {}


def plan(sup: SuperOperators, line: str, basis: Basis) -> int:
    """Plan id of the system for one driven line, created once per (sup, line) and kept alive with its inputs."""
    key = (id(sup), line)
    if key not in _PLANS:
        status, plan_id = _create_plan(system_arrays(sup, line, basis))
        if status != AK_OK:
            raise _status_error("ak_plan_create", status)
        _PLANS[key] = (sup, basis, plan_id)
    return _PLANS[key][2]


def _check_direct_shapes(theta: np.ndarray, tangents: np.ndarray | None) -> None:
    """Raise ValueError unless theta is [B, N_TERMS] and dtheta is [n_dir, B, N_TERMS]."""
    if theta.ndim != MATRIX_NDIM or theta.shape[-1] != N_TERMS:
        raise ValueError(f"theta must have shape [B, {N_TERMS}], got {theta.shape}")
    if tangents is None:
        return
    if tangents.ndim != TENSOR_NDIM or tangents.shape[1:] != (theta.shape[0], N_TERMS):
        raise ValueError(
            f"dtheta must have shape [n_dir, {theta.shape[0]}, {N_TERMS}], got {tangents.shape}"
        )


def min_rank() -> int:
    """Smallest even-to-odd coupling rank r the pole kernels take (MIN_RANK in native/cpu/checks.cpp).

    Returns:
        The limit, read from the loaded library.

    Raises:
        RuntimeError: If the native extension is not built.
    """
    return int(_library().ak_cpu_min_rank())


def avx2_selected() -> bool:
    """Whether the AVX2 and FMA kernels run (`avx2_selected` in native/cpu/isa.h).

    Returns:
        False on a CPU or a build without AVX2 and FMA, and when the environment variable
        ALKALICHI_CPU_BASELINE is 1; it is read at every call.

    Raises:
        RuntimeError: If the native extension is not built.
    """
    return bool(_library().ak_cpu_avx2_selected())


def plan_rank(plan_id: int) -> int:
    """Rank r of the even-to-odd coupling R_oe of a plan: the number of poles per velocity class.

    Args:
        plan_id: Plan id from `plan`.

    Returns:
        r, the column count of the plan's p_o factor.

    Raises:
        RuntimeError: If the native extension is not built or the plan id is unknown.
    """
    rank = int(_library().ak_cpu_plan_rank_oe(plan_id))
    if rank < 0:
        raise RuntimeError(f"unknown plan id {plan_id}")
    else:
        return rank


def below_min_rank(rank: int) -> bool:
    """Whether the pole kernels reject an even-to-odd coupling rank r, i.e. r < `min_rank()`.

    Args:
        rank: Even-to-odd coupling rank r of a plan (`plan_rank`).

    Returns:
        True if r is below the limit.

    Raises:
        RuntimeError: If the native extension is not built.
    """
    return rank < min_rank()


def rank_limit_message(rank: int) -> str:
    """Sentence naming a coupling rank r below the pole kernels' limit, and the limit.

    Args:
        rank: Even-to-odd coupling rank r of a plan (`plan_rank`).

    Returns:
        The sentence, without a final full stop.

    Raises:
        RuntimeError: If the native extension is not built.
    """
    return (
        f"the even-to-odd coupling of this basis has rank r = {rank}, below "
        f"MIN_RANK = {min_rank()} of the native pole kernels (native/cpu/checks.cpp)"
    )


def check_pole_rank(plan_id: int) -> int:
    """Rank r of the plan, checked against the pole kernels' limit `min_rank()`.

    Args:
        plan_id: Plan id from `plan`.

    Returns:
        r, the number of poles per velocity class.

    Raises:
        ValueError: If r < `min_rank()`; the direct solvers have no such limit.
        RuntimeError: If the native extension is not built or the plan id is unknown.
    """
    rank = plan_rank(plan_id)
    if below_min_rank(rank):
        raise ValueError(
            f"{rank_limit_message(rank)}; use the direct solvers "
            "(alkalichi.susceptibility; build_chi_table uses them on its own)"
        )
    else:
        return rank


def poles(
    plan_id: int, theta: np.ndarray, *, cond_max: float = 0.0
) -> dict[str, np.ndarray]:
    """Parity pole setup of each velocity class, float64, threaded over classes.

    theta is [V, N_TERMS] (the Rabi column is ignored). cond_max = 0 means the ABI default.
    Returns mu and gamma complex128 [V, rank_oe], slope and cubic complex128 [V] and int32
    status [V]: 0 poles, 1 fallback (mu and gamma zero), 2 singular sector block (all NaN).
    A class with NaN or inf in theta (outside the Rabi column) gets status 1 and non-finite slope
    and cubic; the other classes are unaffected. ValueError if the plan's rank r is below
    `min_rank()` (see `check_pole_rank`); RuntimeError for an unknown plan id.
    """
    theta = np.require(theta, dtype=np.float64, requirements=HOST_LAYOUT)
    _check_direct_shapes(theta, None)
    if theta.shape[0] == 0:
        raise ValueError("theta needs at least one velocity class")
    elif not cond_max >= 0.0:
        raise ValueError(f"cond_max must be >= 0 (0 = ABI default), got {cond_max}")
    lib = _library()
    rank = check_pole_rank(plan_id)
    n_velocity = theta.shape[0]
    mu = np.empty((n_velocity, rank), dtype=np.complex128)
    gamma = np.empty((n_velocity, rank), dtype=np.complex128)
    slope = np.empty(n_velocity, dtype=np.complex128)
    cubic = np.empty(n_velocity, dtype=np.complex128)
    status = np.empty(n_velocity, dtype=np.int32)
    context = _Context(None, AK_HOST, N_THREADS, PRECISIONS["float64"], cond_max)
    code = int(
        lib.ak_poles(
            plan_id,
            ctypes.pointer(context),
            n_velocity,
            theta.ctypes.data,
            0,
            None,
            mu.ctypes.data,
            gamma.ctypes.data,
            None,
            None,
            slope.ctypes.data,
            cubic.ctypes.data,
            None,
            None,
            status.ctypes.data,
        )
    )
    if code != AK_OK:
        raise _status_error("ak_poles", code)
    return {"mu": mu, "gamma": gamma, "slope": slope, "cubic": cubic, "status": status}


def table(
    plan_id: int,
    theta: np.ndarray,
    weight: np.ndarray,
    rabi: np.ndarray,
    dtheta: np.ndarray | None = None,
    *,
    precision: str = "float64",
    cond_max: float = 0.0,
) -> dict[str, np.ndarray | None]:
    """Susceptibility sums chi_k = sum_v w_v c_v(Omega_k)/Omega_k over the velocity classes.

    theta is [V, N_TERMS] (the Rabi column is ignored), weight [V], rabi [N] (Omega per node).
    Returns complex128 chi [N], slope and cubic [] (weighted sums over classes) and int32
    status [V]. Status-1 classes come from the LU at every node; status-2 classes give NaN.
    A status-1 class at Omega = 0 gives NaN (the pole path gives the exact weak-field limit).
    NaN or inf in theta[v] makes class v status 1, so chi, slope and cubic are not finite.
    NaN or inf in rabi or weight propagates to its lane or class.
    cond_max = 0 means the ABI default.
    dtheta [n_dir, V, N_TERMS] (Rabi column 0) adds the tangents dchi [n_dir, N], dslope and
    dcubic [n_dir] (None without dtheta). With dtheta the setup takes the geev path, whose
    condition (1-norm of the eigenvector matrix) is stricter: more classes may fall back to LU.
    ValueError if the plan's rank r is below `min_rank()` (see `check_pole_rank`);
    RuntimeError for an unknown plan id.
    """
    theta = np.require(theta, dtype=np.float64, requirements=HOST_LAYOUT)
    weight = np.require(weight, dtype=np.float64, requirements=HOST_LAYOUT)
    rabi = np.require(rabi, dtype=np.float64, requirements=HOST_LAYOUT)
    tangents = (
        None
        if dtheta is None
        else np.require(dtheta, dtype=np.float64, requirements=HOST_LAYOUT)
    )
    _check_direct_shapes(theta, tangents)
    if theta.shape[0] == 0:
        raise ValueError("theta needs at least one velocity class")
    elif weight.shape != (theta.shape[0],):
        raise ValueError(
            f"weight must have shape [{theta.shape[0]}], got {weight.shape}"
        )
    elif rabi.ndim != 1 or rabi.shape[0] == 0:
        raise ValueError(f"rabi must be a non-empty [N] array, got shape {rabi.shape}")
    elif not cond_max >= 0.0:
        raise ValueError(f"cond_max must be >= 0 (0 = ABI default), got {cond_max}")
    precision_code = _precision_code(precision)
    lib = _library()
    check_pole_rank(plan_id)
    n_velocity = theta.shape[0]
    n_rabi = rabi.shape[0]
    chi = np.empty((n_rabi, COMPLEX_PARTS), dtype=np.float64)
    slope = np.empty(COMPLEX_PARTS, dtype=np.float64)
    cubic = np.empty(COMPLEX_PARTS, dtype=np.float64)
    status = np.empty(n_velocity, dtype=np.int32)
    n_dir = 0 if tangents is None else tangents.shape[0]
    dchi = np.empty((n_dir, n_rabi, COMPLEX_PARTS), dtype=np.float64)
    dslope = np.empty((n_dir, COMPLEX_PARTS), dtype=np.float64)
    dcubic = np.empty((n_dir, COMPLEX_PARTS), dtype=np.float64)
    context = _Context(None, AK_HOST, N_THREADS, precision_code, cond_max)
    code = int(
        lib.ak_table(
            plan_id,
            ctypes.pointer(context),
            n_velocity,
            theta.ctypes.data,
            weight.ctypes.data,
            n_dir,
            None if tangents is None else tangents.ctypes.data,
            n_rabi,
            rabi.ctypes.data,
            chi.ctypes.data,
            dchi.ctypes.data,
            slope.ctypes.data,
            cubic.ctypes.data,
            dslope.ctypes.data,
            dcubic.ctypes.data,
            status.ctypes.data,
        )
    )
    if code != AK_OK:
        raise _status_error("ak_table", code)
    has_tangents = tangents is not None
    return {
        "chi": chi.view(np.complex128)[:, 0],
        "slope": slope.view(np.complex128)[0],
        "cubic": cubic.view(np.complex128)[0],
        "status": status,
        "dchi": dchi.view(np.complex128)[..., 0] if has_tangents else None,
        "dslope": dslope.view(np.complex128)[:, 0] if has_tangents else None,
        "dcubic": dcubic.view(np.complex128)[:, 0] if has_tangents else None,
    }


def pole_sums(
    theta: jax.Array, weight: jax.Array, rabi: jax.Array, plan_id: int, precision: str
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """`table` as one XLA FFI call, traceable under jit (tangents: `pole_sums_jvp`).

    theta [V, N_TERMS], weight [V], rabi [N] must be float64. Returns chi [N, 2] and slope, cubic [2]
    as (re, im) pairs, and int32 status [V]; same sums and status codes as `table`. The call is
    asynchronous: block on its results before `ak_plan_destroy` frees the plan it reads.
    ValueError for an unknown precision or a plan rank r below `min_rank()` (checked at trace
    time, see `check_pole_rank`); RuntimeError for an unknown plan id.
    The call runs on the CPU device whatever JAX's default device is (the FFI target is CPU
    only); under a caller's jax.jit, commit the inputs to the CPU device (jax.device_put).
    """
    _library()  # loaded, FFI target registered
    code = _precision_code(precision)
    check_pole_rank(plan_id)
    n_velocity = theta.shape[0]
    shapes = (
        jax.ShapeDtypeStruct((rabi.shape[0], COMPLEX_PARTS), jnp.float64),
        jax.ShapeDtypeStruct((COMPLEX_PARTS,), jnp.float64),
        jax.ShapeDtypeStruct((COMPLEX_PARTS,), jnp.float64),
        jax.ShapeDtypeStruct((n_velocity,), jnp.int32),
    )
    call = jax.ffi.ffi_call(FFI_TABLE, shapes, vmap_method="sequential")
    theta, weight, rabi = _on_cpu(theta, weight, rabi)
    with jax.default_device(_cpu_device()):
        chi, slope, cubic, status = call(
            theta,
            weight,
            rabi,
            plan=np.int64(plan_id),
            precision=np.int32(code),
        )
    return chi, slope, cubic, status


def pole_sums_jvp(
    theta: jax.Array,
    weight: jax.Array,
    rabi: jax.Array,
    dtheta: jax.Array,
    plan_id: int,
    precision: str,
) -> tuple[jax.Array, ...]:
    """`pole_sums` and its tangents along dtheta [D, V, N_TERMS] (Rabi column 0), one FFI call.

    Returns chi, slope, cubic, status as `pole_sums`, then dchi [D, N, 2], dslope and
    dcubic [D, 2] as (re, im) pairs. Same asynchrony caveat and errors as `pole_sums`.
    The call runs on the CPU device whatever JAX's default device is (the FFI target is CPU
    only); under a caller's jax.jit, commit the inputs to the CPU device (jax.device_put).
    """
    _library()  # loaded, FFI targets registered
    code = _precision_code(precision)
    check_pole_rank(plan_id)
    n_dir = dtheta.shape[0]
    shapes = (
        jax.ShapeDtypeStruct((rabi.shape[0], COMPLEX_PARTS), jnp.float64),
        jax.ShapeDtypeStruct((COMPLEX_PARTS,), jnp.float64),
        jax.ShapeDtypeStruct((COMPLEX_PARTS,), jnp.float64),
        jax.ShapeDtypeStruct((theta.shape[0],), jnp.int32),
        jax.ShapeDtypeStruct((n_dir, rabi.shape[0], COMPLEX_PARTS), jnp.float64),
        jax.ShapeDtypeStruct((n_dir, COMPLEX_PARTS), jnp.float64),
        jax.ShapeDtypeStruct((n_dir, COMPLEX_PARTS), jnp.float64),
    )
    call = jax.ffi.ffi_call(FFI_TABLE_JVP, shapes, vmap_method="sequential")
    theta, weight, rabi, dtheta = _on_cpu(theta, weight, rabi, dtheta)
    with jax.default_device(_cpu_device()):
        return tuple(
            call(
                theta,
                weight,
                rabi,
                dtheta,
                plan=np.int64(plan_id),
                precision=np.int32(code),
            )
        )


def pumping_nodes(
    factors: np.ndarray,
    rows_o: np.ndarray,
    rabi: np.ndarray,
    k: int,
    mode: np.ndarray,
    growth_limit: float = np.inf,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-item stage of elimination._block_pumping on one block, every class and node, one FFI call.

    The kernel (native/cpu/pumping.cpp) runs one thread per physical core, classes outermost,
    on the CPU device whatever JAX's default device is.

    Args:
        factors: Packed class factors [V, F] (elimination._packed_factors).
        rows_o: Real rows on the optical coherences, Re then Im, transposed: [n_o, 2 (L + 1)].
        rabi: Rabi frequencies per node and line, rad/s, [N, L].
        k: Slow coordinates of the block.
        mode: PumpingMode per node and class, int32 [N, V].
        growth_limit: A CORRECTED item whose growth exceeds it, s^-1, is given as PLAIN instead.

    Returns:
        The kernel's buffers, read-only: generator [N, V, k, k] and complex rows [N, V, L + 1, k],
        each readout per unit Omega of its line, or its slope where that Omega is 0; growth
        [N, V]: largest real part of the generator's eigenvalues, s^-1 (inf when the generator is
        not finite, -inf on a skipped item).

    Raises:
        RuntimeError: If the library is not available.
        ValueError: On a shape mismatch, or an exactly zero pivot of S_O or K (XLA INVALID_ARGUMENT).
    """
    _library()  # loaded, FFI target registered
    shapes = (
        jax.ShapeDtypeStruct((rabi.shape[0], factors.shape[0], k, k), jnp.float64),
        jax.ShapeDtypeStruct(
            (rabi.shape[0], factors.shape[0], rabi.shape[1] + 1, k), jnp.complex128
        ),
        jax.ShapeDtypeStruct((rabi.shape[0], factors.shape[0]), jnp.float64),
    )
    call = jax.ffi.ffi_call(FFI_PUMPING, shapes, vmap_method="sequential")
    try:
        with jax.default_device(_cpu_device()):
            generator, rows, growth = call(
                np.asarray(factors),
                np.asarray(rows_o),
                np.asarray(rabi),
                np.asarray(mode, dtype=np.int32),
                growth_limit=np.float64(growth_limit),
            )
        return np.asarray(generator), np.asarray(rows), np.asarray(growth)
    except jax.errors.JaxRuntimeError as error:
        # eager dispatch raises the kernel's InvalidArgument as JaxRuntimeError, not ValueError
        if "INVALID_ARGUMENT" in str(error):
            raise ValueError(str(error)) from error
        raise


def _without_trapping(theta: jax.Array, trapping) -> jax.Array:
    """theta, if the radiation-trapping rate is 0: the N_TERMS pole terms have no R_trap.

    A traced rate cannot be checked: theta is then NaN unless it is 0, so the pole sums are
    NaN, as for a singular velocity class.

    Raises:
        ValueError: If a concrete trapping rate is not 0.
    """
    if isinstance(trapping, Tracer):
        return jnp.where(jnp.all(trapping == 0), theta, jnp.nan)
    elif np.any(np.asarray(trapping) != 0):
        raise ValueError(
            f"the pole method does not carry the radiation-trapping term (rates.trapping = "
            f"{np.asarray(trapping)} s^-1); use the direct solver (alkalichi.susceptibility)"
        )
    else:
        return theta


def velocity_theta(delta, rates: Rates, velocity) -> jax.Array:
    """Theta rows [V, N_TERMS] of the velocity classes u * velocity, Rabi column 0 (traceable).

    Args:
        delta: Core detuning of the laser at rest, rad/s.
        rates: Collision and Doppler rates; rates.trapping must be 0.
        velocity: Doppler nodes x [V] in units of the most probable speed u.

    Returns:
        Rows (1, delta - k u x, 0, Gamma_self, Gamma_t, R_SE), float64; NaN if a traced
        rates.trapping is not 0.

    Raises:
        ValueError: If rates.trapping is concrete and not 0 (no pole term carries it).
        NotImplementedError: If rates.transfer_field is set
            (only the untrapped one-beam paths model the excitation transfer).
    """
    check_no_transfer(rates, "velocity_theta")
    x = jnp.asarray(velocity, dtype=jnp.float64)
    one = jnp.ones_like(x)
    columns = (
        one,
        delta - rates.doppler_width * x,
        jnp.zeros_like(x),
        rates.self_broadening * one,
        rates.transit * one,
        rates.ground_relaxation * one,
    )
    return _without_trapping(jnp.stack(columns, axis=1), rates.trapping)


def _cpu_device() -> jax.Device:
    """The CPU device: the FFI targets are registered for it only."""
    return jax.devices("cpu")[0]


def _on_cpu(*arrays):
    """The arrays committed to the CPU device; a traced value's placement belongs to the caller's jit."""
    return tuple(
        a if isinstance(a, Tracer) else jax.device_put(a, _cpu_device()) for a in arrays
    )


def _complex(pairs: jax.Array) -> jax.Array:
    """Complex array from (re, im) pairs on the last axis."""
    return jax.lax.complex(pairs[..., 0], pairs[..., 1])


def _pole_sums_impl(
    theta: jax.Array, weight: jax.Array, rabi: jax.Array, plan_id: int, precision: str
) -> PoleSums:
    """Complex chi sums [N], slope and cubic of `pole_sums`, without the status."""
    chi, slope, cubic, _ = pole_sums(theta, weight, rabi, plan_id, precision)
    return _complex(chi), _complex(slope), _complex(cubic)


_pole_sums = jax.custom_jvp(_pole_sums_impl, nondiff_argnums=(3, 4))


def _is_zero(tangent) -> bool:
    """True if tangent is a symbolic zero (an input that is not differentiated)."""
    return isinstance(tangent, jax.custom_derivatives.SymbolicZero)


def _pole_sums_tangent(
    plan_id: int, precision: str, primals: tuple, tangents: tuple
) -> tuple[PoleSums, PoleSums]:
    """Forward-mode rule of `_pole_sums`: theta tangents through `pole_sums_jvp`."""
    theta, weight, rabi = primals
    dtheta, dweight, drabi = tangents
    if not (_is_zero(dweight) and _is_zero(drabi)):
        raise NotImplementedError("pole sums differentiate theta only")
    elif _is_zero(dtheta):
        chi, slope, cubic = _pole_sums_impl(theta, weight, rabi, plan_id, precision)
        zeros = (jnp.zeros_like(chi), jnp.zeros_like(slope), jnp.zeros_like(cubic))
        return (chi, slope, cubic), zeros
    else:
        # Primal from its own call: under jacfwd only dtheta is batched, so it stays unbatched.
        primal_out = _pole_sums_impl(theta, weight, rabi, plan_id, precision)
        *_, dchi, dslope, dcubic = pole_sums_jvp(
            theta, weight, rabi, dtheta[None], plan_id, precision
        )
        return primal_out, (_complex(dchi[0]), _complex(dslope[0]), _complex(dcubic[0]))


_pole_sums.defjvp(_pole_sums_tangent, symbolic_zeros=True)


def pole_susceptibility(
    intensity,
    *,
    basis: Basis,
    sup: SuperOperators,
    line: str,
    delta,
    rates: Rates,
    mesh,
    solver: str | None = None,
) -> PoleSums:
    """Doppler-averaged chi(I), chi(0) and d chi / dI at I = 0 from the native pole table.

    The same quantities as susceptibility, linear_susceptibility and intensity_slope, in one
    XLA FFI call through the plan of (sup, line). Runs on the CPU device whatever JAX's default
    device is; traceable under jit if the jit compiles for the CPU (CPU default device or
    CPU-committed inputs). Forward-mode
    differentiable (jax.jvp, jax.jacfwd) through theta, i.e. the detuning and the rates;
    not through the intensity or the mesh weights, and not in reverse mode. A singular
    velocity class (status 2) gives NaN, as there is no check in traced code.

    Args:
        intensity: Intensities I [N], W/m^2 (a scalar is treated as [1]).
        basis: Level basis of the isotope.
        sup: Superoperators of the basis.
        line: "D1" or "D2".
        delta: Core detuning of the laser at rest, rad/s.
        rates: Collision and Doppler rates.
        mesh: Doppler nodes and weights (x, w) from doppler_mesh.
        solver: steady_state solver name; only its precision is used ("float32" runs the
            native float32 kernels). None follows get_precision().

    Returns:
        chi(I) [N] complex, chi_zero and intensity_slope (m^2/W), all with chi_prefactor.

    Raises:
        ValueError: If the even-to-odd coupling rank r of the basis is below `min_rank()`
            (r = 0: the light couples no level), or if rates.trapping is concrete and
            not 0 (NaN if traced); use alkalichi.susceptibility instead.
        NotImplementedError: When differentiated through the intensity or the mesh weights,
            or if rates.transfer_field is set
            (only the untrapped one-beam paths model the excitation transfer).
    """
    check_no_transfer(rates, "pole_susceptibility")
    with jax.default_device(_cpu_device()):
        x, w = mesh
        dipole = basis.reduced_dipole[line]
        rabi = rabi_frequency(
            jnp.atleast_1d(jnp.asarray(intensity, jnp.float64)), dipole
        )
        sums, slope, cubic = _pole_sums(
            velocity_theta(delta, rates, x),
            jnp.asarray(w, dtype=jnp.float64),
            rabi,
            plan(sup, line, basis),
            solver_precision(solver),
        )
        prefactor = chi_prefactor(rates.density, dipole)
        unit_rabi = rabi_frequency(UNIT_INTENSITY, dipole)
        return prefactor * sums, prefactor * slope, prefactor * unit_rabi**2 * cubic


def pack(mask: np.ndarray, field: np.ndarray) -> np.ndarray:
    """Field ``(..., Bx, By)`` on the mask pixels: ``(..., P)`` in row-major box order (ABI packing).

    Args:
        mask: Cell mask on the box, 0 or 1.
        field: Values on the box.

    Returns:
        The packed float64 values, C-contiguous and aligned.
    """
    return np.require(
        np.asarray(field)[..., np.asarray(mask) != 0],
        dtype=np.float64,
        requirements=HOST_LAYOUT,
    )


def unpack(mask: np.ndarray, packed: np.ndarray) -> np.ndarray:
    """Inverse of `pack`: ``(..., P)`` -> ``(..., Bx, By)``, zero off the mask.

    Args:
        mask: Cell mask on the box, 0 or 1.
        packed: Values on the mask pixels.

    Returns:
        The field on the box.
    """
    inside = np.asarray(mask) != 0
    field = np.zeros((*packed.shape[:-1], *inside.shape))
    field[..., inside] = packed
    return field


def _rfft_length(n: int) -> int:
    """Length of the last axis of an rfft2 over n points."""
    return n // 2 + 1


def _check_slab_arrays(
    mask: np.ndarray,
    multiplier: np.ndarray | None,
    nodes: np.ndarray | None,
    generator: np.ndarray,
    outside: np.ndarray,
    defect_nodes: np.ndarray | None = None,
    convolution: HierarchicalMatrix | None = None,
    weight: np.ndarray | None = None,
    terms: int = 0,
) -> None:
    """Raise ValueError unless the arrays have the shapes ak_slab_medium reads.

    terms is the K of AK_DEFECT_WEIGHTS (an axis without nodes), 0 otherwise; nodes is None on a
    slab of AK_DEFECT_LISTED, whose one node axis has no nodes either.
    """
    node_axes = tuple(a for a in (nodes, defect_nodes) if a is not None)
    n_axes = 1 + (defect_nodes is not None) + (terms > 0)
    if mask.ndim != MATRIX_NDIM:
        raise ValueError(f"need mask [Bx, By], got {mask.shape}")
    elif convolution is None and (
        multiplier is None
        or multiplier.shape != (mask.shape[0], _rfft_length(mask.shape[1]))
    ):
        raise ValueError(
            f"need multiplier [Bx, By // 2 + 1] of mask {mask.shape}, got "
            f"{None if multiplier is None else multiplier.shape}"
        )
    elif convolution is not None and (
        len(convolution.left) > SLAB_MAX_LEVELS
        or not _blocks_consistent(convolution)
        or _matrix_rows(convolution) <= np.flatnonzero(mask).max(initial=-1)
    ):
        raise ValueError(
            f"need a convolution of at most {SLAB_MAX_LEVELS} levels, with the block shapes of "
            f"hierarchical.HierarchicalMatrix, over every mask pixel of {mask.shape}, got diagonal "
            f"{np.shape(convolution.diagonal)}, left {[np.shape(a) for a in convolution.left]}, right "
            f"{[np.shape(a) for a in convolution.right]}"
        )
    elif weight is not None and weight.shape != mask.shape:
        raise ValueError(f"need weight of mask {mask.shape}, got {weight.shape}")
    elif (
        generator.ndim != SLAB_TABLE_NDIM + n_axes - 1
        or generator.shape[-1] != generator.shape[-2]
        or generator.shape[n_axes:] != outside.shape
    ):
        raise ValueError(
            f"need generator [*node axes, V, g, g] and outside [V, g, g], got {generator.shape}, {outside.shape}"
        )
    elif tuple(a.shape for a in node_axes) != tuple(
        (n,) for n in generator.shape[: len(node_axes)]
    ):
        raise ValueError(
            f"need nodes of the generator's node axes {generator.shape}, got {[a.shape for a in node_axes]}"
        )


def _reduction_struct(
    reduction: Reduction | None, box: tuple[int, int], drive_shape: tuple[int, ...]
) -> tuple[_SlabReduction | None, Reduction | None]:
    """The ak_slab_reduction of reduction and the host arrays it points to (None: none).

    Args:
        reduction: `slab_create`'s.
        box: Shape of the slab's mask (Bx, By).
        drive_shape: (*node axes, V, g).

    Raises:
        ValueError: If an array does not fit the others or the slab.
    """
    if reduction is None:
        return None, None
    level = np.require(reduction.level, dtype=np.int32, requirements=HOST_LAYOUT)
    kept = Reduction(
        level,
        *(
            np.require(a, dtype=np.float64, requirements=HOST_LAYOUT)
            for a in reduction[1:]
        ),
    )
    n_levels, n_modes = kept.multipliers.shape[0], kept.wall_x.shape[-1]
    expected = (
        drive_shape[-1:],
        (n_levels, box[0], _rfft_length(box[1])),
        (box[0], n_modes),
        (box[1], n_modes),
        (n_levels, n_modes**2, n_modes**2),
        drive_shape,
    )
    got = tuple(a.shape for a in kept)
    if got != expected:
        raise ValueError(f"need the reduction's arrays {expected}, got {got}")
    struct = _SlabReduction(n_levels, n_modes, *(a.ctypes.data for a in kept))
    return struct, kept


def _matrix_rows(matrix: HierarchicalMatrix) -> int:
    """Rows N = leaf 2^L of a HODLR matrix, padding included."""
    return matrix.diagonal.shape[0] * matrix.diagonal.shape[1]


def _level_consistent(left, right, pairs: int, half: int) -> bool:
    """Whether one level's factors are (pairs, 2, half, k) and (pairs, 2, k, half) for one rank k."""
    rank = left.shape[-1:]
    return left.shape == (pairs, HODLR_HALVES, half, *rank) and right.shape == (
        pairs,
        HODLR_HALVES,
        *rank,
        half,
    )


def _blocks_consistent(matrix: HierarchicalMatrix) -> bool:
    """Whether the blocks have the shapes HierarchicalMatrix gives for len(matrix.left) levels."""
    levels = len(matrix.left)
    leaf = matrix.diagonal.shape[-1:]
    return (
        len(matrix.right) == levels
        and matrix.diagonal.shape == (HODLR_HALVES**levels, *leaf, *leaf)
        and all(
            _level_consistent(
                left,
                right,
                HODLR_HALVES**level,
                leaf[0] * HODLR_HALVES ** (levels - level - 1),
            )
            for level, (left, right) in enumerate(
                zip(matrix.left, matrix.right, strict=True)
            )
        )
    )


def _hierarchical_factors(
    matrix: HierarchicalMatrix | None,
) -> tuple[np.ndarray | None, int, int, tuple[int, ...]]:
    """ak_slab_medium's convolution, levels, leaf and ranks of a HODLR matrix (None: none)."""
    if matrix is None:
        return None, 0, 0, ()
    else:
        blocks = [matrix.diagonal]
        for left, right in zip(matrix.left, matrix.right, strict=True):
            blocks += [left, right]
        factors = np.concatenate(
            [np.asarray(b, dtype=np.float64).ravel() for b in blocks]
        )
        ranks = tuple(left.shape[-1] for left in matrix.left)
        return _host_or_none(factors), len(ranks), matrix.diagonal.shape[1], ranks


def _host_or_none(array) -> np.ndarray | None:
    """An aligned C-contiguous float64 host copy of array, or None for None."""
    return (
        None
        if array is None
        else np.require(array, dtype=np.float64, requirements=HOST_LAYOUT)
    )


def _address(array: np.ndarray | None) -> int | None:
    """The data address of a host array, or None (NULL) for None."""
    return None if array is None else array.ctypes.data


def _defect_mode(nodes, n_base: int) -> int:
    """The ak_slab_medium defect_mode of `slab_create`'s nodes and n_base."""
    if nodes is None:
        return AK_DEFECT_LISTED
    elif n_base > 0:
        return AK_DEFECT_WEIGHTS
    else:
        return AK_DEFECT_INTERPOLATE


def _create_slab(
    lib: ctypes.CDLL,
    slabs: dict[int, _SlabShape],
    arguments: tuple,
    check: Callable[[str, int], None] = _check_status,
    defect_nodes=None,
    convolution=None,
    weight=None,
    block=0,
    n_base=0,
    reduction=None,
) -> int:
    """`slab_create` on library lib (CPU, CUDA or Metal), its shapes recorded in slabs.

    Args:
        lib: The library.
        slabs: The library's registry of live slabs, by id.
        arguments: `slab_create`'s arguments (mask, multiplier, rate, nodes, generator, outside,
            window_shape, offset).
        check: Raises on a bad status of the library.
        defect_nodes: The I_d nodes of a slab of two intensity axes (any library), else None.
        convolution: G * in HODLR form over the box pixels (every library), else None.
        weight: The area weight of the dwell time on the box (every library; Metal and CUDA only
            with a convolution), else None.
        block: Pixels of the solve's coarse block (with a convolution), else 0.
        n_base: The base terms of a slab of AK_DEFECT_WEIGHTS (any library; generator
            [n_nodes, K, V, g, g], no defect_nodes); 0 for AK_DEFECT_INTERPOLATE.
        reduction: The Reduction of a slab of the mask's pixels alone (CPU and CUDA libraries), else None.

    Returns:
        The slab id.
    """
    mask, multiplier, rate, nodes, generator, outside, window_shape, offset = arguments
    if n_base < 0:
        raise ValueError(f"n_base {n_base} < 0: 0 for node interpolation, else >= 1")
    elif nodes is None and (
        n_base > 0 or defect_nodes is not None or reduction is not None
    ):
        raise ValueError(
            "a slab of listed nodes (nodes None) takes no defect_nodes, n_base or reduction"
        )
    mask, generator, outside = (
        np.require(a, dtype=np.float64, requirements=HOST_LAYOUT)
        for a in (mask, generator, outside)
    )
    multiplier, nodes, defect, area = (
        _host_or_none(a) for a in (multiplier, nodes, defect_nodes, weight)
    )
    terms = generator.shape[1] if n_base > 0 else 0
    _check_slab_arrays(
        mask, multiplier, nodes, generator, outside, defect, convolution, area, terms
    )
    factors, levels, leaf, ranks = _hierarchical_factors(convolution)
    reduced, _kept = _reduction_struct(reduction, mask.shape, generator.shape[:-1])
    n_defect = terms or (1 if defect is None else defect.shape[0])
    medium = _SlabMedium(
        *mask.shape, *window_shape, *offset, *outside.shape[:2], generator.shape[0], n_defect, rate,
        mask.ctypes.data, _address(multiplier), _address(nodes), _address(defect),
        generator.ctypes.data, outside.ctypes.data, _address(factors), _address(area),
        levels, leaf, (ctypes.c_int32 * SLAB_MAX_LEVELS)(*ranks), block,
        _defect_mode(nodes, n_base), n_base,
        None if reduced is None else ctypes.addressof(reduced),
    )  # fmt: skip
    out = ctypes.c_int64(0)
    check(
        "ak_slab_create",
        int(lib.ak_slab_create(ctypes.pointer(medium), ctypes.pointer(out))),
    )
    slabs[int(out.value)] = _SlabShape(
        tuple(window_shape),
        outside.shape[0],
        outside.shape[1],
        int(np.count_nonzero(mask)),
        generator.shape[0],
        n_defect,
        n_base > 0,
        reduction is not None,
        nodes is None,
    )
    return int(out.value)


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
    reduction: Reduction | None = None,
) -> int:
    """Create the native operator A M y of one slab medium (ak_slab_create).

    Args:
        mask: Cell mask [Bx, By], 0 or 1, one run of 1s per row.
        multiplier: Kernel multiplier on the rfft2 grid [Bx, By // 2 + 1], unnormalised; None
            (not read) with a convolution.
        rate: Velocity-randomising rate gamma_c, s^-1.
        nodes: Table intensities [n_nodes], W/m^2: 0, then increasing and finite
            (PumpingTable.intensities; TwoBeamTable.fluid_intensities). None for a slab whose
            solves list the nodes of each pixel (AK_DEFECT_LISTED, `listed_nodes`): no
            defect_nodes, n_base or reduction then.
        generator: S at the table nodes [n_nodes, V, g, g], or [n_nodes, n_defect, V, g, g]
            with defect_nodes.
        outside: S0 per class [V, g, g], applied off the window.
        window_shape: (Wx, Wy).
        offset: Box index of the window's first pixel.
        defect_nodes: The second intensity axis I_d [n_defect], W/m^2, as nodes
            (TwoBeamTable.defect_intensities); None for one axis.
        convolution: G * as a real HODLR matrix over the box pixels in row-major order, of at
            least as many rows as the last mask pixel's index + 1 (a radial grid's,
            slab._slab_geometry), applied in place of the multiplier; None for the FFT.
        weight: Area weight of the dwell time's sums on the box [Bx, By] (the radius on a
            radial grid); None for 1.
        block: The first `block` mask pixels (row-major) are slab_solve's coarse block (an exact
            solve on them inside the preconditioner; ak_slab_medium block); 0 for none. Needs a
            convolution, and the block inside its first diagonal block (else AK_E_SHAPE).
        n_base: With n_base >= 1, a slab of per-pixel term weights (AK_DEFECT_WEIGHTS):
            generator is [n_nodes, K, V, g, g], K terms per node of which the first n_base are
            bases (their drive (S - S0) p_th, M of them alone) and the rest slopes (drive S p_th),
            no defect_nodes; the intensity of a prepare or solve is then [1 + 2K, Wx, Wy]
            (I, then a_k, b_k: pixel w's table is sum_k a_k S[i, k] + b_k S[i + 1, k], i its
            node of I; the base weights must sum to 1). 0 for node interpolation.
        reduction: The wall and the convolutions of a slab whose unknowns are the mask's pixels
            alone (window.WindowSlab.slab), in place of the multiplier's; the thermal, readout and
            trace rows of its solves then have g + 1 columns, the last with deviation 0.

    Returns:
        The slab id; free it with `slab_destroy`.

    Raises:
        ValueError: If the arrays' shapes do not fit together or n_base < 0.
        RuntimeError: If the library is not built, or ak_slab_create fails (status named;
            AK_E_SHAPE for nodes that do not start at 0 or are not increasing and finite).
    """
    return _create_slab(
        _library(),
        _SLABS,
        (mask, multiplier, rate, nodes, generator, outside, window_shape, offset),
        defect_nodes=defect_nodes,
        convolution=convolution,
        weight=weight,
        block=block,
        n_base=n_base,
        reduction=reduction,
    )


def _set_tables(
    lib: ctypes.CDLL,
    slabs: dict[int, _SlabShape],
    slab_id: int,
    generator,
    nodes,
    check: Callable[[str, int], None] = _check_status,
) -> None:
    """`slab_set_tables` on library lib (CPU, CUDA or Metal), against the shapes in slabs."""
    shape = _registered_shape(slabs, slab_id)
    table = np.require(generator, dtype=np.float64, requirements=HOST_LAYOUT)
    flat = (
        None
        if nodes is None
        else np.require(nodes, dtype=np.int64, requirements=HOST_LAYOUT)
    )
    count = table.shape[:1] if flat is None else flat.shape
    expected = (*count, shape.n_velocity, shape.n_ground, shape.n_ground)
    if shape.listed != (flat is None):
        raise ValueError("nodes is None on a slab of listed nodes, and only there")
    elif len(count) != 1 or table.shape != expected:
        raise ValueError(
            f"need 1-D nodes and generator {expected}, got {count}, {table.shape}"
        )
    else:
        status = lib.ak_slab_set_tables(
            slab_id, table.ctypes.data, _address(flat), count[0]
        )
        check("ak_slab_set_tables", int(status))
    if flat is None:
        slabs[slab_id] = shape._replace(n_nodes=count[0])


def slab_set_tables(slab_id: int, generator, nodes) -> None:
    """Replace S at given nodes of a live slab (ak_slab_set_tables): it then solves as one created with the result.

    Args:
        slab_id: From `slab_create`.
        generator: S at the replaced nodes, [count, V, g, g]; the other nodes, outside and
            geometry stay.
        nodes: Flat nodes i n_defect + k that generator holds, (count,); None on a slab of
            listed nodes, whose whole table generator is then, of any number of nodes >= 1.

    Raises:
        ValueError: If the slab is unknown, nodes is not 1-D (None on a slab of listed nodes) or
            generator not of the shape.
        RuntimeError: If ak_slab_set_tables fails (status named).
    """
    _set_tables(_library(), _SLABS, slab_id, generator, nodes)


def _registered_shape(slabs: dict[int, _SlabShape], slab_id: int) -> _SlabShape:
    """Shapes of a live slab of a library's registry (`slab_shape` of native, metal or cuda).

    Args:
        slabs: The library's registry of live slabs, by id.
        slab_id: From that library's `slab_create`.

    Returns:
        The slab's shapes.

    Raises:
        ValueError: For an id `slab_create` did not return or that was destroyed.
    """
    if slab_id not in slabs:
        raise ValueError(f"unknown slab id {slab_id}")
    else:
        return slabs[slab_id]


def slab_shape(slab_id: int) -> _SlabShape:
    """Shapes of a live slab; ValueError for an id `slab_create` did not return or that was destroyed."""
    return _registered_shape(_SLABS, slab_id)


class _SlabCall(NamedTuple):
    """One solve on a slab: library, context, slab, and the library's status check."""

    lib: ctypes.CDLL
    context: _Context
    slab_id: int
    check: Callable[[str, int], None] = _check_status


def listed_nodes(index, weight) -> np.ndarray:
    """What a slab of listed nodes (`slab_create` without nodes) takes in place of the intensity.

    Args:
        index: The CORNERS table nodes each window pixel interpolates, integers in [0, n_nodes),
            [4, Wx, Wy]; a pixel of fewer nodes repeats one of its own at weight 0.
        weight: Their weights, summing to 1 at each pixel (not checked), [4, Wx, Wy].

    Returns:
        The node numbers, then the weights, float64 [8, Wx, Wy].

    Raises:
        ValueError: If index is not of integers or the shapes are not both [4, Wx, Wy].
    """
    index, weight = np.asarray(index), np.asarray(weight)
    if (
        not np.issubdtype(index.dtype, np.integer)
        or index.ndim != TENSOR_NDIM
        or index.shape[0] != CORNERS
        or weight.shape != index.shape
    ):
        raise ValueError(
            f"need integer index and weight [{CORNERS}, Wx, Wy], got {index.dtype} {index.shape}, "
            f"{weight.shape}"
        )
    return np.concatenate([index, weight], dtype=np.float64)


def slab_prepare(slab_id: int, tau: float, intensity) -> None:
    """Set the dwell time and the window's node interpolation of a slab (ak_slab_prepare).

    Args:
        slab_id: From `slab_create`.
        tau: Dwell time, s (slab._dwell_time).
        intensity: I on the window [Wx, Wy], W/m^2; the library interpolates it on the
            slab's nodes as pumping.interpolation_weights. [2, Wx, Wy] (I_f, I_d) for a slab
            of two axes, `listed_nodes` for one of listed nodes.

    Raises:
        ValueError: If the slab is unknown or intensity is not the slab's.
        RuntimeError: If ak_slab_prepare fails (status named).
    """
    window_shape = slab_shape(slab_id).intensity_shape
    window = np.require(intensity, dtype=np.float64, requirements=HOST_LAYOUT)
    if window.shape != window_shape:
        raise ValueError(f"intensity must be {window_shape}, got {window.shape}")
    else:
        context = _Context(None, AK_HOST, N_THREADS, PRECISIONS["float64"], 0.0)
        status = int(
            _library().ak_slab_prepare(
                slab_id, ctypes.pointer(context), tau, window.ctypes.data
            )
        )
    _check_status("ak_slab_prepare", status)


def _check_packed(expected: tuple[int, int], packed_shape: tuple[int, ...]) -> None:
    """Raise ValueError unless packed_shape is one class's [g, P], expected."""
    if packed_shape != expected:
        raise ValueError(f"packed must be {expected}, got {packed_shape}")


def _apply_slab(
    context: _Context, slab_id: int, velocity: int, y: int, out: int
) -> np.ndarray:
    """ak_slab_apply of pointers y and out in context; returns the SLAB_STAGES ms."""
    stage_ms = np.zeros(SLAB_STAGES)
    status = int(
        _library().ak_slab_apply(
            slab_id, ctypes.pointer(context), velocity, y, out, stage_ms.ctypes.data
        )
    )
    if status != AK_OK:
        raise _status_error("ak_slab_apply", status)
    else:
        return stage_ms


def slab_apply(
    slab_id: int, velocity: int, packed, n_threads: int = N_THREADS
) -> tuple[np.ndarray, np.ndarray]:
    """A M y of one velocity class on a packed vector (ak_slab_apply).

    Args:
        slab_id: From `slab_create`, after `slab_prepare`.
        velocity: Class index v.
        packed: y packed on the mask [g, P] (`pack`).
        n_threads: Threads; clamped to [1, the pool's].

    Returns:
        A M y packed [g, P], and the wall ms of the SLAB_STAGES passes.

    Raises:
        ValueError: If the slab is unknown or packed is not [g, P].
        RuntimeError: If ak_slab_apply fails (status named).
    """
    shape = slab_shape(slab_id)
    y = np.require(packed, dtype=np.float64, requirements=HOST_LAYOUT)
    _check_packed((shape.n_ground, shape.pixels), y.shape)
    out = np.empty_like(y)
    context = _Context(None, AK_HOST, n_threads, PRECISIONS["float64"], 0.0)
    stage_ms = _apply_slab(context, slab_id, velocity, y.ctypes.data, out.ctypes.data)
    return out, stage_ms


def _check_solve_arrays(
    shape: _SlabShape, initial_shape: tuple[int, ...] | None, arrays: list[np.ndarray]
) -> None:
    """Raise ValueError unless intensity is the slab's window, thermal [g] and initial [V, g, P]."""
    packed = (shape.n_velocity, shape.n_ground, shape.pixels)
    if arrays[0].shape != shape.intensity_shape or arrays[1].shape != (shape.n_table,):
        raise ValueError(
            f"need intensity {shape.intensity_shape} and thermal ({shape.n_table},), "
            f"got {arrays[0].shape}, {arrays[1].shape}"
        )
    elif initial_shape is not None and initial_shape != packed:
        raise ValueError(f"initial must be {packed}, got {initial_shape}")


def _check_readout(
    shape: _SlabShape, readout: np.ndarray, trace: np.ndarray, *, readouts: bool = False
) -> int:
    """The readout tables of readout, raising ValueError unless it and trace fit the slab.

    Args:
        shape: The slab's shapes.
        readout: [*node axes, V, g], or with readouts [R, *node axes, V, g].
        trace: [*node axes, V, g].
        readouts: Accept R stacked readout tables (`slab_solve` of any library).

    Returns:
        R, 1 for one table.
    """
    nodes = (*shape.node_shape, shape.n_velocity, shape.n_table)
    stacked = readouts and readout.ndim == len(nodes) + 1 and readout.shape[0] >= 1
    if (
        readout.shape[1:] if stacked else readout.shape
    ) != nodes or trace.shape != nodes:
        raise ValueError(
            f"need readout and trace {nodes} (the generator's nodes), "
            f"got {readout.shape}, {trace.shape}"
        )
    else:
        return readout.shape[0] if stacked else 1


class _Problem(NamedTuple):
    """A checked ak_slab_problem and the arrays its pointers address (kept alive with it)."""

    struct: _SlabProblem
    arrays: tuple[np.ndarray, ...]


def _slab_problem(
    shape: _SlabShape,
    initial_shape: tuple[int, ...] | None,
    problem_arrays: tuple,
    numbers: tuple,
    lanes: int = 1,
) -> _Problem:
    """The ak_slab_problem of `slab_solve`'s arguments, checked against the slab's shapes.

    Args:
        shape: The slab's shapes.
        initial_shape: Shape of the initial deviation, None to start from 0.
        problem_arrays: (intensity, thermal, readout, trace) as `slab_solve`; readout may stack
            R tables (every library's ak_slab_solve reads R >= 1).
        numbers: (tolerance, restart, max_restarts).
        lanes: Classes solved at once (the CPU library's; Metal and CUDA do not read it).

    Returns:
        The problem and its arrays.

    Raises:
        ValueError: If an array does not fit the slab.
    """
    intensity, thermal, readout, trace = problem_arrays
    arrays = [
        np.require(intensity, dtype=np.float64, requirements=HOST_LAYOUT),
        np.require(thermal, dtype=np.float64, requirements=HOST_LAYOUT),
    ]
    _check_solve_arrays(shape, initial_shape, arrays)
    readout = np.require(readout, dtype=np.complex128, requirements=HOST_LAYOUT)
    trace = np.require(trace, dtype=np.float64, requirements=HOST_LAYOUT)
    n_readouts = _check_readout(shape, readout, trace, readouts=True)
    tolerance, restart, max_restarts = numbers
    arrays = (*arrays, readout, trace)
    struct = _SlabProblem(
        *(a.ctypes.data for a in arrays),
        float(tolerance),
        int(restart),
        int(max_restarts),
        n_readouts,
        int(lanes),
    )
    return _Problem(struct, arrays)


def _solve_slab(
    call: _SlabCall,
    problem: _SlabProblem,
    initial: int | None,
    deviation: int,
    chi: int,
) -> _SlabReport:
    """ak_slab_solve of call with the deviation pointers initial and deviation.

    Args:
        call: Library, context and slab.
        problem: The ak_slab_problem struct of `_slab_problem`; its arrays must outlive the call.
        initial: Address of the initial deviation, None to start from 0.
        deviation: Address of the deviation's output.
        chi: Address of chi's output [Wx, Wy] complex128.

    Returns:
        The report.

    Raises:
        RuntimeError: From call.check if ak_slab_solve fails.
    """
    report = _SlabReport()
    status = int(
        call.lib.ak_slab_solve(
            call.slab_id,
            ctypes.pointer(call.context),
            ctypes.pointer(problem),
            initial,
            deviation,
            chi,
            ctypes.pointer(report),
        )
    )
    call.check("ak_slab_solve", status)
    return report


def _slab_solution(chi, deviation, report: _SlabReport) -> SlabSolution:
    """The SlabSolution of an ak_slab_solve call."""
    return SlabSolution(
        chi,
        deviation,
        float(report.residual),
        float(report.tau),
        int(report.operator_calls),
        int(report.formed_classes),
        int(report.checked_classes),
        int(report.sweep_bytes),
        np.array(report.stage_ms),
    )


def _solution_buffer(
    shape: _SlabShape, start: np.ndarray | None, overwrite: bool, dtype=np.float64
) -> np.ndarray:
    """Where `slab_solve` writes the deviation: start with overwrite, else a new [V, g, P] array.

    Args:
        shape: The slab's shapes.
        start: The C-contiguous aligned initial deviation, of dtype, or None.
        overwrite: Write over start (ak_slab_solve's deviation may alias its initial).
        dtype: The state's dtype (float32: Metal's `state_dtype`).

    Returns:
        The output array.

    Raises:
        ValueError: If overwrite is asked of a read-only start.
    """
    if not overwrite or start is None:
        return np.empty((shape.n_velocity, shape.n_ground, shape.pixels), dtype=dtype)
    elif not start.flags.writeable:
        raise ValueError("overwrite needs a writeable initial deviation")
    else:
        return start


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
    n_threads: int = N_THREADS,
    *,
    overwrite: bool = False,
    lanes: int = 1,
) -> SlabSolution:
    """Solve every velocity class of a plane or radial slab and read chi out (ak_slab_solve).

    Args:
        slab_id: From `slab_create`; this call prepares it (tau and the interpolation from the
            intensity, as `slab_prepare`).
        intensity: I on the window [Wx, Wy], W/m^2; [2, Wx, Wy] (I_f, I_d) for a slab of two
            axes, `listed_nodes` for one of listed nodes.
        thermal: p_th [g].
        readout: Readout vectors at the table nodes [node axes..., V, g], complex (node axes
            (n_nodes,) or (n_nodes, n_defect)); or R tables [R, node axes..., V, g], whose chi
            are [R, Wx, Wy].
        trace: Trace vectors at the table nodes [node axes..., V, g].
        tolerance: Relative residual of each class.
        restart: Krylov dimension.
        max_restarts: Restarts at most.
        initial: Previous deviation packed [V, g, P], or None to start from 0.
        n_threads: Threads; clamped to [1, the pool's], less the efficiency cores of
            Apple silicon on a plane slab of fewer than 512^2 pixels.
        overwrite: Write the deviation over initial's memory (one deviation less at the peak):
            initial itself if it is C-contiguous aligned float64, else the converted copy. Ignored
            without initial.
        lanes: Classes solved at once, each on one of the n_threads threads with its own
            vectors, on a slab with a convolution (at most n_threads and V; else 1); 1 solves
            them one after another, each step on n_threads. The result is the same at any lanes.

    Returns:
        The SlabSolution, its chi [Wx, Wy] or [R, Wx, Wy] (one allocation); with overwrite its
        deviation is initial itself when initial is C-contiguous aligned float64.

    Raises:
        ValueError: If the slab is unknown, an array does not fit the slab (readout and trace need the generator's node count), or
            overwrite is asked of a read-only initial.
        RuntimeError: If ak_slab_solve fails (status named), e.g. restart above
            AK_SLAB_MAX_RESTART. A NaN residual is returned, not raised.
    """
    shape = slab_shape(slab_id)
    start = (
        None
        if initial is None
        else np.require(initial, dtype=np.float64, requirements=HOST_LAYOUT)
    )
    problem = _slab_problem(
        shape,
        None if start is None else start.shape,
        (intensity, thermal, readout, trace),
        (tolerance, restart, max_restarts),
        lanes,
    )
    context = _Context(None, AK_HOST, n_threads, PRECISIONS["float64"], 0.0)
    deviation = _solution_buffer(shape, start, overwrite)
    readouts = problem.arrays[2].shape[: -len(shape.node_shape) - 2]  # () or (R,)
    chi = np.empty((*readouts, *shape.window_shape), dtype=np.complex128)
    report = _solve_slab(
        _SlabCall(_library(), context, slab_id),
        problem.struct,
        None if start is None else start.ctypes.data,
        deviation.ctypes.data,
        chi.ctypes.data,
    )
    return _slab_solution(chi, deviation, report)


def _fine_shape(
    shape: _SlabShape,
    factors: tuple[int, int],
    window: tuple[int, int, int, int] | None,
) -> tuple[int, ...]:
    """The intensity of a fine readout of the slab's pixels `window`: [axes..., fx Wx, fy Wy]."""
    _x, _y, wx, wy = window or (0, 0, *shape.window_shape)
    return (*shape.intensity_shape[:-2], factors[0] * wx, factors[1] * wy)


def _check_fine_arrays(
    shape: _SlabShape,
    factors: tuple[int, int],
    fine_shape: tuple[int, ...],
    arrays: list[np.ndarray],
) -> None:
    """Raise ValueError unless factors >= 1 and intensity, runs, thermal and deviation fit them.

    Args:
        shape: The slab's shapes.
        factors: (fx, fy).
        fine_shape: The intensity's shape (`_fine_shape`).
        arrays: [intensity, runs, thermal, deviation] as `slab_fine_chi`.
    """
    expected = [
        fine_shape,
        (fine_shape[-2], 2),
        (shape.n_table,),
        (shape.n_velocity, shape.n_ground, shape.pixels),
    ]
    got = [a.shape for a in arrays]
    if min(factors) < 1:
        raise ValueError(f"factors must be >= 1, got {factors}")
    elif got != expected:
        raise ValueError(
            f"need intensity, runs, thermal and deviation {expected}, got {got}"
        )


def _slab_fine(
    shape: _SlabShape,
    factors: tuple[int, int],
    arrays: tuple,
    deviation,
    window: tuple[int, int, int, int] | None,
) -> tuple[_SlabFine, list[np.ndarray], tuple[int, ...]]:
    """The checked ak_slab_fine of a fine readout (native, metal or cuda `slab_fine_chi`).

    Args:
        shape: The slab's shapes.
        factors: (fx, fy).
        arrays: (intensity, runs, thermal, readout, trace) on the host, as `slab_fine_chi`.
        deviation: The packed deviation; only its shape is read.
        window: As `slab_fine_chi`.

    Returns:
        The struct; the host arrays it points to (intensity, runs, thermal, readout, trace): keep
        them alive while it is used; the shape of its chi, [fx Wx, fy Wy], or [R, fx Wx, fy Wy]
        for R stacked tables.

    Raises:
        ValueError: If a factor is below 1 or an array does not fit the slab.
    """
    intensity, runs, thermal, readout, trace = arrays
    checked = [
        np.require(intensity, dtype=np.float64, requirements=HOST_LAYOUT),
        np.require(runs, dtype=np.int32, requirements=HOST_LAYOUT),
        np.require(thermal, dtype=np.float64, requirements=HOST_LAYOUT),
    ]
    fine_shape = _fine_shape(shape, factors, window)
    _check_fine_arrays(shape, factors, fine_shape, [*checked, deviation])
    tables = [
        np.require(readout, dtype=np.complex128, requirements=HOST_LAYOUT),
        np.require(trace, dtype=np.float64, requirements=HOST_LAYOUT),
    ]
    n_readouts = _check_readout(shape, *tables, readouts=True)
    kept = [*checked, *tables]
    fine = _SlabFine(
        int(factors[0]),
        int(factors[1]),
        n_readouts,
        *(window or (0, 0, *shape.window_shape)),
        *(a.ctypes.data for a in kept),
    )
    readouts = tables[0].shape[: -len(shape.node_shape) - 2]  # () or (R,)
    return fine, kept, (*readouts, *fine_shape[-2:])


def slab_fine_chi(
    slab_id: int,
    intensity,
    factors: tuple[int, int],
    runs,
    thermal,
    readout,
    trace,
    deviation,
    n_threads: int = N_THREADS,
    *,
    window: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Susceptibility on a window fx x fy times finer than the slab's (ak_slab_fine_chi).

    The deviation is interpolated to each fine pixel (quintic Lagrange through the stencil pixels on the cell mask, backend.h) and chi
    read out there at the fine intensity, in one pass that never stores the fine deviation.

    Args:
        slab_id: From `slab_create`; it need not be prepared.
        intensity: I on the fine window [fx Wx, fy Wy], W/m^2; [2, fx Wx, fy Wy] (I_f, I_d)
            for a slab of two intensity axes, whose rows are then bilinear in (I_f, I_d);
            [8, fx Wx, fy Wy] (`listed_nodes`) for a slab of listed nodes.
        factors: (fx, fy) >= 1, fine pixels per window pixel along x and y.
        runs: The fine mask [fx Wx, 2]: fine columns [start, end) of each fine row in the cell.
        thermal: p_th [g].
        readout: Readout vectors at the table nodes [node axes..., V, g], complex (node axes
            (n_nodes,) or (n_nodes, n_defect)); or R tables [R, node axes..., V, g], whose chi
            are read out in the same pass.
        trace: Trace vectors at the table nodes [node axes..., V, g].
        deviation: The slab's deviation packed [V, g, P] (`slab_solve`).
        n_threads: Threads; clamped to [1, the pool's].
        window: (x, y, Wx, Wy), the Wx x Wy pixels of the slab's window from (x, y) on that are
            read out; None for all of them.

    Returns:
        chi [fx Wx, fy Wy], or [R, fx Wx, fy Wy] for R tables, complex128.

    Raises:
        ValueError: If the slab is unknown, a factor is below 1 or an array does not fit.
        RuntimeError: If ak_slab_fine_chi fails (status named), e.g. a run outside the fine row, a
            window outside the slab's or a listed node outside the table.
    """
    deviation = np.require(deviation, dtype=np.float64, requirements=HOST_LAYOUT)
    shape = slab_shape(slab_id)
    fine, _kept, chi_shape = _slab_fine(
        shape, factors, (intensity, runs, thermal, readout, trace), deviation, window
    )  # _kept holds what fine points to until return
    chi = np.empty(chi_shape, dtype=np.complex128)
    context = _Context(None, AK_HOST, n_threads, PRECISIONS["float64"], 0.0)
    status = int(
        _library().ak_slab_fine_chi(
            slab_id,
            ctypes.pointer(context),
            ctypes.pointer(fine),
            deviation.ctypes.data,
            chi.ctypes.data,
        )
    )
    _check_status("ak_slab_fine_chi", status)
    return chi


def _check_combine(n_coefficients: int, shapes: list[tuple[int, ...]]) -> None:
    """Raise ValueError unless the arrays of a combine (native, metal or cuda) fit ak_combine.

    Args:
        n_coefficients: Coefficients given.
        shapes: Shapes of the arrays given.

    Raises:
        ValueError: If the counts differ or are outside [1, COMBINE_MAX_TERMS], or the shapes
            differ.
    """
    if n_coefficients != len(shapes) or not 1 <= len(shapes) <= COMBINE_MAX_TERMS:
        raise ValueError(
            f"need 1 to {COMBINE_MAX_TERMS} arrays, one coefficient each; got {len(shapes)}, "
            f"{n_coefficients}"
        )
    elif len(set(shapes)) != 1:
        raise ValueError(f"arrays of one shape needed, got {set(shapes)}")


def _combine_terms(
    coefficients: tuple[float, ...], addresses: list[int]
) -> tuple[ctypes.Array, ctypes.Array]:
    """The (arrays, coefficients) arguments of ak_combine or ak_cuda_combine."""
    pointers = (ctypes.c_void_p * len(addresses))(*addresses)
    weights = (ctypes.c_double * len(coefficients))(*coefficients)
    return pointers, weights


def combine(coefficients: tuple[float, ...], arrays: tuple) -> np.ndarray:
    """sum_k coefficients[k] arrays[k] in one new array, on the library's threads (ak_combine).

    One pass over the arrays in chunks of 2 MiB, the size of one huge page: the new array's
    pages are first touched by the pool's threads, not by one, each huge page by at most two
    (NumPy does not align the array to 2 MiB). Each array is taken as C-contiguous, aligned
    float64 (a copy if it is not: ak_combine refuses a pointer off 8 bytes).

    Args:
        coefficients: One per array, at most COMBINE_MAX_TERMS.
        arrays: Array-likes of one shape.

    Returns:
        The combination, a new float64 array of their shape.

    Raises:
        ValueError: If the counts differ or are outside [1, COMBINE_MAX_TERMS], or the shapes
            differ.
        RuntimeError: If the library is not built, or ak_combine fails (status named).
    """
    hosts = [np.require(a, dtype=np.float64, requirements=HOST_LAYOUT) for a in arrays]
    _check_combine(len(coefficients), [h.shape for h in hosts])
    out = np.empty(hosts[0].shape)
    pointers, weights = _combine_terms(coefficients, [h.ctypes.data for h in hosts])
    status = int(
        _library().ak_combine(out.ctypes.data, pointers, weights, len(hosts), out.size)
    )
    _check_status("ak_combine", status)
    return out


class RateRows(NamedTuple):
    """Rows of a stored table at rate columns, and the weighted sums of them `contract_rates` forms.

    Attributes:
        starts: Stored node c has the rows starts[c]:starts[c + 1], (n_stored + 1,).
        columns: The column of the rate functions of each row, (n_rows,).
        rows: The rows each output item sums, (count, n_terms).
        weights: Their weights, (count, n_terms); a term of weight 0 may be read, so the table is
            finite.
    """

    starts: np.ndarray
    columns: np.ndarray
    rows: np.ndarray
    weights: np.ndarray


def _check_contraction(
    table: np.ndarray,
    functions: np.ndarray,
    items: RateRows,
    out: np.ndarray,
    out_row: np.ndarray,
    base: np.ndarray | None,
    base_row: np.ndarray | None,
) -> None:
    """Raise ValueError unless the arguments of contract_rates fit ak_contract_rates.

    Raises:
        ValueError: If dtypes or shapes do not fit, or out cannot be written in place.
    """
    complex_rows = table.dtype == np.complex128
    stores = (np.complex128,) if complex_rows else (np.float64, np.float32)
    count = items.rows.shape[:1]
    if (
        table.dtype not in stores
        or out.dtype not in stores
        or (base is not None and base.dtype != stores[0])
    ):
        raise ValueError(
            "need table and out both complex128 or both float64 or float32, base complex128 or "
            f"float64; got {table.dtype}, {out.dtype}, {None if base is None else base.dtype}"
        )
    elif (
        table.ndim < MATRIX_NDIM
        or functions.ndim != MATRIX_NDIM
        or functions.shape[1] != table.shape[1]
    ):
        raise ValueError(
            f"table (n_stored, n_functions, ...) and functions (n_columns, n_functions) needed, "
            f"got {table.shape}, {functions.shape}"
        )
    elif any(
        a is not None and (a.ndim == 0 or a.shape[1:] != table.shape[2:])
        for a in (out, base)
    ):
        raise ValueError(
            f"out and base need rows of shape {table.shape[2:]}, got {out.shape}, "
            f"{None if base is None else base.shape}"
        )
    elif (
        items.starts.shape != (table.shape[0] + 1,)
        or items.columns.shape != (items.starts[-1],)
        or items.rows.ndim != MATRIX_NDIM
        or items.weights.shape != items.rows.shape
        or out_row.shape != count
    ):
        raise ValueError(
            "items and out_row do not fit: starts (n_stored + 1,), columns (starts[-1],), "
            "rows and weights (count, n_terms), out_row (count,)"
        )
    elif base is not None and (base_row is None or base_row.shape != count):
        raise ValueError(
            f"base needs base_row {count}, got {None if base_row is None else base_row.shape}"
        )
    elif not (out.flags.c_contiguous and out.flags.aligned and out.flags.writeable):
        raise ValueError("out must be C-contiguous, aligned and writeable")


def contract_rates(
    table: np.ndarray,
    functions: np.ndarray,
    items: RateRows,
    out: np.ndarray,
    out_row: np.ndarray,
    base: np.ndarray | None = None,
    base_row: np.ndarray | None = None,
    n_threads: int = N_THREADS,
) -> None:
    """Weighted sums of a stored table's rows at the rate functions, on the library's threads (ak_contract_rates).

    out[out_row[p]] = base[base_row[p]] + sum_t items.weights[p, t] row[items.rows[p, t]], with
    row[l] = sum_m functions[items.columns[l], m] table[c, m] of row l's stored node c. The sums are
    float64 whatever the storage.

    Args:
        table: (n_stored, n_functions, ...), float32, float64 or complex128.
        functions: The rate functions at each column, (n_columns, n_functions).
        items: The rows and the sums of them.
        out: (n_out, ...) of the trailing shape of table, float32 or float64 (complex128 for a
            complex table), written in place at out_row; its other rows are kept.
        out_row: Row of out of each item, (count,), distinct.
        base: (n_base, ...) of the trailing shape of table, float64 (complex128), added; None for
            nothing.
        base_row: Row of base of each item, (count,); read only with base.
        n_threads: Threads, at most one per physical core is used.

    Raises:
        ValueError: If dtypes or shapes do not fit, or out is not C-contiguous, aligned and
            writeable.
        RuntimeError: If the library is not built, or ak_contract_rates fails (status named),
            e.g. a row out of range.
    """
    table = np.require(table, requirements=HOST_LAYOUT)
    base = None if base is None else np.require(base, requirements=HOST_LAYOUT)
    functions = np.require(functions, dtype=np.float64, requirements=HOST_LAYOUT)
    starts, columns, rows, out_row = (
        np.require(a, dtype=np.int64, requirements=HOST_LAYOUT)
        for a in (items.starts, items.columns, items.rows, out_row)
    )
    if base_row is not None:
        base_row = np.require(base_row, dtype=np.int64, requirements=HOST_LAYOUT)
    items = RateRows(
        starts,
        columns,
        rows,
        np.require(items.weights, dtype=np.float64, requirements=HOST_LAYOUT),
    )
    _check_contraction(table, functions, items, out, out_row, base, base_row)
    parts = COMPLEX_PARTS if table.dtype == np.complex128 else 1
    contraction = _RateContraction(
        *table.shape[:2],
        functions.shape[0],
        math.prod(table.shape[2:]) * parts,
        *rows.shape,
        0 if base is None else base.shape[0],
        out.shape[0],
        table.ctypes.data,
        functions.ctypes.data,
        *(a.ctypes.data for a in items),
        _address(base),
        _address(base_row),
        out_row.ctypes.data,
        *(
            PRECISIONS["float32" if a.dtype == np.float32 else "float64"]
            for a in (table, out)
        ),
        n_threads,
    )
    status = int(
        _library().ak_contract_rates(ctypes.pointer(contraction), out.ctypes.data)
    )
    _check_status("ak_contract_rates", status)


def used_nodes(
    axes, pixels, n_threads: int = N_THREADS
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """The nodes of a table that sets of pixels read (ak_used_nodes).

    On two axes a pixel reads the four corners of its cell. On three it reads the CORNERS corners of
    the simplex of its cell that holds it (pumping.pixel_nodes), which are listed too.

    Args:
        axes: The table's node axes, two or three, each 0 and then ascending.
        pixels: Sets of pixels, each the pixels' places on every axis, of one shape.
        n_threads: Threads, at most one per physical core is used.

    Returns:
        The mask of the used nodes over the axes; and on three axes, of each set, what a slab of the
        used nodes in row-major order takes for them (`listed_nodes`), float64,
        ``[2 CORNERS, *shape]``.

    Raises:
        ValueError: If the places of a set differ in shape, or are not one for each axis.
        RuntimeError: If the library is not built, or ak_used_nodes fails (status named).
    """
    axes = [
        np.require(axis, dtype=np.float64, requirements=HOST_LAYOUT) for axis in axes
    ]
    pixels = [
        [np.require(a, dtype=np.float64, requirements=HOST_LAYOUT) for a in places]
        for places in pixels
    ]
    if any(
        len(places) != len(axes) or len({a.shape for a in places}) != 1
        for places in pixels
    ):
        raise ValueError(
            f"need {len(axes)} arrays of one shape for each set of pixels, got "
            f"{[[a.shape for a in places] for places in pixels]}"
        )
    used = np.empty([axis.size for axis in axes], dtype=bool)
    listed = tuple(
        np.empty((2 * CORNERS, *places[0].shape))
        for places in (pixels if len(axes) == SIMPLEX_AXES else ())
    )
    flat = [a for places in pixels for a in places]
    lookup = _PixelLookup(
        used.shape,
        tuple(axis.ctypes.data for axis in axes),
        len(axes),
        len(pixels),
        n_threads,
        (ctypes.c_int64 * len(pixels))(*(places[0].size for places in pixels)),
        (ctypes.c_void_p * len(flat))(*(a.ctypes.data for a in flat)),
    )
    addresses = (ctypes.c_void_p * len(listed))(*(a.ctypes.data for a in listed))
    status = int(
        _library().ak_used_nodes(
            ctypes.pointer(lookup), used.ctypes.data, addresses if listed else None
        )
    )
    _check_status("ak_used_nodes", status)
    return used, listed


def cylinder_flux(
    table: "CubicSpline",
    bounds: np.ndarray,
    scale: np.ndarray,
    nodes: np.ndarray,
    weights: np.ndarray,
    n_threads: int = N_THREADS,
) -> tuple[np.ndarray, np.ndarray]:
    """trapping._cylinder_flux on the library's threads (ak_cylinder_flux).

    Args:
        table: ln S against ln s, s in m, on uniform knots (trapping.chord_table).
        bounds: Annulus boundaries from the axis to the wall, m, increasing, (n + 1,).
        scale: Absorption scale of each annulus, positive, (n,).
        nodes: Gauss-Legendre nodes of the lines of an annulus on [0, 1], (l,).
        weights: Their weights, (l,).
        n_threads: Threads, at most one per physical core is used.

    Returns:
        Length-weighted probabilities, m^2, (n, n + 1), last column the escape; and the summed
        chord length of each annulus, m^2, (n,).

    Raises:
        ValueError: If the shapes do not fit, or the table's knots are not uniform.
        RuntimeError: If the library is not built, or ak_cylinder_flux fails (status named).
    """
    arrays = [
        np.require(a, dtype=np.float64, requirements=HOST_LAYOUT)
        for a in (bounds, scale, nodes, weights, table.x, table.c)
    ]
    n, lines, knots = scale.size, nodes.size, table.x.size
    expected = [(n + 1,), (n,), (lines,), (lines,), (knots,), (SPLINE_TERMS, knots - 1)]
    if [a.shape for a in arrays] != expected:
        raise ValueError(
            f"need arrays of shapes {expected}, got {[a.shape for a in arrays]}"
        )
    uniform, step = np.linspace(table.x[0], table.x[-1], knots, retstep=True)
    if not np.all(np.abs(table.x - uniform) <= KNOT_ATOL * step):
        raise ValueError("need a chord table on uniform knots of ln s (chord_table)")
    bound, scales, node, weight, knot, coefficient = (a.ctypes.data for a in arrays)
    flux, length = np.empty((n, n + 1)), np.empty(n)
    status = int(
        _library().ak_cylinder_flux(
            n,
            bound,
            scales,
            lines,
            node,
            weight,
            knots,
            knot,
            coefficient,
            flux.ctypes.data,
            length.ctypes.data,
            n_threads,
        )
    )
    _check_status("ak_cylinder_flux", status)
    return flux, length


def solve(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve matrix x = rhs by LU with partial pivoting, on the calling thread alone (ak_solve).

    np.linalg.solve of 128 rows wakes OpenBLAS's threads (Linux), one per core whatever n_threads is.

    Args:
        matrix: (n, n), n >= 1.
        rhs: (n,) or (n, k), k >= 1.

    Returns:
        x, float64, of the shape of rhs; nan everywhere if the matrix has an entry that is not finite.

    Raises:
        ValueError: If the shapes do not fit.
        np.linalg.LinAlgError: If the matrix is exactly singular.
        RuntimeError: If the library is not built, or ak_solve fails (status named).
    """
    # copies: ak_solve overwrites both
    a = np.array(matrix, dtype=np.float64, order="F")
    x = np.array(rhs, dtype=np.float64, order="F")
    if (
        a.ndim != MATRIX_NDIM
        or a.shape != 2 * x.shape[:1]
        or x.ndim > MATRIX_NDIM
        or x.size == 0
    ):
        raise ValueError(
            f"need (n, n) and (n,) or (n, k) arrays, n, k >= 1: {a.shape} and {x.shape}"
        )
    n = x.shape[0]
    status = int(_library().ak_solve(n, x.size // n, a.ctypes.data, x.ctypes.data))
    if status == AK_E_LAPACK:
        raise np.linalg.LinAlgError("Singular matrix")
    _check_status("ak_solve", status)
    return x


def _destroy_slab(lib: ctypes.CDLL, slabs: dict[int, _SlabShape], slab_id: int) -> int:
    """`slab_destroy` on library lib (native, metal or cuda), its shapes dropped from slabs."""
    status = int(lib.ak_slab_destroy(slab_id))
    slabs.pop(slab_id, None)
    return status


def slab_destroy(slab_id: int) -> int:
    """Destroy a slab and drop its shapes; returns the ak_status of ak_slab_destroy."""
    return _destroy_slab(_library(), _SLABS, slab_id)
