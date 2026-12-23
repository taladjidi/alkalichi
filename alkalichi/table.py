"""chi(I) table of one D line on a log-I grid, with its exact linear chi(0) and interpolation."""

import enum
import functools
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from alkalichi import native
from alkalichi.basis import Basis, build_basis
from alkalichi.constants import DEFAULT_DETUNING_REFERENCE, DETUNING_REFERENCES
from alkalichi.doppler import VoigtTarget, doppler_mesh, uniform_mesh, velocity_meshes
from alkalichi.liouvillian import SuperOperators, _superoperators
from alkalichi.precision import get_precision
from alkalichi.steady import SOLVER_PRECISION, check_transfer_line, solver_precision
from alkalichi.susceptibility import (
    Rates,
    check_transfer_switch,
    check_trapping_factor,
    chi_prefactor,
    collision_rates,
    core_detuning,
    dark_transfer_field,
    linear_susceptibility,
    rabi_frequency,
    susceptibility,
    transfer_fixed_point,
    trapping_fixed_point,
    voigt_target,
)

INTENSITY_MIN = 1.0  # W/m^2; table lower edge, linear chi(0) is used below it
INTENSITY_MAX = 1.0e6  # W/m^2; above the 6.4e5 W/m^2 (64 W/cm^2) owner maximum
POINTS_PER_DECADE = 512  # grid nodes per decade; measured midpoint phase error 2.83e-4 rad over 0.2 m at -2 GHz (Zeeman) < pi/5000
MESH_CHECK_POINTS_PER_DECADE = 64  # log-I nodes per decade on which the default Doppler mesh is checked; the +6.8 GHz feature spans I = 1e4 to 3e5 W/m^2, 95 of these nodes (Rb87 D2, 150 C, measured 2026-12-18)
PRODUCTION_ISOTOPE = "Rb87"  # owner 2026-12-01
PRODUCTION_LINES = ("D2",)  # owner 2026-12-01
PRODUCTION_RESOLUTION = "zeeman"  # owner 2026-12-01; hyperfine is ablation A1
CELL_LENGTH = 0.2  # m; owner cell, converts a phase budget into a chi tolerance
PHASE_TARGET = (
    math.pi / 5000
)  # rad over CELL_LENGTH; 1/100 of the owner's pi/50 lab accuracy
DOPPLER_SHARE = 0.1  # fraction of PHASE_TARGET given to the Doppler quadrature
DOPPLER_SAFETY = 1.15  # quadrature_error is an estimate: actual/estimate reaches 1.006 above an estimate of 1e-10 of a unit-amplitude line (quadrature_error docstring); doppler_tolerance is 3.4e-9 of the line at 150 C, 3.9e-10 at 200 C; owner 2026-12-01
GPU_MATRICES_PER_STEP = 1344  # Liouvillians per lax.map step on GPU; 64 x 21, RTX 3050 f64 1.13 s vs 2.99 s unbatched, flat over 672-2016 (notes/design/performance.md)
INTENSITY_AXIS = (
    "intensity"  # name of the device-mesh axis the intensities are split over
)
FALLBACK_STACKLEVEL = 3  # frames up to the caller of build_chi_table: _rank_fallback (or _trapping_fallback), build_chi_table, caller
MIN_TABLE_POINTS = 2  # nodes; fewer cannot hold both grid edges


@dataclass(frozen=True)
class ChiTable:
    """chi(I_k) on logspace(I_min, I_max, n_points); chi includes chi_zero.

    Attributes:
        intensity_min: Lower grid edge, W/m^2.
        intensity_max: Upper grid edge, W/m^2.
        n_points: Number of grid nodes.
        chi: Total chi(I_k), complex128 (n_points,). Re chi(0) is not subtracted.
        chi_zero: Exact linear response. The NLSE adapter subtracts chi_zero.real.
        wavelength: Line wavelength, m.
        isotope: Isotope name.
        line: D line name.
        resolution: Level resolution of the basis.
        temperature: Cell temperature, K.
        waist: Beam waist, m.
        detuning: Lab detuning from detuning_reference, Hz.
        detuning_reference: Name of the absolute reference of the detuning.
        n_velocity: Number of Doppler nodes (the mesh is uniform only for an explicit n_velocity
            or in the wing: build_chi_table).
        solver: steady_state solver, "float64", "mixed" or "float32".
        method: Table algorithm, "poles" or "direct".
        batch_size: Intensities per lax.map step, None for one at a time (always None for poles).
    """

    intensity_min: float
    intensity_max: float
    n_points: int
    chi: np.ndarray
    chi_zero: complex
    wavelength: float
    isotope: str
    line: str
    resolution: str
    temperature: float
    waist: float
    detuning: float
    detuning_reference: str
    n_velocity: int
    solver: str
    method: str
    batch_size: int | None

    @property
    def precision(self) -> str:
        """Precision of the solver, "float64" or "float32"."""
        return SOLVER_PRECISION[self.solver]


def table_intensities(
    intensity_min: float, intensity_max: float, n_points: int
) -> np.ndarray:
    """Intensity nodes of a table, evenly spaced in log10 I between the two edges.

    Args:
        intensity_min: Lower grid edge, W/m^2.
        intensity_max: Upper grid edge, W/m^2.
        n_points: Number of nodes.

    Returns:
        The nodes, W/m^2, shape (n_points,).
    """
    return np.logspace(math.log10(intensity_min), math.log10(intensity_max), n_points)


def table_points(
    intensity_min: float, intensity_max: float, points_per_decade: int
) -> int:
    """Number of log-I nodes between the two edges at points_per_decade.

    Raises:
        ValueError: Unless 0 < intensity_min < intensity_max < inf, points_per_decade >= 1 and
            the grid has at least MIN_TABLE_POINTS nodes.
    """
    if not 0 < intensity_min < intensity_max < math.inf or points_per_decade < 1:
        raise ValueError(
            "need 0 < intensity_min < intensity_max < inf and points_per_decade >= 1, got "
            f"{intensity_min}, {intensity_max}, {points_per_decade}"
        )
    else:
        n_points = (
            round(points_per_decade * math.log10(intensity_max / intensity_min)) + 1
        )
    if n_points < MIN_TABLE_POINTS:
        raise ValueError(
            f"{points_per_decade} points per decade put {n_points} node on "
            f"[{intensity_min}, {intensity_max}]; need {MIN_TABLE_POINTS} to reach both edges"
        )
    else:
        return n_points


def _check_cell(temperature: float, detuning: float, waist: float = math.inf) -> None:
    """Raise ValueError unless T is positive and finite, the detuning finite and the waist positive."""
    if not (0 < temperature < math.inf and math.isfinite(detuning) and waist > 0):
        raise ValueError(
            "need a finite temperature > 0, a finite detuning and a waist > 0, got "
            f"{temperature}, {detuning}, {waist}"
        )


@functools.cache
def production_basis() -> Basis:
    """Basis of the production table: Rb87 D2 in the Zeeman delta-m = 0 sector, built once per process."""
    return build_basis(PRODUCTION_ISOTOPE, PRODUCTION_LINES, PRODUCTION_RESOLUTION)


def _check_pole_status(status: np.ndarray) -> None:
    """Raise ValueError if any velocity class of the pole setup is singular.

    Valid rates reach it: rates.transit and rates.ground_relaxation both 0 leave the ground
    populations without relaxation, so the steady state is not unique. The direct method
    gives no finite chi there either, so the error has no fallback.
    """
    if np.any(status == native.STATUS_SINGULAR):
        raise ValueError(
            "singular velocity class in the pole setup (no unique steady state, as when "
            "rates.transit and rates.ground_relaxation are both 0); the direct method has no "
            "finite chi there either, so no fallback exists: check the cell parameters"
        )


def _check_finite(chi: np.ndarray, chi_zero: complex) -> None:
    """Raise RuntimeError if the table holds a non-finite chi (it would corrupt a propagation silently)."""
    if not (np.all(np.isfinite(chi)) and np.isfinite(chi_zero)):
        raise RuntimeError("the chi table is not finite; check the cell parameters")


def _check_devices(devices: Sequence[jax.Device]) -> None:
    """Raise ValueError if devices is empty."""
    if len(devices) == 0:
        raise ValueError("devices must name at least one device, got none")


def doppler_tolerance(wavelength: float) -> float:
    """Target |delta chi| of the Doppler quadrature: DOPPLER_SHARE of PHASE_TARGET over CELL_LENGTH, over DOPPLER_SAFETY.

    The phase error over a length L is k L |delta chi| / 2, with k = 2 pi / wavelength.

    Args:
        wavelength: Line wavelength, m.

    Returns:
        Tolerance on |delta chi|.
    """
    return (
        DOPPLER_SHARE
        * PHASE_TARGET
        * wavelength
        / (math.pi * CELL_LENGTH * DOPPLER_SAFETY)
    )


def _pole_checkable(basis: Basis, sup: SuperOperators, line: str, rates: Rates) -> bool:
    """Whether the native pole table can check a mesh here: built, no fine-structure levels, rank at least native.min_rank()."""
    if not native.available() or rates.fine_structure is not None:
        return False
    else:
        rank = native.plan_rank(native.plan(sup, line, basis))
        return not native.below_min_rank(rank)


def _mesh_chi(
    mesh: tuple[np.ndarray, np.ndarray], intensities: np.ndarray, pole: dict
) -> np.ndarray:
    """Chi at the intensities, then chi_zero, from the float64 pole table on a mesh."""
    chi, chi_zero = _pole_chi(intensities, mesh=mesh, solver="float64", **pole)
    return np.append(chi, chi_zero)


def _agree(chi: np.ndarray, finer: np.ndarray, tolerance: float, share: float) -> bool:
    """Whether two _mesh_chi agree within the tolerance, or within that share of the contrast.

    The contrast is the largest |chi(I) - chi(0)| up to I. The share holds for chi(I) - chi(0) at
    every I, and for chi(0), whose error is a uniform phase, against the largest contrast of all.
    """
    change = finer - chi
    contrast = np.maximum.accumulate(np.abs(finer[:-1] - finer[-1]))
    return bool(
        np.max(np.abs(change)) <= tolerance
        or (
            np.all(np.abs(change[:-1] - change[-1]) <= share * contrast)
            and abs(change[-1]) <= share * contrast[-1]
        )
    )


def _checked_mesh(
    target: VoigtTarget, intensities: np.ndarray, pole: dict, share: float
) -> tuple[np.ndarray, np.ndarray]:
    """The first of doppler.velocity_meshes(share) whose chi(I) agrees with the next one's (_agree).

    Every mesh is sized on chi(0). At high intensity a light-shifted feature of width
    gamma_perp / (k u) can sit between the poles (Rb87 D2 at +6.8 GHz from F2_F3p, 1e4 to
    3e5 W/m^2), which chi(0) does not see: chi(I) on the mesh is compared with chi(I) on the next
    one, and the next one is taken while they disagree. The loop ends at the uniform mesh.
    """
    meshes = velocity_meshes([target], share)
    mesh, chi = next(meshes), None
    for finer in meshes:
        if chi is None:
            chi = _mesh_chi(mesh, intensities, pole)
        finer_chi = _mesh_chi(finer, intensities, pole)
        if _agree(chi, finer_chi, target.tolerance, share):
            return mesh
        mesh, chi = finer, finer_chi
    return mesh


def _velocity_mesh(
    n_velocity: int | None,
    *,
    basis: Basis,
    sup: SuperOperators,
    line: str,
    rates: Rates,
    delta: float,
    intensity_range: tuple[float, float],
    contrast_share: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Doppler mesh of a table: doppler_mesh(n_velocity) for a count, else the default at the line's doppler_tolerance.

    The default is the first mesh _checked_mesh accepts (Gauss-Hermite off resonance, graded near it) where
    the native pole table can check it (_pole_checkable), else the uniform mesh of default_velocity_points. The check runs at
    MESH_CHECK_POINTS_PER_DECADE over intensity_range, with rates.trapping at 0 and the
    excitation transfer off, so it depends neither on the table's own grid density nor on
    those rates: every rate pair of a trapped table takes the mesh of its R = 0 table. With
    the transfer on, chi(I) on that mesh stays within the tolerance of the uniform one: Rb87 D2
    at 150 C, tier-1 rates at a 2.23 mm waist, 1 to 1e6 W/m^2, ten detunings from -1.5 to
    +7.3 GHz from F2_F3p, the worst (-1.5 GHz) at 0.99 of the tolerance (2026-12-21).
    With trapping or the transfer on, the Gauss-Hermite rule at -2.5 GHz stays within 0.24 of it
    (same cell, trapping_factor 0.5, 2026-12-22). Another cell needs its own check, against an
    explicit n_velocity.

    Args:
        n_velocity: Node count of the uniform mesh, or None for the default.
        basis: Level basis of the isotope.
        sup: Superoperators of the basis.
        line: "D1" or "D2".
        rates: Collision and Doppler rates.
        delta: Core detuning of the laser at rest, rad/s.
        intensity_range: Lowest and highest positive node of the table, W/m^2.
        contrast_share: Error of chi over its contrast chi(I) - chi(0) that a mesh may have
            (_agree); 0 holds every mesh to the tolerance.

    Returns:
        Nodes x and weights w.
    """
    if n_velocity is not None:
        return doppler_mesh(n_velocity)
    tolerance = doppler_tolerance(basis.wavelength[line])
    target = voigt_target(basis, line, rates, delta, tolerance)
    if not _pole_checkable(basis, sup, line, rates):
        return uniform_mesh([target])
    else:
        n_points = table_points(*intensity_range, MESH_CHECK_POINTS_PER_DECADE)
        intensities = table_intensities(*intensity_range, n_points)
        pole = {
            "basis": basis,
            "sup": sup,
            "line": line,
            "delta": delta,
            "rates": rates._replace(
                trapping=0.0, transfer_rates=0.0, transfer_field=None
            ),
        }
        return _checked_mesh(target, intensities, pole, contrast_share)


def _default_batch_size(platform: str, n_velocity: int) -> int | None:
    """Intensities per lax.map step: one at a time on CPU, GPU_MATRICES_PER_STEP matrices on GPU."""
    if platform == "gpu":
        return max(1, round(GPU_MATRICES_PER_STEP / n_velocity))
    else:
        return None


def default_solver(platform: str) -> str:
    """Solver of the global precision: "float32", or the fastest float64 one ("mixed" on GPU)."""
    if get_precision() == "float32":
        return "float32"
    elif platform == "gpu":
        return "mixed"
    else:
        return "float64"


class _Closure(enum.Enum):
    """Fixed point solved at every intensity of a direct table."""

    NONE = "none"  # rates used as given
    TRAPPING = "trapping"  # trapping_fixed_point, trapping_factor > 0
    TRANSFER = "transfer"  # transfer_fixed_point, rates.transfer_field set


def _closure(rates: Rates, trapping_factor: ArrayLike) -> _Closure:
    """The _Closure of a table (_check_transfer refuses both)."""
    if rates.transfer_field is not None:
        return _Closure.TRANSFER
    elif np.any(np.asarray(trapping_factor) > 0):
        return _Closure.TRAPPING
    else:
        return _Closure.NONE


def _default_method(rates: Rates) -> str:
    """Table algorithm: "poles" if the native extension is built and the excitation transfer off, else "direct".

    The pole kernels have no excitation-transfer term (its mean fields change with I); the
    direct method is then the default, without a warning.
    """
    if native.available() and rates.transfer_field is None:
        return "poles"
    else:
        return "direct"


def _check_transfer(
    rates: Rates, trapping_factor: ArrayLike, sup: SuperOperators, line: str
) -> None:
    """With the excitation transfer on, raise unless sup has its terms on line and the trapping closure is off.

    Raises:
        NotImplementedError: If rates.transfer_field and a trapping_factor > 0 are both set.
        ValueError: If rates.transfer_field is set and sup has no transfer terms on line.
    """
    if rates.transfer_field is None:
        return
    elif np.any(np.asarray(trapping_factor) > 0):
        raise NotImplementedError(
            "the trapping closure (trapping_factor) with the excitation transfer "
            "(rates.transfer_field) is not implemented"
        )
    else:
        check_transfer_line(sup, line)


def _rank_fallback(method: str, sup: SuperOperators, line: str, basis: Basis) -> str:
    """method, or "direct" with a UserWarning if it is "poles" and the basis rank is below native.min_rank()."""
    if method != "poles":
        return method
    rank = native.plan_rank(native.plan(sup, line, basis))
    if native.below_min_rank(rank):
        warnings.warn(
            f"{native.rank_limit_message(rank)}; build_chi_table uses the direct method",
            UserWarning,
            stacklevel=FALLBACK_STACKLEVEL,
        )
        return "direct"
    else:
        return method


def _trapping_fallback(method: str, rates: Rates, trapping_factor: ArrayLike) -> str:
    """method, or "direct" with a UserWarning if it is "poles" and radiation trapping is on.

    The native pole kernels carry the six terms of native.velocity_theta, not R_trap.
    """
    if method == "poles" and (
        np.any(np.asarray(trapping_factor) > 0)
        or np.any(np.asarray(rates.trapping) != 0)
    ):
        warnings.warn(
            "the pole method has no radiation-trapping term; build_chi_table uses the direct "
            "method",
            UserWarning,
            stacklevel=FALLBACK_STACKLEVEL,
        )
        return "direct"
    else:
        return method


def _check_trapping(rates: Rates, trapping_factor: ArrayLike) -> None:
    """Raise ValueError unless every 0 <= trapping_factor < 1, every rates.trapping >= 0, and not both set.

    A negative R_trap is not a physical (completely positive) generator; the traced
    assemble_liouvillian cannot check it, so every table builder checks it here.
    """
    check_trapping_factor(trapping_factor)
    trapping = np.asarray(rates.trapping, dtype=float)
    if not np.all(trapping >= 0):
        raise ValueError(
            f"need rates.trapping >= 0, got {trapping} s^-1: a negative "
            "radiation-trapping rate is not a physical generator"
        )
    elif np.any(np.asarray(trapping_factor) > 0) and np.any(trapping != 0):
        raise ValueError(
            "set either rates.trapping (a fixed R_trap) or trapping_factor (R_trap from the "
            f"closure), not both; got {trapping} s^-1 and {trapping_factor}"
        )


def _check_converged(converged: np.ndarray) -> None:
    """Raise RuntimeError if a trapping or excitation-transfer fixed point did not converge."""
    if not np.all(converged):
        raise RuntimeError(
            f"the fixed point did not converge at {np.sum(~converged)} intensities within "
            "TRAPPING_MAX_STEPS (trapping) or TRANSFER_MAX_STEPS (excitation transfer) "
            "Newton steps"
        )


def _closure_chi(intensity, *, factor: ArrayLike, rates: Rates, **kwargs):
    """Susceptibility at the fixed point of trapping_fixed_point, and whether it converged."""
    point = trapping_fixed_point(intensity, factor=factor, rates=rates, **kwargs)
    chi = susceptibility(intensity, rates=rates._replace(trapping=point.rate), **kwargs)
    return chi, point.converged


def _transfer_chi(intensity, *, rates: Rates, **kwargs):
    """Susceptibility at the fixed point of transfer_fixed_point, and whether it converged."""
    point = transfer_fixed_point(intensity, rates=rates, **kwargs)
    chi = susceptibility(
        intensity, rates=rates._replace(transfer_field=point.field), **kwargs
    )
    return chi, point.converged


def _chunk_chi(
    intensities,
    *,
    batch_size: int | None,
    trapping_factor: ArrayLike,
    basis: Basis,
    sup: SuperOperators,
    line: str,
    delta,
    rates: Rates,
    mesh,
    solver: str,
):
    """Susceptibility at each intensity of one device's chunk, batch_size per step.

    Returns chi and, per intensity, whether the trapping or excitation-transfer fixed point
    converged (always True without a closure, where rates is used as given).
    """
    common = {
        "basis": basis,
        "sup": sup,
        "line": line,
        "delta": delta,
        "rates": rates,
        "mesh": mesh,
        "solver": solver,
    }
    match _closure(rates, trapping_factor):
        case _Closure.TRAPPING:
            chi = functools.partial(_closure_chi, factor=trapping_factor, **common)
            return jax.lax.map(chi, intensities, batch_size=batch_size)
        case _Closure.TRANSFER:
            chi = functools.partial(_transfer_chi, **common)
            return jax.lax.map(chi, intensities, batch_size=batch_size)
        case _Closure.NONE:
            chi = functools.partial(susceptibility, **common)
            values = jax.lax.map(chi, intensities, batch_size=batch_size)
            return values, jnp.ones(values.shape, dtype=bool)


def _trim(values, n: int) -> np.ndarray:
    """The first n entries of values, as a NumPy array."""
    return np.asarray(values)[:n]


def _sharded_chi(intensities: np.ndarray, devices: Sequence[jax.Device], body):
    """Apply body to the intensities split evenly over devices, padded with the last intensity.

    body returns a pytree of arrays over the intensities; so does _sharded_chi, as NumPy.
    """
    n_devices = len(devices)
    padded = np.pad(intensities, (0, -len(intensities) % n_devices), mode="edge")
    device_mesh = jax.sharding.Mesh(np.asarray(devices), (INTENSITY_AXIS,))
    spec = jax.sharding.PartitionSpec(INTENSITY_AXIS)
    # check_vma=False: the body has no collectives, and custom_linear_solve fails the check
    sharded = jax.shard_map(
        body, mesh=device_mesh, in_specs=spec, out_specs=spec, check_vma=False
    )
    return jax.tree.map(functools.partial(_trim, n=len(intensities)), sharded(padded))


def _mesh_arrays(mesh: tuple[np.ndarray, np.ndarray]) -> tuple[jax.Array, ...]:
    """Doppler nodes and weights as jax arrays."""
    return tuple(jnp.asarray(a) for a in mesh)


def _direct_chi(
    intensities: np.ndarray,
    devices: Sequence[jax.Device],
    *,
    batch_size: int | None,
    trapping_factor: ArrayLike,
    basis: Basis,
    sup: SuperOperators,
    line: str,
    delta,
    rates: Rates,
    mesh,
    solver: str,
) -> tuple[np.ndarray, complex]:
    """Susceptibility at the intensities, sharded over devices, and chi_zero, by the JAX solvers.

    chi_zero needs no closure: at I = 0 the fixed point is R_trap = 0 and the dark
    excitation-transfer field (no excited atoms).
    """
    body = functools.partial(
        _chunk_chi,
        batch_size=batch_size,
        trapping_factor=trapping_factor,
        basis=basis,
        sup=sup,
        line=line,
        delta=delta,
        rates=rates,
        mesh=mesh,
        solver=solver,
    )
    chi, converged = _sharded_chi(intensities, devices, body)
    _check_converged(converged)
    dark = (
        rates
        if rates.transfer_field is None
        else rates._replace(
            transfer_field=dark_transfer_field(
                basis, line, rates.fine_structure is not None
            )
        )
    )
    linear = functools.partial(
        linear_susceptibility,
        basis=basis,
        sup=sup,
        line=line,
        delta=delta,
        rates=dark,
        mesh=mesh,
        solver=solver,
    )
    # compiled: 0.28 s, eager 0.72 s (Ryzen 3 4100, 8 devices)
    chi_zero = jax.jit(linear)()
    return np.asarray(chi, dtype=np.complex128), complex(chi_zero)


def _pole_chi(
    intensities: np.ndarray,
    *,
    basis: Basis,
    sup: SuperOperators,
    line: str,
    delta,
    rates: Rates,
    mesh,
    solver: str,
) -> tuple[np.ndarray, complex]:
    """Susceptibility at the intensities and chi_zero from the native pole table (one ak_table call)."""
    x, w = mesh
    dipole = basis.reduced_dipole[line]
    sums = native.table(
        native.plan(sup, line, basis),
        np.asarray(native.velocity_theta(delta, rates, x)),
        np.asarray(w),
        np.asarray(rabi_frequency(intensities, dipole)),
        precision=solver_precision(solver),
    )
    _check_pole_status(np.asarray(sums["status"]))
    prefactor = float(chi_prefactor(rates.density, dipole))
    chi = prefactor * np.asarray(sums["chi"])
    return chi, complex(prefactor * np.asarray(sums["slope"]))


def build_chi_table(
    temperature,
    waist,
    detuning: float,
    *,
    basis: Basis | None = None,
    detuning_reference: str = DEFAULT_DETUNING_REFERENCE,
    rates: Rates | None = None,
    intensity_min: float = INTENSITY_MIN,
    intensity_max: float = INTENSITY_MAX,
    points_per_decade: int = POINTS_PER_DECADE,
    n_velocity: int | None = None,
    devices: Sequence[jax.Device] | None = None,
    batch_size: int | None = None,
    solver: str | None = None,
    trapping_factor: ArrayLike = 0.0,
) -> ChiTable:
    """Tabulate the Doppler-averaged chi(I) of one line on a log-I grid.

    The pole method evaluates the whole grid in one native call (alkalichi.native.table): a
    pole setup per velocity class, then a sum of poles per intensity, threaded over the CPU
    cores. The direct method solves every (intensity, velocity) steady state with the JAX
    solvers, the intensities split evenly over devices. The table uses the pole method
    unless it cannot: without the native extension, with the excitation transfer on
    (rates.transfer_field set, collision_rates(..., transfer=True)), with radiation trapping
    on (rates.trapping or trapping_factor nonzero), or when the even-to-odd coupling rank r
    of the basis is below native.min_rank() (r = 0: the light couples no level). The last two
    fall back with a UserWarning; table.method records the method used. With the excitation
    transfer on, the mean fields are solved at every intensity
    (susceptibility.transfer_fixed_point) and rates.transfer_field is replaced. JAX exposes one
    CPU device by default; call jax.config.update("jax_num_cpu_devices", n) before the
    first JAX computation to get n of them (direct method only: measured 3.7x end to end on
    16 threads of an M3 Max, benchmarks/README.md; the pole method ignores devices).

    Args:
        temperature: Cell temperature, K.
        waist: Beam waist (1/e^2 intensity radius), m.
        detuning: Lab detuning from detuning_reference, Hz.
        basis: Level basis; defaults to production_basis().
        detuning_reference: Name of the absolute reference of the detuning.
        rates: Rates of the cell; defaults to collision_rates at temperature and waist.
            Pass a modified copy (rates._replace(transit=0.0)) to switch a physics term
            off; temperature and waist are then only recorded in the table.
            collision_rates(..., isotope_fraction=eta) gives a natural-abundance or
            enriched cell (the table does not record eta).
        intensity_min: Lower grid edge, W/m^2.
        intensity_max: Upper grid edge, W/m^2.
        points_per_decade: Grid nodes per decade of intensity.
        n_velocity: Doppler mesh size: a count gives the uniform trapezoid
            doppler_mesh(n_velocity); None (default) gives the mesh of _velocity_mesh at the
            doppler_tolerance of the line: Gauss-Hermite off resonance, graded near it, and checked
            on chi(I) where the native pole table is available, uniform otherwise.
        devices: Devices the intensities are split over (direct method); defaults to
            jax.devices(). Checked for both methods; the first sets the default solver.
        batch_size: Intensities per lax.map step on each device (direct method); defaults
            to one at a time on CPU and GPU_MATRICES_PER_STEP / n_velocity on GPU. Ignored
            and stored as None by the pole method.
        solver: steady_state solver; defaults to "float32" if get_precision() is "float32",
            else "mixed" on GPU and "float64" otherwise. The pole method uses only its
            precision: "float32" runs the native float32 kernels, the others float64.
        trapping_factor: Trapping factor f_F, 0 <= f_F < 1, of the radiation-trapping
            closure R_trap,F <a_F> = f_F Gamma (p <e_F> + (1 - p) x trapping-excited emission)
            (p the redistributed share of rates.redistributed_share; net uptake of the
            trapped light of F, susceptibility.TrappingBalance), solved at every intensity
            (susceptibility.trapping_fixed_point): one per ground F in ascending F, (n_F,),
            or a scalar for the same on every F; 0 (default) leaves rates.trapping as given.
            Not recorded in the table, like rates.

    Returns:
        The ChiTable with chi(I_k) and the exact chi_zero.

    Raises:
        ValueError: On a non-positive temperature or waist, a non-finite detuning, invalid
            edges or points_per_decade, an unknown reference, no devices, an unknown
            solver, a singular velocity class in the pole setup (rates.transit and
            rates.ground_relaxation both 0), a trapping_factor outside [0, 1), or both
            trapping_factor and rates.trapping nonzero, or the excitation transfer on with
            a basis that has no transfer terms on the line, or a transfer rate set with
            transfer_field None (check_transfer_switch).
        NotImplementedError: If the excitation transfer and a trapping_factor > 0 are both
            on.
        RuntimeError: If the table is not finite (without the native extension, what
            rates.transit and rates.ground_relaxation both 0 raise), or a trapping or
            excitation-transfer fixed point did not converge.
    """
    _check_cell(temperature, detuning, waist)
    n_points = table_points(intensity_min, intensity_max, points_per_decade)
    if basis is None:
        basis = production_basis()
    delta = core_detuning(basis, detuning, detuning_reference)
    line = DETUNING_REFERENCES[detuning_reference].line
    if rates is None:
        rates = collision_rates(basis, line, temperature, waist)
    check_transfer_switch(rates)
    _check_trapping(rates, trapping_factor)
    if devices is None:
        devices = jax.devices()
    _check_devices(devices)
    platform = devices[0].platform
    if solver is None:
        solver = default_solver(platform)
    sup = _superoperators(basis, rates.fine_structure is not None)
    mesh = _mesh_arrays(
        _velocity_mesh(
            n_velocity,
            basis=basis,
            sup=sup,
            line=line,
            rates=rates,
            delta=delta,
            intensity_range=(intensity_min, intensity_max),
        )
    )
    n_velocity = mesh[0].size
    _check_transfer(rates, trapping_factor, sup, line)
    method = _trapping_fallback(_default_method(rates), rates, trapping_factor)
    method = _rank_fallback(method, sup, line, basis)
    intensities = table_intensities(intensity_min, intensity_max, n_points)
    if method == "poles":
        batch_size = None
        chi, chi_zero = _pole_chi(
            intensities,
            basis=basis,
            sup=sup,
            line=line,
            delta=delta,
            rates=rates,
            mesh=mesh,
            solver=solver,
        )
    else:
        if batch_size is None:
            batch_size = _default_batch_size(platform, n_velocity)
        chi, chi_zero = _direct_chi(
            intensities,
            devices,
            batch_size=batch_size,
            trapping_factor=trapping_factor,
            basis=basis,
            sup=sup,
            line=line,
            delta=delta,
            rates=rates,
            mesh=mesh,
            solver=solver,
        )
    _check_finite(chi, chi_zero)
    return ChiTable(
        intensity_min=intensity_min,
        intensity_max=intensity_max,
        n_points=n_points,
        chi=chi,
        chi_zero=chi_zero,
        wavelength=basis.wavelength[line],
        isotope=basis.isotope,
        line=line,
        resolution=basis.resolution,
        temperature=temperature,
        waist=waist,
        detuning=detuning,
        detuning_reference=detuning_reference,
        n_velocity=n_velocity,
        solver=solver,
        method=method,
        batch_size=batch_size,
    )


def interpolate_chi(table: ChiTable, intensity):
    """Interpolate chi at intensity linearly in log I, with exact edges.

    Inside the grid, chi is linear in log I between nodes. Below I_min it is
    chi_zero + (chi[0] - chi_zero) * I / I_min. Above I_max it is clamped to chi[-1].

    Args:
        table: The chi table.
        intensity: Intensities, W/m^2, any shape, >= 0.

    Returns:
        Total chi (chi_zero included), complex, of the intensity's shape.

    Raises:
        ValueError: If an intensity is negative or NaN.
    """
    intensity = np.asarray(intensity, dtype=float)
    if not np.all(intensity >= 0):
        raise ValueError("intensities must be >= 0")
    log_nodes = np.log10(
        table_intensities(table.intensity_min, table.intensity_max, table.n_points)
    )
    log_i = np.log10(np.clip(intensity, table.intensity_min, table.intensity_max))
    inside = np.interp(log_i, log_nodes, table.chi)
    below = (
        table.chi_zero
        + (table.chi[0] - table.chi_zero) * intensity / table.intensity_min
    )
    return np.where(intensity < table.intensity_min, below, inside)
