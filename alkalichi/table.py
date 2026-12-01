"""chi(I) table of one D line on a log-I grid, with its exact linear chi(0) and interpolation."""

import functools
import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from alkalichi.basis import Basis, build_basis
from alkalichi.constants import DEFAULT_DETUNING_REFERENCE, DETUNING_REFERENCES
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import (
    collision_rates,
    core_detuning,
    default_velocity_points,
    linear_susceptibility,
    susceptibility,
)

INTENSITY_MIN = 1.0  # W/m^2; table lower edge, linear chi(0) is used below it
INTENSITY_MAX = 1.0e6  # W/m^2; above the 6.4e5 W/m^2 (64 W/cm^2) owner maximum
POINTS_PER_DECADE = 512  # grid nodes per decade; measured midpoint phase error 2.83e-4 rad over 0.2 m at -2 GHz (Zeeman) < pi/5000
PRODUCTION_ISOTOPE = "Rb87"  # owner 2026-12-01
PRODUCTION_LINES = ("D2",)  # owner 2026-12-01
PRODUCTION_RESOLUTION = "zeeman"  # owner 2026-12-01; hyperfine is ablation A1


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


def table_intensities(
    intensity_min: float, intensity_max: float, n_points: int
) -> np.ndarray:
    """Intensity nodes, logspace in log10 I between the two edges."""
    return np.logspace(math.log10(intensity_min), math.log10(intensity_max), n_points)


def production_basis() -> Basis:
    """Basis of the production table: Rb87 D2 in the Zeeman delta-m = 0 sector."""
    return build_basis(PRODUCTION_ISOTOPE, PRODUCTION_LINES, PRODUCTION_RESOLUTION)


def _check_edges(intensity_min: float, intensity_max: float) -> None:
    """Raise ValueError unless 0 < intensity_min < intensity_max."""
    if not 0 < intensity_min < intensity_max:
        raise ValueError(
            f"need 0 < intensity_min < intensity_max, got {intensity_min}, {intensity_max}"
        )
    else:
        pass


def _check_density(points_per_decade: int) -> None:
    """Raise ValueError unless points_per_decade is at least 1."""
    if points_per_decade < 1:
        raise ValueError(f"points_per_decade must be >= 1, got {points_per_decade}")
    else:
        pass


def _mesh_arrays(n_velocity: int) -> tuple[jax.Array, ...]:
    """Doppler mesh of n_velocity nodes as jax arrays."""
    return tuple(jnp.asarray(a) for a in doppler_mesh(n_velocity))


def build_chi_table(
    temperature,
    waist,
    detuning: float,
    *,
    basis: Basis | None = None,
    detuning_reference: str = DEFAULT_DETUNING_REFERENCE,
    intensity_min: float = INTENSITY_MIN,
    intensity_max: float = INTENSITY_MAX,
    points_per_decade: int = POINTS_PER_DECADE,
    n_velocity: int | None = None,
) -> ChiTable:
    """Tabulate the Doppler-averaged chi(I) of one line on a log-I grid.

    Args:
        temperature: Cell temperature, K.
        waist: Beam waist, m.
        detuning: Lab detuning from detuning_reference, Hz.
        basis: Level basis; defaults to production_basis().
        detuning_reference: Name of the absolute reference of the detuning.
        intensity_min: Lower grid edge, W/m^2.
        intensity_max: Upper grid edge, W/m^2.
        points_per_decade: Grid nodes per decade of intensity.
        n_velocity: Doppler mesh size; defaults to default_velocity_points.

    Returns:
        The ChiTable with chi(I_k) and the exact chi_zero.

    Raises:
        ValueError: On invalid edges, points_per_decade or an unknown reference.
    """
    _check_edges(intensity_min, intensity_max)
    _check_density(points_per_decade)
    if basis is None:
        basis = production_basis()
    else:
        pass
    delta = core_detuning(basis, detuning, detuning_reference)
    line = DETUNING_REFERENCES[detuning_reference].line
    n_points = round(points_per_decade * math.log10(intensity_max / intensity_min)) + 1
    rates = collision_rates(basis, line, temperature, waist)
    if n_velocity is None:
        n_velocity = default_velocity_points(basis, line, rates)
    else:
        pass
    mesh = _mesh_arrays(n_velocity)
    sup = build_superoperators(basis)
    kwargs = {"basis": basis, "sup": sup, "line": line, "delta": delta, "rates": rates}
    intensities = table_intensities(intensity_min, intensity_max, n_points)
    chi = jax.lax.map(
        functools.partial(susceptibility, mesh=mesh, **kwargs), intensities
    )
    chi_zero = linear_susceptibility(mesh=mesh, **kwargs)
    return ChiTable(
        intensity_min=intensity_min,
        intensity_max=intensity_max,
        n_points=n_points,
        chi=np.asarray(chi, dtype=np.complex128),
        chi_zero=complex(chi_zero),
        wavelength=basis.wavelength[line],
        isotope=basis.isotope,
        line=line,
        resolution=basis.resolution,
        temperature=temperature,
        waist=waist,
        detuning=detuning,
        detuning_reference=detuning_reference,
    )


def interpolate_chi(table: ChiTable, intensity):
    """Interpolate chi at intensity linearly in log I, with exact edges.

    Inside the grid, chi is linear in log I between nodes. Below I_min it is
    chi_zero + (chi[0] - chi_zero) * I / I_min. Above I_max it is clamped to chi[-1].
    """
    intensity = np.asarray(intensity, dtype=float)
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
