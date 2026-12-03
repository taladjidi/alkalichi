"""Paraxial split-step propagation of the field through one slab of frozen susceptibility.

The envelope E of the field E exp(i (k z - omega t)) obeys, in the paraxial limit,

    dE/dz = (i / 2k) lap_perp E + i (k / 2) chi(x, y) E,

with k = 2 pi / lambda the vacuum wavenumber and chi frozen over the slab
(notes/design/reference_model.md section 3.2). This is the convention of the chi the
package computes: a uniform chi scales the intensity by exp(-k Im chi z), so Im chi > 0
absorbs (alpha = k Im chi), and adds the phase (k / 2) Re chi z (n - 1 = Re chi / 2,
docs/explanation/susceptibility.md:50-62). The intensity is I = c eps0 |E|^2 / 2, as in
alkalichi.susceptibility.rabi_frequency. Fields are complex128 whatever
alkalichi.precision.set_precision, which only sets the chi solvers.

The slab is split symmetrically (Strang), medium/2 | diffraction | medium/2: one fft2
pair per slab, as many as the first-order split, and a global error O(dz^2) for a chi
frozen over the slab (G. Strang, SIAM J. Numer. Anal. 5, 506 (1968),
https://doi.org/10.1137/0705041). Diffraction is the exact Fourier multiplier
exp(-i k_perp^2 dz / 2k) on the PlaneGrid window, which is periodic: the field must
vanish at the window's edges (no absorbing boundary).
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from alkalichi.ballistic import PlaneGrid
from alkalichi.constants import SPEED_OF_LIGHT, VACUUM_PERMITTIVITY

# W/m^2 per (V/m)^2: I = c eps0 |E|^2 / 2 of a field E cos(k z - omega t)
INTENSITY_PER_FIELD_SQ = SPEED_OF_LIGHT * VACUUM_PERMITTIVITY / 2
GAUSSIAN_PEAK = 2.0  # peak intensity of a Gaussian beam in units of P / (pi w^2)
CHI_PHASE = 0.5  # dE/dz = i (k / 2) chi E: phase per unit k chi z
PARAXIAL = 0.5  # dE/dz = (i / 2k) lap_perp E: diffraction phase per unit k_perp^2 z / k
STRANG_HALF = 0.5  # fraction of the slab each medium half-step covers


def field_intensity(field) -> Array:
    """Intensity I = c eps0 |E|^2 / 2 of a field E in V/m, W/m^2."""
    return INTENSITY_PER_FIELD_SQ * jnp.abs(field) ** 2


def gaussian_field(grid: PlaneGrid, power: float, waist: float) -> Array:
    """Gaussian beam at its waist, centred on the cell axis, flat phase.

    Args:
        grid: Plane grid; the field is on its window.
        power: Beam power P, W.
        waist: 1/e^2 intensity radius w, m.

    Returns:
        E = sqrt(2 I / (c eps0)) with I = 2 P / (pi w^2) exp(-2 r^2 / w^2), V/m, complex,
        (n_x, n_y).
    """
    radius_sq = grid.x[:, None] ** 2 + grid.y[None, :] ** 2
    peak = GAUSSIAN_PEAK * power / (math.pi * waist**2)
    amplitude = np.sqrt(peak / INTENSITY_PER_FIELD_SQ)
    return jnp.asarray(amplitude * np.exp(-radius_sq / waist**2), dtype=complex)


def propagate_slab(
    field, chi, grid: PlaneGrid, wavelength: float, length: float
) -> Array:
    """Field after one slab of frozen chi: medium/2 | diffraction | medium/2.

    Differentiable in field and chi (forward mode, checked in tests/test_propagation.py).

    Args:
        field: Field envelope E on the grid window, V/m, complex (n_x, n_y).
        chi: Susceptibility on the window, complex (n_x, n_y), as alkalichi.nonlocal_chi.chi_map
            returns it; the uniform Re chi(0) is subtracted upstream if wanted.
        grid: Plane grid; diffraction is periodic over its window (x, y).
        wavelength: Vacuum wavelength lambda, m.
        length: Slab length dz, m.

    Returns:
        E at the slab's exit, complex128 (n_x, n_y).

    Raises:
        ValueError: If field or chi does not have the window's shape.
    """
    window_shape = grid.window_shape()
    if jnp.shape(field) != window_shape or jnp.shape(chi) != window_shape:
        raise ValueError(
            f"field {jnp.shape(field)} and chi {jnp.shape(chi)} must have the window "
            f"shape {window_shape}"
        )
    else:
        pass
    return _split_step(
        jnp.asarray(field, dtype=complex),
        jnp.asarray(chi, dtype=complex),
        jnp.asarray(_transverse_wavenumber_sq(grid)),
        math.tau / wavelength,
        length,
    )


def _transverse_wavenumber_sq(grid: PlaneGrid) -> np.ndarray:
    """k_x^2 + k_y^2 on the fft2 grid of the window, rad^2/m^2, (n_x, n_y)."""
    k_x = math.tau * np.fft.fftfreq(grid.x.size, grid.x[1] - grid.x[0])
    k_y = math.tau * np.fft.fftfreq(grid.y.size, grid.y[1] - grid.y[0])
    return k_x[:, None] ** 2 + k_y[None, :] ** 2


@jax.jit
def _split_step(field, chi, transverse_sq, wavenumber, length) -> Array:
    """Medium/2, exact diffraction over length, medium/2."""
    half_medium = jnp.exp(1j * CHI_PHASE * wavenumber * chi * STRANG_HALF * length)
    diffraction = jnp.exp(-1j * PARAXIAL * transverse_sq * length / wavenumber)
    spectrum = jnp.fft.fft2(field * half_medium) * diffraction
    return jnp.fft.ifft2(spectrum) * half_medium
