"""Split-step propagation against closed forms (design checks V7, V7b).

Closed forms: the paraxial Gaussian beam E ∝ (-i z_R / q) exp(i k r^2 / 2q), q = z - i z_R,
https://en.wikipedia.org/wiki/Gaussian_beam#Mathematical_form; Beer-Lambert with
alpha = k Im chi (docs/explanation/susceptibility.md:50-62); and the thin-medium Kerr phase
(k/2) Re chi_2 I_0 L_eff (notes/design/reference_model.md section 4, V7b).
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi.ballistic import plane_grid
from alkalichi.propagation import field_intensity, gaussian_field, propagate_slab

D2_WAVELENGTH = 780.241209686e-9  # m; Rb87 D2 vacuum wavelength, Steck Rb87 table 3
WAVENUMBER = 2 * math.pi / D2_WAVELENGTH  # rad/m
POWER = 1.0  # W; owner regime
N_PIXELS = (
    64  # per axis; 128 changes the V7 errors by < 2e-12 and the V7b phases by < 2e-10
)

# Diffracting beam: z_R = k w^2 / 2 = 0.161 m, so over LENGTH w grows 1.59x and the Gouy
# phase reaches 0.89 rad.
SMALL_WAIST = 0.2e-3  # m
SMALL_HALF_WINDOW = 2e-3  # m; edge intensity 1e-24 of the peak at LENGTH (measured)
LENGTH = 0.2  # m; owner cell length
VACUUM_SLABS = 4  # slabs over LENGTH; chi = 0 makes every slab exact

# V5 chi: tier-1 weak-field chi(0) of build_chi_table(423.15, 2.23e-3, -2e9) at b854abe
# (alpha = 93.2 m^-1).
CHI_WEAK = 0.0027957626358736934 + 1.1574570429410998e-05j
WEAK_LENGTH = (
    5e-3  # m; transmission exp(-alpha L) = 0.627, phase (k/2) Re chi L = 56 rad
)

# V7b: owner beam over a thin slab (L / z_R = 1e-3), alpha L = 1 so that L_eff = 0.63 L.
WAIST = 2.23e-3  # m; owner beam
HALF_WINDOW = 8e-3  # m; |E| at the edge 2.6e-6 of the peak
KERR_LENGTH = 0.02  # m
KERR_ALPHA = 50.0  # m^-1; chi_0 = i alpha / k (Re chi(0) subtracted upstream)
CHI_2 = -1.5e-10  # m^2/W; self-defocusing, phi_NL = -0.977 rad at 1 W
KERR_SLABS = (20, 40, 80)  # slab counts of the dz-convergence check

# Strang order: a Gaussian chi(x, y) lens, 3.2 rad of phase and alpha L = 0.97 on axis.
CHI_LENS = 4e-6 + 6e-7j
ORDER_SLABS = (8, 16, 32)  # slab counts over LENGTH
JVP_DIRECTION = 1e-6 + 0.5e-6j  # amplitude of the chi perturbation, the lens profile
JVP_STEP = 1e-3  # central difference step along the direction; truncation ~ step^2

VACUUM_RTOL = (
    1e-10  # measured: w 1e-15, Gouy phase 1.3e-12 rad, field 1.5e-12 of the peak
)
POWER_RTOL = 1e-12  # measured 1.3e-15 (64^2)
WEAK_RTOL = (
    1e-12  # measured 2.2e-16 on the power ratio, 1.1e-13 on the on-axis field ratio
)
KERR_RTOL = 1e-3  # measured -6.6e-4 after Richardson; scales with phi_NL (-3.4e-4 at CHI_2 / 2): the self-defocusing the thin-medium form neglects
KERR_ORDER = (
    0.9,
    1.1,
)  # measured 1.009: chi frozen at slab entry lags by dz / 2, first order whatever the split
STRANG_ORDER = (1.9, 2.1)  # measured 2.020
JVP_RTOL = (
    1e-6  # measured 7.0e-8 at JVP_STEP (7.0e-6 at 10 x JVP_STEP: the step^2 truncation)
)


def _grid(half_window):
    axis = np.linspace(-half_window, half_window, N_PIXELS, endpoint=False)
    return plane_grid(axis, axis, math.inf)


def _power(grid, field):
    return float(jnp.sum(field_intensity(field))) * (grid.x[1] - grid.x[0]) ** 2


def _waist(grid, field):
    """1/e^2 radius from the second moment: w^2 = 2 <r^2> for a Gaussian."""
    intensity = np.asarray(field_intensity(field))
    radius_sq = grid.x[:, None] ** 2 + grid.y[None, :] ** 2
    return math.sqrt(2 * np.sum(radius_sq * intensity) / np.sum(intensity))


def _on_axis(field):
    return complex(field[N_PIXELS // 2, N_PIXELS // 2])


def _march(field, chi, grid, length, n_slabs):
    for _ in range(n_slabs):
        field = propagate_slab(field, chi, grid, D2_WAVELENGTH, length / n_slabs)
    return field


def _kerr_march(field, grid, n_slabs):
    """Kerr march: chi = chi_0 + chi_2 I from the field entering each slab, then frozen."""
    chi_0 = 1j * KERR_ALPHA / WAVENUMBER
    for _ in range(n_slabs):
        chi = chi_0 + CHI_2 * field_intensity(field)
        field = propagate_slab(field, chi, grid, D2_WAVELENGTH, KERR_LENGTH / n_slabs)
    return field


def _lens_chi(grid):
    radius_sq = grid.x[:, None] ** 2 + grid.y[None, :] ** 2
    return CHI_LENS * np.exp(-2 * radius_sq / SMALL_WAIST**2)


def test_gaussian_field_power_and_peak():
    grid = _grid(SMALL_HALF_WINDOW)
    field = gaussian_field(grid, POWER, SMALL_WAIST)
    peak = 2 * POWER / (math.pi * SMALL_WAIST**2)
    assert _power(grid, field) == pytest.approx(POWER, rel=POWER_RTOL)
    assert float(field_intensity(_on_axis(field))) == pytest.approx(
        peak, rel=POWER_RTOL
    )


def test_vacuum_gaussian_beam():
    """V7, chi = 0: waist w(z), on-axis Gouy phase -atan(z / z_R) and power."""
    grid = _grid(SMALL_HALF_WINDOW)
    entrance = gaussian_field(grid, POWER, SMALL_WAIST)
    chi = np.zeros(grid.window_shape(), dtype=complex)
    exit_field = _march(entrance, chi, grid, LENGTH, VACUUM_SLABS)
    rayleigh = WAVENUMBER * SMALL_WAIST**2 / 2
    waist = SMALL_WAIST * math.sqrt(1 + (LENGTH / rayleigh) ** 2)
    gouy = np.angle(_on_axis(exit_field) / _on_axis(entrance))
    assert _waist(grid, exit_field) == pytest.approx(waist, rel=VACUUM_RTOL)
    assert gouy == pytest.approx(-math.atan(LENGTH / rayleigh), abs=VACUUM_RTOL)
    assert _power(grid, exit_field) == pytest.approx(POWER, rel=POWER_RTOL)


def test_uniform_chi_is_beer_lambert():
    """V7, uniform chi: power exp(-k Im chi L), on-axis phase (k/2) Re chi L - Gouy."""
    grid = _grid(SMALL_HALF_WINDOW)
    entrance = gaussian_field(grid, POWER, SMALL_WAIST)
    chi = np.full(grid.window_shape(), CHI_WEAK)
    exit_field = propagate_slab(entrance, chi, grid, D2_WAVELENGTH, WEAK_LENGTH)
    rayleigh = WAVENUMBER * SMALL_WAIST**2 / 2
    medium = np.exp(1j * WAVENUMBER * CHI_WEAK * WEAK_LENGTH / 2)
    beam = -1j * rayleigh / (WEAK_LENGTH - 1j * rayleigh)
    transmission = _power(grid, exit_field) / POWER
    assert transmission < 1  # Im chi > 0 absorbs
    assert transmission == pytest.approx(
        math.exp(-WAVENUMBER * CHI_WEAK.imag * WEAK_LENGTH), rel=WEAK_RTOL
    )
    assert _on_axis(exit_field) / _on_axis(entrance) == pytest.approx(
        medium * beam, rel=WEAK_RTOL
    )


def test_kerr_thin_medium_phase():
    """V7b: on-axis phi_NL -> (k/2) Re chi_2 I_0 L_eff, first order in dz."""
    grid = _grid(HALF_WINDOW)
    entrance = gaussian_field(grid, POWER, WAIST)
    rayleigh = WAVENUMBER * WAIST**2 / 2
    phases = [
        np.angle(_on_axis(_kerr_march(entrance, grid, n)) / _on_axis(entrance))
        + math.atan(KERR_LENGTH / rayleigh)
        for n in KERR_SLABS
    ]
    order = math.log2((phases[0] - phases[1]) / (phases[1] - phases[2]))
    extrapolated = 2 * phases[2] - phases[1]  # Richardson, first order
    peak = 2 * POWER / (math.pi * WAIST**2)
    effective = (1 - math.exp(-KERR_ALPHA * KERR_LENGTH)) / KERR_ALPHA
    expected = WAVENUMBER / 2 * CHI_2 * peak * effective
    assert KERR_ORDER[0] < order < KERR_ORDER[1]
    assert extrapolated == pytest.approx(expected, rel=KERR_RTOL)


def test_strang_split_is_second_order():
    """Frozen non-uniform chi: successive differences shrink as dz^2."""
    grid = _grid(SMALL_HALF_WINDOW)
    entrance = gaussian_field(grid, POWER, SMALL_WAIST)
    chi = _lens_chi(grid)
    fields = [np.asarray(_march(entrance, chi, grid, LENGTH, n)) for n in ORDER_SLABS]
    order = math.log2(
        np.linalg.norm(fields[0] - fields[1]) / np.linalg.norm(fields[1] - fields[2])
    )
    assert STRANG_ORDER[0] < order < STRANG_ORDER[1]


def _exit_on_axis(chi, entrance, grid):
    exit_field = propagate_slab(entrance, chi, grid, D2_WAVELENGTH, LENGTH)
    return exit_field[N_PIXELS // 2, N_PIXELS // 2]


def test_jvp_in_chi_matches_finite_difference():
    grid = _grid(SMALL_HALF_WINDOW)
    entrance = gaussian_field(grid, POWER, SMALL_WAIST)
    chi = jnp.asarray(_lens_chi(grid))
    direction = jnp.asarray(_lens_chi(grid) * JVP_DIRECTION / CHI_LENS)
    _, tangent = jax.jvp(
        lambda c: _exit_on_axis(c, entrance, grid), (chi,), (direction,)
    )
    difference = (
        _exit_on_axis(chi + JVP_STEP * direction, entrance, grid)
        - _exit_on_axis(chi - JVP_STEP * direction, entrance, grid)
    ) / (2 * JVP_STEP)
    assert complex(difference) == pytest.approx(complex(tangent), rel=JVP_RTOL)


def test_shape_mismatch_raises():
    grid = _grid(SMALL_HALF_WINDOW)
    field = gaussian_field(grid, POWER, SMALL_WAIST)
    with pytest.raises(ValueError, match="window shape"):
        propagate_slab(field, np.zeros((2, 2)), grid, D2_WAVELENGTH, LENGTH)
