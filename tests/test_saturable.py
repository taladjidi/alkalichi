"""Tier 0: fit of NLSE's saturable Kerr medium to a chi(I) table, against exact saturable laws."""

import math

import jax
import pytest
from alkalichi import saturable
from alkalichi.doppler import doppler_mesh
from alkalichi.saturable import fit_saturable
from alkalichi.susceptibility import (
    chi_prefactor,
    collision_rates,
    core_detuning,
    rabi_frequency,
)
from alkalichi.table import (
    INTENSITY_MAX,
    INTENSITY_MIN,
    POINTS_PER_DECADE,
    ChiTable,
    build_chi_table,
    table_intensities,
    table_points,
)
from conftest import (
    D2_WAVELENGTH as WAVELENGTH,
    OWNER_TEMPERATURE as T_OWNER,
    OWNER_WAIST as WAIST,
)
from scipy.optimize import OptimizeResult

# Re chi change per n2 I s: NLSE steps dphi/dz = k n2 I s (docs/physics_problem.md:15-20 at
# 93d69b7) and (k/2) Re chi (NLSE/solvers/chi_medium.py:5); written here, not imported from
# alkalichi.saturable, so that a wrong factor there fails these tests
CHI_PER_N2 = 2.0
CHI_ZERO_REAL = 2.7957626668106863e-3  # Re chi(0) of the -2 GHz production table (tests/test_table.py CHI_ZERO)
# (n2 m^2/W, alpha 1/m, I_sat W/m^2): rounded fits of the production tables at -2, -5 and 0 GHz
# (I_sat inside, above and well inside the grid), no index change, and no saturation
SATURABLE_LAWS = (
    (-4.0e-9, 93.0, 2.35e5),
    (-1.2e-10, 14.2, 2.6e6),
    (2.2e-7, 1.0e5, 7.5e3),
    (0.0, 93.0, 2.35e5),
    (-4.0e-9, 93.0, math.inf),
)
SYNTHETIC_RTOL = 1e-12  # relative; float64 rounding of the table, measured max 1.4e-15 (index_error, -5 GHz law)
REFERENCE = (
    "D2_centroid"  # the two_level fixture has zero energies: Delta = 2 pi detuning
)
# Hz from REFERENCE: owner wing, red and blue of the line at Delta = 6 gamma_perp (I_sat inside the grid), resonance
TWO_LEVEL_DETUNINGS = (-2e9, -5e7, 0.0, 5e7)
N_VELOCITY = (
    41  # Doppler nodes; the trapezoid weights sum to 1 - 4e-16 (fewer do not sum to 1)
)
SMALL_DENSITY = 8  # points per decade; 49 nodes over 1-1e6 W/m^2
TWO_LEVEL_RTOL = 1e-12  # relative; float64 rounding of the solver, measured max 1.0e-15
CPU = jax.devices("cpu")


def _saturable_table(n2: float, alpha: float, i_sat: float) -> ChiTable:
    """Production-grid table of Re chi(0) + 2 n2 I s + i (alpha / k) s, s = 1 / (1 + I/I_sat)."""
    n_points = table_points(INTENSITY_MIN, INTENSITY_MAX, POINTS_PER_DECADE)
    intensity = table_intensities(INTENSITY_MIN, INTENSITY_MAX, n_points)
    saturation = 1 / (1 + intensity / i_sat)
    absorption = alpha * WAVELENGTH / (2 * math.pi)
    chi = (
        CHI_ZERO_REAL
        + CHI_PER_N2 * n2 * intensity * saturation
        + 1j * absorption * saturation
    )
    return ChiTable(
        intensity_min=INTENSITY_MIN,
        intensity_max=INTENSITY_MAX,
        n_points=n_points,
        chi=chi,
        chi_zero=complex(CHI_ZERO_REAL, absorption),
        wavelength=WAVELENGTH,
        isotope="Rb87",
        line="D2",
        resolution="zeeman",
        temperature=T_OWNER,
        waist=WAIST,
        detuning=0.0,
        detuning_reference=REFERENCE,
        n_velocity=N_VELOCITY,
        solver="float64",
        method="direct",
        batch_size=None,
    )


@pytest.mark.parametrize(("n2", "alpha", "i_sat"), SATURABLE_LAWS)
def test_recovers_saturable_law(n2, alpha, i_sat):
    """A table of an exact saturable law gives back its n2, alpha and I_sat, and no error."""
    table = _saturable_table(n2, alpha, i_sat)
    fit = fit_saturable(table)
    assert fit.n2 == pytest.approx(n2, rel=SYNTHETIC_RTOL)
    assert fit.alpha == pytest.approx(alpha, rel=SYNTHETIC_RTOL)
    # compared as I_max / I_sat, which is 0 without saturation; abs is on that ratio
    assert table.intensity_max / fit.I_sat == pytest.approx(
        table.intensity_max / i_sat, rel=SYNTHETIC_RTOL, abs=SYNTHETIC_RTOL
    )
    assert fit.index_error <= SYNTHETIC_RTOL
    assert fit.absorption_error <= SYNTHETIC_RTOL


def test_no_saturation_gives_infinite_i_sat():
    """A table without saturation gives I_sat = inf exactly, not a huge finite value."""
    assert fit_saturable(_saturable_table(*SATURABLE_LAWS[-1])).I_sat == math.inf


def test_gain_warns():
    """A table with gain (Im chi < 0) gives back its negative alpha, with a RuntimeWarning."""
    n2, alpha, i_sat = SATURABLE_LAWS[0]
    with pytest.warns(RuntimeWarning, match="gain"):
        fit = fit_saturable(_saturable_table(n2, -alpha, i_sat))
    assert fit.alpha == pytest.approx(-alpha, rel=SYNTHETIC_RTOL)


def _two_level_saturable(basis, rates, delta) -> tuple[float, float, float, complex]:
    """Closed-form n2, alpha, I_sat(Delta) and chi(0) of the two-level atom at rest.

    chi(I) = chi(0) / (1 + I / I_sat(Delta)), chi(0) = (N d^2 / eps0 hbar) (i gamma - Delta) /
    (gamma^2 + Delta^2), I_sat(Delta) = Gamma_1 (gamma^2 + Delta^2) / (gamma Omega(1 W/m^2)^2)
    (docs/derivations/two-level.md, "Susceptibility and saturation intensity"), so
    alpha = k Im chi(0) and n2 = -Re chi(0) / (CHI_PER_N2 I_sat(Delta)).
    """
    decay = basis.decay_rate["D2"]
    dipole = basis.reduced_dipole["D2"]
    gamma = 0.5 * (decay + float(rates.self_broadening)) + float(rates.transit)
    gamma_1 = decay + float(rates.transit)
    rabi2_per_intensity = float(rabi_frequency(1.0, dipole)) ** 2
    scale = 0.5 * float(chi_prefactor(rates.density, dipole))
    chi_zero = scale * (1j * gamma - delta) / (gamma**2 + delta**2)
    i_sat = gamma_1 * (gamma**2 + delta**2) / (gamma * rabi2_per_intensity)
    alpha = 2 * math.pi / basis.wavelength["D2"] * chi_zero.imag
    return -chi_zero.real / (CHI_PER_N2 * i_sat), alpha, i_sat, chi_zero


@pytest.mark.parametrize("detuning", TWO_LEVEL_DETUNINGS)
def test_two_level_at_rest(two_level, detuning):
    """A library table of the two-level atom at rest gives its closed-form n2, alpha and I_sat(Delta)."""
    rates = collision_rates(two_level, "D2", T_OWNER, WAIST)._replace(doppler_width=0.0)
    table = build_chi_table(
        T_OWNER,
        WAIST,
        detuning,
        basis=two_level,
        detuning_reference=REFERENCE,
        rates=rates,
        points_per_decade=SMALL_DENSITY,
        n_velocity=N_VELOCITY,
        devices=CPU,
    )
    delta = float(core_detuning(two_level, detuning, REFERENCE))
    n2, alpha, i_sat, chi_zero = _two_level_saturable(two_level, rates, delta)
    # at rest every class is the same atom, so chi is the closed form times the weight sum, 1 - 2.3e-12 (tails cut at VELOCITY_CUTOFF)
    share = doppler_mesh(N_VELOCITY)[1].sum()
    n2, alpha = share * n2, share * alpha
    fit = fit_saturable(table)
    # n2 = 0 on resonance: its error is weighed by the index change it makes at saturation
    assert abs(fit.n2 - n2) * CHI_PER_N2 * i_sat <= TWO_LEVEL_RTOL * abs(chi_zero)
    assert fit.alpha == pytest.approx(alpha, rel=TWO_LEVEL_RTOL)
    assert fit.I_sat == pytest.approx(i_sat, rel=TWO_LEVEL_RTOL)
    assert fit.index_error <= TWO_LEVEL_RTOL
    assert fit.absorption_error <= TWO_LEVEL_RTOL


def _not_converged(*args, **kwargs) -> OptimizeResult:
    """least_squares stand-in that reports no convergence."""
    return OptimizeResult(success=False, message="stand-in: no convergence")


def test_not_converged_raises(monkeypatch):
    """A least squares that does not converge raises instead of returning its last point."""
    monkeypatch.setattr(saturable, "least_squares", _not_converged)
    with pytest.raises(RuntimeError, match="did not converge: stand-in"):
        fit_saturable(_saturable_table(*SATURABLE_LAWS[0]))
