"""Checks of the Doppler-averaged susceptibility: Voigt closed form, Zeeman agreement, autodiff and regression."""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi.basis import build_basis
from alkalichi.constants import HBAR, ISOTOPES, VACUUM_PERMITTIVITY
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import (
    build_full_superoperators,
    build_superoperators,
    component_transfer,
    ground_projectors,
)
from alkalichi.rates import (
    most_probable_speed,
    number_density,
    redistributed_share,
    self_broadening_rate,
    spin_exchange_rate,
    transit_rate,
)
from alkalichi.susceptibility import (
    TRAPPING_MAX_STEPS,
    TRAPPING_RTOL,
    Rates,
    TrappingBalance,
    _Newton,
    _newton_converged,
    _newton_solve,
    check_trapping_factor,
    chi_prefactor,
    coherence_slope,
    collision_rates,
    core_detuning,
    default_velocity_points,
    excited_population,
    linear_susceptibility,
    susceptibility,
    trapping_balance,
    trapping_fixed_point,
)
from alkalichi.table import doppler_tolerance
from conftest import (
    OWNER_DETUNING,
    OWNER_TEMPERATURE as T_OWNER,
    OWNER_WAIST as WAIST,
)
from scipy.special import wofz

LENGTH = 0.2  # m; cell length, used for phase errors
RB87_D2 = build_basis("Rb87", ("D2",), "hyperfine")
RB85_D2 = build_basis("Rb85", ("D2",), "hyperfine")
SUP = build_superoperators(RB87_D2)
RATES = collision_rates(RB87_D2, "D2", T_OWNER, WAIST)
SHARE = float(
    redistributed_share(RB87_D2.decay_rate["D2"], RATES.self_broadening)
)  # p of trapping_fixed_point's default at RATES
NATURAL_FRACTION = ISOTOPES["Rb87"].abundance  # dimensionless; natural-abundance cell
NATURAL_RATES = collision_rates(
    RB87_D2, "D2", T_OWNER, WAIST, isotope_fraction=NATURAL_FRACTION
)
BAD_ISOTOPE_FRACTIONS = (0.0, -0.1, 1.5, math.nan, math.inf)  # outside (0, 1]
K = 2 * np.pi / RB87_D2.wavelength["D2"]  # rad/m; D2 wavenumber
MESH41 = tuple(jnp.asarray(a) for a in doppler_mesh(41))
# share of the atoms on the mesh, 1 - 2.28e-12: the tails past VELOCITY_CUTOFF are dropped
ATOMS41 = float(np.sum(MESH41[1]))
REGRESSION = {
    -2e9: (
        0.002795762671057312 + 1.1574567978693625e-05j,
        0.0026881536472699594 + 1.0951957747056658e-05j,
        0.0014492302105536606 + 4.108037549550055e-06j,
    ),
    -3.5e9: (
        0.0016365697120751465 + 3.5717242921281706e-06j,
        0.0016236930532363824 + 3.5295889555664223e-06j,
        0.0012714587381411067 + 2.396283047013611e-06j,
    ),
    -5e9: (
        0.0011814539490125518 + 1.7668348371683607e-06j,
        0.001178068868595158 + 1.7588571103324611e-06j,
        0.0010502241777744577 + 1.4618455087717318e-06j,
    ),
}
TRAPPING_POINT = 1e5  # s^-1; R_trap of the jvp check, near the closure at 1e4 W/m^2
TRAPPING_STEP = (
    10.0  # s^-1; central difference step in R_trap, measured rel error 5.4e-8
)
TRAPPING_INTENSITY = 1e4  # W/m^2; owner range
TRAPPING_RATES = (1e3, 1e6, 1e8)  # s^-1; laser-off trapping rates, weak to saturating
EXCITED_RTOL = 1e-12  # relative; laser-off <n_e>, measured 4.4e-16 (41 nodes hold ATOMS41 of the atoms)
BAD_FACTORS = (
    1.0,
    1.5,
    -0.1,
    math.nan,
    math.inf,
    (0.5, 1.0),
)  # trapping factors outside [0, 1), scalar or per F
UPTAKE_ATOL = 1e-14  # absolute, per thermal share; laser-off <a_F> / p_th,F vs (1 - 1.5 n_e) ATOMS41; measured 7.8e-16
PER_F_FACTORS = (0.9, 0.0)  # f_1, f_2 of the per-F closure check
# f_1, f_2 two decades apart: R_2 / R_1 = 7.5e-3 and 2.2e-3 at -2 GHz, 1e4 W/m^2; measured
# per-F balance at most 1.2e-13 (the Newton steps converge on both F together)
SPREAD_FACTORS = ((0.99, 0.01), (0.01, 0.99))
# Rates (s^-1) and last steps of a settled state: |step_2| / R_2 = 1e-3 > TRAPPING_RTOL, while
# |step_2| / max R = 1e-9 < TRAPPING_RTOL (the criterion relative to the largest rate stops there)
UNSETTLED_RATES = (1e6, 1.0)
UNSETTLED_STEPS = (0.0, 1e-3)
HELD_RATES = (1e6, 0.0)  # R_2 held at 0 by f_2 = 0, step 0: settled
FAKE_FACTOR = 0.9  # dimensionless; f_F of the injected balance with <a_F> = 0 or < 0
FAKE_UPTAKES = (
    0.0,
    -1.0,
)  # <a_F>: fixed-point step to R = +inf, and a fixed point at R < 0
D2_STIMULATED_RATIO = 2 / 4  # g_g / g_e = (2J + 1) / (2J' + 1) of D2
CLOSURE_FACTOR = 0.9  # dimensionless; trapping factor f of the closure jvp check
CLOSURE_STEP = (
    1e-5  # central-difference step in f; measured rel error 4.1e-9 (1.0e-9 at f = 0.5)
)
CLOSURE_JVP_RTOL = 1e-7  # relative; 25x the measured 4.1e-9
# (lab detuning Hz, I W/m^2, f). At the first two the Newton step from R = 0 points to R < 0;
# at the third the relative steps stall above 1e-12 (32 steps without ending at that tolerance).
CLOSURE_HARD_POINTS = ((0.0, 1e3, 0.999), (-1e9, 1e3, 0.9999), (-20e9, 1e3, 0.63))
CLOSURE_BALANCE_RTOL = 1e-9  # relative; photon balance at the fixed point, 30x the 3.1e-11 measured at -20 GHz (1.8e-15 at most at the two other points)
ZEEMAN_BASIS = build_basis("Rb87", ("D2",), "zeeman")
ZEEMAN_SUP = build_superoperators(ZEEMAN_BASIS)
ZEEMAN_RATES = collision_rates(ZEEMAN_BASIS, "D2", T_OWNER, WAIST)
PREFACTOR_RTOL = 1e-6  # relative; float32 epsilon is 1.2e-7
NONLINEAR_REFERENCE_POINTS = (
    201  # nodes; converged to 1e-15 at these detunings (measured)
)
NONLINEAR_INTENSITIES = (1e4, 6.4e5)  # W/m^2; owner range, low and peak
NONLINEAR_DETUNINGS = (-2e9, -5e9)  # Hz; default mesh 19 and 15 nodes
# Lab detuning -> (chi(1e4), chi(6.4e5)) for the Zeeman basis, reference F2_F3p (measured at 33f5a8c,
# after 10a5dee moved chi_NL by 3e-5).
ZEEMAN_REGRESSION = {
    -2e9: (
        0.0026872876903716284 + 1.0935706366653916e-05j,
        0.001483411520332503 + 4.28340333029078e-06j,
    ),
    -3.5e9: (
        0.0016234929719681466 + 3.5283730047975665e-06j,
        0.001293126689356116 + 2.4645416156378867e-06j,
    ),
    -5e9: (
        0.0011780207593087416 + 1.7586595601199583e-06j,
        0.0010586278856338247 + 1.4809716498866805e-06j,
    ),
}


def _kwargs(detuning_lab, mesh=MESH41, sup=SUP, basis=RB87_D2, rates=RATES):
    return {
        "basis": basis,
        "sup": sup,
        "line": "D2",
        "delta": core_detuning(basis, detuning_lab),
        "rates": rates,
        "mesh": mesh,
    }


def _index(basis, manifold, f):
    return next(
        i
        for i, level in enumerate(basis.labels)
        if level.manifold == manifold and level.f == f
    )


def _transition(basis, ground_f, excited_f):
    energy = np.asarray(basis.energy)
    return float(
        energy[_index(basis, "D2", excited_f)]
        - energy[_index(basis, "ground", ground_f)]
    )


def _voigt(detuning_lab, rates=RATES):
    delta = core_detuning(RB87_D2, detuning_lab)
    gamma_perp = (RB87_D2.decay_rate["D2"] + float(rates.self_broadening)) / 2 + float(
        rates.transit
    )
    ku = float(rates.doppler_width)
    energy = np.asarray(RB87_D2.energy)
    rho = np.asarray(RB87_D2.rho_thermal)
    pi = np.asarray(RB87_D2.pi_dipole["D2"])
    total = 0j
    for g in np.asarray(RB87_D2.ground):
        for e in np.asarray(RB87_D2.excited["D2"]):
            z = (delta - (energy[e] - energy[g]) + 1j * gamma_perp) / ku
            total += rho[g] * pi[g, e] ** 2 * 1j * math.sqrt(math.pi) * wofz(z) / ku
    return (
        0.5 * chi_prefactor(float(rates.density), RB87_D2.reduced_dipole["D2"]) * total
    )


def _chi_of(detuning_lab, intensity, temperature, waist):
    rates = collision_rates(RB87_D2, "D2", temperature, waist)
    return susceptibility(intensity, **_kwargs(detuning_lab, rates=rates))


def test_collision_rates():
    expected = (
        1.0089823906389469e20,
        65441121.067832306,
        122283.79364404037,
        93919.10396310066,
        2291381589.7607503,
        0.0,  # trapping, off by default
        0.0,  # transfer_rates, off by default (transfer_field None is no leaf)
    )
    assert [float(r) for r in jax.tree.leaves(RATES)] == pytest.approx(
        expected, rel=1e-12
    )


def _cell_rates(fraction):
    """Rates of the owner cell from alkalichi.rates alone: fraction N_Rb absorbers, N_Rb widths."""
    total = number_density(T_OWNER)
    mass = RB87_D2.mass
    return Rates(
        fraction * total,
        self_broadening_rate("D2", ISOTOPES["Rb87"].lines["D2"], total),
        transit_rate(T_OWNER, mass, WAIST),
        spin_exchange_rate(T_OWNER, mass, total),
        2 * math.pi / RB87_D2.wavelength["D2"] * most_probable_speed(T_OWNER, mass),
    )


def test_collision_rates_default_is_the_pure_cell():
    """The default (eta = 1) gives the rates of the pure cell bit for bit, all from N_Rb."""
    explicit = collision_rates(RB87_D2, "D2", T_OWNER, WAIST, isotope_fraction=1.0)
    for rates in (RATES, explicit):
        assert [float(r) for r in jax.tree.leaves(rates)] == [
            float(r) for r in jax.tree.leaves(_cell_rates(1.0))
        ]


def test_isotope_fraction_scales_only_the_density():
    """The fraction eta scales the absorbers; Gamma_self, R_SE and the Doppler width do not."""
    assert float(NATURAL_RATES.density) == NATURAL_FRACTION * float(RATES.density)
    assert [float(r) for r in jax.tree.leaves(NATURAL_RATES[1:])] == [
        float(r) for r in jax.tree.leaves(RATES[1:])
    ]


@pytest.mark.parametrize("fraction", BAD_ISOTOPE_FRACTIONS)
def test_isotope_fraction_outside_unit_interval_raises(fraction):
    with pytest.raises(ValueError, match="isotope fraction"):
        collision_rates(RB87_D2, "D2", T_OWNER, WAIST, isotope_fraction=fraction)


@pytest.mark.parametrize(
    ("basis", "reference", "offset"),
    [
        (RB87_D2, "F2_F3p", _transition(RB87_D2, 2, 3)),
        (RB87_D2, "D2_centroid", 0.0),
        (
            RB85_D2,
            "Rb85_co",
            0.5 * (_transition(RB85_D2, 3, 2) + _transition(RB85_D2, 3, 3)),
        ),
    ],
)
def test_core_detuning(basis, reference, offset):
    assert core_detuning(basis, -2e9, reference) == pytest.approx(
        2 * math.pi * (-2e9) + offset, rel=1e-10
    )


@pytest.mark.parametrize(
    ("lines", "reference"),
    [(("D2",), "F1_F0p"), (("D1",), "F2_F3p")],
)
def test_core_detuning_rejects_bad_reference(lines, reference):
    basis = build_basis("Rb87", lines, "hyperfine")
    with pytest.raises(ValueError):
        core_detuning(basis, 0.0, reference)


@pytest.mark.parametrize("detuning_lab", [0.0, -1e9, -2e9, -3.5e9, -5e9, 5e9])
def test_weak_field_voigt(detuning_lab):
    """On the default mesh, chi(0) matches the Voigt closed form within the Doppler tolerance."""
    tolerance = doppler_tolerance(RB87_D2.wavelength["D2"])
    delta = core_detuning(RB87_D2, detuning_lab)
    n = default_velocity_points(RB87_D2, "D2", RATES, delta, tolerance)
    mesh = tuple(jnp.asarray(a) for a in doppler_mesh(n))
    chi = linear_susceptibility(**_kwargs(detuning_lab, mesh=mesh))
    assert abs(complex(chi) - _voigt(detuning_lab)) <= tolerance


@pytest.mark.parametrize("detuning_lab", [0.0, -2e9, 5e9])
def test_weak_field_voigt_natural_abundance(detuning_lab):
    """In a natural cell chi(0) is the Voigt closed form with eta N_Rb absorbers and the N_Rb width."""
    tolerance = doppler_tolerance(RB87_D2.wavelength["D2"])
    delta = core_detuning(RB87_D2, detuning_lab)
    n = default_velocity_points(RB87_D2, "D2", NATURAL_RATES, delta, tolerance)
    mesh = tuple(jnp.asarray(a) for a in doppler_mesh(n))
    chi = linear_susceptibility(**_kwargs(detuning_lab, mesh=mesh, rates=NATURAL_RATES))
    closed_form = _voigt(detuning_lab, _cell_rates(NATURAL_FRACTION))
    assert abs(complex(chi) - closed_form) <= tolerance


@pytest.mark.parametrize("intensity", NONLINEAR_INTENSITIES)
@pytest.mark.parametrize("detuning_lab", NONLINEAR_DETUNINGS)
def test_default_mesh_nonlinear(detuning_lab, intensity):
    """On the production basis, the default mesh meets the Doppler tolerance at saturating intensity."""
    tolerance = doppler_tolerance(ZEEMAN_BASIS.wavelength["D2"])
    delta = core_detuning(ZEEMAN_BASIS, detuning_lab)
    n = default_velocity_points(ZEEMAN_BASIS, "D2", ZEEMAN_RATES, delta, tolerance)
    chis = [
        complex(
            susceptibility(
                intensity,
                **_kwargs(
                    detuning_lab,
                    mesh=tuple(jnp.asarray(a) for a in doppler_mesh(points)),
                    sup=ZEEMAN_SUP,
                    basis=ZEEMAN_BASIS,
                    rates=ZEEMAN_RATES,
                ),
            )
        )
        for points in (n, NONLINEAR_REFERENCE_POINTS)
    ]
    assert abs(chis[0] - chis[1]) <= tolerance


def test_chi_prefactor_float32():
    """In float32 the prefactor does not underflow and matches 2 N d^2 / (eps0 hbar) in float64."""
    density = float(RATES.density)
    dipole = RB87_D2.reduced_dipole["D2"]
    single = chi_prefactor(jnp.float32(density), jnp.float32(dipole))
    double = 2 * density * dipole**2 / (VACUUM_PERMITTIVITY * HBAR)
    assert single.dtype == jnp.float32
    assert float(single) == pytest.approx(double, rel=PREFACTOR_RTOL)


@pytest.mark.parametrize(
    ("detuning_lab", "speed"), [(0.0, 0.0), (0.0, 150.0), (-2e9, 0.0), (-2e9, 150.0)]
)
def test_hyperfine_matches_zeeman_weak_field(detuning_lab, speed):
    zeeman = build_superoperators(build_basis("Rb87", ("D2",), "zeeman"))
    delta = core_detuning(RB87_D2, detuning_lab) - K * speed
    hyperfine = coherence_slope(SUP, "D2", delta, RATES)
    zeeman_slope = coherence_slope(zeeman, "D2", delta, RATES)
    np.testing.assert_allclose(complex(hyperfine), complex(zeeman_slope), rtol=1e-12)


BASE_POINT = (OWNER_DETUNING, 1e4, T_OWNER, WAIST)  # Hz, W/m^2, K, m
STEPS = (1e3, 1.0, 1e-3, 1e-7)  # matching units of BASE_POINT


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_jvp_matches_finite_difference(index):
    tangent = tuple(1.0 if i == index else 0.0 for i in range(len(BASE_POINT)))
    _, jvp_value = jax.jvp(_chi_of, BASE_POINT, tangent)
    plus = list(BASE_POINT)
    minus = list(BASE_POINT)
    plus[index] += STEPS[index]
    minus[index] -= STEPS[index]
    finite = (complex(_chi_of(*plus)) - complex(_chi_of(*minus))) / (2 * STEPS[index])
    np.testing.assert_allclose(complex(jvp_value), finite, rtol=1e-6)


def test_mesh_converged_in_regime():
    mesh81 = tuple(jnp.asarray(a) for a in doppler_mesh(81))
    chi41 = susceptibility(6.4e5, **_kwargs(-2e9))
    chi81 = susceptibility(6.4e5, **_kwargs(-2e9, mesh=mesh81))
    assert K * LENGTH / 2 * abs(complex(chi41) - complex(chi81)) < 1e-9


@pytest.mark.parametrize("detuning_lab", sorted(REGRESSION))
def test_regression(detuning_lab):
    chi0, chi_1e4, chi_6p4e5 = REGRESSION[detuning_lab]
    np.testing.assert_allclose(
        complex(linear_susceptibility(**_kwargs(detuning_lab))), chi0, rtol=1e-9
    )
    np.testing.assert_allclose(
        complex(susceptibility(1e4, **_kwargs(detuning_lab))), chi_1e4, rtol=1e-9
    )
    np.testing.assert_allclose(
        complex(susceptibility(6.4e5, **_kwargs(detuning_lab))), chi_6p4e5, rtol=1e-9
    )


def test_sector_matches_full_zeeman():
    full = build_full_superoperators(ZEEMAN_BASIS)
    for intensity in (1e4, 6.4e5):
        restricted = susceptibility(
            intensity, **_kwargs(-2e9, sup=ZEEMAN_SUP, basis=ZEEMAN_BASIS)
        )
        reference = susceptibility(
            intensity, **_kwargs(-2e9, sup=full, basis=ZEEMAN_BASIS)
        )
        np.testing.assert_allclose(complex(restricted), complex(reference), rtol=1e-12)


@pytest.mark.parametrize("detuning_lab", sorted(ZEEMAN_REGRESSION))
def test_zeeman_regression(detuning_lab):
    chi_1e4, chi_6p4e5 = ZEEMAN_REGRESSION[detuning_lab]
    kwargs = _kwargs(detuning_lab, sup=ZEEMAN_SUP, basis=ZEEMAN_BASIS)
    np.testing.assert_allclose(
        complex(linear_susceptibility(**kwargs)),
        REGRESSION[detuning_lab][0],
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        complex(susceptibility(1e4, **kwargs)), chi_1e4, rtol=1e-9
    )
    np.testing.assert_allclose(
        complex(susceptibility(6.4e5, **kwargs)), chi_6p4e5, rtol=1e-9
    )


def _chi_of_trapping(trapping):
    """Susceptibility at TRAPPING_INTENSITY and -2 GHz as a function of R_trap, s^-1."""
    return susceptibility(
        TRAPPING_INTENSITY, **_kwargs(-2e9, rates=RATES._replace(trapping=trapping))
    )


def test_trapping_jvp_matches_finite_difference():
    _, jvp_value = jax.jvp(
        _chi_of_trapping, (jnp.asarray(TRAPPING_POINT),), (jnp.asarray(1.0),)
    )
    finite = (
        complex(_chi_of_trapping(TRAPPING_POINT + TRAPPING_STEP))
        - complex(_chi_of_trapping(TRAPPING_POINT - TRAPPING_STEP))
    ) / (2 * TRAPPING_STEP)
    np.testing.assert_allclose(complex(jvp_value), finite, rtol=1e-6)


def _closure_rate(factor):
    """Fixed-point R_trap,F at TRAPPING_INTENSITY and -2 GHz as a function of f."""
    point = trapping_fixed_point(TRAPPING_INTENSITY, factor=factor, **_kwargs(-2e9))
    return point.rate


def _trapped_emission(factor, point, balance, share):
    """f_F Gamma (p <e_F> + (1 - p) sum_G T[G, F] R_G <a_G> / Gamma) at RATES on RB87_D2, T = q C."""
    gamma = RB87_D2.decay_rate["D2"]
    pumped = np.asarray(point.rate * balance.uptake)
    transfer = (
        gamma / (gamma + float(RATES.transit)) * component_transfer(RB87_D2, "D2")
    )
    return np.asarray(factor) * (
        share * gamma * np.asarray(balance.decay) + (1 - share) * transfer.T @ pumped
    )


def _closure_total(factor):
    """Sum over F of the fixed-point R_trap,F, a scalar for jax.grad."""
    return jnp.sum(_closure_rate(factor))


def test_closure_jvp_in_factor_matches_finite_difference():
    """Forward mode through the Newton iterations gives dR_trap,F/df; reverse mode is refused."""
    _, tangent = jax.jvp(
        _closure_rate, (jnp.asarray(CLOSURE_FACTOR),), (jnp.asarray(1.0),)
    )
    finite = (
        np.asarray(_closure_rate(CLOSURE_FACTOR + CLOSURE_STEP))
        - np.asarray(_closure_rate(CLOSURE_FACTOR - CLOSURE_STEP))
    ) / (2 * CLOSURE_STEP)
    np.testing.assert_allclose(tangent, finite, rtol=CLOSURE_JVP_RTOL)
    with pytest.raises(ValueError, match="Reverse-mode differentiation"):
        jax.grad(_closure_total)(CLOSURE_FACTOR)


@pytest.mark.parametrize("share", (1.0, SHARE))
@pytest.mark.parametrize(("detuning_lab", "intensity", "factor"), CLOSURE_HARD_POINTS)
def test_closure_holds_the_photon_balance(detuning_lab, intensity, factor, share):
    """R_trap,F <a_F> = f Gamma e_F at the returned rates, with the whole emission (p = 1) and with the Rayleigh share; the rates are positive and flagged converged."""
    kwargs = _kwargs(detuning_lab)
    point = trapping_fixed_point(
        intensity, factor=factor, redistributed=share, **kwargs
    )
    trapped = {**kwargs, "rates": RATES._replace(trapping=point.rate)}
    balance = trapping_balance(intensity, **trapped)
    emitted = _trapped_emission(factor, point, balance, share)
    assert bool(point.converged)
    assert np.all(np.asarray(point.rate) > 0)
    np.testing.assert_allclose(
        np.asarray(point.rate * balance.uptake), emitted, rtol=CLOSURE_BALANCE_RTOL
    )


def test_closure_per_f_factor():
    """Factors (f_1, 0): no trapped light on F = 2 (R_2 = 0), and F = 1 balanced at f_1."""
    kwargs = _kwargs(-2e9)
    point = trapping_fixed_point(TRAPPING_INTENSITY, factor=PER_F_FACTORS, **kwargs)
    balance = trapping_balance(
        TRAPPING_INTENSITY, **{**kwargs, "rates": RATES._replace(trapping=point.rate)}
    )
    assert bool(point.converged)
    assert float(point.rate[1]) == 0.0
    assert float(point.rate[0] * balance.uptake[0]) == pytest.approx(
        _trapped_emission(PER_F_FACTORS, point, balance, SHARE)[0],
        rel=CLOSURE_BALANCE_RTOL,
    )


@pytest.mark.parametrize("factors", SPREAD_FACTORS)
def test_closure_balances_every_f(factors):
    """Each F balanced to CLOSURE_BALANCE_RTOL of its own f_F Gamma (p <e_F> + (1 - p) <e_F^trap>), however small its rate."""
    kwargs = _kwargs(-2e9)
    point = trapping_fixed_point(TRAPPING_INTENSITY, factor=factors, **kwargs)
    balance = trapping_balance(
        TRAPPING_INTENSITY, **{**kwargs, "rates": RATES._replace(trapping=point.rate)}
    )
    emitted = _trapped_emission(factors, point, balance, SHARE)
    assert bool(point.converged)
    np.testing.assert_allclose(
        np.asarray(point.rate * balance.uptake), emitted, rtol=CLOSURE_BALANCE_RTOL
    )


def test_closure_settles_per_f():
    """Every F's last step is judged against its own rate; a rate held at 0 counts as settled."""
    rtol = TRAPPING_RTOL["float64"]
    small = _Newton(
        jnp.asarray(UNSETTLED_RATES), jnp.asarray(UNSETTLED_STEPS), jnp.asarray(1)
    )
    held = _Newton(jnp.asarray(HELD_RATES), jnp.zeros(2), jnp.asarray(1))
    assert not bool(_newton_converged(small, rtol=rtol))
    assert bool(_newton_converged(held, rtol=rtol))


def _fake_balance(*, rate, uptake):
    """TrappingBalance with p_F = e_F = 1 and a fixed <a_F> = uptake on two F."""
    ones = jnp.ones_like(rate)
    return TrappingBalance(ones, ones, ones * uptake + 0 * rate)


@pytest.mark.parametrize("uptake", FAKE_UPTAKES)
@pytest.mark.parametrize("share", (1.0, SHARE))
def test_closure_fallback_never_converges(uptake, share):
    """<a_F> = 0 sends the fixed-point fallback to R = inf, which ends the loop; <a_F> < 0 settles at R < 0. Neither is converged. At p = 1 and at the vapour's p."""
    gamma = RB87_D2.decay_rate["D2"]
    point = _newton_solve(
        functools.partial(_fake_balance, uptake=uptake),
        scale=gamma,
        emission=jnp.full(2, FAKE_FACTOR * gamma),
        share=share,
        transfer=jnp.eye(2),
        rtol=TRAPPING_RTOL["float64"],
        size=2,
    )
    assert not bool(point.converged)
    assert int(point.steps) < TRAPPING_MAX_STEPS


@pytest.mark.parametrize("trapping", TRAPPING_RATES)
def test_excited_population_laser_off(trapping):
    """At I = 0 every class holds n_e = R / (Gamma + Gamma_t + R (1 + g_g / g_e)), g_g / g_e = 1/2 on D2."""
    rates = RATES._replace(trapping=trapping)
    population = excited_population(0.0, **_kwargs(-2e9, rates=rates))
    gamma = RB87_D2.decay_rate["D2"]
    expected = ATOMS41 * trapping / (gamma + float(RATES.transit) + 1.5 * trapping)
    assert float(population) == pytest.approx(expected, rel=EXCITED_RTOL)


@pytest.mark.parametrize("trapping", TRAPPING_RATES)
def test_uptake_laser_off(trapping):
    """At I = 0, R on every F: <a_F> = p_th,F (1 - (1 + g_g / g_e) n_e), the one-line bleaching b.

    The trapped light keeps the thermal shares of the ground levels (detailed balance of the
    branching), so p_F = p_th,F (1 - n_e), e_F = p_th,F n_e and the net uptake
    p_F - (g_g / g_e) e_F of TrappingBalance is the bleaching of trapping_profile.py.
    """
    rates = RATES._replace(trapping=trapping)
    balance = trapping_balance(0.0, **_kwargs(-2e9, rates=rates))
    thermal = ground_projectors(RB87_D2).diagonal(axis1=1, axis2=2) @ np.asarray(
        RB87_D2.rho_thermal
    )
    gamma = RB87_D2.decay_rate["D2"]
    excited = trapping / (gamma + float(RATES.transit) + 1.5 * trapping)
    np.testing.assert_allclose(
        np.asarray(balance.uptake) / thermal,
        ATOMS41 * (1 - (1 + D2_STIMULATED_RATIO) * excited),
        rtol=0,
        atol=UPTAKE_ATOL,
    )


@pytest.mark.parametrize("factor", BAD_FACTORS)
def test_trapping_factor_outside_unit_interval_raises(factor):
    with pytest.raises(ValueError, match="no steady state"):
        check_trapping_factor(factor)
