"""Checks of the vapour density, thermal speed and collision rates against Steck and Weller."""

import math

import jax
import pytest
from alkalichi.constants import (
    BOLTZMANN,
    FINE_STRUCTURE_CROSS_SECTION,
    HBAR,
    RB87,
    SPIN_EXCHANGE_CROSS_SECTION,
    TORR,
)
from alkalichi.rates import (
    excitation_loss,
    excitation_loss_rate,
    fine_structure_rates,
    most_probable_speed,
    number_density,
    redistributed_share,
    self_broadening_rate,
    spin_exchange_rate,
    transit_rate,
    vapour_pressure,
)
from conftest import OWNER_TEMPERATURE as T_OWNER, OWNER_WAIST as WAIST

T_ROOM = 298.15  # K
VAPOUR_PRESSURE_TORR_EXPECTED = 3.92e-7  # torr; Steck Table 2
VAPOUR_PRESSURE_REL = 0.051  # relative tolerance, 3.92(20)e-7
DENSITY_150C_EXPECTED = 1.0089823906389469e20  # m^-3
DENSITY_REL = 1e-12
FD_STEP = 1e-3  # K
FD_REL = 1e-7
SELF_BROADENING_REL = 6e-3  # relative tolerance on Weller Table I
HZ_CM3_PER_M3_PER_RAD = 1e6  # Hz cm^3 per (rad/s per m^-3) after dividing by 2 pi
REDISTRIBUTED_SHARE_150C = 0.6319  # Gamma_self / (Gamma + Gamma_self), D2, 150 C: 6.5441e7 / (3.8118e7 + 6.5441e7) s^-1 (Steck Gamma; Gamma_self from collision_rates, 2026-12-15)
REDISTRIBUTED_SHARE_REL = 1e-3  # relative; the four digits of REDISTRIBUTED_SHARE_150C
TRANSIT_SPEED_REL = 1e-14
TRANSIT_RATE_EXPECTED = 122283.79364404037  # s^-1
TRANSIT_RATE_REL = 1e-12
SPIN_EXCHANGE_REL = 1e-13
SPIN_EXCHANGE_EXPECTED = 93919.10396310066  # s^-1
SPIN_EXCHANGE_VALUE_REL = 1e-12
FINE_STRUCTURE_DOWN_EXPECTED = 32986.2  # s^-1; N Q v_rel at 150 C by hand: 1.00898e20 m^-3 x 72e-20 m^2 x 454.06 m/s
FINE_STRUCTURE_DOWN_REL = 1e-5  # the hand value's 6 digits
FINE_STRUCTURE_RATIO_EXPECTED = (
    0.89161  # up / down = 2 exp(-237.598 cm^-1 / 294.10 cm^-1) at 150 C, by hand
)
FINE_STRUCTURE_RATIO_REL = 1e-4  # the hand value's 5 digits
FINE_STRUCTURE_REL = 1e-12  # rates vs their closed forms in the same constants
EXCITATION_LOSS_EXPECTED = (
    32986.2,
    151347.4,
    0.842248,
    0.5985,
)  # ExcitationLoss at 150 C by hand: FINE_STRUCTURE_DOWN_EXPECTED (s^-1); 1.5e-15 m^3/s x 1.00898239e20 m^-3 (s^-1); 3.5e-14 m^3/s x 1.00898239e20 m^-3 x 238.5e-9 s; POOLING_RETURN
EXCITATION_LOSS_REL = 1e-5  # the hand values' 6 digits
EXCITED_ON_AXIS = 0.4468  # excited fraction on the axis of the trapped working point (docs/research/checks/excitation_budget/closure_loss.out, "no loss")
LOSS_RATE_ON_AXIS = 142575.5  # s^-1; lambda(EXCITED_ON_AXIS) by hand: i = 0.376316 / 1.376316 = 0.273423, 32986.22 x 0.5532 + 151347.36 x 0.4468 x (0.726577 x 1.4015 + 3 x 0.273423)
PENNING_SATURATED = 1e12  # k_P N tau of the limit where every pooled 5D atom is ionised
RAE_KRAUSE_RATIOS = {  # T (K): measured Q(1/2 -> 3/2) / Q(3/2 -> 1/2) and its error; Rae & Krause, Can. J. Phys. 43, 1574 (1965), Table III p. 1586
    273.15 + 87.0: (0.78, 0.06),
    273.15 + 107.0: (0.83, 0.12),
}


def test_vapour_pressure_at_25c():
    pressure_torr = float(vapour_pressure(T_ROOM)) / TORR
    assert pressure_torr == pytest.approx(
        VAPOUR_PRESSURE_TORR_EXPECTED, rel=VAPOUR_PRESSURE_REL
    )


def test_density_at_150c():
    assert float(number_density(T_OWNER)) == pytest.approx(
        DENSITY_150C_EXPECTED, rel=DENSITY_REL
    )


def test_density_gradient_matches_finite_difference():
    analytic = float(jax.grad(number_density)(T_OWNER))
    numeric = (
        float(number_density(T_OWNER + FD_STEP))
        - float(number_density(T_OWNER - FD_STEP))
    ) / (2.0 * FD_STEP)
    assert analytic == pytest.approx(numeric, rel=FD_REL)


@pytest.mark.parametrize(("line_name", "expected"), [("D1", 0.73e-7), ("D2", 1.03e-7)])
def test_self_broadening_coefficient(line_name, expected):
    rate = float(self_broadening_rate(line_name, RB87.lines[line_name], 1.0))
    coefficient = rate / (2.0 * math.pi) * HZ_CM3_PER_M3_PER_RAD
    assert coefficient == pytest.approx(expected, rel=SELF_BROADENING_REL)


def test_redistributed_share():
    """Share p = Gamma_self / (Gamma + Gamma_self): 0 without self-broadening, 1/2 at Gamma_self = Gamma, 0.632 on D2 at 150 C."""
    line = RB87.lines["D2"]
    gamma = line.decay_rate
    self_broadening = self_broadening_rate("D2", line, number_density(T_OWNER))
    assert float(redistributed_share(gamma, 0.0)) == 0.0
    assert float(redistributed_share(gamma, gamma)) == 0.5
    assert float(redistributed_share(gamma, self_broadening)) == pytest.approx(
        REDISTRIBUTED_SHARE_150C, rel=REDISTRIBUTED_SHARE_REL
    )


def test_transit_rate():
    mass = RB87.mass
    speed = float(most_probable_speed(T_OWNER, mass))
    assert speed == pytest.approx(
        math.sqrt(2.0 * BOLTZMANN * T_OWNER / mass), rel=TRANSIT_SPEED_REL
    )
    rate = float(transit_rate(T_OWNER, mass, WAIST))
    assert rate == pytest.approx(TRANSIT_RATE_EXPECTED, rel=TRANSIT_RATE_REL)


def test_spin_exchange_rate():
    mass = RB87.mass
    density = number_density(T_OWNER)
    rate = float(spin_exchange_rate(T_OWNER, mass, density))
    closed_form = (
        float(density)
        * SPIN_EXCHANGE_CROSS_SECTION
        * math.sqrt(2.0)
        * math.sqrt(8.0 * BOLTZMANN * T_OWNER / (math.pi * mass))
    )
    assert rate == pytest.approx(closed_form, rel=SPIN_EXCHANGE_REL)
    assert rate == pytest.approx(SPIN_EXCHANGE_EXPECTED, rel=SPIN_EXCHANGE_VALUE_REL)


def test_fine_structure_rates():
    """Rates at 150 C: down = N Q v_rel, up / down = (g_3/2 / g_1/2) exp(-h nu_fs / (k_B T))."""
    density = number_density(T_OWNER)
    down, up = (float(rate) for rate in fine_structure_rates(T_OWNER, RB87, density))
    speed = math.sqrt(16.0 * BOLTZMANN * T_OWNER / (math.pi * RB87.mass))
    assert down == pytest.approx(
        float(density) * FINE_STRUCTURE_CROSS_SECTION * speed, rel=FINE_STRUCTURE_REL
    )
    splitting = (
        2 * math.pi * HBAR * (RB87.lines["D2"].frequency - RB87.lines["D1"].frequency)
    )
    assert up / down == pytest.approx(
        4 / 2 * math.exp(-splitting / (BOLTZMANN * T_OWNER)), rel=FINE_STRUCTURE_REL
    )
    assert down == pytest.approx(
        FINE_STRUCTURE_DOWN_EXPECTED, rel=FINE_STRUCTURE_DOWN_REL
    )
    assert up / down == pytest.approx(
        FINE_STRUCTURE_RATIO_EXPECTED, rel=FINE_STRUCTURE_RATIO_REL
    )


@pytest.mark.parametrize(("temperature", "measured"), RAE_KRAUSE_RATIOS.items())
def test_fine_structure_detailed_balance_matches_rae_krause(temperature, measured):
    """The detailed-balance up / down lies within the measured Q1 / Q2 of Rae & Krause."""
    down, up = fine_structure_rates(temperature, RB87, number_density(temperature))
    ratio, error = measured
    assert float(up / down) == pytest.approx(ratio, abs=error)


def test_excitation_loss_rate_limits():
    """lambda(n) at 150 C: the hand values, and its closed-form limits."""
    loss = excitation_loss(T_OWNER, RB87, number_density(T_OWNER))
    assert tuple(loss) == pytest.approx(
        EXCITATION_LOSS_EXPECTED, rel=EXCITATION_LOSS_REL
    )
    n = EXCITED_ON_AXIS
    assert excitation_loss_rate(loss, n) == pytest.approx(
        LOSS_RATE_ON_AXIS, rel=EXCITATION_LOSS_REL
    )
    mixing = loss.fine_structure * (1 - n)
    limits = (
        (loss, 0.0, loss.fine_structure),  # ground-state vapour: fine structure alone
        (loss._replace(pooling=0.0), n, mixing),  # no pooling, hence no Penning
        (  # every 5D atom returns: one excitation lost per event
            loss._replace(penning=0.0, returned=1.0),
            n,
            mixing + loss.pooling * n,
        ),
        (  # every 5D atom ionised: three excitations lost per event
            loss._replace(penning=PENNING_SATURATED),
            n,
            mixing + 3 * loss.pooling * n,
        ),
    )
    for case, excited, want in limits:
        assert excitation_loss_rate(case, excited) == pytest.approx(
            want, rel=EXCITATION_LOSS_REL
        )


def test_spin_exchange_rate_scales_with_the_cross_section():
    density = number_density(T_OWNER)
    default = float(spin_exchange_rate(T_OWNER, RB87.mass, density))
    doubled = float(
        spin_exchange_rate(
            T_OWNER, RB87.mass, density, cross_section=2 * SPIN_EXCHANGE_CROSS_SECTION
        )
    )
    assert doubled == pytest.approx(2 * default, rel=1e-15)
