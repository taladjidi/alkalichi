"""Checks of the vapour density, thermal speed and collision rates against Steck and Weller."""

import math

import jax
import pytest
from alkalichi.constants import BOLTZMANN, RB87, SPIN_EXCHANGE_CROSS_SECTION, TORR
from alkalichi.rates import (
    most_probable_speed,
    number_density,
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
TRANSIT_SPEED_REL = 1e-14
TRANSIT_RATE_EXPECTED = 122283.79364404037  # s^-1
TRANSIT_RATE_REL = 1e-12
SPIN_EXCHANGE_REL = 1e-13
SPIN_EXCHANGE_EXPECTED = 93919.10396310066  # s^-1
SPIN_EXCHANGE_VALUE_REL = 1e-12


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
