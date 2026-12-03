"""Vapour density, thermal speed and collision rates of alkali vapours, in jax.numpy."""

import jax.numpy as jnp

from alkalichi.constants import (
    BOLTZMANN,
    MELTING_POINT,
    SAGLE_TRANSIT_FACTOR,
    SELF_BROADENING_PREFACTOR,
    SPEED_OF_LIGHT,
    SPIN_EXCHANGE_CROSS_SECTION,
    TORR,
    VAPOUR_A_TORR,
    VAPOUR_LIQUID_A,
    VAPOUR_LIQUID_B,
    VAPOUR_SOLID_A,
    VAPOUR_SOLID_B,
    LineData,
)

LOG10_BASE = 10.0  # dimensionless; base of the Steck 2.3.4 eq. 1 power law
EXCHANGE_SPEED_NUMERATOR = (
    16.0  # dimensionless; 2 * 8 from sqrt(8 k T / (pi mu)) with mu = m / 2
)


def vapour_pressure(temperature):
    """Saturated vapour pressure of Rb from the Steck 2.3.4 eq. 1 fit (solid below the melting point).

    Args:
        temperature: Vapour temperature, K.

    Returns:
        Pressure, Pa.
    """
    solid = temperature < MELTING_POINT
    coeff_a = jnp.where(solid, VAPOUR_SOLID_A, VAPOUR_LIQUID_A)
    coeff_b = jnp.where(solid, VAPOUR_SOLID_B, VAPOUR_LIQUID_B)
    return LOG10_BASE ** (VAPOUR_A_TORR + coeff_a - coeff_b / temperature) * TORR


def number_density(temperature):
    """Vapour number density of Rb, ideal gas at the Steck 2.3.4 eq. 1 vapour pressure.

    Args:
        temperature: Vapour temperature, K.

    Returns:
        Number density, m^-3.
    """
    return vapour_pressure(temperature) / (BOLTZMANN * temperature)


def most_probable_speed(temperature, mass):
    """Most probable speed sqrt(2 k_B T / m).

    Args:
        temperature: Temperature, K.
        mass: Atomic mass, kg.

    Returns:
        Speed, m/s.
    """
    return jnp.sqrt(2.0 * BOLTZMANN * temperature / mass)


def self_broadening_rate(line_name: str, line: LineData, density):
    """Self-broadening FWHM rate Gamma_self of a D line.

    Args:
        line_name: "D1" or "D2", selects the Weller 2011 prefactor.
        line: Line data of the transition.
        density: Number density N_Rb of all Rb atoms (every isotope perturbs), m^-3.

    Returns:
        Gamma_self, rad/s (FWHM).
    """
    reduced_wavelength = SPEED_OF_LIGHT / line.frequency / (2.0 * jnp.pi)
    return (
        2.0
        * jnp.pi
        * SELF_BROADENING_PREFACTOR[line_name]
        * line.decay_rate
        * reduced_wavelength**3
        * density
    )


def transit_rate(temperature, mass, waist):
    """Transit rate of atoms crossing a Gaussian beam of waist w, 1/e^2 intensity radius (Sagle 1996).

    Args:
        temperature: Vapour temperature, K.
        mass: Atomic mass, kg.
        waist: Beam waist, m.

    Returns:
        Transit rate, s^-1.
    """
    return SAGLE_TRANSIT_FACTOR * most_probable_speed(temperature, mass) / waist


def spin_exchange_rate(temperature, mass, density):
    """Spin-exchange rate R_SE = N sigma v_rel with v_rel = sqrt(16 k_B T / (pi m)).

    Args:
        temperature: Vapour temperature, K.
        mass: Atomic mass, kg.
        density: Number density N_Rb of all Rb atoms (every isotope perturbs), m^-3.

    Returns:
        Spin-exchange rate, s^-1.
    """
    mean_relative_speed = jnp.sqrt(
        EXCHANGE_SPEED_NUMERATOR * BOLTZMANN * temperature / (jnp.pi * mass)
    )
    return density * SPIN_EXCHANGE_CROSS_SECTION * mean_relative_speed
