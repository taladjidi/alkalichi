"""Vapour density, thermal speed and collision rates of alkali vapours, in jax.numpy."""

import jax.numpy as jnp

from alkalichi.constants import (
    BOLTZMANN,
    FINE_STRUCTURE_CROSS_SECTION,
    HBAR,
    MELTING_POINT,
    SAGLE_TRANSIT_FACTOR,
    SELF_BROADENING_PREFACTOR,
    SPEED_OF_LIGHT,
    SPIN_EXCHANGE_CROSS_SECTION,
    TORR,
    TRANSFER_ISOTOPE,
    TRANSFER_LINE,
    TRANSFER_MODEL,
    VAPOUR_A_TORR,
    VAPOUR_LIQUID_A,
    VAPOUR_LIQUID_B,
    VAPOUR_SOLID_A,
    VAPOUR_SOLID_B,
    IsotopeData,
    LineData,
    TransferModel,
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


def redistributed_share(decay_rate, self_broadening):
    """Share p = Gamma_self / (Gamma + Gamma_self) of the laser-excited emission that trapping takes.

    Self-broadening collisions redistribute that share onto the line; the rest is Rayleigh light
    at the laser frequency, not trapped (docs/explanation/radiation-trapping.md, The source).

    Args:
        decay_rate: Natural decay rate Gamma of the line, s^-1.
        self_broadening: Self-broadening rate Gamma_self, rad/s (FWHM).

    Returns:
        p, between 0 and 1.
    """
    return self_broadening / (decay_rate + self_broadening)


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


def spin_exchange_rate(
    temperature, mass, density, cross_section=SPIN_EXCHANGE_CROSS_SECTION
):
    """Spin-exchange rate R_SE = N sigma v_rel with v_rel = sqrt(16 k_B T / (pi m)).

    Args:
        temperature: Vapour temperature, K.
        mass: Atomic mass, kg.
        density: Number density N_Rb of all Rb atoms (every isotope perturbs), m^-3.
        cross_section: sigma, m^2; SPIN_EXCHANGE_CROSS_SECTION by default.

    Returns:
        Spin-exchange rate, s^-1.
    """
    return density * cross_section * mean_relative_speed(temperature, mass)


def mean_relative_speed(temperature, mass):
    """Mean relative speed of two atoms of mass m, v_rel = sqrt(16 k_B T / (pi m)), m/s.

    Args:
        temperature: Vapour temperature, K.
        mass: Atomic mass, kg.

    Returns:
        v_rel, m/s.
    """
    return jnp.sqrt(
        EXCHANGE_SPEED_NUMERATOR * BOLTZMANN * temperature / (jnp.pi * mass)
    )


def fine_structure_rates(temperature, isotope: IsotopeData, density):
    """Collisional transfer rates between 5P3/2 and 5P1/2 per excited atom, (down, up).

    down = N Q v_rel, Q = FINE_STRUCTURE_CROSS_SECTION (5P3/2 -> 5P1/2), with the
    spin-exchange relative speed v_rel = sqrt(16 k_B T / (pi m)) (Rae & Krause 1965 p. 1581).
    up = down (g_D2 / g_D1) exp(-h (nu_D2 - nu_D1) / (k_B T)) by detailed balance, with the
    excited degeneracies g = 2 J' + 1 (the nuclear factor 2 I + 1 cancels).

    Args:
        temperature: Vapour temperature, K.
        isotope: Isotope data; its D1 and D2 centroids give the fine-structure splitting,
            its mass the relative speed.
        density: Number density N_Rb of all Rb atoms (every isotope is a collision partner), m^-3.

    Returns:
        (down, up): 5P3/2 -> 5P1/2 and 5P1/2 -> 5P3/2 rates, s^-1.
    """
    down = (
        density
        * FINE_STRUCTURE_CROSS_SECTION
        * mean_relative_speed(temperature, isotope.mass)
    )
    upper, lower = isotope.lines["D2"], isotope.lines["D1"]
    splitting = 2 * jnp.pi * HBAR * (upper.frequency - lower.frequency)  # J
    degeneracy = (2 * upper.excited_j + 1) / (2 * lower.excited_j + 1)
    up = down * float(degeneracy) * jnp.exp(-splitting / (BOLTZMANN * temperature))
    return down, up


def transfer_rates(
    isotope: str, line: str, self_broadening, model: TransferModel = TRANSFER_MODEL
):
    """Rates of the resonant collisions of an excited atom with a ground atom of its isotope.

    g_0 (excitation transfer), g_k (excited multipoles k = 1, 2, 3 relaxed with the excitation
    kept) and g_d (ground electron randomised without a swap) are the ratios of model times
    Gamma_self, used as rates in s^-1 like Gamma_self itself (constants.TransferModel). Only
    TRANSFER_ISOTOPE on TRANSFER_LINE has constants: any other isotope or line gets 0 for all
    three (the term is then off). The partners are atoms of the same isotope: a pure cell.

    Args:
        isotope: Isotope name, e.g. "Rb87".
        line: "D1" or "D2".
        self_broadening: Gamma_self of the line, rad/s.
        model: Constants; TRANSFER_MODEL (defect model) by default.

    Returns:
        (g_0, g_k, g_d), s^-1; g_k of shape (3,).
    """
    if isotope == TRANSFER_ISOTOPE and line == TRANSFER_LINE:
        scale = self_broadening
    else:
        scale = 0.0 * self_broadening
    return (
        model.transfer * scale,
        jnp.asarray(model.elastic) * scale,
        model.ground_depolarisation * scale,
    )
