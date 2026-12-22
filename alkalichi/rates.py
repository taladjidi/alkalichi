"""Vapour density, thermal speed and collision rates of alkali vapours, in jax.numpy."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from alkalichi.constants import (
    BOLTZMANN,
    ENERGY_POOLING_RATE,
    FINE_STRUCTURE_CROSS_SECTION,
    HBAR,
    ISOTOPES,
    LIFETIME_5D,
    MELTING_POINT,
    PENNING_RATE,
    POOLING_RETURN,
    SAGLE_TRANSIT_FACTOR,
    SELF_BROADENING_PREFACTOR,
    SPEED_OF_LIGHT,
    SPIN_EXCHANGE_CROSS_SECTION,
    TORR,
    TRANSFER_ISOTOPE,
    TRANSFER_LINE,
    TRANSFER_REFERENCE_TEMPERATURE,
    TRANSFER_TEMPERATURE_RANGE,
    VAPOUR_A_TORR,
    VAPOUR_LIQUID_A,
    VAPOUR_LIQUID_B,
    VAPOUR_SOLID_A,
    VAPOUR_SOLID_B,
    IsotopeData,
    LineData,
)

POOLED_EXCITATIONS = 2  # 5P3/2 atoms that one pooling event consumes
IONISED_EXCITATIONS = 3  # 5P3/2 atoms lost when the pooled 5D atom is Penning-ionised: the pair and the third atom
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


@jax.jit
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
        density: Density of the perturbers, m^-3: every Rb atom (every isotope) in
            either level of the line. A ground partner perturbs the upper level and
            an excited one the lower level, at equal rates per partner by exchange
            symmetry (docs/research/checks/excitation_transfer/coh_symmetry.py), so
            in a basis holding only the line's two manifolds this is N_Rb at any
            excitation.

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


class ExcitationLoss(NamedTuple):
    """Collisional loss of trapped 5P3/2 excitation (excitation_loss, excitation_loss_rate).

    Attributes:
        fine_structure: Rate of 5P3/2 -> 5P1/2 per excited atom in a ground-state vapour, s^-1.
        pooling: k N: the pooling events per excited atom if every atom were excited, s^-1.
        penning: k_P N tau_5D: the Penning rate of a 5D atom over its radiative decay rate,
            if every atom were excited.
        returned: Share of the radiative decays of a 5D atom that return a 5P3/2 atom.
    """

    fine_structure: float
    pooling: float
    penning: float
    returned: float


def excitation_loss(temperature, isotope: IsotopeData, density) -> ExcitationLoss:
    """The ExcitationLoss of a Rb vapour: fine-structure mixing, energy pooling, Penning ionisation.

    A field set to 0 with _replace switches its channel off (pooling = 0 also switches the
    Penning ionisation off).

    Args:
        temperature: Vapour temperature, K.
        isotope: Isotope data of the excited atoms (fine_structure_rates).
        density: Number density N_Rb of all Rb atoms, m^-3.

    Returns:
        The ExcitationLoss: fine_structure the down rate of fine_structure_rates, pooling
        N ENERGY_POOLING_RATE, penning N PENNING_RATE LIFETIME_5D, returned POOLING_RETURN.
    """
    down, _ = fine_structure_rates(temperature, isotope, density)
    return ExcitationLoss(
        fine_structure=float(down),
        pooling=float(density) * ENERGY_POOLING_RATE,
        penning=float(density) * PENNING_RATE * LIFETIME_5D,
        returned=POOLING_RETURN,
    )


def excitation_loss_rate(loss: ExcitationLoss, excited):
    """Loss rate lambda(n) of the 5P3/2 excitation per excited atom at the excited fraction n, s^-1.

    lambda = k_fs (1 - n) + k N n ((1 - i) (2 - rho) + 3 i), i = x / (1 + x), x = k_P N tau n.
    Fine-structure collisions with the ground-state partners (1 - n) move the atom to 5P1/2,
    counted as lost. A pooling event (k N n per excited atom) consumes two excitations; its 5D
    atom is Penning-ionised by a third excited atom with the probability i (three excitations
    lost) or decays and returns the share rho = loss.returned to 5P3/2. The partners are taken
    at the excited fraction n of the modelled atoms.

    Args:
        loss: The ExcitationLoss.
        excited: Excited fraction n of the atoms, array or scalar.

    Returns:
        lambda(n), s^-1, the shape of excited.
    """
    ratio = loss.penning * excited
    ionised = ratio / (1 + ratio)
    consumed = (1 - ionised) * (POOLED_EXCITATIONS - loss.returned) + (
        IONISED_EXCITATIONS * ionised
    )
    return loss.fine_structure * (1 - excited) + loss.pooling * excited * consumed


def transfer_rates(isotope: str, line: str, temperature, density):
    """Rates of the resonant collisions of the atoms of one line with partners of their isotope, s^-1.

    The collision kernel (liouvillian.load_transfer_kernel) is K(T) = c_0 + x c_1 + x^2 c_2,
    x = ln(T / TRANSFER_REFERENCE_TEMPERATURE), in units of N gamma lambdabar^3 (gamma the
    line's decay rate, lambdabar its reduced wavelength, N the partner density); the rates
    weight c_j: N gamma lambdabar^3 x^j. Only TRANSFER_ISOTOPE on TRANSFER_LINE has a kernel:
    any other isotope or line gets 0 (the term is then off). The partners are atoms of the
    same isotope: a pure cell.

    Args:
        isotope: Isotope name, e.g. "Rb87".
        line: "D1" or "D2".
        temperature: Cell temperature, K; a concrete value in TRANSFER_TEMPERATURE_RANGE.
        density: Number density N of the partners, m^-3.

    Returns:
        The rates of c_0, c_1, c_2, s^-1, shape (3,).

    Raises:
        ValueError: If the temperature is outside TRANSFER_TEMPERATURE_RANGE (the kernel's fit).
    """
    low, high = TRANSFER_TEMPERATURE_RANGE
    if not low <= float(temperature) <= high:
        raise ValueError(
            f"the transfer kernel is fitted over {low}-{high} K, got T = {temperature} K"
        )
    data = ISOTOPES[isotope].lines[line]
    reduced_wavelength = SPEED_OF_LIGHT / data.frequency / (2.0 * jnp.pi)
    on = isotope == TRANSFER_ISOTOPE and line == TRANSFER_LINE
    scale = data.decay_rate * reduced_wavelength**3 * density * float(on)
    x = jnp.log(temperature / TRANSFER_REFERENCE_TEMPERATURE)
    return scale * jnp.stack([jnp.ones_like(x), x, x**2])
