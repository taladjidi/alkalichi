"""Doppler-averaged susceptibility chi(I) and exact linear chi(0) of one D line, in jax.numpy."""

import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from alkalichi.basis import Basis
from alkalichi.constants import (
    DEFAULT_DETUNING_REFERENCE,
    DETUNING_REFERENCES,
    HBAR,
    ISOTOPES,
    SPEED_OF_LIGHT,
    VACUUM_PERMITTIVITY,
)
from alkalichi.doppler import velocity_points
from alkalichi.liouvillian import SuperOperators
from alkalichi.rates import (
    most_probable_speed,
    number_density,
    self_broadening_rate,
    spin_exchange_rate,
    transit_rate,
)
from alkalichi.steady import assemble_liouvillian, steady_state

TAYLOR_CUBIC = 6.0  # 3!; coherence = a1 Omega + a3 Omega^3 + ..., a3 = c'''(0) / 3!


class Rates(NamedTuple):
    """Collision and Doppler rates of one vapour cell.

    Attributes:
        density: Number density N, m^-3.
        self_broadening: Self-broadening rate Gamma_self, rad/s.
        transit: Rate Gamma_t at which atoms cross the beam, s^-1; 0 switches transit off.
        ground_relaxation: Spin-exchange rate R_SE, s^-1; 0 switches spin exchange off.
        doppler_width: Doppler width k u, rad/s.
    """

    density: Array
    self_broadening: Array
    transit: Array
    ground_relaxation: Array
    doppler_width: Array


def collision_rates(basis: Basis, line: str, temperature, waist) -> Rates:
    """Density and all collision and Doppler rates at temperature T and beam waist w.

    Args:
        basis: Level basis of the isotope.
        line: "D1" or "D2".
        temperature: Cell temperature, K.
        waist: Beam waist (1/e^2 intensity radius), m.

    Returns:
        The Rates of the cell.
    """
    density = number_density(temperature)
    mass = basis.mass
    return Rates(
        density,
        self_broadening_rate(line, ISOTOPES[basis.isotope].lines[line], density),
        transit_rate(temperature, mass, waist),
        spin_exchange_rate(temperature, mass, density),
        2 * math.pi / basis.wavelength[line] * most_probable_speed(temperature, mass),
    )


def core_detuning(
    basis: Basis, detuning_lab, reference: str = DEFAULT_DETUNING_REFERENCE
):
    """Core detuning Delta in rad/s from a lab detuning in Hz measured from a named reference.

    The laser frequency is ref.frequency + detuning_lab, and Delta = omega_L - omega_0, where omega_0
    is the centroid of the reference line of the basis isotope.

    Args:
        basis: Level basis; the reference line must be one of its lines.
        detuning_lab: Lab detuning, Hz.
        reference: Key of DETUNING_REFERENCES.

    Returns:
        Core detuning, rad/s.

    Raises:
        ValueError: If the reference is unknown, or its line is not in the basis.
    """
    if reference not in DETUNING_REFERENCES:
        raise ValueError(
            f"unknown detuning reference {reference!r}; known: {sorted(DETUNING_REFERENCES)}"
        )
    else:
        ref = DETUNING_REFERENCES[reference]
    if ref.line not in basis.lines:
        raise ValueError(
            f"reference {reference!r} sits on {ref.line}, which is not in basis lines {basis.lines}"
        )
    else:
        pass
    centroid = ISOTOPES[basis.isotope].lines[ref.line].frequency
    return 2 * math.pi * (detuning_lab + (ref.frequency - centroid))


def chi_prefactor(density, reduced_dipole):
    """Prefactor 2 N d^2 / (eps0 hbar) of chi, rad/s: chi is it times a coherence per Rabi frequency.

    Computed as 2 N (d / sqrt(eps0 hbar))^2: d^2 = 1.3e-57 C^2 m^2 underflows float32, the
    rescaled d / sqrt(eps0 hbar) = 1.2e-6 does not.

    Args:
        density: Number density N, m^-3.
        reduced_dipole: Reduced dipole d = <J||er||J'>, C m.

    Returns:
        Prefactor, rad/s.
    """
    return 2 * density * (reduced_dipole / math.sqrt(VACUUM_PERMITTIVITY * HBAR)) ** 2


def rabi_frequency(intensity, reduced_dipole):
    """Rabi frequency Omega = d sqrt(2 I / (c eps0)) / hbar, rad/s.

    Args:
        intensity: Intensity I, W/m^2.
        reduced_dipole: Reduced dipole d = <J||er||J'>, C m.

    Returns:
        Rabi frequency, rad/s.
    """
    return (
        reduced_dipole
        * jnp.sqrt(2 * intensity / (SPEED_OF_LIGHT * VACUUM_PERMITTIVITY))
        / HBAR
    )


def coherence(
    rabi,
    *,
    sup: SuperOperators,
    line: str,
    detuning,
    rates: Rates,
    solver: str | None = None,
):
    """Readout of the steady-state coherence of one velocity class at Rabi frequency Omega.

    Args:
        rabi: Rabi frequency Omega, rad/s.
        sup: Superoperators of the basis.
        line: "D1" or "D2".
        detuning: Class detuning Delta, rad/s.
        rates: Collision and Doppler rates.
        solver: steady_state solver; see steady_state.

    Returns:
        Complex readout sum_ge mu_ge rho_eg of the steady state.
    """
    x = steady_state(
        assemble_liouvillian(
            sup,
            line,
            detuning,
            rabi,
            rates.self_broadening,
            rates.transit,
            rates.ground_relaxation,
        ),
        rates.transit * sup.thermal,
        sup.trace_row,
        solver,
    )
    return x @ sup.readout[line]


def coherence_slope(
    sup: SuperOperators, line: str, detuning, rates: Rates, solver: str | None = None
):
    """Exact d(readout)/dOmega at Omega = 0, by forward-mode autodiff.

    Args:
        sup: Superoperators of the basis.
        line: "D1" or "D2".
        detuning: Class detuning Delta, rad/s.
        rates: Collision and Doppler rates.
        solver: steady_state solver; see steady_state.

    Returns:
        Linear-response coherence per unit Rabi frequency.
    """
    coh = functools.partial(
        coherence, sup=sup, line=line, detuning=detuning, rates=rates, solver=solver
    )
    return jax.jvp(coh, (jnp.zeros(()),), (jnp.ones(()),))[1]


def _velocity_coherence(
    rabi,
    velocity,
    *,
    sup: SuperOperators,
    line: str,
    delta,
    rates: Rates,
    solver: str | None,
):
    """Coherence of the velocity class u * velocity, which sees the detuning delta - k u x."""
    return coherence(
        rabi,
        sup=sup,
        line=line,
        detuning=delta - rates.doppler_width * velocity,
        rates=rates,
        solver=solver,
    )


def _velocity_slope(
    velocity, *, sup: SuperOperators, line: str, delta, rates: Rates, solver: str | None
):
    """Linear-response coherence of the velocity class u * velocity."""
    return coherence_slope(
        sup, line, delta - rates.doppler_width * velocity, rates, solver
    )


def susceptibility(
    intensity,
    *,
    basis: Basis,
    sup: SuperOperators,
    line: str,
    delta,
    rates: Rates,
    mesh,
    solver: str | None = None,
):
    """Doppler-averaged chi(I) of one line.

    Requires I > 0, since I = 0 gives 0/0; use linear_susceptibility for I = 0. There is no check,
    because the function is traced.

    Args:
        intensity: Intensity I, W/m^2 (must be positive).
        basis: Level basis of the isotope.
        sup: Superoperators of the basis.
        line: "D1" or "D2".
        delta: Core detuning of the laser at rest, rad/s.
        rates: Collision and Doppler rates.
        mesh: Doppler nodes and weights (x, w) from doppler_mesh.
        solver: steady_state solver; see steady_state.

    Returns:
        Complex susceptibility chi.
    """
    x, w = mesh
    rabi = rabi_frequency(intensity, basis.reduced_dipole[line])
    per_class = jax.vmap(
        functools.partial(
            _velocity_coherence,
            rabi,
            sup=sup,
            line=line,
            delta=delta,
            rates=rates,
            solver=solver,
        )
    )(x)
    return chi_prefactor(rates.density, basis.reduced_dipole[line]) * jnp.sum(
        w * per_class / rabi
    )


def linear_susceptibility(
    *,
    basis: Basis,
    sup: SuperOperators,
    line: str,
    delta,
    rates: Rates,
    mesh,
    solver: str | None = None,
):
    """Doppler-averaged linear chi(0), using the exact slope of each velocity class.

    Args:
        basis: Level basis of the isotope.
        sup: Superoperators of the basis.
        line: "D1" or "D2".
        delta: Core detuning of the laser at rest, rad/s.
        rates: Collision and Doppler rates.
        mesh: Doppler nodes and weights (x, w) from doppler_mesh.
        solver: steady_state solver; see steady_state.

    Returns:
        Complex linear susceptibility chi(0).
    """
    x, w = mesh
    per_class = jax.vmap(
        functools.partial(
            _velocity_slope,
            sup=sup,
            line=line,
            delta=delta,
            rates=rates,
            solver=solver,
        )
    )(x)
    return chi_prefactor(rates.density, basis.reduced_dipole[line]) * jnp.sum(
        w * per_class
    )


def default_velocity_points(
    basis: Basis, line: str, rates: Rates, delta, tolerance: float
) -> int:
    """Smallest Doppler mesh whose weak-field chi(0) quadrature error is at most tolerance.

    Each ground-excited pair (g, e) of the line is a Lorentzian of half width
    gamma_perp = (Gamma + Gamma_self) / 2 + Gamma_t centred at delta - (E_e - E_g), with
    weight chi_prefactor / 2 * rho_g * pi_ge^2, as in the weak-field Voigt limit.

    Args:
        basis: Level basis of the isotope.
        line: "D1" or "D2".
        rates: Collision and Doppler rates.
        delta: Core detuning of the laser at rest, rad/s.
        tolerance: Largest accepted |delta chi|.

    Returns:
        Odd number of Doppler nodes, from velocity_points.
    """
    energy = np.asarray(basis.energy)
    ground = np.asarray(basis.ground)
    excited = np.asarray(basis.excited[line])
    centres = float(delta) - (energy[excited][None, :] - energy[ground][:, None])
    strengths = (
        np.asarray(basis.rho_thermal)[ground][:, None]
        * np.asarray(basis.pi_dipole[line])[np.ix_(ground, excited)] ** 2
    )
    prefactor = float(chi_prefactor(float(rates.density), basis.reduced_dipole[line]))
    gamma_perp = (basis.decay_rate[line] + float(rates.self_broadening)) / 2 + float(
        rates.transit
    )
    return velocity_points(
        centres.ravel(),
        0.5 * prefactor * strengths.ravel(),
        gamma_perp,
        float(rates.doppler_width),
        tolerance,
    )


def _coherence_first(rabi, *, sup: SuperOperators, line: str, detuning, rates: Rates):
    """First Omega-derivative of the coherence, exact at the given Rabi frequency."""
    f = functools.partial(coherence, sup=sup, line=line, detuning=detuning, rates=rates)
    return jax.jvp(f, (rabi,), (jnp.ones(()),))[1]


def _coherence_second(rabi, *, sup: SuperOperators, line: str, detuning, rates: Rates):
    """Second Omega-derivative of the coherence, exact at the given Rabi frequency."""
    f = functools.partial(
        _coherence_first, sup=sup, line=line, detuning=detuning, rates=rates
    )
    return jax.jvp(f, (rabi,), (jnp.ones(()),))[1]


def coherence_cubic(sup: SuperOperators, line: str, detuning, rates: Rates):
    """Exact third Omega-derivative of the coherence at Omega = 0, divided by 3!.

    Args:
        sup: Superoperators of the basis.
        line: "D1" or "D2".
        detuning: Class detuning Delta, rad/s.
        rates: Collision and Doppler rates.

    Returns:
        The cubic Taylor coefficient a3 of the coherence per unit Rabi frequency cubed.
    """
    f = functools.partial(
        _coherence_second, sup=sup, line=line, detuning=detuning, rates=rates
    )
    return jax.jvp(f, (jnp.zeros(()),), (jnp.ones(()),))[1] / TAYLOR_CUBIC


def _velocity_cubic(velocity, *, sup: SuperOperators, line: str, delta, rates: Rates):
    """Cubic Taylor coefficient of the velocity class u * velocity, which sees delta - k u x."""
    return coherence_cubic(sup, line, delta - rates.doppler_width * velocity, rates)


def intensity_slope(
    *, basis: Basis, sup: SuperOperators, line: str, delta, rates: Rates, mesh
):
    """Exact d chi / dI at I = 0 of the Doppler-averaged susceptibility.

    Args:
        basis: Level basis of the isotope.
        sup: Superoperators of the basis.
        line: "D1" or "D2".
        delta: Core detuning of the laser at rest, rad/s.
        rates: Collision and Doppler rates.
        mesh: Doppler nodes and weights (x, w) from doppler_mesh.

    Returns:
        Complex slope d chi / dI, m^2/W.
    """
    x, w = mesh
    dipole = basis.reduced_dipole[line]
    per_class = jax.vmap(
        functools.partial(_velocity_cubic, sup=sup, line=line, delta=delta, rates=rates)
    )(x)
    return (
        chi_prefactor(rates.density, dipole)
        * rabi_frequency(1.0, dipole) ** 2
        * jnp.sum(w * per_class)
    )
