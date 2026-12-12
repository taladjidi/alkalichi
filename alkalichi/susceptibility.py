"""Doppler-averaged susceptibility chi(I) and exact linear chi(0) of one D line, in jax.numpy."""

import dataclasses
import functools
import math
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from alkalichi.basis import Basis
from alkalichi.constants import (
    DEFAULT_DETUNING_REFERENCE,
    DETUNING_REFERENCES,
    HBAR,
    ISOTOPES,
    SPEED_OF_LIGHT,
    SPIN_EXCHANGE_CROSS_SECTION,
    VACUUM_PERMITTIVITY,
)
from alkalichi.doppler import velocity_points
from alkalichi.liouvillian import SuperOperators, ground_projectors
from alkalichi.rates import (
    most_probable_speed,
    number_density,
    self_broadening_rate,
    spin_exchange_rate,
    transit_rate,
)
from alkalichi.steady import (
    Drive,
    assemble_liouvillian,
    solver_precision,
    steady_state,
)

TAYLOR_CUBIC = 6.0  # 3!; coherence = a1 Omega + a3 Omega^3 + ..., a3 = c'''(0) / 3!
TRAPPING_MAX_STEPS = 32  # steps of trapping_fixed_point; max 14 measured (f = 0.9999, 1e3 W/m^2, -1 GHz; hyperfine basis, 41 velocity nodes); at most 13 over 0 <= f <= 0.9999, 1e3-6.4e5 W/m^2 at -2.5 GHz (docs/research/checks/trapping_sweep.py)
# Dimensionless: largest |step| / largest R_trap,F that ends trapping_fixed_point, per solver
# precision. float64: where R is small the Newton steps stall at 1e-11 to 8e-11 of R (150 C, -20
# GHz, 1e3 W/m^2, f = 0.63, R = 61 and 72 s^-1), so 1e-12 never ends there; after a Newton step
# below 1e-8 the next one is at that floor (quadratic convergence), which leaves R_trap,F <p_F> =
# f Gamma <e_F> to 1e-12 at the working point (tests/test_validation.py) and to 3.1e-11 at -20 GHz
# (hyperfine basis, 41 velocity nodes). float32, measured at 150 C, -2.5 GHz, f = 0.63 and 0.9,
# 1e2-6.4e5 W/m^2: the steps stall at ~3e-4 of R (1e-5 never ends at 1e3 W/m^2); at 3e-3, 2-4
# steps, R within 1.7e-3 of float64 (19 and 41 velocity nodes), the 64-per-decade f = 0.63 table
# within 1.8e-5 of float64.
TRAPPING_RTOL = {"float64": 1e-8, "float32": 3e-3}
# Dimensionless; fraction of the Rb atoms that are the basis isotope in an isotopically pure
# cell, the default of collision_rates (owner's 87Rb cell, decision 2026-12-03).
PURE_ISOTOPE_FRACTION = 1.0
# Dimensionless; largest isotope fraction, every Rb atom of the basis isotope (a fraction).
MAX_ISOTOPE_FRACTION = 1.0


class Rates(NamedTuple):
    """Collision and Doppler rates of one vapour cell.

    Attributes:
        density: Number density N of the basis isotope, m^-3: eta N_Rb in a cell where a
            fraction eta of the N_Rb rubidium atoms are that isotope (collision_rates). It is
            the only rate that sets the size of chi (chi_prefactor).
        self_broadening: Self-broadening rate Gamma_self, rad/s.
        transit: Rate Gamma_t at which atoms cross the beam, s^-1; 0 switches transit off.
        ground_relaxation: Spin-exchange rate R_SE, s^-1; 0 switches spin exchange off.
        doppler_width: Doppler width k u, rad/s.
        trapping: Radiation-trapping rate R_trap, s^-1: the rate at which a ground sublevel of
            F absorbs the unpolarised, isotropic light trapped on the lines F' -> F, with a flat
            spectrum over them (liouvillian.trapping_complex). One rate per ground F in
            ascending F, shape (n_F,), or a scalar for the same rate on every F; 0 (default)
            switches trapping off.
    """

    density: Array
    self_broadening: Array
    transit: Array
    ground_relaxation: Array
    doppler_width: Array
    trapping: Array | float = 0.0


def collision_rates(
    basis: Basis,
    line: str,
    temperature,
    waist,
    *,
    isotope_fraction: float = PURE_ISOTOPE_FRACTION,
    spin_exchange_cross_section: float = SPIN_EXCHANGE_CROSS_SECTION,
) -> Rates:
    """Density and all collision and Doppler rates at temperature T and beam waist w.

    The Steck 2.3.4 eq. 1 vapour pressure of the Rb metal
    (https://steck.us/alkalidata/rubidium87numbers.pdf#page=3) gives the density N_Rb of
    all Rb atoms; a fraction eta = isotope_fraction of them are the basis isotope (1, the
    default, for a pure cell, ISOTOPES[...].abundance for a natural one). The absorbers
    scale with eta: density = eta N_Rb sets chi in every tier and the trapping optical
    depth (Siddons 2008 eq. 24, https://arxiv.org/pdf/0805.1139#page=9, and eq. A.3,
    https://arxiv.org/pdf/0805.1139#page=17). The perturbers are all Rb atoms: Gamma_self
    and R_SE (so does the tier-2 gamma_c = N_Rb sigma_vc v_rel) use N_Rb, as does
    transport.default_kinetics.
    Whether 85Rb-87Rb pairs broaden as resonantly as identical atoms is not settled: Weller
    2011 derives beta for identical atoms (eq. 1, https://arxiv.org/pdf/1107.3092#page=1).
    Their beta, fitted against N_Rb on the 87Rb D1 line of a natural cell, agrees with
    that identical-atom value (https://arxiv.org/pdf/1107.3092#page=4): empirical support for
    the convention, not a resolution. This follows ElecSus, whose one Gamma_self(N_Rb)
    broadens both isotopes
    (https://github.com/jameskeaveney/ElecSus/blob/0de6a48c54ecda47eda9d4750673a57454c94e43/elecsus/libs/spectra.py#L558-L581).
    R_SE keeps the like-atom cross section; the 85Rb-87Rb one is 17 % lower, 1.70(21)e-14
    cm^2 (Jarrett 1964, https://doi.org/10.1103/PhysRev.133.A111).

    Limit: chi is the basis isotope's alone. The other isotope's lines are not added, so
    eta alone does not model a mixed cell near them (chi, or the trapping they cause).

    Args:
        basis: Level basis of the isotope.
        line: "D1" or "D2".
        temperature: Cell temperature, K.
        waist: Beam waist (1/e^2 intensity radius), m.
        isotope_fraction: Fraction eta of the Rb atoms that are the basis isotope, a
            scalar 0 < eta <= 1 (dimensionless); 1 (default) is an isotopically pure cell.
        spin_exchange_cross_section: sigma_SE, m^2, of R_SE; SPIN_EXCHANGE_CROSS_SECTION
            by default.

    Returns:
        The Rates of the cell.

    Raises:
        ValueError: If isotope_fraction is not in (0, 1], or spin_exchange_cross_section
            is not finite and positive.
    """
    fraction = float(isotope_fraction)
    _check_isotope_fraction(fraction)
    _check_cross_section(spin_exchange_cross_section)
    total_density = number_density(temperature)
    mass = basis.mass
    return Rates(
        fraction * total_density,
        self_broadening_rate(line, ISOTOPES[basis.isotope].lines[line], total_density),
        transit_rate(temperature, mass, waist),
        spin_exchange_rate(
            temperature, mass, total_density, spin_exchange_cross_section
        ),
        2 * math.pi / basis.wavelength[line] * most_probable_speed(temperature, mass),
    )


def _check_cross_section(value: float) -> None:
    """Raise ValueError unless the spin-exchange cross-section is finite and > 0."""
    if not (math.isfinite(value) and value > 0):
        raise ValueError(
            f"need a finite spin-exchange cross-section > 0 (m^2), got {value}"
        )


def _check_isotope_fraction(isotope_fraction: float) -> None:
    """Raise ValueError unless 0 < isotope_fraction <= 1 (a fraction of the Rb atoms)."""
    if not 0 < isotope_fraction <= MAX_ISOTOPE_FRACTION:
        raise ValueError(
            "need an isotope fraction 0 < eta <= 1 (fraction of the Rb atoms that are the "
            f"basis isotope), got {isotope_fraction}"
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


def class_state(
    rabi,
    *,
    sup: SuperOperators,
    line: str,
    detuning,
    rates: Rates,
    solver: str | None = None,
) -> Array:
    """Steady-state coordinates x of one velocity class at Rabi frequency Omega.

    Args:
        rabi: Rabi frequency Omega, rad/s.
        sup: Superoperators of the basis.
        line: "D1" or "D2".
        detuning: Class detuning Delta, rad/s.
        rates: Collision and Doppler rates.
        solver: steady_state solver; see steady_state.

    Returns:
        The real coordinates x of the steady state (liouvillian.py).
    """
    return steady_state(
        assemble_liouvillian(
            sup,
            line,
            detuning,
            rabi,
            rates.self_broadening,
            rates.transit,
            rates.ground_relaxation,
            rates.trapping,
        ),
        rates.transit * sup.thermal,
        sup.trace_row,
        solver,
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
    x = class_state(
        rabi, sup=sup, line=line, detuning=detuning, rates=rates, solver=solver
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


def velocity_class_drives(
    drives: Sequence[Drive], doppler_widths: Mapping[str, ArrayLike], velocity
) -> tuple[Drive, ...]:
    """Drives seen by the velocity class u * velocity along z.

    Each detuning becomes Delta_l - k_l u velocity, with k_l signed: positive for a beam
    along +z, as in the one-beam _velocity_coherence, negative for a beam along -z. Co-
    propagating beams (both positive) leave the two-photon detuning Delta_D1 - Delta_D2 a
    residual (k_D2 - k_D1) u velocity, small since k_D1 / k_D2 = lambda_D2 / lambda_D1 =
    0.981 (Steck Rb87 Tables 3 and 4); counter-propagating ones leave (k_D2 + k_D1) u velocity.

    Args:
        drives: Drives with the detunings of an atom at rest, rad/s.
        doppler_widths: Line name mapped to its signed k_l u, rad/s: Rates.doppler_width of
            collision_rates for that line, negated for a beam along -z.
        velocity: Axial velocity in units of the most probable speed u; scalar or array.

    Returns:
        The drives with their detunings shifted.
    """
    return tuple(
        dataclasses.replace(
            drive, detuning=drive.detuning - doppler_widths[drive.line] * velocity
        )
        for drive in drives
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


def _velocity_population(
    rabi,
    velocity,
    *,
    basis: Basis,
    sup: SuperOperators,
    line: str,
    delta,
    rates: Rates,
    solver: str | None,
):
    """Excited-state population of the velocity class u * velocity; populations are x[:n] in level order."""
    x = class_state(
        rabi,
        sup=sup,
        line=line,
        detuning=delta - rates.doppler_width * velocity,
        rates=rates,
        solver=solver,
    )
    return jnp.sum(x[..., basis.excited[line]], axis=-1)


def excited_population(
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
    """Doppler-averaged excited-state population <n_e> per atom of one line, at intensity I >= 0.

    Gamma <n_e> is the rate of spontaneous photons per atom, Gamma = basis.decay_rate[line].

    Args:
        intensity: Intensity I, W/m^2; 0 is allowed (then <n_e> comes from rates.trapping only).
        basis: Level basis of the isotope.
        sup: Superoperators of the basis.
        line: "D1" or "D2".
        delta: Core detuning of the laser at rest, rad/s.
        rates: Collision and Doppler rates.
        mesh: Doppler nodes and weights (x, w) from doppler_mesh.
        solver: steady_state solver; see steady_state.

    Returns:
        Sum of the excited-state populations of the line, Doppler-averaged.
    """
    x, w = mesh
    rabi = rabi_frequency(intensity, basis.reduced_dipole[line])
    per_class = jax.vmap(
        functools.partial(
            _velocity_population,
            rabi,
            basis=basis,
            sup=sup,
            line=line,
            delta=delta,
            rates=rates,
            solver=solver,
        )
    )(x)
    return jnp.sum(w * per_class)


class TrappingFixedPoint(NamedTuple):
    """Self-consistent trapping rates R_trap,F <p_F> = f Gamma <e_F> at one intensity.

    Attributes:
        rate: R_trap,F per ground F in ascending F, s^-1, shape (n_F,).
        steps: Steps taken.
        converged: Whether the last step was within TRAPPING_RTOL of the largest rate.
    """

    rate: Array
    steps: Array
    converged: Array


def check_trapping_factor(factor: float) -> None:
    """Raise ValueError unless 0 <= factor < 1.

    In the local limit f is the fraction of the spontaneous photons re-absorbed on the spot; at
    f >= 1 no photon escapes and the weak-field photon balance <n_e>(f) = <n_e>(0) / (1 - f) has
    no steady state.
    """
    if not 0 <= factor < 1:
        raise ValueError(
            f"need a trapping factor 0 <= f < 1, got {factor}: at f >= 1 no fluorescence "
            "escapes and the photon balance has no steady state"
        )


def _velocity_balance(
    rabi,
    velocity,
    *,
    basis: Basis,
    sup: SuperOperators,
    line: str,
    delta,
    rates: Rates,
    solver: str | None,
):
    """(p_F, e_F) of the velocity class u * velocity: ground population of each F, decay into each F per unit Gamma."""
    x = class_state(
        rabi,
        sup=sup,
        line=line,
        detuning=delta - rates.doppler_width * velocity,
        rates=rates,
        solver=solver,
    )
    ground = ground_projectors(basis).diagonal(axis1=1, axis2=2)
    n = basis.energy.size
    return x[..., :n] @ ground.T, x @ sup.emission[line].T


def trapping_balance(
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
    """Doppler-averaged ground population <p_F> and decay into F <e_F> per atom, per ground F.

    Gamma <e_F> is the rate of spontaneous photons of the lines F' -> F per atom, Gamma =
    basis.decay_rate[line] (liouvillian.emission_rows); sum_F <e_F> = <n_e>.

    Args:
        intensity: Intensity I, W/m^2; 0 is allowed.
        basis: Level basis of the isotope.
        sup: Superoperators of the basis.
        line: "D1" or "D2".
        delta: Core detuning of the laser at rest, rad/s.
        rates: Collision and Doppler rates.
        mesh: Doppler nodes and weights (x, w) from doppler_mesh.
        solver: steady_state solver; see steady_state.

    Returns:
        (<p_F>, <e_F>), each of shape (n_F,), ascending F.
    """
    x, w = mesh
    rabi = rabi_frequency(intensity, basis.reduced_dipole[line])
    populations, decays = jax.vmap(
        functools.partial(
            _velocity_balance,
            rabi,
            basis=basis,
            sup=sup,
            line=line,
            delta=delta,
            rates=rates,
            solver=solver,
        )
    )(x)
    return w @ populations, w @ decays


def _balance_residual(rate, *, emission, balance):
    """g_F = R_F <p_F>(R) - f Gamma <e_F>(R), and (g, <p_F>) as the aux of jax.jacfwd."""
    populations, decays = balance(rate=rate)
    residual = rate * populations - emission * decays
    return residual, (residual, populations)


class _Newton(NamedTuple):
    """State of the Newton iteration of trapping_fixed_point, rates in s^-1."""

    rate: Array  # current iterate, (n_F,)
    change: Array  # max |last step|
    steps: Array


def _newton_step(state: _Newton, *, emission, balance) -> _Newton:
    """One step on g_F(R) = R_F <p_F>(R) - f Gamma <e_F>(R) = 0, kept at R >= 0.

    The Newton step, unless one of its components is negative or not finite: then the
    fixed-point step R_F <- f Gamma <e_F>(R) / <p_F>(R) = R_F - g_F / <p_F>, which is never
    negative. g is not monotone under optical pumping (trapped light repumps dark atoms,
    which then scatter the laser): near f = 1 on resonance dg/dR < 0 at R = 0 and the Newton
    step from 0 points to R < 0.
    """
    jacobian, (residual, populations) = jax.jacfwd(
        functools.partial(_balance_residual, emission=emission, balance=balance),
        has_aux=True,
    )(state.rate)
    newton = state.rate - jnp.linalg.solve(jacobian, residual)
    usable = jnp.all(jnp.isfinite(newton) & (newton >= 0))
    new = jnp.where(usable, newton, state.rate - residual / populations)
    return _Newton(new, jnp.max(jnp.abs(new - state.rate)), state.steps + 1)


def _newton_continues(state: _Newton, *, rtol: float):
    """True while the last step exceeds rtol times the largest rate and steps remain."""
    return (state.steps < TRAPPING_MAX_STEPS) & (
        state.change > rtol * jnp.max(jnp.abs(state.rate))
    )


def _balance_at(intensity, *, rate: Array, base: Rates, **kwargs):
    """trapping_balance with base.trapping replaced by rate, (n_F,) in s^-1."""
    return trapping_balance(intensity, rates=base._replace(trapping=rate), **kwargs)


def trapping_fixed_point(
    intensity,
    *,
    factor,
    basis: Basis,
    sup: SuperOperators,
    line: str,
    delta,
    rates: Rates,
    mesh,
    solver: str | None = None,
) -> TrappingFixedPoint:
    """Solve R_trap,F <p_F>(R) = f Gamma <e_F>(R) for every ground F at intensity I, by Newton from 0.

    Photon-number closure of radiation trapping in the local limit (Lancor & Walker 2010,
    https://pages.physics.wisc.edu/~tgwalker/096.Quenching.pdf#page=6 eq. 19, where every spontaneous
    photon is re-absorbed, R = Tr[Gamma_s rho_e]; Matsko et al. 2001,
    https://arxiv.org/pdf/quant-ph/0101147#page=5 eq. 3, n_th = r_a rho_aa / r_e), one balance
    per group of lines F' -> F (liouvillian.trapping_complex): a fraction f of the Gamma <e_F>
    spontaneous photons per atom that end in F is absorbed again by the atoms in F, the
    <p_F> per atom, each at R_trap,F; it replaces rates.trapping. A photon of group F can
    only be absorbed from F, so trapping moves atoms between F = 1 and F = 2 only through
    the photons that escape (1 - f) and the stimulated emission. f plays the role of
    Matsko's r_a / r_e; it is not Matsko's f, defined by r_a / r_e = f / (1 + f). The groups
    sum to sum_F R_trap,F <p_F> = f Gamma <n_e>, so at weak field (first order in I)
    <n_e>(f) = <n_e>(0) / (1 - f Gamma / (Gamma + Gamma_t)). The balance counts emitted photons
    only (stimulated emission returns photons), so the closure is first order in n_e (<n_e>
    reaches 0.02 at 6.4e5 W/m^2 at the working point).

    Newton in the n_F rates from R = 0, with the exact Jacobian (forward mode); a Newton step
    with a negative component is replaced by the fixed-point step R_F <- f Gamma <e_F> / <p_F>
    (_newton_step). Traceable: no check of f here
    (check_trapping_factor). Forward-mode differentiable (jax.jvp, jax.jacfwd) in f, I and the
    rates through the iterations; not in reverse mode (jax.lax.while_loop has no reverse-mode
    rule).

    Args:
        intensity: Intensity I, W/m^2.
        factor: Trapping factor f, 0 <= f < 1, the same on every group.
        basis: Level basis of the isotope.
        sup: Superoperators of the basis.
        line: "D1" or "D2".
        delta: Core detuning of the laser at rest, rad/s.
        rates: Collision and Doppler rates; rates.trapping is ignored.
        mesh: Doppler nodes and weights (x, w) from doppler_mesh.
        solver: steady_state solver; see steady_state.

    Returns:
        The TrappingFixedPoint.
    """
    balance = functools.partial(
        _balance_at,
        intensity,
        base=rates,
        basis=basis,
        sup=sup,
        line=line,
        delta=delta,
        mesh=mesh,
        solver=solver,
    )
    rtol = TRAPPING_RTOL[solver_precision(solver)]
    emission = factor * basis.decay_rate[line]
    zero = jnp.zeros(sup.trapping[line].shape[:1], dtype=jnp.result_type(float))
    state = jax.lax.while_loop(
        functools.partial(_newton_continues, rtol=rtol),
        functools.partial(_newton_step, emission=emission, balance=balance),
        _Newton(
            zero, jnp.full((), jnp.inf, dtype=zero.dtype), jnp.zeros((), dtype=int)
        ),
    )
    return TrappingFixedPoint(
        state.rate,
        state.steps,
        state.change <= rtol * jnp.max(jnp.abs(state.rate)),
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
