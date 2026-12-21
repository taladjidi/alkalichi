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
    TRANSFER_ISOTOPE,
    TRANSFER_LINE,
    VACUUM_PERMITTIVITY,
)
from alkalichi.doppler import VoigtTarget, velocity_points
from alkalichi.liouvillian import (
    FINE_STRUCTURE_LEVELS,
    FINE_STRUCTURE_TERMS,
    SuperOperators,
    check_fine_structure_basis,
    component_transfer,
    ground_projectors,
    transfer_projectors,
)
from alkalichi.rates import (
    fine_structure_rates,
    most_probable_speed,
    number_density,
    redistributed_share,
    self_broadening_rate,
    spin_exchange_rate,
    transfer_rates,
    transit_rate,
)
from alkalichi.steady import (
    Drive,
    assemble_liouvillian,
    check_transfer_line,
    solver_precision,
    steady_state,
)

TAYLOR_CUBIC = 6.0  # 3!; coherence = a1 Omega + a3 Omega^3 + ..., a3 = c'''(0) / 3!
# Steps of trapping_fixed_point (net closure). Measured over 1e3-6.4e5 W/m^2, 0 to -20 GHz and f_F
# 0-0.99999 (150 C): at most 12 on the hyperfine basis (41 velocity nodes, 200 points); on the
# production basis 191 of 200 points end in at most 26, and 9 never do: the iterates cycle
# between R ~ Gamma and R of 10-200 Gamma, where g_F flattens as <a_F> -> 0 (0 and -1 GHz at
# 6.4e5 W/m^2, -2.5 GHz at 1e5 W/m^2 with f >= 0.9999, -5 GHz at 6.4e5 W/m^2 with f = 0.999;
# converged is False there and build_chi_table raises). A backtracking line search on the
# relative balance left 22 of the 200 unconverged.
# With the Rayleigh share (p = 0.632; 4 intensities x 0, -1, -2.5, -5, -20 GHz x 10 f from 0.1 to
# 0.99999, production basis, 2026-12-15): 198 of 200 points end in at most 24 steps and 2 never do
# (0 GHz at 6.4e5 W/m^2 with f = 0.63, -5 GHz at 6.4e5 W/m^2 with f = 0.9999); the same grid at
# p = 1 leaves 5 (at most 26 steps).
TRAPPING_MAX_STEPS = 32
# Dimensionless: |step| / R_trap,F, on every F, that ends trapping_fixed_point, per solver
# precision. float64: where R is small the Newton steps stall at 1e-11 to 8e-11 of R (150 C, -20
# GHz, 1e3 W/m^2, f = 0.63, R = 61 and 72 s^-1), so 1e-12 never ends there; after a Newton step
# below 1e-8 the next one is at that floor (quadratic convergence), which leaves the balance of
# trapping_fixed_point (at p = 1) to 1e-12 at the working point (tests/test_validation.py) and to
# 3.1e-11 at -20 GHz (hyperfine basis, 41 velocity nodes). float32, measured at 150 C, -2.5 GHz, f =
# 0.63 and 0.9, 1e2-6.4e5 W/m^2: the steps stall at ~3e-4 of R (1e-5 never ends at 1e3 W/m^2); at
# 3e-3, 2-4 steps, R within 1.7e-3 of float64 (19 and 41 velocity nodes), the 64-per-decade f = 0.63
# table within 1.8e-5 of float64. With the Rayleigh share (p = 0.632, 2026-12-15, 19 nodes): 2-4
# steps, R within 1.4e-3, the table within 2.3e-5.
TRAPPING_RTOL = {"float64": 1e-8, "float32": 3e-3}
# Steps of transfer_fixed_point. Measured on the production basis (201 velocity nodes, 100 and
# 150 C, 0, -1, -2.5, -5 and -20 GHz, 1e-2 to 1e6 W/m^2, 2026-12-16): at most 11 (150 C, 0 GHz,
# 1e5 W/m^2), 2 to 6 off resonance.
TRANSFER_MAX_STEPS = 16
# Dimensionless: |step| of a mean field over the field that ends transfer_fixed_point, per solver
# precision, or below TRANSFER_ATOL (the mean fields are populations, at most 1). float64: as
# TRAPPING_RTOL; the fixed point then holds to 7.3e-15 (150 C, -2.5 GHz, 1e3-6.4e5 W/m^2, 801
# nodes), so 1e-14 ends where the iterate is at its floor. float32 (same points): 2-4 steps, the
# fixed point to 2.3e-6, the Re chi_NL ratios of tests/test_transfer.py within 7e-4 of float64.
TRANSFER_RTOL = {"float64": 1e-8, "float32": 3e-3}
TRANSFER_ATOL = {"float64": 1e-14, "float32": 1e-6}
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
        transfer_rates: Rates of the resonant collisions with atoms of the basis isotope
            (excitation transfer, and every other effect of the same collisions on the atom
            and its partner): the weights of the collision kernel's c_0, c_1, c_2, s^-1, shape
            (3,) (rates.transfer_rates, liouvillian.transfer_kernel_complex); 0 switches them
            off.
        transfer_field: Mean fields per atom of the basis isotope, (n_levels,): the
            population of each partner level, ground F ascending then the line's excited F'
            ascending (liouvillian.transfer_levels; Doppler averages of sup.transfer_rows);
            they weight the kernel's terms (class_state). None (default) switches the
            collisions off. dark_transfer_field is the field at I = 0; transfer_fixed_point
            gives the self-consistent one at I. With fine_structure set it has
            liouvillian.FINE_STRUCTURE_LEVELS more entries, the 5P1/2 F' populations.
        fine_structure: Fine-structure collision rates (down, up) of an atom of the basis
            isotope with ground partners at the ground fraction 1, s^-1, shape (2,)
            (rates.fine_structure_rates at T and N_Rb): 5P3/2 -> 5P1/2, then back. They
            weight the superoperators' fine-structure terms (liouvillian.fine_structure_terms)
            with the ground fraction of transfer_field, which must be set; the 5P1/2
            fraction of it lowers Gamma_self (liouvillian.cross_line_broadening). None
            (default) switches them off; it needs superoperators built with
            fine_structure=True, and those need it.
    """

    density: Array
    self_broadening: Array
    transit: Array
    ground_relaxation: Array
    doppler_width: Array
    trapping: Array | float = 0.0
    transfer_rates: Array | float = 0.0
    transfer_field: Array | None = None
    fine_structure: Array | None = None


def collision_rates(
    basis: Basis,
    line: str,
    temperature,
    waist,
    *,
    isotope_fraction: float = PURE_ISOTOPE_FRACTION,
    spin_exchange_cross_section: float = SPIN_EXCHANGE_CROSS_SECTION,
    transfer: bool = False,
    fine_structure: bool = False,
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
    Excited atoms are partners of Gamma_self like ground ones (they perturb the lower
    level, at the same rate per atom by exchange symmetry:
    docs/research/checks/excitation_transfer/coh_symmetry.py), so N_Rb holds at any
    excitation of the line.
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
        transfer: Whether to switch the resonant excitation transfer on (default off): the
            rates.transfer_rates at T and N_Rb and the dark_transfer_field. Only
            TRANSFER_ISOTOPE on TRANSFER_LINE has a kernel; elsewhere the transfer stays off.
        fine_structure: Whether to switch the 5P3/2 <-> 5P1/2 collisions with ground
            partners on (default off): rates.fine_structure at T and N_Rb and the
            dark_transfer_field of the fine-structure levels, with transfer_rates 0 unless
            transfer is on. Needs a basis with whole D1 and D2 manifolds
            (liouvillian.check_fine_structure_basis) and line TRANSFER_LINE; the
            superoperators must be built with fine_structure=True.

    Returns:
        The Rates of the cell.

    Raises:
        ValueError: If isotope_fraction is not in (0, 1], or spin_exchange_cross_section
            is not finite and positive, or transfer is on outside the kernel's
            TRANSFER_TEMPERATURE_RANGE, or fine_structure is on with another line than
            TRANSFER_LINE or a basis check_fine_structure_basis refuses.
        NotImplementedError: If transfer or fine_structure is on in a cell that is not
            isotopically pure (their partners are atoms of the basis isotope only).
    """
    fraction = float(isotope_fraction)
    _check_isotope_fraction(fraction)
    _check_cross_section(spin_exchange_cross_section)
    if (transfer or fine_structure) and fraction != PURE_ISOTOPE_FRACTION:
        raise NotImplementedError(
            "excitation transfer and fine structure need an isotopically pure cell, "
            f"got eta = {fraction}"
        )
    if fine_structure:
        _check_fine_structure_line(basis, line)
    total_density = number_density(temperature)
    mass = basis.mass
    self_broadening = self_broadening_rate(
        line, ISOTOPES[basis.isotope].lines[line], total_density
    )
    rates = Rates(
        fraction * total_density,
        self_broadening,
        transit_rate(temperature, mass, waist),
        spin_exchange_rate(
            temperature, mass, total_density, spin_exchange_cross_section
        ),
        2 * math.pi / basis.wavelength[line] * most_probable_speed(temperature, mass),
    )
    if fine_structure:
        rates = rates._replace(
            transfer_field=dark_transfer_field(basis, line, fine_structure=True),
            fine_structure=jnp.stack(
                fine_structure_rates(
                    temperature, ISOTOPES[basis.isotope], total_density
                )
            ),
        )
    if transfer and basis.isotope == TRANSFER_ISOTOPE and line == TRANSFER_LINE:
        return rates._replace(
            transfer_rates=transfer_rates(
                basis.isotope, line, temperature, total_density
            ),
            transfer_field=dark_transfer_field(basis, line, fine_structure),
        )
    else:
        return rates


def _check_fine_structure_line(basis: Basis, line: str) -> None:
    """Raise ValueError unless line is TRANSFER_LINE of a basis check_fine_structure_basis accepts."""
    if line != TRANSFER_LINE:
        raise ValueError(
            f"fine structure is driven on {TRANSFER_LINE} only, got line {line}"
        )
    else:
        check_fine_structure_basis(basis)


def dark_transfer_field(basis: Basis, line: str, fine_structure: bool = False) -> Array:
    """Mean fields of Rates.transfer_field at I = 0: the thermal populations of the levels of transfer_levels, (n_levels,); with fine_structure, of its fine-structure levels too."""
    projectors = transfer_projectors(basis, line, fine_structure)
    return jnp.asarray(projectors.diagonal(axis1=1, axis2=2) @ basis.rho_thermal)


def check_no_transfer(rates: Rates, where: str) -> None:
    """Raise NotImplementedError if rates carry the excitation transfer or the fine structure (both set transfer_field), which only the untrapped one-beam paths model.

    Structural check (transfer_field is None or not): no array value is read, so it is safe
    under jit and vmap tracing.

    Args:
        rates: Collision rates of the call.
        where: Name of the calling function, for the message.

    Raises:
        NotImplementedError: If rates.transfer_field is not None.
    """
    if rates.transfer_field is not None:
        raise NotImplementedError(
            f"{where} does not model the excitation transfer or the fine structure yet: "
            "pass rates with transfer_field=None "
            "(collision_rates(..., transfer=False, fine_structure=False))"
        )


def check_transfer_switch(rates: Rates) -> None:
    """Raise ValueError if a transfer rate is set while transfer_field is None, which switches it off.

    For concrete rates only: the rate values are read.

    Args:
        rates: Collision rates of the call.

    Raises:
        ValueError: If transfer_field is None and transfer_rates is nonzero or
            fine_structure is set.
    """
    if rates.transfer_field is None and np.any(np.asarray(rates.transfer_rates) != 0):
        raise ValueError(
            "transfer_rates need transfer_field (dark_transfer_field) to act, and "
            "transfer_field=None switches them off: set them to 0 with it"
        )
    elif rates.transfer_field is None and rates.fine_structure is not None:
        raise ValueError(
            "fine_structure needs transfer_field (dark_transfer_field(..., "
            "fine_structure=True)): set both, or fine_structure=None"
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
        Rabi frequency, rad/s; numpy in, numpy out (a jax array or tracer stays a jax array).
    """
    root = jnp.sqrt if isinstance(intensity, jax.Array) else np.sqrt
    return (
        reduced_dipole
        * root(2 * intensity / (SPEED_OF_LIGHT * VACUUM_PERMITTIVITY))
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

    Raises:
        ValueError: If rates.transfer_field is set and sup has no excitation-transfer terms
            on line.
    """
    transfer = (
        None
        if rates.transfer_field is None
        else _transfer_coefficients(sup, line, rates)
    )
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
            transfer,
        ),
        rates.transit * sup.thermal,
        sup.trace_row,
        solver,
    )


def _transfer_coefficients(sup: SuperOperators, line: str, rates: Rates) -> Array:
    """Coefficients of sup.transfer[line]: transfer_rates[j] times the partner fraction p_P, power j major; then, with fine structure, _fine_structure_coefficients.

    Raises:
        ValueError: If sup has no transfer terms on line, or rates.fine_structure is set
            and sup was built without fine structure or the other way round.
    """
    check_transfer_line(sup, line)
    field = jnp.asarray(rates.transfer_field)
    with_rates = rates.fine_structure is not None
    if sup.fine_structure != with_rates:
        raise ValueError(
            "rates.fine_structure and superoperators built with fine_structure=True go "
            f"together; got rates.fine_structure set: {with_rates}, "
            f"sup.fine_structure: {sup.fine_structure}"
        )
    elif with_rates:
        kernel = field[:-FINE_STRUCTURE_LEVELS]
        powers = (sup.transfer[line].shape[0] - FINE_STRUCTURE_TERMS) // kernel.size
        return jnp.concatenate(
            [
                jnp.outer(
                    jnp.broadcast_to(rates.transfer_rates, (powers,)), kernel
                ).ravel(),
                _fine_structure_coefficients(field, rates),
            ]
        )
    else:
        powers = sup.transfer[line].shape[0] // field.size
        return jnp.outer(
            jnp.broadcast_to(rates.transfer_rates, (powers,)), field
        ).ravel()


def _fine_structure_coefficients(field: Array, rates: Rates) -> Array:
    """Weights of liouvillian.fine_structure_terms, (FINE_STRUCTURE_TERMS,).

    (down, up) times the ground fraction, then Gamma_self times the 5P1/2 fraction. The
    ground levels are the first two of the field (J = 1/2: F = I -+ 1/2), the 5P1/2 ones
    its last FINE_STRUCTURE_LEVELS (liouvillian.transfer_levels).
    """
    ground = jnp.sum(field[:FINE_STRUCTURE_LEVELS])
    dark = jnp.sum(field[-FINE_STRUCTURE_LEVELS:])
    return jnp.concatenate(
        [
            jnp.asarray(rates.fine_structure) * ground,
            jnp.asarray(rates.self_broadening)[None] * dark,
        ]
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
        rates: Collision and Doppler rates. rates.transfer_field is used as given, not
            solved: transfer_fixed_point gives the self-consistent one at this intensity
            (build_chi_table solves it at every point).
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


class TrappingBalance(NamedTuple):
    """Per-atom populations of the trapping balance, per ground F in ascending F.

    Attributes:
        population: Ground population of F, p_F.
        decay: Decay into F per unit Gamma, e_F: Gamma e_F is the rate of spontaneous photons
            of the lines F' -> F per atom (liouvillian.emission_rows); sum_F e_F = n_e.
        uptake: Net uptake of the trapped light of F per unit R_trap,F, a_F: the population
            that the trapping term of F (liouvillian.trapping_complex) takes out of F per unit
            time and rate, absorption from F minus the stimulated emission into F it drives.
            a_F = p_F at thermal equilibrium; on unpolarised, isotropic light it is
            p_F - (g_g / g_e) e_F (absorption B_12 rho N_1 minus stimulated emission
            B_21 rho N_2 with g_1 B_12 = g_2 B_21: Hilborn, Am. J. Phys. 50, 982 (1982),
            https://arxiv.org/pdf/physics/0202029#page=3 eqs. 10, 11 and 13).
    """

    population: Array
    decay: Array
    uptake: Array


class TrappingFixedPoint(NamedTuple):
    """Self-consistent trapping rates R_trap,F a_F = f_F Gamma e_F (e_F: trapping_fixed_point) at one intensity (Doppler averages).

    Attributes:
        rate: R_trap,F per ground F in ascending F, s^-1, shape (n_F,).
        steps: Steps taken.
        converged: Whether every rate is finite and >= 0 and its last step was within
            TRAPPING_RTOL of itself (0 for a rate held at 0).
    """

    rate: Array
    steps: Array
    converged: Array


def check_trapping_factor(factor: ArrayLike) -> None:
    """Raise ValueError unless 0 <= f_F < 1 for every entry of factor (a scalar or one per F).

    In the local limit f_F is the fraction of the trapped photons of the lines F' -> F
    re-absorbed on the spot; at f >= 1 none escapes and the weak-field photon balance
    <n_e>(f) = <n_e>(0) (1 - (1 - p) f) / (1 - f) (Gamma_t = 0) has no steady state.
    """
    values = np.asarray(factor, dtype=float)
    if not np.all((values >= 0) & (values < 1)):
        raise ValueError(
            f"need trapping factors 0 <= f < 1, got {factor}: at f >= 1 no fluorescence "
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
    """TrappingBalance of the velocity class u * velocity."""
    x = class_state(
        rabi,
        sup=sup,
        line=line,
        detuning=delta - rates.doppler_width * velocity,
        rates=rates,
        solver=solver,
    )
    return state_balance(x, basis=basis, sup=sup, line=line)


def state_balance(
    x, *, basis: Basis, sup: SuperOperators, line: str
) -> TrappingBalance:
    """TrappingBalance of one state, from its real coordinates x (populations first).

    a_F = -sum_(g in F) (T_F x)_g with T_F = sup.trapping[line][F] per unit R_trap,F: the rate
    of change of the population of F under that term alone, with the sign of a loss.

    Args:
        x: Real coordinates of the state (liouvillian.py), (n_x,).
        basis: Level basis of the isotope.
        sup: Superoperators of the basis.
        line: "D1" or "D2".

    Returns:
        The TrappingBalance, each field of shape (n_F,).
    """
    ground = ground_projectors(basis).diagonal(axis1=1, axis2=2)
    n = basis.energy.size
    change = jnp.asarray(sup.trapping[line]) @ x
    return TrappingBalance(
        x[:n] @ ground.T,
        sup.emission[line] @ x,
        -jnp.sum(ground * change[:, :n], axis=1),
    )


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
    """Doppler-averaged TrappingBalance per atom: <p_F>, <e_F> and the net uptake <a_F>.

    Gamma <e_F> is the rate of spontaneous photons of the lines F' -> F per atom, Gamma =
    basis.decay_rate[line] (liouvillian.emission_rows); sum_F <e_F> = <n_e>. R_trap,F <a_F> is
    the net rate per atom at which the atoms in F take up the trapped light of F.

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
        The TrappingBalance, each field of shape (n_F,), ascending F.
    """
    x, w = mesh
    rabi = rabi_frequency(intensity, basis.reduced_dipole[line])
    per_class = jax.vmap(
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
    return TrappingBalance(*(w @ field for field in per_class))


def _balance_residual(saturation, *, scale, emission, share, transfer, balance):
    """Residual g_F of the trapping balance, with the aux of jax.jacfwd.

    g_F = R_F <a_F> - f_F Gamma (p <e_F> + (1 - p) sum_G T[G, F] R_G <a_G> / Gamma) at
    R_F = scale s_F / (1 - s_F), scale = Gamma. Returns (g, (g, R, <a_F>)).
    """
    rate = scale * saturation / (1 - saturation)
    state = balance(rate=rate)
    pumped = rate * state.uptake
    trapped = share * state.decay + (1 - share) * transfer.T @ pumped / scale
    residual = pumped - emission * trapped
    return residual, (residual, rate, state.uptake)


class _Newton(NamedTuple):
    """State of the Newton iteration of trapping_fixed_point, rates in s^-1."""

    rate: Array  # current iterate, (n_F,)
    change: Array  # |last step| per F, (n_F,)
    steps: Array


def _cut_step(saturation, direction):
    """Step in s, cut to half the way to s = 1 along direction if it would end at s >= 1."""
    reach = jnp.where(direction > 0, (1 - saturation) / direction, jnp.inf)
    cut = jnp.where(jnp.all(saturation + direction < 1), 1.0, 0.5 * jnp.min(reach))
    return saturation + cut * direction


def _newton_step(
    state: _Newton, *, scale, emission, share, transfer, balance
) -> _Newton:
    """One step on g_F(R) = R_F <a_F>(R) - f_F Gamma e_F(R) = 0, kept at R >= 0.

    e_F = p <e_F> + (1 - p) sum_G T[G, F] R_G <a_G> / Gamma.

    Newton in the saturation s_F = R_F / (R_F + scale), scale = Gamma, in which the excited
    fraction the trapped light gives, R / (Gamma + (1 + g_g / g_e) R) on its own, is
    s / (1 + (g_g / g_e) s), close to linear: in R it saturates, g_F flattens at large R, and
    near f = 1 (g_F the small difference of R_F <a_F> and the trapped emission) Newton in R
    overshoots by decades and then creeps back. A Newton step that ends at s >= 1 is cut to
    half the way to s = 1. A step with a component below 0 or not finite is replaced by the
    diagonal Newton step -g_F / (dg_F/ds_F) (each F alone; the full step can point below 0
    when the F's pump each other), and, if that too ends below 0 or is not finite, by the
    fixed-point step R_F <- R_F - g_F / <a_F>, which is never
    negative while the atoms in F absorb more than they emit by stimulation (<a_F> > 0). g is
    not monotone under optical pumping (trapped light repumps dark atoms, which then scatter
    the laser): near f = 1 on resonance dg/dR < 0 at R = 0 and the Newton step from 0 points
    to R < 0.
    """
    saturation = state.rate / (state.rate + scale)
    jacobian, (residual, rate, uptake) = jax.jacfwd(
        functools.partial(
            _balance_residual,
            scale=scale,
            emission=emission,
            share=share,
            transfer=transfer,
            balance=balance,
        ),
        has_aux=True,
    )(saturation)
    full = _cut_step(saturation, -jnp.linalg.solve(jacobian, residual))
    diagonal = _cut_step(saturation, -residual / jnp.diagonal(jacobian))
    newton = jnp.where(jnp.all(jnp.isfinite(full) & (full >= 0)), full, diagonal)
    usable = jnp.all(jnp.isfinite(newton) & (newton >= 0))
    new = jnp.where(
        usable,
        scale * newton / (1 - jnp.where(usable, newton, 0.0)),
        rate - residual / uptake,
    )
    return _Newton(new, jnp.abs(new - state.rate), state.steps + 1)


def _newton_settled(state: _Newton, *, rtol: float):
    """True if every F's last step is within rtol of its own rate (a rate held at 0 has step 0)."""
    return jnp.all(state.change <= rtol * jnp.abs(state.rate))


def _newton_continues(state: _Newton, *, rtol: float):
    """True while steps remain, every rate is finite and some F's last step exceeds rtol of its rate."""
    return (
        (state.steps < TRAPPING_MAX_STEPS)
        & jnp.all(jnp.isfinite(state.rate))
        & ~_newton_settled(state, rtol=rtol)
    )


def _newton_converged(state: _Newton, *, rtol: float):
    """True if the iteration settled at rates that are finite and >= 0.

    The fixed-point fallback of _newton_step gives R = +-inf where <a_F> = 0 and settles at
    R < 0 where <a_F> < 0; neither is a solution.
    """
    return (
        jnp.all(jnp.isfinite(state.rate))
        & jnp.all(state.rate >= 0)
        & _newton_settled(state, rtol=rtol)
    )


def _newton_solve(balance, *, scale, emission, share, transfer, rtol: float, size: int):
    """Newton from R = 0 (size rates) on the balance of trapping_fixed_point; the TrappingFixedPoint."""
    zero = jnp.zeros(size, dtype=jnp.result_type(float))
    state = jax.lax.while_loop(
        functools.partial(_newton_continues, rtol=rtol),
        functools.partial(
            _newton_step,
            scale=scale,
            emission=emission,
            share=share,
            transfer=transfer,
            balance=balance,
        ),
        _Newton(zero, jnp.full_like(zero, jnp.inf), jnp.zeros((), dtype=int)),
    )
    return TrappingFixedPoint(
        state.rate, state.steps, _newton_converged(state, rtol=rtol)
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
    redistributed=None,
    solver: str | None = None,
) -> TrappingFixedPoint:
    """Solve R_trap,F <a_F>(R) = f_F Gamma e_F(R) for every ground F at intensity I, by Newton from 0.

    e_F = p <e_F> + (1 - p) sum_G T[G, F] R_G <a_G> / Gamma: <e_F> is the excited population
    that decays into F, p = Gamma_self / (Gamma + Gamma_self) (rates.redistributed_share) the
    share of the laser-excited emission that self-broadening collisions redistribute onto the
    line (the rest is Rayleigh light at the laser frequency, not trapped), and the sum the
    emission the trapped light itself excited, with T = q C, C = liouvillian.component_transfer,
    q = Gamma / (Gamma + Gamma_t) (the nonlocal closure's PhotonSide.redistributed and
    PhotonSide.transfer); it stays whole. f_F is the fraction of those trapped photons absorbed
    again.

    Photon-number closure of radiation trapping in the local limit (Lancor & Walker 2010,
    https://pages.physics.wisc.edu/~tgwalker/096.Quenching.pdf#page=6 eq. 19, where every spontaneous
    photon is re-absorbed, R = Tr[Gamma_s rho_e]; Matsko et al. 2001,
    https://arxiv.org/pdf/quant-ph/0101147#page=5 eq. 3, n_th = r_a rho_aa / r_e), one balance
    per group of lines F' -> F (liouvillian.trapping_complex): a fraction f_F of the
    Gamma e_F trapped photons per atom that end in F is absorbed again, net, by the
    atoms in F, at R_trap,F <a_F> per atom (TrappingBalance: absorption minus the stimulated
    emission back into the trapped light); it replaces rates.trapping. A photon of group F can
    only be absorbed from F, so trapping moves atoms between F = 1 and F = 2 only through
    the photons that escape (1 - f_F). f plays the role of Matsko's r_a / r_e; it is not
    Matsko's f, defined by r_a / r_e = f / (1 + f). With one f the groups
    sum, at weak field (first order in I, where <a_F> = <p_F>), to <n_e>(f) = <n_e>(0)
    (1 - (1 - p) f q) / (1 - f q), q = Gamma / (Gamma + Gamma_t); at p = 1 it is
    <n_e>(0) / (1 - f q).

    Newton in the n_F rates from R = 0, with the exact Jacobian (forward mode); a Newton step
    with a negative or non-finite component is replaced as in _newton_step (the diagonal Newton
    step, then the fixed-point step R_F <- R_F - g_F / <a_F>). It ends when every R_F moved by at most TRAPPING_RTOL of itself, or after
    TRAPPING_MAX_STEPS steps, or at a rate that is not finite; converged is False unless the
    first holds at finite R_F >= 0 (build_chi_table then raises).

    Near transparency (<a_F> / p_F -> 0) the Newton steps can cycle and never converge
    (TRAPPING_MAX_STEPS). There the root at a fixed f_F sits at R_F of order 1e2 to 1e3
    Gamma, which is not physical: a medium that bleached reabsorbs less, so f_F would drop.
    The route there is the photon solve, with one escape factor g_F per component
    (trapping.component_holstein_solve), not this closure at a fixed f.

    Traceable: no check of f (check_trapping_factor) or of redistributed (0 <= p <= 1) here.
    Forward-mode differentiable (jax.jvp, jax.jacfwd) in f, I and the rates through the
    iterations; not in reverse mode (jax.lax.while_loop has no reverse-mode
    rule).

    Args:
        intensity: Intensity I, W/m^2.
        factor: Trapping factor f_F, 0 <= f_F < 1, per ground F in ascending F, (n_F,), or a
            scalar for the same on every F.
        basis: Level basis of the isotope.
        sup: Superoperators of the basis.
        line: "D1" or "D2".
        delta: Core detuning of the laser at rest, rad/s.
        rates: Collision and Doppler rates; rates.trapping is ignored.
        mesh: Doppler nodes and weights (x, w) from doppler_mesh.
        redistributed: Share p of the laser-excited emission that is trapped; None (default)
            takes rates.redistributed_share(Gamma, rates.self_broadening); 1 counts the whole
            emission (no Rayleigh light).
        solver: steady_state solver; see steady_state.

    Returns:
        The TrappingFixedPoint.

    Raises:
        NotImplementedError: If rates carry the excitation transfer or the fine structure
            (check_no_transfer).
    """
    check_no_transfer(rates, "trapping_fixed_point")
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
    decay_rate = basis.decay_rate[line]
    share = (
        redistributed_share(decay_rate, rates.self_broadening)
        if redistributed is None
        else redistributed
    )
    transfer = (
        decay_rate
        / (decay_rate + rates.transit)
        * jnp.asarray(component_transfer(basis, line))
    )
    return _newton_solve(
        balance,
        scale=decay_rate,
        emission=jnp.asarray(factor) * decay_rate,
        share=share,
        transfer=transfer,
        rtol=TRAPPING_RTOL[solver_precision(solver)],
        size=sup.trapping[line].shape[0],
    )


class TransferFixedPoint(NamedTuple):
    """Self-consistent mean fields of the excitation transfer at one intensity (transfer_fixed_point).

    Attributes:
        field: Rates.transfer_field, (n_levels,).
        steps: Steps taken.
        converged: Whether every field is finite and >= 0 and its last step was within
            TRANSFER_RTOL of itself or TRANSFER_ATOL.
    """

    field: Array
    steps: Array
    converged: Array


def _velocity_mean_field(
    rabi,
    velocity,
    *,
    sup: SuperOperators,
    line: str,
    delta,
    rates: Rates,
    solver: str | None,
):
    """sup.transfer_rows[line] on the state of the velocity class u * velocity, (n_levels,)."""
    x = class_state(
        rabi,
        sup=sup,
        line=line,
        detuning=delta - rates.doppler_width * velocity,
        rates=rates,
        solver=solver,
    )
    return sup.transfer_rows[line] @ x


def transfer_mean_field(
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
    """Doppler-averaged mean fields of the states that rates.transfer_field gives, (n_levels,).

    p_l = <Tr[P_l rho_v]> (liouvillian.transfer_rows); the excitation transfer is
    self-consistent where they equal rates.transfer_field.

    Args:
        intensity: Intensity I, W/m^2; 0 is allowed.
        basis: Level basis of the isotope.
        sup: Superoperators of the basis, with transfer rows on line.
        line: "D1" or "D2".
        delta: Core detuning of the laser at rest, rad/s.
        rates: Collision and Doppler rates.
        mesh: Doppler nodes and weights (x, w) from doppler_mesh.
        solver: steady_state solver; see steady_state.

    Returns:
        The mean fields, (n_levels,).
    """
    x, w = mesh
    rabi = rabi_frequency(intensity, basis.reduced_dipole[line])
    per_class = jax.vmap(
        functools.partial(
            _velocity_mean_field,
            rabi,
            sup=sup,
            line=line,
            delta=delta,
            rates=rates,
            solver=solver,
        )
    )(x)
    return w @ per_class


class _TransferNewton(NamedTuple):
    """State of the Newton iteration of transfer_fixed_point."""

    field: Array  # current iterate, (n_levels,)
    change: Array  # |last step|, (n_levels,)
    steps: Array


def _transfer_residual(field, *, mean_field):
    """Residual field - mean_field(field), with the aux of jax.jacfwd (residual, new field)."""
    new = mean_field(field=field)
    residual = field - new
    return residual, (residual, new)


def _transfer_step(
    state: _TransferNewton, *, mean_field, atol: float
) -> _TransferNewton:
    """One Newton step on field = mean_field(field); the fixed-point step if Newton ends below -atol or not finite."""
    jacobian, (residual, new) = jax.jacfwd(
        functools.partial(_transfer_residual, mean_field=mean_field), has_aux=True
    )(state.field)
    newton = state.field - jnp.linalg.solve(jacobian, residual)
    usable = jnp.all(jnp.isfinite(newton) & (newton >= -atol))
    field = jnp.where(usable, newton, new)
    return _TransferNewton(field, jnp.abs(field - state.field), state.steps + 1)


def _transfer_settled(state: _TransferNewton, *, rtol: float, atol: float):
    """True if every field's last step is within rtol of the field or atol."""
    return jnp.all(state.change <= jnp.maximum(rtol * jnp.abs(state.field), atol))


def _transfer_continues(state: _TransferNewton, *, rtol: float, atol: float):
    """True while steps remain, every field is finite and some last step exceeds its tolerance."""
    return (
        (state.steps < TRANSFER_MAX_STEPS)
        & jnp.all(jnp.isfinite(state.field))
        & ~_transfer_settled(state, rtol=rtol, atol=atol)
    )


def _mean_field_at(intensity, *, field, base: Rates, **kwargs):
    """transfer_mean_field with base.transfer_field replaced by field, (n_levels,)."""
    return transfer_mean_field(
        intensity, rates=base._replace(transfer_field=field), **kwargs
    )


def transfer_fixed_point(
    intensity,
    *,
    basis: Basis,
    sup: SuperOperators,
    line: str,
    delta,
    rates: Rates,
    mesh,
    solver: str | None = None,
) -> TransferFixedPoint:
    """Solve transfer_mean_field(field) = field at intensity I, by Newton from the dark field.

    The excitation transfer couples the velocity classes through the mean fields alone (the
    atoms keep their velocity, the excitation moves): Rates.transfer_field weights the terms
    of every class (class_state), and the classes' Doppler average gives it back. The
    Liouvillian of a class is affine in the field, its steady state is not: Newton (exact
    Jacobian, forward mode) takes 2 to 11 steps (TRANSFER_MAX_STEPS); a
    step that ends below -TRANSFER_ATOL or not finite is replaced by the fixed-point step
    field <- mean_field(field). It ends when every field moved by at most TRANSFER_RTOL of
    itself or TRANSFER_ATOL, or after TRANSFER_MAX_STEPS steps, or at a field that is not
    finite; converged is False unless the first holds at finite fields >= -TRANSFER_ATOL
    (build_chi_table then raises).

    Traceable; forward-mode differentiable (jax.lax.while_loop has no reverse-mode rule).

    Args:
        intensity: Intensity I, W/m^2; 0 gives the dark field.
        basis: Level basis of the isotope.
        sup: Superoperators of the basis, with transfer terms on line.
        line: "D1" or "D2".
        delta: Core detuning of the laser at rest, rad/s.
        rates: Collision and Doppler rates; rates.transfer_field is replaced (the iteration
            starts from dark_transfer_field).
        mesh: Doppler nodes and weights (x, w) from doppler_mesh.
        solver: steady_state solver; see steady_state.

    Returns:
        The TransferFixedPoint.

    Raises:
        ValueError: If sup has no excitation-transfer terms on line.
    """
    check_transfer_line(sup, line)
    precision = solver_precision(solver)
    rtol, atol = TRANSFER_RTOL[precision], TRANSFER_ATOL[precision]
    mean_field = functools.partial(
        _mean_field_at,
        intensity,
        base=rates,
        basis=basis,
        sup=sup,
        line=line,
        delta=delta,
        mesh=mesh,
        solver=solver,
    )
    start = dark_transfer_field(basis, line, rates.fine_structure is not None).astype(
        jnp.result_type(float)
    )
    state = jax.lax.while_loop(
        functools.partial(_transfer_continues, rtol=rtol, atol=atol),
        functools.partial(_transfer_step, mean_field=mean_field, atol=atol),
        _TransferNewton(start, jnp.full_like(start, jnp.inf), jnp.zeros((), dtype=int)),
    )
    converged = (
        jnp.all(jnp.isfinite(state.field))
        & jnp.all(state.field >= -atol)
        & _transfer_settled(state, rtol=rtol, atol=atol)
    )
    return TransferFixedPoint(state.field, state.steps, converged)


def voigt_target(
    basis: Basis, line: str, rates: Rates, delta, tolerance: float
) -> VoigtTarget:
    """The weak-field chi(0) of the line as a Lorentzian sum (the Voigt limit), with its tolerance.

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
        The VoigtTarget of the line.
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
    return VoigtTarget(
        centres.ravel(),
        0.5 * prefactor * strengths.ravel(),
        gamma_perp,
        float(rates.doppler_width),
        tolerance,
    )


def default_velocity_points(
    basis: Basis, line: str, rates: Rates, delta, tolerance: float
) -> int:
    """Smallest uniform Doppler mesh whose weak-field chi(0) quadrature error is at most tolerance.

    velocity_points of the line's voigt_target: the uniform candidate of doppler.velocity_mesh.

    Args:
        basis: Level basis of the isotope.
        line: "D1" or "D2".
        rates: Collision and Doppler rates.
        delta: Core detuning of the laser at rest, rad/s.
        tolerance: Largest accepted |delta chi|.

    Returns:
        Odd number of Doppler nodes, from velocity_points.
    """
    return velocity_points(*voigt_target(basis, line, rates, delta, tolerance))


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

    Raises:
        NotImplementedError: If rates carry the excitation transfer or the fine structure
            (check_no_transfer).
    """
    check_no_transfer(rates, "intensity_slope")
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
