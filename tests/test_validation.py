"""Closed-form validation of the chi kernel at large detuning and low intensity, in physical variables.

Checks: the far-detuning asymptote of the linear chi (Lorentz tail with the Doppler corrections),
the first nonlinear order d chi / dI at I = 0 against the two-level, open-Lambda and double-Lambda
closed forms, the Rb87 Zeeman d chi / dI and saturation intensity against an m-resolved closed form,
the far-detuned Zeeman / double-Lambda limit, the chi(I) table slope, and the weak-field photon
balance of the radiation-trapping closure.

Derivations behind the closed forms (run as one-off calculation records):
    docs/research/checks/open_lambda_kerr.py: sympy derivation of Omega_s^2 of the open Lambda.
    docs/research/checks/double_lambda_kerr.py: rate-equation coefficient checked against a full
    4-level OBE with Richardson finite differences.

The m-resolved closed form (_zeeman_slope) is second-order perturbation theory in Omega of the
Rb87 D2 pi-light density matrix, built from |m_J, m_I> states and Steck eqs. 34, 39, 40 rather than
from alkalichi.basis. It keeps every excited F' coherence and drops only the ground F = 1, 2
coherences, which rotate at the 6.8 GHz ground splitting and are damped at Gamma_t + R_SE (secular
approximation). Scaling that splitting by 10 in both models cuts the residual by 260 at -2 GHz and
by 6 at -20 GHz (measured), so the residual is that approximation.
"""

import dataclasses
import functools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi.basis import Level, build_basis
from alkalichi.constants import GROUND_J, MHZ, RB87
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators, component_transfer
from alkalichi.rates import redistributed_share
from alkalichi.susceptibility import (
    chi_prefactor,
    collision_rates,
    core_detuning,
    excited_population,
    intensity_slope,
    linear_susceptibility,
    rabi_frequency,
    susceptibility,
    trapping_balance,
    trapping_fixed_point,
)
from alkalichi.table import build_chi_table
from conftest import OWNER_TEMPERATURE as T_OWNER, OWNER_WAIST as WAIST
from pytest import approx
from sympy import Rational
from sympy.physics.wigner import clebsch_gordan

WAISTS = (1.115e-3, 2.23e-3, 4.46e-3)  # m; owner waist halved and doubled
FAR_DETUNINGS = (-5e9, -10e9, -20e9)  # Hz from F2_F3p; owner far-detuning set
ZEEMAN_DETUNINGS = (0.0, -2e9, -5e9, -20e9, -300e9)  # Hz from F2_F3p; resonance to tail
ASYMPTOTE_DETUNINGS = (-300e9, -1000e9)  # Hz from F2_F3p; tail past hyperfine pumping
ZEEMAN_RTOL = 1e-5  # relative; secular approximation, measured max 1.6e-6
ASYMPTOTE_ATOL = 2e-3  # dimensionless; measured |ratio - limit| at -1000 GHz: 9.5e-4
DIPOLE_ATOL = 1e-12  # dimensionless; float Clebsch-Gordan round-off, measured 2.2e-16
Q_COMPONENTS = (-1, 0, 1)  # dimensionless; spherical dipole components q; Steck eq. 34
THERMAL_SUBLEVEL = 1 / 8  # dimensionless; 1/(2(2I+1)), thermal ground sublevel
N_VELOCITY = 41  # Doppler nodes; mesh converged to 3e-12 rad (test_susceptibility)
THERMAL = {
    1: 3 / 8,
    2: 5 / 8,
}  # dimensionless; (2F+1)/8 thermal populations of Rb87 F = 1, 2
MU2 = 1 / 3  # dimensionless; sum over F' of mu_FF'^2 for either F (Steck sum rule)
BRANCHING = {  # dimensionless; driven F -> final F, mu^2-weighted F' branching of Rb87 D2
    2: {1: 1 / 6, 2: 5 / 6},
    1: {1: 13 / 18, 2: 5 / 18},
}

WEAK_INTENSITY = (
    1e-3  # W/m^2; the photon balance is first order in I, its residual scales as I
)
TRAPPING_FACTORS = (
    0.5,
    0.9,
)  # dimensionless; trapping factors f of the photon-balance check
PHOTON_BALANCE_RTOL = (
    1e-7  # relative; measured max 1.4e-8 (f = 0.9, Gamma_t = 0), 10x at 1e-2 W/m^2
)
GROUP_BALANCE_RTOL = 1e-12  # relative; R_trap,F <a_F> = f Gamma (p <e_F> + (1 - p) <e_F^trap>) at the fixed point of trapping_fixed_point; measured max 3.3e-16
SATURATING_INTENSITY = (
    6.4e5  # W/m^2; top of the owner range, <n_e> ~ 0.06 at the working point
)
WORKING_DETUNING = -2.5e9  # Hz, lab; owner working point
SATURATING_FACTOR = (
    0.9  # dimensionless; trapping factor f of the saturating net-balance check
)
D2_STIMULATED_RATIO = (
    2 / 4
)  # g_g / g_e = (2J + 1) / (2J' + 1) of D2 (J = 1/2, J' = 3/2)
NET_BALANCE_RTOL = 1e-12  # relative; R_F (<p_F> - (g_g / g_e) <e_F>) vs f Gamma <e_F>; measured 2.9e-15
STIMULATED_SHARE = 0.01  # least R_F (g_g / g_e) <e_F> / (f Gamma <e_F>) = (g_g / g_e) R_F / (f Gamma) at the saturating point, 1e10 x NET_BALANCE_RTOL; measured 0.035 (F = 1), 0.25 (F = 2)
HYPERFINE = build_basis("Rb87", ("D2",), "hyperfine")
ZEEMAN = build_basis("Rb87", ("D2",), "zeeman")
SUP_HYPERFINE = build_superoperators(HYPERFINE)
SUP_ZEEMAN = build_superoperators(ZEEMAN)
RATES = collision_rates(HYPERFINE, "D2", T_OWNER, WAIST)
MESH = tuple(jnp.asarray(a) for a in doppler_mesh(N_VELOCITY))
GAMMA = HYPERFINE.decay_rate["D2"]  # rad/s; natural decay rate of Rb87 D2
DIPOLE = HYPERFINE.reduced_dipole["D2"]  # C m; reduced dipole of Rb87 D2


def _gamma_perp(rates):
    """Coherence decay rate gamma_perp = (Gamma + Gamma_self) / 2 + Gamma_t, rad/s."""
    return 0.5 * (GAMMA + float(rates.self_broadening)) + float(rates.transit)


def _kwargs(basis, sup, delta, rates=RATES):
    """Keyword arguments of intensity_slope and linear_susceptibility for the D2 line."""
    return {
        "basis": basis,
        "sup": sup,
        "line": "D2",
        "delta": delta,
        "rates": rates,
        "mesh": MESH,
    }


def _fixture_basis(labels, ground, excited, pi, jumps, thermal, energy):
    """Hyperfine Rb87 basis with the given level structure, dipoles, jumps and populations."""
    return dataclasses.replace(
        HYPERFINE,
        labels=tuple(labels),
        ground=np.array(ground),
        excited={"D2": np.array(excited)},
        energy=np.array(energy),
        pi_dipole={"D2": pi},
        decay={"D2": tuple(jumps)},
        rho_thermal=np.array(thermal),
    )


def _two_level():
    """Two-level atom: ground F = 1 driven to D2 F = 1, one decay channel."""
    pi = np.array([[0.0, 1.0], [1.0, 0.0]])
    jump = np.array([[0.0, 1.0], [0.0, 0.0]])
    return _fixture_basis(
        labels=(Level("ground", 1, None), Level("D2", 1, None)),
        ground=[0],
        excited=[1],
        pi=pi,
        jumps=[jump],
        thermal=[1.0, 0.0],
        energy=[0.0, 0.0],
    )


def _open_lambda():
    """Open Lambda: ground F = 2 driven to D2 F = 2, with decay to both ground levels."""
    pi = np.zeros((3, 3))
    pi[1, 2] = pi[2, 1] = 1.0
    jumps = []
    for final in (0, 1):
        jump = np.zeros((3, 3))
        jump[final, 2] = np.sqrt(0.5)
        jumps.append(jump)
    return _fixture_basis(
        labels=(
            Level("ground", 1, None),
            Level("ground", 2, None),
            Level("D2", 2, None),
        ),
        ground=[0, 1],
        excited=[2],
        pi=pi,
        jumps=jumps,
        thermal=[THERMAL[1], THERMAL[2], 0.0],
        energy=np.zeros(3),
    )


def _ground_index(f):
    """Index in HYPERFINE.ground of the ground level with total angular momentum f."""
    for index in HYPERFINE.ground:
        if HYPERFINE.labels[index].f == f:
            return int(index)
    raise KeyError(f)


def _centre(f):
    """Pi-weighted centroid of the D2 excited levels reached from ground F = f, rad/s."""
    pi = HYPERFINE.pi_dipole["D2"]
    g = _ground_index(f)
    excited = HYPERFINE.excited["D2"]
    weights = pi[g, excited] ** 2
    return float(np.sum(weights * HYPERFINE.energy[excited]) / np.sum(weights))


def _energy(f):
    """Hyperfine energy of ground level F = f, rad/s."""
    return float(HYPERFINE.energy[_ground_index(f)])


def _double_lambda():
    """Double Lambda: ground F = 1, 2 pumped to D2 F' = 1, 2 with the Steck branching ratios."""
    n = 4
    pi = np.zeros((n, n))
    for g, e in ((0, 2), (1, 3)):
        pi[g, e] = pi[e, g] = np.sqrt(MU2)
    jumps = []
    for e, f in ((2, 1), (3, 2)):
        for f_final in (1, 2):
            jump = np.zeros((n, n))
            jump[f_final - 1, e] = np.sqrt(BRANCHING[f][f_final])
            jumps.append(jump)
    return _fixture_basis(
        labels=(
            Level("ground", 1, None),
            Level("ground", 2, None),
            Level("D2", 1, None),
            Level("D2", 2, None),
        ),
        ground=[0, 1],
        excited=[2, 3],
        pi=pi,
        jumps=jumps,
        thermal=[THERMAL[1], THERMAL[2], 0.0, 0.0],
        energy=[_energy(1), _energy(2), _centre(1), _centre(2)],
    )


def _lorentz(gamma, d):
    """Complex Lorentzian (i gamma - d) / (gamma^2 + d^2), 1 / (d + i gamma) up to sign."""
    return (1j * gamma - d) / (gamma**2 + d**2)


def _slope_prefactor(rates):
    """C kappa = (1/2) chi_prefactor * Omega(I = 1)^2, m^2/W."""
    return 0.5 * chi_prefactor(rates.density, DIPOLE) * rabi_frequency(1.0, DIPOLE) ** 2


def _two_level_rabi_sat2(rates):
    """Two-level saturation Rabi frequency squared (Gamma + Gamma_t) gamma_perp, rad^2/s^2."""
    return (GAMMA + float(rates.transit)) * _gamma_perp(rates)


def _open_lambda_rabi_sat2(rates):
    """Open-Lambda saturation Rabi frequency squared (open_lambda_kerr.py), rad^2/s^2."""
    gamma_t = float(rates.transit)
    r_se = float(rates.ground_relaxation)
    gamma_self = float(rates.self_broadening)
    return (
        8
        * (GAMMA + gamma_t)
        * (gamma_t + r_se)
        * (GAMMA + gamma_self + 2 * gamma_t)
        / (4 * GAMMA + 16 * gamma_t + 13 * r_se)
    )


def _saturable_slope(delta, rates, population, rabi_sat2):
    """Kerr slope d chi / dI of a saturable line with population and saturation Rabi^2."""
    x, w = MESH
    gamma = _gamma_perp(rates)
    d = delta - rates.doppler_width * x
    return (
        _slope_prefactor(rates)
        * population
        * jnp.sum(
            w * (-_lorentz(gamma, d) * gamma**2 / (rabi_sat2 * (gamma**2 + d**2)))
        )
    )


def _double_lambda_slope(delta, rates):
    """Kerr slope d chi / dI of the double Lambda from the rate equations (double_lambda_kerr.py)."""
    x, w = MESH
    gamma = _gamma_perp(rates)
    gamma_t = float(rates.transit)
    r_se = float(rates.ground_relaxation)
    ku = rates.doppler_width
    detuning = {f: delta - (_centre(f) - _energy(f)) - ku * x for f in (1, 2)}
    rate = {f: MU2 * gamma / (2 * (detuning[f] ** 2 + gamma**2)) for f in (1, 2)}
    e = {f: rate[f] * THERMAL[f] / (GAMMA + gamma_t) for f in (1, 2)}
    dq = -(e[1] + e[2])
    p = {
        f: (
            -rate[f] * THERMAL[f]
            + GAMMA * sum(BRANCHING[fp][f] * e[fp] for fp in (1, 2))
            + r_se * THERMAL[f] * dq
        )
        / (gamma_t + r_se)
        for f in (1, 2)
    }
    total = sum(_lorentz(gamma, detuning[f]) * (p[f] - e[f]) for f in (1, 2))
    return _slope_prefactor(rates) * MU2 * jnp.sum(w * total)


def _far_sums(delta):
    """Bare Lorentz sums sum w/z and sum w (1/z + ku^2/(2 z^3)) of the Rb87 D2 levels."""
    pi = HYPERFINE.pi_dipole["D2"]
    gamma = _gamma_perp(RATES)
    leading = 0j
    corrected = 0j
    for g in HYPERFINE.ground:
        for e in HYPERFINE.excited["D2"]:
            weight = HYPERFINE.rho_thermal[g] * pi[g, e] ** 2
            z = delta - (HYPERFINE.energy[e] - HYPERFINE.energy[g]) + 1j * gamma
            leading += weight / z
            corrected += weight * (1 / z + RATES.doppler_width**2 / (2 * z**3))
    return leading, corrected


class ZeemanClosed(NamedTuple):
    """Rb87 D2 data of the m-resolved closed form, built without alkalichi.basis.

    Attributes:
        pi: Pi dipoles <g|d_0|e>, (8, 16), in units of <J||er||J'>.
        jumps: Decay amplitudes <g|d_q|e> / sqrt((2J+1)/(2J'+1)) for q = -1, 0, 1, each (8, 16).
        ground_energy: Ground sublevel energies, (8,), rad/s.
        excited_energy: Excited sublevel energies, (16,), rad/s.
        exchange: Secular spin-exchange map, populations p to diag(Tr_S(diag p) x 1/2), (8, 8).
    """

    pi: np.ndarray
    jumps: tuple[np.ndarray, ...]
    ground_energy: np.ndarray
    excited_energy: np.ndarray
    exchange: np.ndarray


def _rational(value):
    """Exact sympy Rational of a Fraction."""
    return Rational(value.numerator, value.denominator)


def _m_values(j):
    """Magnetic quantum numbers j, j - 1, ..., -j of angular momentum j."""
    return [j - k for k in range(int(2 * j) + 1)]


def _coupled_rows(j, shifts):
    """Rows <F m|m_J m_I> = <J m_J I m_I|F m>, F then m ascending; columns m_J outer, m_I inner."""
    spin = _rational(RB87.nuclear_spin)
    return np.array(
        [
            [
                float(clebsch_gordan(j, spin, f, m_j, m_i, m))
                for m_j in _m_values(j)
                for m_i in _m_values(spin)
            ]
            for f in sorted(shifts)
            for m in range(-f, f + 1)
        ]
    )


def _electronic_dipole(q, j_excited):
    """<J m_J|d_q|J' m_J'> = <J m_J|J' m_J'; 1 q> in units of <J||er||J'> (Steck eq. 34, J level)."""
    j = _rational(GROUND_J)
    return np.array(
        [
            [
                float(clebsch_gordan(j_excited, 1, j, m_jp, q, m_j))
                for m_jp in _m_values(j_excited)
            ]
            for m_j in _m_values(j)
        ]
    )


def _energies(shifts):
    """Sublevel energies MHZ * shift[F], F then m ascending, rad/s."""
    return np.array([MHZ * shifts[f] for f in sorted(shifts) for _ in range(2 * f + 1)])


def _exchange_map(ground):
    """Secular Happer map M[g, g'] = (1/2) sum_mI P[g, mI] P[g', mI], P = sum_mS <g|mS mI>^2."""
    nuclear = np.sum(ground.reshape(ground.shape[0], 2, -1) ** 2, axis=1)
    return 0.5 * nuclear @ nuclear.T


@functools.cache
def _zeeman_closed():
    """Rb87 D2 dipoles, jumps, energies and exchange map from the |m_J, m_I> states."""
    line = RB87.lines["D2"]
    j_excited = _rational(line.excited_j)
    ground = _coupled_rows(_rational(GROUND_J), RB87.ground_shift)
    excited = _coupled_rows(j_excited, line.excited_shift)
    nuclear_eye = np.eye(int(2 * RB87.nuclear_spin) + 1)
    dipole = {
        q: ground @ np.kron(_electronic_dipole(q, j_excited), nuclear_eye) @ excited.T
        for q in Q_COMPONENTS
    }
    norm = np.sqrt(float((2 * GROUND_J + 1) / (2 * line.excited_j + 1)))
    return ZeemanClosed(
        pi=dipole[0],
        jumps=tuple(dipole[q] / norm for q in Q_COMPONENTS),
        ground_energy=_energies(RB87.ground_shift),
        excited_energy=_energies(line.excited_shift),
        exchange=_exchange_map(ground),
    )


def _zeeman_lorentz(delta, rates):
    """Lorentzians L(gamma_perp, delta - (E_e - E_g) - ku x) of every pi pair and node, (8, 16, n_v)."""
    closed = _zeeman_closed()
    split = closed.excited_energy[None, :] - closed.ground_energy[:, None]
    x = np.asarray(MESH[0])
    d = float(delta) - split[:, :, None] - float(rates.doppler_width) * x
    return _lorentz(_gamma_perp(rates), d)


def _excited_block(lorentz, rates):
    """Second-order excited density matrix per Omega^2, F' coherences included, (16, 16, n_v).

    rho_ee' = (i theta / 4) sum_g pi_ge pi_ge' (conj L_ge' - L_ge) / (i (E_e - E_e') + Gamma + Gamma_t).
    """
    closed = _zeeman_closed()
    pair = closed.pi[:, :, None, None] * closed.pi[:, None, :, None]
    drive = np.sum(
        pair * (np.conj(lorentz)[:, None, :, :] - lorentz[:, :, None, :]), axis=0
    )
    split = closed.excited_energy[:, None] - closed.excited_energy[None, :]
    decay = 1j * split + GAMMA + float(rates.transit)
    return 0.25j * THERMAL_SUBLEVEL * drive / decay[:, :, None]


def _ground_populations(lorentz, excited, rates):
    """Second-order ground populations per Omega^2, (8, n_v).

    Solves (Gamma_t + R_SE (1 - M)) p = -(theta / 2) sum_e pi_ge^2 Im L_ge
    + Gamma sum_q diag(J_q rho_e J_q^T): pumping out, then decay of the excited populations and
    F' coherences back to the ground sublevels.
    """
    closed = _zeeman_closed()
    depletion = (
        -0.5
        * THERMAL_SUBLEVEL
        * np.sum(closed.pi[:, :, None] ** 2 * lorentz.imag, axis=1)
    )
    feed = sum(
        np.einsum("ge,efv,gf->gv", jump, excited, jump) for jump in closed.jumps
    ).real
    eye = np.eye(closed.exchange.shape[0])
    relax = float(rates.transit) * eye + float(rates.ground_relaxation) * (
        eye - closed.exchange
    )
    return np.linalg.solve(relax, depletion + GAMMA * feed)


def _zeeman_slope(delta, rates):
    """Closed-form d chi / dI at I = 0 of Rb87 D2 pi light, Zeeman resolved, m^2/W.

    Third-order readout per class: sum_ge pi_ge L_ge (pi_ge p_g - sum_e' rho_ee' pi_ge').
    """
    closed = _zeeman_closed()
    lorentz = _zeeman_lorentz(delta, rates)
    excited = _excited_block(lorentz, rates)
    ground = _ground_populations(lorentz, excited, rates)
    populations = np.sum(
        closed.pi[:, :, None] ** 2 * lorentz * ground[:, None, :], axis=(0, 1)
    )
    coherences = np.einsum("ge,gev,efv,gf->v", closed.pi, lorentz, excited, closed.pi)
    weights = np.asarray(MESH[1])
    return complex(
        float(_slope_prefactor(rates)) * np.sum(weights * (populations - coherences))
    )


def _zeeman_linear(delta, rates):
    """Closed-form linear chi(0) of Rb87 D2 pi light, Zeeman resolved: (P / 2) theta sum pi^2 L."""
    closed = _zeeman_closed()
    lorentz = _zeeman_lorentz(delta, rates)
    per_class = THERMAL_SUBLEVEL * np.sum(
        closed.pi[:, :, None] ** 2 * lorentz, axis=(0, 1)
    )
    weights = np.asarray(MESH[1])
    prefactor = 0.5 * float(chi_prefactor(rates.density, DIPOLE))
    return complex(prefactor * np.sum(weights * per_class))


def _double_lambda_limit(rates):
    """Far-detuned limit (1 + f + (1 - f) / a) / 2 of the Zeeman / double-Lambda Kerr ratio.

    f: share of the diagonal in Tr(S^2), S = pi^T pi (127/200 for Rb87 D2).
    a = 2 gamma_perp / (Gamma + Gamma_t): weight of an excited population, the F' coherences
    having weight 1. The double Lambda gives every excited term the weight a.
    """
    pi = _zeeman_closed().pi
    strength = pi.T @ pi
    share = np.sum(np.diag(strength) ** 2) / np.sum(strength**2)
    weight = 2 * _gamma_perp(rates) / (GAMMA + float(rates.transit))
    return 0.5 * (1 + share + (1 - share) / weight)


@pytest.mark.parametrize("detuning_lab", FAR_DETUNINGS)
def test_linear_far_detuning_asymptote(detuning_lab):
    """Linear chi tends to the Lorentz tail, with the first two Doppler corrections."""
    delta = core_detuning(HYPERFINE, detuning_lab)
    chi = linear_susceptibility(**_kwargs(HYPERFINE, SUP_HYPERFINE, delta))
    leading, corrected = _far_sums(delta)
    scale = -0.5 * chi_prefactor(RATES.density, DIPOLE)
    y2 = (float(RATES.doppler_width) / (2 * np.pi * detuning_lab)) ** 2
    ratio_leading = abs(complex(chi / (scale * leading)) - 1) / (y2 / 2)
    ratio_corrected = abs(complex(chi / (scale * corrected)) - 1) / (3 * y2**2 / 4)
    assert 0.75 < ratio_leading < 1.0
    assert 0.75 < ratio_corrected < 1.0


@pytest.mark.parametrize("detuning_lab", (-2e9, -5e9, -20e9))
@pytest.mark.parametrize("model", ("two_level", "open_lambda", "double_lambda"))
def test_kerr_closed_form(model, detuning_lab):
    """D chi / dI at I = 0 matches the closed form of each three-level model."""
    sup_kwargs = {"coherence_factor": 1.0}
    if model == "two_level":
        basis = _two_level()
        sup = build_superoperators(basis, **sup_kwargs)
        delta = 2 * np.pi * detuning_lab
        expected = _saturable_slope(delta, RATES, 1.0, _two_level_rabi_sat2(RATES))
    elif model == "open_lambda":
        basis = _open_lambda()
        sup = build_superoperators(basis, **sup_kwargs)
        delta = 2 * np.pi * detuning_lab
        expected = _saturable_slope(
            delta, RATES, THERMAL[2], _open_lambda_rabi_sat2(RATES)
        )
    else:
        basis = _double_lambda()
        sup = build_superoperators(basis, **sup_kwargs)
        delta = core_detuning(HYPERFINE, detuning_lab)
        expected = _double_lambda_slope(delta, RATES)
    slope = intensity_slope(**_kwargs(basis, sup, delta))
    assert complex(slope) == approx(complex(expected), rel=1e-12)


@pytest.mark.parametrize("detuning", (0.0, -1e3))
@pytest.mark.parametrize("saturation", (1e-3, 1.0, 1e2))
def test_open_lambda_saturation_with_collisions(saturation, detuning):
    """Full chi(I) of the open Lambda, with R_SE and Gamma_self on, matches the saturated Lorentz."""
    basis = _open_lambda()
    sup = build_superoperators(basis, coherence_factor=1.0)
    gamma = _gamma_perp(RATES)
    rabi_sat2 = _open_lambda_rabi_sat2(RATES)
    kappa = rabi_frequency(1.0, DIPOLE) ** 2
    intensity = saturation * rabi_sat2 / kappa
    d = detuning * GAMMA
    one_class = (jnp.zeros(1), jnp.ones(1))
    chi = susceptibility(
        intensity,
        basis=basis,
        sup=sup,
        line="D2",
        delta=d,
        rates=RATES,
        mesh=one_class,
    )
    expected = (
        THERMAL[2]
        * 0.5
        * chi_prefactor(RATES.density, DIPOLE)
        * (1j * gamma - d)
        / (gamma**2 + d**2 + gamma**2 * saturation)
    )
    assert complex(chi) == approx(complex(expected), rel=1e-10)


@pytest.mark.parametrize("detuning_lab", FAR_DETUNINGS)
def test_two_level_kerr_asymptote(detuning_lab):
    """Closed two-level Kerr term goes as 1 / Delta^3, with the Doppler and width corrections."""
    basis = _two_level()
    sup = build_superoperators(basis, coherence_factor=1.0)
    delta = 2 * np.pi * detuning_lab
    s = float(intensity_slope(**_kwargs(basis, sup, delta)).real)
    gamma = _gamma_perp(RATES)
    rabi_sat2 = _two_level_rabi_sat2(RATES)
    leading = float(_slope_prefactor(RATES)) * gamma**2 / (rabi_sat2 * delta**3)
    y2 = (float(RATES.doppler_width) / delta) ** 2
    g2 = (gamma / delta) ** 2
    assert abs(abs(s / leading - 1) / (3 * y2) - 1) < 4 * y2
    assert (
        abs(abs(s / (leading * (1 + 3 * y2)) - 1) / (45 / 4 * y2**2 - 2 * g2) - 1)
        < 2 * y2
    )


def test_zeeman_dipoles_from_uncoupled_basis():
    """Zeeman pi dipoles and decay jumps of alkalichi.basis match the |m_J, m_I> construction."""
    closed = _zeeman_closed()
    block = np.ix_(ZEEMAN.ground, ZEEMAN.excited["D2"])
    assert np.abs(ZEEMAN.pi_dipole["D2"][block]) == approx(
        np.abs(closed.pi), abs=DIPOLE_ATOL
    )
    for jump, expected in zip(ZEEMAN.decay["D2"], closed.jumps, strict=True):
        assert np.abs(jump[block]) == approx(np.abs(expected), abs=DIPOLE_ATOL)
    branching = sum(jump**2 for jump in closed.jumps)
    assert np.sum(branching, axis=0) == approx(np.ones(16), abs=DIPOLE_ATOL)


@pytest.mark.parametrize("detuning_lab", ZEEMAN_DETUNINGS)
@pytest.mark.parametrize("spin_exchange", (True, False))
def test_rb87_kerr_closed_form(spin_exchange, detuning_lab):
    """Rb87 Zeeman d chi / dI at I = 0 matches the m-resolved closed form, on and off resonance."""
    rates = RATES if spin_exchange else RATES._replace(ground_relaxation=jnp.zeros(()))
    delta = core_detuning(ZEEMAN, detuning_lab)
    slope = intensity_slope(**_kwargs(ZEEMAN, SUP_ZEEMAN, delta, rates=rates))
    assert complex(slope) == approx(_zeeman_slope(delta, rates), rel=ZEEMAN_RTOL)


@pytest.mark.parametrize("self_broadening", (True, False))
def test_rb87_kerr_double_lambda_limit(self_broadening):
    """Far detuned, Zeeman / double-Lambda Kerr ratio tends to _double_lambda_limit, not 1.

    With Gamma_self on, a = 2.71 and the limit is 0.885; with it off, a = 1.003 and the limit is
    0.9994. The gap falls at least as 1 / |Delta| (measured 0.24 and 0.10 of the -300 GHz gap).
    """
    rates = RATES if self_broadening else RATES._replace(self_broadening=jnp.zeros(()))
    limit = _double_lambda_limit(rates)
    gaps = []
    for detuning_lab in ASYMPTOTE_DETUNINGS:
        delta = core_detuning(ZEEMAN, detuning_lab)
        production = intensity_slope(**_kwargs(ZEEMAN, SUP_ZEEMAN, delta, rates=rates))
        closed = _double_lambda_slope(delta, rates)
        gaps.append(abs(float(production.real / closed.real) - limit))
    assert gaps[1] < ASYMPTOTE_DETUNINGS[0] / ASYMPTOTE_DETUNINGS[1] * gaps[0]
    assert gaps[1] < ASYMPTOTE_ATOL


@pytest.mark.parametrize("waist", WAISTS)
def test_saturation_intensity_closed_form(waist):
    """I_s = -Re chi(0) / Re d chi / dI at -2 GHz matches the closed form at each waist."""
    rates = collision_rates(ZEEMAN, "D2", T_OWNER, waist)
    delta = core_detuning(ZEEMAN, -2e9)
    chi = linear_susceptibility(**_kwargs(ZEEMAN, SUP_ZEEMAN, delta, rates))
    slope = intensity_slope(**_kwargs(ZEEMAN, SUP_ZEEMAN, delta, rates))
    closed = -_zeeman_linear(delta, rates).real / _zeeman_slope(delta, rates).real
    assert float(-chi.real / slope.real) == approx(closed, rel=ZEEMAN_RTOL)


def test_table_low_intensity_slope():
    """The first table node gives the exact low-intensity slope of chi(I)."""
    intensity_max = 10.0
    table = build_chi_table(
        T_OWNER,
        WAIST,
        -2e9,
        intensity_max=intensity_max,
        points_per_decade=1,
        n_velocity=N_VELOCITY,
        devices=jax.devices("cpu"),
    )
    assert len(table.chi) == 2
    fd = (table.chi[0] - table.chi_zero) / table.intensity_min
    delta = core_detuning(ZEEMAN, -2e9)
    slope = intensity_slope(**_kwargs(ZEEMAN, SUP_ZEEMAN, delta))
    i_sat = float(-table.chi_zero.real / slope.real)
    assert complex(fd) == approx(complex(slope), rel=3 * table.intensity_min / i_sat)


@pytest.mark.parametrize("share", (1.0, None))
@pytest.mark.parametrize("transit", (None, 0.0))
@pytest.mark.parametrize("factor", TRAPPING_FACTORS)
def test_trapping_photon_balance(factor, transit, share):
    """At first order in I the closure gives <n_e>(f) = <n_e>(0) (1 - (1 - p) f q) / (1 - f q), q = Gamma / (Gamma + Gamma_t).

    At p = 1 this is (Gamma + Gamma_t) / (Gamma + Gamma_t - f Gamma), and <n_e>(0) / (1 - f)
    with Gamma_t = 0.

    Photon balance: the laser excites A atoms per second (O(I), from the thermal ground) and
    the trapping light another sum_F R_trap,F <a_F> net (the atoms in F absorb the photons
    that decay into F; <a_F> = <p_F> at first order); they leave at Gamma + Gamma_t. The
    trapped photons are f times the share p of the laser-excited emission plus all the
    trapping-excited emission q sum_F R_F <a_F>. Each group F balances on its own at the
    fixed point.
    """
    rates = RATES if transit is None else RATES._replace(transit=jnp.asarray(transit))
    kwargs: dict[str, Any] = {
        "basis": HYPERFINE,
        "sup": SUP_HYPERFINE,
        "line": "D2",
        "delta": core_detuning(HYPERFINE, -2e9),
        "mesh": MESH,
    }
    point = trapping_fixed_point(
        WEAK_INTENSITY, factor=factor, rates=rates, redistributed=share, **kwargs
    )
    assert bool(point.converged)
    trapped = excited_population(
        WEAK_INTENSITY, rates=rates._replace(trapping=point.rate), **kwargs
    )
    bare = excited_population(WEAK_INTENSITY, rates=rates, **kwargs)
    escape = GAMMA + float(rates.transit)
    p = (
        1.0
        if share == 1.0
        else float(redistributed_share(GAMMA, rates.self_broadening))
    )
    q = GAMMA / escape
    expected = float(bare) * (1 - (1 - p) * factor * q) / (1 - factor * q)
    assert float(trapped) == approx(expected, rel=PHOTON_BALANCE_RTOL)
    balance = trapping_balance(
        WEAK_INTENSITY, rates=rates._replace(trapping=point.rate), **kwargs
    )
    pumped = np.asarray(point.rate * balance.uptake)
    np.testing.assert_allclose(
        pumped,
        factor
        * (
            p * GAMMA * np.asarray(balance.decay)
            + (1 - p) * q * component_transfer(HYPERFINE, "D2").T @ pumped
        ),
        rtol=GROUP_BALANCE_RTOL,
    )


def test_trapping_net_balance_at_saturation():
    """Saturating laser at the working point (p = 1: the whole emission): R_trap,F (<p_F> - (g_g / g_e) <e_F>) = f Gamma <e_F>.

    The closure balances the net uptake: absorption B_12 rho N_1 minus stimulated emission
    B_21 rho N_2 with g_1 B_12 = g_2 B_21 (Hilborn, Am. J. Phys. 50, 982 (1982),
    https://arxiv.org/pdf/physics/0202029#page=3 eqs. 10, 11 and 13), summed over the lines
    F' -> F. The stimulated term is (g_g / g_e) R_trap,F / (f Gamma) of the balance: 3.5 %
    (F = 1) and 25 % (F = 2) here, set by the rate of each F, so the gross balance
    R_trap,F <p_F> = f Gamma <e_F> fails at this point.
    """
    kwargs: dict[str, Any] = {
        "basis": HYPERFINE,
        "sup": SUP_HYPERFINE,
        "line": "D2",
        "delta": core_detuning(HYPERFINE, WORKING_DETUNING),
        "mesh": MESH,
    }
    point = trapping_fixed_point(
        SATURATING_INTENSITY,
        factor=SATURATING_FACTOR,
        rates=RATES,
        redistributed=1.0,
        **kwargs,
    )
    assert bool(point.converged)
    balance = trapping_balance(
        SATURATING_INTENSITY, rates=RATES._replace(trapping=point.rate), **kwargs
    )
    rate, population, decay = (
        np.asarray(q) for q in (point.rate, balance.population, balance.decay)
    )
    emitted = SATURATING_FACTOR * GAMMA * decay
    np.testing.assert_allclose(
        rate * (population - D2_STIMULATED_RATIO * decay),
        emitted,
        rtol=NET_BALANCE_RTOL,
    )
    assert np.all(rate * D2_STIMULATED_RATIO * decay > STIMULATED_SHARE * emitted)


@pytest.mark.parametrize(
    "call",
    (
        intensity_slope,
        functools.partial(trapping_fixed_point, SATURATING_INTENSITY, factor=0.5),
    ),
    ids=("intensity_slope", "trapping_fixed_point"),
)
def test_transfer_rates_rejected(call):
    """Neither solves the excitation transfer's mean field, so both refuse such rates."""
    rates = collision_rates(HYPERFINE, "D2", T_OWNER, WAIST, transfer=True)
    with pytest.raises(NotImplementedError):
        call(
            basis=HYPERFINE,
            sup=SUP_HYPERFINE,
            line="D2",
            delta=core_detuning(HYPERFINE, WORKING_DETUNING),
            rates=rates,
            mesh=MESH,
        )
