"""Steady-state checks against two-level and open-Lambda closed forms, in physical variables."""

import functools
from math import pi

import jax
import numpy as np
import pytest
from alkalichi.basis import build_basis
from alkalichi.constants import HBAR, VACUUM_PERMITTIVITY
from alkalichi.liouvillian import build_superoperators
from alkalichi.precision import get_precision, set_precision, using_precision
from alkalichi.steady import (
    SOLVER_PRECISION,
    SOLVERS,
    assemble_liouvillian,
    steady_state,
)

GAMMA = 2 * pi * 6.0666e6  # rad/s; Steck Rb87 Table 3, D2 natural decay rate
DIPOLE = 3.58424e-29  # C m; Steck Rb87 Table 3, reduced dipole of D2
NUMBER_DENSITY = 1e19  # m^-3; test atomic density
OPEN_LAMBDA_FACTOR = (
    5 / 8
)  # dimensionless; thermal weight of the open-Lambda ground state
TWO_LEVEL_SATURATION = (1e-3, 1, 1e3)  # Omega^2 / (Gamma gamma)
TWO_LEVEL_DETUNING = (0, 0.5, -3, -600)  # D / gamma
OPEN_LAMBDA_RATE = (1e-2, 1e-5)  # Gamma_t / Gamma
OPEN_LAMBDA_DETUNING = (0, -5, -100)  # D / Gamma
OPEN_LAMBDA_SATURATION = (1e-6, 1, 1e3)  # Omega^2 / Omega_s^2
CLOSED_FORM_RTOL = 1e-10  # relative; closed forms are reached to machine precision
PHYSICAL_RATES = {"omega": 2e9, "self": 6.5e7, "transit": 1.2e5, "spin_exchange": 9.4e4}
BATCH_ATOL = 1e-14  # absolute; batched and unbatched solves agree
POPULATION_ATOL = 1e-12  # absolute; populations sum to one and are not negative
DETUNING_GRID_HZ = (-6e9, 1e9)  # Hz; batched detuning range of the physical check
DETUNING_POINTS = 15  # number of detunings in the physical check
BATCH_INDEX = 3  # batch element compared against the unbatched solve
UNKNOWN_SOLVER = "float16"  # not in SOLVERS
UNKNOWN_PRECISION = "float16"  # not in PRECISIONS
DOUBLE_SOLVERS = tuple(
    s for s in SOLVERS if SOLVER_PRECISION[s] == "float64"
)  # float32 misses the closed forms; its error band is checked in test_table
UNIT_RABI = 1.0  # rad/s; any Liouvillian will do
TRAPPING_RATIO = (
    1e-3,
    1.0,
    30.0,
)  # R_trap / Gamma; weak, comparable and saturating trapping
STIMULATED_RATIO = {
    "D1": 1.0,
    "D2": 0.5,
}  # g_g / g_e = (2J + 1) / (2J' + 1), J = 1/2 (liouvillian.trapping_complex)
COHERENCE_ATOL = (
    1e-15  # absolute; laser off, trapping creates no coherence (measured max 6.6e-18)
)
TAYLOR_CUBIC = (
    6.0  # 3!; c(Omega) = c1 Omega + c3 Omega^3 + ..., c3 = (d/dOmega)^3 c(0) / 3!
)


def _chi(sup, readout_x, omega):
    """Susceptibility chi = 2 N d^2 / (eps0 hbar) * (readout @ x) / Omega."""
    return (
        2
        * NUMBER_DENSITY
        * DIPOLE**2
        / (VACUUM_PERMITTIVITY * HBAR)
        * readout_x
        / omega
    )


@pytest.mark.parametrize("solver", DOUBLE_SOLVERS)
@pytest.mark.parametrize("saturation", TWO_LEVEL_SATURATION)
@pytest.mark.parametrize("ratio", TWO_LEVEL_DETUNING)
def test_two_level(two_level, saturation, ratio, solver):
    assert GAMMA == two_level.decay_rate["D2"]
    assert DIPOLE == two_level.reduced_dipole["D2"]
    gamma_self = GAMMA / 2
    gamma = GAMMA / 2 + gamma_self / 2
    rabi = np.sqrt(saturation * GAMMA * gamma)
    detuning = ratio * gamma
    sup = build_superoperators(two_level)
    liouvillian = assemble_liouvillian(sup, "D2", detuning, rabi, gamma_self, 0.0, 0.0)
    x = steady_state(liouvillian, 0.0 * sup.thermal, sup.trace_row, solver)
    chi = _chi(sup, np.asarray(sup.readout["D2"] @ x), rabi)
    expected = (
        NUMBER_DENSITY
        * DIPOLE**2
        / (VACUUM_PERMITTIVITY * HBAR * gamma)
        * (1j - ratio)
        / (1 + ratio**2 + rabi**2 / (GAMMA * gamma))
    )
    assert abs(chi - expected) <= CLOSED_FORM_RTOL * abs(expected)


@pytest.mark.parametrize("solver", DOUBLE_SOLVERS)
@pytest.mark.parametrize("saturation", OPEN_LAMBDA_SATURATION)
@pytest.mark.parametrize("detuning_ratio", OPEN_LAMBDA_DETUNING)
@pytest.mark.parametrize("rate_ratio", OPEN_LAMBDA_RATE)
def test_open_lambda(open_lambda, rate_ratio, detuning_ratio, saturation, solver):
    assert GAMMA == open_lambda.decay_rate["D2"]
    assert DIPOLE == open_lambda.reduced_dipole["D2"]
    transit = rate_ratio * GAMMA
    gamma = GAMMA / 2 + transit
    omega_s_sq = 2 * gamma * transit * (GAMMA + transit) / (GAMMA / 2 + 2 * transit)
    rabi = np.sqrt(saturation * omega_s_sq)
    detuning = detuning_ratio * GAMMA
    sup = build_superoperators(open_lambda)
    liouvillian = assemble_liouvillian(sup, "D2", detuning, rabi, 0.0, transit, 0.0)
    x = steady_state(liouvillian, transit * sup.thermal, sup.trace_row, solver)
    chi = _chi(sup, np.asarray(sup.readout["D2"] @ x), rabi)
    delta = detuning / gamma
    expected = (
        OPEN_LAMBDA_FACTOR
        * NUMBER_DENSITY
        * DIPOLE**2
        / (VACUUM_PERMITTIVITY * HBAR * gamma)
        * (1j - delta)
        / (1 + delta**2 + rabi**2 / omega_s_sq)
    )
    assert abs(chi - expected) <= CLOSED_FORM_RTOL * abs(expected)


def _two_level_readout(rabi, *, sup, detuning, gamma_self, solver):
    """Readout of the closed two-level steady state at Rabi frequency Omega."""
    liouvillian = assemble_liouvillian(sup, "D2", detuning, rabi, gamma_self, 0.0, 0.0)
    x = steady_state(liouvillian, 0.0 * sup.thermal, sup.trace_row, solver)
    return sup.readout["D2"] @ x


@pytest.mark.parametrize("solver", DOUBLE_SOLVERS)
@pytest.mark.parametrize("ratio", TWO_LEVEL_DETUNING)
def test_two_level_rabi_derivatives(two_level, ratio, solver):
    """Nested forward-mode derivatives in Omega at 0 match the two-level closed form.

    With r = D / gamma and A = 1 + r^2, the readout is
    c(Omega) = (i - r) Omega / (2 gamma (A + Omega^2 / (Gamma gamma))), so its slope is
    c1 = (i - r) / (2 gamma A) and its cubic Taylor coefficient is c3 = -c1 / (Gamma gamma A).
    """
    gamma_self = GAMMA / 2
    gamma = GAMMA / 2 + gamma_self / 2
    sup = build_superoperators(two_level)
    readout = functools.partial(
        _two_level_readout,
        sup=sup,
        detuning=ratio * gamma,
        gamma_self=gamma_self,
        solver=solver,
    )
    first = jax.jacfwd(readout)
    third = jax.jacfwd(jax.jacfwd(first))
    a = 1 + ratio**2
    slope = (1j - ratio) / (2 * gamma * a)
    cubic = -slope / (GAMMA * gamma * a)
    assert abs(complex(first(0.0)) - slope) <= CLOSED_FORM_RTOL * abs(slope)
    assert abs(complex(third(0.0)) / TAYLOR_CUBIC - cubic) <= CLOSED_FORM_RTOL * abs(
        cubic
    )


@pytest.mark.parametrize("solver", DOUBLE_SOLVERS)
def test_rb87_state_is_physical(solver):
    basis = build_basis("Rb87", ("D2",), "hyperfine")
    sup = build_superoperators(basis)
    detunings = 2 * pi * np.linspace(*DETUNING_GRID_HZ, DETUNING_POINTS)
    rates = PHYSICAL_RATES
    source = rates["transit"] * sup.thermal
    liouvillian = assemble_liouvillian(
        sup,
        "D2",
        detunings,
        rates["omega"],
        rates["self"],
        rates["transit"],
        rates["spin_exchange"],
    )
    x = np.asarray(steady_state(liouvillian, source, sup.trace_row, solver))
    n = basis.energy.size
    populations = x[:, :n]
    np.testing.assert_allclose(populations.sum(axis=1), 1.0, atol=POPULATION_ATOL)
    assert populations.min() > -POPULATION_ATOL
    single = assemble_liouvillian(
        sup,
        "D2",
        detunings[BATCH_INDEX],
        rates["omega"],
        rates["self"],
        rates["transit"],
        rates["spin_exchange"],
    )
    x_single = np.asarray(steady_state(single, source, sup.trace_row, solver))
    np.testing.assert_allclose(x[BATCH_INDEX], x_single, atol=BATCH_ATOL)
    assert np.all(np.isfinite(x))


def test_unknown_solver_raises(two_level):
    """An unknown solver name raises ValueError."""
    sup = build_superoperators(two_level)
    liouvillian = assemble_liouvillian(sup, "D2", 0.0, UNIT_RABI, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="unknown solver"):
        steady_state(liouvillian, 0.0 * sup.thermal, sup.trace_row, UNKNOWN_SOLVER)


def test_default_solver_follows_precision(two_level):
    """Without a solver, steady_state follows the global precision, which the block restores."""
    sup = build_superoperators(two_level)
    liouvillian = assemble_liouvillian(sup, "D2", 0.0, UNIT_RABI, 0.0, 0.0, 0.0)
    args = (liouvillian, 0.0 * sup.thermal, sup.trace_row)
    with using_precision("float32"):
        single = steady_state(*args)
    np.testing.assert_array_equal(single, steady_state(*args, "float32"))
    np.testing.assert_array_equal(steady_state(*args), steady_state(*args, "float64"))
    assert get_precision() == "float64"


def test_unknown_precision_raises():
    """An unknown precision raises ValueError and leaves the global precision unchanged."""
    with pytest.raises(ValueError, match="unknown precision"):
        set_precision(UNKNOWN_PRECISION)
    assert get_precision() == "float64"


def test_set_precision_retraces():
    """A jitted function traced under one precision is retraced after the precision changes."""
    f = jax.jit(lambda x: x + (1.0 if get_precision() == "float32" else 0.0))
    assert f(0.0) == 0.0
    with using_precision("float32"):
        assert f(0.0) == 1.0
    assert f(0.0) == 0.0


def test_trapping_off_adds_nothing(two_level):
    """R_trap = 0 assembles the same L, bit for bit, as the six terms without trapping."""
    sup = build_superoperators(two_level)
    rates = PHYSICAL_RATES
    args = (rates["self"], rates["transit"], rates["spin_exchange"])
    expected = (
        sup.constant
        + 1e9 * sup.detuning["D2"]
        + rates["omega"] * sup.rabi["D2"]
        + args[0] * sup.self_broadening["D2"]
        + args[1] * sup.transit
        + args[2] * sup.ground_relaxation
    )
    liouvillian = assemble_liouvillian(sup, "D2", 1e9, rates["omega"], *args, 0.0)
    np.testing.assert_array_equal(liouvillian, expected)


@pytest.mark.parametrize("ratio", TRAPPING_RATIO)
@pytest.mark.parametrize("resolution", ("zeeman", "hyperfine"))
@pytest.mark.parametrize("line", ("D1", "D2"))
def test_trapping_laser_off(line, resolution, ratio):
    """Laser off, trapping alone: the ground stays thermal and n_e = R / (Gamma + Gamma_t + R (1 + g_g/g_e)).

    The ground gets no coherence. Rate equations of an incoherently pumped atom: every ground sublevel absorbs at R, every
    excited one decays at Gamma and is stimulated down at (g_g / g_e) R; the two-level limit
    (g_g = g_e) is n_e = R / (Gamma + Gamma_t + 2 R).
    """
    basis = build_basis("Rb87", ("D1", "D2"), resolution)
    sup = build_superoperators(basis)
    rates = PHYSICAL_RATES
    decay = basis.decay_rate[line]
    trapping = ratio * decay
    liouvillian = assemble_liouvillian(
        sup,
        line,
        0.0,
        0.0,
        rates["self"],
        rates["transit"],
        rates["spin_exchange"],
        trapping,
    )
    source = rates["transit"] * sup.thermal
    x = np.asarray(steady_state(liouvillian, source, sup.trace_row))
    n = basis.energy.size
    populations = x[:n]
    excited = populations[basis.excited[line]].sum()
    expected = trapping / (
        decay + rates["transit"] + trapping * (1 + STIMULATED_RATIO[line])
    )
    assert excited == pytest.approx(expected, rel=CLOSED_FORM_RTOL)
    ground = populations[basis.ground]
    thermal = basis.rho_thermal[basis.ground]
    np.testing.assert_allclose(ground, thermal * ground.sum(), rtol=CLOSED_FORM_RTOL)
    assert np.max(np.abs(x[n:])) < COHERENCE_ATOL


@pytest.mark.parametrize("ratio", TRAPPING_RATIO)
@pytest.mark.parametrize("saturation", TWO_LEVEL_SATURATION)
@pytest.mark.parametrize("detuning_ratio", TWO_LEVEL_DETUNING)
def test_two_level_trapping(two_level, ratio, saturation, detuning_ratio):
    """Closed two-level atom pumped by trapping light at R (absorption = stimulated emission).

    Bloch equations with gamma = (Gamma + Gamma_self) / 2 + R, gamma_1 = Gamma + 2 R and the
    inversion without laser w_0 = -Gamma / gamma_1: chi = (N d^2 / eps0 hbar) (-w_0)
    (i gamma - D) / (gamma^2 + D^2 + gamma Omega^2 / gamma_1), and rho_ee = (1 + w_0 / (1 + s)) / 2
    with s = Omega^2 gamma / (gamma_1 (gamma^2 + D^2)); R = 0 is test_two_level.
    """
    gamma_self = GAMMA / 2
    trapping = ratio * GAMMA
    gamma = (GAMMA + gamma_self) / 2 + trapping
    gamma_1 = GAMMA + 2 * trapping
    inversion = -GAMMA / gamma_1
    rabi = np.sqrt(saturation * GAMMA * gamma)
    detuning = detuning_ratio * gamma
    sup = build_superoperators(two_level)
    liouvillian = assemble_liouvillian(
        sup, "D2", detuning, rabi, gamma_self, 0.0, 0.0, trapping
    )
    x = np.asarray(steady_state(liouvillian, 0.0 * sup.thermal, sup.trace_row))
    chi = _chi(sup, sup.readout["D2"] @ x, rabi)
    lorentz = gamma**2 + detuning**2
    expected = (
        NUMBER_DENSITY
        * DIPOLE**2
        / (VACUUM_PERMITTIVITY * HBAR)
        * -inversion
        * (1j * gamma - detuning)
        / (lorentz + gamma * rabi**2 / gamma_1)
    )
    assert abs(chi - expected) <= CLOSED_FORM_RTOL * abs(expected)
    s = rabi**2 * gamma / (gamma_1 * lorentz)
    assert x[1] == pytest.approx((1 + inversion / (1 + s)) / 2, rel=CLOSED_FORM_RTOL)
