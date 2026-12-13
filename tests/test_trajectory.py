"""Tier-3 atom evolution against closed forms in physical variables, identity C4 and tier 1."""

import dataclasses
import functools
from math import pi

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import trajectory
from alkalichi.constants import HBAR, VACUUM_PERMITTIVITY
from alkalichi.liouvillian import (
    axis_dipole,
    build_superoperators,
    delta_m_sector,
    hermitian_maps,
)
from alkalichi.steady import assemble_liouvillian, steady_state
from alkalichi.susceptibility import (
    Rates,
    chi_prefactor,
    coherence,
    coherence_slope,
    collision_rates,
    core_detuning,
)
from alkalichi.table import production_basis
from alkalichi.trajectory import (
    _excited_populations,
    _optical_coordinates,
    advance,
    emission_readout,
    matrix_exponential,
    readout,
    reset,
    thermal_states,
)
from conftest import (
    D2_DECAY_RATE as GAMMA,
    D2_REDUCED_DIPOLE as DIPOLE,
    NUMBER_DENSITY,
    OWNER_DETUNING as LAB_DETUNING,
    OWNER_TEMPERATURE as TEMPERATURE,
    OWNER_WAIST as WAIST,
    chi_from_readout,
)

NO_RATES = Rates(0.0, 0.0, 0.0, 0.0, 0.0)  # bare atom: no collisions, no transit
# Torrey solution, resonant two-level atom with gamma = Gamma / 2 (Torrey 1949,
# https://doi.org/10.1103/PhysRev.76.1059): Omega / Gamma below 1/4 is overdamped.
TORREY_RABI = (1 / 8, 3.0)  # Omega / Gamma
TORREY_TIMES = (0.3, 1.0, 3.0, 10.0)  # Gamma t
TORREY_DAMPING = 3 / 4  # dimensionless; the transient decays as exp(-3 Gamma t / 4)
TORREY_RTOL = 1e-13  # relative; measured 4.3e-16
# Long-time two-level limit, as tests/test_steady.py::test_two_level.
TWO_LEVEL_SATURATION = (1e-3, 1, 1e3)  # Omega^2 / (Gamma gamma)
TWO_LEVEL_DETUNING = (0, 0.5, -3, -600)  # D / gamma
LONG_TIME_GAMMA = 200.0  # Gamma t of the long step; slowest decay >= Gamma / 4
LONG_TIME_RTOL = 1e-10  # relative; measured 2.4e-12
# Identity C4 on the open Lambda (notes/design/solvers.md C4).
OPEN_LAMBDA_FACTOR = 5 / 8  # dimensionless; thermal weight of the driven ground level
EXIT_TRANSIT = (
    1.2e5  # s^-1; Gamma_t at 150 C, w = 2.23 mm (reference_model.md section 2)
)
EXIT_DETUNING = (0.0, -5.0)  # D / Gamma
EXIT_SATURATION = (0.1, 1.0, 10.0)  # Omega^2 / Omega_s^2
TRANSIENT_DECAYS = (
    30.0  # optical transients decay as exp(-(Gamma / 2) t): cut at 30 decays
)
LEGENDRE_PANELS = (
    128  # uniform panels over the transient window; 64 give the same error
)
LEGENDRE_ORDER = 8  # Gauss-Legendre nodes per panel
LAGUERRE_ORDER = (
    96  # Gauss-Laguerre nodes after the window; 48 miss saturation 10 by 2.4e-8
)
EXIT_RTOL = 1e-11  # relative chi, absolute x; measured 1.0e-13, 4.7e-14
# Production basis, 150 C, w = 2.23 mm, -2 GHz (reference_model.md section 1).
# rad/s; 7.46e9 is the 5 W peak, 64 W/cm^2 (reference_model.md section 2):
# rabi_frequency(6.4e5 W/m^2, DIPOLE) = 7.4635e9
PRODUCTION_RABI = (3e8, 1e9, 7.46e9)
PRODUCTION_VELOCITY = (-300.0, 0.0, 200.0)  # m/s; v_z of each atom
TRANSIT_DECAYS = (
    40.0  # Gamma_t t of the long step; every mode decays at least at Gamma_t
)
TIER1_RTOL = 2e-9  # relative; measured 4.5e-10, round-off of 22 squarings
# Long run: atoms crossing the Gaussian beam, transit off (tier 3).
CROSSING_SPEED = (150.0, 300.0, 450.0)  # m/s; transverse speed of each atom
CROSSING_START = -3.0  # in waists; start of the straight path through the beam centre
CROSSING_STEP = 1e-7  # s; step h
CROSSING_STEPS = 300  # 30 us, 4.0 waists at 300 m/s
RESET_STEP = 150  # step after which the first atom hits a wall
TRACE_ATOL = 1e-10  # absolute, over the run; measured 1.7e-11
POSITIVITY_ATOL = 1e-14  # absolute; smallest eigenvalue of rho, measured -6.3e-18
# jvp of advance: d x / d h = L x + Gamma_t x_th, and a central difference in Omega.
JVP_RABI = 1.0  # Omega / Gamma
JVP_DETUNING = 0.5  # Delta / Gamma
JVP_TRANSIT = 0.1  # Gamma_t / Gamma; nonzero so that the influx Gamma_t x_th enters
JVP_RABI_STEP = 1e-4  # relative central-difference step in Omega; truncation ~ step^2
JVP_RTOL = 1e-12  # relative, d/dh; measured 3.1e-16
JVP_RABI_RTOL = 1e-7  # relative, d/dOmega; measured 9.1e-9
# lax.map chunking: CHUNK_ELEMENTS set so that 4 two-level atoms run as a batch of 3 and
# a remainder of 1 (generator (m + 1)^2 = 25 elements, m = 4).
CHUNK_BATCH = 3  # atoms per batch
CHUNK_ATOL = 1e-15  # absolute; measured 0 (bit for bit)
# Exponential midpoint order: resonant two-level atom without decay under a quadratic Rabi
# ramp Omega(t) = Omega_0 (t / T)^2. Its generators commute, so rho_ee(T) = sin^2(A / 2)
# with A = int Omega dt = Omega_0 T / 3; holding Omega at the step middle (start) is the
# midpoint (left) rule on A, error h^2 Omega_0 / (12 T) (h Omega_0 / 2 at leading order).
RAMP_TIME = 1e-6  # s; T
RAMP_AREA = pi / 2  # rad; A, where d rho_ee / dA = sin(A) / 2 is largest
RAMP_STEPS = (8, 16, 32)  # steps over T
MIDPOINT_ORDER = (1.9, 2.1)  # measured 2.000, 2.000
START_ORDER = (0.9, 1.1)  # measured 0.955, 0.981
# Emission susceptibility (emission_readout) against closed forms.
EMISSION_RTOL = (
    1e-13  # relative; Torrey transient, measured 2.0e-15 (steady: LONG_TIME_RTOL)
)
# Production atoms pumped for EMISSION_PUMP s at PRODUCTION_RABI: excited populations,
# pumped ground populations and coherences, all of which the emission must ignore but rho_ee.
EMISSION_PUMP = 30e-9  # s, about 1 / Gamma
LINE_SHAPE_RTOL = 1e-13  # relative; Lorentzian lines of the pairs, measured 4.1e-16
EMISSION_TRAPPING = 1e6  # s^-1; R_trap, as TIER3_TRAPPING
# matrix_exponential against the damped rotation exp([[-a, -w], [w, -a]] t).
ROTATION_DAMPING = 1.0  # a t
ROTATION_ANGLE = (0.0, 0.5, 1e3, 1e6)  # w t; 1e6 needs 18 squarings
ROTATION_ATOL = 1e-10  # absolute; measured 5.3e-12 at w t = 1e6
TIER3_TRAPPING = 1e6  # s^-1; R_trap, about the closure at f = 0.9; within TIER1_RTOL measured 4.7e-10, 3.7e-2 without R_trap in the tier-3 generator


def _evolve(sup, rabi, durations, detuning, rates):
    """States of atoms started thermal and held at rabi and detuning for their durations."""
    durations = jnp.asarray(durations)
    count = durations.size
    return advance(
        thermal_states(sup, count),
        jnp.full(count, rabi),
        jnp.zeros(count),
        durations,
        sup=sup,
        line="D2",
        detuning=detuning,
        rates=rates,
    )


@pytest.mark.parametrize("ratio", TORREY_RABI)
def test_torrey(two_level, ratio):
    """Resonant two-level atom from the ground state: Torrey's closed form at all Rabi frequencies.

    With a = 3 Gamma / 4 and lambda = sqrt(Omega^2 - Gamma^2 / 16),
    rho_ee = Omega^2 / (2 Omega^2 + Gamma^2) [1 - exp(-a t) (cos lambda t + (a / lambda) sin lambda t)],
    and rho_eg = i (d rho_ee / dt + Gamma rho_ee) / Omega, with
    d rho_ee / dt = (Omega^2 / 2) exp(-a t) sin(lambda t) / lambda.
    """
    assert GAMMA == two_level.decay_rate["D2"]
    rabi = ratio * GAMMA
    t = np.array(TORREY_TIMES) / GAMMA
    sup = build_superoperators(two_level)
    x = _evolve(sup, rabi, t, 0.0, NO_RATES)
    lam = np.sqrt(complex(rabi**2 - GAMMA**2 / 16))
    a = TORREY_DAMPING * GAMMA
    decay = np.exp(-a * t)
    excited = (
        rabi**2
        / (2 * rabi**2 + GAMMA**2)
        * (1 - decay * (np.cos(lam * t) + a / lam * np.sin(lam * t)))
    )
    rate = rabi**2 / 2 * decay * np.sin(lam * t) / lam
    expected = 1j * (rate + GAMMA * excited) / rabi
    np.testing.assert_allclose(np.asarray(x)[:, 1], excited.real, atol=TORREY_RTOL)
    got = np.asarray(readout(x, sup, "D2"))
    assert np.max(np.abs(got - expected) / np.abs(expected)) <= TORREY_RTOL


@pytest.mark.parametrize("saturation", TWO_LEVEL_SATURATION)
@pytest.mark.parametrize("ratio", TWO_LEVEL_DETUNING)
def test_two_level_long_time(two_level, saturation, ratio):
    """After a long constant field, chi = N d^2 / (eps0 hbar gamma) (i - delta) / (1 + delta^2 + I/I_s)."""
    gamma_self = GAMMA / 2
    gamma = GAMMA / 2 + gamma_self / 2
    rabi = np.sqrt(saturation * GAMMA * gamma)
    rates = NO_RATES._replace(self_broadening=gamma_self)
    sup = build_superoperators(two_level)
    x = _evolve(sup, rabi, [LONG_TIME_GAMMA / GAMMA], ratio * gamma, rates)
    chi = chi_from_readout(complex(readout(x, sup, "D2")[0]), rabi)
    expected = (
        NUMBER_DENSITY
        * DIPOLE**2
        / (VACUUM_PERMITTIVITY * HBAR * gamma)
        * (1j - ratio)
        / (1 + ratio**2 + rabi**2 / (GAMMA * gamma))
    )
    assert abs(chi - expected) <= LONG_TIME_RTOL * abs(expected)


def _legendre_panels(end: float) -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss-Legendre nodes and weights on [0, end], LEGENDRE_PANELS uniform panels."""
    nodes, weights = np.polynomial.legendre.leggauss(LEGENDRE_ORDER)
    width = end / LEGENDRE_PANELS
    starts = width * np.arange(LEGENDRE_PANELS)[:, None]
    return (
        (starts + width * (nodes + 1) / 2).ravel(),
        np.tile(width * weights / 2, LEGENDRE_PANELS),
    )


def _exit_time_quadrature(transit: float, cutoff: float):
    """Nodes and weights of E[f(T)] for exit times T ~ Exp(transit).

    Gauss-Legendre panels on [0, cutoff], where the optical transients ring, then
    Gauss-Laguerre on the smooth pumping dynamics after it.
    """
    early, early_weights = _legendre_panels(cutoff)
    y, late_weights = np.polynomial.laguerre.laggauss(LAGUERRE_ORDER)
    nodes = np.concatenate([early, cutoff + y / transit])
    weights = np.concatenate(
        [
            transit * np.exp(-transit * early) * early_weights,
            np.exp(-transit * cutoff) * late_weights,
        ]
    )
    return nodes, weights


@pytest.mark.parametrize("saturation", EXIT_SATURATION)
@pytest.mark.parametrize("detuning_ratio", EXIT_DETUNING)
def test_exit_time_average(open_lambda, detuning_ratio, saturation):
    """V3: with transit off and exit times ~ Exp(Gamma_t), the mean rho at exit is the C4 steady state.

    Identity C4 (notes/design/solvers.md), by quadrature over exit time: the exit-time average
    of rho is the steady state of L - Gamma_t with influx Gamma_t rho_th, whose chi is the
    open-Lambda closed form of tests/test_steady.py::test_open_lambda.
    """
    transit = EXIT_TRANSIT
    gamma = GAMMA / 2 + transit
    omega_s_sq = 2 * gamma * transit * (GAMMA + transit) / (GAMMA / 2 + 2 * transit)
    rabi = np.sqrt(saturation * omega_s_sq)
    detuning = detuning_ratio * GAMMA
    sup = build_superoperators(open_lambda)
    nodes, weights = _exit_time_quadrature(transit, TRANSIENT_DECAYS / (GAMMA / 2))
    x = weights @ np.asarray(_evolve(sup, rabi, nodes, detuning, NO_RATES))
    liouvillian = assemble_liouvillian(sup, "D2", detuning, rabi, 0.0, transit, 0.0)
    steady = np.asarray(steady_state(liouvillian, transit * sup.thermal, sup.trace_row))
    np.testing.assert_allclose(x, steady, rtol=0, atol=EXIT_RTOL)
    chi = chi_from_readout(complex(x @ sup.readout["D2"]), rabi)
    delta = detuning / gamma
    expected = (
        OPEN_LAMBDA_FACTOR
        * NUMBER_DENSITY
        * DIPOLE**2
        / (VACUUM_PERMITTIVITY * HBAR * gamma)
        * (1j - delta)
        / (1 + delta**2 + rabi**2 / omega_s_sq)
    )
    assert abs(chi - expected) <= EXIT_RTOL * abs(expected)


@functools.cache
def _production():
    """Production superoperators, rates at 150 C and w = 2.23 mm, and the -2 GHz core detuning."""
    basis = production_basis()
    return (
        basis,
        build_superoperators(basis),
        collision_rates(basis, "D2", TEMPERATURE, WAIST),
        core_detuning(basis, LAB_DETUNING),
    )


@pytest.mark.parametrize("trapping", (0.0, TIER3_TRAPPING))
def test_long_time_matches_tier1(trapping):
    """With transit on, a long constant-field step reaches the tier-1 coherence, at Delta - k v_z.

    With trapping on, this checks that the tier-3 generator carries rates.trapping.
    """
    basis, sup, rates, delta = _production()
    rates = rates._replace(trapping=trapping)
    rabi = jnp.array(PRODUCTION_RABI)
    doppler = -2 * pi / basis.wavelength["D2"] * jnp.array(PRODUCTION_VELOCITY)
    count = rabi.size
    x = advance(
        thermal_states(sup, count),
        rabi,
        doppler,
        TRANSIT_DECAYS / float(rates.transit),
        sup=sup,
        line="D2",
        detuning=delta,
        rates=rates,
    )
    tier1 = jax.vmap(
        lambda omega, shift: coherence(
            omega, sup=sup, line="D2", detuning=delta + shift, rates=rates
        )
    )(rabi, doppler)
    got = readout(x, sup, "D2")
    assert np.max(np.abs(got - tier1) / np.abs(tier1)) <= TIER1_RTOL


def _density_matrices(states, keep: np.ndarray, size: int) -> np.ndarray:
    """Complex (count, n, n) density matrices of sector states, the other coordinates zero."""
    v, _ = hermitian_maps(size)
    return (np.asarray(states) @ v[:, keep].T).reshape(-1, size, size)


def _crossing_rabi(step: int, peak: float, speeds: np.ndarray) -> np.ndarray:
    """Rabi frequency at the middle of a step, for atoms crossing a Gaussian beam through its centre."""
    position = CROSSING_START * WAIST + speeds * (step + 0.5) * CROSSING_STEP
    return peak * np.exp(-((position / WAIST) ** 2))


def test_long_run_trace_and_positivity():
    """Tier 3 (transit off), atoms crossing the beam: trace one and rho positive at every step.

    A reset atom is exactly thermal. Hermiticity holds by construction: every real x maps to
    a Hermitian rho, so the test checks positivity, which an inexact step would break.
    """
    basis, sup, rates, delta = _production()
    speeds = np.array(CROSSING_SPEED)
    count = speeds.size
    keep = delta_m_sector(basis)
    size = basis.energy.size
    step = jax.jit(
        functools.partial(
            advance,
            doppler=jnp.zeros(count),
            duration=CROSSING_STEP,
            sup=sup,
            line="D2",
            detuning=delta,
            rates=rates._replace(transit=0.0),
        )
    )
    x = thermal_states(sup, count)
    trace_error = 0.0
    smallest = np.inf
    for k in range(CROSSING_STEPS):
        x = step(x, _crossing_rabi(k, PRODUCTION_RABI[-1], speeds))
        if k == RESET_STEP:
            x = reset(x, np.arange(count) == 0, sup)
            np.testing.assert_array_equal(x[0], sup.thermal)
        rho = _density_matrices(x, keep, size)
        trace_error = max(
            trace_error, np.abs(np.trace(rho, axis1=1, axis2=2) - 1).max()
        )
        smallest = min(smallest, np.linalg.eigvalsh(rho).min())
    assert trace_error <= TRACE_ATOL
    assert smallest >= -POSITIVITY_ATOL


def test_reset_only_masked(two_level):
    """Reset puts the masked atoms in rho_th and leaves the others bit for bit."""
    sup = build_superoperators(two_level)
    x = _evolve(sup, GAMMA, np.array(TORREY_TIMES) / GAMMA, 0.0, NO_RATES)
    mask = np.array([True, False, True, False])
    out = np.asarray(reset(x, mask, sup))
    np.testing.assert_array_equal(
        out[mask], np.broadcast_to(sup.thermal, out[mask].shape)
    )
    np.testing.assert_array_equal(out[~mask], np.asarray(x)[~mask])


def test_zero_duration_is_identity(two_level):
    """A zero-length step leaves the states unchanged."""
    sup = build_superoperators(two_level)
    x = _evolve(sup, GAMMA, np.array(TORREY_TIMES) / GAMMA, 0.0, NO_RATES)
    y = advance(
        x,
        jnp.full(len(TORREY_TIMES), GAMMA),
        jnp.zeros(len(TORREY_TIMES)),
        0.0,
        sup=sup,
        line="D2",
        detuning=0.0,
        rates=NO_RATES,
    )
    np.testing.assert_allclose(y, x, rtol=0, atol=np.finfo(float).eps)


def test_jvp_in_duration_and_rabi(two_level):
    # jvp of advance: in h it is the generator, d x / d h = L x(h) + Gamma_t x_th; in Omega
    # it matches a central difference.
    sup = build_superoperators(two_level)
    rabi, detuning = JVP_RABI * GAMMA, JVP_DETUNING * GAMMA
    rates = NO_RATES._replace(transit=JVP_TRANSIT * GAMMA)
    durations = np.array(TORREY_TIMES) / GAMMA
    x, along_h = jax.jvp(
        functools.partial(_evolve, sup, rabi, detuning=detuning, rates=rates),
        (durations,),
        (np.ones(durations.size),),
    )
    liouvillian = assemble_liouvillian(
        sup, "D2", detuning, rabi, 0.0, rates.transit, 0.0
    )
    generator = x @ np.asarray(liouvillian).T + rates.transit * sup.thermal
    np.testing.assert_allclose(
        along_h, generator, rtol=0, atol=JVP_RTOL * np.abs(generator).max()
    )
    at_rabi = functools.partial(
        _evolve, sup, durations=durations, detuning=detuning, rates=rates
    )
    _, along_rabi = jax.jvp(at_rabi, (rabi,), (rabi,))
    step = JVP_RABI_STEP * rabi
    difference = (at_rabi(rabi + step) - at_rabi(rabi - step)) / (2 * JVP_RABI_STEP)
    np.testing.assert_allclose(
        along_rabi, difference, rtol=0, atol=JVP_RABI_RTOL * np.abs(difference).max()
    )


def test_chunked_map_matches_one_batch(two_level, monkeypatch):
    """A lax.map split into a full batch and a remainder gives the single-batch states."""
    sup = build_superoperators(two_level)
    durations = np.array(TORREY_TIMES) / GAMMA
    whole = _evolve(sup, GAMMA, durations, 0.0, NO_RATES)
    monkeypatch.setattr(
        trajectory, "CHUNK_ELEMENTS", CHUNK_BATCH * (sup.thermal.size + 1) ** 2
    )
    assert trajectory._chunk_atoms(sup.thermal.size) == CHUNK_BATCH < durations.size
    chunked = _evolve(sup, GAMMA, durations, 0.0, NO_RATES)

    np.testing.assert_allclose(chunked, whole, rtol=0, atol=CHUNK_ATOL)


def _ramp_excitation(sup, steps: int, sample: float) -> float:
    # rho_ee after RAMP_TIME under the quadratic ramp, Omega held at sample (0: start of
    # the step, 1/2: middle) of each of steps steps.
    peak = 3 * RAMP_AREA / RAMP_TIME
    h = RAMP_TIME / steps
    x = thermal_states(sup, 1)
    for k in range(steps):
        omega = peak * ((k + sample) * h / RAMP_TIME) ** 2
        x = advance(
            x,
            jnp.full(1, omega),
            jnp.zeros(1),
            h,
            sup=sup,
            line="D2",
            detuning=0.0,
            rates=NO_RATES,
        )
    return float(x[0, 1])


@pytest.mark.parametrize(
    ("sample", "bounds"), [(0.5, MIDPOINT_ORDER), (0.0, START_ORDER)]
)
def test_midpoint_rabi_is_second_order(two_level, sample, bounds):
    """Omega at the step middle: rho_ee error O(h^2) against sin^2(A / 2); at the start, O(h)."""
    basis = dataclasses.replace(two_level, decay_rate={"D2": 0.0})
    sup = build_superoperators(basis)
    exact = np.sin(RAMP_AREA / 2) ** 2
    errors = [abs(_ramp_excitation(sup, n, sample) - exact) for n in RAMP_STEPS]
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert np.all((bounds[0] < orders) & (orders < bounds[1]))


@pytest.mark.parametrize("angle", ROTATION_ANGLE)
def test_matrix_exponential_rotation(angle):
    """exp([[-a, -w], [w, -a]] t) = exp(-a t) [[cos w t, -sin w t], [sin w t, cos w t]]."""
    a = ROTATION_DAMPING
    got = matrix_exponential(jnp.array([[-a, -angle], [angle, -a]]))
    c, s = np.cos(angle), np.sin(angle)
    expected = np.exp(-a) * np.array([[c, -s], [s, c]])
    np.testing.assert_allclose(got, expected, rtol=0, atol=ROTATION_ATOL)


def _pair_lines(basis, sup, detuning, rates):
    """Weights |mu_ge|^2 gamma / (2 (gamma^2 + delta_ge^2)) of each (ground, excited) pair, s.

    delta_ge = Delta - (E_e - E_g) at the atom's detuning, gamma = Gamma / 2 + Gamma_self / 2
    + Gamma_t the width of the optical coherences without trapping (liouvillian.py), mu the
    line's dipole along its polarisation; shape (count, n_g, n_e).
    """
    line = "D2"
    mu = axis_dipole(basis, line, dict(sup.axes)[line])
    ground, excited = basis.ground, basis.excited[line]
    gamma = (
        basis.decay_rate[line] / 2
        + float(rates.self_broadening) / 2
        + float(rates.transit)
    )
    splitting = basis.energy[excited][None, :] - basis.energy[ground][:, None]
    delta = np.asarray(detuning)[:, None, None] - splitting[None]
    return mu[np.ix_(ground, excited)] ** 2 * gamma / (2 * (gamma**2 + delta**2))


@pytest.mark.parametrize("saturation", TWO_LEVEL_SATURATION)
@pytest.mark.parametrize("ratio", TWO_LEVEL_DETUNING)
def test_emission_two_level_steady(two_level, saturation, ratio):
    """Two-level steady state: Im chi_em / Im chi = rho_ee / (rho_gg - rho_ee) = s / (2 (1 + delta^2)).

    rho_ee = (s / 2) / (1 + delta^2 + s), s = Omega^2 / (Gamma gamma), delta = D / gamma,
    and Im chi_em = N d^2 / (eps0 hbar gamma) rho_ee / (1 + delta^2): the line of the
    absorption with rho_ee in place of rho_gg - rho_ee.
    """
    gamma_self = GAMMA / 2
    gamma = GAMMA / 2 + gamma_self / 2
    rabi = np.sqrt(saturation * GAMMA * gamma)
    rates = NO_RATES._replace(self_broadening=gamma_self)
    sup = build_superoperators(two_level)
    x = _evolve(sup, rabi, [LONG_TIME_GAMMA / GAMMA], ratio * gamma, rates)
    excited = saturation / 2 / (1 + ratio**2 + saturation)
    prefactor = float(chi_prefactor(NUMBER_DENSITY, DIPOLE))
    emission = prefactor * float(
        emission_readout(
            x, 0.0, sup=sup, line="D2", detuning=ratio * gamma, rates=rates
        )[0]
    )
    absorption = chi_from_readout(complex(readout(x, sup, "D2")[0]), rabi).imag
    expected = (
        NUMBER_DENSITY
        * DIPOLE**2
        / (VACUUM_PERMITTIVITY * HBAR * gamma)
        * excited
        / (1 + ratio**2)
    )
    np.testing.assert_allclose(np.asarray(x)[0, 1], excited, rtol=LONG_TIME_RTOL)
    assert abs(emission - expected) <= LONG_TIME_RTOL * expected
    occupancy = saturation / (2 * (1 + ratio**2))
    assert abs(emission / absorption - occupancy) <= LONG_TIME_RTOL * occupancy


@pytest.mark.parametrize("ratio", TORREY_RABI)
def test_emission_torrey(two_level, ratio):
    """Resonant two-level atom from the ground state: emission = rho_ee(t) / Gamma at every t.

    With gamma = Gamma / 2 the resonant line is 1 / (2 gamma) = 1 / Gamma per unit rho_ee,
    rho_ee(t) Torrey's closed form (test_torrey), through the transient.
    """
    rabi = ratio * GAMMA
    t = np.array(TORREY_TIMES) / GAMMA
    sup = build_superoperators(two_level)
    x = _evolve(sup, rabi, t, 0.0, NO_RATES)
    lam = np.sqrt(complex(rabi**2 - GAMMA**2 / 16))
    a = TORREY_DAMPING * GAMMA
    decay = np.exp(-a * t)
    excited = (
        rabi**2
        / (2 * rabi**2 + GAMMA**2)
        * (1 - decay * (np.cos(lam * t) + a / lam * np.sin(lam * t)))
    ).real
    got = np.asarray(
        emission_readout(x, 0.0, sup=sup, line="D2", detuning=0.0, rates=NO_RATES)
    )
    np.testing.assert_allclose(got, excited / GAMMA, rtol=EMISSION_RTOL)


def test_emission_line_shapes():
    """Production atoms pumped off their thermal state: emission = sum_ge |mu_ge|^2 rho_ee L_ge / 2.

    The same pair lines with the thermal rho_gg give the exact linear coherence of the
    absorption (coherence_slope): emission and absorption share line shapes and dipoles.
    Ground populations and every coherence of the pumped states are ignored.
    """
    basis, sup, rates, delta = _production()
    doppler = -2 * pi / basis.wavelength["D2"] * np.array(PRODUCTION_VELOCITY)
    count = doppler.size
    x = advance(
        thermal_states(sup, count),
        jnp.array(PRODUCTION_RABI),
        doppler,
        EMISSION_PUMP,
        sup=sup,
        line="D2",
        detuning=delta,
        rates=rates,
    )
    lines = _pair_lines(basis, sup, delta + doppler, rates)
    populations = np.asarray(x)[:, : basis.energy.size]
    expected = np.einsum("age,ae->a", lines, populations[:, basis.excited["D2"]])
    got = np.asarray(
        emission_readout(x, doppler, sup=sup, line="D2", detuning=delta, rates=rates)
    )
    np.testing.assert_allclose(got, expected, rtol=LINE_SHAPE_RTOL)
    absorption = np.einsum("age,g->a", lines, basis.rho_thermal[basis.ground])
    slope = np.array(
        [
            complex(coherence_slope(sup, "D2", delta + shift, rates)).imag
            for shift in doppler
        ]
    )
    np.testing.assert_allclose(absorption, slope, rtol=LINE_SHAPE_RTOL)


def test_emission_without_excitation():
    """Thermal atoms, every ground population and no excited one: no emission, exactly."""
    basis, sup, rates, delta = _production()
    doppler = -2 * pi / basis.wavelength["D2"] * np.array(PRODUCTION_VELOCITY)
    got = emission_readout(
        thermal_states(sup, doppler.size),
        doppler,
        sup=sup,
        line="D2",
        detuning=delta,
        rates=rates._replace(trapping=EMISSION_TRAPPING),
    )
    assert np.all(np.asarray(got) == 0)


def test_optical_block_invariant():
    """Without a field, L maps the optical coherences onto themselves and nothing else onto them.

    Every rate on, trapping too, so that emission_readout's solve on the block is exact; the
    excited populations are the populations of the line's excited levels.
    """
    basis, sup, rates, delta = _production()
    rates = rates._replace(trapping=EMISSION_TRAPPING)
    field_free = np.asarray(
        assemble_liouvillian(
            sup,
            "D2",
            delta,
            0.0,
            rates.self_broadening,
            rates.transit,
            rates.ground_relaxation,
            rates.trapping,
        )
    )
    optical = _optical_coordinates(sup, "D2")
    other = np.setdiff1d(np.arange(sup.thermal.size), optical)
    assert np.all(field_free[np.ix_(other, optical)] == 0)
    assert np.all(field_free[np.ix_(optical, other)] == 0)
    np.testing.assert_array_equal(_excited_populations(sup, "D2"), basis.excited["D2"])
