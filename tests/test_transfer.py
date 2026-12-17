"""Checks of the resonant excitation transfer: operators, closed forms, fixed point and pinned ratios."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import native, nonlocal_chi, pumping
from alkalichi.ballistic import radial_grid
from alkalichi.basis import build_basis
from alkalichi.constants import (
    CELL_RADIUS,
    ISOTOPES,
    SUDDEN_TRANSFER_MODEL,
    TRANSFER_MODEL,
    TransferModel,
)
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import (
    GROUND_J,
    _to_rational,
    block_superoperator,
    build_full_superoperators,
    build_superoperators,
    electron_coupling,
    electron_map,
    excitation_transfer_complex,
    hermitian_maps,
    polarisation_sector,
    spherical_tensors,
    to_real,
    transfer_rows,
)
from alkalichi.nonlocal_chi import Transport, chi_map, nonlocal_medium
from alkalichi.pumping import build_pumping_table, build_trapped_table
from alkalichi.rates import transfer_rates
from alkalichi.reference import reference_beam
from alkalichi.steady import assemble_liouvillian
from alkalichi.susceptibility import (
    Rates,
    _transfer_coefficients,
    check_transfer_switch,
    class_state,
    collision_rates,
    core_detuning,
    dark_transfer_field,
    linear_susceptibility,
    rabi_frequency,
    susceptibility,
    transfer_fixed_point,
)
from alkalichi.table import build_chi_table
from alkalichi.trajectory import advance, emission_readout
from conftest import (
    ATOM_RESONANCE,
    OWNER_TEMPERATURE as T_OWNER,
    OWNER_WAIST as WAIST,
    lab_detuning,
    transit_rate,
)

LINE = "D2"
DETUNING = (
    -2.5e9
)  # Hz from F2_F3p; working point of solved_xy.py (m0_excited_mixing.py DETUNING)
INTENSITY = (
    1e3,
    1e4,
    1e5,
    6.4e5,
)  # W/m^2; solved_xy.py (m0_excited_mixing.py INTENSITY)
N_VELOCITY = (
    41  # Doppler nodes; the ratios below agree with 801 nodes to 1e-8 (measured)
)
# Re chi_NL with the transfer over without, printed by
# docs/research/checks/excitation_transfer/solved_xy.py (801 nodes, its own superoperators):
# section p_unit (sudden) and p_all cross=zero (defect, w_12 = 0)
SUDDEN_RATIOS = (1.1178, 1.0622, 0.8240, 0.6581)
DEFECT_RATIOS = (1.2136, 1.1584, 0.9158, 0.7345)
RATIO_ATOL = 5e-5  # half a unit of the 4th decimal printed; measured within 4.7e-5
WEAK_INTENSITY = 1e-3  # W/m^2; linear response
WEAK_RTOL = 1e-9  # |chi on - chi off| / |chi off| at WEAK_INTENSITY; measured 3.1e-10
OPERATOR_ATOL = 1e-14  # trace and sector leaks per unit rate; measured 3.9e-16 and 0
IDENTITY_ATOL = (
    1e-15  # randomised ground electron vs the spin-exchange term; measured 5.6e-17
)
SHARE_ATOL = 1e-12  # fall shares at memory 0 (coordinator); measured 2.2e-16
CHOI_ATOL = (
    1e-12  # smallest Choi eigenvalue of a gain map, per unit rate; measured -9.2e-16
)
STATE_ATOL = (
    1e-12  # smallest eigenvalue of a class state over its trace; measured +5.5e-4
)
BALANCE_RTOL = 1e-12  # |lost - taken| / lost at the fixed point; measured 4.6e-15 (1 at the dark field)
CLOSED_FORM_RTOL = (
    1e-12  # two-level fixed point against its closed form; measured 5.0e-16
)
TWO_LEVEL_TRANSFER = 2.0  # g_0 over Gamma of the two-level check
TWO_LEVEL_INTENSITY = 30.0  # W/m^2; excited fraction 0.26 at the fixed point (measured)
TWO_LEVEL_VELOCITIES = 9  # Doppler nodes of the two-level check
TWO_LEVEL_START_FACTOR = 1.5  # dimensionless; factor on the excited share Y of the closure's start, 50 % off the fixed point
TWO_LEVEL_TOP = (
    10.0  # top node of the two-level table over TWO_LEVEL_INTENSITY: one decade
)
TWO_LEVEL_GRID = radial_grid(
    8, 25e-3
)  # m; radial grid of the two-level slab, 4 nodes in the cell
PREDICTOR_OFFSET = (
    1e-3  # per atom; a known distance of the prior field from its local fixed point
)
NO_TRANSPORT_RATE = 1e5  # s^-1; gamma_c of a Transport at speed 0, any positive value (test_nonlocal_chi.py)
EXACT_TOLERANCE = (
    1e-10  # chi_map tolerance of the exact-limit checks: closure to 1e-11 per atom
)
RADIAL_CLOSED_FORM_RTOL = (
    1e-12  # closed mu against the closed form; measured 2.2e-16, native and jax
)
RADIAL_ITERATED_ATOL = EXACT_TOLERANCE  # per atom; the shifted-start closure stops at a change of TRANSFER_CLOSURE_SHARE x EXACT_TOLERANCE: measured error 1.6e-11 native, <1e-15 jax (M3 Max, 2026-12-17)
RADIAL_METHODS = [
    pytest.param(
        "native",
        marks=pytest.mark.skipif(
            not native.available(), reason="native extension not built"
        ),
    ),
    "jax",
]  # chi_map solvers of a radial grid (test_nonlocal_chi.py RADIAL_METHODS)
SEED = 20261216

BASIS = build_basis("Rb87", (LINE,), "zeeman")
N = BASIS.energy.size
V, W = hermitian_maps(N)
RATES = collision_rates(BASIS, LINE, T_OWNER, WAIST)
MESH = doppler_mesh(N_VELOCITY)
DELTA = core_detuning(BASIS, DETUNING)


@functools.cache
def superoperators(model: TransferModel):
    """build_superoperators with the given transfer constants, built once."""
    return build_superoperators(BASIS, transfer_model=model)


def transfer_on(model: TransferModel) -> Rates:
    """RATES with the three transfer rates of model and the dark field."""
    g_0, g_k, g_d = transfer_rates(BASIS.isotope, LINE, RATES.self_broadening, model)
    return RATES._replace(
        excitation_transfer=g_0,
        excited_elastic=g_k,
        ground_depolarisation=g_d,
        transfer_field=dark_transfer_field(BASIS),
    )


def solve(sup, rates):
    """Keyword arguments shared by the susceptibility calls."""
    return {
        "basis": BASIS,
        "sup": sup,
        "line": LINE,
        "delta": DELTA,
        "rates": rates,
        "mesh": MESH,
    }


@jax.jit
def _chi(intensity, sup, rates):
    return susceptibility(intensity, **solve(sup, rates))


@jax.jit
def _fixed_point(intensity, sup, rates):
    return transfer_fixed_point(intensity, **solve(sup, rates))


def nonlinear_ratios(model: TransferModel) -> np.ndarray:
    """Re chi_NL at INTENSITY with the transfer of model over Re chi_NL without."""
    sup, rates = superoperators(model), transfer_on(model)
    off_zero = complex(linear_susceptibility(**solve(sup, RATES)))
    on_zero = complex(linear_susceptibility(**solve(sup, rates)))
    out = []
    for intensity in INTENSITY:
        point = _fixed_point(intensity, sup, rates)
        assert bool(point.converged)
        on = complex(_chi(intensity, sup, rates._replace(transfer_field=point.field)))
        off = complex(_chi(intensity, sup, RATES))
        out.append((on - on_zero).real / (off - off_zero).real)
    return np.array(out)


def class_states(intensity, sup, rates) -> np.ndarray:
    """Steady x of every Doppler node, (N_VELOCITY, size of x)."""
    rabi = rabi_frequency(intensity, BASIS.reduced_dipole[LINE])
    return np.array(
        [
            class_state(
                rabi,
                sup=sup,
                line=LINE,
                detuning=DELTA - rates.doppler_width * u,
                rates=rates,
            )
            for u in MESH[0]
        ]
    )


def test_off_is_bit_for_bit():
    """Zero rates with a field give the same L and state as the transfer off, bit for bit."""
    sup = superoperators(TRANSFER_MODEL)
    zero = RATES._replace(transfer_field=dark_transfer_field(BASIS))
    rabi = rabi_frequency(1e5, BASIS.reduced_dipole[LINE])
    args = (sup, LINE, DELTA, rabi, RATES.self_broadening, RATES.transit)
    plain = assemble_liouvillian(*args, RATES.ground_relaxation)
    relaxation, coefficients = _transfer_coefficients(sup, LINE, zero)
    added = assemble_liouvillian(*args, relaxation, transfer=coefficients)
    np.testing.assert_array_equal(np.asarray(added), np.asarray(plain))
    states = [
        class_state(rabi, sup=sup, line=LINE, detuning=DELTA, rates=r)
        for r in (RATES, zero)
    ]
    np.testing.assert_array_equal(np.asarray(states[0]), np.asarray(states[1]))
    assert RATES.transfer_field is None
    assert (
        collision_rates(BASIS, LINE, T_OWNER, WAIST, transfer=False).transfer_field
        is None
    )


def test_sudden_ratios():
    """Sudden constants: the Re chi_NL ratios of the independent check."""
    np.testing.assert_allclose(
        nonlinear_ratios(SUDDEN_TRANSFER_MODEL), SUDDEN_RATIOS, atol=RATIO_ATOL, rtol=0
    )


def test_defect_ratios():
    """Defect constants (the default): the Re chi_NL ratios of the independent check."""
    np.testing.assert_allclose(
        nonlinear_ratios(TRANSFER_MODEL), DEFECT_RATIOS, atol=RATIO_ATOL, rtol=0
    )


def test_weak_field_is_linear():
    """The linear response has no excited atom: chi(0) is the same, chi(I -> 0) within WEAK_RTOL."""
    sup, rates = superoperators(TRANSFER_MODEL), transfer_on(TRANSFER_MODEL)
    np.testing.assert_array_equal(
        complex(linear_susceptibility(**solve(sup, rates))),
        complex(linear_susceptibility(**solve(sup, RATES))),
    )
    point = _fixed_point(WEAK_INTENSITY, sup, rates)
    on = complex(_chi(WEAK_INTENSITY, sup, rates._replace(transfer_field=point.field)))
    off = complex(_chi(WEAK_INTENSITY, sup, RATES))
    assert abs(on - off) <= WEAK_RTOL * abs(off)


@pytest.mark.parametrize("model", [TRANSFER_MODEL, SUDDEN_TRANSFER_MODEL])
def test_terms_conserve_trace_and_sector(model):
    """Every term per unit rate conserves the trace, stays in the delta-m = 0 sector and is real."""
    full = build_full_superoperators(BASIS, transfer_model=model)
    terms = full.transfer[LINE]
    keep = polarisation_sector(BASIS, dict(full.axes))
    leave = np.setdiff1d(np.arange(N * N), keep)
    assert terms.shape == (7, N * N, N * N)
    assert np.max(np.abs(full.trace_row @ terms)) <= OPERATOR_ATOL
    assert np.max(np.abs(terms[:, leave][:, :, keep])) <= OPERATOR_ATOL


@pytest.mark.parametrize("model", [TRANSFER_MODEL, SUDDEN_TRANSFER_MODEL])
def test_gain_maps_are_completely_positive(model):
    """The excited-to-ground part of O_F and the ground-to-excited part of S_F have a positive Choi matrix."""
    terms = excitation_transfer_complex(BASIS, LINE, model)
    excited, ground = np.asarray(BASIS.excited[LINE]), np.asarray(BASIS.ground)
    n_f = 2
    for k, term in enumerate(terms[: 2 * n_f]):
        source, target = (excited, ground) if k < n_f else (ground, excited)
        rows = (target[:, None] * N + target[None, :]).reshape(-1)
        cols = (source[:, None] * N + source[None, :]).reshape(-1)
        gain = term[np.ix_(rows, cols)].reshape(
            target.size, target.size, source.size, source.size
        )
        choi = gain.transpose(0, 2, 1, 3).reshape(
            target.size * source.size, target.size * source.size
        )
        assert np.min(np.linalg.eigvalsh(choi)) >= -CHOI_ATOL


def test_states_are_positive():
    """At the fixed point every class state is a density matrix."""
    sup, rates = superoperators(TRANSFER_MODEL), transfer_on(TRANSFER_MODEL)
    point = _fixed_point(INTENSITY[-1], sup, rates)
    states = class_states(
        INTENSITY[-1], sup, rates._replace(transfer_field=point.field)
    )
    full = build_full_superoperators(BASIS)
    keep = polarisation_sector(BASIS, dict(full.axes))
    for x in states:
        rho = (V[:, keep] @ x).reshape(N, N)
        assert np.min(np.linalg.eigvalsh(rho)) >= -STATE_ATOL * np.trace(rho).real


def test_excitations_are_conserved():
    """At the fixed point the excitations the excited atoms hand over equal those the ground atoms take."""
    sup, rates = superoperators(TRANSFER_MODEL), transfer_on(TRANSFER_MODEL)
    n_f = 2
    excited_row = sup.trace_row - sup.transfer_rows[LINE][:n_f].sum(axis=0)
    point = _fixed_point(INTENSITY[-1], sup, rates)
    for field, balanced in ((point.field, True), (rates.transfer_field, False)):
        solved = rates._replace(transfer_field=field)
        states = class_states(INTENSITY[-1], sup, solved)
        _, coefficients = _transfer_coefficients(sup, LINE, solved)
        terms = np.asarray(sup.transfer[LINE])
        lost = np.tensordot(np.asarray(coefficients[:n_f]), terms[:n_f], axes=1)
        taken = np.tensordot(
            np.asarray(coefficients[n_f : 2 * n_f]), terms[n_f : 2 * n_f], axes=1
        )
        out = -MESH[1] @ (states @ (lost.T @ excited_row))
        into = MESH[1] @ (states @ (taken.T @ excited_row))
        assert out > 0
        assert (abs(out - into) <= BALANCE_RTOL * out) == balanced


def test_memory_zero_fall_shares():
    """At memory 0 an excited atom in any state falls into F = 1, 2 with shares (2F + 1) / (2(2I + 1))."""
    memory_zero = dataclasses.replace(TRANSFER_MODEL, memory=0.0)
    rows = transfer_rows(BASIS, LINE, V, memory_zero)
    excited = np.asarray(BASIS.excited[LINE])
    rng = np.random.default_rng(SEED)
    for _ in range(3):
        a = rng.normal(size=(excited.size,) * 2) + 1j * rng.normal(
            size=(excited.size,) * 2
        )
        block = a @ a.conj().T
        rho = np.zeros((N, N), dtype=complex)
        rho[np.ix_(excited, excited)] = block / np.trace(block)
        x = (W @ rho.reshape(-1)).real
        np.testing.assert_allclose(
            rows[2:] @ x, (3 / 8, 5 / 8), atol=SHARE_ATOL, rtol=0
        )


def test_ground_depolarisation_is_spin_exchange():
    """Randomising the ground electron (minus identity) is the spin-exchange term sup.ground_relaxation."""
    ground = np.asarray(BASIS.ground)
    spin = _to_rational(GROUND_J)
    coupling = electron_coupling(BASIS, ground, spin)
    tensors = spherical_tensors(spin, 1)
    randomise = functools.partial(
        electron_map,
        u_source=coupling,
        u_target=coupling,
        t_source=tensors,
        t_target=tensors,
        weight=0.0,
    )
    term = block_superoperator(N, ground, ground, randomise) - block_superoperator(
        N, ground, ground, np.asarray
    )
    full = build_full_superoperators(BASIS)
    assert np.max(np.abs(to_real(term, V, W) - full.ground_relaxation)) <= IDENTITY_ATOL


def test_dipole_factorises_in_coupling_order():
    """In the uncoupled basis of electron_coupling the pi dipole is 1_I x d_J (coupling order J then I)."""
    excited, ground = np.asarray(BASIS.excited[LINE]), np.asarray(BASIS.ground)
    u_e = electron_coupling(
        BASIS, excited, _to_rational(ISOTOPES[BASIS.isotope].lines[LINE].excited_j)
    )
    u_g = electron_coupling(BASIS, ground, _to_rational(GROUND_J))
    dipole = u_g.T @ BASIS.pi_dipole[LINE][np.ix_(ground, excited)] @ u_e
    blocks = dipole.reshape(4, 2, 4, 4)
    electron = blocks[0, :, 0, :]
    np.testing.assert_allclose(
        blocks, np.einsum("ij,ab->iajb", np.eye(4), electron), atol=OPERATOR_ATOL
    )
    assert np.max(np.abs(electron)) > 0


def two_level_superoperators(two_level):
    """Superoperators of the two-level atom with hand-built transfer terms.

    give takes rho_ee to rho_gg (coefficient g_0 P), take rho_gg to rho_ee (g_0 Y); the rows
    read rho_gg and rho_ee.
    """
    n = 2
    v, w = hermitian_maps(n)
    give, take = np.zeros((n * n, n * n)), np.zeros((n * n, n * n))
    give[0, 3], give[3, 3] = 1.0, -1.0  # rho_ee -> rho_gg
    take[3, 0], take[0, 0] = 1.0, -1.0  # rho_gg -> rho_ee
    terms = np.array([to_real(t.astype(complex), v, w) for t in (give, take)])
    rows = np.array([(np.diag(d).reshape(-1) @ v).real for d in ([1, 0], [0, 1])])
    base = build_superoperators(two_level)
    return dataclasses.replace(base, transfer={LINE: terms}, transfer_rows={LINE: rows})


def two_level_closed_form(two_level, sup, off, mesh):
    """Excited mean field f and each class's rho_ee of the two-level atom at TWO_LEVEL_INTENSITY.

    rho_ee(v) = (R_v + g_0 f) / (2 R_v + Gamma' + g_0 W) with Gamma' = Gamma + Gamma_t, W the
    sum of the weights, f = A / (1 - g_0 B), A = <R_v / (...)>, B = <1 / (...)>; R_v from the
    state without the transfer, rho_ee = R_v / (2 R_v + Gamma'). The terms touch no optical
    coherence, so R_v is unchanged.

    Args:
        two_level: The two-level basis.
        sup: Its superoperators (two_level_superoperators).
        off: Rates without the transfer; g_0 = TWO_LEVEL_TRANSFER Gamma.
        mesh: Doppler nodes and weights.
    """
    nodes, weights = mesh
    decay = two_level.decay_rate[LINE] + off.transit
    rabi = rabi_frequency(TWO_LEVEL_INTENSITY, two_level.reduced_dipole[LINE])
    plain = np.array(
        [
            class_state(
                rabi, detuning=-off.doppler_width * u, rates=off, sup=sup, line=LINE
            )[1]
            for u in nodes
        ]
    )
    pump = decay * plain / (1 - 2 * plain)
    g_0 = TWO_LEVEL_TRANSFER * two_level.decay_rate[LINE]
    denominator = 2 * pump + decay + g_0 * weights.sum()
    fraction = (weights @ (pump / denominator)) / (
        1 - g_0 * (weights @ (1 / denominator))
    )
    return fraction, (pump + g_0 * fraction) / denominator


def test_two_level_closed_form(two_level):
    """Two-level atom, hand-built terms: the fixed point and every class against the closed form."""
    sup = two_level_superoperators(two_level)
    off = collision_rates(two_level, LINE, T_OWNER, WAIST)._replace(
        transit=0.0, ground_relaxation=0.0
    )
    rates = off._replace(
        excitation_transfer=TWO_LEVEL_TRANSFER * two_level.decay_rate[LINE],
        transfer_field=dark_transfer_field(two_level),
    )
    nodes, weights = doppler_mesh(TWO_LEVEL_VELOCITIES)
    weights = weights / weights.sum()  # P_g + f = 1
    fraction, excited = two_level_closed_form(two_level, sup, off, (nodes, weights))
    kwargs = {"sup": sup, "line": LINE}
    point = transfer_fixed_point(
        TWO_LEVEL_INTENSITY,
        basis=two_level,
        delta=0.0,
        rates=rates,
        mesh=(jnp.asarray(nodes), jnp.asarray(weights)),
        **kwargs,
    )
    assert bool(point.converged)
    np.testing.assert_allclose(point.field[1, 0], fraction, rtol=CLOSED_FORM_RTOL)
    np.testing.assert_allclose(point.field[0, 0], 1 - fraction, rtol=CLOSED_FORM_RTOL)
    solved = rates._replace(transfer_field=point.field)
    rabi = rabi_frequency(TWO_LEVEL_INTENSITY, two_level.reduced_dipole[LINE])
    state = [
        class_state(rabi, detuning=-off.doppler_width * u, rates=solved, **kwargs)[1]
        for u in nodes
    ]
    np.testing.assert_allclose(state, excited, rtol=CLOSED_FORM_RTOL)


def two_level_radial_medium(two_level, monkeypatch):
    """The no-transport medium of the two-level radial checks, with its superoperators and rates (medium, sup, off)."""
    sup = two_level_superoperators(two_level)
    monkeypatch.setattr(pumping, "_superoperators", lambda basis: sup)
    local_rate = transit_rate()
    off = collision_rates(two_level, LINE, T_OWNER, WAIST)._replace(
        transit=local_rate, ground_relaxation=0.0
    )
    rates = off._replace(
        excitation_transfer=TWO_LEVEL_TRANSFER * two_level.decay_rate[LINE],
        transfer_field=dark_transfer_field(two_level),
    )
    table = build_pumping_table(
        T_OWNER,
        lab_detuning(two_level, ATOM_RESONANCE),
        basis=two_level,
        rates=rates,
        local_rate=local_rate,
        intensity_min=TWO_LEVEL_INTENSITY,
        intensity_max=TWO_LEVEL_TOP * TWO_LEVEL_INTENSITY,
        points_per_decade=1,
        n_velocity=TWO_LEVEL_VELOCITIES,
    )
    medium = nonlocal_medium(
        TWO_LEVEL_GRID, table, Transport(0.0, NO_TRANSPORT_RATE, CELL_RADIUS)
    )
    return medium, sup, off


@pytest.mark.parametrize("method", RADIAL_METHODS)
def test_two_level_radial_closed_form(two_level, monkeypatch, method):
    """A uniform beam on a radial grid without transport closes mu(r) on the two-level closed form.

    The table's Doppler weights are doppler_mesh's raw ones (W != 1), as the closed form allows.
    A second solve starts 50 % off the fixed point and must iterate back to the closed form.
    """
    medium, sup, off = two_level_radial_medium(two_level, monkeypatch)
    intensity = np.full(TWO_LEVEL_GRID.r.size, TWO_LEVEL_INTENSITY)
    chi, state = chi_map(medium, intensity, tolerance=EXACT_TOLERANCE, method=method)
    mesh = doppler_mesh(TWO_LEVEL_VELOCITIES)
    fraction, _ = two_level_closed_form(two_level, sup, off, mesh)
    assert state.transfer is not None
    np.testing.assert_allclose(
        state.transfer.field[:, 1, 0], fraction, rtol=RADIAL_CLOSED_FORM_RTOL
    )
    shifted = np.array(state.transfer.field)
    shifted[:, 1, 0] *= TWO_LEVEL_START_FACTOR
    shifted[:, 0, 0] -= (TWO_LEVEL_START_FACTOR - 1.0) * state.transfer.field[:, 1, 0]
    initial = state._replace(transfer=state.transfer._replace(field=shifted))
    chi_again, again = chi_map(
        medium, intensity, initial=initial, tolerance=EXACT_TOLERANCE, method=method
    )
    assert again.transfer.iterations > 1
    np.testing.assert_allclose(
        again.transfer.field[:, 1, 0], fraction, rtol=0, atol=RADIAL_ITERATED_ATOL
    )
    np.testing.assert_allclose(
        again.transfer.field[:, 0, 0],
        np.sum(mesh[1]) - fraction,
        rtol=0,
        atol=RADIAL_ITERATED_ATOL,
    )
    ratio = np.max(np.abs(chi_again - chi)) / np.max(np.abs(chi))
    assert ratio <= RADIAL_ITERATED_ATOL, ratio


@pytest.mark.parametrize("method", RADIAL_METHODS)
def test_transfer_start_predictor(two_level, monkeypatch, method):
    """The closure's start moves the prior field by the change of the local fixed point.

    a: the closed fields of a uniform beam at TWO_LEVEL_INTENSITY and at the table's top node.
    b: from a prior field PREDICTOR_OFFSET off its fixed point, _transfer_start gives the new
    fixed point plus that offset on the same nodes, and the new fixed point alone on other nodes.
    c: chi_map from the first state at the top intensity converges in one iteration to the second field.
    d: a prior whose field is the fixed point minus a known drift, with that drift recorded, starts on
    the fixed point: one solve, and the new drift is the known one; without the drift it iterates and records the same drift (the converged field's distance from the start without drift);
    restart() zeroes the drift and keeps the field.
    """
    medium, _, _ = two_level_radial_medium(two_level, monkeypatch)
    size = TWO_LEVEL_GRID.r.size
    top = np.full(size, TWO_LEVEL_TOP * TWO_LEVEL_INTENSITY)
    _, first = chi_map(
        medium,
        np.full(size, TWO_LEVEL_INTENSITY),
        tolerance=EXACT_TOLERANCE,
        method=method,
    )
    _, second = chi_map(medium, top, tolerance=EXACT_TOLERANCE, method=method)
    offset = np.zeros_like(first.transfer.field)
    offset[:, 1] = PREDICTOR_OFFSET
    offset[:, 0] = -PREDICTOR_OFFSET
    prior = first._replace(
        transfer=first.transfer._replace(field=first.transfer.field + offset)
    )
    kept = nonlocal_chi._transfer_start(
        medium.table,
        nonlocal_chi._transfer_prior(prior, second.transfer.radius),
        second.transfer.intensity,
    )[0]
    np.testing.assert_allclose(
        kept, second.transfer.field + offset, rtol=0, atol=RADIAL_ITERATED_ATOL
    )
    assert nonlocal_chi._transfer_prior(prior, 2 * second.transfer.radius) is None
    cold = nonlocal_chi._transfer_start(medium.table, None, second.transfer.intensity)[
        0
    ]
    np.testing.assert_allclose(
        cold, second.transfer.field, rtol=0, atol=RADIAL_ITERATED_ATOL
    )
    _, warm = chi_map(
        medium, top, initial=first, tolerance=EXACT_TOLERANCE, method=method
    )
    assert warm.transfer.iterations == 1
    np.testing.assert_allclose(
        warm.transfer.field,
        second.transfer.field,
        rtol=0,
        atol=RADIAL_ITERATED_ATOL,
    )
    assert not first.transfer.drift.any()
    drifted = second.transfer._replace(
        field=second.transfer.field - offset, drift=offset
    )
    _, extrapolated = chi_map(
        medium,
        top,
        initial=second._replace(transfer=drifted),
        tolerance=EXACT_TOLERANCE,
        method=method,
    )
    assert extrapolated.transfer.iterations == 1
    np.testing.assert_allclose(
        extrapolated.transfer.field,
        second.transfer.field,
        rtol=0,
        atol=RADIAL_ITERATED_ATOL,
    )
    np.testing.assert_allclose(
        extrapolated.transfer.drift, offset, rtol=0, atol=RADIAL_ITERATED_ATOL
    )
    still = drifted._replace(drift=np.zeros_like(offset))
    _, iterated = chi_map(
        medium,
        top,
        initial=second._replace(transfer=still),
        tolerance=EXACT_TOLERANCE,
        method=method,
    )
    assert iterated.transfer.iterations > 1
    np.testing.assert_allclose(
        iterated.transfer.drift, offset, rtol=0, atol=RADIAL_ITERATED_ATOL
    )
    restarted = second._replace(transfer=drifted).restart().transfer
    assert not restarted.drift.any()
    np.testing.assert_array_equal(restarted.field, drifted.field)


def test_table_dispatch_and_refusals():
    """build_chi_table uses the direct method with the transfer on and refuses what it cannot do."""
    on = collision_rates(BASIS, LINE, T_OWNER, WAIST, transfer=True)
    table = build_chi_table(
        T_OWNER,
        WAIST,
        DETUNING,
        basis=BASIS,
        rates=on,
        points_per_decade=1,
        n_velocity=N_VELOCITY,
    )
    assert table.method == "direct"
    with pytest.raises(NotImplementedError, match="trapping"):
        build_chi_table(
            T_OWNER, WAIST, DETUNING, basis=BASIS, rates=on, trapping_factor=0.5
        )
    hyperfine = build_basis("Rb87", (LINE,), "hyperfine")
    with pytest.raises(ValueError, match="excitation-transfer"):
        build_chi_table(T_OWNER, WAIST, DETUNING, basis=hyperfine, rates=on)
    with pytest.raises(NotImplementedError, match="isotopically pure"):
        collision_rates(
            BASIS, LINE, T_OWNER, WAIST, isotope_fraction=0.5, transfer=True
        )


# Calls of the functions that cannot model the transfer, by name; the guard fires before any
# compute, so every other argument only has to be valid enough to reach it.
GUARDED = {
    "build_trapped_table": lambda sup, rates: build_trapped_table(
        T_OWNER, DETUNING, basis=BASIS, rates=rates
    ),
    "emission_readout": lambda sup, rates: emission_readout(
        None, 0.0, sup=sup, line=LINE, detuning=0.0, rates=rates
    ),
    "advance": lambda sup, rates: advance(
        None, 0.0, 0.0, 0.0, sup=sup, line=LINE, detuning=0.0, rates=rates
    ),
    "reference_beam": lambda sup, rates: reference_beam(BASIS, LINE, 0.0, rates),
    "velocity_theta": lambda sup, rates: native.velocity_theta(DELTA, rates, MESH[0]),
    "pole_susceptibility": lambda sup, rates: native.pole_susceptibility(
        1.0, basis=BASIS, sup=sup, line=LINE, delta=DELTA, rates=rates, mesh=MESH
    ),
}
SWITCH_RATE = 1e8  # s^-1; any nonzero excitation_transfer with transfer_field None


@pytest.mark.parametrize("name", GUARDED)
def test_paths_without_transfer_raise(name):
    """Every path that cannot model the excitation transfer refuses rates that carry it."""
    sup = superoperators(TRANSFER_MODEL)
    with pytest.raises(NotImplementedError, match="excitation transfer"):
        GUARDED[name](sup, transfer_on(TRANSFER_MODEL))


def test_rates_without_field_are_refused():
    """A transfer rate with transfer_field None would be ignored: build_chi_table refuses it."""
    check_transfer_switch(RATES)
    with pytest.raises(ValueError, match="transfer_field"):
        build_chi_table(
            T_OWNER,
            WAIST,
            DETUNING,
            basis=BASIS,
            rates=RATES._replace(excitation_transfer=SWITCH_RATE),
            points_per_decade=1,
            n_velocity=N_VELOCITY,
        )


def test_transfer_fixed_point_step_limit(monkeypatch):
    """A fixed point that does not converge in TRANSFER_MAX_STEPS raises RuntimeError."""
    monkeypatch.setattr("alkalichi.susceptibility.TRANSFER_MAX_STEPS", 2)
    on = collision_rates(BASIS, LINE, T_OWNER, WAIST, transfer=True)
    with pytest.raises(RuntimeError):
        build_chi_table(
            T_OWNER,
            WAIST,
            DETUNING,
            basis=BASIS,
            rates=on,
            points_per_decade=1,
            n_velocity=N_VELOCITY,
        )
