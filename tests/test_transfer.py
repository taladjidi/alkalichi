"""Checks of the resonant excitation transfer: kernel, operators, closed forms, fixed point and pinned ratios."""

import dataclasses
import functools
import math
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import (
    closures,
    native,
    pumping,
)
from alkalichi.ballistic import radial_grid
from alkalichi.basis import build_basis
from alkalichi.constants import (
    CELL_RADIUS,
    GROUND_J,
    ISOTOPES,
    SELF_BROADENING_PREFACTOR,
    TRANSFER_KERNEL_FILE,
    TRANSFER_REFERENCE_TEMPERATURE,
    TRANSFER_TEMPERATURE_RANGE,
)
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import (
    TransferKernel,
    build_full_superoperators,
    build_superoperators,
    ground_projectors,
    hermitian_maps,
    load_transfer_kernel,
    polarisation_sector,
    to_real,
    transfer_kernel_complex,
    transfer_levels,
    transfer_projectors,
)
from alkalichi.nonlocal_chi import (
    chi_map,
    nonlocal_medium,
)
from alkalichi.pumping import build_pumping_table, build_trapped_table
from alkalichi.rates import transfer_rates
from alkalichi.reference import reference_beam
from alkalichi.slab import (
    Transport,
)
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
from transfer_reference import (
    electron_coupling,
    spherical_tensors,
    sudden_liouvillian,
    to_rational,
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
# section p_unit (sudden), the parametrised sudden model of tests/transfer_reference.py
SUDDEN_RATIOS = (1.1178, 1.0622, 0.8240, 0.6581)
SUDDEN_RATIO_ATOL = 2e-4  # the sudden kernel (41 nodes) against SUDDEN_RATIOS (the model, 801 nodes), the kernel being the model within SUDDEN_ATOL; measured 8.1e-5
KERNEL_RATIOS = (
    1.16308151,
    1.11931015,
    0.91633096,
    0.75491530,
)  # the package kernel at T_OWNER (collision_rates(..., transfer=True)), 41 nodes; measured M3 Max, 2026-12-17
KERNEL_RATIO_ATOL = 1e-7  # regression pin: 10 x the 8th decimal pinned
SUDDEN_KERNEL = (
    pathlib.Path(__file__).parent / "data" / "rb87_d2_transfer_kernel_sudden.npz"
)  # kernel_analyse.py sudden of sudden40.npz
THERMAL_KERNEL = (
    pathlib.Path(__file__).parent / "data" / "rb87_d2_transfer_kernel_thermal.npz"
)  # kernel_analyse.py thermal: the unfitted Maxwell average at 300, 333.15 and 500 K
THERMAL_RTOL = 2.5e-4  # max |package - unfitted| over the unfitted max per partner level, all entries; measured 1.1e-4 (300 K), 6.0e-5 (333.15 K), 9.3e-5 (500 K), the fit's 1.2e-4 (kernel_analyse.py thermal, 2026-12-17)
SUDDEN_FWHM = 9.2326  # N gamma lambdabar^3; Carrington FWHM of the sudden kernel, out_d2_100.txt: the old model's unit
SUDDEN_ATOL = 1e-3  # max |L_kernel - L_model| over max |L_model| off the ground F = 1 / F = 2 coherences; the model's constants have 3 decimals; measured 8.2e-4
# docs/research/checks/excitation_transfer/full.json, section defect, in N gamma lambdabar^3
ENGINE_OBSERVABLES = {
    "k[1->1]": 1.6359878370686243,
    "k[1->2]": 1.5830099638248998,
    "k[2->1]": 0.9498059782949355,
    "k[2->2]": 2.632572295090239,
    "total": 3.446110596200805,
    "el_FB_change": 0.487801219182033,
    "elastic_1": 1.31692023527319,
    "elastic_2": 1.6564720634878505,
    "elastic_3": 1.9779801564116912,
    "memory_down": 0.406370584196236,
    "ground_depol": 1.43570314287919,
}
ENGINE_RTOL = 1e-3  # kernel at T_OWNER (dense Maxwell average, kernel_analyse.py fit) against full.json (Gauss-Laguerre 48); measured 3.7e-4 (k[2->2])
WEAK_INTENSITY = 1e-3  # W/m^2; linear response
WEAK_RTOL = 1e-9  # |chi on - chi off| / |chi off| at WEAK_INTENSITY; measured 3.1e-10
TRACE_RTOL = 1e-9  # trace leak of a term over its largest element (the engine's trace conservation, kernel_analyse.py check: 4e-11); measured 4.0e-11
SECTOR_ATOL = 1e-14  # delta-m = 0 sector leak per unit rate; measured 0
CHOI_RTOL = (
    1e-9  # smallest Choi eigenvalue of a gain map over its largest; measured -4.5e-16
)
STATE_ATOL = (
    1e-12  # smallest eigenvalue of a class state over its trace; measured +5.5e-4
)
BALANCE_RTOL = 1e-9  # |lost - taken| / lost at the fixed point, the kernel's trace leak (TRACE_RTOL); measured 4.0e-11 (1 at the dark field)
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
RADIAL_FIELD_PER_CHANGE = 2.0  # 1 / (1 - L) of the two-level closure map (L = 0.5): field error over the closure's last change, measured 1.98-2.0 native and jax at start shifts 1e-3 and 0.5 (M3 Max, 2026-12-17)
RADIAL_CHI_PER_FIELD = 2.0  # max |chi - chi*| / max |chi| per unit field error of the two-level closure, measured 1.977 native and jax (M3 Max, 2026-12-17)
RADIAL_ITERATED_ATOL = (
    RADIAL_FIELD_PER_CHANGE * closures.TRANSFER_CLOSURE_SHARE * EXACT_TOLERANCE
)  # per atom; a closure stopped at the largest change it accepts (CI measured 7.4e-11 field, 1.47e-10 chi)
RADIAL_ITERATED_RTOL = (
    RADIAL_CHI_PER_FIELD * RADIAL_ITERATED_ATOL
)  # chi of that closure against the cold one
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


def sudden_kernel() -> TransferKernel:
    """The kernel without the partner's ground hyperfine splitting (SUDDEN_KERNEL)."""
    return load_transfer_kernel(SUDDEN_KERNEL)


KERNELS = {"package": load_transfer_kernel, "sudden": sudden_kernel}


@functools.cache
def superoperators(kernel: str):
    """build_superoperators with the named kernel (KERNELS), built once."""
    return build_superoperators(BASIS, transfer_kernel=KERNELS[kernel]())


@functools.cache
def full_superoperators(kernel: str):
    """build_full_superoperators with the named kernel (KERNELS), built once."""
    return build_full_superoperators(BASIS, transfer_kernel=KERNELS[kernel]())


def transfer_on(kernel: str) -> Rates:
    """RATES with the transfer on: the package kernel at T_OWNER, or the sudden one at the old model's scale Gamma_self / SUDDEN_FWHM."""
    on = collision_rates(BASIS, LINE, T_OWNER, WAIST, transfer=True)
    match kernel:
        case "package":
            return on
        case "sudden":
            scale = RATES.self_broadening / SUDDEN_FWHM
            return on._replace(transfer_rates=jnp.array([scale, 0.0, 0.0]))
        case _:
            raise ValueError(f"unknown kernel {kernel!r}")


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


def nonlinear_ratios(kernel: str, rates: Rates | None = None) -> np.ndarray:
    """Re chi_NL at INTENSITY with the transfer of the named kernel (rates: transfer_on by default) over Re chi_NL without."""
    sup = superoperators(kernel)
    on = transfer_on(kernel) if rates is None else rates
    off = on._replace(transfer_rates=0.0, transfer_field=None)
    off_zero = complex(linear_susceptibility(**solve(sup, off)))
    on_zero = complex(linear_susceptibility(**solve(sup, on)))
    out = []
    for intensity in INTENSITY:
        point = _fixed_point(intensity, sup, on)
        assert bool(point.converged)
        chi_on = complex(_chi(intensity, sup, on._replace(transfer_field=point.field)))
        chi_off = complex(_chi(intensity, sup, off))
        out.append((chi_on - on_zero).real / (chi_off - off_zero).real)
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
    sup = superoperators("package")
    zero = RATES._replace(transfer_field=dark_transfer_field(BASIS, LINE))
    rabi = rabi_frequency(1e5, BASIS.reduced_dipole[LINE])
    args = (sup, LINE, DELTA, rabi, RATES.self_broadening, RATES.transit)
    plain = assemble_liouvillian(*args, RATES.ground_relaxation)
    coefficients = _transfer_coefficients(sup, LINE, zero)
    added = assemble_liouvillian(*args, RATES.ground_relaxation, transfer=coefficients)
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


def test_transfer_rates_scale_and_range():
    """At the reference temperature the rates are N gamma lambdabar^3 = Gamma_self / (2 pi beta_D2) on c_0 alone; outside the fit's range they raise."""
    rates = collision_rates(BASIS, LINE, T_OWNER, WAIST, transfer=True)
    unit = RATES.self_broadening / (2 * math.pi * SELF_BROADENING_PREFACTOR[LINE])
    np.testing.assert_allclose(rates.transfer_rates, [unit, 0.0, 0.0], rtol=1e-12)
    low, high = TRANSFER_TEMPERATURE_RANGE
    for temperature in (low - 1.0, high + 1.0):
        with pytest.raises(ValueError, match="fitted over"):
            collision_rates(BASIS, LINE, temperature, WAIST, transfer=True)
    other = transfer_rates("Rb87", "D1", T_OWNER, RATES.density)
    np.testing.assert_array_equal(other, np.zeros(3))


def test_sudden_kernel_is_the_parametrised_model():
    """The sudden kernel at Gamma_self / SUDDEN_FWHM is the old sudden model's L, partners in physical states, off the ground F = 1 / F = 2 coherences."""
    terms = transfer_kernel_complex(BASIS, LINE, sudden_kernel())
    rng = np.random.default_rng(SEED)
    ground, excited = rng.random(2), rng.random(4)
    kernel = np.tensordot(np.concatenate([ground, excited]), terms[:6], axes=1)
    model = sudden_liouvillian(BASIS, LINE, ground, excited)
    labels, members = BASIS.labels, np.asarray(BASIS.ground)
    cross = np.zeros((N, N), bool)
    cross[np.ix_(members, members)] = [
        [labels[i].f != labels[j].f for j in members] for i in members
    ]
    keep = ~cross.reshape(-1)
    gap = np.max(np.abs(kernel / SUDDEN_FWHM - model)[np.ix_(keep, keep)])
    assert gap <= SUDDEN_ATOL * np.max(np.abs(model[np.ix_(keep, keep)])), gap


def test_sudden_ratios():
    """The sudden kernel at the old model's scale: the Re chi_NL ratios of the independent check."""
    np.testing.assert_allclose(
        nonlinear_ratios("sudden"), SUDDEN_RATIOS, atol=SUDDEN_RATIO_ATOL, rtol=0
    )


def test_kernel_ratios():
    """The package kernel at T_OWNER (the default of collision_rates(..., transfer=True)): pinned Re chi_NL ratios."""
    np.testing.assert_allclose(
        nonlinear_ratios("package"), KERNEL_RATIOS, atol=KERNEL_RATIO_ATOL, rtol=0
    )


def test_weak_field_is_linear():
    """The linear response has no excited atom: chi(0) is the same, chi(I -> 0) within WEAK_RTOL."""
    sup, rates = superoperators("package"), transfer_on("package")
    np.testing.assert_array_equal(
        complex(linear_susceptibility(**solve(sup, rates))),
        complex(linear_susceptibility(**solve(sup, RATES))),
    )
    point = _fixed_point(WEAK_INTENSITY, sup, rates)
    on = complex(_chi(WEAK_INTENSITY, sup, rates._replace(transfer_field=point.field)))
    off = complex(_chi(WEAK_INTENSITY, sup, RATES))
    assert abs(on - off) <= WEAK_RTOL * abs(off)


@pytest.mark.parametrize("kernel", KERNELS)
def test_terms_conserve_trace_and_sector(kernel):
    """Every term per unit rate conserves the trace, stays in the delta-m = 0 sector and is real."""
    full = full_superoperators(kernel)
    terms = full.transfer[LINE]
    keep = polarisation_sector(BASIS, dict(full.axes))
    leave = np.setdiff1d(np.arange(N * N), keep)
    assert terms.shape == (3 * len(transfer_levels(BASIS, LINE)), N * N, N * N)
    assert np.max(np.abs(full.trace_row @ terms)) <= TRACE_RTOL * np.max(np.abs(terms))
    assert np.max(np.abs(terms[:, leave][:, :, keep])) <= SECTOR_ATOL


def _manifold_block(
    term: np.ndarray, target: np.ndarray, source: np.ndarray
) -> np.ndarray:
    """The Choi matrix of the part of a complex superoperator from the block rho[source, source] to rho[target, target]."""
    rows = (target[:, None] * N + target[None, :]).reshape(-1)
    cols = (source[:, None] * N + source[None, :]).reshape(-1)
    gain = term[np.ix_(rows, cols)].reshape(
        target.size, target.size, source.size, source.size
    )
    return gain.transpose(0, 2, 1, 3).reshape(target.size * source.size, -1)


@pytest.mark.parametrize("kernel", KERNELS)
def test_gain_maps_are_completely_positive(kernel):
    """A ground partner's map from the excited block to the ground one, and an excited partner's back, have a positive Choi matrix."""
    terms = transfer_kernel_complex(BASIS, LINE, KERNELS[kernel]())
    excited, ground = np.asarray(BASIS.excited[LINE]), np.asarray(BASIS.ground)
    for (manifold, _), term in zip(transfer_levels(BASIS, LINE), terms, strict=False):
        source, target = (excited, ground) if manifold == 0 else (ground, excited)
        choi = _manifold_block(term, target, source)
        values = np.linalg.eigvalsh(choi)
        assert values.min() >= -CHOI_RTOL * values.max()


def test_states_are_positive():
    """At the fixed point every class state is a density matrix."""
    sup, rates = superoperators("package"), transfer_on("package")
    point = _fixed_point(INTENSITY[-1], sup, rates)
    states = class_states(
        INTENSITY[-1], sup, rates._replace(transfer_field=point.field)
    )
    keep = polarisation_sector(BASIS, dict(full_superoperators("package").axes))
    for x in states:
        rho = (V[:, keep] @ x).reshape(N, N)
        assert np.min(np.linalg.eigvalsh(rho)) >= -STATE_ATOL * np.trace(rho).real


def test_excitations_are_conserved():
    """At the fixed point the excitations the excited atoms hand to ground partners equal those the ground atoms take from excited ones."""
    sup, rates = superoperators("package"), transfer_on("package")
    n_ground = len(ground_projectors(BASIS))
    n_levels = len(transfer_levels(BASIS, LINE))
    excited_row = sup.trace_row - sup.transfer_rows[LINE][:n_ground].sum(axis=0)
    partner = np.arange(sup.transfer[LINE].shape[0]) % n_levels
    point = _fixed_point(INTENSITY[-1], sup, rates)
    for field, balanced in ((point.field, True), (rates.transfer_field, False)):
        solved = rates._replace(transfer_field=field)
        states = class_states(INTENSITY[-1], sup, solved)
        coefficients = np.asarray(_transfer_coefficients(sup, LINE, solved))
        terms = np.asarray(sup.transfer[LINE])
        by_ground = partner < n_ground
        lost = np.tensordot(coefficients[by_ground], terms[by_ground], axes=1)
        taken = np.tensordot(coefficients[~by_ground], terms[~by_ground], axes=1)
        out = -MESH[1] @ (states @ (lost.T @ excited_row))
        into = MESH[1] @ (states @ (taken.T @ excited_row))
        assert out > 0
        assert (abs(out - into) <= BALANCE_RTOL * out) == balanced


def _electron_tensors(manifold: np.ndarray, spin, rank: int) -> np.ndarray:
    """T^k_q(J) x 1_I on a whole manifold of BASIS embedded in vec(rho), (2k+1, N*N), orthonormal over the electron."""
    coupling = electron_coupling(BASIS, manifold, spin)
    nuclear = coupling.shape[1] // int(2 * spin + 1)
    out = np.zeros((2 * rank + 1, N, N))
    for q, tensor in enumerate(spherical_tensors(spin, rank)):
        out[q][np.ix_(manifold, manifold)] = (
            coupling @ np.kron(np.eye(nuclear), tensor) @ coupling.T
        )
    return out.reshape(2 * rank + 1, -1)


def _channel(term: np.ndarray, source: np.ndarray, target: np.ndarray) -> float:
    """sum_q <<T_q(target)| term |T_q(source)>> over (2k+1)(2I+1): obs.multipole_channels' rate of one electron multipole."""
    nuclear = 2 * ISOTOPES[BASIS.isotope].nuclear_spin + 1
    return float(np.einsum("qa,ab,qb->", target.conj(), term, source).real) / (
        len(source) * float(nuclear)
    )


def engine_observables(terms: np.ndarray) -> dict[str, float]:
    """The full.json quantities of the power-0 terms of a kernel in BASIS, in N gamma lambdabar^3."""
    levels = transfer_levels(BASIS, LINE)
    vec = [np.asarray(p, float).reshape(-1) for p in transfer_projectors(BASIS, LINE)]
    ground, excited = np.asarray(BASIS.ground), np.asarray(BASIS.excited[LINE])
    size = {0: ground.size, 1: excited.size}
    shares = [(2 * f + 1) / size[m] for m, f in levels]
    isotropic_excited = (
        sum(vec[i] for i, (m, _) in enumerate(levels) if m == 1) / excited.size
    )
    out = {}
    for b in (0, 1):
        for a in (0, 1):
            out[f"k[{b + 1}->{a + 1}]"] = float(
                (vec[a] @ terms[b] @ isotropic_excited).real
            )
    out["total"] = sum(
        shares[b] * out[f"k[{b + 1}->{a + 1}]"] for b in (0, 1) for a in (0, 1)
    )
    by_excited = sum(shares[i] * terms[i] for i, (m, _) in enumerate(levels) if m == 1)
    by_ground = sum(shares[i] * terms[i] for i, (m, _) in enumerate(levels) if m == 0)
    out["el_FB_change"] = float(
        (vec[1] @ by_excited @ vec[0] + vec[0] @ by_excited @ vec[1]).real / size[0]
    )
    j_excited = to_rational(ISOTOPES[BASIS.isotope].lines[LINE].excited_j)
    j_ground = to_rational(GROUND_J)
    excited_rates = [
        -_channel(by_ground, t, t)
        for t in (_electron_tensors(excited, j_excited, k) for k in range(4))
    ]
    for k in (1, 2, 3):
        out[f"elastic_{k}"] = excited_rates[k] - excited_rates[0]
    falls = [
        _channel(
            by_ground,
            _electron_tensors(excited, j_excited, k),
            _electron_tensors(ground, j_ground, k),
        )
        for k in (0, 1)
    ]
    out["memory_down"] = falls[1] / falls[0]
    ground_rates = [
        -_channel(by_excited, t, t)
        for t in (_electron_tensors(ground, j_ground, k) for k in (0, 1))
    ]
    out["ground_depol"] = ground_rates[1] - ground_rates[0]
    return out


def test_kernel_reproduces_the_engine():
    """The package kernel at T_OWNER in alkalichi's basis gives the engine's full.json observables (defect section)."""
    terms = transfer_kernel_complex(BASIS, LINE, load_transfer_kernel())
    got = engine_observables(terms[: len(transfer_levels(BASIS, LINE))])
    for key, expected in ENGINE_OBSERVABLES.items():
        assert abs(got[key] - expected) <= ENGINE_RTOL * abs(expected), (key, got[key])


def two_level_superoperators(two_level):
    """Superoperators of the two-level atom with hand-built transfer terms.

    give takes rho_ee to rho_gg (coefficient g_0 P_g), take rho_gg to rho_ee (g_0 P_e); the
    powers 1, 2 of ln(T / T_ref) are zero; the rows read rho_gg and rho_ee.
    """
    n = 2
    v, w = hermitian_maps(n)
    give, take = np.zeros((n * n, n * n)), np.zeros((n * n, n * n))
    give[0, 3], give[3, 3] = 1.0, -1.0  # rho_ee -> rho_gg
    take[3, 0], take[0, 0] = 1.0, -1.0  # rho_gg -> rho_ee
    zero = np.zeros_like(give)
    terms = np.array(
        [to_real(t.astype(complex), v, w) for t in (give, take) + (zero,) * 4]
    )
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
        transfer_rates=jnp.array(
            [TWO_LEVEL_TRANSFER * two_level.decay_rate[LINE], 0.0, 0.0]
        ),
        transfer_field=dark_transfer_field(two_level, LINE),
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
    np.testing.assert_allclose(point.field[1], fraction, rtol=CLOSED_FORM_RTOL)
    np.testing.assert_allclose(point.field[0], 1 - fraction, rtol=CLOSED_FORM_RTOL)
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
    monkeypatch.setattr(
        pumping, "_superoperators", lambda basis, fine_structure=False: sup
    )
    local_rate = transit_rate()
    off = collision_rates(two_level, LINE, T_OWNER, WAIST)._replace(
        transit=local_rate, ground_relaxation=0.0
    )
    rates = off._replace(
        transfer_rates=jnp.array(
            [TWO_LEVEL_TRANSFER * two_level.decay_rate[LINE], 0.0, 0.0]
        ),
        transfer_field=dark_transfer_field(two_level, LINE),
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
        state.transfer.field[:, 1], fraction, rtol=RADIAL_CLOSED_FORM_RTOL
    )
    shifted = np.array(state.transfer.field)
    shifted[:, 1] *= TWO_LEVEL_START_FACTOR
    shifted[:, 0] -= (TWO_LEVEL_START_FACTOR - 1.0) * state.transfer.field[:, 1]
    initial = state._replace(transfer=state.transfer._replace(field=shifted))
    chi_again, again = chi_map(
        medium, intensity, initial=initial, tolerance=EXACT_TOLERANCE, method=method
    )
    assert again.transfer.iterations > 1
    np.testing.assert_allclose(
        again.transfer.field[:, 1], fraction, rtol=0, atol=RADIAL_ITERATED_ATOL
    )
    np.testing.assert_allclose(
        again.transfer.field[:, 0],
        np.sum(mesh[1]) - fraction,
        rtol=0,
        atol=RADIAL_ITERATED_ATOL,
    )
    ratio = np.max(np.abs(chi_again - chi)) / np.max(np.abs(chi))
    assert ratio <= RADIAL_ITERATED_RTOL, ratio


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
    kept = closures._transfer_start(
        medium.table,
        closures._transfer_prior(prior, second.transfer.radius),
        second.transfer.intensity,
    )[0]
    np.testing.assert_allclose(
        kept, second.transfer.field + offset, rtol=0, atol=RADIAL_ITERATED_ATOL
    )
    assert closures._transfer_prior(prior, 2 * second.transfer.radius) is None
    cold = closures._transfer_start(medium.table, None, second.transfer.intensity)[0]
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
SWITCH_RATE = 1e8  # s^-1; any nonzero transfer_rates with transfer_field None


@pytest.mark.parametrize("name", GUARDED)
def test_paths_without_transfer_raise(name):
    """Every path that cannot model the excitation transfer refuses rates that carry it."""
    sup = superoperators("package")
    with pytest.raises(NotImplementedError, match="excitation transfer"):
        GUARDED[name](sup, transfer_on("package"))


def test_rates_without_field_are_refused():
    """A transfer rate with transfer_field None would be ignored: build_chi_table refuses it."""
    check_transfer_switch(RATES)
    with pytest.raises(ValueError, match="transfer_field"):
        build_chi_table(
            T_OWNER,
            WAIST,
            DETUNING,
            basis=BASIS,
            rates=RATES._replace(transfer_rates=SWITCH_RATE),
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


def thermal_terms(temperature: float) -> tuple[np.ndarray, np.ndarray]:
    """(package, unfitted) superoperators of the kernel per partner level at temperature, in N gamma lambdabar^3.

    The package's are summed with the weights of rates.transfer_rates (x^j), as _transfer_coefficients does.
    """
    n_levels = len(transfer_levels(BASIS, LINE))
    weights = np.asarray(transfer_rates("Rb87", LINE, temperature, 1.0))
    package = transfer_kernel_complex(BASIS, LINE, load_transfer_kernel())
    package = np.tensordot(weights, package.reshape(3, n_levels, *package.shape[1:]), 1)
    with np.load(THERMAL_KERNEL) as data:
        temperatures, thermal = data["temperatures"], data["thermal"]
        shape = TransferKernel(
            data["levels"], data["pairs"], data["entries"], np.zeros_like(thermal[:1])
        )
    row = int(np.argmin(np.abs(temperatures - temperature)))
    reference = transfer_kernel_complex(
        BASIS,
        LINE,
        shape._replace(
            coefficients=np.stack([thermal[row], 0 * thermal[row], 0 * thermal[row]])
        ),
    )[:n_levels]
    return package, weights[0] * reference


def thermal_error(temperature: float) -> float:
    """Max over partner levels of max |package - unfitted| over the unfitted max, at temperature."""
    package, reference = thermal_terms(temperature)
    return max(
        np.abs(a - b).max() / np.abs(b).max()
        for a, b in zip(package, reference, strict=True)
    )


@pytest.mark.parametrize("temperature", [300.0, 333.15, 500.0])
def test_kernel_temperature_dependence(temperature):
    """The package kernel's c_0 + x c_1 + x^2 c_2 at T matches the unfitted Maxwell average (c_1, c_2, sign of x, power order)."""
    error = thermal_error(temperature)
    assert error < THERMAL_RTOL


def test_kernel_file_temperatures():
    """The package kernel file's fit reference and range are the constants rates.py uses."""
    with np.load(
        pathlib.Path(__file__).parents[1] / "alkalichi" / "data" / TRANSFER_KERNEL_FILE
    ) as data:
        assert float(data["reference_temperature"]) == TRANSFER_REFERENCE_TEMPERATURE
        assert tuple(data["temperature_range"]) == TRANSFER_TEMPERATURE_RANGE
