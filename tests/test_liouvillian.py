"""Checks of the real superoperators: Hermitian maps, conservation laws and spin exchange."""

import numpy as np
import pytest
from alkalichi import liouvillian
from alkalichi.basis import build_basis
from alkalichi.liouvillian import (
    _absorption_jumps,
    _axis_superoperators,
    build_full_superoperators,
    build_superoperators,
    component_readouts,
    component_transfer,
    delta_m_sector,
    dissipator,
    electron_spin_operators,
    ground_projectors,
    half_turn_sector,
    hermitian_maps,
    load_transfer_kernel,
    spin_exchange_complex,
    trapping_complex,
)

CONFIGS = [
    (isotope, lines)
    for isotope in ("Rb87", "Rb85")
    for lines in (("D1",), ("D2",), ("D1", "D2"))
]
INVARIANT_CASES = [(isotope, lines, "hyperfine") for isotope, lines in CONFIGS] + [
    ("Rb87", ("D2",), "zeeman")
]
TRACE_ATOL = 1e-9  # relative; trace conservation of each part
THERMAL_ATOL = 1e-15  # absolute; ground relaxation annihilates the thermal state
SPIN_EXCHANGE_CASES = [
    ("Rb87", 5 / 8),
    ("Rb85", 2 / 3),
]  # coherence factors; notes/research/collisions.md
RATE_ATOL = 1e-15  # absolute; spin-exchange rate checks
STIMULATED_RATIO = {
    "D1": 1.0,
    "D2": 0.5,
}  # g_g / g_e = (2J + 1) / (2J' + 1): stimulated-emission rate of an excited sublevel per unit R_trap
# S_FF', Rb87 D2 relative hyperfine transition strengths (Steck Rb87 Table 8,
# https://steck.us/alkalidata/rubidium87numbers.pdf#page=20); 0 for F -> F' not allowed.
D2_STRENGTH = {
    (2, 3): 7 / 10,
    (2, 2): 1 / 4,
    (2, 1): 1 / 20,
    (1, 2): 5 / 12,
    (1, 1): 5 / 12,
    (1, 0): 1 / 6,
}
D2_J_RATIO = 4 / 2  # (2J' + 1) / (2J + 1) of D2
EMISSION_ATOL = 1e-14  # absolute, per unit Gamma; branching ratios of the emission rows
TRAPPING_ATOL = (
    1e-14  # absolute, per unit R_trap; measured max 4.4e-16 (Rb87 D2 Zeeman)
)
TRANSFER_ATOL = (
    1e-14  # absolute, probability; C vs Steck, row sums, balance; measured max 1.4e-16
)
READOUT_ATOL = 1e-14  # absolute, units of <J||er||J'>; rows vs readout and direct sum; measured 0, 1.7e-16
RANDOM_SEED = 0  # random density matrix of the readout check
ENTRY_FLOOR = (
    1e-10  # relative to a term's scale; between rounding residues and true couplings
)


def _parts(sup, line):
    """Superoperator parts that must conserve the trace."""
    return [
        sup.constant,
        sup.detuning[line],
        sup.rabi[line],
        sup.self_broadening[line],
        sup.ground_relaxation,
        *sup.trapping[line],
    ]


def test_hermitian_maps_are_inverse():
    v, w = hermitian_maps(4)
    np.testing.assert_allclose((w @ v).toarray(), np.eye(16), atol=1e-15)


def _real_terms(sup):
    """Every real superoperator matrix of sup, the transfer terms included."""
    terms = [sup.constant, sup.transit, sup.ground_relaxation]
    for group in (sup.detuning, sup.rabi, sup.self_broadening):
        terms += group.values()
    for stacks in (sup.trapping, sup.transfer):
        terms += [term for stack in stacks.values() for term in stack]
    return [np.asarray(term) for term in terms]


def test_real_terms_hold_no_rounding_residues(monkeypatch):
    basis = build_basis("Rb87", ("D1", "D2"), "zeeman")
    kept = _real_terms(build_superoperators(basis))
    monkeypatch.setattr(liouvillian, "NOISE_RTOL", 0.0)
    raw = _real_terms(build_superoperators(basis))
    for term, unthresholded in zip(kept, raw, strict=True):
        scale = max(1.0, float(np.max(np.abs(unthresholded))))
        np.testing.assert_array_equal(
            term != 0, np.abs(unthresholded) > ENTRY_FLOOR * scale
        )


@pytest.mark.parametrize(("isotope", "lines", "resolution"), INVARIANT_CASES)
def test_trace_and_thermal_invariants(isotope, lines, resolution):
    basis = build_basis(isotope, lines, resolution)
    sup = build_superoperators(basis)
    for line in lines:
        for part in _parts(sup, line):
            bound = TRACE_ATOL * max(1.0, float(np.max(np.abs(part))))
            assert np.max(np.abs(sup.trace_row @ part)) < bound
    np.testing.assert_allclose(sup.trace_row @ sup.transit, -sup.trace_row, atol=1e-15)
    assert np.max(np.abs(sup.ground_relaxation @ sup.thermal)) < THERMAL_ATOL
    assert sup.trace_row @ sup.thermal == pytest.approx(1, rel=1e-15)


def test_self_broadening_halves_on_optical_coherences():
    basis = build_basis("Rb87", ("D2",), "hyperfine")
    sup = build_superoperators(basis)
    matrix = sup.self_broadening["D2"]
    assert np.count_nonzero(matrix - np.diag(np.diag(matrix))) == 0
    diagonal = np.diag(matrix)
    assert set(np.round(diagonal, 12)) <= {-0.5, 0.0}
    assert np.count_nonzero(diagonal) == 2 * 2 * 4


@pytest.mark.parametrize(("isotope", "factor"), SPIN_EXCHANGE_CASES)
def test_ground_relaxation_rates(isotope, factor):
    basis = build_basis(isotope, ("D2",), "hyperfine")
    sup = build_superoperators(basis)
    n = basis.energy.size
    ground_relax = sup.ground_relaxation
    populations = np.zeros(n * n)
    populations[0], populations[1] = 1.0, -1.0
    np.testing.assert_allclose(ground_relax @ populations, -populations, atol=RATE_ATOL)
    coherence = np.zeros(n * n)
    coherence[n] = 1.0
    np.testing.assert_allclose(
        ground_relax @ coherence, -factor * coherence, atol=RATE_ATOL
    )


ZERO_EIGENVALUE_ATOL = 1e-12  # absolute; spin-exchange eigenvalues on the ground block
SPIN_EXCHANGE_PROJECTOR_CASES = [
    ("Rb87", 16),  # (2I+1)^2 zero eigenvalues for I = 3/2
    ("Rb85", 36),  # (2I+1)^2 zero eigenvalues for I = 5/2
]
SECULAR_COHERENCE_RATES = [
    5 / 8,
    13 / 16,
    15 / 16,
]  # notes/research/collisions.md; measured for 13/16, 15/16
VECTOR_COMMUTATOR = {
    "D1": -4 / 3,
    "D2": 2 / 3,
}  # i [d_x, d_y] = c S_z on the ground block, units of <J||er||J'>^2; opposite signs as in the vector light shift, where D1 and D2 cancel far from both lines; measured -1.333333 and 0.666667 for Rb85 and Rb87 (2026-12-16)
VECTOR_ATOL = (
    1e-14  # absolute, units of <J||er||J'>^2; measured residual 6e-16 of the norm
)
SECTOR_CASES = [
    ("Rb87", ("D2",), 106),
    ("Rb85", ("D2",), 178),
    ("Rb87", ("D1", "D2"), 196),
]

HALF_TURN_CASES = [  # atom axes of each line
    ("Rb87", ("D2",), {"D2": "x"}, 288),
    ("Rb85", ("D2",), {"D2": "y"}, 648),
    ("Rb87", ("D1", "D2"), {"D2": "z", "D1": "x"}, 512),
    ("Rb87", ("D1", "D2"), {"D2": "x", "D1": "y"}, 512),
]  # sizes measured; n^2 / 2 for these bases (n^2 = 576, 1296, 1024)


def _ground_pair_indices(basis):
    """Flat indices a*n+b of the ground-ground block of a row-major vec."""
    n = basis.energy.size
    return np.array([a * n + b for a in basis.ground for b in basis.ground])


@pytest.mark.parametrize(("isotope", "zero_count"), SPIN_EXCHANGE_PROJECTOR_CASES)
def test_spin_exchange_is_projector_minus_identity(isotope, zero_count):
    basis = build_basis(isotope, ("D2",), "zeeman")
    idx = _ground_pair_indices(basis)
    block = spin_exchange_complex(basis)[np.ix_(idx, idx)]
    eig = np.linalg.eigvals(block)
    assert np.sum(np.abs(eig) < ZERO_EIGENVALUE_ATOL) == zero_count
    assert np.sum(np.abs(eig + 1) < ZERO_EIGENVALUE_ATOL) == eig.size - zero_count


def test_spin_exchange_secular_hyperfine_coherence_rates():
    basis = build_basis("Rb87", ("D2",), "zeeman")
    n = basis.energy.size
    pairs = [
        (a, b)
        for a in basis.ground
        for b in basis.ground
        if basis.labels[a].f == 1
        and basis.labels[b].f == 2
        and basis.labels[a].m == basis.labels[b].m
    ]
    idx = np.array([a * n + b for a, b in pairs])
    block = spin_exchange_complex(basis)[np.ix_(idx, idx)]
    rates = np.sort(-np.linalg.eigvals(block).real)
    np.testing.assert_allclose(rates, SECULAR_COHERENCE_RATES, atol=1e-12)


@pytest.mark.parametrize("isotope", ("Rb87", "Rb85"))
@pytest.mark.parametrize("line", ("D1", "D2"))
def test_electron_spin_follows_the_dipoles_coupling_order(isotope, line):
    """Commutator i [d_x, d_y] on the ground block is c S_z, F = 1 - F = 2 blocks included."""
    basis = build_basis(isotope, (line,), "zeeman")
    ground = np.ix_(basis.ground, basis.ground)
    d_x = basis.transverse_dipole[line]["x"]
    d_y = basis.transverse_dipole[line]["y"]
    vector = (1j * (d_x @ d_y - d_y @ d_x))[ground]
    spin_z = electron_spin_operators(basis)[2][ground]
    np.testing.assert_allclose(
        vector, VECTOR_COMMUTATOR[line] * spin_z, rtol=0, atol=VECTOR_ATOL
    )


@pytest.mark.parametrize(("isotope", "lines", "size"), SECTOR_CASES)
def test_delta_m_sector_is_invariant(isotope, lines, size):
    basis = build_basis(isotope, lines, "zeeman")
    full = build_full_superoperators(basis)
    keep = delta_m_sector(basis)
    assert keep.size == size
    drop = np.setdiff1d(np.arange(basis.energy.size**2), keep)
    for line in lines:
        for part in _parts(full, line):
            assert np.count_nonzero(part[np.ix_(drop, keep)]) == 0
    assert np.count_nonzero(full.thermal[drop]) == 0
    sector = build_superoperators(basis)
    assert sector.constant.shape == (size, size)
    for line in lines:
        for part, whole in zip(_parts(sector, line), _parts(full, line), strict=True):
            np.testing.assert_array_equal(part, whole[np.ix_(keep, keep)])


@pytest.mark.parametrize(("isotope", "lines", "axes", "size"), HALF_TURN_CASES)
def test_half_turn_sector_is_invariant(isotope, lines, axes, size):
    """No part of L, built for these atom axes, leaks out of the half-turn sector."""
    basis = build_basis(isotope, lines, "zeeman")
    everything = np.arange(basis.energy.size**2)
    full = _axis_superoperators(basis, 0.5, axes, load_transfer_kernel(), everything)
    keep = half_turn_sector(basis, axes)
    assert keep.size == size
    drop = np.setdiff1d(np.arange(basis.energy.size**2), keep)
    for line in lines:
        for part in _parts(full, line):
            assert np.count_nonzero(part[np.ix_(drop, keep)]) == 0
    assert np.count_nonzero(full.thermal[drop]) == 0


def _population_index(basis, level):
    """Flat index a*n+a of the population of a level in a row-major vec."""
    return level * basis.energy.size + level


@pytest.mark.parametrize(("isotope", "lines", "resolution"), INVARIANT_CASES)
def test_trapping_normalisation(isotope, lines, resolution):
    """Per unit R_trap,F, the ground sublevels of F absorb at 1 and the others not at all.

    Summed over F (equal rates), excited sublevels are stimulated at g_g/g_e, and the thermal
    ground state fills every excited sublevel equally and gets no coherence
    (liouvillian.trapping_complex). Building the real form, as build_superoperators does,
    checks Hermiticity (to_real raises otherwise).
    """
    basis = build_basis(isotope, lines, resolution)
    n = basis.energy.size
    thermal = np.diag(basis.rho_thermal).reshape(-1)
    in_group = ground_projectors(basis).diagonal(axis1=1, axis2=2)[:, basis.ground]
    for line in lines:
        groups = trapping_complex(basis, line)
        diagonal = np.diagonal(groups, axis1=1, axis2=2)
        ground = diagonal[:, _population_index(basis, basis.ground)]
        excited = diagonal[:, _population_index(basis, basis.excited[line])].sum(axis=0)
        np.testing.assert_allclose(ground, -in_group, atol=TRAPPING_ATOL)
        np.testing.assert_allclose(excited, -STIMULATED_RATIO[line], atol=TRAPPING_ATOL)
        rate = (groups.sum(axis=0) @ thermal).reshape(n, n)
        assert np.max(np.abs(rate - np.diag(np.diag(rate)))) < TRAPPING_ATOL
        filled = np.diag(rate)[basis.excited[line]]
        per_sublevel = filled / np.array(
            [_sublevels(basis.labels[e]) for e in basis.excited[line]]
        )
        np.testing.assert_allclose(per_sublevel, per_sublevel[0], atol=TRAPPING_ATOL)


@pytest.mark.parametrize(("isotope", "lines"), CONFIGS)
def test_trapping_groups_sum_to_the_whole_line_operator(isotope, lines):
    """Hyperfine basis, equal rates: the groups add up to flat light over the whole line.

    sum_F trapping_complex = r sum_J [D(J) + D(K)], r = 1 / (sum_g rho_th,g sum_K (K^T K)_gg):
    Matsko's operator with one rate on every ground level. The F = 1 to F = 2 cross terms the
    groups leave out vanish when each hyperfine level is one state.
    """
    basis = build_basis(isotope, lines, "hyperfine")
    for line in lines:
        absorption = _absorption_jumps(basis, line)
        uptake = sum(np.diag(k.T @ k) for k in absorption)
        whole = sum(
            dissipator(jump) + dissipator(absorb)
            for jump, absorb in zip(basis.decay[line], absorption, strict=True)
        ) / float(np.dot(basis.rho_thermal, uptake))
        np.testing.assert_allclose(
            trapping_complex(basis, line).sum(axis=0), whole, atol=TRAPPING_ATOL
        )


@pytest.mark.parametrize(("isotope", "lines", "resolution"), INVARIANT_CASES)
def test_emission_rows_sum_to_excited_population(isotope, lines, resolution):
    """Summed over the ground F, the decay into F is the excited population of the line, x[e]."""
    basis = build_basis(isotope, lines, resolution)
    sup = build_superoperators(basis)
    for line in lines:
        expected = np.zeros(sup.constant.shape[0])
        expected[basis.excited[line]] = 1.0
        np.testing.assert_allclose(
            sup.emission[line].sum(axis=0), expected, atol=EMISSION_ATOL
        )


def test_emission_rows_are_branching_ratios():
    """Hyperfine Rb87 D2: row F at the population of F' is the branching ratio F' -> F.

    b(F' -> F) = (2F + 1)(2J' + 1) S_FF' / ((2F' + 1)(2J + 1)), from Steck's S_FF' (normalised
    over F' for each F); e.g. 5/6 for F' = 1 -> F = 1.
    """
    basis = build_basis("Rb87", ("D2",), "hyperfine")
    sup = build_superoperators(basis)
    for e in basis.excited["D2"]:
        fp = basis.labels[e].f
        for row, f in zip(sup.emission["D2"], (1, 2), strict=True):
            strength = D2_STRENGTH.get((f, fp), 0.0)
            expected = (2 * f + 1) * D2_J_RATIO * strength / (2 * fp + 1)
            assert row[e] == pytest.approx(expected, abs=EMISSION_ATOL)


def _sublevels(level):
    """Zeeman sublevels a basis level stands for."""
    return 1 if level.m is not None else 2 * level.f + 1


def _d2_branching(fp, f):
    """beta(F' -> F) = (2F + 1)(2J' + 1) S_FF' / ((2F' + 1)(2J + 1)) of Rb87 D2."""
    return (2 * f + 1) * D2_J_RATIO * D2_STRENGTH.get((f, fp), 0.0) / (2 * fp + 1)


@pytest.mark.parametrize("resolution", ["hyperfine", "zeeman"])
def test_component_transfer_closed_form(resolution):
    """Rb87 D2: C[G, F] = sum_F' S_GF' beta(F' -> F), from Steck's S_FF' (Table 8).

    That is [[13/18, 5/18], [1/6, 5/6]]: an atom excited from F = 1 returns to F = 2 with
    probability 5/18 (through F' = 1, 2), one excited from F = 2 to F = 1 with 1/6.
    """
    basis = build_basis("Rb87", ("D2",), resolution)
    want = np.array(
        [
            [
                sum(
                    D2_STRENGTH.get((g, fp), 0.0) * _d2_branching(fp, f)
                    for fp in range(4)
                )
                for f in (1, 2)
            ]
            for g in (1, 2)
        ]
    )
    np.testing.assert_allclose(
        component_transfer(basis, "D2"), want, rtol=0, atol=TRANSFER_ATOL
    )


@pytest.mark.parametrize(("isotope", "lines"), CONFIGS)
def test_component_transfer_is_detailed_balance(isotope, lines):
    """Rows sum to 1, and p_th,G C[G, F] = p_th,F C[F, G] with p_th,F the thermal share of F."""
    basis = build_basis(isotope, lines, "hyperfine")
    thermal = ground_projectors(basis).diagonal(axis1=1, axis2=2) @ basis.rho_thermal
    for line in lines:
        transfer = component_transfer(basis, line)
        np.testing.assert_allclose(
            transfer.sum(axis=1), 1.0, rtol=0, atol=TRANSFER_ATOL
        )
        flow = thermal[:, None] * transfer
        np.testing.assert_allclose(flow, flow.T, rtol=0, atol=TRANSFER_ATOL)


@pytest.mark.parametrize(("isotope", "lines", "resolution"), INVARIANT_CASES)
def test_component_readouts_read_the_atoms_of_each_f(isotope, lines, resolution):
    """Row F on a random Hermitian rho is sum_(g in F, e) mu_ge rho_eg; the rows sum to the readout."""
    basis = build_basis(isotope, lines, resolution)
    sup = build_full_superoperators(basis)
    n = basis.energy.size
    v, w = hermitian_maps(n)
    rng = np.random.default_rng(RANDOM_SEED)
    rho = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    rho = rho + rho.conj().T
    x = (w @ rho.reshape(-1)).real
    for line in lines:
        rows = component_readouts(basis, line, v)
        np.testing.assert_allclose(
            rows.sum(axis=0), sup.readout[line], rtol=0, atol=READOUT_ATOL
        )
        dipole = basis.pi_dipole[line]
        for row, projector in zip(rows, ground_projectors(basis), strict=True):
            kept = [g for g in basis.ground if projector[g, g]]
            want = sum(
                dipole[g, e] * rho[e, g] for g in kept for e in basis.excited[line]
            )
            assert row @ x == pytest.approx(want, abs=READOUT_ATOL)
