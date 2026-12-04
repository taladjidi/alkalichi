"""Checks of the real superoperators: Hermitian maps, conservation laws and spin exchange."""

import numpy as np
import pytest
from alkalichi.basis import build_basis
from alkalichi.liouvillian import (
    _axis_superoperators,
    build_full_superoperators,
    build_superoperators,
    delta_m_sector,
    half_turn_sector,
    hermitian_maps,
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
TRAPPING_ATOL = (
    1e-14  # absolute, per unit R_trap; measured max 4.4e-16 (Rb87 D2 Zeeman)
)


def _parts(sup, line):
    """Superoperator parts that must conserve the trace."""
    return [
        sup.constant,
        sup.detuning[line],
        sup.rabi[line],
        sup.self_broadening[line],
        sup.ground_relaxation,
        sup.trapping[line],
    ]


def test_hermitian_maps_are_inverse():
    v, w = hermitian_maps(4)
    np.testing.assert_allclose(w @ v, np.eye(16), atol=1e-15)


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
    assert build_superoperators(basis).constant.shape == (size, size)


@pytest.mark.parametrize(("isotope", "lines", "axes", "size"), HALF_TURN_CASES)
def test_half_turn_sector_is_invariant(isotope, lines, axes, size):
    """No part of L, built for these atom axes, leaks out of the half-turn sector."""
    basis = build_basis(isotope, lines, "zeeman")
    full = _axis_superoperators(basis, 0.5, axes)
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
    """Per unit R_trap, ground sublevels absorb at 1 and excited ones are stimulated at g_g/g_e.

    The thermal ground state fills every excited sublevel equally and gets no coherence
    (liouvillian.trapping_complex). Building the real form, as build_superoperators does,
    checks Hermiticity (to_real raises otherwise).
    """
    basis = build_basis(isotope, lines, resolution)
    n = basis.energy.size
    thermal = np.diag(basis.rho_thermal).reshape(-1)
    for line in lines:
        complex_form = trapping_complex(basis, line)
        diagonal = np.diag(complex_form)
        ground = diagonal[_population_index(basis, basis.ground)]
        excited = diagonal[_population_index(basis, basis.excited[line])]
        np.testing.assert_allclose(ground, -1.0, atol=TRAPPING_ATOL)
        np.testing.assert_allclose(excited, -STIMULATED_RATIO[line], atol=TRAPPING_ATOL)
        rate = (complex_form @ thermal).reshape(n, n)
        assert np.max(np.abs(rate - np.diag(np.diag(rate)))) < TRAPPING_ATOL
        filled = np.diag(rate)[basis.excited[line]]
        per_sublevel = filled / np.array(
            [_sublevels(basis.labels[e]) for e in basis.excited[line]]
        )
        np.testing.assert_allclose(per_sublevel, per_sublevel[0], atol=TRAPPING_ATOL)


def _sublevels(level):
    """Zeeman sublevels a basis level stands for."""
    return 1 if level.m is not None else 2 * level.f + 1
