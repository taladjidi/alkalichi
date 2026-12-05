"""Tests for the Rb85 and Rb87 D1 and D2 level basis."""

from fractions import Fraction

import numpy as np
import pytest
from alkalichi.basis import build_basis
from alkalichi.liouvillian import axis_dipole

ATOM_AXES = ("x", "y", "z")  # Cartesian axes of the atom's dipoles
CONFIGS = [
    (isotope, lines)
    for isotope in ("Rb87", "Rb85")
    for lines in (("D1",), ("D2",), ("D1", "D2"))
]
RESOLUTIONS = ("hyperfine", "zeeman")
REL_TOL = 1e-12  # dimensionless relative tolerance
ABS_TOL = 1e-15  # dimensionless absolute tolerance
# Steck Rb87 Table 8: S_FF' for the D2 line, keyed (F, F').
RB87_D2_STRENGTHS = {
    (2, 3): Fraction(7, 10),
    (2, 2): Fraction(1, 4),
    (2, 1): Fraction(1, 20),
    (1, 2): Fraction(5, 12),
    (1, 1): Fraction(5, 12),
    (1, 0): Fraction(1, 6),
}
# Steck Rb87 Table 8: branching ratios of the D2 line, keyed (F', F).
RB87_D2_BRANCHING = {
    (3, 2): Fraction(1),
    (2, 2): Fraction(1, 2),
    (2, 1): Fraction(1, 2),
    (1, 2): Fraction(1, 6),
    (1, 1): Fraction(5, 6),
    (0, 1): Fraction(1),
}


def _indices(labels, manifold, f):
    """Returns the indices of the levels with the given manifold and F."""
    return [
        i
        for i, level in enumerate(labels)
        if level.manifold == manifold and level.f == f
    ]


def _f_values(labels, manifold):
    """Returns the sorted F values present in one manifold."""
    return sorted({level.f for level in labels if level.manifold == manifold})


@pytest.mark.parametrize(
    ("isotope", "lines", "hyperfine", "zeeman"),
    [
        ("Rb87", ("D1",), 4, 16),
        ("Rb87", ("D2",), 6, 24),
        ("Rb87", ("D1", "D2"), 8, 32),
        ("Rb85", ("D1",), 4, 24),
        ("Rb85", ("D2",), 6, 36),
        ("Rb85", ("D1", "D2"), 8, 48),
    ],
)
def test_level_counts(isotope, lines, hyperfine, zeeman):
    assert len(build_basis(isotope, lines, "hyperfine").labels) == hyperfine
    assert len(build_basis(isotope, lines, "zeeman").labels) == zeeman


@pytest.mark.parametrize(("isotope", "lines"), CONFIGS)
@pytest.mark.parametrize("resolution", RESOLUTIONS)
def test_decay_is_complete(isotope, lines, resolution):
    basis = build_basis(isotope, lines, resolution)
    for line in lines:
        excited = basis.excited[line]
        projector = np.zeros((len(basis.labels), len(basis.labels)))
        projector[excited, excited] = 1.0
        total = sum(jump.T @ jump for jump in basis.decay[line])
        assert np.max(np.abs(total - projector)) < REL_TOL


def test_rb87_d2_strengths():
    basis = build_basis("Rb87", ("D2",), "hyperfine")
    for (f, fp), strength in RB87_D2_STRENGTHS.items():
        g = _indices(basis.labels, "ground", f)[0]
        e = _indices(basis.labels, "D2", fp)[0]
        assert 3 * basis.pi_dipole["D2"][g, e] ** 2 == pytest.approx(
            float(strength), rel=REL_TOL
        )


def test_rb87_d2_branching():
    basis = build_basis("Rb87", ("D2",), "hyperfine")
    weights = {}
    for jump in basis.decay["D2"]:
        g, e = np.argwhere(jump)[0]
        weights[(basis.labels[e].f, basis.labels[g].f)] = jump[g, e] ** 2
    assert weights.keys() == RB87_D2_BRANCHING.keys()
    for key, value in RB87_D2_BRANCHING.items():
        assert weights[key] == pytest.approx(float(value), rel=REL_TOL)


@pytest.mark.parametrize(
    ("isotope", "line"),
    [("Rb87", "D1"), ("Rb87", "D2"), ("Rb85", "D1"), ("Rb85", "D2")],
)
def test_zeeman_average_equals_hyperfine(isotope, line):
    hyper = build_basis(isotope, (line,), "hyperfine")
    zee = build_basis(isotope, (line,), "zeeman")
    for f in _f_values(hyper.labels, "ground"):
        for fp in _f_values(hyper.labels, line):
            hyper_pi = hyper.pi_dipole[line]
            hyper_value = hyper_pi[
                np.ix_(
                    _indices(hyper.labels, "ground", f),
                    _indices(hyper.labels, line, fp),
                )
            ]
            zee_pi = zee.pi_dipole[line]
            zee_rows = _indices(zee.labels, "ground", f)
            zee_cols = _indices(zee.labels, line, fp)
            zee_sum = np.sum(zee_pi[np.ix_(zee_rows, zee_cols)] ** 2) / (2 * f + 1)
            assert zee_sum == pytest.approx(
                np.sum(hyper_value**2), rel=REL_TOL, abs=ABS_TOL
            )


def test_thermal_populations():
    hyper = build_basis("Rb87", ("D2",), "hyperfine")
    np.testing.assert_allclose(
        hyper.rho_thermal, [3 / 8, 5 / 8, 0, 0, 0, 0], rtol=0, atol=ABS_TOL
    )
    zee = build_basis("Rb87", ("D2",), "zeeman")
    np.testing.assert_allclose(zee.rho_thermal[zee.ground], 1 / 8, rtol=0, atol=ABS_TOL)


@pytest.mark.parametrize(
    ("isotope", "lines", "resolution"),
    [
        ("K39", ("D2",), "hyperfine"),
        ("Rb87", ("D3",), "hyperfine"),
        ("Rb87", (), "hyperfine"),
        ("Rb87", ("D2",), "fine"),
    ],
)
def test_invalid_arguments(isotope, lines, resolution):
    with pytest.raises(ValueError):
        build_basis(isotope, lines, resolution)


@pytest.mark.parametrize("isotope", ("Rb87", "Rb85"))
@pytest.mark.parametrize("line", ("D1", "D2"))
def test_cartesian_dipoles_are_orthonormal(isotope, line):
    """d.e_a is Hermitian and sum_g <g|d_a|e><e|d_b|g> over a uniform ground is c delta_ab.

    A uniform ground is isotropic, so the three Cartesian dipoles of a line are orthogonal
    and of one length; a wrong sign or phase between the q = -1, +1 blocks breaks it.
    """
    basis = build_basis(isotope, (line,), "zeeman")
    dipoles = [axis_dipole(basis, line, axis) for axis in ATOM_AXES]
    ground = np.zeros(basis.energy.size)
    ground[basis.ground] = 1.0
    for d in dipoles:
        np.testing.assert_allclose(d, d.conj().T, rtol=0, atol=ABS_TOL)
    gram = np.array(
        [[np.trace(np.diag(ground) @ a @ b) for b in dipoles] for a in dipoles]
    )
    np.testing.assert_allclose(
        gram, gram[2, 2] * np.eye(3), rtol=0, atol=REL_TOL * abs(gram[2, 2])
    )
