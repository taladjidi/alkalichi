"""alkalichi.angular against sympy.physics.wigner, the independent reference."""

import itertools
from fractions import Fraction

import pytest
from alkalichi.angular import clebsch_gordan, wigner_6j
from sympy.physics import wigner
from transfer_reference import to_rational

SPINS = tuple(Fraction(k, 2) for k in range(5))  # hbar; 0..2 in half steps
ATOL = 1e-15  # dimensionless; rounding of the float coefficients


def _projections(j: Fraction) -> list[Fraction]:
    """Projections m = -j..j."""
    return [k - j for k in range(int(2 * j) + 1)]


def _closes(a: Fraction, b: Fraction, c: Fraction) -> bool:
    """True if a, b and c close a triangle with an integer sum."""
    return abs(a - b) <= c <= a + b and (a + b + c).denominator == 1


@pytest.mark.parametrize(("j1", "j2"), list(itertools.product(SPINS, repeat=2)))
def test_clebsch_gordan_matches_sympy(j1, j2):
    for j in (j for j in (Fraction(k, 2) for k in range(9)) if _closes(j1, j2, j)):
        for m1, m2 in itertools.product(_projections(j1), _projections(j2)):
            for m in _projections(j):
                want = wigner.clebsch_gordan(*map(to_rational, (j1, j2, j, m1, m2, m)))
                got = clebsch_gordan(j1, j2, j, m1, m2, m)
                assert got == pytest.approx(float(want), rel=0, abs=ATOL)


def test_wigner_6j_matches_sympy():
    for a, b, c, d, e, f in itertools.product(SPINS, repeat=6):
        triads = ((a, b, c), (a, e, f), (d, b, f), (d, e, c))
        if all(_closes(*triad) for triad in triads):
            want = wigner.wigner_6j(*map(to_rational, (a, b, c, d, e, f)))
            assert wigner_6j(a, b, c, d, e, f) == pytest.approx(
                float(want), rel=0, abs=ATOL
            )


def test_forbidden_coefficients_vanish():
    half = Fraction(1, 2)
    assert clebsch_gordan(1, 1, 1, 1, 0, 0) == 0.0  # m1 + m2 != m
    assert clebsch_gordan(1, 1, 3, 0, 0, 0) == 0.0  # open triangle
    assert clebsch_gordan(1, 1, half, 0, 0, 0) == 0.0  # half-integer sum
    assert clebsch_gordan(half, half, 1, 0, 0, 0) == 0.0  # j - m half-integer
    assert clebsch_gordan(1, 1, 1, half, -half, 0) == 0.0  # j - m half-integer
    assert wigner_6j(1, 1, 3, 1, 1, 1) == 0.0  # open triangle
    assert wigner_6j(1, 1, half, 1, 1, 1) == 0.0  # half-integer sum
