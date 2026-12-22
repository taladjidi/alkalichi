"""Angular-momentum coupling coefficients as floats, from the integer sums of Racah's formulas."""

from fractions import Fraction
from math import comb, factorial, sqrt


def _signed_root(total: Fraction | int, square: Fraction) -> float:
    """Signed square root of total**2 * square, rounded once: the fraction under the root is exact."""
    root = sqrt(total * total * square)
    return -root if total < 0 else root


def _triangle(
    a: Fraction | int, b: Fraction | int, c: Fraction | int
) -> tuple[int, int, int] | None:
    """(a + b - c, a - b + c, -a + b + c), None unless a, b and c close a triangle."""
    sides = (a + b - c, a - b + c, -a + b + c)
    if any(side < 0 or side.denominator != 1 for side in sides):
        return None
    else:
        return int(sides[0]), int(sides[1]), int(sides[2])


def clebsch_gordan(
    j1: Fraction | int,
    j2: Fraction | int,
    j: Fraction | int,
    m1: Fraction | int,
    m2: Fraction | int,
    m: Fraction | int,
) -> float:
    """<j1 m1 j2 m2 | j m>, 0 where the selection rules forbid it."""
    sides = _triangle(j1, j2, j)
    if sides is None or m1 + m2 != m or abs(m1) > j1 or abs(m2) > j2 or abs(m) > j:
        return 0.0
    if (j1 - m1).denominator != 1 or (j2 - m2).denominator != 1:
        return 0.0
    first, second = int(j1 - m1), int(j2 + m2)
    total = sum(
        (-1) ** k
        * comb(sides[0], k)
        * comb(sides[1], first - k)
        * comb(sides[2], second - k)
        for k in range(min(sides[0], first, second) + 1)
    )
    numerator = int(2 * j + 1)
    for spin, projection in ((j1, m1), (j2, m2), (j, m)):
        numerator *= factorial(int(spin + projection)) * factorial(
            int(spin - projection)
        )
    denominator = factorial(int(j1 + j2 + j) + 1)
    for side in sides:
        denominator *= factorial(side)
    return _signed_root(total, Fraction(numerator, denominator))


def wigner_6j(
    a: Fraction | int,
    b: Fraction | int,
    c: Fraction | int,
    d: Fraction | int,
    e: Fraction | int,
    f: Fraction | int,
) -> float:
    """{a b c; d e f}, 0 where a triad does not close a triangle."""
    square, lower = Fraction(1), []
    for triad in ((a, b, c), (a, e, f), (d, b, f), (d, e, c)):
        sides = _triangle(*triad)
        if sides is None:
            return 0.0
        for side in sides:
            square *= factorial(side)
        lower.append(int(sum(triad)))
        square /= factorial(lower[-1] + 1)
    upper = (int(a + b + d + e), int(b + c + e + f), int(a + c + d + f))
    total = Fraction(0)
    for t in range(max(lower), min(upper) + 1):
        denominator = 1
        for bound in lower:
            denominator *= factorial(t - bound)
        for bound in upper:
            denominator *= factorial(bound - t)
        total += Fraction((-1) ** t * factorial(t + 1), denominator)
    return _signed_root(total, square)
