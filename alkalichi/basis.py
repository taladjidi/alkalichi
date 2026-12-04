"""Level basis of the Rb85 and Rb87 D lines: hyperfine or Zeeman states, dipoles, decay jumps and thermal state."""

from dataclasses import dataclass, field
from fractions import Fraction
from typing import NamedTuple

import numpy as np
from sympy import Rational
from sympy.physics.wigner import wigner_3j, wigner_6j

from alkalichi.constants import GROUND_J, ISOTOPES, MHZ, SPEED_OF_LIGHT

LINE_ORDER = ("D1", "D2")  # line names, in level order
RESOLUTIONS = ("hyperfine", "zeeman")  # level resolutions
SQRT3 = np.sqrt(
    3.0
)  # dimensionless; pi coupling = reduced / sqrt(3), so 3 pi^2 = S_FF'; Steck eq. 43
Q_VALUES = (-1, 0, 1)  # dimensionless; spherical dipole components q; Steck eq. 35
# Dimensionless; Cartesian from spherical components r_q = e_q . r: r_x = (r_-1 - r_+1) / sqrt2
# and r_y = i (r_-1 + r_+1) / sqrt2, Steck, Quantum and Atom Optics eq. 7.191,
# https://atomoptics.uoregon.edu/~dsteck/teaching/quantum-optics/quantum-optics-notes.pdf#page=328
SQRT2 = np.sqrt(2.0)
TRANSVERSE_AXES = ("x", "y")  # axes perpendicular to the quantisation axis z


class Level(NamedTuple):
    """One atomic level.

    Attributes:
        manifold: "ground", "D1" or "D2".
        f: Total angular momentum F (or F' for an excited level).
        m: Magnetic quantum number, or None in the hyperfine basis.
    """

    manifold: str
    f: int
    m: int | None


@dataclass(frozen=True)
class Basis:
    """Level basis of one isotope. Dipoles are in units of each line's <J||er||J'>.

    Attributes:
        isotope: "Rb85" or "Rb87".
        resolution: "hyperfine" or "zeeman".
        lines: Included line names, in LINE_ORDER.
        labels: Level labels, ground levels first.
        ground: Integer indices of the ground levels.
        excited: Line name mapped to the integer indices of its excited levels.
        energy: Level energies, rad/s.
        pi_dipole: Line name mapped to the real symmetric pi dipole matrix (n, n): the
            dipole along the quantisation axis z, d.e_z (Zeeman), or the effective isotropic
            coupling (hyperfine).
        decay: Line name mapped to its unit-rate jump matrices (n, n).
        rho_thermal: Thermal level populations (n,), summing to 1.
        decay_rate: Line name mapped to its natural decay rate Gamma, rad/s.
        reduced_dipole: Line name mapped to its reduced dipole <J||er||J'>, C m.
        wavelength: Line name mapped to its wavelength, m.
        mass: Atomic mass, kg.
        transverse_dipole: Line name mapped to {"x": d.e_x, "y": d.e_y}, the Hermitian
            (n, n) dipole matrices along the two axes perpendicular to z (Zeeman basis); empty
            (the default, as for a hand-built basis) in the hyperfine basis, whose
            effective coupling pi_dipole has no direction.
    """

    isotope: str
    resolution: str
    lines: tuple[str, ...]
    labels: tuple[Level, ...]
    ground: np.ndarray
    excited: dict[str, np.ndarray]
    energy: np.ndarray
    pi_dipole: dict[str, np.ndarray]
    decay: dict[str, tuple[np.ndarray, ...]]
    rho_thermal: np.ndarray
    decay_rate: dict[str, float]
    reduced_dipole: dict[str, float]
    wavelength: dict[str, float]
    mass: float
    transverse_dipole: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)


def to_rational(value: Fraction | int) -> Rational:
    """Converts a Fraction or an int to a sympy Rational."""
    return Rational(value.numerator, value.denominator)


def reduced_f_ratio(
    f: int, fp: int, j: Fraction, jp: Fraction, nuclear_spin: Fraction
) -> float:
    """Reduced hyperfine dipole <F||er||F'> in units of <J||er||J'> (Steck eq. 36).

    Args:
        f: Ground total angular momentum F.
        fp: Excited total angular momentum F'.
        j: Ground electronic angular momentum J.
        jp: Excited electronic angular momentum J'.
        nuclear_spin: Nuclear spin I.

    Returns:
        The dimensionless reduced ratio.
    """
    phase = int(fp + j + 1 + nuclear_spin)
    weight = np.sqrt(float((2 * fp + 1) * (2 * j + 1)))
    six_j = float(
        wigner_6j(to_rational(j), to_rational(jp), 1, fp, f, to_rational(nuclear_spin))
    )
    return (-1) ** phase * weight * six_j


def zeeman_ratio(f: int, m: int, fp: int, mp: int, q: int, reduced: float) -> float:
    """Zeeman dipole element in units of <J||er||J'> (Steck eq. 35).

    Args:
        f: Ground total angular momentum F.
        m: Ground magnetic quantum number m.
        fp: Excited total angular momentum F'.
        mp: Excited magnetic quantum number m'.
        q: Spherical dipole component, -1, 0 or 1.
        reduced: Reduced hyperfine ratio from reduced_f_ratio.

    Returns:
        The dimensionless dipole element.
    """
    sign = (-1) ** (fp - 1 + m)
    weight = np.sqrt(2 * f + 1)
    three_j = float(wigner_3j(fp, 1, f, mp, q, -m))
    return reduced * sign * weight * three_j


def _check_choice(what: str, value: object, allowed: tuple[str, ...]) -> None:
    """Raises ValueError unless value is one of the allowed choices."""
    if value not in allowed:
        raise ValueError(f"unknown {what} {value!r}; allowed: {allowed}")
    else:
        pass


def _validated_lines(lines: tuple[str, ...]) -> tuple[str, ...]:
    """Checks the line names and returns them de-duplicated, in LINE_ORDER."""
    if not lines:
        raise ValueError(f"lines must be non-empty; allowed: {LINE_ORDER}")
    else:
        pass
    for line in lines:
        _check_choice("line", line, LINE_ORDER)
    return tuple(sorted(set(lines), key=LINE_ORDER.index))


def _m_of(level: Level) -> int:
    """Returns the magnetic quantum number of a Zeeman level."""
    if level.m is None:
        raise ValueError(f"level {level} has no m; the Zeeman basis is required")
    else:
        return level.m


def _manifold_levels(manifold: str, fs: list[int], resolution: str) -> list[Level]:
    """Lists the levels of one manifold, with m ascending inside each F in the Zeeman basis."""
    if resolution == "hyperfine":
        return [Level(manifold, f, None) for f in fs]
    return [Level(manifold, f, m) for f in fs for m in range(-f, f + 1)]


def _manifold_block(
    manifold: str, shifts: dict[int, float], resolution: str
) -> tuple[list[Level], list[float]]:
    """Returns the levels of one manifold and their energies, rad/s."""
    levels = _manifold_levels(manifold, sorted(shifts), resolution)
    energies = [MHZ * shifts[level.f] for level in levels]
    return levels, energies


def _red_matrix(
    ground: list[Level], excited: list[Level], jp: Fraction, nuclear_spin: Fraction
) -> np.ndarray:
    """Returns the (n_ground, n_excited) reduced F ratios."""
    return np.array(
        [
            [reduced_f_ratio(g.f, e.f, GROUND_J, jp, nuclear_spin) for e in excited]
            for g in ground
        ]
    )


def _zeeman_block(
    ground: list[Level], excited: list[Level], red: np.ndarray, q: int
) -> np.ndarray:
    """Returns the (n_ground, n_excited) Zeeman dipole block for component q."""
    return np.array(
        [
            [
                zeeman_ratio(g.f, _m_of(g), e.f, _m_of(e), q, red[i, k])
                for k, e in enumerate(excited)
            ]
            for i, g in enumerate(ground)
        ]
    )


def _embed(n: int, gi: np.ndarray, ei: np.ndarray, block: np.ndarray) -> np.ndarray:
    """Places a ground-excited block into an (n, n) matrix."""
    full = np.zeros((n, n))
    full[np.ix_(gi, ei)] = block
    return full


def _pi_matrix(n: int, gi: np.ndarray, ei: np.ndarray, block: np.ndarray) -> np.ndarray:
    """Places a ground-excited pi block symmetrically into an (n, n) matrix."""
    full = _embed(n, gi, ei, block)
    full[np.ix_(ei, gi)] = block.T
    return full


def _hermitian_matrix(
    n: int, gi: np.ndarray, ei: np.ndarray, block: np.ndarray
) -> np.ndarray:
    """Places a complex ground-excited block <g|d|e> and its conjugate transpose into an (n, n) matrix."""
    full = np.zeros((n, n), dtype=complex)
    full[np.ix_(gi, ei)] = block
    full[np.ix_(ei, gi)] = block.conj().T
    return full


def _transverse_dipoles(
    n: int, gi: np.ndarray, ei: np.ndarray, dq: dict[int, np.ndarray]
) -> dict[str, np.ndarray]:
    """Returns d.e_x and d.e_y of one line from its spherical blocks <g|r_q|e> (SQRT2)."""
    blocks = {
        "x": (dq[-1] - dq[1]) / SQRT2,
        "y": 1j * (dq[-1] + dq[1]) / SQRT2,
    }
    return {
        axis: _hermitian_matrix(n, gi, ei, blocks[axis]) for axis in TRANSVERSE_AXES
    }


def _hyperfine_couplings(
    n: int,
    gi: np.ndarray,
    ei: np.ndarray,
    ground: list[Level],
    excited: list[Level],
    red: np.ndarray,
    norm2: float,
) -> tuple[np.ndarray, dict[str, np.ndarray], list[np.ndarray]]:
    """Returns the pi matrix, no transverse dipoles and the decay jumps of one line in the hyperfine basis."""
    pi = _pi_matrix(n, gi, ei, red / SQRT3)
    jumps = []
    for i, g in enumerate(ground):
        for k, e in enumerate(excited):
            branching = red[i, k] ** 2 * (2 * g.f + 1) / (2 * e.f + 1) / norm2
            if branching > 0:
                jump = np.zeros((n, n))
                jump[gi[i], ei[k]] = np.sqrt(branching)
                jumps.append(jump)
            else:
                continue
    return pi, {}, jumps


def _zeeman_couplings(
    n: int,
    gi: np.ndarray,
    ei: np.ndarray,
    ground: list[Level],
    excited: list[Level],
    red: np.ndarray,
    norm2: float,
) -> tuple[np.ndarray, dict[str, np.ndarray], list[np.ndarray]]:
    """Returns the pi matrix, the transverse dipoles and the decay jumps of one line in the Zeeman basis."""
    dq = {q: _zeeman_block(ground, excited, red, q) for q in Q_VALUES}
    pi = _pi_matrix(n, gi, ei, dq[0])
    jumps = [_embed(n, gi, ei, dq[q] / np.sqrt(norm2)) for q in Q_VALUES]
    return pi, _transverse_dipoles(n, gi, ei, dq), jumps


def _dipoles(
    isotope: str,
    lines: tuple[str, ...],
    levels: list[Level],
    ground_idx: np.ndarray,
    excited_idx: dict[str, np.ndarray],
    resolution: str,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, dict[str, np.ndarray]],
    dict[str, tuple[np.ndarray, ...]],
]:
    """Returns the pi dipole matrices, the transverse dipoles and the decay jumps of each line."""
    data = ISOTOPES[isotope]
    n = len(levels)
    ground = [levels[i] for i in ground_idx]
    pi_dipole: dict[str, np.ndarray] = {}
    transverse_dipole: dict[str, dict[str, np.ndarray]] = {}
    decay: dict[str, tuple[np.ndarray, ...]] = {}
    for line in lines:
        line_data = data.lines[line]
        excited = [levels[i] for i in excited_idx[line]]
        red = _red_matrix(ground, excited, line_data.excited_j, data.nuclear_spin)
        norm2 = float((2 * GROUND_J + 1) / (2 * line_data.excited_j + 1))
        if resolution == "hyperfine":
            pi, transverse, jumps = _hyperfine_couplings(
                n, ground_idx, excited_idx[line], ground, excited, red, norm2
            )
        else:
            pi, transverse, jumps = _zeeman_couplings(
                n, ground_idx, excited_idx[line], ground, excited, red, norm2
            )
        pi_dipole[line] = pi
        transverse_dipole[line] = transverse
        decay[line] = tuple(jumps)
    return pi_dipole, transverse_dipole, decay


def _thermal_weight(level: Level, resolution: str) -> float:
    """Returns the unnormalised thermal weight of a level: 2F+1 for hyperfine ground, 1 for Zeeman ground, 0 excited."""
    if level.manifold != "ground":
        return 0.0
    if resolution == "hyperfine":
        return float(2 * level.f + 1)
    return 1.0


def build_basis(isotope: str, lines: tuple[str, ...], resolution: str) -> Basis:
    """Builds the level basis, dipoles, decay jumps and thermal state of an alkali D-line set.

    Args:
        isotope: "Rb85" or "Rb87".
        lines: Line names from LINE_ORDER, e.g. ("D2",) or ("D1", "D2").
        resolution: "hyperfine" or "zeeman".

    Returns:
        The Basis of the requested isotope, lines and resolution.

    Raises:
        ValueError: If the isotope, resolution or any line is unknown, or lines is empty.
    """
    _check_choice("isotope", isotope, tuple(ISOTOPES))
    _check_choice("resolution", resolution, RESOLUTIONS)
    lines = _validated_lines(lines)
    data = ISOTOPES[isotope]
    ground_levels, energies = _manifold_block("ground", data.ground_shift, resolution)
    levels = list(ground_levels)
    ground_idx = np.arange(len(levels))
    excited_idx: dict[str, np.ndarray] = {}
    for line in lines:
        line_levels, line_energies = _manifold_block(
            line, data.lines[line].excited_shift, resolution
        )
        excited_idx[line] = np.arange(len(levels), len(levels) + len(line_levels))
        levels.extend(line_levels)
        energies.extend(line_energies)
    pi_dipole, transverse_dipole, decay = _dipoles(
        isotope, lines, levels, ground_idx, excited_idx, resolution
    )
    weights = np.array([_thermal_weight(level, resolution) for level in levels])
    return Basis(
        isotope=isotope,
        resolution=resolution,
        lines=lines,
        labels=tuple(levels),
        ground=ground_idx,
        excited=excited_idx,
        energy=np.array(energies),
        pi_dipole=pi_dipole,
        transverse_dipole=transverse_dipole,
        decay=decay,
        rho_thermal=weights / weights.sum(),
        decay_rate={line: data.lines[line].decay_rate for line in lines},
        reduced_dipole={line: data.lines[line].reduced_dipole for line in lines},
        wavelength={
            line: SPEED_OF_LIGHT / data.lines[line].frequency for line in lines
        },
        mass=data.mass,
    )
