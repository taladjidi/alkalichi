"""Real superoperators of the optical Bloch equations, in the Hermitian coordinates x.

Conventions:
    - Row-major vec: vec(rho)[i*n + j] = rho[i, j], so vec(A rho B) = kron(A, B.T) vec(rho).
    - Real coordinates x (length n*n): x[:n] holds the populations rho_ii; then, for each pair
      i < j in lexicographic order, Re rho_ij followed by Im rho_ij.
      vec(rho) = V x and x = W vec(rho).
    - Hamiltonian in the rotating frame of the driven line, in rad/s:
      H = diag(energy) - Delta * P_e(line) - (Omega_ref / 2) * pi_dipole[line],
      with Delta = omega_L - omega_0(line centroid).
    - Equation of motion: dx/dt = L x + Gamma_t x_th, with
      L = constant + Delta*detuning[line] + Omega*rabi[line] + Gamma_self*self_broadening[line]
      + Gamma_t*transit + R_SE*ground_relaxation + R_trap*trapping[line].
"""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from jax import tree_util
from sympy import Rational
from sympy.physics.wigner import clebsch_gordan

from alkalichi.basis import Basis, Level, to_rational
from alkalichi.constants import ISOTOPES

ELECTRON_SPIN_CASIMIR = (
    0.75  # dimensionless; S(S+1) for S = 1/2, Happer form S.rho.S - 3/4 rho
)
IMAG_TOLERANCE = 1e-9  # relative; W L V must be real for a Hermiticity-preserving L
# Dimensionless; notes/research/collisions.md: default ground coherence factor (6I+1)/(8I+4).
COHERENCE_NUMERATOR_SLOPE = 6.0
COHERENCE_NUMERATOR_OFFSET = 1.0
COHERENCE_DENOMINATOR_SLOPE = 8.0
COHERENCE_DENOMINATOR_OFFSET = 4.0


@dataclass(frozen=True)
class SuperOperators:
    """Fixed superoperators of one basis, all real except the readout vectors.

    Attributes:
        constant: Hamiltonian and decay part of L, (n*n, n*n).
        detuning: Line name mapped to its detuning superoperator per rad/s of Delta.
        rabi: Line name mapped to its Rabi superoperator per rad/s of Omega.
        self_broadening: Line name mapped to its collisional broadening superoperator.
        transit: Transit-loss superoperator, -I.
        ground_relaxation: Spin-exchange superoperator per unit R_SE.
        trapping: Line name mapped to its radiation-trapping superoperator per unit R_trap
            (trapping_complex).
        thermal: Source vector W vec(diag(rho_thermal)).
        trace_row: Row that returns the trace of x.
        readout: Line name mapped to the complex row giving sum_ge mu_ge rho_eg.
    """

    constant: np.ndarray
    detuning: dict[str, np.ndarray]
    rabi: dict[str, np.ndarray]
    self_broadening: dict[str, np.ndarray]
    transit: np.ndarray
    ground_relaxation: np.ndarray
    trapping: dict[str, np.ndarray]
    thermal: np.ndarray
    trace_row: np.ndarray
    readout: dict[str, np.ndarray]


tree_util.register_dataclass(
    SuperOperators,
    data_fields=[
        "constant",
        "detuning",
        "rabi",
        "self_broadening",
        "transit",
        "ground_relaxation",
        "trapping",
        "thermal",
        "trace_row",
        "readout",
    ],
    meta_fields=[],
)  # a pytree, so that jitted functions take it as an argument (pumping._node_map, pumping._zero_nodes)


def _fill_pair(
    v: np.ndarray, w: np.ndarray, n: int, pair: tuple[int, int], k: int
) -> None:
    """Fill the Re and Im columns of V and rows of W for the pair (i, j) at index k."""
    i, j = pair
    ij = i * n + j
    ji = j * n + i
    v[ij, k] = v[ji, k] = 1
    v[ij, k + 1] = 1j
    v[ji, k + 1] = -1j
    w[k, ij] = w[k, ji] = 0.5
    w[k + 1, ij] = -0.5j
    w[k + 1, ji] = 0.5j


def hermitian_maps(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (V, W), complex (n*n, n*n), mapping real coordinates x to vec(rho) and back."""
    v = np.zeros((n * n, n * n), dtype=complex)
    w = np.zeros((n * n, n * n), dtype=complex)
    for i in range(n):
        v[i * n + i, i] = 1
        w[i, i * n + i] = 1
    k = n
    for i in range(n):
        for j in range(i + 1, n):
            _fill_pair(v, w, n, (i, j), k)
            k += 2
    return v, w


def commutator(h: np.ndarray) -> np.ndarray:
    """Superoperator of rho -> -i [h, rho] in row-major vec."""
    eye = np.eye(h.shape[0])
    return -1j * (np.kron(h, eye) - np.kron(eye, h.T))


def dissipator(jump: np.ndarray) -> np.ndarray:
    """Superoperator of the Lindblad dissipator for one unit-rate jump matrix."""
    ldl = jump.conj().T @ jump
    eye = np.eye(jump.shape[0])
    return (
        np.kron(jump, jump.conj()) - 0.5 * np.kron(ldl, eye) - 0.5 * np.kron(eye, ldl.T)
    )


def to_real(sup: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Restrict a complex superoperator to the real coordinates x.

    Raises:
        ValueError: If the restricted superoperator is not real within IMAG_TOLERANCE.
    """
    r = w @ sup @ v
    scale = max(1.0, float(np.max(np.abs(r))))
    if np.max(np.abs(r.imag)) > IMAG_TOLERANCE * scale:
        raise ValueError("superoperator does not preserve Hermiticity")
    else:
        return r.real


def coherence_mask(n: int, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Symmetric (n, n) mask that is 1 at [g, e] and [e, g] for g in rows and e in cols."""
    mask = np.zeros((n, n))
    mask[np.ix_(rows, cols)] = 1
    mask[np.ix_(cols, rows)] = 1
    return mask


def _level_degeneracy(level: Level) -> float:
    """Number of Zeeman sublevels a basis level stands for: 1 with an m, 2F+1 for a hyperfine level."""
    if level.m is None:
        return float(2 * level.f + 1)
    else:
        return 1.0


def absorption_jumps(basis: Basis, line: str) -> tuple[np.ndarray, ...]:
    """Unit-rate absorption jumps K = W^1/2 J^T W^-1/2 of the decay jumps J of one line.

    W is the diagonal of the level degeneracies (1 per Zeeman sublevel, 2F+1 per hyperfine
    level), so K_eg^2 / J_ge^2 = W_e / W_g: the Einstein relation g_g B_ge = g_e B_eg between
    the absorption and stimulated-emission rates of one transition. The decay jumps are real.
    """
    weight = np.sqrt([_level_degeneracy(level) for level in basis.labels])
    return tuple(
        weight[:, None] * jump.T / weight[None, :] for jump in basis.decay[line]
    )


def trapping_complex(basis: Basis, line: str) -> np.ndarray:
    """Complex radiation-trapping superoperator of one line per unit R_trap, s^-1.

    Broadband, isotropic, unpolarised light with a flat spectrum over the line (Matsko et al.
    2001, https://arxiv.org/pdf/quant-ph/0101147#page=5 eq. 1, generalised from a two-level atom to the
    decay jumps of the basis): r * sum_J [D(J) + D(K)] with K from absorption_jumps, i.e.
    stimulated emission and absorption at the same rate r per unit line strength. It also
    damps the optical coherences. R_trap is the absorption rate of a thermal (uniform) ground
    state, so r = R_trap / (sum_g rho_th,g sum_K (K^T K)_gg): every ground sublevel absorbs at
    R_trap and every excited sublevel is stimulated down at (g_g / g_e) R_trap, for a full
    J -> J' line (sum rule of the Wigner 6-j symbols).
    """
    n = basis.energy.size
    total = np.zeros((n * n, n * n), dtype=complex)
    uptake = np.zeros(n)
    for jump, absorption in zip(
        basis.decay[line], absorption_jumps(basis, line), strict=True
    ):
        total += dissipator(jump) + dissipator(absorption)
        uptake += np.diag(absorption.T @ absorption)
    return total / float(np.dot(basis.rho_thermal, uptake))


def _is_spin_exchange_pair(f_a: int, f_b: int, a: int, b: int) -> bool:
    """True if the ground pair (a, b), with hyperfine F values f_a and f_b, is an F != F' coherence."""
    return a != b and f_a != f_b


def ground_relaxation_complex(basis: Basis, coherence_factor: float) -> np.ndarray:
    """Complex spin-exchange superoperator per unit R_SE (notes/research/collisions.md).

    Populations relax to Tr(rho_g) rho_thermal. Ground coherences between different F
    relax at coherence_factor * R_SE; same-F coherences relax at R_SE.
    """
    n = basis.energy.size
    ground = basis.ground
    influx = np.outer(
        np.diag(basis.rho_thermal).reshape(-1),
        np.diag(_projector(n, ground)).reshape(-1),
    )
    sup = influx.astype(complex)
    for a in ground:
        for b in ground:
            f_a, f_b = basis.labels[a].f, basis.labels[b].f
            rate = coherence_factor if _is_spin_exchange_pair(f_a, f_b, a, b) else 1.0
            sup[a * n + b, a * n + b] -= rate
    return sup


def _default_coherence_factor(nuclear_spin: Fraction) -> float:
    """Ground coherence factor (6I+1)/(8I+4) (notes/research/collisions.md)."""
    spin = float(nuclear_spin)
    numerator = COHERENCE_NUMERATOR_SLOPE * spin + COHERENCE_NUMERATOR_OFFSET
    denominator = COHERENCE_DENOMINATOR_SLOPE * spin + COHERENCE_DENOMINATOR_OFFSET
    return numerator / denominator


def _projector(n: int, indices: np.ndarray) -> np.ndarray:
    """Diagonal of the projector onto the level indices, length n."""
    diagonal = np.zeros(n)
    diagonal[indices] = 1
    return diagonal


def _line_readout(basis: Basis, line: str, v: np.ndarray) -> np.ndarray:
    """Complex row giving sum_ge mu_ge rho_eg for one line."""
    n = basis.energy.size
    ground = basis.ground
    excited = basis.excited[line]
    c = np.zeros((n, n), dtype=complex)
    c[np.ix_(excited, ground)] = basis.pi_dipole[line][np.ix_(ground, excited)].T
    return c.reshape(-1) @ v


def _uncoupled_states(nuclear_spin: Fraction) -> list[tuple[Rational, Rational]]:
    """Uncoupled (m_I, m_S) pairs: m_I = I..-I, each with m_S = +1/2 then -1/2."""
    spin = to_rational(nuclear_spin)
    m_i_values = [spin - k for k in range(int(2 * spin) + 1)]
    return [
        (m_i, m_s) for m_i in m_i_values for m_s in (Rational(1, 2), Rational(-1, 2))
    ]


def _uncoupled_spin_operators(
    states: list[tuple[Rational, Rational]],
) -> tuple[np.ndarray, np.ndarray]:
    """Electron S_+ and S_z in the uncoupled basis; S_+ couples each (m_I, +1/2) to (m_I, -1/2)."""
    dim = len(states)
    s_plus = np.zeros((dim, dim))
    s_plus[np.arange(0, dim, 2), np.arange(1, dim, 2)] = 1
    s_z = np.diag([float(m_s) for _, m_s in states])
    return s_plus, s_z


def _coupling_matrix(
    basis: Basis, states: list[tuple[Rational, Rational]]
) -> np.ndarray:
    """Clebsch-Gordan rows: one per ground Zeeman level, columns in the uncoupled basis."""
    spin = to_rational(ISOTOPES[basis.isotope].nuclear_spin)
    u = np.zeros((basis.ground.size, len(states)))
    for row, index in enumerate(basis.ground):
        label = basis.labels[index]
        for col, (m_i, m_s) in enumerate(states):
            coupling = clebsch_gordan(
                spin, Rational(1, 2), Rational(label.f), m_i, m_s, Rational(label.m)
            )
            u[row, col] = float(coupling)
    return u


def _embed_ground(n: int, ground: np.ndarray, block: np.ndarray) -> np.ndarray:
    """Place a (ground, ground) block into a zero (n, n) matrix at the ground indices."""
    out = np.zeros((n, n), dtype=complex)
    out[np.ix_(ground, ground)] = block
    return out


def electron_spin_operators(basis: Basis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Electron spin operators Sx, Sy, Sz of the ground Zeeman levels, as (n, n) complex matrices.

    Zero outside the ground block. Uses the uncoupled (m_I, m_S) basis rotated by Clebsch-Gordan
    coefficients into the basis.ground order.
    """
    states = _uncoupled_states(ISOTOPES[basis.isotope].nuclear_spin)
    s_plus, s_z = _uncoupled_spin_operators(states)
    u = _coupling_matrix(basis, states)
    s_x = (s_plus + s_plus.T) / 2
    s_y = (s_plus - s_plus.T) / (2j)
    n = basis.energy.size
    return (
        _embed_ground(n, basis.ground, u @ s_x @ u.T),
        _embed_ground(n, basis.ground, u @ s_y @ u.T),
        _embed_ground(n, basis.ground, u @ s_z @ u.T),
    )


def spin_exchange_complex(basis: Basis) -> np.ndarray:
    """Complex spin-exchange superoperator, sum_i kron(S_i, S_i.T) - 3/4 on ground-ground diagonals.

    This is Happer's d rho/dt = R_SE (S.rho.S - 3/4 rho) on the ground block, equal to
    R_SE (Tr_S(rho) x 1/2 - rho) (Walker & Happer 1997; notes/research/collisions.md).
    The mean spin <S> of the vapour is taken as 0 (pi light, B = 0): the term in <S>.S of
    the general exchange equation is dropped.
    Optical and excited elements are untouched.
    """
    n = basis.energy.size
    total = np.zeros((n * n, n * n), dtype=complex)
    for s in electron_spin_operators(basis):
        total += np.kron(s, s.T)
    ground_diagonal = (basis.ground[:, None] * n + basis.ground[None, :]).reshape(-1)
    total[ground_diagonal, ground_diagonal] -= ELECTRON_SPIN_CASIMIR
    return total


def delta_m_sector(basis: Basis) -> np.ndarray:
    """Indices of the delta-m = 0 sector in x: all populations, then pairs with equal m."""
    n = basis.energy.size
    indices = list(range(n))
    k = n
    for i in range(n):
        for j in range(i + 1, n):
            if basis.labels[i].m == basis.labels[j].m:
                indices.extend((k, k + 1))
            k += 2
    return np.array(indices, dtype=int)


def _restrict_matrix(matrix: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Rows and columns of a square matrix at the kept indices."""
    return matrix[np.ix_(keep, keep)]


def restrict(sup: SuperOperators, keep: np.ndarray) -> SuperOperators:
    """Restrict the superoperators to the kept real coordinates x.

    Index 0 must stay kept, so the population of level 0 is still x[0].
    """
    return SuperOperators(
        constant=_restrict_matrix(sup.constant, keep),
        detuning={line: _restrict_matrix(m, keep) for line, m in sup.detuning.items()},
        rabi={line: _restrict_matrix(m, keep) for line, m in sup.rabi.items()},
        self_broadening={
            line: _restrict_matrix(m, keep) for line, m in sup.self_broadening.items()
        },
        transit=_restrict_matrix(sup.transit, keep),
        ground_relaxation=_restrict_matrix(sup.ground_relaxation, keep),
        trapping={line: _restrict_matrix(m, keep) for line, m in sup.trapping.items()},
        thermal=sup.thermal[keep],
        trace_row=sup.trace_row[keep],
        readout={line: row[keep] for line, row in sup.readout.items()},
    )


def build_full_superoperators(
    basis: Basis, coherence_factor: float | None = None
) -> SuperOperators:
    """Build the fixed superoperators of a basis, on all real coordinates.

    The coherence_factor only affects the hyperfine basis; the Zeeman basis uses the Happer
    spin-exchange form.

    Args:
        basis: Level basis of one isotope.
        coherence_factor: Ground coherence factor for different-F spin exchange, or None to
            use (6I+1)/(8I+4) for the isotope's nuclear spin.

    Returns:
        The SuperOperators of the basis, in the real coordinates x.
    """
    if coherence_factor is None:
        factor = _default_coherence_factor(ISOTOPES[basis.isotope].nuclear_spin)
    else:
        factor = coherence_factor
    n = basis.energy.size
    v, w = hermitian_maps(n)
    constant = np.zeros((n * n, n * n), dtype=complex)
    constant += commutator(np.diag(basis.energy))
    for line in basis.lines:
        for jump in basis.decay[line]:
            constant += basis.decay_rate[line] * dissipator(jump)
    return SuperOperators(
        constant=to_real(constant, v, w),
        detuning={
            line: to_real(
                commutator(-np.diag(_projector(n, basis.excited[line]))), v, w
            )
            for line in basis.lines
        },
        rabi={
            line: to_real(commutator(-0.5 * basis.pi_dipole[line]), v, w)
            for line in basis.lines
        },
        self_broadening={
            line: to_real(
                np.diag(
                    -0.5
                    * coherence_mask(n, basis.ground, basis.excited[line]).reshape(-1)
                ),
                v,
                w,
            )
            for line in basis.lines
        },
        transit=-np.eye(n * n),
        ground_relaxation=to_real(_ground_relaxation(basis, factor), v, w),
        trapping={
            line: to_real(trapping_complex(basis, line), v, w) for line in basis.lines
        },
        thermal=(w @ np.diag(basis.rho_thermal).reshape(-1)).real,
        trace_row=np.array([1.0] * n + [0.0] * (n * n - n)),
        readout={line: _line_readout(basis, line, v) for line in basis.lines},
    )


def _ground_relaxation(basis: Basis, coherence_factor: float) -> np.ndarray:
    """Complex spin-exchange superoperator: Happer form for Zeeman, F-coherence form otherwise."""
    if basis.resolution == "zeeman":
        return spin_exchange_complex(basis)
    else:
        return ground_relaxation_complex(basis, coherence_factor)


def build_superoperators(
    basis: Basis, coherence_factor: float | None = None
) -> SuperOperators:
    """Build the superoperators of a basis, restricted to the delta-m = 0 sector for Zeeman.

    Args:
        basis: Level basis of one isotope.
        coherence_factor: Ground coherence factor for different-F spin exchange (hyperfine
            basis only), or None for (6I+1)/(8I+4).

    Returns:
        The SuperOperators of the basis, in the real coordinates x.
    """
    sup = build_full_superoperators(basis, coherence_factor)
    if basis.resolution == "zeeman":
        return restrict(sup, delta_m_sector(basis))
    else:
        return sup


_SUPEROPERATORS: dict[int, tuple[Basis, SuperOperators]] = {}


def _superoperators(basis: Basis) -> SuperOperators:
    """build_superoperators(basis), built once per basis object and kept alive with it (as native.plan)."""
    key = id(basis)
    if key not in _SUPEROPERATORS:
        _SUPEROPERATORS[key] = (basis, build_superoperators(basis))
    return _SUPEROPERATORS[key][1]
