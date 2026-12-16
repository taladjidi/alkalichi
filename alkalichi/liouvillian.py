"""Real superoperators of the optical Bloch equations, in the Hermitian coordinates x.

Conventions:
    - Row-major vec: vec(rho)[i*n + j] = rho[i, j], so vec(A rho B) = kron(A, B.T) vec(rho).
    - Real coordinates x (length n*n): x[:n] holds the populations rho_ii; then, for each pair
      i < j in lexicographic order, Re rho_ij followed by Im rho_ij.
      vec(rho) = V x and x = W vec(rho).
    - Hamiltonian in the rotating frame of the drives, in rad/s, one field per driven line l:
      H = diag(energy) - sum_l [Delta_l * P_e(l) + (Omega_l / 2) * d_l],
      with Delta_l = omega_L,l - omega_0(l centroid) and d_l the line's dipole along its
      polarisation (pi_dipole along the quantisation axis z). The excited manifold of each line
      rotates at its own laser frequency and every energy is measured from its manifold's
      centroid, so one frame exists for any set of drives on distinct lines
      (notes/design/solvers.md D-two-fields). A field's coupling to the other line, 15 nm
      away, is dropped (rotating-wave approximation).
    - Polarisation: linear, along lab x or y (LAB_POLARISATIONS), the beams propagating along
      lab z. With B = 0 only the angles between the polarisations matter, so the quantisation
      axis z is put along a beam's polarisation (quantisation_axes): one beam or parallel
      beams drive pi transitions only (Delta m = 0 sector), and an orthogonal beam drives
      sigma+ and sigma- along the atom's x axis (half-turn sector).
    - Collisional dephasing (self_broadening[l], per unit Gamma_self,l): Gamma_self,l / 2 on
      the optical coherences of line l, and on the coherences between the excited levels of
      l and of another line, so that the D1-D2 excited coherence dephases at
      (Gamma_self,D1 + Gamma_self,D2) / 2 (docs/reference/approximations.md).
    - Equation of motion: dx/dt = L x + Gamma_t x_th, with
      L = constant + sum_l [Delta_l*detuning[l] + Omega_l*rabi[l]]
      + sum_l Gamma_self,l*self_broadening[l] + Gamma_t*transit + R_SE*ground_relaxation
      + sum_l R_trap,l*trapping[l] (steady.assemble_drives), and, with excitation transfer on,
      + sum_j c_j*transfer[l][j] (steady.assemble_liouvillian; excitation_transfer_complex).
"""

import functools
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import NamedTuple

import numpy as np
from jax import tree_util
from sympy import Rational
from sympy.physics.wigner import clebsch_gordan

from alkalichi.basis import Basis, Level, _to_rational
from alkalichi.constants import (
    GROUND_J,
    ISOTOPES,
    TRANSFER_ISOTOPE,
    TRANSFER_LINE,
    TRANSFER_MODEL,
    TransferModel,
)

ELECTRON_SPIN_CASIMIR = (
    0.75  # dimensionless; S(S+1) for S = 1/2, Happer form S.rho.S - 3/4 rho
)
IMAG_TOLERANCE = 1e-9  # relative; W L V must be real for a Hermiticity-preserving L
# Dimensionless; notes/research/collisions.md: default ground coherence factor (6I+1)/(8I+4).
COHERENCE_NUMERATOR_SLOPE = 6.0
COHERENCE_NUMERATOR_OFFSET = 1.0
COHERENCE_DENOMINATOR_SLOPE = 8.0
COHERENCE_DENOMINATOR_OFFSET = 4.0
QUANTISATION_AXIS = (
    "z"  # atom axis: a field along it drives pi (Delta m = 0) transitions
)
ORTHOGONAL_AXIS = "x"  # atom axis of a polarisation orthogonal to the quantisation axis
LAB_POLARISATIONS = ("x", "y")  # lab axes of a linear polarisation; beams along lab z
DEFAULT_POLARISATION = "x"  # lab polarisation when none is given


@dataclass(frozen=True)
class SuperOperators:
    """Fixed superoperators of one basis, all real except the readout vectors.

    Attributes:
        constant: Hamiltonian and decay part of L, (n*n, n*n).
        detuning: Line name mapped to its detuning superoperator per rad/s of Delta.
        rabi: Line name mapped to its Rabi superoperator per rad/s of Omega, for the line's
            polarisation (build_superoperators).
        self_broadening: Line name mapped to its collisional dephasing superoperator per unit
            Gamma_self (_dephasing_mask).
        transit: Transit-loss superoperator, -I.
        ground_relaxation: Spin-exchange superoperator per unit R_SE.
        trapping: Line name mapped to its radiation-trapping superoperators per unit R_trap,
            one per ground hyperfine level F in ascending F, (n_F, n*n, n*n) (trapping_complex).
        emission: Line name mapped to its rows, one per ground F in ascending F, (n_F, n*n),
            giving the spontaneous decay into F per unit Gamma, Tr[sum_J J^T P_F J rho]
            (emission_rows).
        thermal: Source vector W vec(diag(rho_thermal)).
        trace_row: Row that returns the trace of x.
        readout: Line name mapped to the complex row giving sum_ge mu_ge rho_eg, with mu the
            line's dipole along its polarisation.
        transfer: Line name mapped to its excitation-transfer superoperators per unit rate,
            (2 n_F + 2 J', n*n, n*n): O_F (excited atom, partner in ground F), S_F (ground atom,
            partner falling to ground F), each per ascending F, then E_k (excited multipole k
            relaxed), k = 1..2J' (excitation_transfer_complex). Only TRANSFER_LINE of a
            TRANSFER_ISOTOPE Zeeman basis has them; empty otherwise.
        transfer_rows: Line name mapped to its mean-field rows (2 n_F, n*n): Tr[P_F rho] (the
            ground population of F), then Tr[P_F Down(rho_e)] (the ground F an excited atom
            falls into), per ascending F (transfer_rows); same lines as transfer.
        axes: (line, atom axis) pairs, one per line (quantisation_axes): the polarisation of
            each line in the atom frame, which fixes the sector (polarisation_sector). Empty
            for superoperators built by hand: every line along z.
    """

    constant: np.ndarray
    detuning: dict[str, np.ndarray]
    rabi: dict[str, np.ndarray]
    self_broadening: dict[str, np.ndarray]
    transit: np.ndarray
    ground_relaxation: np.ndarray
    trapping: dict[str, np.ndarray]
    emission: dict[str, np.ndarray]
    thermal: np.ndarray
    trace_row: np.ndarray
    readout: dict[str, np.ndarray]
    transfer: dict[str, np.ndarray] = field(default_factory=dict)
    transfer_rows: dict[str, np.ndarray] = field(default_factory=dict)
    axes: tuple[tuple[str, str], ...] = ()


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
        "emission",
        "thermal",
        "trace_row",
        "readout",
        "transfer",
        "transfer_rows",
    ],
    meta_fields=["axes"],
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


def _coherence_mask(n: int, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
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


def _absorption_jumps(basis: Basis, line: str) -> tuple[np.ndarray, ...]:
    """Unit-rate absorption jumps K = W^1/2 J^T W^-1/2 of the decay jumps J of one line.

    W is the diagonal of the level degeneracies (1 per Zeeman sublevel, 2F+1 per hyperfine
    level), so K_eg^2 / J_ge^2 = W_e / W_g: the Einstein relation g_g B_ge = g_e B_eg between
    the absorption and stimulated-emission rates of one transition. The decay jumps are real.
    """
    weight = np.sqrt([_level_degeneracy(level) for level in basis.labels])
    return tuple(
        weight[:, None] * jump.T / weight[None, :] for jump in basis.decay[line]
    )


def ground_projectors(basis: Basis) -> np.ndarray:
    """Projectors P_F on the ground levels of each hyperfine F, ascending F, (n_F, n, n)."""
    values = sorted({basis.labels[g].f for g in basis.ground})
    return np.array(
        [
            np.diag(
                [
                    float(i in basis.ground and level.f == f)
                    for i, level in enumerate(basis.labels)
                ]
            )
            for f in values
        ]
    )


def trapping_complex(basis: Basis, line: str) -> np.ndarray:
    """Complex radiation-trapping superoperators of one line per unit R_trap, one per ground F, s^-1.

    Broadband, isotropic, unpolarised light with a flat spectrum over each group of lines
    F' -> F that share a ground level F (Matsko et al. 2001,
    https://arxiv.org/pdf/quant-ph/0101147#page=5 eq. 1, generalised from a two-level atom to the
    decay jumps of the basis): group F is r * sum_J [D(P_F J) + D(K P_F)], with K from
    _absorption_jumps and P_F from ground_projectors, i.e. stimulated emission into F and
    absorption from F at the same rate r per unit line strength. The groups of F = 1 and F = 2
    of Rb87 are 6.8 GHz apart, many Doppler widths, so a trapped photon of group F is absorbed
    only by atoms in F and each group has its own rate (Steck Rb87
    https://steck.us/alkalidata/rubidium87numbers.pdf#page=26 Fig. 2; the light is not coherent
    across groups, so the F = 1 to F = 2 cross terms of D(J) are left out). R_trap,F is the
    absorption rate of a ground sublevel of F, r = R / (sum_g rho_th,g sum_K (K^T K)_gg): every
    ground sublevel of F absorbs at R_trap,F, and an excited sublevel is stimulated down to F at
    R_trap,F times its share of the line strength into F, which sums over F to g_g / g_e for
    equal rates on a full J -> J' line (sum rule of the Wigner 6-j symbols).

    Returns:
        Shape (n_F, n*n, n*n), ascending F.
    """
    n = basis.energy.size
    absorption = _absorption_jumps(basis, line)
    uptake = sum(np.diag(k.T @ k) for k in absorption)
    scale = 1 / float(np.dot(basis.rho_thermal, uptake))
    groups = []
    for projector in ground_projectors(basis):
        total = np.zeros((n * n, n * n), dtype=complex)
        for jump, absorb in zip(basis.decay[line], absorption, strict=True):
            total += dissipator(projector @ jump) + dissipator(absorb @ projector)
        groups.append(scale * total)
    return np.array(groups)


def emission_rows(basis: Basis, line: str, v: np.ndarray) -> np.ndarray:
    """Real rows (n_F, n*n), ascending F, giving the decay into ground F per unit Gamma of the line.

    Row F is Tr[A_F rho] with A_F = sum_J J^T P_F J over the line's decay jumps J, so that
    Gamma Tr[A_F rho] is the rate of spontaneous photons of group F (trapping_complex); the
    rows sum over F to the excited population of the line.
    """
    rows = []
    for projector in ground_projectors(basis):
        decay = sum(
            (projector @ jump).T @ (projector @ jump) for jump in basis.decay[line]
        )
        rows.append((decay.T.reshape(-1) @ v).real)
    return np.array(rows)


def component_readouts(basis: Basis, line: str, v: np.ndarray) -> np.ndarray:
    """Complex readout rows (n_F, n*n), ascending F, of the lines F' -> F of each ground F.

    Row F gives sum_(g in F, e) mu_ge rho_eg with the dipole along the quantisation axis
    (axis_dipole), so the rows sum over F to the readout of a line along it. In linear response
    from a state diagonal in the ground levels a coherence rho_eg is driven by rho_gg alone,
    so row F reads the polarisation of the atoms in F: the absorption of the component F
    (trapping.component_spectra), the light that only atoms in F re-absorb (trapping_complex).
    """
    dipole = axis_dipole(basis, line, QUANTISATION_AXIS)
    return np.array(
        [
            _line_readout(basis, line, projector @ dipole, v)
            for projector in ground_projectors(basis)
        ]
    )


def component_transfer(basis: Basis, line: str) -> np.ndarray:
    """Probability C[G, F] that an atom excited by the light of group G decays into ground F.

    The light of group G (the lines F' -> G, trapping_complex) is absorbed by the thermal
    ground population of G, which fills the excited levels as
    sum_K (K P_G rho_th P_G K^T)_ee, K from _absorption_jumps (Einstein relation, so the
    strength of each line F' -> G); level e decays into F with the branching ratio
    (A_F)_ee / sum_F (A_F)_ee, A_F = sum_J J^T P_F J (emission_rows). On a full J -> J' line
    this is C[G, F] = sum_F' S_GF' beta_F'F, with Steck's relative strengths
    S_GF' = (2F' + 1)(2J + 1) {J J' 1; F' G I}^2 (Steck Rb87 eqs. 40-41,
    https://steck.us/alkalidata/rubidium87numbers.pdf#page=10; values in Table 8,
    https://steck.us/alkalidata/rubidium87numbers.pdf#page=20) and the branching
    ratios beta_F'F = S_FF' (2F + 1)(2J' + 1) / ((2F' + 1)(2J + 1)), which sum to 1 over F
    (every excited sublevel decays at Gamma). Rows sum to 1, and
    p_th,G C[G, F] = p_th,F C[F, G] (detailed balance, p_th,F the thermal share of F).

    Returns:
        C, shape (n_F, n_F), ascending F.
    """
    absorption = _absorption_jumps(basis, line)
    thermal = np.diag(basis.rho_thermal)
    projectors = ground_projectors(basis)
    excitation = np.array(
        [
            sum(
                k @ projector @ thermal @ projector @ k.T for k in absorption
            ).diagonal()
            for projector in projectors
        ]
    )
    branching = np.array(
        [
            sum(
                (projector @ j).T @ (projector @ j) for j in basis.decay[line]
            ).diagonal()
            for projector in projectors
        ]
    )
    transfer = excitation @ branching.T
    return transfer / transfer.sum(axis=1, keepdims=True)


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


def _line_readout(
    basis: Basis, line: str, dipole: np.ndarray, v: np.ndarray
) -> np.ndarray:
    """Complex row giving sum_ge mu_ge rho_eg for one line, mu_ge = dipole[g, e]."""
    n = basis.energy.size
    ground = basis.ground
    excited = basis.excited[line]
    c = np.zeros((n, n), dtype=complex)
    c[np.ix_(excited, ground)] = dipole[np.ix_(ground, excited)].T
    return c.reshape(-1) @ v


def quantisation_axes(
    basis: Basis, polarisation: Mapping[str, str] | None
) -> dict[str, str]:
    """Atom-frame axis of every line's polarisation, with z along one beam's polarisation.

    The quantisation axis is the lab polarisation of the first line of basis.lines that is
    given (lab x if none is). A line given along it, or not given, is along the atom's z
    (QUANTISATION_AXIS); a line given orthogonal to it is along the atom's x
    (ORTHOGONAL_AXIS). So one beam, or parallel beams, need only the Delta m = 0 sector.

    Args:
        basis: Level basis.
        polarisation: Line name mapped to its lab polarisation in LAB_POLARISATIONS, the beams
            propagating along lab z; None for every line along lab x.

    Returns:
        Every line of basis.lines mapped to its atom axis.

    Raises:
        ValueError: If a line is not in the basis or a polarisation not in LAB_POLARISATIONS.
    """
    given = {} if polarisation is None else dict(polarisation)
    unknown = sorted(set(given) - set(basis.lines))
    if unknown:
        raise ValueError(f"lines {unknown} are not in the basis lines {basis.lines}")
    for lab in given.values():
        if lab not in LAB_POLARISATIONS:
            raise ValueError(
                f"unknown polarisation {lab!r}; allowed: {LAB_POLARISATIONS} (beams along z)"
            )
    first = [given[line] for line in basis.lines if line in given]
    reference = first[0] if first else DEFAULT_POLARISATION
    return {
        line: QUANTISATION_AXIS
        if given.get(line, reference) == reference
        else ORTHOGONAL_AXIS
        for line in basis.lines
    }


def axis_dipole(basis: Basis, line: str, axis: str) -> np.ndarray:
    """Dipole matrix (n, n) of one line along an atom axis, in units of <J||er||J'>.

    The hyperfine basis has one effective, isotropic coupling, pi_dipole, for every axis.

    Raises:
        ValueError: If a Zeeman basis has no transverse dipoles for the line (hand-built).
    """
    if axis == QUANTISATION_AXIS or basis.resolution == "hyperfine":
        return basis.pi_dipole[line]
    elif axis not in basis.transverse_dipole.get(line, {}):
        raise ValueError(
            f"the basis has no {axis!r} dipole for {line}: set Basis.transverse_dipole"
        )
    else:
        return basis.transverse_dipole[line][axis]


def _transverse_levels(basis: Basis, axes: Mapping[str, str]) -> np.ndarray:
    """(n,) 1 on the excited levels of every line polarised off the atom's z, else 0."""
    marks = np.zeros(basis.energy.size, dtype=int)
    for line, axis in axes.items():
        if axis != QUANTISATION_AXIS:
            marks[basis.excited[line]] = 1
    return marks


def half_turn_sector(basis: Basis, axes: Mapping[str, str]) -> np.ndarray:
    """Indices in x of the sector of a half-turn about z: all populations, then pairs (i, j) of equal parity.

    The parity of level i is m_i + t_i mod 2, t_i = 1 on the excited levels of a line
    polarised along the atom's x or y (a field odd under the half-turn) and 0 elsewhere. Pi
    and sigma couplings, decay, spin exchange and trapping keep it (tests/test_liouvillian.py).
    """
    n = basis.energy.size
    parity = (
        np.array([level.m for level in basis.labels]) + _transverse_levels(basis, axes)
    ) % 2
    indices = list(range(n))
    k = n
    for i in range(n):
        for j in range(i + 1, n):
            if parity[i] == parity[j]:
                indices.extend((k, k + 1))
            k += 2
    return np.array(indices, dtype=int)


def polarisation_sector(basis: Basis, axes: Mapping[str, str]) -> np.ndarray:
    """Smallest invariant index set of a Zeeman basis for the atom axes of its lines.

    Delta m = 0 (delta_m_sector) when every line is along the atom's z; otherwise the
    half-turn sector (half_turn_sector), about half of the n*n coordinates.
    """
    if all(axis == QUANTISATION_AXIS for axis in axes.values()):
        return delta_m_sector(basis)
    else:
        return half_turn_sector(basis, axes)


def _dephasing_mask(basis: Basis, line: str) -> np.ndarray:
    """(n, n) 1 where Gamma_self of a line dephases at Gamma_self / 2, else 0.

    The optical coherences of the line, and the coherences between its excited levels and
    another line's: each excited level is dephased independently, so the D1-D2 excited
    coherence gets (Gamma_self,D1 + Gamma_self,D2) / 2. A one-line basis has no such pair.
    """
    n = basis.energy.size
    mask = _coherence_mask(n, basis.ground, basis.excited[line])
    for other in basis.lines:
        if other != line:
            mask = mask + _coherence_mask(n, basis.excited[line], basis.excited[other])
    return mask


def _uncoupled_states(nuclear_spin: Fraction) -> list[tuple[Rational, Rational]]:
    """Uncoupled (m_I, m_S) pairs: m_I = I..-I, each with m_S = +1/2 then -1/2."""
    spin = _to_rational(nuclear_spin)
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
    """Clebsch-Gordan rows <S m_S, I m_I | F m>: one per ground Zeeman level, columns in the uncoupled basis; the electron spin is coupled first, then the nucleus, as in the dipoles (Steck eqs. 35-36)."""
    spin = _to_rational(ISOTOPES[basis.isotope].nuclear_spin)
    u = np.zeros((basis.ground.size, len(states)))
    for row, index in enumerate(basis.ground):
        label = basis.labels[index]
        for col, (m_i, m_s) in enumerate(states):
            coupling = clebsch_gordan(
                Rational(1, 2), spin, Rational(label.f), m_s, m_i, Rational(label.m)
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
    The mean spin <S> of the vapour is taken as 0 (linear light, B = 0): the term in <S>.S
    of the general exchange equation is dropped. Parallel or orthogonal linear drives on two
    lines keep <S> = 0 (half-turns about their axes; tests/test_two_beam.py).
    Optical and excited elements are untouched.
    """
    n = basis.energy.size
    total = np.zeros((n * n, n * n), dtype=complex)
    for s in electron_spin_operators(basis):
        total += np.kron(s, s.T)
    ground_diagonal = (basis.ground[:, None] * n + basis.ground[None, :]).reshape(-1)
    total[ground_diagonal, ground_diagonal] -= ELECTRON_SPIN_CASIMIR
    return total


def _projections(spin: Rational) -> list[Rational]:
    """Projections m = spin, spin - 1, ..., -spin."""
    return [spin - k for k in range(int(2 * spin) + 1)]


def electron_coupling(
    basis: Basis, indices: np.ndarray, electron_spin: Rational
) -> np.ndarray:
    """Clebsch-Gordan matrix from the levels |F m> at indices to the uncoupled |m_I m_J>.

    Rows: the levels; columns: (m_I, m_J), m_I outer, each descending. Coupling order J then
    I, <J m_J I m_I | F m>, the order of the basis dipoles: in it the pi dipole of a Zeeman
    basis is 1_I x d_J (tests/test_transfer.py).

    Args:
        basis: Zeeman basis.
        indices: Level indices, all of one electronic manifold.
        electron_spin: J of that manifold.

    Returns:
        Shape (len(indices), (2I+1)(2J+1)), orthogonal when indices is the whole manifold.
    """
    spin = _to_rational(ISOTOPES[basis.isotope].nuclear_spin)
    columns = [
        (m_i, m_j) for m_i in _projections(spin) for m_j in _projections(electron_spin)
    ]
    u = np.zeros((len(indices), len(columns)))
    for row, index in enumerate(indices):
        label = basis.labels[index]
        for col, (m_i, m_j) in enumerate(columns):
            u[row, col] = float(
                clebsch_gordan(
                    electron_spin, spin, Rational(label.f), m_j, m_i, Rational(label.m)
                )
            )
    return u


def spherical_tensors(spin: Rational, rank: int) -> np.ndarray:
    """Orthonormal spherical tensors T^k_q of one spin, q = -k..k, shape (2k+1, 2J+1, 2J+1).

    (T^k_q)_ab = (-1)^(J - m_b) <J m_a J -m_b | k q> (real), so T^1_0 = J_z / |J_z|.
    """
    values = _projections(spin)
    out = np.zeros((2 * rank + 1, len(values), len(values)))
    for q in range(-rank, rank + 1):
        for a, m_a in enumerate(values):
            for b, m_b in enumerate(values):
                sign = (-1) ** int(spin - m_b)
                out[q + rank, a, b] = sign * float(
                    clebsch_gordan(spin, spin, rank, m_a, -m_b, q)
                )
    return out


def electron_map(
    block: np.ndarray,
    u_source: np.ndarray,
    u_target: np.ndarray,
    t_source: np.ndarray,
    t_target: np.ndarray,
    weight: float,
) -> np.ndarray:
    """Replace the electron of a block of one manifold by one of the target manifold.

    The nucleus is kept; the new electron is isotropic plus weight times the orientation
    (rank 1) of the old one, sum_q T^1_q(target) Tr_J[T^1_q(source) rho]. The map conserves
    the trace.

    Args:
        block: Density-matrix block on the source levels (coupled basis).
        u_source: electron_coupling of the source levels.
        u_target: electron_coupling of the target levels.
        t_source: spherical_tensors(J_source, 1).
        t_target: spherical_tensors(J_target, 1).
        weight: Orientation weight (memory times the ratio of the population normalisations).

    Returns:
        The block on the target levels (coupled basis).
    """
    n_source, n_target = t_source.shape[-1], t_target.shape[-1]
    n_i = block.shape[0] // n_source
    uncoupled = (u_source.T @ block @ u_source).reshape(n_i, n_source, n_i, n_source)
    nuclear = np.einsum("iaja->ij", uncoupled)
    out = np.einsum("ij,ab->iajb", nuclear, np.eye(n_target) / n_target)
    orientation = np.einsum("qab,iajb->qij", t_source, uncoupled)
    out = out + weight * np.einsum("qab,qij->iajb", t_target, orientation)
    return u_target @ out.reshape(n_i * n_target, n_i * n_target) @ u_target.T


def multipole_relaxation(
    block: np.ndarray, u_excited: np.ndarray, tensors: np.ndarray
) -> np.ndarray:
    """-Pi_k(block): minus the projection of a block on the electron multipole k, nucleus kept."""
    n_j = tensors.shape[-1]
    n_i = block.shape[0] // n_j
    uncoupled = (u_excited.T @ block @ u_excited).reshape(n_i, n_j, n_i, n_j)
    nuclear = np.einsum("qab,iajb->qij", tensors, uncoupled)
    out = -np.einsum("qab,qij->iajb", tensors, nuclear)
    return u_excited @ out.reshape(block.shape) @ u_excited.T


def block_superoperator(
    n: int, source: np.ndarray, target: np.ndarray, block_map
) -> np.ndarray:
    """Complex superoperator (row-major vec) of rho[source, source] -> block_map(...) at [target, target]."""
    out = np.zeros((n * n, n * n), dtype=complex)
    rows = (target[:, None] * n + target[None, :]).reshape(-1)
    for a, i in enumerate(source):
        for b, j in enumerate(source):
            unit = np.zeros((source.size, source.size))
            unit[a, b] = 1.0
            out[rows, i * n + j] = block_map(unit).reshape(-1)
    return out


def _project_after(block: np.ndarray, block_map, projector: np.ndarray) -> np.ndarray:
    """P block_map(block) P."""
    return projector @ block_map(block) @ projector


def _project_before(block: np.ndarray, block_map, projector: np.ndarray) -> np.ndarray:
    """block_map(P block P)."""
    return block_map(projector @ block @ projector)


def _anticommutator_loss(block: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """-1/2 {weight, block}."""
    return -0.5 * (weight @ block + block @ weight)


def _adjoint_weight(block_map, size: int, projector: np.ndarray) -> np.ndarray:
    """M with Tr[M b] = Tr[P block_map(b)] for every block b of the given size (block_map adjoint at P)."""
    out = np.zeros((size, size))
    for a in range(size):
        for b in range(size):
            unit = np.zeros((size, size))
            unit[a, b] = 1.0
            out[b, a] = np.trace(projector @ block_map(unit))
    return out


class _TransferMaps(NamedTuple):
    """Down (excited -> ground) and Up (ground -> excited) electron maps of one line, and the blocks they act on."""

    excited: np.ndarray  # level indices
    ground: np.ndarray  # level indices
    u_excited: np.ndarray  # electron_coupling
    down: functools.partial
    up: functools.partial
    projectors: np.ndarray  # P_F on the ground block, (n_F, n_g, n_g)


def _transfer_maps(basis: Basis, line: str, memory: float) -> _TransferMaps:
    """Electron maps of a Zeeman basis' line with memory m of the orientation.

    The population-normalised orientation p = rho^1 / rho^0 is kept to m, with rho^0 =
    Tr / sqrt(2J + 1): rho_g^1 = m sqrt(2) rho_e^1 falling (J' = 3/2 -> J = 1/2), and back
    rho_e^1 = (m / sqrt(2)) rho_g^1; in general the weight is m sqrt((2J_s + 1) / (2J_t + 1)),
    source s and target t.
    """
    excited, ground = np.asarray(basis.excited[line]), np.asarray(basis.ground)
    j_excited = _to_rational(ISOTOPES[basis.isotope].lines[line].excited_j)
    j_ground = _to_rational(GROUND_J)
    u_excited = electron_coupling(basis, excited, j_excited)
    u_ground = electron_coupling(basis, ground, j_ground)
    t_excited, t_ground = (
        spherical_tensors(j_excited, 1),
        spherical_tensors(j_ground, 1),
    )
    ratio = float(np.sqrt(float((2 * j_ground + 1) / (2 * j_excited + 1))))
    down = functools.partial(
        electron_map,
        u_source=u_excited,
        u_target=u_ground,
        t_source=t_excited,
        t_target=t_ground,
        weight=memory / ratio,
    )
    up = functools.partial(
        electron_map,
        u_source=u_ground,
        u_target=u_excited,
        t_source=t_ground,
        t_target=t_excited,
        weight=memory * ratio,
    )
    projectors = ground_projectors(basis)[:, ground][:, :, ground]
    return _TransferMaps(excited, ground, u_excited, down, up, projectors)


def excitation_transfer_complex(
    basis: Basis, line: str, model: TransferModel = TRANSFER_MODEL
) -> np.ndarray:
    """Complex superoperators of the resonant collisions of one line per unit rate, s^-1.

    An excited atom meets a ground atom of the same isotope; Down and Up replace the electron
    (electron_map: isotropic plus model.memory of the orientation), the nucleus a spectator.
    With F_B the partner's ground level and F_A the level an excited atom falls into, and the
    defect weights s[B][A] (cross-F terms between two F_A dropped):
        O_B rho = sum_A s[B][A] (P_A Down(rho_e) P_A - 1/2 {Down^+(P_A), rho_e}): the excited
            atom hands its excitation to a partner in F_B and falls;
        S_A rho = sum_B s[B][A] (Up(P_B rho_g P_B) - 1/2 {P_B, rho_g}): the ground atom in F_B
            takes the excitation of a partner falling to F_A;
        E_k rho = -Pi_k(rho_e): the excited J multipole k relaxes, the excitation kept.
    None touches an optical coherence. Each conserves the trace; the mean fields that weight
    them are the Doppler averages of transfer_rows (susceptibility.class_state).

    Args:
        basis: Zeeman basis containing line.
        line: Line name.
        model: Memory and defect weights.

    Returns:
        Shape (2 n_F + 2J', n*n, n*n): O_F, S_F per ascending F, then E_k, k = 1..2J'.
    """
    n = basis.energy.size
    maps = _transfer_maps(basis, line, model.memory)
    out_units, in_units = [], []
    for projector in maps.projectors:
        weight = _adjoint_weight(maps.down, maps.excited.size, projector)
        gain = functools.partial(
            _project_after, block_map=maps.down, projector=projector
        )
        loss = functools.partial(_anticommutator_loss, weight=weight)
        out_units.append(
            block_superoperator(n, maps.excited, maps.ground, gain)
            + block_superoperator(n, maps.excited, maps.excited, loss)
        )
        gain = functools.partial(
            _project_before, block_map=maps.up, projector=projector
        )
        loss = functools.partial(_anticommutator_loss, weight=projector)
        in_units.append(
            block_superoperator(n, maps.ground, maps.excited, gain)
            + block_superoperator(n, maps.ground, maps.ground, loss)
        )
    defect = np.asarray(model.defect)
    out_terms = np.tensordot(defect, np.array(out_units), axes=1)  # O_B, row B
    in_terms = np.tensordot(defect.T, np.array(in_units), axes=1)  # S_A, row A
    j_excited = _to_rational(ISOTOPES[basis.isotope].lines[line].excited_j)
    elastic = [
        block_superoperator(
            n,
            maps.excited,
            maps.excited,
            functools.partial(
                multipole_relaxation,
                u_excited=maps.u_excited,
                tensors=spherical_tensors(j_excited, rank),
            ),
        )
        for rank in range(1, int(2 * j_excited) + 1)
    ]
    return np.concatenate([out_terms, in_terms, np.array(elastic)])


def transfer_rows(
    basis: Basis, line: str, v: np.ndarray, model: TransferModel = TRANSFER_MODEL
) -> np.ndarray:
    """Real mean-field rows (2 n_F, n*n): Tr[P_F rho], then Tr[P_F Down(rho_e)], ascending F.

    The first n_F give the ground population of F, the last n_F the ground F an excited atom
    would fall into; on a state they sum to the population of the ground and line's levels.
    """
    n = basis.energy.size
    maps = _transfer_maps(basis, line, model.memory)
    rows = []
    for projector in ground_projectors(basis):
        rows.append((projector.T.reshape(-1) @ v).real)
    for projector in maps.projectors:
        weight = np.zeros((n, n))
        weight[np.ix_(maps.excited, maps.excited)] = _adjoint_weight(
            maps.down, maps.excited.size, projector
        )
        rows.append((weight.T.reshape(-1) @ v).real)
    return np.array(rows)


def _whole_manifolds(basis: Basis, line: str) -> bool:
    """True if the basis holds every |F m> of the ground and of the line's excited manifold (electron_coupling is then orthogonal)."""
    nuclear = int(2 * ISOTOPES[basis.isotope].nuclear_spin + 1)
    excited = int(2 * ISOTOPES[basis.isotope].lines[line].excited_j + 1)
    ground = int(2 * GROUND_J + 1)
    return (
        len(basis.excited[line]) == nuclear * excited
        and len(basis.ground) == nuclear * ground
    )


def _transfer_lines(basis: Basis) -> list[str]:
    """Lines of the basis with excitation-transfer terms: TRANSFER_LINE of a TRANSFER_ISOTOPE Zeeman basis with whole manifolds."""
    if basis.resolution == "zeeman" and basis.isotope == TRANSFER_ISOTOPE:
        return [
            line
            for line in basis.lines
            if line == TRANSFER_LINE and _whole_manifolds(basis, line)
        ]
    else:
        return []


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
        trapping={line: m[:, keep][:, :, keep] for line, m in sup.trapping.items()},
        emission={line: rows[:, keep] for line, rows in sup.emission.items()},
        thermal=sup.thermal[keep],
        trace_row=sup.trace_row[keep],
        readout={line: row[keep] for line, row in sup.readout.items()},
        transfer={line: m[:, keep][:, :, keep] for line, m in sup.transfer.items()},
        transfer_rows={line: rows[:, keep] for line, rows in sup.transfer_rows.items()},
        axes=sup.axes,
    )


def build_full_superoperators(
    basis: Basis,
    coherence_factor: float | None = None,
    polarisation: Mapping[str, str] | None = None,
    transfer_model: TransferModel = TRANSFER_MODEL,
) -> SuperOperators:
    """Build the fixed superoperators of a basis, on all real coordinates.

    The coherence_factor only affects the hyperfine basis; the Zeeman basis uses the Happer
    spin-exchange form.

    Args:
        basis: Level basis of one isotope.
        coherence_factor: Ground coherence factor for different-F spin exchange, or None to
            use (6I+1)/(8I+4) for the isotope's nuclear spin.
        polarisation: Line name mapped to its lab polarisation, "x" or "y" (LAB_POLARISATIONS),
            the beams propagating along lab z; a line not given is parallel to the first one
            given; None puts every line along lab x (quantisation_axes).
        transfer_model: Memory and defect weights of the excitation-transfer terms
            (excitation_transfer_complex); TRANSFER_MODEL by default.

    Returns:
        The SuperOperators of the basis, in the real coordinates x. A hyperfine basis has no
        sector to pick, so its axes hold QUANTISATION_AXIS for every line.

    Raises:
        ValueError: If polarisation names a line not in the basis or an unknown axis.
    """
    if coherence_factor is None:
        factor = _default_coherence_factor(ISOTOPES[basis.isotope].nuclear_spin)
    else:
        factor = coherence_factor
    axes = quantisation_axes(basis, polarisation)  # validates the polarisation
    if basis.resolution == "hyperfine":
        # isotropic coupling (axis_dipole): no sector, so every line is stored along z
        axes = dict.fromkeys(basis.lines, QUANTISATION_AXIS)
    return _axis_superoperators(basis, factor, axes, transfer_model)


def _axis_superoperators(
    basis: Basis,
    coherence_factor: float,
    axes: Mapping[str, str],
    transfer_model: TransferModel = TRANSFER_MODEL,
) -> SuperOperators:
    """Superoperators on all real coordinates, each line along its atom axis in axes."""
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
            line: to_real(commutator(-0.5 * axis_dipole(basis, line, axes[line])), v, w)
            for line in basis.lines
        },
        self_broadening={
            line: to_real(
                np.diag(-0.5 * _dephasing_mask(basis, line).reshape(-1)), v, w
            )
            for line in basis.lines
        },
        transit=-np.eye(n * n),
        ground_relaxation=to_real(_ground_relaxation(basis, coherence_factor), v, w),
        trapping={
            line: np.array(
                [to_real(group, v, w) for group in trapping_complex(basis, line)]
            )
            for line in basis.lines
        },
        emission={line: emission_rows(basis, line, v) for line in basis.lines},
        thermal=(w @ np.diag(basis.rho_thermal).reshape(-1)).real,
        trace_row=np.array([1.0] * n + [0.0] * (n * n - n)),
        readout={
            line: _line_readout(basis, line, axis_dipole(basis, line, axes[line]), v)
            for line in basis.lines
        },
        transfer={
            line: np.array(
                [
                    to_real(term, v, w)
                    for term in excitation_transfer_complex(basis, line, transfer_model)
                ]
            )
            for line in _transfer_lines(basis)
        },
        transfer_rows={
            line: transfer_rows(basis, line, v, transfer_model)
            for line in _transfer_lines(basis)
        },
        axes=tuple((line, axes[line]) for line in basis.lines),
    )


def _ground_relaxation(basis: Basis, coherence_factor: float) -> np.ndarray:
    """Complex spin-exchange superoperator: Happer form for Zeeman, F-coherence form otherwise."""
    if basis.resolution == "zeeman":
        return spin_exchange_complex(basis)
    else:
        return ground_relaxation_complex(basis, coherence_factor)


def build_superoperators(
    basis: Basis,
    coherence_factor: float | None = None,
    polarisation: Mapping[str, str] | None = None,
    transfer_model: TransferModel = TRANSFER_MODEL,
) -> SuperOperators:
    """Build the superoperators of a basis, restricted to an invariant sector for Zeeman.

    The sector is polarisation_sector: Delta m = 0 for one beam or parallel beams (the
    default), the half-turn sector for orthogonal beams. The hyperfine basis is not
    restricted, and its polarisation changes nothing (axis_dipole).

    Args:
        basis: Level basis of one isotope.
        coherence_factor: Ground coherence factor for different-F spin exchange (hyperfine
            basis only), or None for (6I+1)/(8I+4).
        polarisation: Line name mapped to its lab polarisation, "x" or "y"; see
            build_full_superoperators.
        transfer_model: Constants of the excitation-transfer terms; see
            build_full_superoperators.

    Returns:
        The SuperOperators of the basis, in the real coordinates x.

    Raises:
        ValueError: If polarisation names a line not in the basis or an unknown axis.
    """
    sup = build_full_superoperators(
        basis, coherence_factor, polarisation, transfer_model
    )
    if basis.resolution == "zeeman":
        return restrict(sup, polarisation_sector(basis, dict(sup.axes)))
    else:
        return sup


_SUPEROPERATORS: dict[int, tuple[Basis, SuperOperators]] = {}


def _superoperators(basis: Basis) -> SuperOperators:
    """build_superoperators(basis), built once per basis object and kept alive with it (as native.plan)."""
    key = id(basis)
    if key not in _SUPEROPERATORS:
        _SUPEROPERATORS[key] = (basis, build_superoperators(basis))
    return _SUPEROPERATORS[key][1]
