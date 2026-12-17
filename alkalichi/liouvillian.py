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
      + sum_j c_j*transfer[l][j] (steady.assemble_liouvillian; transfer_kernel_complex), whose
      last FINE_STRUCTURE_TERMS are the fine-structure collisions when built with them
      (fine_structure_terms).
"""

import dataclasses
import functools
import importlib.resources
import pathlib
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
    TRANSFER_KERNEL_FILE,
    TRANSFER_LINE,
)
from alkalichi.rates import self_broadening_rate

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
# Line whose excited manifold (J' = 1/2, 5P1/2 of Rb) the fine-structure collisions fill from
# TRANSFER_LINE's (J' = 3/2); it is not driven (build_superoperators(fine_structure=True)).
FINE_STRUCTURE_LINE = "D1"
# Hyperfine levels F' = I -+ 1/2 of a J' = 1/2 manifold: the last entries of a fine-structure
# mean field (transfer_levels(fine_structure=True)).
FINE_STRUCTURE_LEVELS = 2
# Terms fine_structure_terms appends to transfer[TRANSFER_LINE]: J' 3/2 -> 1/2, J' 1/2 -> 3/2,
# and the cross-line self-broadening of the J' = 1/2 partners.
FINE_STRUCTURE_TERMS = 3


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
        transfer: Line name mapped to its resonant-collision superoperators per unit rate,
            (n_powers * n_levels, n*n, n*n): the collision kernel's c_j of a partner in each
            level of transfer_levels, power j major (transfer_kernel_complex). Only
            TRANSFER_LINE of a TRANSFER_ISOTOPE Zeeman basis has them; empty otherwise.
        transfer_rows: Line name mapped to its mean-field rows (n_levels, n*n): Tr[P_l rho],
            the population of each level of transfer_levels (transfer_rows); same lines as
            transfer.
        axes: (line, atom axis) pairs, one per line (quantisation_axes): the polarisation of
            each line in the atom frame, which fixes the sector (polarisation_sector). Empty
            for superoperators built by hand: every line along z.
        fine_structure: Whether transfer[TRANSFER_LINE] ends with the FINE_STRUCTURE_TERMS
            fine-structure terms and transfer_rows with the FINE_STRUCTURE_LEVELS rows of
            the J' = 1/2 manifold (fine_structure_terms); False for superoperators built by hand.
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
    fine_structure: bool = False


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
    meta_fields=["axes", "fine_structure"],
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
        (m_i, m_s)
        for m_i in m_i_values
        for m_s in (_to_rational(GROUND_J), -_to_rational(GROUND_J))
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
                _to_rational(GROUND_J),
                spin,
                Rational(label.f),
                m_s,
                m_i,
                Rational(label.m),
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


class TransferKernel(NamedTuple):
    """Rotation-invariant collision kernel of the atoms of one line with isotropic partners.

    A partner in level P, isotropic (rho_P = P_P / (2F + 1)), changes the density matrix of an
    atom at the rate N gamma lambdabar^3 sum_P p_P K_P(rho) (p_P the partner's population
    fraction, rates.transfer_rates), with K_P = sum_k sum_(o, i) c^k_P[o, i] sum_q
    |T^k_q(o)>><<T^k_q(i)|: the block rho[F1, F2] of pair i, read on its multipole k, written
    to pair o. (T^k_q(F1, F2))_(m1 m2) = (-1)^(F2 - m2) <F1 m1 F2 -m2 | k q>
    (transfer_kernel_complex). The coefficients are c_0 + x c_1 + x^2 c_2, x =
    ln(T / TRANSFER_REFERENCE_TEMPERATURE).

    Attributes:
        levels: (manifold, F) of each level, 0 ground and 1 excited, (n_levels, 2), in the
            order of transfer_levels; the partner levels P and those of the pairs.
        pairs: (row level, column level) of each block, indices into levels, (n_pairs, 2).
        entries: (P, k, o, i) of each coefficient, (n_entries, 4).
        coefficients: c_j per entry, (n_powers, n_entries), complex, in N gamma lambdabar^3.
    """

    levels: np.ndarray
    pairs: np.ndarray
    entries: np.ndarray
    coefficients: np.ndarray


@functools.cache
def load_transfer_kernel(path: pathlib.Path | None = None) -> TransferKernel:
    """The TransferKernel of TRANSFER_ISOTOPE on TRANSFER_LINE.

    Args:
        path: A kernel file (kernel_analyse.py's layout); None for the package's TRANSFER_KERNEL_FILE.

    Returns:
        The kernel, cached per path.
    """
    resource = (
        path or importlib.resources.files("alkalichi") / "data" / TRANSFER_KERNEL_FILE
    )
    with resource.open("rb") as handle, np.load(handle) as data:
        return TransferKernel(
            *(np.asarray(data[key]) for key in TransferKernel._fields)
        )


def _manifolds(basis: Basis, line: str, fine_structure: bool) -> list[np.ndarray]:
    """Basis indices of manifolds 0 (ground), 1 (line's excited) and, with fine_structure, 2 (FINE_STRUCTURE_LINE's excited)."""
    manifolds = [np.asarray(basis.ground), np.asarray(basis.excited[line])]
    if fine_structure:
        manifolds.append(np.asarray(basis.excited[FINE_STRUCTURE_LINE]))
    return manifolds


def transfer_levels(
    basis: Basis, line: str, fine_structure: bool = False
) -> tuple[tuple[int, int], ...]:
    """(manifold, F) of the levels the resonant collisions weigh: ground F ascending, then line's excited F' ascending (manifold 0, 1), then with fine_structure FINE_STRUCTURE_LINE's excited F' ascending (manifold 2)."""
    return tuple(
        (manifold, int(f))
        for manifold, members in enumerate(_manifolds(basis, line, fine_structure))
        for f in sorted({basis.labels[i].f for i in members})
    )


def _level_members(
    basis: Basis, line: str, fine_structure: bool = False
) -> list[np.ndarray]:
    """Basis indices of each level of transfer_levels."""
    manifolds = _manifolds(basis, line, fine_structure)
    return [
        np.array([i for i in manifolds[manifold] if basis.labels[i].f == f], dtype=int)
        for manifold, f in transfer_levels(basis, line, fine_structure)
    ]


def transfer_projectors(
    basis: Basis, line: str, fine_structure: bool = False
) -> np.ndarray:
    """Projectors P_l on the levels of transfer_levels, (n_levels, n, n)."""
    n = basis.energy.size
    return np.array(
        [
            np.diag(_projector(n, members))
            for members in _level_members(basis, line, fine_structure)
        ]
    )


@functools.cache
def _coupled_tensors(f_row: int, f_column: int, rank: int) -> np.ndarray:
    """T^k_q(F1, F2), q = -k..k, (2k+1, 2F1+1, 2F2+1), m ascending: (-1)^(F2 - m2) <F1 m1 F2 -m2 | k q>."""
    out = np.zeros((2 * rank + 1, 2 * f_row + 1, 2 * f_column + 1))
    for q in range(-rank, rank + 1):
        for a in range(2 * f_row + 1):
            b = a - f_row + f_column - q  # m2 = m1 - q
            if 0 <= b <= 2 * f_column:
                m_a, m_b = a - f_row, b - f_column
                out[q + rank, a, b] = (-1) ** (f_column - m_b) * float(
                    clebsch_gordan(f_row, f_column, rank, m_a, -m_b, q)
                )
    return out


def _kernel_tensors(
    basis: Basis, line: str, kernel: TransferKernel
) -> tuple[np.ndarray, dict[tuple[int, int], int]]:
    """Every T^k_q(pair) of the kernel embedded in vec(rho), (n_components, n*n), and the row of q = -k per (k, pair)."""
    n = basis.energy.size
    members = _level_members(basis, line)
    order = [np.argsort([basis.labels[i].m for i in m]) for m in members]
    rows, first = [], {}
    for k in range(int(kernel.entries[:, 1].max()) + 1):
        for pair, (a, b) in enumerate(kernel.pairs):
            f_a, f_b = int(kernel.levels[a][1]), int(kernel.levels[b][1])
            if abs(f_a - f_b) <= k <= f_a + f_b:
                first[(k, pair)] = len(rows)
                for tensor in _coupled_tensors(f_a, f_b, k):
                    embedded = np.zeros((n, n))
                    embedded[np.ix_(members[a][order[a]], members[b][order[b]])] = (
                        tensor
                    )
                    rows.append(embedded.reshape(-1))
    return np.array(rows), first


def transfer_kernel_complex(
    basis: Basis, line: str, kernel: TransferKernel
) -> np.ndarray:
    """Complex superoperators of a collision kernel per unit rate, one per power and partner level.

    Term j * n_levels + P is sum_k sum_(o, i) c_j^k_P[o, i] sum_q |T^k_q(o)>><<T^k_q(i)|
    (TransferKernel); its rate is rates.transfer_rates[j] times the partner fraction p_P.

    Args:
        basis: Zeeman basis holding every |F m> of the ground and of line's excited manifold.
        line: Line name.
        kernel: The kernel of the basis' isotope on line.

    Returns:
        Shape (n_powers * n_levels, n*n, n*n), power major.

    Raises:
        ValueError: If the kernel's levels are not transfer_levels(basis, line).
    """
    levels = transfer_levels(basis, line)
    if tuple(map(tuple, kernel.levels.tolist())) != levels:
        raise ValueError(
            f"kernel levels {kernel.levels.tolist()} are not the basis levels {levels}"
        )
    tensors, first = _kernel_tensors(basis, line, kernel)
    part, rank, out_pair, in_pair = kernel.entries.T
    size = 2 * rank + 1
    entry = np.repeat(np.arange(rank.size), size)
    q = np.arange(entry.size) - np.repeat(np.cumsum(size) - size, size)
    out_row = np.array([first[(k, o)] for k, o in zip(rank, out_pair, strict=True)])
    in_row = np.array([first[(k, i)] for k, i in zip(rank, in_pair, strict=True)])
    n_powers = kernel.coefficients.shape[0]
    weights = np.zeros((n_powers, len(levels), len(tensors), len(tensors)), complex)
    weights[:, part[entry], out_row[entry] + q, in_row[entry] + q] = (
        kernel.coefficients[:, entry]
    )
    out = tensors.T @ weights.reshape(-1, *weights.shape[2:]) @ tensors
    return out


def transfer_rows(
    basis: Basis, line: str, v: np.ndarray, fine_structure: bool = False
) -> np.ndarray:
    """Real mean-field rows (n_levels, n*n): Tr[P_l rho] per level of transfer_levels."""
    return np.array(
        [
            (p.T.reshape(-1) @ v).real
            for p in transfer_projectors(basis, line, fine_structure)
        ]
    )


def _manifold_coupling(basis: Basis, members: np.ndarray, j: Fraction) -> np.ndarray:
    """<J m_J, I m_I | F m> of each level |F m> of a manifold of electronic J, (len(members), (2J+1)(2I+1)), columns m_J major, both descending (as _uncoupled_states)."""
    spin = _to_rational(ISOTOPES[basis.isotope].nuclear_spin)
    electronic = _to_rational(j)
    m_j = [electronic - k for k in range(int(2 * electronic) + 1)]
    m_i = [spin - k for k in range(int(2 * spin) + 1)]
    return np.array(
        [
            [
                float(
                    clebsch_gordan(
                        electronic,
                        spin,
                        Rational(basis.labels[i].f),
                        a,
                        b,
                        Rational(basis.labels[i].m),
                    )
                )
                for a in m_j
                for b in m_i
            ]
            for i in members
        ]
    )


def _mixing_complex(basis: Basis, source: str, target: str) -> np.ndarray:
    """Complex superoperator of a J-randomising collision from line source's excited manifold to target's, per unit rate.

    T(rho) = 1_J'/(2J' + 1) (x) Tr_J(P rho P) - P rho P, P the source manifold's projector,
    1_J' the target's electronic identity and Tr_J the trace over the source's electronic
    m_J: the nuclear state is kept (the collision acts on the electrons within the
    collision time, far shorter than the hyperfine period), J' is isotropic after it. The
    source manifold block is lost at unit rate; its coherences with other manifolds are
    untouched (their collisional width is in the measured Gamma_self). Trace preserving.
    """
    n = basis.energy.size
    data = ISOTOPES[basis.isotope]
    source_members = np.asarray(basis.excited[source])
    target_members = np.asarray(basis.excited[target])
    source_coupling = _manifold_coupling(
        basis, source_members, data.lines[source].excited_j
    )
    target_coupling = _manifold_coupling(
        basis, target_members, data.lines[target].excited_j
    )
    nuclear = int(2 * data.nuclear_spin + 1)
    target_states = target_coupling.shape[1] // nuclear
    gain = np.zeros((n * n, n * n), dtype=complex)
    for a in range(target_states):
        for b in range(source_coupling.shape[1] // nuclear):
            jump = np.zeros((n, n))
            jump[np.ix_(target_members, source_members)] = (
                target_coupling[:, a * nuclear : (a + 1) * nuclear]
                @ source_coupling[:, b * nuclear : (b + 1) * nuclear].T
            )
            gain += np.kron(jump, jump)
    projector = np.diag(_projector(n, source_members))
    return gain / target_states - np.kron(projector, projector)


def fine_structure_complex(basis: Basis) -> np.ndarray:
    """Complex fine-structure collision superoperators per unit rate, (2, n*n, n*n): TRANSFER_LINE's J' -> FINE_STRUCTURE_LINE's, then back (_mixing_complex)."""
    return np.array(
        [
            _mixing_complex(basis, TRANSFER_LINE, FINE_STRUCTURE_LINE),
            _mixing_complex(basis, FINE_STRUCTURE_LINE, TRANSFER_LINE),
        ]
    )


def cross_line_broadening(isotope: str) -> float:
    """1 - Gamma_self,D1 / Gamma_self,D2 at equal density: the share of TRANSFER_LINE's Gamma_self that a partner in FINE_STRUCTURE_LINE's J' = 1/2 does not give.

    Gamma_self,D2 = 2 pi N [k_D2 (p_5S + p_3/2) + k_D1 p_1/2]: a 5S or 5P3/2 partner
    broadens the D2 line resonantly through D2 (exchange symmetry, rates.self_broadening_rate);
    a 5P1/2 partner broadens its lower level through D1 only.
    """
    lines = ISOTOPES[isotope].lines
    return 1.0 - float(
        self_broadening_rate(FINE_STRUCTURE_LINE, lines[FINE_STRUCTURE_LINE], 1.0)
        / self_broadening_rate(TRANSFER_LINE, lines[TRANSFER_LINE], 1.0)
    )


def _whole_manifolds(basis: Basis, line: str) -> bool:
    """True if the basis holds every |F m> of the ground and of the line's excited manifold (every |F m> the kernel's tensors T^k_q act on)."""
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


def dark_line_sector(basis: Basis, line: str) -> np.ndarray:
    """Indices in x of all populations and pairs (i, j) unless exactly one of i, j is an excited level of line.

    Invariant when line is not driven and its light is incoherent (trapping): no term then
    creates a coherence between line's excited manifold and another manifold.
    """
    n = basis.energy.size
    dark = np.zeros(n, dtype=bool)
    dark[np.asarray(basis.excited[line])] = True
    indices = list(range(n))
    k = n
    for i in range(n):
        for j in range(i + 1, n):
            if dark[i] == dark[j]:
                indices.extend((k, k + 1))
            k += 2
    return np.array(indices, dtype=int)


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
        fine_structure=sup.fine_structure,
    )


def build_full_superoperators(
    basis: Basis,
    coherence_factor: float | None = None,
    polarisation: Mapping[str, str] | None = None,
    transfer_kernel: TransferKernel | None = None,
    fine_structure: bool = False,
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
        transfer_kernel: Collision kernel of the excitation-transfer terms
            (transfer_kernel_complex); None for load_transfer_kernel().
        fine_structure: Whether to append the fine-structure terms to the transfer terms
            of TRANSFER_LINE (fine_structure_terms) and FINE_STRUCTURE_LINE's levels to its
            mean-field rows; needs check_fine_structure_basis.

    Returns:
        The SuperOperators of the basis, in the real coordinates x. A hyperfine basis has no
        sector to pick, so its axes hold QUANTISATION_AXIS for every line.

    Raises:
        ValueError: If polarisation names a line not in the basis or an unknown axis, or
            fine_structure is on with a basis check_fine_structure_basis refuses.
    """
    if coherence_factor is None:
        factor = _default_coherence_factor(ISOTOPES[basis.isotope].nuclear_spin)
    else:
        factor = coherence_factor
    axes = quantisation_axes(basis, polarisation)  # validates the polarisation
    if basis.resolution == "hyperfine":
        # isotropic coupling (axis_dipole): no sector, so every line is stored along z
        axes = dict.fromkeys(basis.lines, QUANTISATION_AXIS)
    kernel = load_transfer_kernel() if transfer_kernel is None else transfer_kernel
    if fine_structure:
        check_fine_structure_basis(basis)
    return _axis_superoperators(basis, factor, axes, kernel, fine_structure)


def check_fine_structure_basis(basis: Basis) -> None:
    """Raise ValueError unless the basis has TRANSFER_LINE's transfer terms and every |F m> of FINE_STRUCTURE_LINE's excited manifold.

    Raises:
        ValueError: If the basis is not a TRANSFER_ISOTOPE Zeeman basis with whole
            TRANSFER_LINE and FINE_STRUCTURE_LINE manifolds.
    """
    if TRANSFER_LINE not in _transfer_lines(basis) or not (
        FINE_STRUCTURE_LINE in basis.lines
        and _whole_manifolds(basis, FINE_STRUCTURE_LINE)
    ):
        raise ValueError(
            f"fine structure needs a {TRANSFER_ISOTOPE} Zeeman basis with whole "
            f"{FINE_STRUCTURE_LINE} and {TRANSFER_LINE} manifolds, got {basis.isotope} "
            f"{basis.resolution} {basis.lines}"
        )


def fine_structure_terms(
    basis: Basis, self_broadening: np.ndarray, v: np.ndarray, w: np.ndarray
) -> np.ndarray:
    """Real fine-structure terms of transfer[TRANSFER_LINE], (FINE_STRUCTURE_TERMS, n*n, n*n).

    fine_structure_complex's down and up, then -cross_line_broadening times
    TRANSFER_LINE's self_broadening (real, per unit Gamma_self): weighted by Gamma_self p_1/2
    it lowers the D2 dephasing to Gamma_self,D2 (1 - cross_line_broadening p_1/2).
    """
    down, up = (to_real(term, v, w) for term in fine_structure_complex(basis))
    return np.array([down, up, -cross_line_broadening(basis.isotope) * self_broadening])


def _transfer_terms(
    basis: Basis,
    line: str,
    transfer_kernel: TransferKernel,
    v: np.ndarray,
    w: np.ndarray,
    fine_structure: np.ndarray | None,
) -> np.ndarray:
    """Real transfer terms of line: the kernel's, then fine_structure's (None for none)."""
    kernel = np.array(
        [
            to_real(term, v, w)
            for term in transfer_kernel_complex(basis, line, transfer_kernel)
        ]
    )
    if fine_structure is None:
        return kernel
    else:
        return np.concatenate([kernel, fine_structure])


def _axis_superoperators(
    basis: Basis,
    coherence_factor: float,
    axes: Mapping[str, str],
    transfer_kernel: TransferKernel,
    fine_structure: bool = False,
) -> SuperOperators:
    """Superoperators on all real coordinates, each line along its atom axis in axes."""
    n = basis.energy.size
    v, w = hermitian_maps(n)
    constant = np.zeros((n * n, n * n), dtype=complex)
    constant += commutator(np.diag(basis.energy))
    for line in basis.lines:
        for jump in basis.decay[line]:
            constant += basis.decay_rate[line] * dissipator(jump)
    self_broadening = {
        line: to_real(np.diag(-0.5 * _dephasing_mask(basis, line).reshape(-1)), v, w)
        for line in basis.lines
    }
    extra = (
        fine_structure_terms(basis, self_broadening[TRANSFER_LINE], v, w)
        if fine_structure
        else None
    )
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
        self_broadening=self_broadening,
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
            line: _transfer_terms(
                basis,
                line,
                transfer_kernel,
                v,
                w,
                extra if line == TRANSFER_LINE else None,
            )
            for line in _transfer_lines(basis)
        },
        transfer_rows={
            line: transfer_rows(
                basis, line, v, fine_structure and line == TRANSFER_LINE
            )
            for line in _transfer_lines(basis)
        },
        axes=tuple((line, axes[line]) for line in basis.lines),
        fine_structure=fine_structure,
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
    transfer_kernel: TransferKernel | None = None,
    fine_structure: bool = False,
) -> SuperOperators:
    """Build the superoperators of a basis, restricted to an invariant sector for Zeeman.

    The sector is polarisation_sector: Delta m = 0 for one beam or parallel beams (the
    default), the half-turn sector for orthogonal beams. The hyperfine basis is not
    restricted, and its polarisation changes nothing (axis_dipole). With fine_structure,
    FINE_STRUCTURE_LINE is not driven: the sector also drops its excited manifold's
    coherences with the other manifolds (dark_line_sector), and its rabi and readout are
    left out (120 of the 196 Delta m = 0 coordinates of Rb87 D1 + D2).

    Args:
        basis: Level basis of one isotope.
        coherence_factor: Ground coherence factor for different-F spin exchange (hyperfine
            basis only), or None for (6I+1)/(8I+4).
        polarisation: Line name mapped to its lab polarisation, "x" or "y"; see
            build_full_superoperators.
        transfer_kernel: Collision kernel of the excitation-transfer terms; see
            build_full_superoperators.
        fine_structure: Whether to add the fine-structure collisions; see
            build_full_superoperators.

    Returns:
        The SuperOperators of the basis, in the real coordinates x.

    Raises:
        ValueError: If polarisation names a line not in the basis or an unknown axis, or
            fine_structure is on with a basis check_fine_structure_basis refuses.
    """
    sup = build_full_superoperators(
        basis, coherence_factor, polarisation, transfer_kernel, fine_structure
    )
    if basis.resolution != "zeeman":
        return sup
    elif fine_structure:
        keep = np.intersect1d(
            polarisation_sector(basis, dict(sup.axes)),
            dark_line_sector(basis, FINE_STRUCTURE_LINE),
        )
        restricted = restrict(sup, keep)
        return dataclasses.replace(
            restricted,
            rabi=_without(restricted.rabi, FINE_STRUCTURE_LINE),
            readout=_without(restricted.readout, FINE_STRUCTURE_LINE),
        )
    else:
        return restrict(sup, polarisation_sector(basis, dict(sup.axes)))


def _without(terms: dict[str, np.ndarray], line: str) -> dict[str, np.ndarray]:
    """The terms but line's."""
    return {name: term for name, term in terms.items() if name != line}


_SUPEROPERATORS: dict[tuple[int, bool], tuple[Basis, SuperOperators]] = {}


def _superoperators(basis: Basis, fine_structure: bool = False) -> SuperOperators:
    """build_superoperators(basis, fine_structure=...), built once per basis object and switch and kept alive with it (as native.plan)."""
    key = (id(basis), fine_structure)
    if key not in _SUPEROPERATORS:
        _SUPEROPERATORS[key] = (
            basis,
            build_superoperators(basis, fine_structure=fine_structure),
        )
    return _SUPEROPERATORS[key][1]
