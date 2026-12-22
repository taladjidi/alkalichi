"""The parametrised excitation-transfer model alkalichi used before the collision kernel, sudden limit only.

The reference of tests/test_transfer.py's sudden-limit check: the kernel computed without the
partner's ground hyperfine splitting (tests/data/rb87_d2_transfer_kernel_sudden.npz) must
reproduce it. Moved from alkalichi/liouvillian.py and constants.py at e7f09e0: each atom's
electron is replaced (isotropic plus a memory of its orientation), the nucleus a spectator.
"""

import functools
from fractions import Fraction
from typing import NamedTuple

import numpy as np
from alkalichi.basis import Basis
from alkalichi.constants import GROUND_J, ISOTOPES
from alkalichi.liouvillian import ground_projectors, spin_exchange_complex
from sympy import Rational
from sympy.physics.wigner import clebsch_gordan

# Sudden limit, rates over the Carrington FWHM 9.233 N gamma lambdabar^3 (out_d2_100.txt):
# p_unit.json of docs/research/checks/excitation_transfer, as SUDDEN_TRANSFER_MODEL at e7f09e0.
SUDDEN_TRANSFER = 0.436  # g_0; 4.0263 / 9.233, out_d2_100.txt ('eA', 'eA', 0)
SUDDEN_ELASTIC = (
    0.123,
    0.174,
    0.219,
)  # g_k, k = 1, 2, 3; destruction - transfer over 9.233
SUDDEN_GROUND_DEPOLARISATION = 1.325 / 9.233  # g_d
SUDDEN_MEMORY = 0.576  # share of the population-normalised orientation kept


def to_rational(value: Fraction | int) -> Rational:
    """Converts a Fraction or an int to a sympy Rational."""
    return Rational(value.numerator, value.denominator)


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
    spin = to_rational(ISOTOPES[basis.isotope].nuclear_spin)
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
    j_excited = to_rational(ISOTOPES[basis.isotope].lines[line].excited_j)
    j_ground = to_rational(GROUND_J)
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


def sudden_superoperators(basis: Basis, line: str) -> np.ndarray:
    """O_F, S_F per ascending F, then E_k, k = 1..2J', per unit rate (complex, (2 n_F + 2J', n*n, n*n)); defect weights 1."""
    n = basis.energy.size
    maps = _transfer_maps(basis, line, SUDDEN_MEMORY)
    out_terms, in_terms = [], []
    for projector in maps.projectors:
        weight = _adjoint_weight(maps.down, maps.excited.size, projector)
        gain = functools.partial(
            _project_after, block_map=maps.down, projector=projector
        )
        loss = functools.partial(_anticommutator_loss, weight=weight)
        out_terms.append(
            block_superoperator(n, maps.excited, maps.ground, gain)
            + block_superoperator(n, maps.excited, maps.excited, loss)
        )
        gain = functools.partial(
            _project_before, block_map=maps.up, projector=projector
        )
        loss = functools.partial(_anticommutator_loss, weight=projector)
        in_terms.append(
            block_superoperator(n, maps.ground, maps.excited, gain)
            + block_superoperator(n, maps.ground, maps.ground, loss)
        )
    ones = np.ones((len(out_terms), len(out_terms)))  # sudden: every defect weight 1
    j_excited = to_rational(ISOTOPES[basis.isotope].lines[line].excited_j)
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
    return np.concatenate(
        [
            np.tensordot(ones, np.array(out_terms), axes=1),
            np.tensordot(ones, np.array(in_terms), axes=1),
            np.array(elastic),
        ]
    )


def fall_shares(basis: Basis, line: str, rho: np.ndarray) -> np.ndarray:
    """Y_F = Tr[P_F Down(rho_e)] per ascending F: the ground F an excited atom in rho falls into."""
    maps = _transfer_maps(basis, line, SUDDEN_MEMORY)
    block = rho[np.ix_(maps.excited, maps.excited)]
    return np.array([np.trace(p @ maps.down(block)).real for p in maps.projectors])


def sudden_liouvillian(
    basis: Basis, line: str, ground: np.ndarray, excited: np.ndarray
) -> np.ndarray:
    """The model's L per unit Gamma_self, partners in ground F with fractions ground and in an isotropic excited state.

    Args:
        basis: Zeeman basis.
        line: The transfer line.
        ground: Partner fraction in each ground F, ascending.
        excited: Partner fraction in each excited F' of line, ascending; each F' isotropic.

    Returns:
        Complex (n*n, n*n): g_0 (P_F O_F + Y_F S_F) + sum_k (sum_F P_F) g_k E_k + g_d (sum Y_F) (spin exchange).
    """
    n = basis.energy.size
    rho = np.zeros((n, n))
    levels = np.asarray(basis.excited[line])
    for share, f in zip(
        excited, sorted({basis.labels[i].f for i in levels}), strict=True
    ):
        members = [i for i in levels if basis.labels[i].f == f]
        rho[members, members] = share / len(members)
    fall = fall_shares(basis, line, rho)
    terms = sudden_superoperators(basis, line)
    n_f = len(ground)
    out = SUDDEN_TRANSFER * (
        np.tensordot(ground, terms[:n_f], axes=1)
        + np.tensordot(fall, terms[n_f : 2 * n_f], axes=1)
    )
    out += np.tensordot(
        np.sum(ground) * np.asarray(SUDDEN_ELASTIC), terms[2 * n_f :], axes=1
    )
    return out + SUDDEN_GROUND_DEPOLARISATION * np.sum(fall) * spin_exchange_complex(
        basis
    )
