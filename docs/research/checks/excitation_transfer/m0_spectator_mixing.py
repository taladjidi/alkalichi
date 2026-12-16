"""M0 audit: chi against excited-state J-multipole relaxation with the nuclear spin a spectator.

Not in the model. The term added to the constant superoperator, on the excited-excited block,
in the uncoupled basis |m_I>|J m_J>:
    d rho/dt = - sum_{k=1..2J} gamma_k sum_q (1_I x T^k_q) Tr_J[(1_I x T^k_q)^dagger rho]
with T^k_q the orthonormal spherical tensors of J = 3/2: orientation (k=1), alignment (k=2) and
octupole (k=3) of the electron relax at gamma_k, the excited population and the nuclear spin are
conserved (sudden collision). Equal gamma_k = g gives g (1_J/4 x Tr_J rho - rho).

Checks before any number: the pi dipole of the basis factorises as 1_I x d_J in the uncoupled
bases (fixes the Clebsch-Gordan phase convention); T^k_q orthonormal; the equal-rate operator
equals the partial-trace form; the table equals the dense direct solve.

Usage (alkalichi checkout): uv run --no-sync python <this file>
"""

import numpy as np
from sympy import Rational
from sympy.physics.wigner import clebsch_gordan

from alkalichi.constants import ISOTOPES
from alkalichi.susceptibility import collision_rates
from m0_excited_mixing import (
    INTENSITY,
    SCALES,
    TEMPERATURE,
    WAIST,
    check_direct,
    mixed_basis,
    tier_one,
    tier_two,
)

LINE = "D2"
EXCITED_J = Rational(3, 2)  # 5P3/2
GROUND_J = Rational(1, 2)  # 5S1/2
RANKS = (1, 2, 3)  # electronic multipoles of J = 3/2 that can relax
FACTOR_TOLERANCE = 1e-12  # on the dipole factorisation and the operator identities


def projections(spin):
    return [spin - k for k in range(int(2 * spin) + 1)]


def coupling(basis, indices, electron_spin):
    """Rows: |F m> of the given levels; columns: uncoupled (m_I, m_J), m_I outer.

    Coupling order J then I, <J m_J I m_I | F m>: the order the dipoles of the basis follow
    (check_dipole_factorises fails with I then J).
    """
    spin = Rational(ISOTOPES[basis.isotope].nuclear_spin)
    columns = [(m_i, m_j) for m_i in projections(spin) for m_j in projections(electron_spin)]
    u = np.zeros((len(indices), len(columns)))
    for row, index in enumerate(indices):
        label = basis.labels[index]
        for col, (m_i, m_j) in enumerate(columns):
            u[row, col] = float(
                clebsch_gordan(electron_spin, spin, Rational(label.f), m_j, m_i, Rational(label.m))
            )
    return u


def excited_coupling(basis):
    return coupling(basis, basis.excited[LINE], EXCITED_J)


def check_dipole_factorises(basis, u_excited):
    """The pi dipole acts on the electron alone: 1_I x d in the uncoupled bases."""
    u_ground = coupling(basis, basis.ground, GROUND_J)
    block = basis.pi_dipole[LINE][np.ix_(basis.ground, basis.excited[LINE])]
    n_i = u_ground.shape[1] // 2
    dipole = (u_ground.T @ block @ u_excited).reshape(n_i, 2, n_i, -1)
    electron = dipole[0, :, 0, :]
    expected = np.einsum("ij,ab->iajb", np.eye(n_i), electron)
    error = np.max(np.abs(dipole - expected))
    assert np.max(np.abs(electron)) > 0.1 and error < FACTOR_TOLERANCE, error
    return error


def spherical_tensors(rank):
    """Orthonormal T^k_q of J = 3/2, q = -k..k, as (2k+1, 4, 4)."""
    values = projections(EXCITED_J)
    tensors = np.zeros((2 * rank + 1, len(values), len(values)))
    for q in range(-rank, rank + 1):
        for a, m_a in enumerate(values):
            for b, m_b in enumerate(values):
                sign = (-1) ** int(EXCITED_J - m_b)
                tensors[q + rank, a, b] = sign * float(
                    clebsch_gordan(EXCITED_J, EXCITED_J, rank, m_a, -m_b, q)
                )
    gram = np.einsum("qab,pab->qp", tensors, tensors)
    assert np.max(np.abs(gram - np.eye(2 * rank + 1))) < FACTOR_TOLERANCE
    return tensors


def relax_block(block, u_excited, rates):
    """d(block)/dt of an excited-excited block (coupled basis) under the multipole relaxation."""
    n_j = int(2 * EXCITED_J) + 1
    n_i = block.shape[0] // n_j
    uncoupled = (u_excited.T @ block @ u_excited).reshape(n_i, n_j, n_i, n_j)
    out = np.zeros_like(uncoupled)
    for rank, rate in zip(RANKS, rates, strict=True):
        tensors = spherical_tensors(rank)
        nuclear = np.einsum("qab,iajb->qij", tensors, uncoupled)
        out -= rate * np.einsum("qab,qij->iajb", tensors, nuclear)
    return u_excited @ out.reshape(block.shape) @ u_excited.T


def spectator_complex(basis, rates):
    """Complex superoperator (row-major vec) of the relaxation at the given gamma_k per rank."""
    n = len(basis.labels)
    excited = basis.excited[LINE]
    u_excited = excited_coupling(basis)
    check_dipole_factorises(basis, u_excited)
    mix = np.zeros((n * n, n * n), dtype=complex)
    rows = (excited[:, None] * n + excited[None, :]).reshape(-1)
    for a, i in enumerate(excited):
        for b, j in enumerate(excited):
            unit = np.zeros((excited.size, excited.size))
            unit[a, b] = 1.0
            mix[rows, i * n + j] = relax_block(unit, u_excited, rates).reshape(-1)
    return mix


def check_equal_rates(basis):
    """Equal gamma_k: the operator is 1_J/4 x Tr_J rho - rho, and it conserves the trace."""
    u_excited = excited_coupling(basis)
    rng = np.random.default_rng(0)
    block = rng.normal(size=(u_excited.shape[0],) * 2)
    block = block + block.T
    n_j = int(2 * EXCITED_J) + 1
    n_i = block.shape[0] // n_j
    uncoupled = (u_excited.T @ block @ u_excited).reshape(n_i, n_j, n_i, n_j)
    nuclear = np.einsum("iaja->ij", uncoupled)
    expected = np.einsum("ij,ab->iajb", nuclear, np.eye(n_j) / n_j) - uncoupled
    expected = u_excited @ expected.reshape(block.shape) @ u_excited.T
    got = relax_block(block, u_excited, (1.0, 1.0, 1.0))
    assert np.max(np.abs(got - expected)) < FACTOR_TOLERANCE
    assert abs(np.trace(got)) < FACTOR_TOLERANCE


def equal_rates(basis):
    return spectator_complex(basis, (1.0, 1.0, 1.0))


def orientation_only(basis):
    return spectator_complex(basis, (1.0, 0.0, 0.0))


def alignment_only(basis):
    return spectator_complex(basis, (0.0, 1.0, 0.0))


def octupole_only(basis):
    return spectator_complex(basis, (0.0, 0.0, 1.0))


def main():
    plain, _ = mixed_basis(equal_rates, 0.0)
    check_equal_rates(plain)
    print("dipole factorisation error:", check_dipole_factorises(plain, excited_coupling(plain)))
    rates = collision_rates(plain, LINE, TEMPERATURE, WAIST)
    gamma_self = float(rates.self_broadening)
    base_index, base_absorption, _ = tier_one(plain)
    base_slab = tier_two(plain)
    print("variant (rate / Gamma_self) | tier-1 Re chi_NL ratio at", INTENSITY, "| Im chi | tier-2 r=0, w")
    variants = [("all ranks", equal_rates, s) for s in SCALES]
    variants += [
        ("k=1 only", orientation_only, 1.0),
        ("k=2 only", alignment_only, 1.0),
        ("k=3 only", octupole_only, 1.0),
    ]
    for label, mixing_of, scale in variants:
        basis, sup = mixed_basis(mixing_of, scale * gamma_self)
        index, absorption, table = tier_one(basis)
        slab = tier_two(basis)
        print(
            f"{label:9s} x{scale:4.2f} | "
            + " ".join(f"{r:6.3f}" for r in index / base_index)
            + " | "
            + " ".join(f"{r:6.3f}" for r in absorption / base_absorption)
            + " | "
            + " ".join(f"{r:6.3f}" for r in slab.real / base_slab.real),
            flush=True,
        )
        if scale == 1.0:
            check_direct(basis, sup, table, rates)


if __name__ == "__main__":
    main()
