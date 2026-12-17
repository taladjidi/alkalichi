"""Independent sudden resonance-collision rates (no hyperfine), J=1/2 -> J', straight line, C3.

Written from scratch (no engine code) to settle the CSC factor 2 (transfer_verify report).
Units: Gamma = lambdabar = 1, so rates come out in N Gamma lambdabar^3.
Reduced dipole (Steck convention, ground J, excited J'):
    |<J||d||J'>|^2 / (4 pi eps0 hbar) = (3/4) Gamma lambdabar^3 (2J'+1)/(2J+1).
Trajectory R = b (x + tau z); H dt = a (1+tau^2)^(-3/2) M(Rhat(tau)) dtau, a = 1/(v b^2), so
    k = pi * int_0^inf f(a) / a^2 da, independent of v.
Coherence loss f_c = 1 - Re Tr(S_dd)/d (A's ground a spectator, B isotropic: rank-independent);
transfer f_t = Tr(S_od^+ S_od)/d. FWHM = 2 k_c.
Frozen axis (Rhat = x for all tau): k_t = k_c exactly (S_dd = cos(phi L), S_od ~ sin(phi L)).
"""

import sys

import numpy as np
from sympy import Rational
from sympy.physics.quantum.cg import CG

GROUND_J = Rational(1, 2)
STEP_PHASE = 0.03  # rad; max phase a (1+tau^2)^(-3/2) dtau per exponential step
TAU_MAX = 400.0  # dimensionless half-length of the trajectory
A_GRID = np.geomspace(1e-3, 300.0, 240)  # dimensionless collision strength


def projections(j):
    return [j - k for k in range(int(2 * j) + 1)]


def single_atom_dipole(j_excited):
    """Cartesian dipole matrices (3, n, n) on |g mu> then |e m>, reduced element squared (3/4)(2J'+1)/(2J+1)."""
    g, e = projections(GROUND_J), projections(j_excited)
    n = len(g) + len(e)
    reduced = np.sqrt(0.75 * float((2 * j_excited + 1) / (2 * GROUND_J + 1)))
    sph = {q: np.zeros((n, n), complex) for q in (-1, 0, 1)}
    for q in (-1, 0, 1):
        for i, mu in enumerate(g):
            for k, m in enumerate(e):
                # <J mu| d_q |J' m> = <J||d||J'> <J mu | J' m 1 q>
                c = float(CG(j_excited, m, 1, q, GROUND_J, mu).doit())
                sph[q][i, len(g) + k] = reduced * c
    lower = {q: sph[q].copy() for q in sph}  # hermitian completion: d_q^+ = (-1)^q d_-q
    for q in (-1, 0, 1):
        sph[q] = lower[q] + ((-1) ** q) * lower[-q].conj().T
    dx = (sph[-1] - sph[1]) / np.sqrt(2)
    dy = 1j * (sph[-1] + sph[1]) / np.sqrt(2)
    d = np.array([dx, dy, sph[0]])
    assert all(np.allclose(m, m.conj().T) for m in d)
    return d, len(g), len(e)


def pair_blocks(j_excited):
    """Coupling M(Rhat) restricted to eg (+) ge, as a function of Rhat."""
    d, ng, ne = single_atom_dipole(j_excited)
    n = ng + ne
    eg = [(ng + k) * n + i for k in range(ne) for i in range(ng)]  # A excited, B ground
    ge = [i * n + (ng + k) for i in range(ng) for k in range(ne)]
    keep = np.array(eg + ge)
    dd = np.array([[np.kron(d[i], d[j])[np.ix_(keep, keep)] for j in range(3)] for i in range(3)])
    return dd, len(eg)


def coupling(dd, rhat):
    return np.einsum("ij,ijab->ab", np.eye(3) - 3 * np.outer(rhat, rhat), dd)


def smatrix(dd, a, frozen):
    """Time-ordered S on eg+ge with exponential-midpoint steps graded to the phase rate."""
    s = np.eye(dd.shape[-1], dtype=complex)
    tau = -TAU_MAX
    while tau < TAU_MAX:
        rate = a * (1 + tau**2) ** -1.5
        h = min(STEP_PHASE / rate, 1.0 + abs(tau) * 0.05, TAU_MAX - tau)
        mid = tau + h / 2
        rhat = np.array([1.0, 0.0, 0.0]) if frozen else np.array([1.0, 0.0, mid]) / np.hypot(1.0, mid)
        w, u = np.linalg.eigh(a * (1 + mid**2) ** -1.5 * h * coupling(dd, rhat))
        s = (u * np.exp(-1j * w)) @ u.conj().T @ s
        tau += h
    return s


def rates(j_excited, frozen):
    dd, n = pair_blocks(j_excited)
    fc, ft = [], []
    for a in A_GRID:
        s = smatrix(dd, a, frozen)
        sdd, sod = s[:n, :n], s[n:, :n]
        fc.append(1 - np.trace(sdd).real / n)
        ft.append(np.trace(sod.conj().T @ sod).real / n)
    fc, ft = np.array(fc), np.array(ft)
    tail = slice(-60, None)  # beyond A_GRID[-1]: f ~ its mean over the last quarter, int f/a^2 = f/A
    k = []
    for f in (fc, ft):
        body = np.trapezoid(f / A_GRID**2, A_GRID)
        k.append(np.pi * (body + f[tail].mean() / A_GRID[-1]))
    return 2 * k[0], k[1]


if __name__ == "__main__":
    for label, j in (("D2", Rational(3, 2)), ("D1", Rational(1, 2))):
        for frozen in (True, False):
            fwhm, transfer = rates(j, frozen)
            print(
                f"{label} frozen={frozen}: FWHM {fwhm:.4f}  transfer {transfer:.4f}  "
                f"transfer/FWHM {transfer / fwhm:.4f}",
                flush=True,
            )
    sys.exit(0)
