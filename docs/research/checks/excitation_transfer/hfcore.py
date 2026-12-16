"""Straight-line impact model of Rb 5P3/2 + 5S1/2 resonance collisions (CSC, first-order C3/R^3 exchange)
with the hyperfine Hamiltonians of BOTH atoms kept during the collision.

Extends calc/resint.py (same dipole convention, same coupling W(n), same alpha = C/(rho^2 v)).
Two-atom space: sector 1 = |e_A g_B>, sector 2 = |g_A e_B>, each atom with I = 3/2: 128 + 128 states.
Collision plane xz, n = (sin th, 0, cos th) (resint uses the xy plane; its multipole averages are rotation
invariant, checked by comparing numbers): W and H0 are real, and C2 about y (n -> -n, W quadratic in n) splits
the space into two real blocks of 128. Time x = v t / rho, x = sinh(u); 4th-order commutator-free Magnus (Blanes-Moan)
with exact exponentials (eigh); tails |x| > X by first-order secular Magnus with n = (+-1, 0, 0).
"""
import pathlib
import numpy as np

RESINT = pathlib.Path(__file__).parent / "resint.py"
_src = RESINT.read_text().rsplit("main()", 1)[0]  # reuse resint's functions verbatim, without running main
RI = {}
exec(compile(_src, str(RESINT), "exec"), RI)
cg, mvals = RI["cg"], RI["mvals"]
from sympy import Rational as R

# Steck, "Rubidium 87 D Line Data" rev 2.3.3 (2024), Tables 2, 3, 6
TWO_PI = 2 * np.pi
A_G = 3417.341305452145e6      # Hz, 5S1/2 magnetic-dipole constant
A_E = 84.7185e6                # Hz, 5P3/2
B_E = 12.4965e6                # Hz, 5P3/2 electric quadrupole
GAMMA = TWO_PI * 6.0666e6      # s^-1
LAMBDA = 780.241209686e-9      # m
MASS = 1.443160648e-25         # kg
KB = 1.380649e-23
LBAR3 = (LAMBDA / TWO_PI) ** 3
C_CODE = 0.75 * GAMMA * LBAR3  # m^3/s; alpha = C_CODE/(rho^2 v); rate unit 0.75*pi*N*gamma*lbar^3 = pi*N*C_CODE
I_N, S_E, J_E = R(3, 2), R(1, 2), R(3, 2)


def e_ground(F):
    K = F * (F + 1) - I_N * (I_N + 1) - S_E * (S_E + 1)
    return float(A_G * K / 2)


def e_excited(F):
    K = F * (F + 1) - I_N * (I_N + 1) - J_E * (J_E + 1)
    b = (R(3, 2) * K * (K + 1) - 2 * I_N * (I_N + 1) * J_E * (J_E + 1)) / (4 * I_N * (2 * I_N - 1) * J_E * (2 * J_E - 1))
    return float(A_E * K / 2 + B_E * b)


def atom_coupled(jel, energy):
    """Coupled basis of one level: rows |F m>, columns uncoupled (m_el outer, m_I inner); labels; energies (Hz)."""
    mel, mI = mvals(jel), mvals(I_N)
    rows, labels, en = [], [], []
    for F in [abs(jel - I_N) + k for k in range(int(2 * min(jel, I_N)) + 1)]:
        for mF in [F - k for k in range(int(2 * F) + 1)]:
            v = np.zeros(len(mel) * len(mI))
            for a, me in enumerate(mel):
                for b, mi in enumerate(mI):
                    if me + mi == mF:
                        v[a * len(mI) + b] = cg(jel, me, I_N, mi, F, mF)
            rows.append(v); labels.append((int(F), float(mF))); en.append(energy(F))
    U = np.array(rows)
    assert np.allclose(U @ U.T, np.eye(len(U)), atol=1e-12)
    return U, labels, np.array(en)


def build(scale_g=1.0, scale_e=1.0):
    """Coupled-basis two-atom operators. Returns dict with dd (3x3 list), H0 (rad/s, diag), labels, blocks."""
    Ug, Lg, Eg = atom_coupled(S_E, e_ground)
    Ue, Le, Ee = atom_coupled(J_E, e_excited)
    nI = 4
    # electron dipoles (resint convention), extended by 1_I; single atom space = ground(8) + excited(16)
    E = {}
    for q in (-1, 0, 1):
        el = np.zeros((4, 2))
        for i, m in enumerate(mvals(J_E)):
            for j, mu in enumerate(mvals(S_E)):
                el[i, j] = cg(S_E, mu, 1, q, J_E, m)
        M = np.zeros((24, 24), complex)
        M[8:, :8] = Ue @ np.kron(el, np.eye(nI)) @ Ug.T  # coupled basis
        E[q] = M
    X = (E[-1] - E[1]) / np.sqrt(2); Y = 1j * (E[-1] + E[1]) / np.sqrt(2); Z = E[0]
    d = [A + A.conj().T for A in (X, Y, Z)]
    g_idx, e_idx = list(range(8)), list(range(8, 24))
    idx = [(a, b) for a in e_idx for b in g_idx] + [(a, b) for a in g_idx for b in e_idx]
    P = np.zeros((576, 256))
    for c, (a, b) in enumerate(idx):
        P[a * 24 + b, c] = 1
    dd = [[P.T @ np.kron(d[i], d[j]) @ P for j in range(3)] for i in range(3)]
    lab, H0 = [], []
    for a, b in idx:
        la = ("e",) + Le[a - 8] if a >= 8 else ("g",) + Lg[a]
        lb = ("e",) + Le[b - 8] if b >= 8 else ("g",) + Lg[b]
        lab.append((la, lb))
        ea = scale_e * Ee[a - 8] if a >= 8 else scale_g * Eg[a]
        eb = scale_e * Ee[b - 8] if b >= 8 else scale_g * Eg[b]
        H0.append(TWO_PI * (ea + eb))
    H0 = np.array(H0)
    # C2y: |F m> -> (-1)^(F-m) |F -m> on each atom (integer F); real symmetric combinations of equal energy
    key = {l: i for i, l in enumerate(lab)}
    vecs = {+1: [], -1: []}
    done = set()
    for i, (la, lb) in enumerate(lab):
        if i in done:
            continue
        j = key[((la[0], la[1], -la[2] + 0.0), (lb[0], lb[1], -lb[2] + 0.0))]
        sg = (-1) ** int(round(la[1] - la[2] + lb[1] - lb[2]))
        done.update((i, j))
        if i == j:
            v = np.zeros(256); v[i] = 1; vecs[sg].append(v)
        else:
            for p in (+1, -1):
                v = np.zeros(256); v[i] = 1 / np.sqrt(2); v[j] = p * sg / np.sqrt(2); vecs[p].append(v)
    Q = [np.array(vecs[+1]).T, np.array(vecs[-1]).T]
    Pi = Q[0] @ Q[0].T - Q[1] @ Q[1].T
    for i in range(3):
        for j in range(3):
            if 1 in (i, j):
                continue
            assert np.abs(dd[i][j].imag).max() < 1e-12
            assert np.abs(Pi @ dd[i][j] - dd[i][j] @ Pi).max() < 1e-12, (i, j)
    assert np.abs(Pi @ Pi - np.eye(256)).max() < 1e-12
    blocks = Q
    Wtr = dd[0][0] + dd[1][1] + dd[2][2]
    return dict(dd=dd, Wtr=Wtr, H0=H0, lab=lab, blocks=blocks, Ug=Ug, Ue=Ue, Lg=Lg, Le=Le)


def W_of(sys_, nx, nz):
    dd = sys_["dd"]
    return (sys_["Wtr"] - 3 * (nx * nx * dd[0][0] + nz * nz * dd[2][2] + nx * nz * (dd[0][2] + dd[2][0]))).real


CF_A1 = (3 - 2 * np.sqrt(3)) / 12
CF_A2 = (3 + 2 * np.sqrt(3)) / 12
CF_C = (0.5 - np.sqrt(3) / 6, 0.5 + np.sqrt(3) / 6)


def _expm_h(K, h):
    """exp(-i h K) for a batch of Hermitian K."""
    w, V = np.linalg.eigh(K)
    return (V * np.exp(-1j * h * w)[..., None, :]) @ np.swapaxes(V.conj(), -1, -2)


def smatrix_block(sys_, blk, alphas, taus, X=50.0, du=0.1, du_alpha=1.0):
    """S (interaction-free asymptotic phases irrelevant for probabilities) for a batch of (alpha, tau).

    alphas, taus: arrays (n,). tau = rho/v (s). Returns (n, b, b) complex.
    Step: du_eff = min(du, du_alpha / alpha_max_batch).
    """
    alphas = np.asarray(alphas, float); taus = np.asarray(taus, float)
    Q = blk
    H0 = np.einsum("ia,i,ia->a", Q, sys_["H0"], Q)
    assert np.abs(Q.T @ np.diag(sys_["H0"]) @ Q - np.diag(H0)).max() < 1e-3
    pr = lambda M: (Q.T @ M @ Q).real
    Wtr = pr(sys_["Wtr"]); dxx = pr(sys_["dd"][0][0]); dzz = pr(sys_["dd"][2][2])
    dxz = pr(sys_["dd"][0][2] + sys_["dd"][2][0])
    def W(x):
        n2 = 1 + x * x
        return Wtr - 3 * ((x * x / n2) * dxx + (1 / n2) * dzz + (x / n2) * dxz)
    umax = np.arcsinh(X)
    h = min(du, du_alpha / max(alphas.max(), 1e-9))
    nsteps = int(np.ceil(2 * umax / h)); h = 2 * umax / nsteps
    b = Q.shape[1]
    D0 = np.einsum("n,i,ij->nij", taus, H0, np.eye(b))  # tau * H0 (dimensionless, per unit x)
    def K(u):
        x = np.sinh(u); c = np.cosh(u)
        g = (1 + x * x) ** -1.5
        return c * (D0 + np.einsum("n,ij->nij", alphas * g, W(x)))
    # tails: first-order secular Magnus, n -> (+-1,0,0)
    Gt = 1 - X / np.sqrt(1 + X * X)
    Wend = Wtr - 3 * dxx
    dE = np.abs(H0[:, None] - H0[None, :])
    Ut = []
    for a, t in zip(alphas, taus):
        mask = (dE * t * X < 1.0)
        Ut.append(_expm_h(a * Gt * (Wend * mask), 1.0))
    Ut = np.array(Ut)
    U = np.broadcast_to(np.eye(b, dtype=complex), (len(alphas), b, b)).copy()
    for k in range(nsteps):
        u0 = -umax + k * h
        K1, K2 = K(u0 + CF_C[0] * h), K(u0 + CF_C[1] * h)
        U = _expm_h((CF_A2 * K1 + CF_A1 * K2), h) @ U
        U = _expm_h((CF_A1 * K1 + CF_A2 * K2), h) @ U
    # interaction picture: S_I = Ut exp(+i tau H0 X) U_c exp(+i tau H0 X) Ut (tails are secular, commute with H0)
    ph = np.exp(1j * np.einsum("n,i->ni", taus, H0) * X)
    U = ph[:, :, None] * U * ph[:, None, :]
    return Ut @ U @ Ut, nsteps


def full_S(sys_, alphas, taus, **kw):
    """S in the coupled |F m>|F m> basis (256), batch over (alpha, tau)."""
    S = 0; steps = 0
    for Q in sys_["blocks"]:
        Sb, ns = smatrix_block(sys_, Q, alphas, taus, **kw)
        S = S + Q @ Sb @ Q.T; steps += ns
    return S, steps
