"""Double open Lambda: exact first nonlinear order from rate equations, against the full OBE.

Levels |1>, |2> ground (thermal p1 = 3/8, p2 = 5/8), |a> excited from 2 only, |b> from 1
only; a decays to F with branching B[2][F], b with B[1][F]. Transit Gamma_t (all leave,
thermal ground re-enters), spin exchange R_SE (ground populations relax to p_F Tr(rho_g)),
optical coherences at gamma = Gamma/2 + Gamma_t + Gamma_self/2. Units Gamma = 1.

Each optical coherence couples one ground to one excited state, so rho_eg = (Omega mu / 2)
(rho_gg - rho_ee) / (delta + i gamma) exactly, and the O(Omega^2) populations follow from
rate equations with excitation rate r_F = mu^2 Omega^2 gamma / (2 (delta_F^2 + gamma^2)):
  rho_eF = r_F p_F / (Gamma + Gamma_t),  dq = -(rho_e1 + rho_e2),
  (Gamma_t + R_SE) dp_F = -r_F p_F + Gamma sum_F' B[F'][F] rho_eF' + R_SE p_F dq.
Then chi / (N d^2 mu^2 / eps0 hbar) = sum_F L_F (p_F + dp_F - rho_eF),
L_F = (i gamma - delta_F) / (gamma^2 + delta_F^2). Far detuning, |Delta| >> Gamma_t, gamma,
the pumping part of the Kerr term is proportional to
(L_2 - L_1) (B[2][1] p_2 r_2 - B[1][2] p_1 r_1) / (Gamma_t + R_SE). For |Delta| << omega_hfs
only r_2 counts and it goes as 1/(Delta^3 (Gamma_t + R_SE)). For |Delta| >> omega_hfs,
|L_2 - L_1| ~ omega_hfs / Delta^2, and with the values below B[2][1] p_2 = B[1][2] p_1 =
5/48: the omega_hfs/Delta^4 term cancels and the pumping part falls as
omega_hfs^2/Delta^5 (derived in docs/derivations/lambda-kerr.md; the detunings run
below reach 2.7 omega_hfs at most, short of that wing). The script prints the relative
error of the rate-equation Omega^2 coefficient against a finite difference of the full OBE.
"""

import numpy as np

B = {2: {1: 1 / 6, 2: 5 / 6}, 1: {1: 13 / 18, 2: 5 / 18}}  # Rb87 D2 mu^2-weighted branching
P0 = {1: 3 / 8, 2: 5 / 8}
MU = np.sqrt(1 / 3)


def obe(omega, d1, d2, gt, rse, gs):
    n = 4  # 0 = ground 1, 1 = ground 2, 2 = excited b (from 1), 3 = excited a (from 2)
    eye = np.eye(n)
    h = np.zeros((n, n), complex)
    h[2, 2], h[3, 3] = -d1, -d2
    h[0, 2] = h[2, 0] = h[1, 3] = h[3, 1] = -omega * MU / 2
    s = -1j * (np.kron(h, eye) - np.kron(eye, h.T))
    for e, f_driven in ((2, 1), (3, 2)):
        for f_final in (1, 2):
            jump = np.zeros((n, n))
            jump[f_final - 1, e] = np.sqrt(B[f_driven][f_final])
            jj = jump.T @ jump
            s += np.kron(jump, jump) - 0.5 * np.kron(jj, eye) - 0.5 * np.kron(eye, jj.T)
    s -= gt * np.eye(n * n)
    for g, e in ((0, 2), (1, 3)):
        for i, j in ((g, e), (e, g)):
            s[i * n + j, i * n + j] -= gs / 2
    for g in (0, 1):
        s[g * n + g, g * n + g] -= rse
        for gp in (0, 1):
            s[g * n + g, gp * n + gp] += rse * P0[g + 1]
    b = np.zeros(n * n, complex)
    b[0], b[n + 1] = P0[1] * gt, P0[2] * gt
    r = np.linalg.solve(s, -b).reshape(n, n)
    return (r[2, 0] * MU + r[3, 1] * MU) / omega


def rate_equation_kerr(d1, d2, gt, rse, gs):
    gamma = 0.5 + gt + gs / 2
    delta = {1: d1, 2: d2}
    r = {f: MU**2 * gamma / (2 * (delta[f] ** 2 + gamma**2)) for f in (1, 2)}
    ree = {f: r[f] * P0[f] / (1 + gt) for f in (1, 2)}
    dq = -(ree[1] + ree[2])
    total = 0j
    for f in (1, 2):
        gain = sum(B[fp][f] * ree[fp] for fp in (1, 2))
        dp = (-r[f] * P0[f] + gain + rse * P0[f] * dq) / (gt + rse)
        lorentz = (1j * gamma - delta[f]) / (gamma**2 + delta[f] ** 2)
        total += MU**2 * lorentz * (dp - ree[f]) / 2  # chi = 2 mu rho_eg / Omega
    return total


for d2, gt, rse, gs in ((-300.0, 3e-3, 2.5e-3, 1.7), (-3000.0, 1e-3, 0.0, 0.0), (-30.0, 1e-2, 1e-2, 1.0)):
    d1 = d2 - 1121.0  # omega_hfs / Gamma for Rb87 (6.8347 GHz / 6.0666 MHz)
    re = rate_equation_kerr(d1, d2, gt, rse, gs)
    linear = obe(1e-9, d1, d2, gt, rse, gs)
    om = np.sqrt(1e-4 * abs(linear.real / re.real))  # chi changes by 1e-4: O(Omega^4) error ~1e-4
    chi1, chi2 = obe(om, d1, d2, gt, rse, gs), obe(2 * om, d1, d2, gt, rse, gs)
    fd = (16 * (chi1 - linear) - (chi2 - linear)) / (12 * om**2)  # Richardson: O(Omega^4) removed
    print(f"Delta_2 = {d2:8.1f}: rate equation {re:.6e}, OBE finite difference {fd:.6e}, rel {abs(fd / re - 1):.1e}")
