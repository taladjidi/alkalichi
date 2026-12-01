"""Open Lambda with transit, spin exchange and self-broadening: saturation Rabi frequency.

Levels |1>, |2> ground (thermal 3/8, 5/8), |3> excited; the laser drives 2-3 only; 3 decays
at Gamma, half to each ground. Transit: every element leaves at Gamma_t, thermal ground
re-enters. Spin exchange (hyperfine-basis rate form of alkalichi): ground populations relax
at R_SE towards p_F Tr(rho_ground). Self-broadening: optical coherences at Gamma_self / 2.

Result (printed): chi = (5/8) (N d^2 / eps0 hbar) (i gamma - Delta)
/ (gamma^2 + Delta^2 + gamma^2 Omega^2 / Omega_s^2), gamma = Gamma/2 + Gamma_t + Gamma_self/2,
Omega_s^2 = 8 (Gamma + Gamma_t)(Gamma_t + R_SE)(Gamma + Gamma_self + 2 Gamma_t)
/ (4 Gamma + 16 Gamma_t + 13 R_SE). At R_SE = Gamma_self = 0 this is the C3 form of
open_lambda_steady_state.py, 2 gamma Gamma_t (Gamma + Gamma_t) / (Gamma/2 + 2 Gamma_t).
"""

import sympy as sp

G, Gt, Rse, Gs, D, W = sp.symbols("Gamma Gamma_t R_SE Gamma_self Delta Omega", real=True)
p1, p2 = sp.Rational(3, 8), sp.Rational(5, 8)
r11, r22, ree, x, y = sp.symbols("r11 r22 ree x y", real=True)
r2e = x + sp.I * y
rho = sp.Matrix([[r11, 0, 0], [0, r22, r2e], [0, sp.conjugate(r2e), ree]])
H = sp.Matrix([[0, 0, 0], [0, 0, -W / 2], [0, -W / 2, -D]])


def dissipator(L, r):
    return L * r * L.H - (L.H * L * r + r * L.H * L) / 2


L1 = sp.zeros(3)
L1[0, 2] = sp.sqrt(sp.Rational(1, 2))
L2 = sp.zeros(3)
L2[1, 2] = sp.sqrt(sp.Rational(1, 2))
drho = -sp.I * (H * rho - rho * H) + G * (dissipator(L1, rho) + dissipator(L2, rho))
drho += -Gt * rho + Gt * sp.diag(p1, p2, 0)
drho[1, 2] += -Gs / 2 * rho[1, 2]
drho[2, 1] += -Gs / 2 * rho[2, 1]
trg = r11 + r22
drho[0, 0] += Rse * (p1 * trg - r11)
drho[1, 1] += Rse * (p2 * trg - r22)
eqs = [drho[0, 0], drho[1, 1], drho[2, 2], sp.re(drho[1, 2]), sp.im(drho[1, 2])]
sol = sp.solve([sp.expand(e) for e in eqs], [r11, r22, ree, x, y], dict=True)[0]
ratio = sp.simplify((sol[x] - sp.I * sol[y]) / W)  # rho_32 / Omega
gamma = G / 2 + Gt + Gs / 2
inverse = sp.Poly(sp.expand(sp.simplify(p2 * (sp.I * gamma - D) / (2 * ratio))), W)
assert inverse.degree() == 2
assert sp.simplify(inverse.coeff_monomial(1) - gamma**2 - D**2) == 0
ws2 = sp.factor(sp.simplify(gamma**2 / inverse.coeff_monomial(W**2)))
c3 = 2 * (G / 2 + Gt) * Gt * (G + Gt) / (G / 2 + 2 * Gt)
assert sp.simplify(ws2.subs({Rse: 0, Gs: 0}) - c3) == 0
print("Omega_s^2 =", ws2)
