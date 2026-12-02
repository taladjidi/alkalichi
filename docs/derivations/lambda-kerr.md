---
file_format: mystnb
kernelspec:
  name: python3
---

# Optical pumping and the Kerr coefficient: open and double Λ

The two-level atom ({doc}`two-level`) saturates when the light excites atoms faster than
they decay. An alkali atom has two ground levels, F = 1 and F = 2, and saturates far
earlier: the light pumps atoms from one to the other, and only transit and spin exchange
bring them back. This page derives this with [sympy](https://docs.sympy.org) on the two
smallest models, the open Λ and the double Λ, from the master equation of
{doc}`../explanation/obe`, and checks the results against the alkalichi solver.

## The master equation

`master_equation` writes the terms of {doc}`../explanation/obe` for a level scheme given
by $H/\hbar$, the jump operators (with their branching ratios), the projector $P_g$ on
the ground levels and the thermal state $\rho_\mathrm{th}$. Spin exchange takes its
hyperfine-basis form: the ground populations relax at $R_\mathrm{SE}$ towards
$\rho_\mathrm{th}\operatorname{Tr}(P_g\rho)$. The coherences between the two ground
levels, which alkalichi relaxes at $\tfrac58 R_\mathrm{SE}$, are never driven here, so
they stay zero and are left out.

```{code-cell} python
import sympy as sp

Delta, Omega = sp.symbols("Delta Omega", real=True)
Gamma, Gamma_t, Gamma_1, p_2, gamma = sp.symbols(r"Gamma Gamma_t Gamma_1 p_2 \gamma_\perp", positive=True)
Gamma_self = sp.Symbol(r"\Gamma_\mathrm{self}", nonnegative=True)
R_SE = sp.Symbol(r"R_\mathrm{SE}", nonnegative=True)
widths = {gamma: Gamma / 2 + Gamma_self / 2 + Gamma_t, Gamma_1: Gamma + Gamma_t}
in_gamma = {Gamma_self: 2 * gamma - Gamma - 2 * Gamma_t}  # widths[gamma] solved for Gamma_self
population_decay = {Gamma_1: widths[Gamma_1]}


def ket_bra(size, row, column):
    """The operator |row><column| on `size` levels."""
    return sp.Matrix(size, size, lambda i, j: int(i == row and j == column))


def master_equation(rho, hamiltonian, jumps, ground, rho_thermal):
    """d rho / dt of the optical Bloch equations with hyperfine-basis spin exchange; real jumps."""
    excited = sp.eye(rho.rows) - ground
    emission = sum((jump * rho * jump.T - (jump.T * jump * rho + rho * jump.T * jump) / 2 for jump in jumps), sp.zeros(rho.rows))
    return (
        -sp.I * (hamiltonian * rho - rho * hamiltonian)
        + Gamma * emission
        - Gamma_self / 2 * (ground * rho * excited + excited * rho * ground)
        - Gamma_t * (rho - rho_thermal)
        + R_SE * ((ground * rho).trace() * rho_thermal - ground * rho * ground)
    ).applyfunc(sp.expand)
```

## The open Λ

Levels $(1, 2, e)$: the light drives $2 \leftrightarrow e$ with $(D_\pi)_{2e} = 1$; $e$
decays to F = 1 with branching ratio $b$ and to F = 2 with $1 - b$; transit brings
thermal atoms, $p_1 = 1 - p_2$ in F = 1 and $p_2$ in F = 2. The light does not touch level
1, so $\rho_{12}$ and $\rho_{1e}$ stay zero. Transit makes the equations regular, so they
are solved as they stand, and shown in $\gamma_\perp$ and $\Gamma_1$:

```{code-cell} python
b = sp.Symbol("b", positive=True)
rho_11, rho_22, rho_ee = sp.symbols(r"\rho_{11} \rho_{22} \rho_{ee}", real=True)
coherence_real, coherence_imag = sp.symbols(r"\rho'_{e2} \rho''_{e2}", real=True)
coherence_symbol = sp.Symbol(r"\rho_{e2}")

rho_e2 = coherence_real + sp.I * coherence_imag
open_rho = sp.Matrix([[rho_11, 0, 0], [0, rho_22, sp.conjugate(rho_e2)], [0, rho_e2, rho_ee]])
open_scheme = {
    "hamiltonian": sp.diag(0, 0, -Delta) - Omega / 2 * (ket_bra(3, 1, 2) + ket_bra(3, 2, 1)),
    "jumps": [sp.sqrt(b) * ket_bra(3, 0, 2), sp.sqrt(1 - b) * ket_bra(3, 1, 2)],
    "ground": sp.diag(1, 1, 0),
    "rho_thermal": sp.diag(1 - p_2, p_2, 0),
}
open_rho_dot = master_equation(open_rho, **open_scheme)
equations = [open_rho_dot[0, 0], open_rho_dot[1, 1], open_rho_dot[2, 2], sp.re(open_rho_dot[2, 1]), sp.im(open_rho_dot[2, 1])]
steady = sp.solve(equations, [rho_11, rho_22, rho_ee, coherence_real, coherence_imag], dict=True)[0]
open_coherence = sp.factor(rho_e2.subs(steady))
open_shown = sp.collect(sp.factor(open_coherence.subs(in_gamma)), Omega, sp.factor).subs(Gamma + Gamma_t, Gamma_1)
assert sp.simplify(open_shown.subs(widths) - open_coherence) == 0
sp.Eq(coherence_symbol, open_shown)
```

With $\Gamma_1 = \Gamma + \Gamma_t$ of {doc}`two-level`, this is the two-level coherence
weighted by $p_2$, with $\gamma_\perp\Gamma_1$ replaced by the square of a saturation Rabi
frequency $\Omega_s$:

$$
\rho_{e2} = \frac{p_2\Omega}{2}\,
\frac{i\gamma_\perp - \Delta}{\gamma_\perp^2 + \Delta^2 + \gamma_\perp^2\Omega^2/\Omega_s^2}, \qquad
\Omega_s^2 = \frac{2\gamma_\perp\Gamma_1(\Gamma_t + R_\mathrm{SE})}
{b\Gamma + 2\Gamma_t + (1 + p_2)R_\mathrm{SE}} .
$$

With $b = 1/2$ and no spin exchange, $\Omega_s^2$ is the closed form of `test_open_lambda`
in `tests/test_steady.py`.

```{code-cell} python
omega_s_squared = 2 * gamma * Gamma_1 * (Gamma_t + R_SE) / (b * Gamma + 2 * Gamma_t + (1 + p_2) * R_SE)
open_closed = p_2 * Omega / 2 * (sp.I * gamma - Delta) / (gamma**2 + Delta**2 + gamma**2 * Omega**2 / omega_s_squared)
test_form = 2 * gamma * Gamma_t * (Gamma + Gamma_t) / (Gamma / 2 + 2 * Gamma_t)

assert sp.simplify(open_coherence - open_closed.subs(widths)) == 0
assert sp.simplify((omega_s_squared - test_form).subs({b: sp.Rational(1, 2), R_SE: 0}).subs(widths)) == 0
```

### Pumping against refill

The coherence equation alone gives
$\rho_{e2} = -\tfrac{\Omega}{2}(\rho_{22} - \rho_{ee})/(\Delta + i\gamma_\perp)$, which turns
the population equations into exact rate equations, with the excitation rate
$r = \Omega^2\gamma_\perp/[2(\gamma_\perp^2 + \Delta^2)]$:
$\dot\rho_{ee} = r(\rho_{22} - \rho_{ee}) - \Gamma_1\rho_{ee}$.

```{code-cell} python
coherence_of_populations = sp.solve(open_rho_dot[2, 1].subs(coherence_imag, (coherence_symbol - coherence_real) / sp.I), coherence_symbol)[0]
open_in_populations = {coherence_real: sp.re(coherence_of_populations), coherence_imag: sp.im(coherence_of_populations)}
excitation_rate = Omega**2 * gamma / (2 * (gamma**2 + Delta**2))

assert sp.simplify(coherence_of_populations + Omega / 2 * (rho_22 - rho_ee) / (Delta + sp.I * gamma).subs(widths)) == 0
assert sp.simplify(open_rho_dot[2, 2].subs(open_in_populations) - (excitation_rate * (rho_22 - rho_ee) - Gamma_1 * rho_ee).subs(widths)) == 0
```

$\chi$ falls to half at $\Omega^2 = \Omega_s^2(1 + \Delta^2/\gamma_\perp^2)$, where the
excitation rate is $r_s = \Omega_s^2/2\gamma_\perp$. The two-level atom ($b = 0$, no spin
exchange) needs $r_s = \Gamma_1/2$: excitation must compete with decay. With $b > 0$ and
$\Gamma_t, R_\mathrm{SE} \ll \Gamma$, $r_s \to (\Gamma_t + R_\mathrm{SE})/b$: the pumping
rate $br$ only has to compete with the refill rate.

```{code-cell} python
epsilon = sp.Symbol("epsilon", positive=True)
slow_refill = {Gamma_t: epsilon * Gamma_t, R_SE: epsilon * R_SE}
half_saturation = {Omega: sp.sqrt(omega_s_squared * (1 + Delta**2 / gamma**2))}
saturation_rate = excitation_rate.subs(half_saturation)

assert sp.simplify((open_closed / Omega).subs(half_saturation) / (open_closed / Omega).subs(Omega, 0) - sp.Rational(1, 2)) == 0
assert sp.simplify(saturation_rate - omega_s_squared / (2 * gamma)) == 0
assert sp.simplify(saturation_rate.subs({b: 0, R_SE: 0}) - Gamma_1 / 2) == 0
assert sp.simplify(sp.limit(saturation_rate.subs(population_decay).subs(slow_refill) / epsilon, epsilon, 0) - (Gamma_t + R_SE) / b) == 0
```

### Kerr coefficient

As for the two-level atom, $\mathrm{d}\chi/\mathrm{d}I = (2Nd^2/\varepsilon_0\hbar)\,a_3\,\Omega^2/I$ at $I = 0$, with
$a_3$ the cubic Taylor coefficient of the coherence in $\Omega$, and $n_2 = \operatorname{Re}(\mathrm{d}\chi/\mathrm{d}I)/2$ is
proportional to $\operatorname{Re}a_3$. Here, with the two-level $a_3$ of {doc}`two-level` for comparison,

```{code-cell} python
TAYLOR_CUBIC = 6  # 3!, dimensionless: a_3 = rho_e2'''(0)/3!, Taylor's theorem (DLMF 1.4.35); alkalichi.susceptibility.TAYLOR_CUBIC

open_linear = sp.factor(sp.diff(open_coherence, Omega).subs(Omega, 0).subs(in_gamma))
open_cubic = sp.factor(sp.diff(open_coherence, Omega, 3).subs(Omega, 0).subs(in_gamma) / TAYLOR_CUBIC)
two_level_cubic = -(sp.I * gamma - Delta) * gamma / (2 * Gamma_1 * (gamma**2 + Delta**2) ** 2)
kerr_ratio = sp.simplify(open_cubic / (p_2 * two_level_cubic.subs(population_decay)))

assert sp.simplify(open_cubic + open_linear * gamma**2 / (omega_s_squared * (gamma**2 + Delta**2)).subs(population_decay)) == 0
assert sp.simplify(kerr_ratio.subs({b: 0, R_SE: 0})) == 1
assert Delta not in kerr_ratio.free_symbols
assert sp.simplify(kerr_ratio - (b * Gamma + 2 * Gamma_t + (1 + p_2) * R_SE) / (2 * (Gamma_t + R_SE))) == 0
assert sp.simplify(sp.limit(kerr_ratio.subs(slow_refill) * epsilon, epsilon, 0) - b * Gamma / (2 * (Gamma_t + R_SE))) == 0
open_far_wing = sp.limit(sp.re(open_cubic) * Delta**3, Delta, sp.oo)
assert sp.simplify(sp.limit(open_far_wing.subs(slow_refill) * epsilon, epsilon, 0) - b * p_2 * gamma / (4 * (Gamma_t + R_SE))) == 0
sp.Eq(sp.Symbol("a_3"), open_cubic)
```

that is $a_3 = -a_1\gamma_\perp^2/[\Omega_s^2(\gamma_\perp^2 + \Delta^2)]$. At $b = 0$ without
spin exchange it is $p_2$ times the two-level $a_3$, and in general its ratio to it does not
depend on the detuning:

$$
\frac{a_3}{p_2\,a_3^\text{two-level}} = \frac{b\Gamma + 2\Gamma_t + (1 + p_2)R_\mathrm{SE}}{2(\Gamma_t + R_\mathrm{SE})}
\;\to\; \frac{b\Gamma}{2(\Gamma_t + R_\mathrm{SE})}
\quad (\Gamma_t, R_\mathrm{SE} \ll \Gamma).
$$

The far wing keeps the two-level $1/\Delta^3$, with the decay rate replaced by the refill
rate: $\operatorname{Re}a_3 \to b\,p_2\gamma_\perp/[4\Delta^3(\Gamma_t + R_\mathrm{SE})]$ in the same limit.

## The double Λ

In the alkali atom both ground levels are driven. The double Λ has levels
$(1, 2, e_1, e_2)$: the light drives $F \leftrightarrow e_F$ with dipole element $\mu_F$ at
detuning $\Delta_F$, $\Delta_2 = \Delta$ and $\Delta_1 = \Delta - \omega_\mathrm{hfs}$ for a
ground splitting $\omega_\mathrm{hfs}$, and $e_F$ decays to the other ground level with
branching ratio $b_F$. Each optical coherence still couples one ground level to one
excited level, so its own equation gives
$\rho_{e_FF} = -\tfrac{\mu_F\Omega}{2}L_F(\rho_{FF} - \rho_{e_Fe_F})$ with
$L_F = 1/(\Delta_F + i\gamma_\perp)$, and the populations obey exact rate equations with
excitation rates $r_F = \mu_F^2\Omega^2\gamma_\perp/[2(\gamma_\perp^2 + \Delta_F^2)]$:

```{code-cell} python
mu_1, mu_2, b_1, b_2, r_1, r_2 = sp.symbols("mu_1 mu_2 b_1 b_2 r_1 r_2", positive=True)
omega_hfs = sp.Symbol(r"\omega_\mathrm{hfs}", positive=True)
L_1, L_2 = sp.symbols("L_1 L_2")
populations = (rho_11, rho_22, *sp.symbols(r"\rho_{e_1e_1} \rho_{e_2e_2}", real=True))
parts = sp.symbols(r"\rho'_{e_11} \rho''_{e_11} \rho'_{e_22} \rho''_{e_22}", real=True)
p_1, dipoles, detunings, lorentzian_symbols = 1 - p_2, (mu_1, mu_2), (Delta - omega_hfs, Delta), (L_1, L_2)

double_rho = sp.diag(*populations)
for f in (0, 1):
    double_rho[2 + f, f], double_rho[f, 2 + f] = parts[2 * f] + sp.I * parts[2 * f + 1], parts[2 * f] - sp.I * parts[2 * f + 1]
dipole_matrix = mu_1 * (ket_bra(4, 0, 2) + ket_bra(4, 2, 0)) + mu_2 * (ket_bra(4, 1, 3) + ket_bra(4, 3, 1))
branching = [(0, 2, 1 - b_1), (1, 2, b_1), (0, 3, b_2), (1, 3, 1 - b_2)]  # (ground, excited, ratio)
double_scheme = {
    "hamiltonian": sp.diag(-omega_hfs, 0, -Delta, -Delta) - Omega / 2 * dipole_matrix,
    "jumps": [sp.sqrt(ratio) * ket_bra(4, ground, excited) for ground, excited, ratio in branching],
    "ground": sp.diag(1, 1, 0, 0),
    "rho_thermal": sp.diag(p_1, p_2, 0, 0),
}
double_rho_dot = master_equation(double_rho, **double_scheme)

double_in_populations = {}
for f in (0, 1):
    real, imag = parts[2 * f : 2 * f + 2]
    eliminated = sp.solve(double_rho_dot[2 + f, f].subs(imag, (coherence_symbol - real) / sp.I), coherence_symbol)[0]
    closed = -dipoles[f] * Omega / 2 * (populations[f] - populations[2 + f]) / (detunings[f] + sp.I * gamma)
    assert sp.simplify(eliminated - closed.subs(widths)) == 0
    double_in_populations |= {real: sp.re(eliminated), imag: sp.im(eliminated)}

rho_e1e1, rho_e2e2 = populations[2:]
ground_total = rho_11 + rho_22
rate_equations = [
    -r_1 * (rho_11 - rho_e1e1) + Gamma * ((1 - b_1) * rho_e1e1 + b_2 * rho_e2e2) - Gamma_t * (rho_11 - p_1) + R_SE * (p_1 * ground_total - rho_11),
    -r_2 * (rho_22 - rho_e2e2) + Gamma * (b_1 * rho_e1e1 + (1 - b_2) * rho_e2e2) - Gamma_t * (rho_22 - p_2) + R_SE * (p_2 * ground_total - rho_22),
    r_1 * (rho_11 - rho_e1e1) - Gamma_1 * rho_e1e1,
    r_2 * (rho_22 - rho_e2e2) - Gamma_1 * rho_e2e2,
]
rates_per_rabi_squared = {r: mu**2 * gamma / (2 * (gamma**2 + d**2)) for r, mu, d in zip((r_1, r_2), dipoles, detunings, strict=True)}
excitation = {r: Omega**2 * rate for r, rate in rates_per_rabi_squared.items()}
for level, equation in enumerate(rate_equations):
    assert sp.simplify(double_rho_dot[level, level].subs(double_in_populations) - equation.subs(excitation).subs(widths)) == 0
```

These linear equations give the steady state at any intensity. To first order in
$\Omega^2$, that is in the $r_F$, the population of F = 2 changes by

```{code-cell} python
exact = sp.solve([equation.subs(population_decay) for equation in rate_equations], populations, dict=True)[0]
first_order = {level: sum(r * sp.diff(value, r).subs({r_1: 0, r_2: 0}) for r in (r_1, r_2)) for level, value in exact.items()}
sp.Eq(sp.Symbol(r"\delta\rho_{22}"), sp.collect(sp.factor(first_order[rho_22]), [Gamma, Gamma_t, R_SE], sp.factor))
```

$$
\delta\rho_{22} = \frac{\Gamma(b_1p_1r_1 - b_2p_2r_2) - \Gamma_t p_2r_2 - R_\mathrm{SE}\,p_2(p_1r_1 + p_2r_2)}
{\Gamma_1(\Gamma_t + R_\mathrm{SE})},
$$

$\delta\rho_{11}$ is the same with 1 and 2 swapped, and $\rho_{e_Fe_F} = p_Fr_F/\Gamma_1$.
The terms in $\Gamma b_F$ are the net pumping between the ground levels, held back only by
the refill rate $\Gamma_t + R_\mathrm{SE}$. Inserted in the coherence
$\sum_F \mu_F\rho_{e_FF}$, they give the part of $a_3$ in $1/(\Gamma_t + R_\mathrm{SE})$,

$$
a_3^\text{pump} = \frac{(\mu_2^2L_2 - \mu_1^2L_1)(b_2p_2r_2 - b_1p_1r_1)}{2\Omega^2(\Gamma_t + R_\mathrm{SE})}:
$$

the net pumping rate from F = 2 to F = 1 times the difference between the linear
responses of the two levels.

```{code-cell} python
def ground_change(own, other):
    """First-order change of one ground population; own and other are (r_F, p_F, b_F)."""
    (r_own, p_own, b_own), (r_other, p_other, b_other) = own, other
    pumping = Gamma * (b_other * p_other * r_other - b_own * p_own * r_own)
    loss = Gamma_t * p_own * r_own + R_SE * p_own * (p_own * r_own + p_other * r_other)
    return (pumping - loss) / (Gamma_1 * (Gamma_t + R_SE))


level_1, level_2 = (r_1, p_1, b_1), (r_2, p_2, b_2)
assert sp.simplify(first_order[rho_22] - ground_change(level_2, level_1).subs(population_decay)) == 0
assert sp.simplify(first_order[rho_11] - ground_change(level_1, level_2).subs(population_decay)) == 0
assert all(sp.simplify(first_order[e] - p * r / (Gamma + Gamma_t)) == 0 for e, p, r in ((rho_e1e1, p_1, r_1), (rho_e2e2, p_2, r_2)))

cubic_times_rabi_squared = sum(-mu**2 / 2 * L * (first_order[populations[f]] - first_order[populations[2 + f]]) for f, (mu, L) in enumerate(zip(dipoles, lorentzian_symbols, strict=True)))
pump = sp.limit(cubic_times_rabi_squared.subs(slow_refill) * epsilon, epsilon, 0)
assert sp.simplify(pump - (mu_2**2 * L_2 - mu_1**2 * L_1) * (b_2 * p_2 * r_2 - b_1 * p_1 * r_1) / (2 * (Gamma_t + R_SE))) == 0
```

### Far from resonance

For $|\Delta| \ll \omega_\mathrm{hfs}$, $r_1$ and $L_1$ vanish and the double Λ is the open
Λ of F = 2 with $b = b_2$, scaled by $\mu_2^4$: its Kerr coefficient falls as
$1/[\Delta^3(\Gamma_t + R_\mathrm{SE})]$. For $|\Delta| \gg \omega_\mathrm{hfs}$ both
factors of $a_3^\text{pump}$ shrink. With $\mu_1 = \mu_2 = \mu$, the response difference
is $\mu^2(L_2 - L_1) \approx -\mu^2\omega_\mathrm{hfs}/\Delta^2$, and
$\operatorname{Re}a_3^\text{pump} \to \mu^4\gamma_\perp\omega_\mathrm{hfs}(b_1p_1 - b_2p_2)/[4\Delta^4(\Gamma_t + R_\mathrm{SE})]$.
If, in addition, the thermal state balances the two pumping directions, $b_1p_1 = b_2p_2$,
this term cancels too and $\operatorname{Re}a_3^\text{pump} \to
\mu^4\gamma_\perp\omega_\mathrm{hfs}^2b_2p_2/[2\Delta^5(\Gamma_t + R_\mathrm{SE})]$.

With equal $\mu_F$ the leading $1/\Delta^3$ term of the whole $a_3$ is the two-level law
of all the atoms, $\operatorname{Re}a_3 \to \mu^4\gamma_\perp/(2\Gamma_1\Delta^3)$,
balanced or not: the pumping only moves atoms between two levels that respond alike at
this order. The coefficients of $L_F$ in $a_3$ are real, so $\operatorname{Re}a_3$ takes
$\operatorname{Re}L_F$, and each term of $a_3$ is one $r_F$ times one $L_F$; for this
leading term $r_F\Delta^2/\Omega^2 \to \mu_F^2\gamma_\perp/2$ and
$\Delta\operatorname{Re}L_F \to 1$. The return is slow. In the balanced case the pumping
term is $b_2p_2\Gamma_1\omega_\mathrm{hfs}^2/[(\Gamma_t + R_\mathrm{SE})\Delta^2]$ times the
two-level term, so it dominates up to
$|\Delta| \sim \omega_\mathrm{hfs}\sqrt{b_2p_2\Gamma_1/(\Gamma_t + R_\mathrm{SE})}$, far
beyond $\omega_\mathrm{hfs}$ when the refill is slow.

```{code-cell} python
double_cubic = cubic_times_rabi_squared.subs(rates_per_rabi_squared).subs({L: 1 / (d + sp.I * gamma) for L, d in zip(lorentzian_symbols, detunings, strict=True)})
far_from_f1 = cubic_times_rabi_squared.subs({r_1: 0, L_1: 0}).subs(rates_per_rabi_squared).subs({L_2: 1 / (Delta + sp.I * gamma)})
assert sp.simplify(far_from_f1 - mu_2**4 * open_cubic.subs(b, b_2)) == 0

mu = sp.Symbol("mu", positive=True)
equal_dipoles, balanced = {mu_1: mu, mu_2: mu}, {b_1: b_2 * p_2 / p_1}
real_lorentzians = {L: d / (d**2 + gamma**2) for L, d in zip(lorentzian_symbols, detunings, strict=True)}
assert all(sp.diff(cubic_times_rabi_squared, L).is_real for L in lorentzian_symbols)
assert sp.limit((1 / (Delta + sp.I * gamma) - 1 / (Delta - omega_hfs + sp.I * gamma)) * Delta**2, Delta, sp.oo) == -omega_hfs
pump_wing = pump.subs(rates_per_rabi_squared).subs(real_lorentzians).subs(equal_dipoles)
far_rates = {r: sp.limit(rate * Delta**2, Delta, sp.oo) for r, rate in rates_per_rabi_squared.items()}
assert all(sp.limit(real_lorentzians[L] * Delta, Delta, sp.oo) == 1 for L in lorentzian_symbols)
assert all(sum(power[:2]) == 1 and sum(power[2:]) == 1 for power in sp.Poly(cubic_times_rabi_squared, r_1, r_2, L_1, L_2).monoms())
whole_wing = cubic_times_rabi_squared.subs(far_rates).subs({L_1: 1, L_2: 1}).subs(equal_dipoles)
assert sp.simplify(sp.limit(pump_wing * Delta**4, Delta, sp.oo) - mu**4 * gamma * omega_hfs * (b_1 * p_1 - b_2 * p_2) / (4 * (Gamma_t + R_SE))) == 0
assert sp.simplify(sp.limit(pump_wing.subs(balanced) * Delta**5, Delta, sp.oo) - mu**4 * gamma * omega_hfs**2 * b_2 * p_2 / (2 * (Gamma_t + R_SE))) == 0
assert sp.simplify(whole_wing - mu**4 * gamma / (2 * (Gamma + Gamma_t))) == 0
balanced_pump_wing = mu**4 * gamma * omega_hfs**2 * b_2 * p_2 / (2 * (Gamma_t + R_SE) * Delta**5)
pump_over_two_level = b_2 * p_2 * (Gamma + Gamma_t) * omega_hfs**2 / ((Gamma_t + R_SE) * Delta**2)
assert sp.simplify(balanced_pump_wing / (whole_wing / Delta**3) - pump_over_two_level) == 0
```

⁸⁷Rb is balanced. Reduce its D2 line to a double Λ by giving each ground level F its total
$\pi$ strength $\mu_F^2 = \sum_{F'}(D_\pi)_{FF'}^2$ and the branching of its excited levels
weighted by the same strengths, from the hyperfine basis of alkalichi:

```{code-cell} python
from alkalichi.basis import build_basis

BALANCE_TOLERANCE = 1e-15  # absolute; measured 0.0 (strengths) and 2.8e-17 (pumping)

rubidium = build_basis("Rb87", ("D2",), "hyperfine")
ground_dipoles_squared = rubidium.pi_dipole["D2"][rubidium.ground] ** 2  # [F, level]
decay_to_ground = sum(jump**2 for jump in rubidium.decay["D2"])[rubidium.ground]  # [F, level]: branching ratio
strengths = ground_dipoles_squared.sum(axis=1)
to_other_ground = (ground_dipoles_squared * decay_to_ground[::-1]).sum(axis=1) / strengths  # row F=1 pairs with F=2
thermal_ground = rubidium.rho_thermal[rubidium.ground]
print(f"mu_F^2 = {strengths}, b_F = {to_other_ground}, p_F = {thermal_ground}")
assert abs(strengths[0] - strengths[1]) < BALANCE_TOLERANCE
assert abs(to_other_ground[0] * thermal_ground[0] - to_other_ground[1] * thermal_ground[1]) < BALANCE_TOLERANCE
```

In this reduction ⁸⁷Rb has $\mu_1 = \mu_2$ and $b_1p_1 = b_2p_2$: beyond
$\omega_\mathrm{hfs}$ its pumping term falls as $\omega_\mathrm{hfs}^2/\Delta^5$, with no
$\omega_\mathrm{hfs}/\Delta^4$ term, and its Kerr coefficient tends to the two-level law of
all the atoms at the slow rate given above.

## Check against alkalichi

Build both schemes as alkalichi bases with the ⁸⁷Rb D2 decay rate, reduced dipole and
ground splitting, the $\mu_F$, $b_F$ and $p_F$ above (the open Λ takes $b = b_2$ and
$\mu_2 = 1$), and the density, self-broadening, transit and spin-exchange rates of the
reference regime (150 °C, $w$ = 2.23 mm), for atoms at rest (no Doppler average). Compare, from the far red wing to beyond the
F = 1 line, $\chi(I)$ from 10⁻² to 10⁸ W/m²
({func}`~alkalichi.susceptibility.chi_prefactor`,
{func}`~alkalichi.susceptibility.rabi_frequency`,
{func}`~alkalichi.susceptibility.coherence`) and $\mathrm{d}\chi/\mathrm{d}I$ at $I = 0$
({func}`~alkalichi.susceptibility.coherence_cubic`). For the double Λ the closed form is
the exact solution of the rate equations.

```{code-cell} python
from dataclasses import replace

import numpy as np

from alkalichi.basis import Level
from alkalichi.constants import HBAR, ISOTOPES, MHZ, SPEED_OF_LIGHT, VACUUM_PERMITTIVITY
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import chi_prefactor, coherence, coherence_cubic, collision_rates, rabi_frequency

ZERO_CELSIUS = 273.15  # K
TEMPERATURE = ZERO_CELSIUS + 150.0  # K; reference regime of the explanation pages
WAIST = 2.23e-3  # m, 1/e^2 radius; reference regime of the explanation pages
DETUNINGS = 2 * np.pi * np.array([-5e9, -2e9, -1e8, 0.0, 3e7, 2e9, 6.8e9, 9e9])  # rad/s; both lines and the wings
INTENSITIES = np.logspace(-2, 8, 6)  # W/m^2; weak field to deep saturation
UNIT_INTENSITY = 1.0  # W/m^2
TOLERANCE = 1e-11  # relative; measured 1.3e-15 (open), 2.7e-13 chi and 6.0e-13 slope (double), set by the float64 cancellation of the closed form, not by the solver

isotope = ISOTOPES["Rb87"]
line = isotope.lines["D2"]
reference = collision_rates(rubidium, "D2", TEMPERATURE, WAIST)
density, dipole, epsilon_0, hbar, c, intensity = sp.symbols("N d varepsilon_0 hbar c I", positive=True)
values = {
    Gamma: line.decay_rate, Gamma_self: float(reference.self_broadening), Gamma_t: float(reference.transit),
    R_SE: float(reference.ground_relaxation), density: float(reference.density), dipole: line.reduced_dipole,
    epsilon_0: VACUUM_PERMITTIVITY, hbar: HBAR, c: SPEED_OF_LIGHT, p_2: thermal_ground[1],
    omega_hfs: MHZ * (isotope.ground_shift[2] - isotope.ground_shift[1]),
    mu_1: np.sqrt(strengths[0]), mu_2: np.sqrt(strengths[1]), b_1: to_other_ground[0], b_2: to_other_ground[1], b: to_other_ground[1],
}


def numeric(matrix):
    """A sympy matrix at the Rb87 values, as a float array."""
    return np.array(matrix.subs(values), dtype=float)


def scheme_basis(excited_f, hamiltonian, jumps, ground, rho_thermal):
    """The Rb87 D2 basis restricted to a scheme whose levels are F = 1, F = 2, then excited levels F' = excited_f."""
    labels = (Level("ground", 1, None), Level("ground", 2, None), *(Level("D2", f, None) for f in excited_f))
    return replace(
        rubidium,
        labels=labels,
        ground=np.flatnonzero(numeric(ground).diagonal()),
        excited={"D2": np.flatnonzero(1 - numeric(ground).diagonal())},
        energy=numeric(hamiltonian.subs({Delta: 0, Omega: 0})).diagonal(),
        pi_dipole={"D2": numeric(-2 * sp.diff(hamiltonian, Omega))},
        decay={"D2": tuple(numeric(jump) for jump in jumps)},
        rho_thermal=numeric(rho_thermal).diagonal(),
    )


def largest_errors(basis, chi_closed, slope_closed):
    """Largest relative differences between alkalichi and the closed chi(Delta, I) and slope(Delta)."""
    sup = build_superoperators(basis)
    rates = collision_rates(basis, "D2", TEMPERATURE, WAIST)
    prefactor = float(chi_prefactor(rates.density, line.reduced_dipole))
    rabi_squared = float(rabi_frequency(UNIT_INTENSITY, line.reduced_dipole)) ** 2 / UNIT_INTENSITY
    rabi = np.asarray(rabi_frequency(INTENSITIES, line.reduced_dipole))
    chi_error = max(
        abs(prefactor * complex(coherence(r, sup=sup, line="D2", detuning=delta, rates=rates)) / r / chi_closed(delta, i) - 1)
        for delta in DETUNINGS
        for r, i in zip(rabi, INTENSITIES, strict=True)
    )
    slope_error = max(abs(prefactor * complex(coherence_cubic(sup, "D2", delta, rates)) * rabi_squared / slope_closed(delta) - 1) for delta in DETUNINGS)
    return chi_error, slope_error


rabi_squared_per_intensity = 2 * dipole**2 / (c * epsilon_0 * hbar**2)
prefactor = 2 * density * dipole**2 / (epsilon_0 * hbar)
rabi_of_intensity = sp.sqrt(rabi_squared_per_intensity * intensity)
lorentzians = {L: 1 / (d + sp.I * gamma) for L, d in zip(lorentzian_symbols, detunings, strict=True)}
double_coherence = sum(-mu**2 * Omega / 2 * L * (exact[populations[f]] - exact[populations[2 + f]]) for f, (mu, L) in enumerate(zip(dipoles, lorentzian_symbols, strict=True)))
schemes = {  # name: (basis, coherence / Omega, a_3)
    "open": (scheme_basis((2,), **open_scheme), open_closed.subs(widths) / Omega, open_cubic),
    "double": (scheme_basis((1, 2), **double_scheme), (double_coherence / Omega).subs(excitation).subs(lorentzians).subs(widths), double_cubic),
}
for name, (basis, coherence_per_rabi, cubic) in schemes.items():
    chi_closed = sp.lambdify((Delta, intensity), (prefactor * coherence_per_rabi.subs(Omega, rabi_of_intensity)).subs(values))
    slope_closed = sp.lambdify(Delta, (prefactor * cubic * rabi_squared_per_intensity).subs(widths).subs(values))
    chi_error, slope_error = largest_errors(basis, chi_closed, slope_closed)
    print(f"{name} Λ, largest relative difference: chi {chi_error:.1e}, d chi / d I at I = 0 {slope_error:.1e}")
    assert chi_error < TOLERANCE
    assert slope_error < TOLERANCE
```

alkalichi reproduces both closed forms to rounding, spin exchange included.
