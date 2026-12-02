---
file_format: mystnb
kernelspec:
  name: python3
---

# The pole form of the steady state

This page derives with [sympy](https://docs.sympy.org) the pole form behind
{doc}`../explanation/poles`,

$$\frac{\rho_{eg}(\Omega)}{\Omega} = \sum_{j=1}^{r} \frac{\gamma_j}{1 - \Omega^2\mu_j} ,$$

from the parity of the steady state in $\Omega$, works it out for the two-level atom of
{doc}`two-level` and an open Λ, and checks it against the native pole code.

## Parity in the Rabi frequency

The master equation of {doc}`../explanation/obe`, in a hyperfine basis (one level per F),
has the light $H/\hbar = -\Delta P_e - \tfrac{\Omega}{2}D_\pi$, emission at $\Gamma$
through jump operators $L_q$, self-broadening $\Gamma_\mathrm{self}$ of the optical
coherences, transit $\Gamma_t$ towards $\rho_\mathrm{th}$, and spin exchange
$R_\mathrm{SE}$ towards $\rho_\mathrm{th}\operatorname{Tr}\rho_g$, under which the ground
coherences between different F decay at $\tfrac58R_\mathrm{SE}$. The cells write
$\Gamma_\mathrm{self}$ through the half width
$\gamma_\perp = (\Gamma + \Gamma_\mathrm{self})/2 + \Gamma_t$ of {doc}`two-level`.

```{code-cell} python
from collections import namedtuple

import sympy as sp

SPIN_EXCHANGE_COHERENCE = sp.Rational(5, 8)  # (6 I_n + 1)/(8 I_n + 4) at I_n = 3/2, explanation/obe

Delta, Omega = sp.symbols("Delta Omega", real=True)
Gamma, Gamma_t = sp.symbols("Gamma Gamma_t", positive=True)
Gamma_self = sp.Symbol(r"\Gamma_\mathrm{self}", nonnegative=True)
R_SE = sp.Symbol(r"R_\mathrm{SE}", nonnegative=True)
Omega_squared = sp.Symbol(r"\Omega^2", positive=True)
gamma = sp.Symbol(r"\gamma_\perp", positive=True)
Gamma_1 = sp.Symbol("Gamma_1", positive=True)
self_in_width = {Gamma_self: 2 * gamma - Gamma - 2 * Gamma_t}  # gamma_perp = (Gamma + Gamma_self) / 2 + Gamma_t


Atom = namedtuple("Atom", "names ground f dipole jumps thermal")  # hyperfine basis: ground flags, F, pi dipole, jumps


def density_matrix(names):
    """Hermitian rho: real populations, rho_ij = rho'_ij + i rho''_ij for i < j."""
    rho = sp.diag(*[sp.Symbol(rf"\rho_{{{a}{a}}}", real=True) for a in names])
    for i, a in enumerate(names):
        for j in range(i + 1, len(names)):
            real, imag = sp.symbols(rf"\rho'_{{{a}{names[j]}}} \rho''_{{{a}{names[j]}}}", real=True)
            rho[i, j], rho[j, i] = real + sp.I * imag, real - sp.I * imag
    return rho


def real_coordinates(matrix):
    """Populations, then Re and Im of each matrix[i, j] with i < j: the order of the real coordinates x."""
    n = matrix.shape[0]
    pairs = [part(matrix[i, j]) for i in range(n) for j in range(i + 1, n) for part in (sp.re, sp.im)]
    return sp.Matrix([sp.re(matrix[i, i]) for i in range(n)] + pairs)


def master_equation(rho, atom, rabi):
    """Time derivative d rho / dt at Rabi frequency rabi."""
    p_g = sp.diag(*[int(g) for g in atom.ground])
    p_e = sp.eye(p_g.shape[0]) - p_g
    thermal = sp.diag(*atom.thermal)
    hamiltonian = -Delta * p_e - rabi / 2 * atom.dipole
    emission = sum((jump * rho * jump.H - (jump.H * jump * rho + rho * jump.H * jump) / 2 for jump in atom.jumps), sp.zeros(*rho.shape))
    ground_block = p_g * rho * p_g
    weights = sp.Matrix(*rho.shape, lambda i, j: 1 if atom.f[i] == atom.f[j] else SPIN_EXCHANGE_COHERENCE)
    return (
        -sp.I * (hamiltonian * rho - rho * hamiltonian)
        + Gamma * emission
        - Gamma_self / 2 * (p_g * rho * p_e + p_e * rho * p_g)
        - Gamma_t * (rho - thermal)
        + R_SE * (ground_block.trace() * thermal - ground_block.multiply_elementwise(weights))
    ).applyfunc(sp.expand)


def parity(atom):
    """S = P_g - P_e."""
    return sp.diag(*[1 if g else -1 for g in atom.ground])
```

Let $S = P_g - P_e$. Conjugation by $S$ flips the sign of the optical coherences
$\rho_{ge}$, $\rho_{eg}$ and keeps the populations and the $gg$ and $ee$ coherences. Every
term but the light maps each of these blocks into itself, or $ee$ into $gg$ (emission),
while $D_\pi$ only connects $g$ to $e$, so $SD_\pi S = -D_\pi$; $\rho_\mathrm{th}$ is
diagonal. Hence

$$S\,\dot\rho(\rho;\,\Omega)\,S = \dot\rho(S\rho S;\,-\Omega), \qquad S\rho_\mathrm{th}S = \rho_\mathrm{th} .$$

Check it for the two-level atom of {doc}`two-level` and for the open Λ of the test suite:
ground levels $1$ (F = 1) and $2$ (F = 2), an excited level $e$ (F′ = 2) driven from
$2$ only and decaying to both with branching ratio ½, thermal populations ⅜ and ⅝.

```{code-cell} python
HALF = sp.Rational(1, 2)  # branching ratio of e to each ground level of the open Lambda
THERMAL_F1, THERMAL_F2 = sp.Rational(3, 8), sp.Rational(5, 8)  # (2F + 1)/8 at I_n = 3/2; open_lambda fixture

two_level = Atom(("g", "e"), (True, False), (1, 1), sp.Matrix([[0, 1], [1, 0]]), (sp.Matrix([[0, 1], [0, 0]]),), (1, 0))
open_lambda = Atom(
    ("1", "2", "e"), (True, True, False), (1, 2, 2), sp.Matrix([[0, 0, 0], [0, 0, 1], [0, 1, 0]]),
    (sp.sqrt(HALF) * sp.Matrix([[0, 0, 1], [0, 0, 0], [0, 0, 0]]), sp.sqrt(HALF) * sp.Matrix([[0, 0, 0], [0, 0, 1], [0, 0, 0]])),
    (THERMAL_F1, THERMAL_F2, 0),
)
for atom in (two_level, open_lambda):
    rho, s = density_matrix(atom.names), parity(atom)
    flipped = s * master_equation(rho, atom, Omega) * s - master_equation(s * rho * s, atom, -Omega)
    assert flipped.applyfunc(sp.expand).is_zero_matrix
```

With one equation replaced by $\operatorname{Tr}\rho = 1$, as
{func}`alkalichi.steady.steady_state` does, the steady state is unique, so
$\rho(-\Omega) = S\rho(\Omega)S$: populations and $gg$, $ee$ coherences are even in
$\Omega$, the optical coherences odd; the open Λ section checks it on the direct solve.

## The two blocks

The unknowns are the real coordinates $x$ of {doc}`../explanation/obe`: the populations,
then $\rho'_{ij}$ and $\rho''_{ij}$ for $i < j$. The steady state solves $Mx = b$, and $M$
is affine in $\Omega$, $M = A + \Omega R$. Ordering $x$ as $(x_e, x_o)$, even then odd
coordinates, $A$ has no even–odd block, $R$ no even–even or odd–odd block, and the source
has no odd entry:

```{code-cell} python
def steady_system(rho, atom):
    """Real coordinates x, matrix M and source b of the steady state M x = b, row 0 replaced by Tr rho = 1."""
    x = real_coordinates(rho)
    rows = real_coordinates(master_equation(rho, atom, Omega)).subs(self_in_width).applyfunc(sp.expand)
    matrix, source = rows.jacobian(x), -rows.subs(dict.fromkeys(x, 0))
    assert (matrix * x - source - rows).applyfunc(sp.expand).is_zero_matrix  # rows are affine in x
    matrix[0, :] = sp.Matrix([rho.trace()]).jacobian(x)
    source[0] = 1
    return x, matrix, source


def parity_indices(atom):
    """Indices of the even and odd real coordinates: even when both levels are ground or both excited."""
    n = len(atom.ground)
    same = [True] * n + [atom.ground[i] == atom.ground[j] for i in range(n) for j in range(i + 1, n) for _ in range(2)]
    return [k for k, flag in enumerate(same) if flag], [k for k, flag in enumerate(same) if not flag]


rho_lambda = density_matrix(open_lambda.names)
x_lambda, matrix_lambda, source_lambda = steady_system(rho_lambda, open_lambda)
even, odd = parity_indices(open_lambda)
constant, coupling = matrix_lambda.subs(Omega, 0), matrix_lambda.diff(Omega)
assert (matrix_lambda - constant - Omega * coupling).is_zero_matrix
assert constant.extract(even, odd).is_zero_matrix and constant.extract(odd, even).is_zero_matrix
assert coupling.extract(even, even).is_zero_matrix and coupling.extract(odd, odd).is_zero_matrix
assert source_lambda.extract(odd, [0]).is_zero_matrix
[x_lambda[k] for k in even], [x_lambda[k] for k in odd]
```

The steady state is therefore

$$A_e x_e + \Omega R_{eo} x_o = b_e, \qquad A_o x_o + \Omega R_{oe} x_e = 0 .$$

## Eliminating the odd block

Factor the coupling from the even to the odd block through its rank $r$,
$R_{oe} = P_oQ_o$, with $P_o$ the $r$ independent columns of $R_{oe}$ and $Q_o$ an
$r \times n_e$ matrix ([`interpolative`](https://github.com/taladjidi/alkalichi/blob/0f4a20fe1b10eeb505d0118b455c71a3e815e159/alkalichi/native.py#L473-L485)
picks them by pivoted QR). The odd block gives $x_o = -\Omega A_o^{-1}P_o\,y$ with
$y = Q_ox_e$, and $Q_oA_e^{-1}$ times the even block closes on $y$:

$$y = \beta + \Omega^2 H y, \qquad H = Q_oA_e^{-1}R_{eo}A_o^{-1}P_o, \qquad \beta = Q_oA_e^{-1}b_e .$$

The coherence is a row $r_o$ of the odd coordinates, $\rho_{eg} = r_ox_o$, so

$$\frac{\rho_{eg}}{\Omega} = \tau\,(1 - \Omega^2 H)^{-1}\beta, \qquad \tau = -r_oA_o^{-1}P_o,$$

a function of $\Omega^2$ only. $H$, $\beta$ and $\tau$ are the `h`, `q` and `t` of
[`build_reduced`](https://github.com/taladjidi/alkalichi/blob/0f4a20fe1b10eeb505d0118b455c71a3e815e159/native/cpu/poles.cpp#L152-L159).
Check against the direct solve on generic blocks, $n_e = n_o = 2$ and $r = 1$, with
every entry a symbol. The algebra runs in sympy's exact field of rational functions of
these symbols ([`DomainMatrix`](https://docs.sympy.org/latest/modules/polys/domainmatrix.html)),
where equality is exact and fast:

```{code-cell} python
from sympy.polys.matrices import DomainMatrix

N_EVEN, N_ODD, RANK = 2, 2, 1  # smallest blocks with a rank-deficient R_oe

shapes = {"A_e": (N_EVEN, N_EVEN), "A_o": (N_ODD, N_ODD), "R_eo": (N_EVEN, N_ODD), "P_o": (N_ODD, RANK), "Q_o": (RANK, N_EVEN), "b_e": (N_EVEN, 1), "r_o": (1, N_ODD)}
blocks = {name: sp.MatrixSymbol(name, *shape).as_explicit() for name, shape in shapes.items()}
field = sp.QQ.frac_field(Omega, *[entry for block in blocks.values() for entry in block])
a_e, a_o, r_eo, p_o, q_o, b_e, r_o = (DomainMatrix.from_Matrix(block).convert_to(field) for block in blocks.values())
omega, minus_one = field.convert(Omega), field.convert(-1)

full = a_e.hstack(r_eo * omega).vstack((p_o * q_o * omega).hstack(a_o))
direct = full.lu_solve(b_e.vstack(DomainMatrix.zeros((N_ODD, 1), field)))
reduced = q_o * a_e.inv() * r_eo * a_o.inv() * p_o
beta = q_o * a_e.inv() * b_e
tau = r_o * a_o.inv() * p_o * minus_one
resolvent = tau * (DomainMatrix.eye(RANK, field) - reduced * omega**2).inv() * beta
assert r_o * direct[N_EVEN:, :] == resolvent * omega
```

{doc}`../explanation/poles` writes the same elimination as
$(1 - \Omega^2K)\,x_e = A_e^{-1}b_e$ with the $n_e \times n_e$ matrix
$K = A_e^{-1}R_{eo}A_o^{-1}R_{oe}$. Since $K = (A_e^{-1}R_{eo}A_o^{-1}P_o)\,Q_o$ and $H$
is the same product in the other order, $\det(1 - \Omega^2K) = \det(1 - \Omega^2H)$: the
nonzero eigenvalues of $K$ are those of the $r \times r$ matrix $H$.

```{code-cell} python
kernel = a_e.inv() * r_eo * a_o.inv() * p_o * q_o
even_resolvent = DomainMatrix.eye(N_EVEN, field) - kernel * omega**2
assert even_resolvent * direct[:N_EVEN, :] == a_e.inv() * b_e
assert even_resolvent.det() == (DomainMatrix.eye(RANK, field) - reduced * omega**2).det()
```

## Partial fractions

With the eigen-decomposition $H = Y\operatorname{diag}(\mu_j)Y^{-1}$, the resolvent is a
sum of poles with residues $\gamma_j = (\tau Y)_j\,(Y^{-1}\beta)_j$. Its Taylor
coefficients in $\Omega^2$ are $\sum_j\gamma_j = \tau\beta$ and
$\sum_j\gamma_j\mu_j = \tau H\beta$: the linear and cubic coefficients $a_1$ and $a_3$ of
$\rho_{eg} = a_1\Omega + a_3\Omega^3 + \dots$, which the code writes as `slope` and
`cubic` without eigenvectors
([`write_closed_forms`](https://github.com/taladjidi/alkalichi/blob/0f4a20fe1b10eeb505d0118b455c71a3e815e159/native/cpu/poles.cpp#L181-L187)).
Generic $r = 2$:

```{code-cell} python
POLES = 2  # rank of the generic example

mu = sp.symbols(f"mu_1:{POLES + 1}")
eigenvectors, tau_generic, beta_generic = sp.MatrixSymbol("Y", POLES, POLES), sp.MatrixSymbol(r"\tau", 1, POLES), sp.MatrixSymbol(r"\beta", POLES, 1)
symbols = [Omega_squared, *mu, *[e for m in (eigenvectors, tau_generic, beta_generic) for e in m.as_explicit()]]
field_poles = sp.QQ.frac_field(*symbols)
y, t, b = (DomainMatrix.from_Matrix(m.as_explicit()).convert_to(field_poles) for m in (eigenvectors, tau_generic, beta_generic))
s, mus = field_poles.convert(Omega_squared), [field_poles.convert(m) for m in mu]
reduced_generic = y * DomainMatrix.diag(mus, field_poles) * y.inv()
left, right = t * y, y.inv() * b
residues = [left[0, j].element * right[j, 0].element for j in range(POLES)]
resolvent_generic = (t * (DomainMatrix.eye(POLES, field_poles) - reduced_generic * s).inv() * b)[0, 0].element

assert resolvent_generic == sum(g / (1 - s * m) for g, m in zip(residues, mus, strict=True))
assert sum(residues) == (t * b)[0, 0].element
assert sum(g * m for g, m in zip(residues, mus, strict=True)) == (t * reduced_generic * b)[0, 0].element
```

## The two-level atom

For a basis the same steps run on the blocks of its master equation, with $P_o$ the
pivot columns of $R_{oe}$. For the two-level atom $r = 1$, and the reduced matrix is a
single number:

```{code-cell} python
def reduced_system(matrix, source, readout, atom):
    """H, beta and tau of the steady state M x = b with coherence readout x, P_o the pivot columns of R_oe."""
    even, odd = parity_indices(atom)
    constant, coupling = matrix.subs(Omega, 0), matrix.diff(Omega)
    columns, factor = coupling.extract(odd, even).rank_decomposition()
    a_even_inv, a_odd_inv = constant.extract(even, even).inv(), constant.extract(odd, odd).inv()
    reduced = (factor * a_even_inv * coupling.extract(even, odd) * a_odd_inv * columns).applyfunc(sp.factor)
    beta = (factor * a_even_inv * source.extract(even, [0])).applyfunc(sp.factor)
    tau = (-readout.extract([0], odd) * a_odd_inv * columns).applyfunc(sp.factor)
    return reduced, beta, tau


def poles_of(reduced, beta, tau):
    """(mu_j, gamma_j) from the eigen-decomposition H = Y diag(mu) Y^-1."""
    vectors, eigenvalues = reduced.diagonalize()
    left, right = tau * vectors, vectors.inv() * beta
    return [(sp.factor(eigenvalues[j, j]), sp.factor(left[j] * right[j])) for j in range(reduced.shape[0])]


def pole_sum(poles):
    """sum_j gamma_j / (1 - Omega^2 mu_j)."""
    return sum(residue / (1 - Omega_squared * mu) for mu, residue in poles)


rho_two = density_matrix(two_level.names)
x_two, matrix_two, source_two = steady_system(rho_two, two_level)
readout_two = sp.Matrix([rho_two[1, 0]]).jacobian(x_two)  # rho_eg
reduced_two, beta_two, tau_two = reduced_system(matrix_two, source_two, readout_two, two_level)
poles_two = poles_of(reduced_two, beta_two, tau_two)
poles_two
```

With the coherence half width $\gamma_\perp$ and the population decay rate $\Gamma_1$ of
{doc}`two-level`, the pole and its residue are

$$\mu = -\frac{\gamma_\perp}{\Gamma_1(\gamma_\perp^2 + \Delta^2)}, \qquad
\gamma_1 = \frac{i\gamma_\perp - \Delta}{2(\gamma_\perp^2 + \Delta^2)} = a_1,$$

$\mu$ real and negative, so $1/(1 - \Omega^2\mu)$ is the saturation factor of
{doc}`two-level`. The partial fractions of the directly solved coherence give the same
single pole, and the pole form is the closed form of {doc}`two-level`:

```{code-cell} python
widths = {Gamma_1: Gamma + Gamma_t}
((mu_two, residue_two),) = poles_two
assert sp.simplify(mu_two - (-gamma / (Gamma_1 * (gamma**2 + Delta**2))).subs(widths)) == 0
assert sp.simplify(residue_two - ((sp.I * gamma - Delta) / (2 * (gamma**2 + Delta**2))).subs(widths)) == 0
assert sp.simplify(mu_two).is_negative

(solution_two,) = sp.linsolve((matrix_two, source_two), list(x_two))
assert not solution_two.free_symbols & set(x_two)  # unique steady state
per_rabi_two = sp.factor(rho_two[1, 0].subs(dict(zip(x_two, solution_two, strict=True))) / Omega).subs(Omega**2, Omega_squared)
fractions_two = sp.apart(per_rabi_two, Omega_squared)
closed_two = (sp.I * gamma - Delta) / (2 * (gamma**2 + Delta**2 + Omega_squared * gamma / Gamma_1))
assert sp.simplify(fractions_two - pole_sum(poles_two)) == 0
assert sp.simplify(per_rabi_two.subs(Omega_squared, 0) - residue_two) == 0  # a_1, the Omega -> 0 limit
assert sp.simplify(pole_sum(poles_two) - closed_two.subs(widths)) == 0
fractions_two
```

## The open Λ

For the open Λ, $n_e = 5$ (three populations and the ground coherence $\rho_{12}$),
$n_o = 4$ ($\rho_{1e}$ and $\rho_{2e}$), and $R_{oe}$ has rank $r = 3$. $H$ splits into a
$1 \times 1$ and a $2 \times 2$ block; the poles and residues follow:

```{code-cell} python
readout_lambda = sp.Matrix([rho_lambda[2, 1]]).jacobian(x_lambda)  # rho_e2, the coherence of the driven transition
reduced_lambda, beta_lambda, tau_lambda = reduced_system(matrix_lambda, source_lambda, readout_lambda, open_lambda)
poles_lambda = poles_of(reduced_lambda, beta_lambda, tau_lambda)
assert reduced_lambda[0, 1:].is_zero_matrix and reduced_lambda[1:, 0].is_zero_matrix  # 1 x 1 and 2 x 2 blocks
reduced_lambda, poles_lambda
```

The source reaches only the first block. Its pole has the two-level form with $\Gamma_1$
replaced by an effective refill rate $\Gamma_\Lambda$, and its residue is the two-level
one weighted by the thermal population ⅝ of level 2:

$$\mu_\Lambda = -\frac{\gamma_\perp}{\Gamma_\Lambda(\gamma_\perp^2 + \Delta^2)}, \qquad
\Gamma_\Lambda = \frac{\Gamma_1(\Gamma_t + R_\mathrm{SE})}{\Gamma/4 + \Gamma_t + \tfrac{13}{16}R_\mathrm{SE}} .$$

The second block, $\rho_{1e}$ coupled to $\rho_{12}$, gives a complex pair
$\mu_\pm = -(\tfrac12)^2/[\Gamma_{12}(\gamma_\perp \pm i\Delta)]$, the $\tfrac12$ of the
Rabi coupling $\Omega/2$ squared, with $\Gamma_{12} = \Gamma_t + \tfrac58R_\mathrm{SE}$ the
decay rate of $\rho_{12}$, and zero residues: the coherence keeps one pole. The direct
solve, unique and even/odd as the parity says, has the same partial fractions, and the
determinant identity of the generic case holds at $r = 3$. Without spin exchange,
$-\gamma_\perp^2/[\mu_\Lambda(\gamma_\perp^2 + \Delta^2)]$ is the saturation Rabi frequency
$\Omega_s^2 = 2\gamma_\perp\Gamma_t\Gamma_1/(\Gamma/2 + 2\Gamma_t)$ of the open-Λ test
([`test_steady.py`](https://github.com/taladjidi/alkalichi/blob/0f4a20fe1b10eeb505d0118b455c71a3e815e159/tests/test_steady.py#L94)):

```{code-cell} python
DECAY_WEIGHT = sp.Rational(1, 4)  # weight of Gamma in Gamma_Lambda, read off the raw pole above
EXCHANGE_WEIGHT = sp.Rational(13, 16)  # weight of R_SE in Gamma_Lambda, read off the raw pole above
RABI_COUPLING = HALF  # H = -(Omega/2) D_pi: each step between rho_1e and rho_12 carries Omega/2

Gamma_Lambda = Gamma_1 * (Gamma_t + R_SE) / (DECAY_WEIGHT * Gamma + Gamma_t + EXCHANGE_WEIGHT * R_SE)
Gamma_12 = Gamma_t + SPIN_EXCHANGE_COHERENCE * R_SE

assert beta_lambda[1:, :].is_zero_matrix  # the source reaches the first block only
real_12 = list(x_lambda).index(sp.re(rho_lambda[0, 1]))
assert matrix_lambda[real_12, real_12] == -Gamma_12  # decay rate of rho'_12
(mu_lambda, residue_lambda), *pair = sorted(poles_lambda, key=lambda pole: pole[1] == 0)
assert sp.simplify(mu_lambda - (-gamma / (Gamma_Lambda * (gamma**2 + Delta**2))).subs(widths)) == 0
assert sp.simplify(residue_lambda - THERMAL_F2 * residue_two) == 0
assert all(residue == 0 for _, residue in pair)
pair_closed = [-(RABI_COUPLING**2) / (Gamma_12 * (gamma + sign * sp.I * Delta)) for sign in (1, -1)]
assert all(any(sp.simplify(mu - closed) == 0 for mu, _ in pair) for closed in pair_closed)

(solution,) = sp.linsolve((matrix_lambda, source_lambda), list(x_lambda))
assert not solution.free_symbols & set(x_lambda)  # unique steady state
steady_lambda = rho_lambda.subs(dict(zip(x_lambda, solution, strict=True))).applyfunc(sp.factor)
s = parity(open_lambda)
assert (steady_lambda.subs(Omega, -Omega) - s * steady_lambda * s).applyfunc(sp.cancel).is_zero_matrix
per_rabi_lambda = sp.factor(steady_lambda[2, 1] / Omega).subs(Omega**2, Omega_squared)
fractions_lambda = sp.apart(per_rabi_lambda, Omega_squared)
assert sp.degree(sp.denom(sp.together(fractions_lambda)), Omega_squared) == 1
assert sp.simplify(fractions_lambda - pole_sum(poles_lambda)) == 0

field_lambda = sp.QQ.frac_field(Delta, gamma, Gamma, Gamma_t, R_SE, Omega_squared)
blocks_lambda = (constant.extract(even, even), coupling.extract(even, odd), constant.extract(odd, odd), coupling.extract(odd, even))
a_e_l, r_eo_l, a_o_l, r_oe_l, reduced_l = (DomainMatrix.from_Matrix(m).convert_to(field_lambda) for m in (*blocks_lambda, reduced_lambda))
omega_squared = field_lambda.convert(Omega_squared)
kernel_resolvent = DomainMatrix.eye(len(even), field_lambda) - a_e_l.inv() * r_eo_l * a_o_l.inv() * r_oe_l * omega_squared
assert kernel_resolvent.det() == (DomainMatrix.eye(reduced_lambda.shape[0], field_lambda) - reduced_l * omega_squared).det()

rabi_saturation = 2 * gamma * Gamma_t * Gamma_1 / (Gamma / 2 + 2 * Gamma_t)  # Omega_s^2 of test_steady.py
assert sp.simplify((-(gamma**2) / (mu_lambda * (gamma**2 + Delta**2)) - rabi_saturation.subs(widths)).subs(R_SE, 0)) == 0
fractions_lambda
```

## Check against alkalichi

alkalichi finds the blocks by 2-colouring the coupling graph of $M$ from the source
([`parity_split`](https://github.com/taladjidi/alkalichi/blob/0f4a20fe1b10eeb505d0118b455c71a3e815e159/alkalichi/native.py#L458-L470))
and $r$ as the numerical rank of $R_{oe}$. Build the two atoms as alkalichi bases, like
the `two_level` and `open_lambda` fixtures of
[`tests/conftest.py`](https://github.com/taladjidi/alkalichi/blob/0f4a20fe1b10eeb505d0118b455c71a3e815e159/tests/conftest.py#L21-L60)
with the ⁸⁷Rb D2 data of {func}`~alkalichi.basis.build_basis`, at the rates of the
reference regime of {doc}`../explanation/poles` (150 °C, $w$ = 2.23 mm, spin exchange
included) and on three Gauss–Hermite Doppler classes. Their blocks and ranks must be
those derived above, and the pole sum must match the direct solve
{func}`~alkalichi.susceptibility.coherence`. The native pole code needs $r \ge 3$
([`MIN_RANK`](https://github.com/taladjidi/alkalichi/blob/0f4a20fe1b10eeb505d0118b455c71a3e815e159/native/cpu/checks.cpp#L5),
[`check_rank`](https://github.com/taladjidi/alkalichi/blob/0f4a20fe1b10eeb505d0118b455c71a3e815e159/native/cpu/checks.cpp#L77);
below it {func}`alkalichi.native.poles` raises `ValueError` and
{func}`~alkalichi.table.build_chi_table` falls back to the direct method), so only the
open Λ also compares the poles and residues of {func}`alkalichi.native.poles`,
and $\chi(I)$, $\chi(0)$ and $\mathrm{d}\chi/\mathrm{d}I$ at $I = 0$ of
{func}`alkalichi.native.pole_susceptibility` with
$(2Nd^2/\varepsilon_0\hbar)\sum_v w_v\sum_j\gamma_{vj}/(1 - \Omega^2\mu_{vj})$ and its
coefficients $\sum_j\gamma_j$ and $\sum_j\gamma_j\mu_j$. Errors are relative per pole,
class and intensity; a zero residue is measured against the largest residue of its class.

```{code-cell} python
from dataclasses import replace

import numpy as np

from alkalichi import native
from alkalichi.basis import Level, build_basis
from alkalichi.constants import HBAR, ISOTOPES, SPEED_OF_LIGHT, VACUUM_PERMITTIVITY
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import coherence, collision_rates, core_detuning
from alkalichi.table import production_basis

ZERO_CELSIUS = 273.15  # K
TEMPERATURE = ZERO_CELSIUS + 150.0  # K; reference regime of explanation/poles
WAIST = 2.23e-3  # m, 1/e^2 radius; reference regime of explanation/poles
DETUNINGS = 2 * np.pi * np.array([-2e9, 0.0, 3e7])  # rad/s; far wing, resonance, inside the line
INTENSITIES = np.logspace(-2, 8, 6)  # W/m^2; weak field to deep saturation
DOPPLER_NODES = 3  # Gauss-Hermite classes; the comparison is class by class
TOY_SIZES = {"two-level": (2, 2, 1), "open Lambda": (5, 4, 3)}  # (n_e, n_o, r) derived above
TOY_TOLERANCE = 1e-14  # relative; measured 6.4e-16

line = ISOTOPES["Rb87"].lines["D2"]
nodes, weights = np.polynomial.hermite.hermgauss(DOPPLER_NODES)
weights = weights / np.sqrt(np.pi)  # Maxwell weight exp(-x^2)/sqrt(pi) of x = v/u
rabi = line.reduced_dipole * np.sqrt(2 * INTENSITIES / (SPEED_OF_LIGHT * VACUUM_PERMITTIVITY)) / HBAR


def alkalichi_basis(atom):
    """The Rb87 D2 hyperfine Basis with the levels, dipole, jumps and thermal state of an Atom (excited level last)."""
    n_levels = len(atom.names)
    return replace(
        build_basis("Rb87", ("D2",), "hyperfine"),
        labels=tuple(Level("ground" if g else "D2", f, None) for g, f in zip(atom.ground, atom.f, strict=True)),
        ground=np.arange(n_levels - 1),
        excited={"D2": np.array([n_levels - 1])},
        energy=np.zeros(n_levels),
        pi_dipole={"D2": np.array(atom.dipole, dtype=float)},
        decay={"D2": tuple(np.array(jump, dtype=float) for jump in atom.jumps)},
        rho_thermal=np.array(atom.thermal, dtype=float),
    )


def relative(got, expected):
    """Largest |got - expected| / |expected|; a zero expected entry is scaled by the largest |expected| of its row."""
    scale = np.abs(expected)
    scale = np.where(scale > 0, scale, scale.max(axis=-1, keepdims=True))
    return float(np.max(np.abs(np.asarray(got) - expected) / scale))


def sympy_poles(poles, theta, rates):
    """Sympy poles mu and residues gamma [class, pole] at the detunings of theta."""
    numeric = sp.lambdify((Delta, gamma, Gamma, Gamma_t, R_SE), [list(pole) for pole in poles])
    width = line.decay_rate / 2 + rates.self_broadening / 2 + rates.transit
    values = [numeric(d, width, line.decay_rate, rates.transit, rates.ground_relaxation) for d in theta[:, 1]]
    table = np.array(values, dtype=complex)
    return table[..., 0], table[..., 1]


def pole_sums(mu, residue):
    """sum_j gamma_j / (1 - Omega^2 mu_j) [class, intensity] at the Rabi frequencies of INTENSITIES."""
    return np.sum(residue[:, None, :] / (1 - rabi[None, :, None] ** 2 * mu[:, None, :]), axis=2)


def direct_solves(sup, theta, rates):
    """Coherence per Rabi frequency [class, intensity] of the direct solve."""
    return [[complex(coherence(r, sup=sup, line="D2", detuning=d, rates=rates)) / r for r in rabi] for d in theta[:, 1]]


errors = []
toys = {"two-level": (two_level, reduced_two, poles_two), "open Lambda": (open_lambda, reduced_lambda, poles_lambda)}
for name, (atom, reduced, poles) in toys.items():
    basis = alkalichi_basis(atom)
    sup = build_superoperators(basis)
    arrays = native.system_arrays(sup, "D2", basis)
    even_page, odd_page = parity_indices(atom)
    assert (arrays["even"].tolist(), arrays["odd"].tolist()) == (even_page, odd_page)
    library_sizes = (arrays["even"].size, arrays["odd"].size, arrays["p_o"].shape[1])
    assert (len(even_page), len(odd_page), reduced.shape[0]) == library_sizes == TOY_SIZES[name]
    rates = collision_rates(basis, "D2", TEMPERATURE, WAIST)
    prefactor = 2 * rates.density * line.reduced_dipole**2 / (VACUUM_PERMITTIVITY * HBAR)
    for delta in DETUNINGS:
        theta = np.asarray(native.velocity_theta(delta, rates, nodes))
        mu, residue = sympy_poles(poles, theta, rates)
        sums = pole_sums(mu, residue)
        errors.append(relative(direct_solves(sup, theta, rates), sums))
        if atom is two_level:  # r = 1 < MIN_RANK: no native poles
            continue
        table = native.poles(native.plan(sup, "D2", basis), theta)
        assert np.all(table["status"] == 0) and table["mu"].shape[1] == reduced.shape[0]  # r poles per class
        nearest = np.argmin(np.abs(table["mu"][:, :, None] - mu[:, None, :]), axis=2)  # sympy pole of each native one
        covered = np.argmin(np.abs(mu[:, :, None] - table["mu"][:, None, :]), axis=2)  # and back
        chi, chi_zero, chi_slope = native.pole_susceptibility(
            INTENSITIES, basis=basis, sup=sup, line="D2", delta=delta, rates=rates, mesh=(nodes, weights)
        )
        rabi_squared_per_intensity = rabi[0] ** 2 / INTENSITIES[0]  # Omega^2 is linear in I
        errors += [
            relative(table["mu"], np.take_along_axis(mu, nearest, axis=1)),
            relative(np.take_along_axis(table["mu"], covered, axis=1), mu),
            relative(table["gamma"], np.take_along_axis(residue, nearest, axis=1)),
            relative(chi, prefactor * weights @ sums),
            relative(chi_zero, prefactor * weights @ residue.sum(axis=1)),
            relative(chi_slope, prefactor * rabi_squared_per_intensity * weights @ (residue * mu).sum(axis=1)),
        ]
print(f"largest relative error {max(errors):.1e}")
assert max(errors) < TOY_TOLERANCE
```

On the full bases of the D2 line $r$ is far above 3 but stays below $n_o$: the hyperfine
basis (6 levels) has $n = 36$ real coordinates, $n_e = 20$, $n_o = 16$, $r = 14$; the
production Zeeman basis has $n = 106$, folded to $n_e + n_o = 53$ by the reflection
$m \to -m$, with $n_e = 29$, $n_o = 24$, $r = 17$. Each velocity class costs one
$r \times r$ eigenproblem, against one $(n_e + n_o)$-dimensional solve per intensity for
the direct method. The hyperfine pole sums match the direct solve at −2 GHz:

```{code-cell} python
FULL_SIZES = {"hyperfine": (36, 36, 20, 16, 14), "production": (106, 53, 29, 24, 17)}  # (n, n_e + n_o, n_e, n_o, r) above
REFERENCE_DETUNING = -2.0e9  # Hz from the line centre; reference regime of explanation/poles
HYPERFINE_TOLERANCE = 1e-11  # relative; measured 7.5e-13 (largest at 1e8 W/m^2)

full_bases = {"hyperfine": build_basis("Rb87", ("D2",), "hyperfine"), "production": production_basis()}
for name, basis in full_bases.items():
    sup = build_superoperators(basis)
    arrays = native.system_arrays(sup, "D2", basis)
    n_even, n_odd = arrays["even"].size, arrays["odd"].size
    assert (sup.constant.shape[0], n_even + n_odd, n_even, n_odd, arrays["p_o"].shape[1]) == FULL_SIZES[name]

hyperfine = full_bases["hyperfine"]
sup = build_superoperators(hyperfine)
rates = collision_rates(hyperfine, "D2", TEMPERATURE, WAIST)
theta = np.asarray(native.velocity_theta(core_detuning(hyperfine, REFERENCE_DETUNING), rates, nodes))
table = native.poles(native.plan(sup, "D2", hyperfine), theta)
assert np.all(table["status"] == 0)
hyperfine_error = relative(pole_sums(table["mu"], table["gamma"]), direct_solves(sup, theta, rates))
print(f"hyperfine: largest relative error {hyperfine_error:.1e}")
assert hyperfine_error < HYPERFINE_TOLERANCE
```
