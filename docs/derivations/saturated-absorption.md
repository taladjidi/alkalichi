---
file_format: mystnb
kernelspec:
  name: python3
---

# Saturated absorption to first order in the pump

This page derives with [sympy](https://docs.sympy.org) the first-order limit of the probe
absorption of {doc}`../explanation/saturated-absorption` from the master equation of
{doc}`../explanation/obe`: in one velocity class the pump changes the populations to first
order in its intensity and the probe reads them; over the velocities this gives the Lamb
dips and the crossovers. The last section checks the results against alkalichi.

## One velocity class: the pump

Two transitions that share their ground level $g$ make a V atom $(g, e_1, e_2)$, with
$\pi$ dipole elements $(D_\pi)_{ge_k} = \sqrt{S_k}$, $S_k$ the relative strength factor,
and each $e_k$ decaying to $g$ at $\Gamma$ through its own jump operator
$|g\rangle\langle e_k|$ (the explanation page leaves out the decay to the other ground
level). In the atom frame the pump has the Rabi frequency $\Omega$ of a unit-strength
transition and the detunings $\Delta_1$, $\Delta_2$ from the two transitions. Expand the
steady state in powers of $\Omega$ from $\rho^{(0)} = |g\rangle\langle g|$ and solve order
by order, with $\operatorname{Tr}\rho^{(n)} = 0$ in place of one equation as in
{doc}`two-level`.

```{code-cell} python
import sympy as sp

LEVELS = 3  # g, e_1, e_2
GROUND = 0  # index of g

Delta_1, Delta_2, Omega = sp.symbols("Delta_1 Delta_2 Omega", real=True)
Gamma, S_1, S_2 = sp.symbols("Gamma S_1 S_2", positive=True)
Gamma_self = sp.Symbol(r"\Gamma_\mathrm{self}", nonnegative=True)
Gamma_t = sp.Symbol("Gamma_t", nonnegative=True)
order = sp.Symbol("epsilon", positive=True)  # one power per Rabi frequency


def projector(row, column):
    """The operator |row><column| on the levels (g, e_1, e_2)."""
    return sp.Matrix(LEVELS, LEVELS, lambda a, b: int(a == row and b == column))


def unknown_matrix(name):
    """Matrix of independent unknowns name_ab; the equations are linear in rho, so no conjugates."""
    return sp.Matrix(LEVELS, LEVELS, lambda a, b: sp.Symbol(f"{name}_{a}{b}"))


def master_equation(rho, hamiltonian):
    """d rho / dt of the V atom: light, decay of each e_k to g, self-broadening, transit."""
    jumps = (projector(GROUND, 1), projector(GROUND, 2))
    decay = sum((Gamma * (j * rho * j.H - (j.H * j * rho + rho * j.H * j) / 2) for j in jumps), sp.zeros(LEVELS))
    optical = sum((rho[k, GROUND] * projector(k, GROUND) + rho[GROUND, k] * projector(GROUND, k) for k in (1, 2)), sp.zeros(LEVELS))
    thermal = projector(GROUND, GROUND)
    return (-sp.I * (hamiltonian * rho - rho * hamiltonian) + decay - Gamma_self / 2 * optical - Gamma_t * (rho - thermal)).applyfunc(sp.expand)


def solve_order(rho_dot, unknown, power):
    """Solve the order epsilon**power of rho_dot = 0 for unknown, with Tr = 0 in place of the gg equation."""
    equations = list(rho_dot.applyfunc(lambda term: term.coeff(order, power)))
    equations[0] = unknown.trace()
    return sp.solve(equations, list(unknown), dict=True)[0]


couplings = sum((sp.sqrt(S) * (projector(k, GROUND) + projector(GROUND, k)) for k, S in ((1, S_1), (2, S_2))), sp.zeros(LEVELS))
pump = -Delta_1 * projector(1, 1) - Delta_2 * projector(2, 2) - order * Omega / 2 * couplings
rho_first, rho_second = unknown_matrix("a"), unknown_matrix("b")
rho_dot = master_equation(projector(GROUND, GROUND) + order * rho_first + order**2 * rho_second, pump)
first_order = solve_order(rho_dot, rho_first, 1)
second_order = solve_order(rho_dot.subs(first_order), rho_second, 2)
excited = [rho_second[k, k].subs(second_order) for k in (1, 2)]
sp.Eq(sp.Symbol(r"\rho^{(2)}_{11}"), sp.factor(excited[0]))
```

With $\gamma_\perp$ and $\Gamma_1$ of {doc}`two-level`,

$$
\rho^{(2)}_{kk} = s\,S_k\,L(\Delta_k), \qquad
s = \frac{\Omega^2}{2\gamma_\perp\Gamma_1}, \qquad
L(\Delta) = \frac{\gamma_\perp^2}{\gamma_\perp^2 + \Delta^2},
$$

and $\rho^{(2)}_{gg} = -\rho^{(2)}_{11} - \rho^{(2)}_{22}$. Each population depends only
on its own detuning (the transitions pump independently), and with $S_1 = 1$, $S_2 = 0$
this is the $\Omega^2$ term of the two-level $\rho_{ee}$.

```{code-cell} python
gamma = sp.Symbol(r"\gamma_\perp", positive=True)
Gamma_1, s = sp.symbols("Gamma_1 s", positive=True)
widths = {gamma: Gamma / 2 + Gamma_self / 2 + Gamma_t, Gamma_1: Gamma + Gamma_t}
saturation = Omega**2 / (2 * gamma * Gamma_1)


def lorentzian(detuning, half_width):
    """Unit-height Lorentzian of the given half width."""
    return half_width**2 / (half_width**2 + detuning**2)


excited_closed = [s * S * lorentzian(d, gamma) for S, d in ((S_1, Delta_1), (S_2, Delta_2))]
two_level_excited = Omega**2 * gamma / (2 * Gamma_1 * (gamma**2 + Delta_1**2) + 2 * Omega**2 * gamma)  # two-level page

for solved, closed in zip(excited, excited_closed, strict=True):
    assert sp.simplify(solved - closed.subs(s, saturation).subs(widths)) == 0
assert Delta_2 not in excited[0].free_symbols and Delta_1 not in excited[1].free_symbols
two_level_second = sp.series(two_level_excited, Omega, 0, 3).removeO()
assert sp.simplify(excited[0].subs({S_1: 1, S_2: 0}) - two_level_second.subs(widths)) == 0
```

## One velocity class: the probe

The weak probe, of Rabi frequency $\Omega_\mathrm{p}$ for a unit-strength transition and
detuning $\Delta_\mathrm{p}$ from transition 1, reads the populations left by the pump.
This is the rate-equation picture of the explanation page: the probe sees $\rho_{gg}$,
$\rho_{11}$, $\rho_{22}$ and nothing else of the pumped state, which leaves out the excited
coherence $\rho_{21}$ and the pump–probe terms at the beat frequency of the two beams. To
first order in $\Omega_\mathrm{p}$, the probe coherence obeys

```{code-cell} python
Delta_p, Omega_p = sp.symbols(r"\Delta_\mathrm{p} \Omega_\mathrm{p}", real=True)
rho_gg, rho_11, rho_22 = sp.symbols("rho_gg rho_11 rho_22", real=True)
probe_coherence, probe_conjugate = sp.symbols(r"\rho_{1g} \rho_{g1}")

probe = -Delta_p * projector(1, 1) - Omega_p / 2 * sp.sqrt(S_1) * (projector(1, GROUND) + projector(GROUND, 1))
held = sp.diag(rho_gg, rho_11, rho_22) + probe_coherence * projector(1, GROUND) + probe_conjugate * projector(GROUND, 1)
probe_steady = sp.solve(master_equation(held, probe)[1, GROUND], probe_coherence)[0]
sp.Eq(probe_coherence, sp.factor(probe_steady))
```

that is

$$
\rho_{1g} = \frac{\sqrt{S_1}\,\Omega_\mathrm{p}}{2}\,(\rho_{gg} - \rho_{11})\,
\frac{i\gamma_\perp - \Delta_\mathrm{p}}{\gamma_\perp^2 + \Delta_\mathrm{p}^2},
\qquad
\frac{\operatorname{Im}\sqrt{S_1}\,\rho_{1g}}{\Omega_\mathrm{p}}
= \frac{S_1}{2\gamma_\perp}\,(\rho_{gg} - \rho_{11})\,L(\Delta_\mathrm{p}),
$$

with $\sqrt{S_1}\,\rho_{1g}$ the dipole readout of
{func}`alkalichi.susceptibility.coherence`, whose imaginary part is the absorption. With
the populations of the pump, for the probe on transition $i$,

$$
\rho_{gg} - \rho_{ii} = 1 - s\sum_j c_{ij} L(\Delta_j), \qquad c_{ij} = S_j\,(n_g + n_e),
$$

with $n_g = 1$ (shared $g$) and $n_e = 1$ for $j = i$ only: the $c_{ij}$ of the
explanation page. The pump lowers the difference, so the probe absorbs less. The pump
saturation is $s = \Omega^2/2\gamma_\perp\Gamma_1$ for a unit-strength
transition, $I/2I_\mathrm{sat}$ with the resonant $I_\mathrm{sat}$ of {doc}`two-level`.

```{code-cell} python
dipole, epsilon_0, hbar, c, intensity = sp.symbols("d varepsilon_0 hbar c I", positive=True)
N_GROUND = 1  # n_g: the two transitions share g


def pumped_difference(level):
    """rho_gg - rho_ii = 1 - s sum_j c_ij L(Delta_j) for the probe on transition i = level."""
    pumps = ((1, S_1, Delta_1), (2, S_2, Delta_2))
    return 1 - s * sum(S * (N_GROUND + (j == level)) * lorentzian(d, gamma) for j, S, d in pumps)


probe_closed = sp.sqrt(S_1) * Omega_p / 2 * (rho_gg - rho_11) * (sp.I * gamma - Delta_p) / (gamma**2 + Delta_p**2)
absorption_closed = S_1 / (2 * gamma) * (rho_gg - rho_11) * lorentzian(Delta_p, gamma)
pumped = {rho_gg: 1 - sum(excited), rho_11: excited[0], rho_22: excited[1]}
saturation_intensity = c * epsilon_0 * hbar**2 * Gamma_1 * gamma / (2 * dipole**2)  # I_sat(0), two-level page
rabi_squared = 2 * dipole**2 * intensity / (c * epsilon_0 * hbar**2)

assert sp.simplify(probe_steady - probe_closed.subs(widths)) == 0
assert sp.simplify(sp.im(sp.sqrt(S_1) * probe_steady) / Omega_p - absorption_closed.subs(widths)) == 0
for level, population in ((1, rho_11), (2, rho_22)):
    assert sp.simplify((rho_gg - population).subs(pumped) - pumped_difference(level).subs(s, saturation).subs(widths)) == 0
    assert sp.simplify(1 - pumped_difference(level)).is_positive
assert sp.simplify(saturation.subs(Omega**2, rabi_squared) - intensity / (2 * saturation_intensity)) == 0
```

In the lab frame an atom at velocity $v$ sees the probe at $\nu - v/\lambda$ and the pump
at $\nu + v/\lambda$: the class detunings in Hz are $\nu - \nu_i - v/\lambda$ (probe on
$i$) and $\nu - \nu_j + v/\lambda$ (pump on $j$), and $L$ has the half width
$\gamma_\perp/2\pi$, the $\nu_h = \Gamma/4\pi$ of the explanation page without collisions
and transit. Weighted by the ground fractions $p_i$ and averaged over $v$, this is its
$A(\nu)$ to first order in $s$.

## Integral over the velocities

On $f = v/\lambda$ the velocity distribution is
$g(f) = e^{-(f\lambda/u)^2}\lambda/(\sqrt{\pi}\,u)$. In the Doppler limit
$\nu_h \ll u/\lambda$, $g$ is constant across the Lorentzians and comes out of the
integrals; what is left falls faster than $1/f$, so each integral is $2\pi i$ times its
residues in the upper half plane:

```{code-cell} python
nu, nu_i, nu_j = sp.symbols("nu nu_i nu_j", real=True)
nu_h, u_over_lambda = sp.symbols(r"nu_h u/\lambda", positive=True)
shift = sp.Symbol(r"v/\lambda", real=True)

probe_line, pump_line = lorentzian(nu - nu_i - shift, nu_h), lorentzian(nu - nu_j + shift, nu_h)
probe_pole, pump_pole = nu - nu_i + sp.I * nu_h, nu_j - nu + sp.I * nu_h  # upper half plane
background = 2 * sp.pi * sp.I * sp.residue(probe_line, shift, probe_pole)
overlap = 2 * sp.pi * sp.I * sum(sp.residue(probe_line * pump_line, shift, pole) for pole in (probe_pole, pump_pole))

assert sp.simplify(sp.denom(sp.together(probe_line)).subs(shift, probe_pole)) == 0
assert sp.simplify(sp.denom(sp.together(pump_line)).subs(shift, pump_pole)) == 0
assert sp.limit(shift * probe_line, shift, sp.oo) == 0
sp.Eq(sp.Symbol(r"\int L_\mathrm{probe} L_\mathrm{pump}\,\mathrm{d}f"), sp.factor(overlap))
```

$$
\int L(\nu - \nu_i - f)\,\mathrm{d}f = \pi\nu_h, \qquad
\int L(\nu - \nu_i - f)\,L(\nu - \nu_j + f)\,\mathrm{d}f
= \frac{\pi\nu_h}{2}\,L\!\left(\nu - \tfrac{\nu_i + \nu_j}{2}\right),
$$

and at $\nu = (\nu_i + \nu_j)/2$ the product peaks at $f = (\nu_j - \nu_i)/2$, where $g$ is
taken. Per probe transition,

$$
A_i(\nu) = p_i S_i\,\pi\nu_h\Big[g(\nu - \nu_i)
- \frac{s}{2}\sum_j c_{ij}\,g\!\left(\tfrac{\nu_j - \nu_i}{2}\right)
L\!\left(\nu - \tfrac{\nu_i + \nu_j}{2}\right)\Big]:
$$

the Doppler background minus Lorentzians of half width $\nu_h$ in the laser frequency, at
$\nu_i$ ($j = i$, the Lamb dip) and halfway between two transitions that share $g$
($j \ne i$, the crossover). The Lamb dip removes the fraction $sc_{ii}/2 = sS_i$ of the
absorption at $\nu_i$, half the hole $2sS_i$ the pump burns in the class $v = 0$. At the
crossover the pairs $(i, j)$ and $(j, i)$ add up to

$$
H_\mathrm{co} = s\,p\,\pi\nu_h\,S_iS_j\,g\!\left(\tfrac{\nu_j - \nu_i}{2}\right)
= \sqrt{H_iH_j}\,e^{-[(\nu_j - \nu_i)\lambda/2u]^2},
\qquad H_i = s\,p\,\pi\nu_h\,S_i^2\,g(0),
$$

with $H_i$ the depth of the Lamb dip $i$. $H_\mathrm{co}$ is positive like the dips: a
crossover of two transitions that share $g$ is a transmission peak as wide as the Lamb
dips, and $H_\mathrm{co}/H_i = (S_j/S_i)\,e^{-[(\nu_j - \nu_i)\lambda/2u]^2}$.

```{code-cell} python
p, S_i, S_j = sp.symbols("p S_i S_j", positive=True)


def velocity_weight(f):
    """Maxwell-Boltzmann distribution of the Doppler shift f = v / lambda, per Hz."""
    return sp.exp(-((f / u_over_lambda) ** 2)) / (sp.sqrt(sp.pi) * u_over_lambda)


def hole(probe_strength, pump_strength, coupling, probe_centre, pump_centre):
    """Doppler-limit absorption change per unit s of the pair (probe i, pump j); coupling = n_g + n_e."""
    weight = p * probe_strength * pump_strength * coupling * velocity_weight((pump_centre - probe_centre) / 2)
    return weight * sp.pi * nu_h / 2 * lorentzian(nu - (probe_centre + pump_centre) / 2, nu_h)


midpoint = (nu_i + nu_j) / 2
dip_i = s * hole(S_i, S_i, 2, nu_i, nu_i).subs(nu, nu_i)
dip_j = s * hole(S_j, S_j, 2, nu_j, nu_j).subs(nu, nu_j)
crossover = s * (hole(S_i, S_j, N_GROUND, nu_i, nu_j) + hole(S_j, S_i, N_GROUND, nu_j, nu_i)).subs(nu, midpoint)
gaussian_ratio = sp.exp(-(((nu_j - nu_i) / (2 * u_over_lambda)) ** 2))

assert sp.simplify(background - sp.pi * nu_h) == 0
assert sp.simplify(overlap - sp.pi * nu_h / 2 * lorentzian(nu - midpoint, nu_h)) == 0
assert sp.simplify(sp.diff(probe_line * pump_line, shift).subs({nu: midpoint, shift: (nu_j - nu_i) / 2})) == 0
assert set(sp.solve(lorentzian(nu - nu_i, nu_h) - sp.Rational(1, 2), nu)) == {nu_i - nu_h, nu_i + nu_h}
assert sp.simplify(dip_i / (p * S_i * sp.pi * nu_h * velocity_weight(0)) - s * S_i) == 0
assert sp.simplify(1 - pumped_difference(1).subs({Delta_1: 0, S_2: 0}) - 2 * s * S_1) == 0
assert sp.simplify(crossover - s * p * sp.pi * nu_h * S_i * S_j * velocity_weight((nu_j - nu_i) / 2)) == 0
assert sp.simplify(crossover**2 - dip_i * dip_j * gaussian_ratio**2) == 0
assert sp.simplify(crossover / dip_i - S_j / S_i * gaussian_ratio) == 0
assert crossover.is_positive
```

## Check against alkalichi

For one velocity class, build the V atom of ⁸⁷Rb F = 2 → F′ = 3 ($e_1$), F′ = 2 ($e_2$)
with the strengths of {func}`~alkalichi.basis.reduced_f_ratio` and the rates of the
reference regime (150 °C, $w$ = 2.23 mm; {doc}`../explanation/physical-system`), pump it
at the Rabi frequency of {func}`~alkalichi.susceptibility.rabi_frequency` with
$s \ll 1$, where the first order holds, and compare the hole $1 - (\rho_{gg} - \rho_{kk})$
of {func}`alkalichi.steady.steady_state` with `1 - pumped_difference(k)`; they differ at
the next order in $s$. Without the pump, the probe readout of
{func}`~alkalichi.susceptibility.coherence_slope` is $\sum_k\sqrt{S_k}\,\rho_{kg}/\Omega_\mathrm{p}$.

```{code-cell} python
import numpy as np

from alkalichi.basis import Basis, Level, reduced_f_ratio
from alkalichi.constants import GROUND_J, HBAR, ISOTOPES, MHZ, SPEED_OF_LIGHT, VACUUM_PERMITTIVITY
from alkalichi.liouvillian import build_superoperators
from alkalichi.steady import assemble_liouvillian, steady_state
from alkalichi.susceptibility import coherence_slope, collision_rates, rabi_frequency

ZERO_CELSIUS = 273.15  # K
TEMPERATURE = ZERO_CELSIUS + 150.0  # K; reference regime of the explanation pages
WAIST = 2.23e-3  # m, 1/e^2 radius; reference regime of the explanation pages
GROUND_F, EXCITED_F = 2, (3, 2)  # 87Rb D2: F = 2 -> F' = 3 (e_1) and F' = 2 (e_2)
PUMP_INTENSITY = 1e-2  # W/m^2; s = 2.2e-4 at these rates, first order in the pump
DETUNINGS = 2 * np.pi * np.array([-4e8, -2.67e8, -1.33e8, -2e7, 0.0, 2e7, 4e8])  # rad/s from F' = 3: wings, both lines, crossover
HOLE_TOLERANCE = 2.0  # relative difference in units of s; measured 1.4 s
READOUT_TOLERANCE = 1e-12  # relative; measured 9.1e-15

rb87 = ISOTOPES["Rb87"]
line = rb87.lines["D2"]
strengths = [reduced_f_ratio(GROUND_F, f, GROUND_J, line.excited_j, rb87.nuclear_spin) ** 2 for f in EXCITED_F]
v_atom = Basis(
    isotope="Rb87", resolution="hyperfine", lines=("D2",),
    labels=(Level("ground", GROUND_F, None), *(Level("D2", f, None) for f in EXCITED_F)),
    ground=np.array([GROUND]), excited={"D2": np.array([1, 2])},
    energy=MHZ * np.array([0.0, 0.0, line.excited_shift[EXCITED_F[1]] - line.excited_shift[EXCITED_F[0]]]),
    pi_dipole={"D2": np.array(couplings.subs({S_1: strengths[0], S_2: strengths[1]}), dtype=float)},
    decay={"D2": tuple(np.array(projector(GROUND, k), dtype=float) for k in (1, 2))},
    rho_thermal=np.array([1.0, 0.0, 0.0]), decay_rate={"D2": line.decay_rate}, reduced_dipole={"D2": line.reduced_dipole},
    wavelength={"D2": SPEED_OF_LIGHT / line.frequency}, mass=rb87.mass,
)
sup = build_superoperators(v_atom)
rates = collision_rates(v_atom, "D2", TEMPERATURE, WAIST)._replace(ground_relaxation=0.0)

values = {Gamma: line.decay_rate, Gamma_self: float(rates.self_broadening), Gamma_t: float(rates.transit)}
constants = {dipole: line.reduced_dipole, epsilon_0: VACUUM_PERMITTIVITY, hbar: HBAR, c: SPEED_OF_LIGHT, intensity: PUMP_INTENSITY}
pump_saturation = float(saturation.subs(Omega**2, rabi_squared).subs(constants).subs(widths).subs(values))
class_values = {Delta_2: Delta_1 - v_atom.energy[2], S_1: strengths[0], S_2: strengths[1], s: pump_saturation}  # Delta_k = Delta - energy of e_k
hole_closed = [sp.lambdify(Delta_1, (1 - pumped_difference(k)).subs(class_values).subs(widths).subs(values)) for k in (1, 2)]
readout = sum(sp.sqrt(S) * probe_closed.subs({S_1: S, Delta_p: Delta_1 - energy}) for S, energy in zip(strengths, v_atom.energy[1:], strict=True))
readout_closed = sp.lambdify(Delta_1, readout.subs({Omega_p: 1, rho_gg: 1, rho_11: 0}).subs(widths).subs(values))

pump_rabi = float(rabi_frequency(PUMP_INTENSITY, line.reduced_dipole))
hole_error, readout_error = 0.0, 0.0
for delta in DETUNINGS:
    liouvillian = assemble_liouvillian(sup, "D2", delta, pump_rabi, rates.self_broadening, rates.transit, 0.0)
    populations = np.asarray(steady_state(liouvillian, rates.transit * sup.thermal, sup.trace_row))[:LEVELS]
    for k in (1, 2):
        hole_error = max(hole_error, abs((1 - populations[GROUND] + populations[k]) / hole_closed[k - 1](delta) - 1))
    readout_error = max(readout_error, abs(complex(coherence_slope(sup, "D2", delta, rates)) / readout_closed(delta) - 1))
print(f"s = {pump_saturation:.1e}; largest relative difference: hole {hole_error / pump_saturation:.1f} s, readout {readout_error:.1e}")
assert hole_error < HOLE_TOLERANCE * pump_saturation
assert readout_error < READOUT_TOLERANCE
```

Over the velocities, evaluate the first-order integrals of the explanation page with the
quadrature of its first-order check ({func}`~alkalichi.doppler.doppler_mesh` on 4001 nodes,
{func}`~alkalichi.rates.most_probable_speed`,
{func}`~alkalichi.constants.transition_frequency`) for the same two transitions at its
25 °C, within $2\nu_h$ of the Lamb dips and the crossover: they differ from the
Doppler-limit closed forms by a fraction of order $\nu_h\lambda/u$, the small parameter of
the Doppler limit. The same closed forms give the first-order limit of the ⁸⁵Rb F = 3
ratio quoted on that page: the co 3′,4′ crossover is 2.2 times as deep as the F′ = 3 Lamb
dip, against about twice at the $s = 0.5$ of its figure.

```{code-cell} python
from alkalichi.constants import transition_frequency
from alkalichi.doppler import doppler_mesh
from alkalichi.rates import most_probable_speed

CELL_TEMPERATURE = ZERO_CELSIUS + 25.0  # K; SAS_TEMPERATURE of the explanation page
MESH_POINTS = 4001  # Doppler nodes; SAS_MESH_POINTS of the explanation page
OFFSETS = np.linspace(-2.0, 2.0, 9)  # in units of nu_h around each feature
DOPPLER_TOLERANCE = 1.5  # relative difference in units of nu_h lambda / u; measured 0.38 (holes), 0.98 (background)
QUOTED_RATIO = "2.2"  # first-order co 3',4' / F' = 3 depth in 85Rb F = 3, as quoted above; 2.01 at s = 0.5 on the explanation page


def doppler_shift(isotope):
    """Most probable Doppler shift u / lambda on D2 at CELL_TEMPERATURE, Hz."""
    return float(most_probable_speed(CELL_TEMPERATURE, isotope.mass)) * isotope.lines["D2"].frequency / SPEED_OF_LIGHT


centres = [transition_frequency(rb87, "D2", GROUND_F, f) for f in EXCITED_F]  # Hz
half_width = line.decay_rate / (4 * np.pi)  # Hz; nu_h = Gamma / 4 pi
small = half_width / doppler_shift(rb87)
nodes, weights = doppler_mesh(MESH_POINTS)
shifts = nodes * doppler_shift(rb87)
line_number = sp.lambdify((nu, nu_i), lorentzian(nu - nu_i, half_width))
doppler_values = {nu_h: half_width, u_over_lambda: doppler_shift(rb87), p: 1, s: 1}
pairs = [(i, j, N_GROUND + (i == j)) for i in range(2) for j in range(2)]
hole_closed_sum = sp.lambdify(nu, sum(hole(strengths[i], strengths[j], n, centres[i], centres[j]) for i, j, n in pairs).subs(doppler_values))
background_closed = sp.lambdify(nu, sum(S * sp.pi * nu_h * velocity_weight(nu - centre) for S, centre in zip(strengths, centres, strict=True)).subs(doppler_values))

frequencies = np.concatenate([feature + half_width * OFFSETS for feature in (*centres, sum(centres) / 2)])
column = frequencies[:, None]
hole_quadrature = sum(strengths[i] * strengths[j] * n * (line_number(column - shifts, centres[i]) * line_number(column + shifts, centres[j])) @ weights for i, j, n in pairs)
background_quadrature = sum(S * line_number(column - shifts, centre) @ weights for S, centre in zip(strengths, centres, strict=True))
hole_doppler_error = np.max(np.abs(hole_quadrature / hole_closed_sum(frequencies) - 1))
background_error = np.max(np.abs(background_quadrature / background_closed(frequencies) - 1))

rb85 = ISOTOPES["Rb85"]
strength_85 = [reduced_f_ratio(3, f, GROUND_J, line.excited_j, rb85.nuclear_spin) ** 2 for f in (3, 4)]
centres_85 = [transition_frequency(rb85, "D2", 3, f) for f in (3, 4)]
ratio_85 = float((crossover / dip_i).subs({S_i: strength_85[0], S_j: strength_85[1], nu_i: centres_85[0], nu_j: centres_85[1], u_over_lambda: doppler_shift(rb85)}))
print(f"nu_h lambda / u = {small:.1e}; largest relative difference, in its units: holes {hole_doppler_error / small:.2f}, background {background_error / small:.2f}")
print(f"85Rb F = 3: co 3',4' / F' = 3 = {ratio_85:.2f}")
assert hole_doppler_error < DOPPLER_TOLERANCE * small
assert background_error < DOPPLER_TOLERANCE * small
assert f"{ratio_85:.1f}" == QUOTED_RATIO
```
