---
file_format: mystnb
kernelspec:
  name: python3
---

# The two-level atom

This page derives with [sympy](https://docs.sympy.org) the steady state of a two-level
atom under the master equation of {doc}`../explanation/obe`, then its susceptibility, saturation
intensity and Kerr coefficient. Every closed form is asserted symbolically against the
solved equations, and the last section checks $\chi(I)$ and its slope at $I = 0$
against the alkalichi solver. The
two-level atom is the smallest case of the model: one ground level $g$, one excited level
$e$, a $\pi$ dipole element $(D_\pi)_{ge} = 1$, and no spin exchange (which needs two
ground levels).

## The master equation

With the levels ordered $(g, e)$, the terms of {doc}`../explanation/obe` are the light
$H/\hbar = -\Delta P_e - \tfrac{\Omega}{2}D_\pi$, spontaneous emission at $\Gamma$
through the single jump operator $L = |g\rangle\langle e|$, self-broadening
$\Gamma_\mathrm{self}$ on the optical coherences, and transit $\Gamma_t$ towards the
thermal state $\rho_\mathrm{th} = |g\rangle\langle g|$. The unknowns are the populations
$\rho_{gg}$, $\rho_{ee}$ and the real and imaginary parts of the coherence
$\rho_{eg} = \rho'_{eg} + i\rho''_{eg}$.

```{code-cell} python
import sympy as sp

Delta, Omega = sp.symbols("Delta Omega", real=True)
Gamma = sp.symbols("Gamma", positive=True)
Gamma_self = sp.Symbol(r"\Gamma_\mathrm{self}", nonnegative=True)
Gamma_t = sp.Symbol("Gamma_t", nonnegative=True)
rho_gg, rho_ee = sp.symbols("rho_gg rho_ee", real=True)
coherence_real, coherence_imag = sp.symbols(r"\rho'_{eg} \rho''_{eg}", real=True)
coherence_symbol = sp.Symbol("rho_eg")

rho_eg = coherence_real + sp.I * coherence_imag
rho = sp.Matrix([[rho_gg, sp.conjugate(rho_eg)], [rho_eg, rho_ee]])
hamiltonian = sp.Matrix([[0, -Omega / 2], [-Omega / 2, -Delta]])  # H / hbar
jump = sp.Matrix([[0, 1], [0, 0]])  # |g><e|
rho_thermal = sp.diag(1, 0)
coherences = sp.Matrix([[0, rho[0, 1]], [rho[1, 0], 0]])

rho_dot = (
    -sp.I * (hamiltonian * rho - rho * hamiltonian)
    + Gamma * (jump * rho * jump.H - (jump.H * jump * rho + rho * jump.H * jump) / 2)
    - Gamma_self / 2 * coherences
    - Gamma_t * (rho - rho_thermal)
).applyfunc(sp.expand)
```

The excited population and the coherence obey

```{code-cell} python
sp.Eq(sp.Symbol(r"\dot\rho_{ee}"), sp.collect(rho_dot[1, 1].subs(coherence_imag, sp.im(coherence_symbol)), rho_ee))
```

```{code-cell} python
in_coherence = rho_dot[1, 0].subs(coherence_imag, (coherence_symbol - coherence_real) / sp.I)
sp.Eq(sp.Symbol(r"\dot\rho_{eg}"), sp.collect(sp.expand(in_coherence), coherence_symbol))
```

and the trace relaxes to 1 at the transit rate, so it is conserved once it is 1:

```{code-cell} python
sp.Eq(sp.Symbol(r"\mathrm{d}\operatorname{Tr}\rho/\mathrm{d}t"), sp.factor(rho_dot.trace()))
```

## The steady state

Without transit the four equations are linearly dependent, so, as
{func}`alkalichi.steady.steady_state` does, replace one of them by
$\operatorname{Tr}\rho = 1$ and solve the rest. The solution depends on the rates only
through the half width of the optical coherence $\gamma_\perp$ and the population decay
rate $\Gamma_1$, so it is shown with $\Gamma$ and $\Gamma_\mathrm{self}$ eliminated (the raw
solution in $\Gamma$ and $\Gamma_\mathrm{self}$ is not shown; the asserts check the two agree):

$$
\gamma_\perp = \frac{\Gamma}{2} + \frac{\Gamma_\mathrm{self}}{2} + \Gamma_t, \qquad
\Gamma_1 = \Gamma + \Gamma_t.
$$

```{code-cell} python
gamma, Gamma_1 = sp.symbols(r"\gamma_\perp Gamma_1", positive=True)
widths = {gamma: Gamma / 2 + Gamma_self / 2 + Gamma_t, Gamma_1: Gamma + Gamma_t}
in_widths = sp.solve([symbol - value for symbol, value in widths.items()], [Gamma, Gamma_self], dict=True)[0]
equations = [rho_gg + rho_ee - 1, rho_dot[1, 1], sp.re(rho_dot[1, 0]), sp.im(rho_dot[1, 0])]
steady = sp.solve(equations, [rho_gg, rho_ee, coherence_real, coherence_imag], dict=True)[0]
coherence_steady = sp.factor(rho_eg.subs(steady).subs(in_widths))
excited_steady = sp.factor(rho_ee.subs(steady).subs(in_widths))

assert sp.simplify(coherence_steady.subs(widths) - rho_eg.subs(steady)) == 0
assert sp.simplify(excited_steady.subs(widths) - rho_ee.subs(steady)) == 0
sp.Eq(coherence_symbol, coherence_steady)
```

```{code-cell} python
sp.Eq(rho_ee, excited_steady)
```

that is

$$
\rho_{eg} = \frac{\Omega}{2}\,
\frac{i\gamma_\perp - \Delta}{\gamma_\perp^2 + \Delta^2 + \Omega^2\gamma_\perp/\Gamma_1}, \qquad
\rho_{ee} = \frac{\Omega^2\gamma_\perp}{2\Gamma_1(\gamma_\perp^2 + \Delta^2) + 2\Omega^2\gamma_\perp}.
$$

With neither collisions nor transit, $\gamma_\perp = \Gamma/2$ and $\Gamma_1 = \Gamma$, and
$\rho_{ee}$ is [Steck, eq. (47)](https://steck.us/alkalidata/rubidium87numbers.pdf#page=11):

```{code-cell} python
coherence_closed = Omega / 2 * (sp.I * gamma - Delta) / (gamma**2 + Delta**2 + Omega**2 * gamma / Gamma_1)
excited_closed = Omega**2 * gamma / (2 * Gamma_1 * (gamma**2 + Delta**2) + 2 * Omega**2 * gamma)
steck_47 = (Omega / Gamma) ** 2 / (1 + 4 * (Delta / Gamma) ** 2 + 2 * (Omega / Gamma) ** 2)
assert sp.simplify(coherence_steady - coherence_closed) == 0
assert sp.simplify(excited_steady - excited_closed) == 0
assert sp.simplify(rho_ee.subs(steady).subs({Gamma_self: 0, Gamma_t: 0}) - steck_47) == 0
```

## Susceptibility and saturation intensity

The susceptibility is $\chi = (2Nd^2/\varepsilon_0\hbar)\,\rho_{eg}/\Omega$
({doc}`../explanation/susceptibility`), and the intensity enters through
$\Omega^2 = 2d^2I/(c\varepsilon_0\hbar^2)$. Define the saturation intensity
$I_\mathrm{sat}(\Delta)$ as the intensity that halves $\chi$:

```{code-cell} python
density, dipole, epsilon_0, hbar, c, intensity = sp.symbols("N d varepsilon_0 hbar c I", positive=True)

chi = 2 * density * dipole**2 / (epsilon_0 * hbar) * coherence_closed / Omega
chi = chi.subs(Omega**2, 2 * dipole**2 * intensity / (c * epsilon_0 * hbar**2))
chi_zero = chi.subs(intensity, 0)
saturation_intensity = sp.simplify(intensity / (chi_zero / chi - 1))
saturation_closed = c * epsilon_0 * hbar**2 * Gamma_1 * (gamma**2 + Delta**2) / (2 * dipole**2 * gamma)

assert intensity not in saturation_intensity.free_symbols
assert sp.simplify(saturation_intensity - saturation_closed) == 0
sp.Eq(sp.Symbol(r"I_\mathrm{sat}"), saturation_intensity)
```

```{code-cell} python
sp.Eq(sp.Symbol(r"\chi(0)"), sp.factor(chi_zero))
```

The ratio $I/(\chi(0)/\chi(I) - 1)$ does not depend on $I$, so the two-level $\chi$
saturates as a whole, index and absorption together:

$$
\chi(I) = \frac{\chi(0)}{1 + I/I_\mathrm{sat}(\Delta)}, \qquad
I_\mathrm{sat}(\Delta) = \frac{c\varepsilon_0\hbar^2\,\Gamma_1(\gamma_\perp^2 + \Delta^2)}{2d^2\gamma_\perp} .
$$

$I_\mathrm{sat}(\Delta)$ grows with the detuning; it is not the fitted $I_s$ of
{doc}`../explanation/susceptibility`.

This is what the multilevel atom does not do ({doc}`../explanation/susceptibility`). On resonance and
with neither collisions nor transit, $I_\mathrm{sat}$ is
[Steck, eq. (50)](https://steck.us/alkalidata/rubidium87numbers.pdf#page=12):

```{code-cell} python
steck_50 = c * epsilon_0 * Gamma**2 * hbar**2 / (4 * dipole**2)
bare = {Gamma_self: 0, Gamma_t: 0, Delta: 0}
assert sp.simplify(saturation_intensity.subs(widths).subs(bare) - steck_50) == 0
```

## Kerr coefficient

To first order in $\chi$, $n - 1 = \tfrac12\operatorname{Re}\chi$, so the Kerr
coefficient $n_2 = \mathrm{d}n/\mathrm{d}I$ at $I = 0$ is

```{code-cell} python
chi_slope = sp.diff(chi, intensity).subs(intensity, 0)
kerr = sp.simplify(sp.re(chi_slope) / 2)
far_wing = density * dipole**4 * gamma / (Gamma_1 * c * hbar**3 * epsilon_0**2)

assert sp.simplify(kerr + sp.re(chi_zero) / (2 * saturation_intensity)) == 0
assert sp.simplify(kerr / Delta).is_positive
assert sp.simplify(sp.limit(kerr * Delta**3, Delta, sp.oo) - far_wing) == 0
sp.Eq(sp.Symbol("n_2"), kerr)
```

that is $n_2 = -\operatorname{Re}\chi(0)/(2I_\mathrm{sat})$. It has the sign of $\Delta$,
negative (self-defocusing) on the red side, and falls as $1/\Delta^3$ in the far wing.

alkalichi gets the same quantity for any basis from the cubic Taylor coefficient $a_3$ of
the coherence in $\Omega$, $\rho_{eg} = a_1\Omega + a_3\Omega^3 + \dots$
({func}`alkalichi.susceptibility.coherence_cubic`). For the two-level atom

```{code-cell} python
taylor = sp.series(coherence_closed, Omega, 0, 4).removeO()
linear = sp.factor(taylor.coeff(Omega, 1))
cubic = sp.simplify(taylor.coeff(Omega, 3))
rabi_squared_per_intensity = 2 * dipole**2 / (c * epsilon_0 * hbar**2)
prefactor = 2 * density * dipole**2 / (epsilon_0 * hbar)

assert sp.simplify(cubic + linear * gamma / (Gamma_1 * (gamma**2 + Delta**2))) == 0
assert sp.simplify(chi_slope - prefactor * cubic * rabi_squared_per_intensity) == 0
sp.Eq(sp.Symbol("a_1"), linear)
```

```{code-cell} python
sp.Eq(sp.Symbol("a_3"), cubic)
```

so that $a_3 = -a_1\gamma_\perp/[\Gamma_1(\gamma_\perp^2 + \Delta^2)]$ and
$\mathrm{d}\chi/\mathrm{d}I = (2Nd^2/\varepsilon_0\hbar)\,a_3\,\Omega^2/I$ at $I = 0$.

## Check against alkalichi

Build the two-level atom as an alkalichi basis with the ⁸⁷Rb D2 decay rate and reduced
dipole, and take the density, self-broadening and transit rates of the reference regime
(150 °C, $w$ = 2.23 mm; {doc}`../explanation/physical-system`). Two comparisons, over
detunings from resonance to ±5 GHz: $\chi(I)$ from the solver
({func}`~alkalichi.susceptibility.chi_prefactor`,
{func}`~alkalichi.susceptibility.rabi_frequency`,
{func}`~alkalichi.susceptibility.coherence`) for intensities from 10⁻² to 10⁸ W/m², and
$\mathrm{d}\chi/\mathrm{d}I$ at $I = 0$, whose real part is $2n_2$, from
{func}`~alkalichi.susceptibility.coherence_cubic`.

```{code-cell} python
import numpy as np

from alkalichi.basis import Basis, Level
from alkalichi.constants import HBAR, ISOTOPES, SPEED_OF_LIGHT, VACUUM_PERMITTIVITY
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import chi_prefactor, coherence, coherence_cubic, collision_rates, rabi_frequency

ZERO_CELSIUS = 273.15  # K
TEMPERATURE = ZERO_CELSIUS + 150.0  # K; reference regime of the explanation pages
WAIST = 2.23e-3  # m, 1/e^2 radius; reference regime of the explanation pages
DETUNINGS = 2 * np.pi * np.array([-5e9, -2e9, -1e8, 0.0, 3e7, 2e9, 5e9])  # rad/s; resonance to both far wings
INTENSITIES = np.logspace(-2, 8, 6)  # W/m^2; weak field to deep saturation
UNIT_INTENSITY = 1.0  # W/m^2
TOLERANCE = 1e-12  # relative; measured 3.8e-15 (chi) and 2.8e-15 (slope)

line = ISOTOPES["Rb87"].lines["D2"]
two_level = Basis(
    isotope="Rb87",
    resolution="hyperfine",
    lines=("D2",),
    labels=(Level("ground", 1, None), Level("D2", 1, None)),
    ground=np.array([0]),
    excited={"D2": np.array([1])},
    energy=np.zeros(2),
    pi_dipole={"D2": np.array([[0.0, 1.0], [1.0, 0.0]])},
    decay={"D2": (np.array([[0.0, 1.0], [0.0, 0.0]]),)},
    rho_thermal=np.array([1.0, 0.0]),
    decay_rate={"D2": line.decay_rate},
    reduced_dipole={"D2": line.reduced_dipole},
    wavelength={"D2": SPEED_OF_LIGHT / line.frequency},
    mass=ISOTOPES["Rb87"].mass,
)
sup = build_superoperators(two_level)
rates = collision_rates(two_level, "D2", TEMPERATURE, WAIST)._replace(ground_relaxation=0.0)

values = {
    Gamma: line.decay_rate,
    Gamma_self: float(rates.self_broadening),
    Gamma_t: float(rates.transit),
    density: float(rates.density),
    dipole: line.reduced_dipole,
    epsilon_0: VACUUM_PERMITTIVITY,
    hbar: HBAR,
    c: SPEED_OF_LIGHT,
}
chi_number = sp.lambdify((Delta, intensity), chi.subs(widths).subs(values))
slope_number = sp.lambdify(Delta, chi_slope.subs(widths).subs(values))

solver_prefactor = float(chi_prefactor(rates.density, line.reduced_dipole))
rabi = np.asarray(rabi_frequency(INTENSITIES, line.reduced_dipole))
solver_rabi_squared = float(rabi_frequency(UNIT_INTENSITY, line.reduced_dipole)) ** 2 / UNIT_INTENSITY
chi_error = max(
    abs(solver_prefactor * complex(coherence(r, sup=sup, line="D2", detuning=delta, rates=rates)) / r / chi_number(delta, i) - 1)
    for delta in DETUNINGS
    for r, i in zip(rabi, INTENSITIES, strict=True)
)
slope_error = max(
    abs(solver_prefactor * complex(coherence_cubic(sup, "D2", delta, rates)) * solver_rabi_squared / slope_number(delta) - 1)
    for delta in DETUNINGS
)
assert chi_error < TOLERANCE
assert slope_error < TOLERANCE
print(f"largest relative difference: chi {chi_error:.1e}, d chi / d I at I = 0 {slope_error:.1e}")
```

The solver reproduces the closed forms to rounding. The test suite checks the same
closed form of $\chi$ without transit on both float64 solvers, `"float64"` and `"mixed"`
(`tests/test_steady.py`).
