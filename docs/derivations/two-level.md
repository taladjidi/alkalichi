---
file_format: mystnb
kernelspec:
  name: python3
---

# The two-level atom

This page derives with [sympy](https://docs.sympy.org) the steady state of a two-level
atom under the master equation of {doc}`../explanation/obe`, then its susceptibility, saturation
intensity and Kerr coefficient. Every closed form is asserted symbolically against the
solved equations, and the last section checks them against the alkalichi solver. The
two-level atom is the smallest case of the model: one ground level $g$, one excited level
$e$, a $\pi$ dipole element $(D_\pi)_{ge} = 1$, and no spin exchange (which needs two
ground levels).

## The master equation

With the levels ordered $(g, e)$, the terms of {doc}`../explanation/obe` are the light
$H/\hbar = -\Delta P_e - \tfrac{\Omega}{2}D_\pi$, spontaneous emission at $\Gamma$
through the single jump operator $L = |g\rangle\langle e|$, self-broadening
$\Gamma_\mathrm{self}$ on the optical coherences, and transit $\Gamma_t$ towards the
thermal state $\rho_\mathrm{th} = |g\rangle\langle g|$. The unknowns are the populations
$\rho_{gg}$, $\rho_{ee}$ and the coherence $\rho_{eg} = u + iv$.

```{code-cell} python
import sympy as sp

Delta, Omega = sp.symbols("Delta Omega", real=True)
Gamma = sp.symbols("Gamma", positive=True)
Gamma_self = sp.Symbol(r"\Gamma_\mathrm{self}", nonnegative=True)
Gamma_t = sp.Symbol("Gamma_t", nonnegative=True)
rho_gg, rho_ee, u, v = sp.symbols("rho_gg rho_ee u v", real=True)

rho_eg = u + sp.I * v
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
sp.Eq(sp.Symbol(r"\dot\rho_{ee}"), sp.collect(rho_dot[1, 1], [rho_ee, v]))
```

```{code-cell} python
coherence_symbol = sp.Symbol("rho_eg")
sp.Eq(sp.Symbol(r"\dot\rho_{eg}"), sp.collect(sp.expand(rho_dot[1, 0].subs(v, (coherence_symbol - u) / sp.I)), coherence_symbol))
```

and the trace relaxes to 1 at the transit rate, so it is conserved once it is 1:

```{code-cell} python
sp.Eq(sp.Symbol(r"\mathrm{d}\operatorname{Tr}\rho/\mathrm{d}t"), sp.factor(rho_dot.trace()))
```

## The steady state

Without transit the four equations are linearly dependent, so, as
{func}`alkalichi.steady.steady_state` does, replace one of them by
$\operatorname{Tr}\rho = 1$ and solve the rest:

```{code-cell} python
equations = [rho_gg + rho_ee - 1, rho_dot[1, 1], sp.re(rho_dot[1, 0]), sp.im(rho_dot[1, 0])]
steady = sp.solve(equations, [rho_gg, rho_ee, u, v], dict=True)[0]
```

The solution depends on the rates only through the coherence width $\gamma$ and the
population decay rate $\Gamma_1$,

$$
\gamma = \frac{\Gamma}{2} + \frac{\Gamma_\mathrm{self}}{2} + \Gamma_t, \qquad
\Gamma_1 = \Gamma + \Gamma_t,
$$

in terms of which

$$
\rho_{eg} = \frac{\Omega}{2}\,
\frac{i\gamma - \Delta}{\gamma^2 + \Delta^2 + \Omega^2\gamma/\Gamma_1}, \qquad
\rho_{ee} = \frac{\Omega^2\gamma}{2\Gamma_1(\gamma^2 + \Delta^2) + 2\Omega^2\gamma}.
$$

```{code-cell} python
gamma, Gamma_1 = sp.symbols("gamma Gamma_1", positive=True)
widths = {gamma: Gamma / 2 + Gamma_self / 2 + Gamma_t, Gamma_1: Gamma + Gamma_t}
coherence_closed = Omega / 2 * (sp.I * gamma - Delta) / (gamma**2 + Delta**2 + Omega**2 * gamma / Gamma_1)
excited_closed = Omega**2 * gamma / (2 * Gamma_1 * (gamma**2 + Delta**2) + 2 * Omega**2 * gamma)

assert sp.simplify(rho_eg.subs(steady) - coherence_closed.subs(widths)) == 0
assert sp.simplify(rho_ee.subs(steady) - excited_closed.subs(widths)) == 0
```

With neither collisions nor transit, $\gamma = \Gamma/2$ and $\Gamma_1 = \Gamma$, and
$\rho_{ee}$ is [Steck, eq. (47)](https://steck.us/alkalidata/rubidium87numbers.pdf#page=12):

```{code-cell} python
steck_47 = (Omega / Gamma) ** 2 / (1 + 4 * (Delta / Gamma) ** 2 + 2 * (Omega / Gamma) ** 2)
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

assert sp.simplify(chi - chi_zero / (1 + intensity / saturation_intensity)) == 0
sp.Eq(sp.Symbol(r"I_\mathrm{sat}"), saturation_intensity)
```

```{code-cell} python
sp.Eq(sp.Symbol(r"\chi(0)"), sp.factor(chi_zero))
```

So the two-level $\chi$ saturates as a whole, index and absorption together:

$$
\chi(I) = \frac{\chi(0)}{1 + I/I_\mathrm{sat}(\Delta)} .
$$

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
kerr = sp.simplify(sp.re(sp.diff(chi, intensity).subs(intensity, 0)) / 2)

assert sp.simplify(kerr + sp.re(chi_zero) / (2 * saturation_intensity)) == 0
sp.Eq(sp.Symbol("n_2"), kerr)
```

that is $n_2 = -\operatorname{Re}\chi(0)/(2I_\mathrm{sat})$: negative (self-defocusing)
on the red side $\Delta < 0$, and falling as $1/\Delta^3$ in the far wing.

alkalichi gets the same quantity for any basis from the cubic Taylor coefficient $a_3$ of
the coherence in $\Omega$, $\rho_{eg} = a_1\Omega + a_3\Omega^3 + \dots$
({func}`alkalichi.susceptibility.coherence_cubic`). For the two-level atom

```{code-cell} python
linear = sp.diff(coherence_closed, Omega).subs(Omega, 0)
cubic = sp.simplify(sp.diff(coherence_closed, Omega, 3).subs(Omega, 0) / 6)

assert sp.simplify(cubic + linear * gamma / (Gamma_1 * (gamma**2 + Delta**2))) == 0
sp.Eq(sp.Symbol("a_3"), cubic)
```

## Check against alkalichi

Build the two-level atom as an alkalichi basis with the ⁸⁷Rb D2 decay rate and reduced
dipole, take the self-broadening and transit rates of the reference regime (150 °C,
$w$ = 2.23 mm), and compare the solver with the closed forms over detunings from
resonance to ±5 GHz and intensities from 10⁻² to 10⁸ W/m².

```{code-cell} python
import numpy as np

from alkalichi.basis import Basis, Level
from alkalichi.constants import ISOTOPES, SPEED_OF_LIGHT
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import coherence, coherence_cubic, collision_rates, rabi_frequency

TEMPERATURE = 273.15 + 150.0  # K, reference regime
WAIST = 2.23e-3  # m, reference regime
DETUNINGS = 2 * np.pi * np.array([-5e9, -2e9, -1e8, 0.0, 3e7, 2e9, 5e9])  # rad/s
INTENSITIES = np.logspace(-2, 8, 6)  # W/m^2
TOLERANCE = 1e-12  # relative; measured 1.7e-15 (coherence) and 6.7e-16 (cubic)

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

values = {Gamma: line.decay_rate, Gamma_self: float(rates.self_broadening), Gamma_t: float(rates.transit)}
coherence_number = sp.lambdify((Delta, Omega), coherence_closed.subs(widths).subs(values))
cubic_number = sp.lambdify(Delta, cubic.subs(widths).subs(values))

rabi = np.asarray(rabi_frequency(INTENSITIES, line.reduced_dipole))
coherence_error = max(
    abs(complex(coherence(r, sup=sup, line="D2", detuning=delta, rates=rates)) / coherence_number(delta, r) - 1)
    for delta in DETUNINGS
    for r in rabi
)
cubic_error = max(abs(complex(coherence_cubic(sup, "D2", delta, rates)) / cubic_number(delta) - 1) for delta in DETUNINGS)
assert coherence_error < TOLERANCE
assert cubic_error < TOLERANCE
print(f"largest relative difference: coherence {coherence_error:.1e}, cubic coefficient {cubic_error:.1e}")
```

The solver reproduces the closed forms to rounding. The same comparison runs in the test
suite on every solver (`tests/test_steady.py`).
