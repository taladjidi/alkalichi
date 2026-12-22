---
file_format: mystnb
kernelspec:
  name: python3
---

# The Doppler average

This page derives with [sympy](https://docs.sympy.org) the weak-field susceptibility of
two-level atoms in thermal motion ({doc}`../explanation/doppler`), its far-wing and Doppler
limits, and the error of the trapezoid rule alkalichi uses for the average.

## One velocity class

At weak field an atom at rest has $\rho_{eg} = a_1\Omega$, with the slope $a_1$ of
{doc}`two-level`. An atom with velocity $v$ along the beam sees the laser at $\Delta - kv$,
so $\chi_v = (2Nd^2/\varepsilon_0\hbar)\,a_1(\Delta - kv)$. With $x = v/u$ the Maxwell
distribution $e^{-v^2/u^2}\,\mathrm{d}v/(\sqrt\pi u)$ becomes $e^{-x^2}\,\mathrm{d}x/\sqrt\pi$.

```{code-cell} python
import sympy as sp

Delta = sp.Symbol("Delta", real=True)
gamma = sp.Symbol(r"\gamma_\perp", positive=True)
k, speed = sp.symbols("k u", positive=True)
velocity, x = sp.symbols("v x", real=True)
density, dipole, epsilon_0, hbar = sp.symbols("N d varepsilon_0 hbar", positive=True)
scale = density * dipole**2 / (epsilon_0 * hbar)  # half the prefactor 2 N d^2 / (eps0 hbar)

slope = (sp.I * gamma - Delta) / (2 * (gamma**2 + Delta**2))  # a_1 of the two-level page
chi_class = 2 * scale * slope.subs(Delta, Delta - k * velocity)
maxwell = sp.exp(-(velocity**2) / speed**2) / (sp.sqrt(sp.pi) * speed)
z = (Delta + sp.I * gamma) / (k * speed)

assert sp.integrate(maxwell, (velocity, -sp.oo, sp.oo)) == 1
assert sp.simplify(maxwell.subs(velocity, speed * x) * speed - sp.exp(-(x**2)) / sp.sqrt(sp.pi)) == 0
sp.Eq(sp.Symbol(r"\chi_v"), sp.factor(chi_class))
```

Each class is a Lorentzian of half width $\gamma_\perp$; in $x$ it is a single pole at
$z = (\Delta + i\gamma_\perp)/ku$, in the upper half plane:

$$
\chi_v = -\frac{Nd^2}{\varepsilon_0\hbar}\,\frac{1}{\Delta - kv + i\gamma_\perp}
       = -\frac{Nd^2}{\varepsilon_0\hbar\,ku}\,\frac{1}{z - x}.
$$

```{code-cell} python
assert sp.im(z).is_positive
assert sp.simplify(chi_class + scale / (Delta - k * velocity + sp.I * gamma)) == 0
assert sp.simplify(chi_class.subs(velocity, speed * x) + scale / (k * speed * (z - x))) == 0
```

## The Maxwell average

Take $\langle 1/(z - x)\rangle = \int e^{-x^2}/(z - x)\,\mathrm{d}x/\sqrt\pi$, with
$z = z_r + iz_i$ and $z_i > 0$, through Fourier space: the pole is
$1/(z - x) = -i\int_0^\infty e^{is(z - x)}\,\mathrm{d}s$, the Gaussian transforms to
$\sqrt\pi e^{-s^2/4}$, and swapping the absolutely convergent integrals leaves

```{code-cell} python
s, zeta = sp.Symbol("s", positive=True), sp.Symbol("zeta")
z_r, z_i, z_symbol = sp.Symbol("z_r", real=True), sp.Symbol("z_i", positive=True), sp.Symbol("z")
z_point = z_r + sp.I * z_i

pole_transform = -sp.I * sp.integrate(sp.exp(sp.I * s * (z_point - x)), (s, 0, sp.oo), conds="none")
gaussian_transform = sp.simplify(sp.integrate(sp.exp(-(x**2) - sp.I * s * x), (x, -sp.oo, sp.oo)))
assert sp.simplify(pole_transform - 1 / (z_point - x)) == 0
assert sp.simplify(gaussian_transform - sp.sqrt(sp.pi) * sp.exp(-(s**2) / 4)) == 0

average = -sp.I / sp.sqrt(sp.pi) * sp.integrate(sp.exp(sp.I * s * z_point) * gaussian_transform, (s, 0, sp.oo), conds="none")
average_in_z = average.subs(z_r, z_symbol - sp.I * z_i)
assert average_in_z.free_symbols == {z_symbol}  # depends on z_r and z_i only through z
average_in_z
```

that is $-i\sqrt\pi\,w(z)$ (sympy writes $\operatorname{erfc}(-iz)$ as
$2 - \operatorname{erfc}(iz)$, and below as $1 + \operatorname{erf}(iz)$), with the Faddeeva function
$w(z) = e^{-z^2}\operatorname{erfc}(-iz)$ of [DLMF 7.2.3](https://dlmf.nist.gov/7.2#E3)
(this integral is [DLMF 7.7.2](https://dlmf.nist.gov/7.7#E2)). The Doppler-averaged
susceptibility is the Voigt profile

$$
\chi = \int \chi_{ux}\,\frac{e^{-x^2}}{\sqrt\pi}\,\mathrm{d}x
     = \frac{i\sqrt\pi\,Nd^2}{\varepsilon_0\hbar\,ku}\,w(z), \qquad
z = \frac{\Delta + i\gamma_\perp}{ku}.
$$

Two properties of $w$ serve below: $w' = -2\zeta w + 2i/\sqrt\pi$ and
$w(\zeta) + w(-\zeta) = 2e^{-\zeta^2}$.

```{code-cell} python
faddeeva = sp.Lambda(zeta, sp.exp(-(zeta**2)) * sp.erfc(-sp.I * zeta))
w = sp.Function("w")
chi_average = -scale / (k * speed) * average_in_z.subs(z_symbol, z)
chi_voigt = sp.I * sp.sqrt(sp.pi) * scale / (k * speed) * w(z)

assert sp.simplify((chi_average - chi_voigt.replace(w, faddeeva)).rewrite(sp.erfc)) == 0
assert sp.simplify(sp.diff(faddeeva(zeta), zeta) + 2 * zeta * faddeeva(zeta) - 2 * sp.I / sp.sqrt(sp.pi)) == 0
assert sp.simplify(faddeeva(zeta) + faddeeva(-zeta) - 2 * sp.exp(-(zeta**2))) == 0
```

## The far wing

For $|z| \gg 1$, expand $1/(z - x)$ in powers of $x/z$ and average with the Gaussian
moments $\langle x^n\rangle$. The series is asymptotic. It is the expansion of
$G(z) = \langle 1/(z - x)\rangle = -i\sqrt\pi w(z)$: inserted in the equation $G' = -2zG + 2$
that follows from $w'$, its residual starts one order beyond the last term kept.

```{code-cell} python
WING_TERMS = 5  # moments <x^0> to <x^4>

moments = [sp.integrate(x**n * sp.exp(-(x**2)), (x, -sp.oo, sp.oo)) / sp.sqrt(sp.pi) for n in range(WING_TERMS)]
wing_series = sum(moment / zeta ** (n + 1) for n, moment in enumerate(moments))
residual = sp.diff(wing_series, zeta) + 2 * zeta * wing_series - 2
assert sp.limit(residual * zeta**WING_TERMS, zeta, sp.oo) == 0

chi_wing = -scale / (k * speed) * wing_series.subs(zeta, z)
chi_wing
```

With $D = \Delta + i\gamma_\perp$, this is the atom at rest times a Doppler correction,

$$
\chi \simeq -\frac{Nd^2}{\varepsilon_0\hbar\,D}
\left[1 + \frac{(ku)^2}{2D^2} + \frac{3(ku)^4}{4D^4} + \dots\right].
$$

The index falls as $1/\Delta$ and the absorption as $1/\Delta^2$.

```{code-cell} python
complex_detuning = Delta + sp.I * gamma
chi_rest = -scale / complex_detuning
wing_closed = chi_rest * (1 + (k * speed) ** 2 / (2 * complex_detuning**2) + 3 * (k * speed) ** 4 / (4 * complex_detuning**4))

assert sp.simplify(chi_wing - wing_closed) == 0
assert sp.limit(sp.re(chi_wing) * Delta, Delta, sp.oo) == -scale
assert sp.limit(sp.im(chi_wing) * Delta**2, Delta, sp.oo) == scale * gamma
```

## The Doppler limit

When $\gamma_\perp \ll ku$, $z$ tends to the real $\Delta/ku$, where
$w(x) = e^{-x^2} + 2iF(x)/\sqrt\pi$ with the Dawson integral
$F(x) = e^{-x^2}\int_0^x e^{t^2}\,\mathrm{d}t$ ([DLMF 7.2.5](https://dlmf.nist.gov/7.2#E5)).
At $\gamma_\perp = 0$:

```{code-cell} python
t = sp.Symbol("t", real=True)
dawson = sp.Lambda(x, sp.exp(-(x**2)) * sp.integrate(sp.exp(t**2), (t, 0, x)))
x_doppler = Delta / (k * speed)

chi_doppler = chi_voigt.replace(w, faddeeva).subs(gamma, 0)
chi_doppler
```

a Gaussian absorption and a Dawson dispersion,

$$
\chi \simeq \frac{Nd^2}{\varepsilon_0\hbar\,ku}
\left[-2F\!\left(\frac{\Delta}{ku}\right) + i\sqrt\pi\,e^{-\Delta^2/(ku)^2}\right].
$$

On resonance the peak absorption is $\sqrt\pi\,\gamma_\perp/ku$ times that of the atom
at rest.

```{code-cell} python
doppler_closed = scale / (k * speed) * (-2 * dawson(x_doppler) + sp.I * sp.sqrt(sp.pi) * sp.exp(-(x_doppler**2)))
peak_ratio = sp.im(chi_voigt.replace(w, faddeeva).subs(Delta, 0)) / sp.im(chi_rest.subs(Delta, 0))

assert sp.simplify((chi_doppler - doppler_closed).rewrite(sp.erf)) == 0
assert sp.limit(peak_ratio * k * speed / gamma, gamma, 0) == sp.sqrt(sp.pi)
```

## The velocity mesh

{func}`alkalichi.doppler.doppler_mesh` applies the trapezoid rule to the average in $x$
on $[-5, 5]$: an odd number $n$ of nodes $x_j = jh$, $h = 10/(n - 1)$, weights
$W_j = h\,e^{-x_j^2}/\sqrt\pi$, the two end weights halved. The cut drops a fraction
$\operatorname{erfc}(5) = 1.5\times10^{-12}$ of the atoms, far below the tolerance the mesh is
chosen for, so the error is that of the trapezoid rule on the whole line. By Poisson summation
([Trefethen and Weideman, eq. (5.10)](https://people.maths.ox.ac.uk/trefethen/sirev56-3_385.pdf#page=17)),
it is the sum of the aliases $\hat g(2\pi j/h)$, $j \neq 0$, of the Fourier transform
$\hat g(\xi) = \int g(x)\,e^{-i\xi x}\,\mathrm{d}x$ of $g(x) = e^{-x^2}/[\sqrt\pi(z - x)]$.
With $z = x_r + iy$, $y = \gamma_\perp/ku$, the Fourier route above gives $\hat g$
exactly, for every real $\xi$, here in $\zeta = z + i\xi/2$:

```{code-cell} python
xi, x_r = sp.symbols("xi x_r", real=True)
y, h, ratio = sp.symbols("y h r", positive=True)
j = sp.Symbol("j", positive=True, integer=True)
z_class = x_r + sp.I * y

alias = -sp.I / sp.sqrt(sp.pi) * sp.integrate(sp.exp(sp.I * s * z_class) * gaussian_transform.subs(s, s + xi), (s, 0, sp.oo), conds="none")
alias_in_zeta = sp.factor(alias.subs(x_r, zeta - sp.I * y - sp.I * xi / 2))
assert not {x_r, y} & alias_in_zeta.free_symbols  # depends on x_r and y only through zeta
assert sp.simplify((alias_in_zeta + sp.I * sp.sqrt(sp.pi) * sp.exp(-(xi**2) / 4) * faddeeva(zeta)).rewrite(sp.erfc)) == 0
alias_in_zeta
```

that is $\hat g(\xi) = -i\sqrt\pi\,e^{-\xi^2/4}\,w(z + i\xi/2)$. For $j > 0$, $w$ is
taken in the upper half plane, where $|w(\zeta)| \simeq 1/(\sqrt\pi|\zeta|)$ (the far
wing): a Gaussian alias $e^{-\pi^2j^2/h^2}/|z + i\pi j/h|$. For $j < 0$ the reflection
$w(\zeta) = 2e^{-\zeta^2} - w(-\zeta)$ splits it into another Gaussian alias and a pole
alias $-2i\sqrt\pi\,e^{-z^2}\beta^{|j|}$, with $\beta = e^{2\pi iz/h}$. A geometric series bounds
the sum of the pole aliases:

```{code-cell} python
reflected = -sp.I * sp.sqrt(sp.pi) * sp.exp(-(xi**2) / 4) * 2 * sp.exp(-((z_class + sp.I * xi / 2) ** 2))
pole_ratio = sp.exp(2 * sp.pi * sp.I * z_class / h)
geometric = sp.summation(ratio**j, (j, 1, sp.oo))  # Piecewise: r / (1 - r) if r < 1

assert sp.simplify(reflected.subs(xi, -2 * sp.pi * j / h) + 2 * sp.I * sp.sqrt(sp.pi) * sp.exp(-(z_class**2)) * pole_ratio**j) == 0
assert sp.simplify(sp.Abs(sp.exp(-(z_class**2))) - sp.exp(-(x_r**2) + y**2)) == 0
assert sp.simplify(sp.Abs(pole_ratio) - sp.exp(-2 * sp.pi * y / h)) == 0
assert geometric.args[0][1] == (ratio < 1)
assert sp.simplify(geometric.args[0][0].subs(ratio, sp.Abs(pole_ratio)) - 1 / (sp.exp(2 * sp.pi * y / h) - 1)) == 0
```

The leading Gaussian aliases are $j = \pm 1$, and $|z \pm i\pi/h| \geq \max(|x_r|, |\pi/h - y|)$.
The trapezoid error on $\langle 1/(z - x)\rangle$ is then about at most

$$
\frac{2\sqrt\pi\,e^{-x_r^2 + y^2}}{e^{2\pi y/h} - 1}
+ \frac{2\,e^{-\pi^2/h^2}}{\max(|x_r|, |\pi/h - y|)},
$$

the estimate {func}`alkalichi.doppler.quadrature_error` evaluates for each Lorentzian,
times its amplitude over $ku$. On resonance the pole alias dominates and decays only as
$e^{-2\pi y/h}$, so $h$ must be a fraction of $y$; in the far wing $e^{-x_r^2}$ suppresses
it and the Gaussian alias sets $n$. The check below prints both mesh sizes.

## Check against alkalichi

Build the two-level atom of {doc}`two-level` as an alkalichi basis in the reference
regime (150 °C, waist 2.23 mm) and compare with the Voigt closed form, evaluated with
[`scipy.special.wofz`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.wofz.html):
{func}`~alkalichi.susceptibility.linear_susceptibility` on the mesh that
{func}`~alkalichi.susceptibility.default_velocity_points` chooses for the tolerance of
{func}`~alkalichi.table.doppler_tolerance`, the solver's classes at rest convolved on
{func}`~alkalichi.doppler.convolution_grid`, the atoms the mesh cuts off, and the trapezoid
error of {func}`~alkalichi.doppler.doppler_mesh` against the alias sum and
{func}`~alkalichi.doppler.quadrature_error`. The density and $\gamma_\perp$ enter the
solver and the closed form alike; the Doppler width $ku$ is checked against
$k\sqrt{2k_BT/m}$.

```{code-cell} python
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import wofz

from alkalichi.basis import Basis, Level
from alkalichi.constants import BOLTZMANN, HBAR, ISOTOPES, SPEED_OF_LIGHT, VACUUM_PERMITTIVITY
from alkalichi.doppler import convolution_grid, doppler_mesh, quadrature_error
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import collision_rates, default_velocity_points, linear_susceptibility
from alkalichi.table import doppler_tolerance

ZERO_CELSIUS = 273.15  # K
TEMPERATURE = ZERO_CELSIUS + 150.0  # K; reference regime of the explanation pages
WAIST = 2.23e-3  # m, 1/e^2 radius; reference regime of the explanation pages
DETUNINGS = 2 * np.pi * np.array([-5e9, -2e9, -1e8, 0.0, 3e7, 2e9, 5e9])  # rad/s; resonance to both far wings
NODES = (9, 41, 401)  # mesh sizes of the alias check, Gaussian- to pole-alias dominated
CLASS_CENTRES = np.array([0.0, -2.0, -4.0])  # x_r of the alias check, resonance to far wing
GAUSSIAN_ORDERS = np.arange(1, 4)[:, None]  # j = +-1 to +-3; exp(-9 pi^2 / h^2) = 7e-18 at h = 1.5
RATIO_FLOOR = 1e-10  # the quadrature_error docstring quotes the ratio above it; below, the cut tails count
ALIAS_TOLERANCE = 3e-11  # relative to |<1/(z - x)>|; measured 1.7e-11, the halved end weights and the tails cut at |x| = 5
ESTIMATE_TOLERANCE = 1e-12  # relative; measured 8.1e-14
RATIO_MIN = 0.05  # actual / estimated error; measured 0.06 (n = 9, x_r = -2)
RATIO_MAX = 1.01  # the quadrature_error docstring quotes 1.006; measured 1.00
EDGE_WEIGHT = "1.4e-11"  # exp(-25), the Gaussian weight at the mesh edge quoted in alkalichi/doppler.py
ATOMS_OUTSIDE = "1.5e-12"  # erfc(5), the fraction of the atoms beyond the mesh, as in the text
GRID_SPAN = (-2e9, 2e9)  # Hz; laser detunings of the convolution check, resonance to the -2 GHz wing
GRID_POINTS_PER_WIDTH = 2  # class-grid nodes per half width gamma_perp, as on the explanation pages
GRID_TOLERANCE = 1e-5  # relative to max |chi|; measured 7.2e-6, the pole alias at h = y / 2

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
doppler_width = float(rates.doppler_width)
assert np.isclose(doppler_width, 2 * np.pi / two_level.wavelength["D2"] * np.sqrt(2 * BOLTZMANN * TEMPERATURE / two_level.mass), rtol=1e-12)
gamma_perp = (line.decay_rate + float(rates.self_broadening)) / 2 + float(rates.transit)
wavenumber = 2 * np.pi / two_level.wavelength["D2"]
values = {density: float(rates.density), dipole: line.reduced_dipole, epsilon_0: VACUUM_PERMITTIVITY, hbar: HBAR}
values |= {gamma: gamma_perp, k: wavenumber, speed: doppler_width / wavenumber}
voigt_number = sp.lambdify(Delta, chi_voigt.subs(values), modules=[{"w": wofz}, "numpy"])
estimate = 2 * sp.sqrt(sp.pi) * sp.exp(-(x_r**2) + y**2) / (sp.exp(2 * sp.pi * y / h) - 1) + 2 * sp.exp(
    -(sp.pi**2) / h**2
) / sp.Max(sp.Abs(x_r), sp.Abs(sp.pi / h - y))
estimate_number = sp.lambdify((x_r, y, h), estimate)

# Doppler-averaged chi(0) of the solver, on the mesh the library chooses
tolerance = doppler_tolerance(two_level.wavelength["D2"])
mesh_error, mesh_sizes = 0.0, []
for delta in DETUNINGS:
    mesh_sizes.append(default_velocity_points(two_level, "D2", rates, delta, tolerance))
    mesh = tuple(jnp.asarray(a) for a in doppler_mesh(mesh_sizes[-1]))
    model = complex(linear_susceptibility(basis=two_level, sup=sup, line="D2", delta=delta, rates=rates, mesh=mesh))
    mesh_error = max(mesh_error, abs(model - voigt_number(delta)))
assert mesh_error <= tolerance

# the solver's classes at rest on convolution_grid, convolved with its Maxwell weights
laser, classes, grid_weights = convolution_grid(GRID_SPAN, gamma_perp / GRID_POINTS_PER_WIDTH / (2 * np.pi), doppler_width / (2 * np.pi))
rest = (jnp.zeros(1), jnp.ones(1))  # a single velocity class at v = 0
at_rest = jax.jit(jax.vmap(lambda d: linear_susceptibility(basis=two_level, sup=sup, line="D2", delta=d, rates=rates, mesh=rest)))
voigt_grid = voigt_number(2 * np.pi * laser)
convolved = np.convolve(np.asarray(at_rest(jnp.asarray(2 * np.pi * classes))), grid_weights, mode="valid")
grid_error = np.max(np.abs(convolved - voigt_grid)) / np.max(np.abs(voigt_grid))
assert grid_error <= GRID_TOLERANCE

# atoms beyond the edges of a library mesh, both tails
cutoff = sp.nsimplify(doppler_mesh(NODES[0])[0][-1])
outside = 2 * sp.integrate(sp.exp(-(x**2)) / sp.sqrt(sp.pi), (x, cutoff, sp.oo))
assert sp.simplify((outside - sp.erfc(cutoff)).rewrite(sp.erf)) == 0
assert f"{float(outside):.1e}" == ATOMS_OUTSIDE
assert f"{float(sp.exp(-(cutoff**2))):.1e}" == EDGE_WEIGHT

# trapezoid error of doppler_mesh against the alias sum, and the estimate of quadrature_error
y_class = gamma_perp / doppler_width
z_classes = CLASS_CENTRES + 1j * y_class
exact = -1j * np.sqrt(np.pi) * wofz(z_classes)
alias_error, estimate_error, ratios = 0.0, 0.0, []
for n_nodes in NODES:
    x_nodes, weights = doppler_mesh(n_nodes)
    step_x = x_nodes[1] - x_nodes[0]
    actual = np.sum(weights / (z_classes[:, None] - x_nodes), axis=1) - exact
    shift = 1j * np.pi * GAUSSIAN_ORDERS / step_x
    gaussian_aliases = -1j * np.sqrt(np.pi) * np.exp(shift**2) * (wofz(z_classes + shift) - wofz(shift - z_classes))
    beta = np.exp(2j * np.pi * z_classes / step_x)  # summed over j >= 1 as beta / (1 - beta)
    pole_aliases = -2j * np.sqrt(np.pi) * np.exp(-(z_classes**2)) * beta / (1 - beta)
    alias_sum = gaussian_aliases.sum(axis=0) + pole_aliases
    alias_error = max(alias_error, np.max(np.abs(actual - alias_sum) / np.abs(exact)))
    for centre, error in zip(CLASS_CENTRES, actual, strict=True):
        library = quadrature_error(n_nodes, np.array([centre * doppler_width]), np.array([doppler_width]), gamma_perp, doppler_width)
        estimate_error = max(estimate_error, abs(library / estimate_number(centre, y_class, step_x) - 1))
        if library > RATIO_FLOOR:
            ratios.append(abs(error) / library)
        else:
            pass  # error at rounding level
assert alias_error <= ALIAS_TOLERANCE
assert estimate_error <= ESTIMATE_TOLERANCE
assert RATIO_MIN <= min(ratios) and max(ratios) <= RATIO_MAX
print(f"default mesh: {min(mesh_sizes)} to {max(mesh_sizes)} nodes, |chi - Voigt| / tolerance {mesh_error / tolerance:.4f}")
print(f"convolution_grid: |chi - Voigt| / max |chi| {grid_error:.1e}")
print(f"trapezoid error - alias sum {alias_error:.1e}; quadrature_error - estimate {estimate_error:.1e}")
print(f"actual / estimated trapezoid error: {min(ratios):.2f} to {max(ratios):.2f}")
```

The solver reproduces the Voigt profile within the tolerance the library sets itself on
its default mesh, and to $7\times10^{-6}$ of the peak on the convolution grid of the
figures, whose spacing $h = y/2$ leaves the two nearest pole aliases, $2e^{-2\pi y/h} = 2e^{-4\pi} = 7.0\times10^{-6}$; the
alias sum is the trapezoid error to $2\times10^{-11}$ of the average, what the halved end weights and the tails cut at $|x| = 5$ leave, and {func}`~alkalichi.doppler.quadrature_error` is the estimate derived here,
within a factor 0.06 to 1 of the actual error. The default mesh reaches the tolerance on
resonance by construction: it is the smallest mesh whose estimate meets it, and there the
pole alias, which the estimate gives exactly, is the whole error. The margin is
`DOPPLER_SAFETY`, already inside the tolerance ({doc}`../explanation/doppler`).
