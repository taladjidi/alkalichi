---
file_format: mystnb
kernelspec:
  name: python3
---

# The ballistic transport kernel

This page derives with [sympy](https://docs.sympy.org) the transport kernel $G$ of tier 2
({doc}`../explanation/nonlocal`) and its Fourier transform $\tilde G(q)$ from the kinetic
equation of atoms that fly straight between velocity-randomising collisions, and shows why
diffusion cannot replace it. The last section checks the closed forms against alkalichi.

## The kinetic equation

Take one ground population of one Doppler class, with density
$\varphi(\mathbf{r}, \mathbf{v}_\perp)$ at the point $\mathbf{r} = (x, y)$ of the transverse
plane per unit transverse velocity $\mathbf{v}_\perp = (v_x, v_y)$, and
$F = \int \varphi\,\mathrm{d}^2v_\perp$.
Collisions at the rate $\gamma_c$ redraw $\mathbf{v}_\perp$ from the Maxwellian
$M(\mathbf{v}_\perp) = e^{-v_\perp^2/u^2}/(\pi u^2)$, and the closure of
{doc}`../explanation/nonlocal` hands the pumping and the source to the same Maxwellian, so
in steady state, with the local pumping generator $S$ and the source $s$ of that page,

$$
\mathbf{v}_\perp\cdot\nabla \varphi + \gamma_c \varphi = M(\mathbf{v}_\perp)\,Q(\mathbf{r}), \qquad
Q = (\gamma_c + S)\,F + s .
$$

An atom at $\mathbf{r}$ with velocity $\mathbf{v}_\perp$ was at
$\mathbf{r} - \mathbf{v}_\perp t$ a time $t$ earlier and has escaped collisions since with
probability $e^{-\gamma_c t}$. Summing the source over its past path,

$$
\varphi(\mathbf{r}, \mathbf{v}_\perp) = M(\mathbf{v}_\perp)\int_0^\infty e^{-\gamma_c t}\,
Q(\mathbf{r} - \mathbf{v}_\perp t)\,\mathrm{d}t .
$$

This solves the kinetic equation for any bounded $Q$: the integrand $h$ obeys
$\mathbf{v}_\perp\cdot\nabla h + \gamma_c h = -\partial_t h$ and equals $Q(\mathbf{r})$ at
$t = 0$, so its time integral gives back $MQ$. $M$ is normalised and gives each transverse
component the mean square $\langle v_x^2\rangle = u^2/2$.

```{code-cell} python
import sympy as sp

u, gamma_c, t = sp.symbols(r"u \gamma_c t", positive=True)
x, y, v_x, v_y = sp.symbols("x y v_x v_y", real=True)
source = sp.Function("Q")
whole_line = (-sp.oo, sp.oo)

maxwellian = sp.exp(-(v_x**2 + v_y**2) / u**2) / (sp.pi * u**2)
mean_square = sp.integrate(v_x**2 * maxwellian, (v_x, *whole_line), (v_y, *whole_line))
along_path = sp.exp(-gamma_c * t) * source(x - v_x * t, y - v_y * t)
streaming = v_x * sp.diff(along_path, x) + v_y * sp.diff(along_path, y) + gamma_c * along_path

assert sp.integrate(maxwellian, (v_x, *whole_line), (v_y, *whole_line)) == 1
assert sp.simplify(mean_square - u**2 / 2) == 0
assert sp.simplify(streaming + sp.diff(along_path, t)) == 0
assert along_path.subs(t, 0) == source(x, y)
```

## The real-space kernel

Integrate $\varphi$ over $\mathbf{v}_\perp$ and change variables to the starting point
$\mathbf{r}' = \mathbf{r} - \mathbf{v}_\perp t$, with Jacobian $t^2$. Then
$F = G \circledast Q$, the equation of {doc}`../explanation/nonlocal`, with

$$
G(r) = \int_0^\infty e^{-\gamma_c t}\,\frac{M(\mathbf{r}/t)}{t^2}\,\mathrm{d}t .
$$

$M(\mathbf{r}/t)/t^2$ is the density at time $t$ of the atoms that left the origin at
$t = 0$: a ring of radius about $ut$ that holds one atom. With $\xi = r/(ut)$, whose
$\mathrm{d}t/\mathrm{d}\xi < 0$ swaps the limits back,

```{code-cell} python
r, xi = sp.symbols("r xi", positive=True)

start = sp.Matrix([x - v_x * t, y - v_y * t])
ring = maxwellian.subs({v_x: x / t, v_y: y / t}) / t**2
ring_atoms = sp.integrate(ring, (x, *whole_line), (y, *whole_line))
time_of_flight = r / (u * xi)
kernel_in_time = sp.exp(-gamma_c * t) * ring.subs({x: r, y: 0})
kernel_in_xi = sp.simplify(kernel_in_time.subs(t, time_of_flight) * -sp.diff(time_of_flight, xi))
kernel_integrand = sp.exp(-gamma_c * r / (u * xi) - xi**2) / (sp.pi * u * r)

assert sp.simplify(start.jacobian([v_x, v_y]).det() - t**2) == 0
assert ring_atoms == 1
assert sp.simplify(kernel_in_xi - kernel_integrand) == 0
sp.Eq(sp.Function("G")(r), sp.Integral(kernel_in_xi, (xi, 0, sp.oo)))
```

$$
G(r) = \frac{1}{\pi u r}\int_0^\infty e^{-\gamma_c r/(u\xi) - \xi^2}\,\mathrm{d}\xi ,
$$

which is {func}`~alkalichi.ballistic.kernel` and
[Skupin et al., eq. (10)](https://arxiv.org/pdf/physics/0612200v1#page=3) with their
$\tilde v = u$ and $\gamma = \gamma_c$ (they derive it for excited atoms that decay at
$\gamma$; here $\gamma_c$ ends a straight flight).

## The Fourier transform

$G$ is radial, so take $\mathbf{q}$ along $x$ in
$\tilde G(q) = \int e^{-i\mathbf{q}\cdot\mathbf{r}}\,G\,\mathrm{d}^2r$. The ring transforms
to $e^{-q^2u^2t^2/4}$, the characteristic function of $M$, and the time integral gives

```{code-cell} python
q = sp.Symbol("q", positive=True)
ring_spectrum = sp.integrate(sp.exp(-sp.I * q * x) * ring, (x, *whole_line), (y, *whole_line))
assert sp.simplify(ring_spectrum - sp.exp(-(q**2) * u**2 * t**2 / 4)) == 0

multiplier = sp.integrate(sp.exp(-gamma_c * t) * ring_spectrum, (t, 0, sp.oo))
sp.Eq(sp.Function(r"\tilde G")(q), multiplier)
```

that is, with
[`erfcx`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.erfcx.html)$(z) = e^{z^2}\operatorname{erfc}(z)$
and the transport length $\ell = u/\gamma_c$,

$$
\tilde G(q) = \frac{\sqrt\pi}{qu}\,\operatorname{erfcx}\!\left(\frac{\gamma_c}{qu}\right)
= \frac{\sqrt\pi}{\gamma_c\,q\ell}\,e^{1/(q\ell)^2}\operatorname{erfc}\!\left(\frac{1}{q\ell}\right),
$$

which is {func}`~alkalichi.ballistic.kernel_multiplier`. The second form is the one of
[Skupin et al.](https://arxiv.org/pdf/physics/0612200v1#page=3), in the text after
eq. (10), with $\ell_d = \ell$.

```{code-cell} python
ell = sp.Symbol(r"\ell", positive=True)
scaled_rate = gamma_c / (q * u)
multiplier_closed = sp.sqrt(sp.pi) / (q * u) * sp.exp(scaled_rate**2) * sp.erfc(scaled_rate)
skupin = sp.sqrt(sp.pi) / (gamma_c * q * ell) * sp.exp(1 / (q * ell) ** 2) * sp.erfc(1 / (q * ell))

assert sp.simplify((multiplier - multiplier_closed).rewrite(sp.erf)) == 0
assert sp.simplify((skupin.subs(ell, u / gamma_c) - multiplier_closed).rewrite(sp.erf)) == 0
```

## Small and large wavenumbers

```{code-cell} python
inverse_small_q = sp.series(1 / multiplier, q, 0, 4).removeO()
diffusion_constant = mean_square / gamma_c

assert sp.limit(multiplier, q, 0) == 1 / gamma_c
assert sp.simplify(inverse_small_q - (gamma_c + diffusion_constant * q**2)) == 0
assert sp.limit(q * u * multiplier, q, sp.oo) == sp.sqrt(sp.pi)
sp.Eq(1 / sp.Function(r"\tilde G")(q), inverse_small_q)
```

So $\tilde G(0) = 1/\gamma_c$ and $1/\tilde G = \gamma_c + Dq^2 + O(q^4)$, with the diffusion
constant $D = \langle v_x^2\rangle/\gamma_c = u^2/(2\gamma_c)$ of
{doc}`../explanation/nonlocal`. At large $q$, free flight gives $1/\tilde G \to uq/\sqrt\pi$.

## Why diffusion is the wrong closure here

Diffusion keeps the first two terms of $1/\tilde G$, $\tilde G_D = 1/(\gamma_c + Dq^2)$, so at
large $q$ it falls as $1/q^2$, not $1/q$: $\tilde G_D/\tilde G \to 2/(\sqrt\pi\,q\ell)$. A Gaussian beam $I = e^{-2r^2/w^2}$ has the spectrum $(\pi w^2/2)\,e^{-q^2w^2/8}$ and
probes $q\ell$ up to a few $\ell/w$. Its on-axis response, in units of the local response
$I(0)/\gamma_c$, is exact for both closures. In flight the ring spreads the beam into a
wider Gaussian, and the time integral gives the auxiliary function
$\operatorname{f}(z) = \operatorname{Ci}(z)\sin z - (\operatorname{Si}(z) - \pi/2)\cos z$
([DLMF 6.2.17](https://dlmf.nist.gov/6.2.E17)); for diffusion the $q$ integral gives the
exponential integral $E_1$ ([DLMF 6.2.1](https://dlmf.nist.gov/6.2.E1)):

```{code-cell} python
diffusion_multiplier = 1 / (gamma_c + diffusion_constant * q**2)
large_q_ratio = sp.limit(q * ell * diffusion_multiplier / multiplier, q, sp.oo).subs(u, ell * gamma_c)
assert sp.simplify(large_q_ratio - 2 / sp.sqrt(sp.pi)) == 0

w = sp.Symbol("w", positive=True)
waist_ratio = sp.Symbol(r"w/\ell", positive=True)
x_source, y_source = sp.symbols("x' y'", real=True)
beam = sp.exp(-2 * (x**2 + y**2) / w**2)
beam_spectrum = sp.integrate(sp.exp(-sp.I * q * x) * beam, (x, *whole_line), (y, *whole_line))
ring_on_beam = ring.subs({x: x - x_source, y: -y_source}) * beam.subs({x: x_source, y: y_source})
spread_beam = sp.integrate(ring_on_beam, (x_source, *whole_line), (y_source, *whole_line))
spread_closed = w**2 / (w**2 + 2 * u**2 * t**2) * sp.exp(-2 * x**2 / (w**2 + 2 * u**2 * t**2))
spectrum_closed = sp.pi * w**2 / 2 * sp.exp(-(q**2) * w**2 / 8)
assert sp.simplify(beam_spectrum - spectrum_closed) == 0
assert sp.simplify(spread_beam - spread_closed) == 0

dimensionless = {u: ell * gamma_c, w: waist_ratio * ell}
ballistic_axis = sp.integrate(gamma_c * sp.exp(-gamma_c * t) * spread_closed.subs(x, 0), (t, 0, sp.oo))
diffusion_axis = sp.integrate(gamma_c * q * diffusion_multiplier * spectrum_closed / (2 * sp.pi), (q, 0, sp.oo))
ballistic_axis, diffusion_axis = (sp.simplify(e.subs(dimensionless)) for e in (ballistic_axis, diffusion_axis))
ballistic_axis, diffusion_axis
```

$$
\frac{\gamma_c\,(G\circledast I)(0)}{I(0)} = z \operatorname{f}(z), \quad z = \frac{w}{\sqrt2\,\ell}; \qquad
\frac{\gamma_c\,(G_D\circledast I)(0)}{I(0)} = Y e^{Y}E_1(Y), \quad Y = \frac{w^2}{4\ell^2} .
$$

Diffusion gives less than flight at every waist below, and about two thirds of it at
$w = \ell$:

```{code-cell} python
import mpmath

WAIST_RATIOS = (0.1, 0.3, 1.0, 3.0, 10.0)  # w / ell; narrow to wide beams
SHARE_AT_TRANSPORT_LENGTH = (0.6, 0.7)  # bounds on diffusion / flight at w = ell; table below

z, big_y = waist_ratio / sp.sqrt(2), waist_ratio**2 / 4
auxiliary_f = sp.Ci(z) * sp.sin(z) - (sp.Si(z) - sp.pi / 2) * sp.cos(z)
assert sp.simplify(ballistic_axis - z * auxiliary_f) == 0
assert sp.simplify(diffusion_axis - big_y * sp.exp(big_y) * sp.expint(1, big_y)) == 0

axis_numbers = [sp.lambdify(waist_ratio, e, "mpmath") for e in (ballistic_axis, diffusion_axis)]
shares = {}
print("w/ell   flight   diffusion   diffusion/flight")
for ratio in WAIST_RATIOS:
    flight, diffusion = (float(number(mpmath.mpf(ratio))) for number in axis_numbers)
    shares[ratio] = diffusion / flight
    print(f"{ratio:5.1f}   {flight:6.4f}   {diffusion:9.4f}   {shares[ratio]:16.3f}")
assert all(share < 1 for share in shares.values())
assert SHARE_AT_TRANSPORT_LENGTH[0] < shares[1.0] < SHARE_AT_TRANSPORT_LENGTH[1]
```

When the waist is of the order of $\ell$, the beam probes $q\ell \sim 1$, where
diffusion misses about a third of the response: the transport has to keep the full
$\tilde G(q)$. In {doc}`../explanation/nonlocal` at 150 °C the 2.23 mm waist is of the
order of $\ell$ = 3.03 mm with $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$ and below
$\ell$ = 6.21 mm with the default $\sigma_\mathrm{vc}$; a beam diffusive at that $\ell$
would be several times $\ell$ wide, wider than the 12.7 mm cell radius.

## Check against alkalichi

Compare {func}`~alkalichi.ballistic.kernel` with the closed form that sympy gives for the
$\xi$ integral (a Meijer G function) and {func}`~alkalichi.ballistic.kernel_multiplier`
with the erfc form (exact $1/\gamma_c$ at $q = 0$), both in [mpmath](https://mpmath.org),
down to $r\gamma_c/u = 10^{-10}$ (below, the quadrature of `kernel` loses digits:
$10^{-10}$ relative at $10^{-11}$, far inside the first node of any grid). Their Hankel
transform $2\pi\int_0^\infty G(r)J_0(qr)\,r\,\mathrm{d}r$ ties `kernel` to
`kernel_multiplier`. Then convolve Gaussian beams with $G$ on a {func}`~alkalichi.ballistic.radial_grid`, as
tier 2 does, against the exact profile
$\gamma_c\int_0^\infty e^{-\gamma_c t}\,(\text{spread beam})\,\mathrm{d}t$, integrated by
scipy in $\tau = \gamma_c t$. The Meijer G form of $G$ is

```{code-cell} python
kernel_closed = sp.integrate(kernel_integrand, (xi, 0, sp.oo))
kernel_closed
```

```{code-cell} python
import numpy as np
from scipy import integrate, special

from alkalichi.ballistic import kernel, kernel_multiplier, radial_grid

REFERENCE_DIGITS = 40  # decimal digits of the mpmath closed forms; float64 has 16
RADII = np.logspace(-10, -2, 9)  # m; r gamma / u from 1e-10 for the speeds and rates below to r >> ell
SPEEDS = (1e2, 3e2, 1e3)  # m/s; around the most probable speed u of an alkali vapour
RATES = (1e3, 1e5, 1e7)  # s^-1; around tier 2's gamma_c at 150 C: 4.6e4 by default, R_SE = 9.4e4 with sigma_vc = sigma_SE
WAVENUMBERS = np.logspace(0, 7, 8)  # rad/m; q << 1/ell to q >> 1/ell
GRID_SPEED, GRID_RATE = 3e2, 1e5  # m/s, s^-1; ell = 3 mm, of the order of the reference waist
GRID_POINTS, GRID_REACH = 1024, 30.0  # nodes, radius / ell; error measured 1.1e-5 at reach 20
GRID_WAIST_RATIOS = (0.3, 1.0, 3.0)  # w / ell
PROFILE_REACH = 3.0  # compare the profiles within this many waists of the axis
QUAD_RTOL = 1e-12  # relative accuracy asked of scipy quad for the exact profile
KERNEL_TOLERANCE = 1e-13  # relative; measured 4.8e-15
MULTIPLIER_TOLERANCE = 1e-13  # relative; measured 8.6e-16
GRID_TOLERANCE = 1e-7  # relative; measured 5.1e-9
HANKEL_SCALED_WAVENUMBERS = (0.0, 0.3, 1.0, 3.0)  # q ell, at GRID_SPEED and GRID_RATE
HANKEL_TOLERANCE = 1e-12  # relative; measured 1.8e-14
HANKEL_SUBINTERVALS = 500  # scipy quad limit; above its default 50 for the J_0 oscillations

mpmath.mp.dps = REFERENCE_DIGITS
tau = sp.Symbol("tau", positive=True)
kernel_reference = sp.lambdify((r, u, gamma_c), kernel_closed, "mpmath")
multiplier_reference = sp.lambdify((q, u, gamma_c), multiplier_closed, "mpmath")
profile_integrand = sp.simplify((sp.exp(-tau) * spread_closed).subs(t, tau / gamma_c).subs(u, ell * gamma_c))
profile_number = sp.lambdify((tau, x, w, ell), profile_integrand, "math")

cases = [(mpmath.mpf(speed), mpmath.mpf(rate)) for speed in SPEEDS for rate in RATES]
kernel_error = max(
    abs(kernel(float(radius), float(speed), float(rate)) / kernel_reference(radius, speed, rate) - 1)
    for radius in map(mpmath.mpf, RADII)
    for speed, rate in cases
)
multiplier_error = max(
    abs(float(kernel_multiplier(float(wavenumber), float(speed), float(rate))) / multiplier_reference(wavenumber, speed, rate) - 1)
    for wavenumber in map(mpmath.mpf, WAVENUMBERS)
    for speed, rate in cases
)
assert all(float(kernel_multiplier(0.0, float(speed), float(rate))) == 1 / float(rate) for speed, rate in cases)

transport_length = GRID_SPEED / GRID_RATE


def hankel_integrand(scaled_radius, scaled_wavenumber):
    """2 pi G(r) J_0(q r) r in units of ell^2, at r = scaled_radius ell and q = scaled_wavenumber / ell."""
    radius = scaled_radius * transport_length
    return 2 * np.pi * kernel(radius, GRID_SPEED, GRID_RATE) * special.j0(scaled_wavenumber * scaled_radius) * radius * transport_length


hankel_error = 0.0
for scaled in HANKEL_SCALED_WAVENUMBERS:
    transform = integrate.quad(hankel_integrand, 0, np.inf, args=(scaled,), limit=HANKEL_SUBINTERVALS, epsabs=0, epsrel=QUAD_RTOL)[0]
    hankel_error = max(hankel_error, abs(transform / float(kernel_multiplier(scaled / transport_length, GRID_SPEED, GRID_RATE)) - 1))

grid = radial_grid(GRID_POINTS, GRID_REACH * transport_length)
convolve = grid.convolver(kernel_multiplier(grid.wavenumber(), GRID_SPEED, GRID_RATE))
grid_error = 0.0
for ratio in GRID_WAIST_RATIOS:
    waist = ratio * transport_length
    response = GRID_RATE * np.asarray(convolve(np.exp(-2 * grid.r**2 / waist**2)))
    near = grid.r < PROFILE_REACH * waist
    exact = [integrate.quad(profile_number, 0, np.inf, args=(radius, waist, transport_length), epsabs=0, epsrel=QUAD_RTOL)[0] for radius in grid.r[near]]
    grid_error = max(grid_error, float(np.max(np.abs(response[near] / np.array(exact) - 1))))

assert kernel_error < KERNEL_TOLERANCE
assert multiplier_error < MULTIPLIER_TOLERANCE
assert hankel_error < HANKEL_TOLERANCE
assert grid_error < GRID_TOLERANCE
print(f"largest relative difference: kernel {float(kernel_error):.1e}, multiplier {float(multiplier_error):.1e}, Hankel {hankel_error:.1e}, radial grid {grid_error:.1e}")
```
