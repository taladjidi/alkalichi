---
file_format: mystnb
kernelspec:
  name: python3
---

# Radiation trapping: a second nonlocality, carried by photons

```{code-cell} python
:tags: [remove-cell]
import figstyle
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown

%config InlineBackend.figure_formats = ["svg"]
figstyle.apply()
EMISSION_STYLE = {"Voigt": "-", "Doppler core": "--"}  # linestyle of each emission case, in every plot
```

At 150 °C the cell holds $N$ = 1.0e20 m⁻³ ⁸⁷Rb atoms, about 48 per cubic wavelength of
the D2 line. An atom that the laser excites decays in 26 ns and emits a resonance photon.
Near line centre that photon is absorbed again within a few micrometres. In the line wings
it can cross the whole cell. Each reabsorption excites another atom, which pumps it
exactly as the laser does, and emits again. The excitation therefore spreads through the
vapour as a random walk of photons, with steps from micrometres to centimetres.

{doc}`nonlocal` (tier 2) moves the ground-state populations with the atoms, over the
transport length $\ell$ = 6.21 mm. Radiation trapping is a second transport of the
same kind, carried by photons instead of atoms. Its kernel is different: it has no single
length, and a power-law tail reaches the walls. This page computes it for the working cell
with {mod}`alkalichi.trapping`: a pure ⁸⁷Rb cell of radius $R$ = 12.7 mm
({data}`~alkalichi.constants.CELL_RADIUS`), a 5 W beam of waist $w$ = 2.23 mm, −2.5 GHz
from F = 2 → F′ = 3.

**What this page finds.** The result is a model result, with two emission bounds (Voigt and
Doppler core) and stated assumptions: complete frequency redistribution, an infinite
cylinder with a source uniform along $z$ and absorbing walls, statistical populations of the
excited hyperfine levels, and a uniform bleaching factor. The linear local factor
$f(0) = R_\mathrm{trap}(0)/R_L(0)$, trapped-light pumping over laser pumping on the axis, is
114 (Voigt) to 1430 (Doppler core): of order $10^2$ to $10^3$. Near the entrance window at
5 W, within 1–2 cm where the laser has not yet decayed ($1/\alpha$ = 17 mm), this linear
solution would put more than 2/3 of the atoms in the excited state on the axis, so the lines
bleach; the trapped-light absorption rate per ground-state atom on the axis is then
1.3e7 to 6.9e8 s⁻¹, 100 to 5600 transit rates, in every variant of the source and of the
emission. The tier-1 trapping toggle changes the susceptibility by 10 % at a rate of 0.05 to 2
transit rates, depending on the intensity ({doc}`../how-to/physics-terms`), so near the entrance trapping cannot be neglected. How far it extends is not
settled by this model: at 6 mm from the axis the rate is 3 to 950 transit rates over the
variants, and along $z$ nothing is claimed deeper in the cell. An $(r, z)$ operator with
population-dependent $k$ would settle both.

## The Holstein-Biberman equation

Under **complete frequency redistribution** (CFR), an excited atom forgets the frequency at
which it was excited. It emits with a spectrum $\phi(\nu)$ that does not depend on how it
was excited, in a random direction. A photon of frequency $\nu$ flies a distance $\rho$
with probability density $k(\nu)\,e^{-k(\nu)\rho}$, where $k(\nu)$ is the absorption
coefficient of the vapour. Averaged over the spectrum, the probability to fly farther than
$\rho$ and the density of the point of absorption are

$$
T(\rho) = \int \phi(\nu)\, e^{-k(\nu)\rho}\,\mathrm{d}\nu, \qquad
K(\rho) = -\frac{1}{4\pi\rho^2}\,\frac{\mathrm{d}T}{\mathrm{d}\rho},
\qquad \int K\,\mathrm{d}^3 r = 1 .
$$

The steady-state excited fraction $n(\mathbf r)$ then obeys the Holstein-Biberman equation

$$
n(\mathbf r) = s(\mathbf r) + \int_V K(|\mathbf r - \mathbf r'|)\, n(\mathbf r')\,
\mathrm{d}^3 r',
$$

where $s$ is the excited fraction that the source alone would keep
([Holstein, Phys. Rev. 72, 1212 (1947)](https://doi.org/10.1103/PhysRev.72.1212), in the
notation of [Colbert, PhD thesis, Lehigh (1990), eqs. 2.3.1–2.3.4](https://preserve.lehigh.edu/system/files/derivatives/coverpage/425321.pdf#page=41)).
The equation is linear in $n$ as long as $k(\nu)$ does not depend on $n$; the section
**Dependence on the populations** below lifts that assumption. There is no quenching:
the cell holds no buffer gas, so every excited atom eventually radiates. The trapped
light pumps an atom at $\mathbf r$ at the rate

$$
R_\mathrm{trap}(\mathbf r) = \Gamma \int_V K(|\mathbf r - \mathbf r'|)\, n(\mathbf r')\,
\mathrm{d}^3 r' = \Gamma\,(n - s),
$$

per atom, in s⁻¹; it adds to the laser's excitation rate. With $k$ independent of $n$ it is
the absorption rate per ground-state atom; once $k$ depends on $n$ it is a net rate, and
section **The trapped pumping rate** separates gross and net.

**The source.** The laser excites $R_L = \alpha I/(N\hbar\omega)$ atoms per atom and per
second, with $\alpha$ = 57.5 m⁻¹ the linear absorption coefficient at −2.5 GHz. Only a
share of these excitations emits on the resonance lines ({numref}`fig-trap-source`). For a weakly driven two-level
atom with coherence decay rate $\gamma_\perp$, the coherent part $|\rho_{eg}|^2/\rho_{ee}$
of the excitation is $\Gamma/2\gamma_\perp$: it is re-emitted at the laser frequency
(Rayleigh scattering, absorbed again with $k = \alpha$). The rest, a share
$p = \Gamma_\mathrm{self}/(\Gamma + \Gamma_\mathrm{self})$ with
$\gamma_\perp = (\Gamma + \Gamma_\mathrm{self})/2$, is redistributed onto the line by
self-broadening collisions. The ratio of the two parts is what
[Carlsten, Szöke and Raymer, PRA 15, 1029 (1977)](https://doi.org/10.1103/PhysRevA.15.1029)
measure as the fluorescence to Rayleigh ratio. So $s = p R_L/\Gamma$.

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-trap-source
    caption: |
      Where the laser's excitations go, levels not to scale. The laser at $\omega_L$ (orange)
      drives the atom $\Delta$ below its line, to the dashed virtual level. A share $1 - p$ is
      scattered at the laser frequency (Rayleigh, orange). In the share $p$ a self-broadening
      collision (grey) moves the excitation onto the line, and the atom emits there (green): this
      is the light that is trapped.
---
from cartoons import source_figure

source_figure(
    "$1 - p$: Rayleigh,\nat $\\omega_L$",
    r"$p$: on the line",
    (r"$p = \Gamma_\mathrm{self}/(\Gamma + \Gamma_\mathrm{self})$", r"$s = p R_L/\Gamma$"),
)
plt.show()
```

The Rayleigh light does not leave the cell. From the axis, an isotropic photon of
absorption coefficient $\alpha$ escapes the infinite cylinder with probability
$\mathrm{Ki}_2(\alpha R)$ (next section): $1 - \mathrm{Ki}_2(0.73)$ = 0.62 of it is
absorbed again, at the laser frequency, and splits again with $p$. Summing the generations,
$p_\mathrm{eff} = p/[1 - (1-p)(1 - \mathrm{Ki}_2(\alpha R))]$ = 0.82 instead of 0.63, a
source 1.30 times larger. These re-absorbed excitations are spread over the 17 mm of the
Rayleigh flights, not over the beam, so the factor 1.30 on the beam profile is an upper
variant below, not the reference.

**First generation and CFR.** The laser at −2.5 GHz sits 2.08 GHz below the nearest line
(F = 2 → F′ = 1), 5.7 Doppler half widths ($ku/2\pi$ = 365 MHz), where the absorption is collisional and
Lorentzian: every velocity class absorbs about equally, so the laser selects no class. The
redistributed photons of the first generation therefore come from thermal atoms with
self-broadened emission, which is the CFR profile; the later generations are absorbed in
the Doppler core, where CFR is the usual approximation for a vapour without buffer gas
(see **What is left out**).

## The spectrum

{func}`~alkalichi.trapping.absorption_spectrum` takes $k(\nu) = (2\pi/\lambda)\,
\mathrm{Im}\,\chi(\nu)$ from the linear susceptibility of the package
({doc}`doppler`, thermal populations): a uniform grid of a quarter of the homogeneous
width over the Doppler core, and log-spaced wing points out to ±1 THz.
Two emission spectra bracket the real one:

- **Voigt**: $\phi \propto k$ ({func}`~alkalichi.trapping.voigt_emission`), Kirchhoff's
  relation for a vapour in which collisions randomise the excited atom's frequency over
  the whole line, Lorentzian wings included.
- **Doppler core**: each hyperfine line a Gaussian of the Doppler width, without
  homogeneous wings ({func}`~alkalichi.trapping.doppler_emission`). This is Holstein's
  Doppler limit; [Huennekens and Colbert, JQSRT 41, 439 (1989)](https://www.lehigh.edu/~jph7/website/Publications/OnRadiativeTransport.pdf)
  advise ignoring natural broadening in the trapping integrals.

The natural wings of a free atom are coherent scattering in its frame, so they are emitted
only after a redistributing collision: the Voigt case overstates the wing emission and the
Doppler case removes it. The absorption $k(\nu)$ is the same in both.

```{code-cell} python
import math

from alkalichi import trapping
from alkalichi.ballistic import radial_grid
from alkalichi.basis import build_basis
from alkalichi.constants import CELL_RADIUS, HBAR, SPIN_EXCHANGE_CROSS_SECTION, VELOCITY_CHANGING_CROSS_SECTION
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import collision_rates

TEMPERATURE, WAIST, POWER, DETUNING = 273.15 + 150.0, 2.23e-3, 5.0, -2.5e9  # K, m, W, Hz

basis = build_basis("Rb87", ("D2",), "hyperfine")
sup = build_superoperators(basis)
rates = collision_rates(basis, "D2", TEMPERATURE, WAIST)
spectrum = trapping.absorption_spectrum(basis, sup, "D2", rates)
emissions = {
    "Voigt": trapping.voigt_emission(spectrum),
    "Doppler core": trapping.doppler_emission(spectrum, basis, "D2", rates),
}
```

```{code-cell} python
:tags: [remove-input]
wavelength = basis.wavelength["D2"]
density, gamma = float(rates.density), basis.decay_rate["D2"]
alpha = float(np.interp(DETUNING, spectrum.detuning, spectrum.absorption))
mean_k = {name: phi @ spectrum.absorption for name, phi in emissions.items()}

ABSORPTION_LW = 2.8  # pt, k drawn wide under the Voigt phi that follows it
fig, ax = plt.subplots(layout="constrained")
ax.semilogy(spectrum.detuning / 1e9, spectrum.absorption, color=figstyle.DOPPLER_COLOUR, lw=ABSORPTION_LW, label="$k(\\nu)$")
for name, phi in emissions.items():
    profile = phi / spectrum.weight
    ax.semilogy(spectrum.detuning / 1e9, profile * spectrum.absorption.max() / profile.max(), EMISSION_STYLE[name],
                color=figstyle.FLUORESCENCE_COLOUR, label=f"$\\phi$, {name} (scaled to peak $k$)")
ax.axvline(DETUNING / 1e9, color=figstyle.PUMP_COLOUR, lw=1.0, label="laser")
ax.set(xlim=(-8, 15), ylim=(1e-1, 1e6), xlabel=f"detuning $\\nu$ from F = 2 → F{figstyle.PRIME} = 3 (GHz)",
       ylabel="absorption $k$ (m$^{-1}$)")
fig.legend(loc="outside lower center", ncols=2)
plt.show()

Markdown(
    "| quantity | value |\n|---|---|\n"
    f"| atoms per $\\lambda^3$ | {density * wavelength**3:.1f} |\n"
    f"| peak $k$, its absorption length | {spectrum.absorption.max():.3g} m⁻¹, {1e6 / spectrum.absorption.max():.2f} µm |\n"
    f"| $k$ at the laser, $\\alpha$ | {alpha:.1f} m⁻¹ |\n"
    + "".join(f"| $\\langle k \\rangle = \\int \\phi k$, {name} | {k:.3g} m⁻¹ |\n" for name, k in mean_k.items())
)
```

The orange line marks the laser. The F = 2 lines (left group) are stronger than the F = 1
lines by the thermal populations 5/8 against 3/8.

## The kernel and its heavy tail

For a single Lorentzian line, $k(x) = k_0/(1+x^2)$ and $\phi(x) = 1/\pi(1+x^2)$ in units
of the half width. With $x = \tan u$, $\mathrm{d}x/(1+x^2) = \mathrm{d}u$ and
$1/(1+x^2) = (1 + \cos 2u)/2$, so with $a = k_0\rho$

$$
T(\rho) = \frac1\pi\int_{-\pi/2}^{\pi/2} e^{-a(1+\cos 2u)/2}\,\mathrm{d}u
= e^{-a/2}\, I_0\!\left(\frac a2\right),
$$

by the integral form [DLMF 10.32.1](https://dlmf.nist.gov/10.32.E1) of $I_0$. Its large
argument form [DLMF 10.40.1](https://dlmf.nist.gov/10.40.E1) gives
$T \simeq (\pi k_0\rho)^{-1/2}\,[1 + 1/(4a) + \dots]$, Holstein's impact result
([Colbert, eq. 2.3.9b](https://preserve.lehigh.edu/system/files/derivatives/coverpage/425321.pdf#page=43)).
For a Gaussian line, $T \simeq [k_0\rho\,(\pi \ln k_0\rho)^{1/2}]^{-1}$ (eq. 2.3.9a
there). Both decay as powers of $\rho$, not exponentially: the photons that escape the
line core are the ones that fly far, and the farther they fly the more likely they are to
be in the far wing, where nothing stops them. The flight-length density $-\mathrm{d}T/
\mathrm{d}\rho$ falls as $\rho^{-3/2}$ (Lorentz) or $\rho^{-2}$ (Doppler): Lévy flights
with no finite mean or variance
([Chevrollier, arXiv:1311.0253, eqs. 14 and 18](https://arxiv.org/abs/1311.0253)).
`tests/test_trapping.py` checks {func}`~alkalichi.trapping.transmission` against both forms.

**Reduction to the transverse plane.** The cell is long (20 cm) compared to its radius, and
the source is a beam along $z$. Take the medium infinite along $z$ and the source uniform
along $z$: a slab at height $z$ then receives the same light as every other slab, and only
the transverse distance $s$ between emitter and absorber matters. A photon emitted at an
elevation $\psi$ above the transverse plane covers a transverse distance $s$ after a path
$\rho = s/\cos\psi$. Isotropic emission gives $\psi$ the density $\cos\psi/2$ on
$(-\pi/2, \pi/2)$, so the probability that the transverse flight exceeds $s$ is

$$
T_\perp(s) = \int_0^{\pi/2} \cos\psi\; T\!\left(\frac{s}{\cos\psi}\right)\mathrm{d}\psi
= \int \phi(\nu)\, \mathrm{Ki}_2\big(k(\nu)\, s\big)\,\mathrm{d}\nu,
\qquad \mathrm{Ki}_n(x) = \int_0^{\pi/2} \cos^{n-1}\theta\; e^{-x/\cos\theta}\,\mathrm{d}\theta,
$$

with the Bickley-Naylor functions $\mathrm{Ki}_n$
([Abramowitz and Stegun, p. 483, eqs. 11.2.8–11.2.13](https://personal.math.ubc.ca/~cbm/aands/page_483.htm),
there in the form $\int_0^\infty e^{-x\cosh t}\cosh^{-n} t\,\mathrm{d}t$, the same integral with
$\cosh t = 1/\cos\theta$). Because $\mathrm{Ki}_3' = -\mathrm{Ki}_2$ (eq. 11.2.8) and
$\mathrm{Ki}_3(0) = \pi/4$ (eq. 11.2.13), the integral of $T_\perp$ along a line, which the
cylinder operator below needs, is closed:

$$
S(s) = \int_0^s T_\perp = \int \phi(\nu)\,\frac{\pi/4 - \mathrm{Ki}_3(k(\nu)\,s)}{k(\nu)}
\,\mathrm{d}\nu .
$$

{func}`~alkalichi.trapping.transverse_transmission` and
{func}`~alkalichi.trapping.flight_integral` evaluate these. The figure shows $T_\perp(s)$
for the two emission spectra. For comparison, it also shows the share of the atoms'
ballistic kernel ({doc}`nonlocal`) beyond $s$: an atom flies a transverse distance
$s$ before its next velocity-changing collision with probability
$2\int_0^\infty \xi\, e^{-\xi^2 - \gamma_c s/(u\xi)}\,\mathrm{d}\xi$, from the kernel
$G(r)$ there. It shows the exponential kernel $U \propto e^{-r/\sigma}$, $\sigma$ = 70 µm,
that [Azam et al., arXiv:2103.06637](https://arxiv.org/pdf/2103.06637#page=5) fit to their
160 °C data, with share $(1 + s/\sigma)\,e^{-s/\sigma}$ beyond $s$
(their kernel is defined below their eq. 1). They note that this range is ten times the
ballistic one and that its origin is unknown.

```{code-cell} python
:tags: [remove-input]
SPEED = math.sqrt(2 * 1.380649e-23 * TEMPERATURE / basis.mass)  # m/s, most probable speed u
SIGMA_AZAM = 70e-6  # m, Azam et al. 2021, p. 5
RANGES = (1e-4, 1e-3, 1e-2)  # m

def ballistic_share(s, rate):
    xi = np.linspace(1e-6, 8.0, 4001)
    return np.trapezoid(2 * xi * np.exp(-xi**2 - rate * np.multiply.outer(s, 1 / xi) / SPEED), xi, axis=-1)

def azam_share(s):
    return (1 + s / SIGMA_AZAM) * np.exp(-s / SIGMA_AZAM)

collision = float(rates.ground_relaxation) * VELOCITY_CHANGING_CROSS_SECTION / SPIN_EXCHANGE_CROSS_SECTION  # gamma_c, s^-1
grid = np.geomspace(1e-7, 2e-2, 300)
fig, ax = plt.subplots(layout="constrained")
shares = {}
for name, phi in emissions.items():
    t = trapping.transverse_transmission(grid, spectrum.absorption, phi)
    ax.loglog(1e3 * grid, t, EMISSION_STYLE[name], color=figstyle.FLUORESCENCE_COLOUR, label=f"photons, {name}")
    shares[name] = trapping.transverse_transmission(np.array(RANGES), spectrum.absorption, phi)
    shares[name + " median (µm)"] = 1e6 * np.interp(0.5, t[::-1], grid[::-1])
ax.loglog(1e3 * grid, ballistic_share(grid, collision), color=figstyle.ATOM_COLOUR, label=f"atoms, ballistic ($\\ell$ = {1e3 * SPEED / collision:.2f} mm)")
ax.loglog(1e3 * grid, azam_share(grid), ":", color=figstyle.GUIDE_COLOUR, label="Azam et al., $\\sigma$ = 70 µm")
ax.set(ylim=(1e-4, 1.1), xlabel="transverse distance $s$ (mm)", ylabel="share beyond $s$")
ax.legend(loc="lower left")
plt.show()

rows = [(name, shares[name], f"{shares[name + ' median (µm)']:.2f}") for name in emissions]
rows += [("atoms, ballistic", ballistic_share(np.array(RANGES), collision), "—"),
         ("Azam et al. exponential", azam_share(np.array(RANGES)), f"{1e6 * 1.678 * SIGMA_AZAM:.0f}")]
Markdown(
    "| kernel | beyond 100 µm | beyond 1 mm | beyond 1 cm | median (µm) |\n|---|---|---|---|---|\n"
    + "".join(f"| {name} | {v[0]:.3g} | {v[1]:.3g} | {v[2]:.3g} | {m} |\n" for name, v, m in rows)
)
```

Half of the photons land within about 6 µm of their emitter, the absorption length at line
centre: the core of the photon kernel is ten times shorter than the 70 µm of Azam et al.
and a thousand times shorter than the atoms' transport length. Its tail is heavy, though: a
few percent of the photons fly beyond 100 µm, and in the Voigt case 0.2 % fly beyond 1 cm,
where the exponential kernel has nothing left. The local slope $\mathrm{d}\ln T_\perp/
\mathrm{d}\ln s$ is −0.43 at 1 mm for Voigt emission, close to the Lorentz value −1/2, and
−1.5 for the Doppler core (record script). A single flight is therefore almost local. But an
excitation is re-emitted hundreds to tens of thousands of times before it escapes (next
section), and the rare long flights carry it to the walls ({numref}`fig-trap-walk`).

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-trap-walk
    caption: |
      One photon path from the axis to the wall for each emission spectrum, in the cell section
      (beam shaded, $w$ dashed): the emitter (disc, a marker, not to scale) and the flights
      (green), to scale. Each flight has the transverse length distribution $T_\perp(s)$ above
      and a random direction, as in the transverse problem below. Each panel draws one random
      path, not a typical one: its number of absorptions is not the mean scattering count of
      the next section. Most flights are a few µm long and merge into small tangles; a few long
      ones carry the excitation to the wall.
---
from cartoons import walk_figure

WALK_SEED = 1  # random flights of the drawn paths
WALK_FLIGHTS = 10**6  # flights drawn per path, more than any drawn path uses
WALK_GRID = np.geomspace(1e-7, 2 * CELL_RADIUS, 400)  # m; T_perp(2R) and beyond: the photon leaves the cell
MM_PER_M = 1e3


def photon_walk(phi, rng):
    """One path from the axis: emitter, points of absorption, end of the escaping flight (m)."""
    survival = trapping.transverse_transmission(WALK_GRID, spectrum.absorption, phi)
    assert np.all(np.diff(survival) < 0)  # decreasing, so that it can be inverted
    flights = np.interp(rng.uniform(size=WALK_FLIGHTS), survival[::-1], WALK_GRID[::-1])
    angle = rng.uniform(0.0, 2 * np.pi, WALK_FLIGHTS)
    points = np.cumsum(flights[:, None] * np.column_stack([np.cos(angle), np.sin(angle)]), axis=0)
    out = np.flatnonzero(np.hypot(*points.T) >= CELL_RADIUS)
    if out.size == 0:
        raise RuntimeError("the drawn photon did not reach the wall; raise WALK_FLIGHTS")
    else:
        return np.vstack([np.zeros(2), points[: out[0] + 1]])


rng = np.random.default_rng(WALK_SEED)
paths = {}
for name, phi in emissions.items():
    path = photon_walk(phi, rng)
    paths[name] = MM_PER_M * path
walk_figure(paths, MM_PER_M * WAIST, MM_PER_M * CELL_RADIUS)
plt.show()
```

## The cylinder operator

{func}`~alkalichi.trapping.cylinder_operator` discretises the transverse problem by
collision probabilities, a standard method of neutron transport ({numref}`fig-trap-operator`). The cell is cut into annuli
centred on the nodes of {func}`~alkalichi.ballistic.radial_grid`, with boundaries halfway
between nodes, at 0 and at the wall. Straight lines at impact parameter $y$ cross the annuli;
along a line, the probability that a photon born uniformly in one segment is absorbed in
another is a second difference of $S$, the self term is $L - S(L)$ for a segment of length
$L$, and the photons that reach the end of the line hit the wall, which absorbs them
(no reflection). Integrating over $y$ with a few Gauss points per annulus gives the
transfer matrix $P_{ab}$, the probability that a photon born in annulus $a$ is absorbed in
annulus $b$, and the escape probability $1 - \sum_b P_{ab}$. The areas are computed with the
same quadrature as the lines, so photons are conserved and
$A_a P_{ab} = A_b P_{ba}$ (reciprocity) to rounding; the tests check both. The steady
state is $n = s + M n$ with $M_{ba} = A_a P_{ab}/A_b$
({func}`~alkalichi.trapping.holstein_solve`), and $R_\mathrm{trap} = \Gamma M n$
({func}`~alkalichi.trapping.reabsorbed`).

The operator also takes a scale $b_a$ of the absorption per annulus, $k(r, \nu) = b(r)\,k(\nu)$
(argument `scale`). The optical depth along a line is then $k$ times the $b$-weighted
length, so the same $S$ applies to the weighted positions; photons are still conserved, and
reciprocity becomes $A_a b_a P_{ab} = A_b b_b P_{ba}$.

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-trap-operator
    caption: |
      The collision probabilities in a quarter of the cell section: the axis is the lower left
      corner, the wall the thick arc. The annulus boundaries (dashed) are to scale for a few
      nodes of {func}`~alkalichi.ballistic.radial_grid` (dots) instead of 128 or 256; the atoms
      and the photon flights (green) are schematic. A photon emitted in annulus $a$ (light blue)
      is absorbed in annulus $b$ (light grey) with probability $P_{ab}$, or in another annulus
      (here $a$ itself), or reaches the wall, which absorbs it: it escapes with probability
      $1 - \sum_b P_{ab}$. With $A_a$ the area of annulus $a$, reciprocity reads
      $A_a P_{ab} = A_b P_{ba}$.
---
from cartoons import operator_figure

SKETCH_NODES = 5  # annuli of the sketch
SKETCH_PAIR = (2, 4)  # emitting and absorbing annulus of the drawn photon

nodes = radial_grid(SKETCH_NODES, CELL_RADIUS).r / CELL_RADIUS
bounds = np.concatenate([[0.0], (nodes[1:] + nodes[:-1]) / 2, [1.0]])  # as in trapping.cylinder_operator
operator_figure(bounds, nodes, SKETCH_PAIR, ("$a$", "$b$"), ("$P_{ab}$", "escape"))
plt.show()
```

The tests check the operator against three limits:

- **Holstein's escape factors.** The escape factor $g = 1 - \lambda_\mathrm{max}(P)$
  ({func}`~alkalichi.trapping.escape_factor`) is the decay rate of the slowest mode in
  units of $\Gamma$. For an optically thick infinite cylinder,
  $g = 1.60/\{k_0R\,[\pi\ln(k_0R)]^{1/2}\}$ for a pure Gaussian line of peak $k_0$ and
  $g = 1.115\,(\pi k_p R)^{-1/2}$ for a pure Lorentzian line of peak $k_p$
  ([Huennekens and Gallagher, PRA 28, 238 (1983), eqs. 8b and 9b](https://www.lehigh.edu/~jph7/website/Publications/RadiationDiffusion.pdf#page=3)).
  The operator matches them within 0.7 % (Lorentz) and 2 % (Doppler) at $k_0R = k_pR = 10^4$,
  and the difference shrinks as the depth grows, as expected of asymptotic forms.
- **The thin limit.** For $kR \ll 1$, a photon from radius $r$ is absorbed with
  probability $\langle k\rangle$ times its mean path to the wall. In direction
  $(\varphi, \psi)$ the transverse path is $d(\varphi) = \sqrt{R^2 - r^2\sin^2\varphi}
  - r\cos\varphi$ and the path is $d/\cos\psi$; averaging $1/\cos\psi$ with the weight
  $\cos\psi/2$ gives $\pi/2$, and averaging $d$ over $\varphi$ gives $(2/\pi)\,R\,
  E(r^2/R^2)$, with $E(m)$ the complete elliptic integral of parameter $m$
  ([DLMF 19.2.8](https://dlmf.nist.gov/19.2.E8)). So the absorbed share is
  $\langle k\rangle R\,E(r^2/R^2)$, $\langle k\rangle R\,\pi/2$ on the axis.
- **A uniform source.** The escape of a uniform source is a single integral of $S$ over
  chords, which the operator reproduces to 3e-6.

The solution converges as $1/n$ in the number of nodes $n$, not faster: the heavy tail makes
$M$ act like a fractional Laplacian, whose discretisation error is first order. The page
uses $n$ = 128 and 256 and extrapolates $2 x_{256} - x_{128}$ (Richardson); the record script
[`trapping_profile.py`](https://github.com/taladjidi/alkalichi/blob/92a028d3eca91038a8325dd58dfa97218538e77a/docs/research/checks/trapping_profile.py)
uses 256 and 512.

## Escape and scatterings at the working point

```{code-cell} python
:tags: [remove-input]
NODES = (128, 256)
p_redist = float(rates.self_broadening) / (gamma + float(rates.self_broadening))
omega = 2 * math.pi * 299792458.0 / wavelength
excite0 = alpha * 2 * POWER / (math.pi * WAIST**2) / (density * HBAR * omega)  # R_L on axis, s^-1
results = {}
for name, phi in emissions.items():
    for nodes in NODES:
        radius = radial_grid(nodes, CELL_RADIUS).r
        source = p_redist * excite0 / gamma * np.exp(-2 * radius**2 / WAIST**2)
        op = trapping.cylinder_operator(radius, CELL_RADIUS, spectrum.absorption, phi)
        n = trapping.holstein_solve(op, source)
        results[name, nodes] = dict(
            radius=radius, source=source, n=n, g=trapping.escape_factor(op),
            escape=op.escape[0], count=trapping.scattering_count(op)[0],
            first=gamma * trapping.reabsorbed(op, source), total=gamma * trapping.reabsorbed(op, n))

def richardson(name, key, radius=None):
    """2 x(256) - x(128); at a radius for the profiles, else the scalar."""
    coarse, fine = (results[name, nodes] for nodes in NODES)
    if radius is None:
        return 2 * fine[key] - coarse[key]
    else:
        return 2 * np.interp(radius, fine["radius"], fine[key]) - np.interp(radius, coarse["radius"], coarse[key])

Markdown(
    "| emission | $g$ | first-flight escape from the axis | scatterings from the axis | $n(0)/s(0)$ |\n|---|---|---|---|---|\n"
    + "".join(
        f"| {name} | {richardson(name, 'g'):.3g} | {results[name, NODES[1]]['escape']:.3g} | "
        f"{richardson(name, 'count'):.3g} | {results[name, NODES[1]]['n'][0] / results[name, NODES[1]]['source'][0]:.3g} |\n"
        for name in emissions)
)
```

The record script, with 256 and 512 nodes, gives the same picture
(Richardson values):

| emission | $g$ | first-flight escape from the axis | scatterings from the axis | $n(0)/s(0)$ |
|---|---|---|---|---|
| Voigt | 2.33e-3 | 1.80e-3 | 495 | 179 |
| Doppler core | 5.4e-5 | 2.7e-6 | 2.6e4 | 2.2e3 |

A photon born on the axis is reabsorbed 495 times (Voigt) to 26 000 times (Doppler core)
before it leaves the cell. The slowest mode decays at $g\Gamma$: in 11 µs (Voigt) to 0.5 ms
(Doppler core) instead of 26 ns. Both are far from the optically thin limit.

**Which Holstein regime.** The line is neither of Holstein's two limits, and the two
emission cases are bounds, not regimes:

- The Voigt parameter is $a$ = 0.0226 (total homogeneous width; 0.0083 natural only) and
  the line-centre depth $k_0R$ = 1972, so $k_0Ra$ = 44.6. Holstein's Doppler formula needs
  the Lorentzian wings of the absorption to be negligible where the escaping photons are,
  $k_0 R a < 1$ ([Huennekens and Gallagher, eq. 11](https://www.lehigh.edu/~jph7/website/Publications/RadiationDiffusion.pdf#page=4)).
  Here they are not: the Lorentzian absorption wings stop the photons that a Gaussian line
  would emit in its own wings. That is why the Doppler-core $g$, 5.4e-5, is three times
  below Holstein's Gaussian-line value 1.66e-4 at $k_0R$ = 1972. The Doppler-core case is
  a **wing-free lower bound** on $g$: the real emission has some wings, and every wing
  photon escapes more easily.
- The Lorentz formula uses the peak $k_p = \int k\,\mathrm{d}\nu/(\pi\,\Delta\nu_{1/2})$
  of a Lorentzian of the same area and half width $\Delta\nu_{1/2}$ = 8.24 MHz, not
  $k_0$: $k_p R$ = 9.1e4. With the whole line as one Lorentzian $g$ = 2.1e-3; with the two
  hyperfine groups (62.5 % and 37.5 % of the strength) trapping independently,
  $g$ = 2.9e-3. The Voigt result 2.33e-3 lies in this bracket. Inserting $k_0R$ instead
  would give 1.4e-2.
- Collisional broadening makes CFR good in the Lorentzian wings when
  $\Gamma_\mathrm{Br}/(\Gamma_\mathrm{Br} + \Gamma_N) > 0.7$ (eq. 10 there); here it is
  10.4/(10.4 + 6.07) = 0.63. The wing emission of the Voigt case is therefore an upper
  bound: about a third of the wing photons are natural, coherently scattered, and keep the
  frequency at which they were absorbed.
- The photons that escape are those beyond about $\Delta\nu_{1/2}\sqrt{k_pR}$ = 2.5 GHz
  from line centre, so $g$ in the Voigt case is set by emission 2.5 GHz and more from the
  lines. The impact approximation, which gives the Lorentzian self-broadened wing, is
  marginal there: the inverse collision time $\bar v/2\pi r_W$ with the Weisskopf radius
  $r_W = [\Gamma_\mathrm{self}/(\pi N \bar v)]^{1/2}$ = 25 nm is 2.0 GHz, and beyond it
  the quasi-static wing takes over, with a different shape.
- The excited hyperfine levels F′ are taken as statistically populated, but F′ = 3 decays
  only to F = 2. If trapping on the F = 2 → F′ = 3 line dominates, the emission leans to the
  F = 2 group more than the thermal weights say, which changes $g$; by a rough estimate
  +30 % to +50 %, not computed. This is an open assumption.

## The trapped pumping rate

```{code-cell} python
:tags: [remove-input]
transit, spin_exchange = float(rates.transit), float(rates.ground_relaxation)
FIRST_ALPHA = 0.5  # the first reabsorption is drawn lighter than the whole R_trap
RATE_LIMITS = (1e2, 1e10)  # s^-1, y range; the highest rate, R_trap on the axis (Doppler core, table below), is 2.05e9
fig, ax = plt.subplots(layout="constrained")
for name in emissions:
    row = results[name, NODES[1]]
    ax.semilogy(1e3 * row["radius"], row["total"], EMISSION_STYLE[name], color=figstyle.FLUORESCENCE_COLOUR,
                label=f"$R_\\mathrm{{trap}}$, {name}")
    ax.semilogy(1e3 * row["radius"], row["first"], EMISSION_STYLE[name], color=figstyle.FLUORESCENCE_COLOUR,
                alpha=FIRST_ALPHA, label=f"first reabsorption, {name}")
ax.semilogy(1e3 * row["radius"], excite0 * np.exp(-2 * row["radius"]**2 / WAIST**2), ":", color=figstyle.PUMP_COLOUR,
            label="laser, $R_L$")
ax.axhline(transit, color=figstyle.GUIDE_COLOUR, lw=0.8, label="transit, $\\Gamma_t$")
ax.axhline(spin_exchange, color=figstyle.GUIDE_COLOUR, lw=0.8, ls="--", label="spin exchange, $R_\\mathrm{SE}$")
ax.set(xlabel="radius $r$ (mm)", ylabel="rate per atom (s$^{-1}$)", ylim=RATE_LIMITS)
fig.legend(loc="outside lower center", ncols=3)
plt.show()

Markdown(
    "| quantity | Voigt | Doppler core |\n|---|---|---|\n"
    f"| $R_L(0) = \\alpha I_0/N\\hbar\\omega$ (s⁻¹) | {excite0:.3g} | {excite0:.3g} |\n"
    + "| $R_\\mathrm{trap}(0)$ (s⁻¹), linear | "
    + " | ".join(f"{richardson(name, 'total', 0.0):.3g}" for name in emissions) + " |\n"
    + "| $f(0) = R_\\mathrm{trap}(0)/R_L(0)$, linear | "
    + " | ".join(f"{richardson(name, 'total', 0.0) / excite0:.3g}" for name in emissions) + " |\n"
    + "| $R_\\mathrm{trap}$ at 6 mm (s⁻¹), linear | "
    + " | ".join(f"{richardson(name, 'total', 6e-3):.3g}" for name in emissions) + " |\n"
    + "| excited fraction $n(0)$, linear | "
    + " | ".join(f"{richardson(name, 'n', 0.0):.3g}" for name in emissions) + " |\n"
    f"| transit rate $\\Gamma_t$, spin exchange $R_\\mathrm{{SE}}$ (s⁻¹) | {transit:.3g} | {spin_exchange:.3g} |\n"
)
```

The grey lines mark the transit rate (solid) and the spin-exchange rate (dashed).

$R_\mathrm{trap}$ splits into the **first reabsorption** of the laser-excited atoms'
photons, $\Gamma M s$ (dashed), and **multiple scattering**, the rest. The first
reabsorption alone gives 0.63 $R_L$ on the axis, about $p$, because almost no photon escapes
in one flight; it follows the beam profile. Multiple scattering adds a hundred to a thousand
times more and spreads it to the wall.

**The linear model fails at 5 W, near the entrance.** The linear solution has an excited
fraction $n(0)$ of 4.3 (Voigt) and 54 (Doppler core) on the axis (table above), while a line is transparent
at $n$ = 2/3 (section **Dependence on the populations**). For the Doppler-core bound this is
robust: the margin is a factor 80, and no plausible change of the source removes it. For the
Voigt bound it is marginal: the margin is 6.5, the laser's own saturation takes a factor 2
(tier 1 gives $\mathrm{Im}\,\chi(I_0)/\mathrm{Im}\,\chi(0)$ = 0.50 at this waist), and
the decay of the source along $z$ over 17 mm, comparable to $R$, takes a further factor
that the 2D model cannot give. Either way the statement concerns the entrance region only.

**Gross and net rates.** $k$ already counts stimulated emission. With an excited fraction
$n_e$ and the absorption and stimulated-emission rates of the trapping term ({doc}`obe`,
radiation trapping), the net rate per atom is
$\Gamma M n = R_\mathrm{trap}\,[1 - (1 + g_g/g_e)\,n_e] = R_\mathrm{trap}(1 - \tfrac32 n_e)$
on D2. The pumping rate of the ground states, the quantity of a local `Rates.trapping`, is
the **gross** rate $R_\mathrm{trap}$ per ground-state atom. In the linear solution
$n_e \to 0$ and the two coincide.

**Bleached variants.** The record script estimates the bleached state by scaling $k$
uniformly, $k \to b\,k$, with $b = 1 - \tfrac32 n(0)$ solved for self-consistency on the
axis. The model photon flux times the unbleached $k$ is then
$R_\mathrm{trap} = R_\mathrm{net}/b$, which is $R_\mathrm{net}/(1 - \tfrac32 n(0))$ on
the axis. The source is uncertain, so the script runs it at 1.30 (Rayleigh re-absorption,
section **The Holstein-Biberman equation**), 1, 0.5 (tier-1 saturation), 0.25 and 0.1 times
$p R_L/\Gamma$, each with the source fixed or bleached like $k$ (the laser absorption
also falls as $n$ grows), for both emission bounds, at 128 nodes. Ranges over these 20
variants:

| bleached variants, near the entrance | Voigt | Doppler core |
|---|---|---|
| $b$ | 0.046–0.67 | 0.034–0.38 |
| $n(0)$ | 0.22–0.64 | 0.41–0.64 |
| net $R_\mathrm{net}(0) = \Gamma M n$ (s⁻¹) | 8.4e6–2.3e7 | 1.6e7–2.3e7 |
| gross $R_\mathrm{trap}(0) = R_\mathrm{net}(0)/b$ (s⁻¹) | 1.3e7–5.1e8 | 4.1e7–6.9e8 |
| $R_\mathrm{trap}(0)$ / transit rate | 100–4100 | 340–5600 |
| net $R_\mathrm{net}$ at 6 mm (s⁻¹) | 2.8e5–2.0e6 | 3.4e6–4.0e6 |
| gross $R_\mathrm{net}/b$ at 6 mm (s⁻¹) | 4.2e5–4.5e7 | 8.9e6–1.2e8 |
| at 6 mm / transit rate, net to gross | 2.3–370 | 28–950 |

The net rate on the axis stays close to $\Gamma \cdot \tfrac23$ = 2.5e7 s⁻¹ wherever the
axis is near transparency, so it hardly depends on the variant; the gross rate is the net
rate divided by the small $b$ and spreads over a factor 50. At 6 mm the uniform $b$ is wrong:
the local $n$ there is small, so the true net and gross rates nearly coincide, but the model
bleaches the whole cross section like the axis, which lets too much light through. The true
rate at 6 mm lies somewhere between the model's net and gross values, and the table gives
both. In every variant the gross rate on the axis is at least a hundred transit rates
(1.22e5 s⁻¹) and spin-exchange rates (9.39e4 s⁻¹).

## Coupling of slabs along $z$

A single flight hardly couples slabs: of the photons that an emitter on the axis sends into
the vapour, 3e-4 (Voigt) and less than 1e-4 (Doppler core) are absorbed more than 1 cm away
along $z$ (record script). Multiple scattering does couple them. The walk is isotropic, so
an excitation spreads along $z$ about as far as it spreads to the wall, over centimetres,
while the laser source decays over $1/\alpha$ = 17 mm (more where the line saturates). The
z-uniform model replaces the source at depth $z$ by its local value, which is right only if
the source changes little over the cell radius. Here it changes by a factor $e$ over 1.4 $R$,
and the entrance window, which lets photons out, lowers the trapping near it. The error of the
2D model on $R_\mathrm{trap}$ is therefore of order one near the entrance and smaller deeper
in; it is not quantified here. An $(r, z)$ version of the collision-probability operator, with
the same flight tables, would quantify it.

The numbers of this page therefore hold within 1–2 cm of the entrance window, where the
source is close to its entrance value: the laser decays over $1/\alpha$ = 17 mm, longer
where the bleached line absorbs less. Nothing is claimed deeper in the cell, where the source
is weaker, the lines bleach less, and the trapped light of the entrance region arrives
through multiple scattering along $z$.

## Dependence on the populations

$k(\nu)$ is proportional to the populations of the levels that absorb at $\nu$. For one
line, $k \propto N_g - (g_g/g_e) N_e$, with $g_g$ = 8 and $g_e$ = 16 the degeneracies of
5S₁/₂ and 5P₃/₂ (stimulated emission). With an excited fraction $n$ and the rest in the ground state,
$k \propto 1 - \tfrac32 n$: the line is transparent at $n = 2/3$. The kernel therefore
depends on the solution, and the Holstein equation is nonlinear as soon as $n$ is not small.
Two effects follow:

- **Bleaching.** Where trapping drives $n$ up, $k$ drops, photons escape more easily, and
  $n$ stops growing. The linear solution above ignores this; the record script estimates
  it with a uniform factor $k \to b\,k$, $b = 1 - \tfrac32 n(0)$, solved for
  self-consistency on the axis (previous section). This overstates the bleaching off axis,
  where $n$ is lower, which lets too much light escape. The section "Fed back into tier 1"
  replaces it by a local factor per component, $b_F(r) = a_F(r)/p_{\mathrm{th},F}$.
- **Hyperfine optical pumping.** The laser at −2.5 GHz pumps atoms out of F = 2 into F = 1
  ({doc}`nonlocal`). This lowers $k$ on the F = 2 lines and raises it on the F = 1 lines,
  so the trapped light shifts towards the F = 2 lines, which then trap less, and its
  pumping acts partly as a repumper back into F = 2, over centimetres. The trapped light
  is isotropic and nearly unpolarised, so it also randomises the Zeeman populations that
  the laser aligns.

A model that keeps both effects needs $k(\nu)$ per ground population and the trapped
pumping per line; it is the same transport problem as tier 2 with a photon kernel next to
the atom kernel.

## The local limit

A local trapping rate, such as `Rates.trapping` in tier 1, is the limit of a kernel much
narrower than everything it acts on: the trapped light at $\mathbf r$ then depends only on
the excitation at $\mathbf r$, $n = s/g_\mathrm{loc}$. One flight here is local (97–98 % of the
photons land within 100 µm), but the steady state is not: the trapped excitation fills the
cell, and the rate at 6 mm, where the laser intensity is $e^{-14.5}$ of its peak, is
3–22 % of its value on the axis in the bleached variants. A local rate must therefore
come from a solve of this kind, the gross $R_\mathrm{trap}(r)$ per ground-state atom in s⁻¹
(not the net $\Gamma M n$), not from the local intensity. Its size decides whether it
matters: the tier-1 toggle moves the susceptibility by 10 % at a rate of 0.05 to 2 transit
rates, and near the entrance the trapped rate on the axis is a hundred times that or more.
Three more facts matter for its use:

- the F = 1 and F = 2 components of the trapped light are 6.8 GHz apart and each is
  re-absorbed only by atoms of its own ground F, so tier 1 takes one rate per F
  (`Rates.trapping`, {doc}`obe`) and its local closure balances each against the emission
  into that F: the trapped light then carries on the laser's pumping into F = 1 rather than
  undoing it. The solve of the next section gives that rate per F, with one optical depth
  and one escape factor per component;
- it depends on the populations it changes (previous section), so a fixed rate is a first
  iteration, not a solution;
- the local closure fixes the re-absorbed share $f_F$ of the spontaneous photons, which is
  unphysical near transparency: a medium that the trapped light has bleached re-absorbs
  less, so $f_F$ would drop. Where $\langle a_F\rangle/p_F \to 0$ the closure's root at a
  fixed $f_F$ sits at $R_F$ of order $10^2$ to $10^3\,\Gamma$ and its Newton steps cycle (9 of 200
  points on the production basis: 0 and −1 GHz at 6.4 × 10⁵ W/m², and $f \geq 0.999$ at
  −2.5 GHz, 10⁵ W/m², and −5 GHz, 6.4 × 10⁵ W/m²). There `trapping_fixed_point` reports
  `converged = False` and `build_chi_table` raises, on purpose: the route there is the
  photon solve and its escape factor $g_F$ per component, not a fixed $f$.

## Fed back into tier 1

The record script
[`trapping_feed.py`](https://github.com/taladjidi/alkalichi/blob/ba71b70ea55eafdee9dc7bc36c6bb88c2bb2763f/docs/research/checks/trapping_feed.py)
does that first iteration at the working point (5 W, −2.5 GHz, entrance window, 128 radial
nodes). It solves the Holstein equation for the F = 1 and F = 2 components of the line
(`trapping.component_spectra`), each absorbed only by the atoms of its own ground F and
bleached by them, $k_F(r, \nu) = b_F(r)\,k_F(\nu)$ with $b_F = a_F / p_{\mathrm{th},F}$,
$a_F$ the net uptake of tier 1 at that radius. The components are coupled by the decay
branching $C[G, F]$ (`liouvillian.component_transfer`; an atom excited from $G$ decays into
$F$), in one block solve (`trapping.component_holstein_solve`). Tier 1 gets one gross rate
per F, $R_F$, such that its atoms absorb net what the photon side delivers on each
component. The free source scale of the previous sections is replaced by the laser
absorption that tier 1 gives at each radius, split by the ground F of the absorbing atoms,
$s_G(r) \propto I(r)\,\mathrm{Im}\,\chi_G(I(r), R_F(r))$, and the bleaching and the source
are solved together (Newton-Krylov). The ranges below span the Rayleigh light re-absorbed in
the cell, from none to all of it (source × 1.296); per-F entries are F = 1 / F = 2. The
index is given as the phase rate $(k/2)\,[\mathrm{Re}\,\chi - \mathrm{Re}\,\chi(I \to 0)]$;
the linear index of the vapour is 9.05 rad/mm.

| quantity | no trapping | Voigt | Doppler core |
|---|---|---|---|
| bleaching $b_F$ on the axis | 1 | 0.689 / 0.082 to 0.550 / 0.066 | 0.245 / 0.041 to 0.188 / 0.035 |
| at $r$ = 2 mm | 1 | 0.840 / 0.191 to 0.755 / 0.146 | 0.253 / 0.062 to 0.211 / 0.052 |
| at $r$ = 6 mm | 1 | 0.931 / 0.917 to 0.912 / 0.891 | 0.285 / 0.174 to 0.261 / 0.143 |
| $R_F$ on the axis (s⁻¹) | 0 | 2.5 × 10⁷ / 2.1 × 10⁸ to 3.4 × 10⁷ / 2.8 × 10⁸ | 9.1 × 10⁷ / 5.3 × 10⁸ to 1.2 × 10⁸ / 6.4 × 10⁸ |
| the same in transit rates | 0 | 205 / 1703 to 282 / 2309 | 747 / 4315 to 1003 / 5227 |
| $R_F$ at 6 mm in transit rates | 0 | 17 / 18 to 23 / 24 | 572 / 939 to 649 / 1189 |
| escape factor $g_F$ | | 3.25 / 2.66 to 3.28 / 2.70 × 10⁻³ | 4.59 / 3.55 to 5.25 / 4.44 × 10⁻⁴ |
| laser absorption / linear, on the axis | 0.503 | 0.335 to 0.336 | 0.343 |
| phase rate on the axis (rad/mm) | −3.22 | −7.57 to −7.86 | −8.43 to −8.55 |
| at $r$ = 2 mm | −1.52 | −6.52 to −6.98 | −8.25 to −8.38 |
| at $r$ = 6 mm | 0.00 | −0.73 to −0.96 | −7.33 to −7.61 |
| axis minus 2 mm | −1.71 | −1.05 to −0.89 | −0.18 to −0.17 |

Three readings:

- on the axis the trapped light removes 84 to 94 % of the vapour's index, against 36 % for
  the laser alone: there the trapped pumping, not the laser, sets $\chi$;
- the index difference across the beam, which is what focuses or defocuses it, shrinks: it
  is 0.52 to 0.62 of the laser-only one with the Voigt emission and 0.10 with the Doppler
  core. The trapped light saturates the index over the whole beam instead of sharpening its
  profile;
- the response extends beyond the beam: at 6 mm, where the laser does nothing, 8 to 11 % of
  the index is removed with the Voigt emission, and 81 to 84 % with the Doppler core, which
  fills the cell with trapped light.

**Per component.** The F = 2 component is bleached almost to transparency on the axis
($b_2$ = 0.035 to 0.082) while F = 1 keeps a fifth to two thirds of its absorption, and the
atoms in F = 1 get 5 to 8 times less trapped light than those in F = 2. The two components
escape at nearly the same rate ($g_1/g_2$ = 1.2 to 1.3). The laser absorption on the axis
drops to 0.34 of the linear one, against 0.38 to 0.43 with one rate on both F, as expected if
the trapped light no longer repumps F = 1 into F = 2 as fast. The script also runs the one-line model of
the earlier version of this page (one $b(r) = 1 - \tfrac32 n(r)$ and one rate for both F,
the gross $R_\mathrm{net}/b$). Against it, the Voigt phase rate is 0.25 to 0.29 rad/mm lower
in magnitude on the axis and 0.4 to 0.5 rad/mm lower at 6 mm; the Doppler-core one moves
by 0.13 rad/mm at most. Each component closes its own photon balance: the net trapped
absorption of the tier-1 atoms of each F, summed over the cell section, is that of the
Holstein solve to 10⁻⁴, and the decay of the tier-1 atoms into each F is 0.997 to 0.998 of
the Holstein $e_F$ (the rest is the transit loss of the excited atoms).

**Against one bleaching factor.** The same script also runs the uniform model of the
previous sections, one line with the on-axis $b$ at every radius, against the one-line local
model. On the axis the two agree: the phase rate moves by less than 0.1 rad/mm, and
$R_\mathrm{trap}(0)$ is 8 to 9 % lower (Voigt) and 14 % higher (Doppler core) with the local
$b$. The periphery that bleaches less does hold more light (the rate at 2 mm is 3.0 to 3.6
times the uniform one, Voigt), but that light also lowers the laser absorption in the beam
wings (beam average 0.58 to 0.50 of the linear one, Voigt), and on the axis the two nearly
cancel. Off the axis the uniform model was wrong: it gave −4.20 to −5.52 rad/mm at 2 mm and
−0.48 to −1.57 at 6 mm, and an index difference across the beam that grew by 1.7 to 2.2.

With the source scale closed, the trapped rate of F = 2 on the axis is bracketed within a
factor 3.1 (4.9 for F = 1), against 50 across the bleached variants of the previous
sections; off the axis the two emission bounds differ by far more than they did with one
$b$ (−0.7 against −7.6 rad/mm at 6 mm).

These numbers are a bracket, not a prediction. Each component keeps the spectral shape
$k_F(\nu)$ of the thermal populations, bleached by one factor $b_F(r)$ (the velocity
selection and the Zeeman alignment by the laser do not reshape it); the cylinder is
infinite, so nothing depends on $z$. Tier 1 has no atomic transport, `Rates.trapping` takes
the trapped light as flat across each ground F, and nothing here holds beyond the entrance,
where the laser has decayed.

**In tier 2.** `nonlocal_medium(..., trapping=trapped_table)` closes the same per-component
balance slab by slab, with the ballistic transport of the atoms, on a radial grid and a
one-beam table (`pumping.build_trapped_table`). The unknowns are $\ln R_F$ on
`photon_nodes` annuli (64 by default), graded toward the axis, where the beam makes the
excitation vary and the flat annuli err most ({doc}`../reference/tier2-accuracy`, photon
nodes); each step of a quasi-Newton (Broyden) iteration is one slab solve at those rates
(`pumping.trapped_slice`) and one photon solve. The photon side takes the slab's own decay
into each F (the `decay` rows of the table), less the emission of its trapping-excited
atoms, as the emission of the laser excitation, keeps the share $p$ of it (**The source**:
the rest is Rayleigh light, not trapped), and bleaches each component by
$b_F = a_F / p_{\mathrm{th},F}$ from its `uptake` rows. At the fixed point the excitation
is $p$ times the laser emission plus the whole trapping-excited emission, with no branching
model: $C$ only carries the multiple scattering of the iterates. The emission spectrum is
the Voigt one. The closed rates go to `SlabState.trapping` and start the next slab. On
eight slabs at the entrance of the working point (5 W, −2.5 GHz, 256 radial nodes, 64
photon nodes, $p$ = 0.632, $\sigma_\mathrm{vc}$ = 1.0e-18 m²) the first slab takes 137
evaluations, a finite-difference Jacobian among them (26.7 s on an M3 Max, native), and the
next ones 2 to 5 (0.37 to 0.93 s). On the axis $R_F$ = 2.25 × 10⁷ / 2.09 × 10⁸ s⁻¹ and
$b_F$ = 0.748 / 0.079; without the Rayleigh share ($p$ = 1) they would be 4.00 × 10⁷ / 3.58
× 10⁸ s⁻¹ and 0.493 / 0.054. With a uniform beam, no transport and one photon annulus, the
closure gives the tier-1 fixed point (`susceptibility.trapping_fixed_point`, the fixed-$f$
closure, which applies the same share $p$) to 3 × 10⁻⁵. On a plane grid the window must
hold the whole cell; the slab's emission and uptake are averaged over the photon annuli. On
a 768² plane at the same point (Metal, M3 Max) the cold first slab took 367 s (137
evaluations, its own finite-difference Jacobian) and closes to the radial $\ln R_F(0)$
within 0.006 / 0.001. A cold plane slab now first closes a radial medium of 256 nodes on
the annulus mean of its beam (the cold closure above), then starts from that closure's
rates and Jacobian, which share its photon nodes: it closes to the same tolerance in 7
evaluations, 30.4 s against 81.8 s at 256² (native) and 32.2 s against 124.4 s at 512²
(Metal), $\chi$ within 2.5 × 10⁻⁶ of the finite-difference start (M3 Max, 2026-12-17). If
that start fails, the slab warns and builds its own Jacobian. A march measured
on 2026-12-14, at $\sigma_\mathrm{vc}$ = 2.5e-17 m² on the former nodes, took 101 s for its
first 768² slab and 1.5 s (2 to 4 evaluations) for the next ones; it was not repeated. The
closed rates converge to first order in the photon nodes: $\ln R_F(0)$ at 64 nodes is 0.025
below its value at 128 for $F$ = 2 ({doc}`../reference/tier2-accuracy`). Two beams are not
trapped yet.

**Collisional loss of the trapped excitation.** Off by default.
`nonlocal_medium(..., trapping=trapped_table, excitation_loss=loss)`, with `loss` from
{func}`~alkalichi.rates.excitation_loss`, lets a trapped 5P₃/₂ excitation be lost at each
scattering instead of re-emitted. The loss rate per excited atom is
({func}`~alkalichi.rates.excitation_loss_rate`)

$$
\lambda(n) = k_\downarrow\,(1 - n) + k N n\,\big[(1 - i)(2 - \rho) + 3 i\big],
\qquad i = \frac{x}{1 + x}, \quad x = k_P N \tau_{5D}\, n ,
$$

with $n$ the excited fraction of the slab. It has three channels:

- **Fine-structure transfer.** A collision with a ground-state partner moves the atom to
  5P₁/₂ at $k_\downarrow$ = 3.30 × 10⁴ s⁻¹ ({doc}`fine-structure-mixing`). Its D1 light is
  counted as lost, since the tier-2 basis has no D1 level: an upper bound of this channel.
- **Energy pooling.** 5P₃/₂ + 5P₃/₂ → 5D + 5S at $k$ = 1.5(6) × 10⁻⁹ cm³/s
  ([Barbier & Chéret, J. Phys. B 16, 3213 (1983), eq. 10](https://hal.science/hal-04684233),
  450 K), $kN$ = 1.51 × 10⁵ s⁻¹ at 150 °C. Each event consumes two excitations. The 5D atom
  decays in 238.5 ns ([Sheng et al.](https://arxiv.org/abs/0811.4010)) and returns the share
  $\rho$ = 0.60 to 5P₃/₂; the rest reaches 5S through 6P and a 420 nm photon, or lands in
  5P₁/₂ (branching ratios of
  [Safronova et al., PRA 69, 022509 (2004)](https://arxiv.org/abs/physics/0307057), Tables
  I, II and IV).
- **Penning ionisation.** 5D + 5P₃/₂ → Rb⁺ + e⁻ + 5S at $k_P$ = 3.5 × 10⁻⁸ cm³/s (the same
  paper of Barbier & Chéret, reaction (e), no error bar) takes the 5D atom before it decays
  with the probability $i$, $x$ = 0.84 $n$ at 150 °C: three excitations are lost.

On the photon side every emission takes the survival
$w = 1/\big(1 + \lambda/(\Gamma + \Gamma_\mathrm{loc})\big)$
(`trapping.component_holstein_solve(..., survival=w)`), so that the fixed point becomes
$e = w\,(p\,d + (1 - p)\,T^\mathsf{T} R a/\Gamma)$. The slab solve and the table are
unchanged, and $n$ is the slab's, solved without the loss: $\lambda/\Gamma$ = 3.7 × 10⁻³ on
the axis, so one decay is barely affected. The loss matters because a trapped excitation is
re-emitted many times before it escapes. Cold closures at the working point (5 W, −2.5 GHz,
150 °C, 256 radial nodes, 64 photon nodes, $p$ = 0.632, native, M3 Max;
[`library_loss.py`](https://github.com/taladjidi/alkalichi/blob/49c1b1106be4d3eb40604de4152aa2d6f1a1ca98/docs/research/checks/excitation_budget/library_loss.py),
[output](https://github.com/taladjidi/alkalichi/blob/49c1b1106be4d3eb40604de4152aa2d6f1a1ca98/docs/research/checks/excitation_budget/library_loss.out)):

| loss | $R_F(0)$, s⁻¹, F = 1 / 2 | phase rate on the axis, rad/mm | at 2 mm | axis − 2 mm | $\operatorname{Im}\chi(0)$ |
|---|---|---|---|---|---|
| none | 2.25 × 10⁷ / 2.09 × 10⁸ | −7.439 | −6.411 | −1.028 | 2.339 × 10⁻⁶ |
| fine structure | 2.10 × 10⁷ / 1.97 × 10⁸ | −7.399 | −6.272 | −1.126 | 2.332 × 10⁻⁶ |
| pooling and Penning | 1.68 × 10⁷ / 1.62 × 10⁸ | −7.177 | −5.850 | −1.326 | 2.310 × 10⁻⁶ |
| all | 1.60 × 10⁷ / 1.55 × 10⁸ | −7.140 | −5.734 | −1.407 | 2.307 × 10⁻⁶ |

The full loss lowers the on-axis trapped rates by 29 and 26 %, and the phase rate by 4.0 %
on the axis and 10.6 % at 2 mm, so the difference between the two grows by 37 %. Each
closure takes the same 137 or 138 evaluations and 23 s as without the loss. A prototype of
the same loss that lets 5P₁/₂ atoms return to 5P₃/₂
([`closure_loss.py`](https://github.com/taladjidi/alkalichi/blob/8202d23b2339ede5f3f1f64b8fdc71eae432ed0b/docs/research/checks/excitation_budget/closure_loss.py),
[output](https://github.com/taladjidi/alkalichi/blob/8202d23b2339ede5f3f1f64b8fdc71eae432ed0b/docs/research/checks/excitation_budget/closure_loss.out))
gives −7.148 and −5.756 rad/mm, and −7.26 to −7.07 and −6.00 to −5.59 over the error bars
of the rates.

The loss does not model:

- the ions and electrons that the Penning ionisation makes (no charge density, no
  recombination);
- the trapping of the 420 nm light of the cascade, which counts as escaped. A blue emission
  is seen in the cell above a threshold temperature (not quantified), as this branch
  predicts: its rate scales as $(N n)^2$;
- the trapped D1 light;
- partners other than at the excited fraction $n$ of the modelled atoms;
- the dependence of the rates on the excited density: they were measured at 5P₃/₂ densities
  of 10¹⁰ to 10¹¹ cm⁻³, against $N n$ = 4.5 × 10¹³ cm⁻³ on the axis here.

## What is left out

The model leaves out, by choice or because the needed data are missing:

- **Partial frequency redistribution (PFR).** Under CFR, the emitted frequency forgets the
  absorbed one. In a vapour without buffer gas, an atom keeps its velocity during its
  26 ns lifetime, so a photon absorbed in the Doppler wing by a fast atom is re-emitted
  near the same Doppler shift, and a photon absorbed in a Lorentzian wing is mostly
  scattered coherently unless a self-broadening collision interrupts it. The two emission
  spectra above bracket this. A photon Monte Carlo with the PFR functions (velocity
  memory, the share of coherent wing scattering, the actual angle-dependent Doppler shift),
  run once in the same cylinder at the uniform bleaching factors of the two bounds (0.127
  to 0.062, the model before the local $b$)
  ([`photon_mc.py`](https://github.com/taladjidi/alkalichi/blob/1c19888ac60f86dc39e59c1b69dde02af3d12622/docs/research/checks/photon_mc.py)),
  puts the trapped excitation near the Voigt bound: at 2 and 6 mm it lies 13 to 31 % of the
  way to the Doppler-core value on a logarithmic scale, for five variants of what the
  collision does to the atom and of the angular distribution of the scattering. Carried to
  the phase rates of the uniform model, linearly in $\ln R_\mathrm{trap}$, this gives −4.34 to −4.56
  rad/mm at 2 mm and −0.62 to −0.70 at 6 mm without the re-absorbed Rayleigh light (−4.63 to
  −4.80 and −0.69 to −0.80 with all of it), which removes 83 to 93 % of the bracket there. On
  the axis the bracket is narrow and the statistical window of the run covers half or more of
  it (23 to 49 % removed). The windows are statistical only: the run keeps the uniform
  bleaching of each bound and does not iterate it. Repeated with the local $b(r)$ of each
  bound, held on 64 annuli
  ([`photon_mc.py`](https://github.com/taladjidi/alkalichi/blob/9faf8bf33e47ea8e1509b39b4a433690cf74f76e/docs/research/checks/photon_mc.py),
  10000 histories), under which the two bounds differ much more off the axis (table above),
  the trapped excitation stays near the Voigt bound: 9 to 20 % of the way to the
  Doppler-core value at 2 mm, 5 to 16 % at 6 mm and 5 to 28 % on the axis, on the same
  logarithmic scale (statistical errors up to 2, 2 and 8 points: the axis is the least
  constrained). Carried to the local phase rates, again linearly in $\ln R_\mathrm{trap}$,
  this gives −7.90 to −8.02 rad/mm
  on the axis, −6.62 to −6.85 at 2 mm and −1.36 to −2.07 at 6 mm without the re-absorbed
  Rayleigh light (−8.10 to −8.24, −7.17 to −7.29 and −1.80 to −2.46 with all of it), which
  removes 87 to 91 % of the bracket at 2 and 6 mm and 68 to 80 % on the axis. At 6 mm the
  bracket is about six times wider than with one $b$, so the window left there is wider too (0.7
  rad/mm). These windows are again statistical only, and the run takes the $b(r)$ of each
  bound as given. So the model keeps CFR with the Voigt emission as the closer bound.
- **Polarisation of the trapped light.** The kernel treats photons as unpolarised and
  isotropic. The first generation carries some of the laser's alignment; after many
  scatterings it is lost.
- **Fine-structure mixing.** Rb–Rb collisions move a trapped D2 excitation to 5P₁/₂, which
  then emits and is trapped on D1. The Holstein solves of this page carry one line; the
  coupled two-line solve (`trapping.mixed_holstein_solve`), its rates, its sources and its
  effect on $\chi$ are in {doc}`fine-structure-mixing`: on the axis D1 gets a trapped rate of
  2 to 4 % of the D2 one, $\chi_\mathrm{D2}$ moves by 5 % at most and the
  $\chi_\mathrm{D1}$ of a weak defect beam by 13 to 30 %.
  The opt-in loss above counts this transfer as a loss of the trapped D2 excitation in tier
  2; the D1 light itself is not trapped there.
- **Energy pooling, by default.** 5P + 5P → 5D, 7S with $\sigma$ ≈ 2.8e-14 cm² in total
  (±45 %; Mu et al. 2006, [abstract](https://pubmed.ncbi.nlm.nih.gov/17112020/)) is
  $\sigma \bar v_\mathrm{rel}$ = 1.3 × 10⁻⁹ cm³/s, consistent with the 1.5(6) × 10⁻⁹ cm³/s
  of the opt-in loss ("Collisional loss of the trapped excitation" above). Without that loss
  the on-axis excitation is an upper bound: it lowers the on-axis trapped rates by 26 to
  29 %. The ions and electrons of the Penning ionisation and the trapping of the 420 nm
  light of the cascade are left out in both cases.
- **Hyperfine-resolved trapped light.** The F = 1 and F = 2 components are 6.8 GHz apart,
  about 11 Doppler widths, so each traps as its own line (Huennekens & Colbert, JQSRT 41,
  439 (1989), [pdf](https://www.lehigh.edu/~jph7/website/Publications/OnRadiativeTransport.pdf)):
  the photons of a component are re-absorbed only by atoms of its own F, as many as it
  emits. Tier 1 has one rate per F, and its closure balances each component on its own
  ({doc}`obe`); the record of "Fed back into tier 1" solves the photon side per component.
  The Holstein solves, spectra and escape factors of the earlier sections of this page
  carry the whole line, bleached by one $b$. Applying one rate to both F, as the model did
  before 2026-12, repumps F = 1
  back to F = 2 faster than anything else in the model. Balancing each component on its own
  with the same re-absorbed share of the spontaneous emission
  (docs/research/checks/trapping_hyperfine.py, tier 1 on the axis, local closure, the
  trapped rate of the uniform-bleaching solve) stops it undoing the laser's pumping into
  F = 1: F = 1 holds 0.21 to 0.44 of the atoms instead of 0.13 to 0.16,
  $\chi_\mathrm{D2}$ moves by +14 to +31 % (Voigt) or −48 to +22 % (Doppler core) in its
  real part and −3 to −30 % in its imaginary part, and the real part of
  $\chi_\mathrm{D1}$ changes sign in three of the four cases. The cross-F terms of the
  earlier whole-line operator moved $\chi$ by 6e-4 at most, so the difference is the
  per-component photon balance, which is larger than fine-structure mixing. The
  per-component solve runs in that record and in a trapped tier-2 slab ("Fed back into
  tier 1"); the pumping tables alone carry only the local closure at a fixed $f_F$.
- **Wall reflections.** The walls absorb every photon here. A glass wall reflects
  $((n_\mathrm{g}-1)/(n_\mathrm{g}+1))^2$ = 4 % per surface at normal incidence for an index
  $n_\mathrm{g}$ = 1.5, more at grazing incidence, which would raise the
  trapping near the wall.
- **Rayleigh light at the laser frequency.** It is absorbed again (62 % from the axis) and
  raises the redistributed source by up to 30 % (the upper variant above), spread over
  17 mm instead of the beam; its own pumping at the laser frequency is not added to
  $R_\mathrm{trap}$. Carried through the cylinder at the laser frequency with the closed
  state's absorption (54 % absorbed again from the axis, 34 % from the outermost annulus,
  every scattering order), it changes the size of the phase rate of the working point by
  −0.1 % on the axis and +0.6 % at 2 mm (−0.05 % and +0.9 % with the excitation loss), and
  their difference by −4.9 % (−4.0 %)
  ([`rayleigh_budget.py`](https://github.com/taladjidi/alkalichi/blob/8ec316d81096ef8a6972331b657b70253fd79ba4/docs/research/checks/excitation_budget/rayleigh_budget.py)):
  it is left out.
- **The finite length of the cell and the variation of the source along $z$**, discussed
  in the previous section.
