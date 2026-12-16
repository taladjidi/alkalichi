---
file_format: mystnb
kernelspec:
  name: python3
---

# The tiers of the medium model

```{code-cell} python
:tags: [remove-cell]
import figstyle
import matplotlib.pyplot as plt

%config InlineBackend.figure_formats = ["svg"]
figstyle.apply()
```

## A ladder of medium models

alkalichi gives the medium of a beam propagation (below) at four levels of physical
content, the tiers. They share the same propagation step, so they can be compared on the
same beam.

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-tiers
    caption: |
      What each tier puts in a beam cross-section (dashed: the waist $w$). Tier 0 replaces the
      vapour by three numbers; tier 1 solves the atoms at each point for the local intensity;
      tier 2 also carries the ground populations of pumped atoms across and out of the beam;
      tier 3 follows test atoms with their full density matrix along their paths, between
      collisions (grey dots).
---
from cartoons import tiers_figure

tiers_figure(
    (
        ("tier 0", "saturable Kerr\n$n_2$, $\\alpha$, $I_s$"),
        ("tier 1", "Bloch equations\nat each point: $\\chi(I)$"),
        ("tier 2", "pumped atoms\ncarried: $\\chi(x, y)$"),
        ("tier 3", "test atoms,\nfull Bloch on paths"),
    )
)
plt.show()
```

| Tier | Medium model | In alkalichi |
|---|---|---|
| 0 | saturable Kerr: $n_2$, $\alpha$, $I_s$ (as in thesis §3.3.3) | {func}`~alkalichi.saturable.fit_saturable` |
| 1 | steady-state optical Bloch equations per velocity class, Doppler average, $\chi(I)$ table | {func}`~alkalichi.table.build_chi_table` |
| 2 | ground-state populations transported across the beam, giving a nonlocal $\chi(x, y)$ | {func}`~alkalichi.pumping.build_pumping_table`, {func}`~alkalichi.nonlocal_chi.nonlocal_medium`, {func}`~alkalichi.nonlocal_chi.chi_map` ({doc}`nonlocal`, {doc}`../how-to/nonlocal-slab`) |
| 3 | Monte Carlo test atoms with the full Bloch equations along their trajectories | `alkalichi.reference.relax_slab` for one slab, `alkalichi.reference.march` along $z$; used as a check of tier 2: one slab took at most 25 min on an M3 Max with other jobs running (6 × 10⁶ atom-steps at 3.9 × 10³ atom-steps/s, $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$, 2026-12-02; the defaults of `benchmarks/bench_reference.py`) |

Tier 1 is local: the response at a point depends only on the intensity at that point,
and the motion of atoms across the beam enters only as the transit rate $\Gamma_t$
({doc}`obe`). In reality an atom pumped at the centre of the beam carries its ground
state to where it next goes, so the response at one point depends on the intensity
around it. At 150 °C an atom flies about 6 mm between velocity-changing collisions, longer
than the 2.23 mm waist of the working point, so this transport is ballistic across the
beam (diffusive only across beams several times wider than this length); either way
it makes the nonlinearity nonlocal and changes how beams self-focus
([Skupin, Saffman & Królikowski 2007](https://arxiv.org/pdf/physics/0612200v1#page=1)). Tiers 2
and 3 describe this transport.

## What separates the tiers

{doc}`../reference/approximations` lists the approximations of each tier, where the code
makes them, and their size at the working point. Two differences between tiers matter most
there:

- **Tier 1 → tier 2: transport.** Transport makes the response on axis 0.8 % (0.5 W) to 4.3 %
  (5 W) stronger at −2 GHz and gives the beam a wing that tier 1 does not have ({doc}`nonlocal`).
- **Tier 2 → tier 3: the closure.** Tier 2 uses a BGK closure (after
  [Bhatnagar, Gross & Krook, Phys. Rev. 94, 511 (1954)](https://doi.org/10.1103/PhysRev.94.511)):
  a collision redraws an atom's transverse velocity from the Maxwellian, and the
  pumping acts on the populations averaged over that velocity, so an atom keeps no memory
  of how fast it crosses the beam. At −2.5 GHz and 5 W, with
  $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$ (the check has not been run at the default
  $\sigma_\mathrm{vc}$), tier 2 is 6 % weaker than tier 3 on
  axis and 19 % stronger at twice the waist. Test atoms that carry tier 2's pumping and
  collisions and differ from it only by the closure ("tier 2.5") reproduce tier 3 within
  its statistical error; against them tier 2 is 7 % weaker on axis and 15 % stronger at
  twice the waist. The closure is the whole difference ({doc}`nonlocal`, closure error).

All tiers share the single-atom picture of the vapour, which is at its limit at 150 °C:
{doc}`dense-vapour` sizes what it leaves out.

## Radiation trapping

Tiers 2 and 3 move the ground state with the atoms; tiers 0 and 1 do not move it at all.
The fluorescence of the pumped atoms is a second transport, carried by photons: a photon
absorbed again pumps the atom that absorbs it as the laser does, and the trapped light of
the steady state fills the cell instead of following the beam ({doc}`radiation-trapping`).
No tier solves this transport. Each takes its outcome as one input, the rate
$R_\mathrm{trap}$ at which a ground-state atom absorbs isotropic, unpolarised light, flat
across each group of lines that ends on one ground level, one rate per level
(`Rates.trapping`, 0 by default; {doc}`obe` gives the term):

- tier 0 is fitted to a tier-1 table and keeps the rate that table was built with;
- tier 1 takes a fixed rate, or closes it on the local fluorescence at each intensity
  (`build_chi_table(trapping_factor=f)`; {doc}`obe` gives the closure and its limits,
  {doc}`../how-to/physics-terms` the call);
- tier 2 takes a fixed rate, the same at every pixel and every intensity of the slab, or,
  with one beam, closes the rates $R_F(r)$ of each slab on a photon solve
  (`nonlocal_medium(..., trapping=...)`; {doc}`nonlocal`, radiation trapping);
- tier 3 takes the rate of each beam's line, the same for every test atom.

Every one of these but tier 2's closure is a local rate. [The local limit](radiation-trapping.md#the-local-limit)
explains why such a rate has to come from a solve of the photon transport and not from the
local intensity, and [Fed back into tier 1](radiation-trapping.md#fed-back-into-tier-1)
does that once: tier 1 evaluated, radius by radius, at the laser intensity and at the
trapped rate $R_\mathrm{trap}(r)$ of a photon-transport solve. Near the entrance window at
5 W and −2.5 GHz the rate on the axis is then 1290 to 3550 transit rates, and the trapped
light removes 87 to 95 % of the vapour's index there, against 36 % for the laser alone: on
the axis the trapped light, not the laser, sets $\chi$. These numbers bracket a model with
stated omissions ([What is left out](radiation-trapping.md#what-is-left-out)), and they
hold only near the entrance.

## The propagation problem

The beam is described by its slowly varying envelope $A(x, y, z)$, the field being
$\operatorname{Re}[A\,e^{i(kz - \omega t)}]$ up to a constant, normalised so that $|A|^2 = I$
is the intensity in W/m². It obeys a paraxial nonlinear Schrödinger equation (NLSE) along
the cell ([Aladjidi 2023, §1.1](https://theses.hal.science/tel-04391272)),

$$
\frac{\partial A}{\partial z} = \frac{i}{2k}\nabla_\perp^2 A
+ \frac{ik}{2}\left[\chi(|A|^2) - \operatorname{Re}\chi(0)\right] A,
$$

with $k = 2\pi/\lambda$ the vacuum wavenumber, $\nabla_\perp^2 = \partial_x^2 + \partial_y^2$
the transverse Laplacian (diffraction) and $\chi$ the susceptibility of the vapour at the
local intensity ({doc}`susceptibility`); the second term is $ik(n - 1)A$ to first order in
$\chi$, with the uniform part of the index removed (below). Light only travels
forward, and the atoms respond locally in $z$: in the reference regime of
{doc}`physical-system`, the ground-state memory $1/(\Gamma_t + R_\mathrm{SE}) \approx 5$ µs
lasts about 1 mm of travel at the thermal speed $u \approx 285$ m/s, while the intensity
changes over the absorption length $1/\alpha_0 \approx 1$ cm. The problem is therefore
solved by marching in $z$ rather than by a joint solve of atoms and field. Each step of length $\mathrm{d}z$
is split into diffraction (solved in Fourier space) and a medium substep (solved
pointwise), the split-step scheme of thesis §1.3.1.

With a $\chi(I)$ table, the medium substep uses the full complex susceptibility at the
local intensity:

$$
A \leftarrow A \exp\!\left(i\,\tfrac{k}{2}\left[\chi(|A|^2) - \operatorname{Re}\chi(0)\right]\mathrm{d}z\right).
$$

The uniform phase $\tfrac{k}{2}\operatorname{Re}\chi(0)\,\mathrm{d}z$ is the same at
every point of the beam and only shifts the reference wavevector, so it is removed; the
linear absorption $\operatorname{Im}\chi(0)$ is kept. Using $\chi$ itself, instead of
an $n_2$, $\alpha$ and one $I_s$, keeps the different saturation of index and
absorption ({doc}`susceptibility`). {doc}`../how-to/use-table` shows this substep in
code; alkalichi itself does not ship a propagator.

The real part of $\chi - \operatorname{Re}\chi(0)$ gives the nonlinear phase, negative
in the reference regime (self-defocusing); the imaginary part, including the linear
absorption, damps the field. The exponential is exact for a constant intensity, but the
substep freezes $\chi$ at the intensity of the start of the step while absorption lowers
that intensity along the step, so the substep is first order in $\mathrm{d}z$ in its
intensity dependence. The split between diffraction and medium adds an error that grows
with the nonlinear phase accumulated per step. The step length is therefore set by the
nonlinear phase per step, not only by the absorption length $1/\alpha$; the how-to
gives the numbers for the reference regime.
