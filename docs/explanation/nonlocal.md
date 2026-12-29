---
file_format: mystnb
kernelspec:
  name: python3
---

# Nonlocal χ(x, y) from ballistic transport

```{code-cell} python
:tags: [remove-cell]
import figstyle
import matplotlib.pyplot as plt
import numpy as np

%config InlineBackend.figure_formats = ["svg"]
figstyle.apply()
```

Tier 1 gives a local $\chi(I)$, with the transit rate $\Gamma_t$ of the beam waist as a
single number for the whole beam. Tier 2 keeps the tier-1 optical Bloch equations at each
pixel, but it transports the ground-state populations between pixels, so
$\chi(x, y)$ depends on the whole intensity map $I(x, y)$ of the slab, not only on the
local intensity. It maps an intensity map, a grid and the cell parameters to $\chi$ on
the map; a propagation calls it once per slab ({doc}`../how-to/nonlocal-slab` shows the
calls).

## What transport changes

The figure compares the two tiers for a 1 W beam of waist $w$ = 2.23 mm at 150 °C,
−2 GHz from F = 2 → F′ = 3, along the cut $y \approx 0$. Tier 2 uses the default pumping
table and transport on a 64 × 64 window of 12 mm; tier 1 is
{func}`~alkalichi.susceptibility.susceptibility` at each pixel's intensity, on the same
Doppler mesh, with the transit rate of this waist. The dotted line is the beam profile,
scaled to the tier-1 $\Delta n$ on axis.

```{code-cell} python
:tags: [remove-input]
import math

import jax
import jax.numpy as jnp

from alkalichi.ballistic import plane_grid
from alkalichi.liouvillian import build_superoperators
from alkalichi.nonlocal_chi import chi_map, default_transport, nonlocal_medium
from alkalichi.pumping import build_pumping_table
from alkalichi.susceptibility import collision_rates, core_detuning, linear_susceptibility, susceptibility
from alkalichi.table import production_basis

N_PIXELS, WIDTH = 64, 12e-3  # window pixels per side, window width in m
WAIST, POWER = 2.23e-3, 1.0  # m, W
CUT = N_PIXELS // 2 - 1  # column of the cut, the pixel centre nearest the axis
WING_BANDS = ((2e-3, 3e-3), (3e-3, 4e-3), (4e-3, 5e-3), (5e-3, 6e-3))  # m from the axis; e-fold length fitted in each

table = build_pumping_table(273.15 + 150.0, -2.0e9)
transport = default_transport(table)
x = (np.arange(N_PIXELS) - (N_PIXELS - 1) / 2) * (WIDTH / N_PIXELS)
medium = nonlocal_medium(plane_grid(x, x, transport.cell_radius), table, transport)
radius = np.hypot(x[:, None], x[None, :])
intensity = 2 * POWER / (math.pi * WAIST**2) * np.exp(-2 * radius**2 / WAIST**2)
chi_dark, _ = chi_map(medium, np.zeros(radius.shape))
chi, _ = chi_map(medium, intensity)

basis = production_basis()
local = dict(basis=basis, sup=build_superoperators(basis), line="D2",
             delta=core_detuning(basis, table.detuning, table.detuning_reference),
             rates=collision_rates(basis, "D2", table.temperature, WAIST),
             mesh=(jnp.asarray(table.velocities), jnp.asarray(table.weights)))
cut = intensity[:, CUT]
tier1 = np.asarray(jax.jit(jax.vmap(lambda i: susceptibility(i, **local)))(jnp.asarray(cut)))
delta_n1 = (tier1 - complex(linear_susceptibility(**local))).real / 2
delta_n2 = np.asarray(chi - chi_dark)[:, CUT].real / 2

SCALE = 1e-4  # index unit of the axes
fig, axes = plt.subplots(1, 2, figsize=figstyle.PAIR_FIGSIZE, layout="constrained")
for ax in axes:
    ax.plot(1e3 * x, -delta_n2 / SCALE, color=figstyle.ATOM_COLOUR, label="tier 2 (transport)")
    ax.plot(1e3 * x, -delta_n1 / SCALE, "--", color=figstyle.ATOM_COLOUR, label=r"tier 1 (local, $\Gamma_t$ of the waist)")
    ax.plot(1e3 * x, -delta_n1[CUT] * cut / cut.max() / SCALE, ":", color=figstyle.PUMP_COLOUR, label="beam profile")
    ax.set(xlabel=r"position $x$ at $y \approx 0$ (mm)", ylabel=r"index change $-\Delta n$ ($10^{-4}$)")
axes[1].set_yscale("log")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
plt.show()

print(f"on axis: tier 2 / tier 1 = {delta_n2[CUT] / delta_n1[CUT]:.3f}")
print(f"transport length u / gamma_c = {transport.speed / transport.rate * 1e3:.2f} mm")
for a, b in WING_BANDS:
    band = (x >= a) & (x <= b)
    slope = np.polyfit(x[band], np.log(-delta_n2[band]), 1)[0]
    print(f"tier-2 wing, {a * 1e3:.0f}-{b * 1e3:.0f} mm from the axis: falls by e over {-1e3 / slope:.2f} mm")
```

On axis tier 2 is 2.6 % stronger (printed above; 0.8 % at 0.5 W to 4.3 % at 5 W in the
table below). Outside the beam the two
differ by orders of magnitude: tier 1 follows the local intensity and falls with the
Gaussian, while in tier 2 atoms pumped in the beam fly out of it and carry their
$\Delta n$ along (log panel). This wing is not exponential: its e-fold length grows from
1.07 mm at 2–3 mm from the axis to 1.96 mm at 5–6 mm (printed above). The atoms leave the
beam in straight flights ($\ell$ = 6.21 mm, **Two collision channels** below) and lose
their pumping to spin exchange on the way, so the wing is the pumping spread by free
flight, not a diffusive decay.

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-nonlocal-path
    caption: |
      One atom pumped on the beam axis, moved by {func}`~alkalichi.transport.advance` with the
      collisions of tier 2 (fresh transverse velocity at the rate $\gamma_c$): it flies straight
      between collisions (dots) until the wall makes it thermal again (cross). Lengths to scale; the atom
      and the markers are not. One random path.
---
import dataclasses
import math

import jax
import jax.numpy as jnp

from alkalichi.table import CELL_LENGTH
from alkalichi.transport import (
    MEAN_RELATIVE_SPEED, CollisionModel, Ensemble, EventKind, default_kinetics, thermal_velocities)
from alkalichi.transport import advance as transport_advance
from cartoons import transport_figure

MM_PER_M = 1e3
PATH_SEED = 4  # one path; at the default sigma_vc ell is half the cell radius, so the wall is a few flights away (R^2/(2 ell^2) = 1.3e3 flights at 2.5e-17 m^2, where ell << R)
WALL_TIMES = 10  # the step lasts this many mean wall times R^2/(4D) from the axis, D = u^2/(2 gamma_c)
RATE_RTOL = 1e-12  # the kinetics' mean collision rate is tier 2's gamma_c

kinetics = dataclasses.replace(
    default_kinetics(table.temperature, CELL_LENGTH), model=CollisionModel.TRANSVERSE)  # tier 2's collisions
mean_rate = kinetics.density * kinetics.cross_section * MEAN_RELATIVE_SPEED * kinetics.speed  # s^-1
assert math.isclose(mean_rate, transport.rate, rel_tol=RATE_RTOL)
step_key, velocity_key = jax.random.split(jax.random.key(PATH_SEED))
atom = Ensemble(jnp.array([[0.0, 0.0, CELL_LENGTH / 2]]), thermal_velocities(velocity_key, 1, kinetics.speed))
diffusion = transport.speed**2 / (2 * transport.rate)  # m^2/s
_, events = transport_advance(atom, step_key, WALL_TIMES * transport.cell_radius**2 / (4 * diffusion), kinetics)
walls = np.flatnonzero(np.asarray(events.kind[0]) == EventKind.WALL)
if walls.size == 0:
    raise RuntimeError("the drawn atom did not reach the wall; raise WALL_TIMES")
else:
    path = np.vstack([np.zeros(2), np.asarray(events.position[0, : walls[0] + 1, :2])])
transport_figure(MM_PER_M * path, MM_PER_M * WAIST, MM_PER_M * transport.cell_radius,
                 MM_PER_M * transport.speed / transport.rate, r"$\ell = u/\gamma_c$, $\gamma_c = R_\mathrm{SE}\sigma_\mathrm{vc}/\sigma_\mathrm{SE}$")
plt.show()
```

## Model

**Transported state.** These are the 8 ground Zeeman populations $p$ of each Doppler
class; the table stores 5 of them (**Mirror symmetry** below). The other variables are
local:

- **Optical coherences and excited populations** relax fast: the coherences at
  $\gamma_\perp$ or faster (1.36 Γ at 150 °C), the excited populations at $\Gamma$ or
  faster ({doc}`../reference/notation`). An atom moves about $u/\Gamma \approx 7$ µm in
  $1/\Gamma$, below one pixel.
- **$\Delta m \ne 0$ ground coherences** vanish in the $\Delta m = 0$ sector.
- **F = 1 ↔ F = 2 coherences** rotate at 6.8 GHz, so they stay local.

The fast block is eliminated exactly. Ordering the tier-1 Liouvillian $L$ ({doc}`obe`, with
$\Gamma_t$ replaced by a local rate $\Gamma_\mathrm{loc}$) as slow rows and columns first,

$$
L = \begin{pmatrix} A & B \\ C & D \end{pmatrix}, \qquad
Y_0 = -D^{-1} C, \quad S_0 = A + B Y_0, \quad K = 1 + B D^{-2} C, \qquad
\frac{\mathrm{d}\sigma}{\mathrm{d}t} = S(I, v_z)\,\sigma + \Gamma_\mathrm{loc}\,p_\mathrm{th}, \qquad
S = S_0 K^{-1},
$$

where $\sigma$ holds the 8 ground populations of one class (5 stored, **Mirror symmetry**),
each corrected by the excited share that will relax into it ($\sigma = s - B D^{-1} f$ with the
fast variables $f \approx Y_0 s$), $p_\mathrm{th}$ is their thermal value (1/8 each), and $S$ is the
local pumping generator at intensity $I$ for the class of axial velocity $v_z$
({func}`~alkalichi.pumping.local_pumping`). $S_0$ is the Schur complement; $K = 1$ in the
dark and the steady states are those of $S_0$, so a uniform beam gives tier 1's $\chi$.
Why $\sigma$ and not the Schur variable is explained in {doc}`two-beams`. The readout and trace of the full state become
rows acting on $\sigma$ (the rows of the Schur variable times $K^{-1}$). At $\Gamma_\mathrm{loc} = 0$ the trace row is
exactly one on every population, so $\sum\sigma$ is the atom number; with a local rate it
deviates from that by up to 4e-4 at the default transit rate. Hyperfine populations alone are not enough. The Happer spin-exchange term relaxes
the hyperfine imbalance at $R_\mathrm{SE}$ but one alignment mode, shared by the two levels, only at
$\tfrac38 R_\mathrm{SE}$ ({doc}`obe`), so the Zeeman populations carry a slower mode of their own.

**Mirror symmetry.** A $\pi$-polarised drive, the thermal state and spin exchange are
unchanged by the reflection $m \to -m$, so the populations of $m$ and $-m$ stay equal
everywhere. {func}`~alkalichi.pumping.build_pumping_table` checks this on the tabulated
$S$, readout, trace and $p_\mathrm{th}$ and then keeps one population per pair: 5 of the
8 (F = 1, $m$ = −1, 0 and F = 2, $m$ = −2, −1, 0). Each kept entry is the population of
that one sublevel, not of the pair; the columns of $S$, of the readout and of the trace
sum the pair's two columns, so $\chi$ is unchanged. `table.orbit @ p` gives all 8 of
one vector, and `np.einsum("sg,vg...->vs...", table.orbit, deviation)` all 8 of a slab's
populations on the box ({doc}`../how-to/nonlocal-slab`); row $s$ is the sublevel
`basis.labels[basis.ground[s]]`. Every pass of the slab solve then works on 5 components
instead of 8, and its relative residual weights each pair once, so the tolerance bounds a
norm within $\sqrt 2$ of the one over all 8. A basis or drive that breaks the symmetry
keeps all populations, and `use_reflection=False` keeps them on request.

**Transport.** Transport is ballistic, with the steady-state kernel of
[Skupin et al., PRL 98, 263902 (2007), eq. 10](https://arxiv.org/pdf/physics/0612200v1#page=3); its
Fourier transform is given in the text after eq. 10:

$$G(r)=\frac{1}{\pi u r}\int_0^\infty e^{-\gamma_c r/(u\xi)-\xi^2}\,d\xi,\qquad
\tilde G(q)=\frac{\sqrt\pi}{qu}\,\mathrm{erfcx}\!\left(\frac{\gamma_c}{qu}\right),\qquad
\tilde G(0)=\frac1{\gamma_c},$$

with $q$ the transverse wavenumber and $\gamma_c$ the rate of velocity-changing collisions.

**Two collision channels.** Two channels act together, each at $N\sigma\langle
v_\mathrm{rel}\rangle$ with its own cross-section ({func}`~alkalichi.rates.spin_exchange_rate`).
Spin exchange ($\sigma_\mathrm{SE}$ = 2.05e-18 m²,
[Shuker et al., sec. IV.A](https://arxiv.org/abs/0807.3110)) resets the ground state
towards thermal at $R_\mathrm{SE}$ and changes no velocity: it sits in $S$. A
velocity-changing collision ($\sigma_\mathrm{vc}$) redraws the velocity and keeps the
internal state: it is $\gamma_c$, in $G$ and in the reinjection $\gamma_c\delta$ below, and
nowhere else. Its dephasing of the optical coherences, about $5\times10^4$ s⁻¹ at the default
value below, is already part of the measured self-broadening, so it is not added again. No
thermal Rb–Rb value of $\sigma_\mathrm{vc}$ of its own is measured. The default
({data}`~alkalichi.constants.VELOCITY_CHANGING_CROSS_SECTION`, 1.0e-18 m²) is the rate that
reproduces Rb self-diffusion: a collision that redraws the velocity at $\gamma_c$ gives
$D = k_BT/(m\gamma_c)$, so $\sigma_\mathrm{vc} = \tfrac23\sigma_D$, with $\sigma_D$ the
Chapman–Enskog diffusion cross-section. From the Rb₂ singlet and triplet potentials of
[Strauss et al., PRA 82, 052514 (2010), Tables I–II](https://arxiv.org/pdf/1009.2075),
$\sigma_D$ = 1.29e-18 m² and $\sigma_\mathrm{vc}$ = 0.86e-18 m² at 150 °C
([`sigma_vc_transport.py`](https://github.com/taladjidi/alkalichi/blob/c292381b6b0501ed5c5b0b261a1598d98f2c083f/docs/research/checks/sigma_vc_transport.py)),
rounded up to 1.0e-18 m²; it could reach 3.6e-18 m² if spin exchange, which swaps the
electron spins, also counts as moving the spin label. Then
$\gamma_c = R_\mathrm{SE}\,\sigma_\mathrm{vc}/\sigma_\mathrm{SE}$ = 0.49 $R_\mathrm{SE}$
and $\ell = u/\gamma_c$ = 6.21 mm at 150 °C (printed above). With
$\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$, $\gamma_c = R_\mathrm{SE}$ and $\ell$ = 3.03 mm
(`default_transport(table, velocity_changing_cross_section=SPIN_EXCHANGE_CROSS_SECTION)`).
The 2.5e-17 m² of [Skupin et al., p. 2](https://arxiv.org/pdf/physics/0612200v1#page=2),
from Bali et al., PRA 60, R29 (1999), the default from 2026-12-04 to 2026-12-16, is a total
cross-section, dominated by glancing collisions that barely deflect: an upper bound on any
collision rate, not a transport one ($\ell$ would be 0.248 mm). On tier 2 at the working
point the default weakens the response on axis by 1.8 % against $\sigma_\mathrm{SE}$
($\Delta n$ −4.26e-4 → −4.18e-4, 5 W, −2.5 GHz, 128² window of 100 µm, 2026-12-16; −4.71e-4
at 2.5e-17 m²).

The vapour is dense, $N$ = 1.0e20 m⁻³: 47.9 atoms per (780 nm)³, 215 nm apart. The mean
free path $1/(\sqrt2 N\sigma)$ is nevertheless 7.0 mm for the default and 3.4 mm for
$\sigma_\mathrm{SE}$, because the target an atom must hit, $\sqrt{\sigma/\pi}$ = 0.56 nm
and 0.81 nm, is tiny next to the spacing. (These mean free paths use the mean speed
$2u/\sqrt\pi$, so they are $2/\sqrt\pi$ times $\ell$.)

Small $q$ gives diffusion, $1/\tilde G \approx \gamma_c + u^2q^2/2\gamma_c$: a transverse
diffusion coefficient $D = u^2/2\gamma_c$. A deviation that relaxes at $R$ then spreads
over $L = \sqrt{D/R} = u/\sqrt{2\gamma_c R} = \sqrt{\ell_\mathrm{vc}\,\ell_R/2}$, with
$\ell_x = u/x$ for each rate; this holds only when $\gamma_c \gg R$, which fails at 150 °C
for both values ($\gamma_c$ = 0.49 and 1 $R_\mathrm{SE}$). Large $q$ gives free flight,
$1/\tilde G \approx uq/\sqrt\pi$. With the default $\sigma_\mathrm{vc}$, $\ell$ is 2.8
times the 2.23 mm waist: an atom pumped in the beam leaves it in a straight line, and
transport across the beam is ballistic. It turns diffusive only where $\ell$ is several
times shorter than the beam: for much wider beams or above the temperatures of the table
below, where $\ell$ at 180 °C is still 0.7 of this waist.

| Temperature | $\gamma_c$ (s⁻¹) | $\gamma_c/R_\mathrm{SE}$ | $\ell$ |
|---|---|---|---|
| 60 °C | 1.36e2 | 0.49 | 1.86 m |
| 100 °C | 2.56e3 | 0.49 | 104 mm |
| 150 °C | 4.58e4 | 0.49 | 6.21 mm |
| 180 °C | 1.90e5 | 0.49 | 1.55 mm |

Default $\sigma_\mathrm{vc}$, density from {func}`~alkalichi.rates.number_density`.
The ratio to $R_\mathrm{SE}$ is $\sigma_\mathrm{vc}/\sigma_\mathrm{SE}$ at every
temperature. A radial grid of 1024 nodes to 16 mm reproduces one to 128 mm within 3.7e-6
(150 °C) and 2.6e-6 (60 °C) of $\delta\chi$ at 5 W, −2.5 GHz, $w$ = 2.23 mm (**Grids**
below).

Each collision redraws the transverse velocity $v_\perp$ from the Maxwellian and keeps
$v_z$ (BGK closure). Keeping $v_z$ is the limit of slow axial velocity changes: each
Doppler class is transported on its own, and pumping that selects a velocity stays in its
class. {class}`~alkalichi.slab.Transport` with `axial_redistribution=True` takes
the opposite limit: a collision redraws $v_z$ too, class $j$ receives
$\gamma_c \sum_k w_k F_k$ ($w$ the normalised Doppler weights) instead of
$\gamma_c F_j$, and the classes are solved together (method "jax"). At the working point
(5 W, −2.5 GHz, 2.23 mm) this moves $\chi$ by 1.5e-3 of max$\lvert\chi - \chi(0)\rvert$ with
$\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$ and by 3.5e-3 with 2.5e-17 m² (2026-12-04; not
repeated at the default, whose $\gamma_c$ is half that of $\sigma_\mathrm{SE}$). The populations $F_j(\mathbf{r})$ of class $j$ at the point
$\mathbf{r}$ of the slab, averaged over $v_\perp$, then obey

$$
F_j(\mathbf{r}) = \int G(\mathbf{r} - \mathbf{r}')\,
\big[(\gamma_c + S_j(\mathbf{r}'))\,F_j(\mathbf{r}') + s\big]\,\mathrm{d}^2 r',
\qquad s = \Gamma_\mathrm{loc}\,p_\mathrm{th},
$$

with $S_j(\mathbf{r}') = S(I(\mathbf{r}'), v_{z,j})$. For a uniform beam,
$\tilde G(0) = 1/\gamma_c$ turns this into the tier-1 steady state $S_j F_j + s = 0$.
This is exact for uniform beams and at first order in the pumping. Beyond that, it loses
the $v_\perp$ memory of an atom across pumping events: the pumping acts on the
$v_\perp$-averaged $F_j$. The neglected term is $S_j$ times the departure of the
populations from their $v_\perp$ average. At the working point with
$\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$, against test atoms that differ from tier 2 only
by this closure, it makes tier 2 7 % too weak on axis and 15 % too
strong at $2w$ ([Closure error](#closure-error-at-the-working-point) below).

**Wall.** The cell wall depolarises fully
([Walker & Happer, RMP 69, 629 (1997)](https://pages.physics.wisc.edu/~tgwalker/038.rmp.pdf)).
Outside the disk $|\mathbf{r}| < R$ we set $F = p_\mathrm{th}$. An atom coming from the
wall left it thermal, and a convex cell has no re-crossing, so this thermal reservoir is
exact for a cosine-law wall.

**Local pumping.** $S(I, v_z)$ is tabulated in $I$, linearly in $I$ below the first
non-zero node and linearly in $\log I$ above it; $v_z$ is exact class by class
({func}`~alkalichi.pumping.build_pumping_table`). $\Gamma_\mathrm{loc}$ defaults to 0,
because transport replaces transit; setting $\Gamma_\mathrm{loc} = \Gamma_t$ with no
transport reproduces tier 1.

**Slab solve.** Within a slab the field is frozen, and the spin exchange is linear
because $\langle \mathbf{S}\rangle = 0$. So $\delta = F - p_\mathrm{th}$ solves the linear
system

$$\delta - m\,G\circledast[(\gamma_c+S)\delta] = m\,G\circledast[m\,(S-S_0)\,p_\mathrm{th}],$$

where $m$ is the cell mask (1 inside the cell, 0 outside), $S_0 = S(0, v_z)$ the dark
generator, and $\delta = 0$ in a dark cell. It is solved with GMRES, right-preconditioned
pixel by pixel by $(1 - \tau S)^{-1}$, where
$\tau = \langle I, G\circledast I\rangle/\langle I, I\rangle$ is $\tilde G$ averaged over
the beam spectrum: $1/\gamma_c$ for a wide beam and about $w/u$ for a narrow one. In a march each slab starts from the last one to three solutions extrapolated one slab ahead
({doc}`../how-to/nonlocal-slab`). Within a slab each velocity class also
starts from the classes solved before it (the library methods, on plane grids; `"metal"` only when
the slab itself starts from zero or from the previous $\delta$ alone). GMRES restarts every
`KRYLOV_DIMENSION` = 30 steps (also 30 in the two-beam solve, `TWO_BEAM_KRYLOV_DIMENSION`, but
15 with `"metal"` on a plane grid, `TWO_BEAM_METAL_KRYLOV_DIMENSION`) and stops at the relative residual `SOLVE_TOLERANCE` = 1e-5 ({mod}`alkalichi.nonlocal_chi`).
The CPU library keeps its Krylov basis in float32 and adds a bound on that rounding to the
residual it reports; the GPU methods solve in float32 and add a measured margin
({doc}`../how-to/nonlocal-slab` gives the residual of each method and what a tighter
tolerance costs). Finally, as in tier 1
({doc}`susceptibility`),

$$
\chi(\mathbf{r}) = \sum_j \frac{a_j(\mathbf{r})\cdot F_j(\mathbf{r})}{t_j(\mathbf{r})\cdot F_j(\mathbf{r})},
$$

where the row $a_j$ gives $\tfrac{2Nd^2}{\varepsilon_0\hbar}\,w_j\sum_{g,e}(D_\pi)_{ge}\rho_{eg}/\Omega$
of the full state slaved to $F_j$ and transported as above (the steady state of the uniform beam), with $w_j$ the Doppler weight of class $j$, and
the row $t_j$ gives the trace of that state; both are interpolated at the local
intensity.

**Grids.** The convolution with $G$ is done on one of two grids. A plane grid
({func}`~alkalichi.ballistic.plane_grid`) zero-pads the window into a periodic box of
period $4R + R/8$ centred on the cell axis and multiplies, in Fourier space, by the
transform of $G$ cut smoothly between the distances $2R$ and $2R + R/8$: two points of the
cell are at most $2R$ apart and their periodic images at least $2R + R/8$, so the result in
the cell is that of free space. A radial grid ({func}`~alkalichi.ballistic.radial_grid`), for round
beams and waist scans, uses an order-0 quasi-discrete Hankel transform
([Guizar-Sicairos & Gutiérrez-Vega, JOSA A 21, 53 (2004)](https://doi.org/10.1364/JOSAA.21.000053)),
which treats the convolved field as zero beyond the grid radius $R_\mathrm{max}$. Flights
shorter than $T = (R_\mathrm{max} - R)/(5u)$ go through it; the longer ones, which would
see that edge, are integrated over the wavenumber in free space, so the grid only has to
reach beyond the wall. The transform, the product with $\tilde G(q)$ and the
inverse transform make one matrix, applied in hierarchical low-rank form
({func}`~alkalichi.hierarchical.compress`). {doc}`../reference/tier2-accuracy` gives the
errors and run times of both.

## Results at 150 °C, −2 GHz

These results were measured once (2026-12-16) with the default tables of that date (23 uniform
Doppler classes, 1 to 1e6 W/m²), the default transport ($u$ = 284.5 m/s,
$\gamma_c$ = 4.58e4 s⁻¹, $\ell$ = 6.21 mm, $R$ = 12.7 mm) and a 128² window of 12 mm;
tier 1 takes the transit rate of the waist. They are not recomputed when the page is
built. The last two columns are the ratio with $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$
($\gamma_c$ = 9.39e4 s⁻¹) and with 2.5e-17 m² ($\gamma_c$ = 1.15e6 s⁻¹, the default from
2026-12-04 to 2026-12-16), same window and tier 1.

| $P$ (W), $w$ = 2.23 mm | tier-2 $\Delta n$ on axis | tier-1 $\Delta n$ | ratio | ratio at $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$ | ratio at 2.5e-17 m² |
|---|---|---|---|---|---|
| 0.5 | −2.44e-4 | −2.42e-4 | 1.008 | 1.049 | 1.38 |
| 1 | −3.75e-4 | −3.66e-4 | 1.025 | 1.058 | 1.30 |
| 2 | −5.21e-4 | −5.01e-4 | 1.039 | 1.063 | 1.22 |
| 5 | −6.84e-4 | −6.56e-4 | 1.043 | 1.057 | 1.13 |

On axis, tier 2 is 0.8 % (0.5 W) to 4.3 % (5 W) stronger than tier 1. The excess grows with
$\gamma_c$ at every power: 4.9–6.3 % at $\sigma_\mathrm{SE}$ and 13–38 % at 2.5e-17 m², where
$\ell$ = 0.248 mm and transport across the beam is diffusive. Our reading is that an atom
that diffuses stays longer in the beam than one that flies through it, so it is pumped more
than tier 1's transit rate allows; with the default, most atoms cross the beam in one
flight, as tier 1's transit rate assumes.

The waist scans and the closure check below were measured with
$\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$ = 2.05e-18 m² and have not been repeated at the
default $\sigma_\mathrm{vc}$.

Waist scan, $w_0$ = 0.1–4 mm, $P$ = 0.04–0.56 W as in the experiment of
[Baker-Rasooli, thesis, Sorbonne Université (2025), Fig. 1.8](https://theses.hal.science/tel-05554507/document):
we fit the on-axis
$\Delta n = n_2 I/(1 + I/I_s)$ for each waist and then a power law in $w_0$. The scan uses
9 waists in geometric steps and 14 equally spaced powers; tier 2 runs on a radial grid of
radius 24.8 mm (the wall plus four transport lengths at $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$, the rule then) with 9.1 µm node spacing, and tier 1 takes the peak intensity
$2P/(\pi w_0^2)$ with the transit rate of each waist. With 1σ fit errors:

| | $n_2$ exponent | $I_s$ exponent |
|---|---|---|
| tier 2 | 0.79 ± 0.03 | −0.93 ± 0.03 |
| tier 1 ($\Gamma_t$ of the waist) | 0.80 ± 0.03 | −0.98 ± 0.04 |
| Baker-Rasooli (2025), experiment | 1.03 ± 0.08 | −1.10 ± 0.15 |

The local exponents drift with $w_0$: tier 2 gives 0.66 and −0.79 for $w_0$ ≥ 0.5 mm. So a single
power law is only an approximation over 0.1–4 mm.

We repeated the scan at the detuning of that experiment: −2.2 GHz from the ⁸⁵Rb F = 3 → F′ = 2/3
crossover (`Rb85_co`), 201 Doppler classes. With 201 classes, tier-1 $\Delta n$ differs from
that with the uniform mesh that was then the default on the ⁸⁷Rb basis, on which this detuning lies 1.23 GHz
below F = 2 → F′ = 3 (1043 classes at $w_0$ = 0.1 mm to 1097 at 4 mm), by at most
$7\times10^{-4}$ at 0.1 mm to $8\times10^{-3}$ at 4 mm, far below the fit errors (measured
once: {func}`~alkalichi.table.build_chi_table` with `n_velocity=201` against the default,
64 nodes per decade, on the 9 waists and 14 powers of the scan).

| Baker-Rasooli detuning | $n_2$ exponent | $I_s$ exponent |
|---|---|---|
| tier 2 | 0.94 ± 0.04 | −1.03 ± 0.04 |
| tier 1 ($\Gamma_t$ of the waist) | 0.97 ± 0.04 | −1.09 ± 0.04 |
| Baker-Rasooli (2025), experiment | 1.03 ± 0.08 | −1.10 ± 0.15 |

At the experiment's detuning, both tiers agree with the measured exponents within the experimental error.
So the exponents depend on the detuning, and ballistic transport ($\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$) changes them only by about 0.04.
Tier 2 gives a larger $|n_2|$ and a lower $I_s$ than tier 1 at small waists: at
$w_0$ = 0.1 mm, $|n_2|$ is 1.12× larger and $I_s$ 0.89×.

## Closure error at the working point

Tier 3 (`alkalichi.reference`, {doc}`tiers`) follows test atoms with the full Bloch
equations, so it has no closure. At the working point (−2.5 GHz from F = 2 → F′ = 3, 5 W,
$w$ = 2.23 mm, 150 °C, one slab from a thermal start) and with
$\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$ in both tiers, tier 2 is 6 % below tier 3 in
$\operatorname{Re}\chi - \operatorname{Re}\chi(0)$ on axis and 8–40 % above it beyond
$1.25w$ (19 % at $2w$). To find which approximation causes this, a check script carries tier 2's own
pumping (the generator $S_0 K^{-1}$, readout, trace and $p_\mathrm{th}$ of each class) on
Monte Carlo test atoms that move with tier 2's collision model: $v_\perp$ redrawn at
$\gamma_c = R_\mathrm{SE}$, $v_z$ kept, thermal re-emission at the wall
([`tier25.py`](https://github.com/taladjidi/alkalichi/blob/490cc882a907ace4bc650958c1104efceb3658c9/docs/research/checks/tier25.py)). This "tier 2.5" differs from tier 2 only by the closure,
and from tier 3 only by the reduced state. Measured once
({doc}`../reference/tier2-accuracy`, closure error, has the ratios bin by bin), tier 2.5
reproduces tier 3 with the same collision model within 1.6σ out to $2w$, and tier 2 is 7 %
below tier 2.5 on axis and 15 % above it at $2w$: the whole gap is the closure. Against tier 3
with its default hard-sphere collisions the ratio is 1.005–1.06 instead: the collision
model is a separate 1–2 % effect near the axis ({doc}`../reference/approximations`). Tier 2's
numerics are ruled out below 0.25 % (twice the Doppler classes, 128 nodes per decade,
50 µm pixels, GMRES tolerance 1e-8, all 8 populations;
[`tier2_variants.py`](https://github.com/taladjidi/alkalichi/blob/490cc882a907ace4bc650958c1104efceb3658c9/docs/research/checks/tier2_variants.py)). A scalar toy, one pumped fraction per atom
under a Gaussian pump, gives the same profile, 4–9 % weak on axis and too strong in the
wing, for pump rates of 1 to 10 times $\gamma_c$ ([`toy_closure.py`](https://github.com/taladjidi/alkalichi/blob/490cc882a907ace4bc650958c1104efceb3658c9/docs/research/checks/toy_closure.py)).
As for the mechanism, a
slow atom stays longer in the beam and is pumped more than a fast one, and BGK gives every
atom leaving a collision the same average pumped state. Our interpretation is that this
accounts for both signs of the error: the slow, strongly pumped atoms stay near the axis,
and the wing is fed mostly by fast atoms, which are less pumped than the average that BGK
gives them. Only the radial profile was tested, not this velocity correlation.
The closure error is a property of the BGK model, not of how tier 2 solves it, and
{doc}`../reference/tier2-accuracy` lists it with the other errors.

## Radiation trapping

Tier 2 transports the ground state with the atoms. The fluorescence of the pumped atoms is a
second transport, carried by photons, whose kernel has no single length and reaches the wall
({doc}`radiation-trapping`). Tier 2 takes it in one of two ways.
`build_pumping_table(..., rates=rates._replace(trapping=R))` adds a fixed trapping rate
$R_\mathrm{trap}$ ({doc}`obe`) to the local generator $S$ at every node, so the same rate
acts at every pixel and every intensity of the slab, and nothing ties it to the
fluorescence. It must be the same on both ground $F$: unequal rates pump the dark cell, which
the slab solve takes as thermal, and `nonlocal_medium` raises `ValueError`. `nonlocal_medium(..., trapping=trapped_table)`, with the table of
`pumping.build_trapped_table`, closes the rates $R_F(r)$ of each slab on a photon solve
next to $G$, whose absorption $k(\nu)$ follows the transported populations
([Fed back into tier 1](radiation-trapping.md#fed-back-into-tier-1), "In tier 2";
[Dependence on the populations](radiation-trapping.md#dependence-on-the-populations)).
Two beams close the rates of both lines in the same way, with
`two_beam_medium(..., trapping=trapped_table)` and the table of
`pumping.build_two_beam_trapped_table` ({doc}`radiation-trapping`, "Two beams in tier 2").
The rates converge to first order in the photon nodes
({doc}`../reference/tier2-accuracy`, photon nodes).

The two transports compete. Trapped light alone, with the laser off and without spin
exchange, relaxes the internal state of an atom to its steady state; its slowest mode sets
how long a pumped ground state survives. Near the entrance window at 5 W and −2.5 GHz, the
first iteration of [Fed back into tier 1](radiation-trapping.md#fed-back-into-tier-1) puts
$R_\mathrm{trap}$ on the axis at 1.6e8 s⁻¹ (Voigt emission) to 4.3e8 s⁻¹ (Doppler core):

```{code-cell} python
:tags: [remove-input]
from alkalichi.steady import assemble_liouvillian

TRAPPED_ON_AXIS = (1.6e8, 4.3e8)  # s^-1, R_trap on the axis near the entrance, 5 W, -2.5 GHz: lowest Voigt and highest Doppler-core values, radiation-trapping.md "Fed back into tier 1"
UM_PER_M = 1e6

for trapped in TRAPPED_ON_AXIS:
    dark = np.asarray(assemble_liouvillian(build_superoperators(basis), "D2", 0.0, 0.0, 0.0, 0.0, 0.0, trapped))
    slowest = np.sort(-np.linalg.eigvals(dark).real)[1]  # [0] = 0 is the steady state
    print(f"R_trap = {trapped:.2g} s^-1: slowest mode {slowest / trapped:.3f} R_trap = {slowest / transport.rate:.0f} gamma_c;"
          f" flight u / rate = {UM_PER_M * transport.speed / slowest:.1f} um")
```

The slowest mode is 0.094 to 0.111 $R_\mathrm{trap}$, 388 to 884 times $\gamma_c$: a pumped
atom loses its ground state within 7 to 16 µm of flight, long before its next
velocity-changing collision ($\ell$ = 6.21 mm). There the ground state follows the local
light, laser and trapped, the atoms carry little of it, and the nonlocality of the pumping
is the photons'. Tier 2 with a fixed $R_\mathrm{trap}$ keeps the short ground-state memory but
not the photons' nonlocality; with the default $R_\mathrm{trap} = 0$ it has neither. Off the axis and deeper
in the cell the rate is lower and not settled
([Coupling of slabs along $z$](radiation-trapping.md#coupling-of-slabs-along-z)).

## Two beams

A second beam on the D1 line, the defect, can be added to the D2 fluid
({func}`~alkalichi.pumping.build_two_beam_table`, {func}`~alkalichi.nonlocal_chi.chi_maps`). {doc}`two-beams` explains
how the two beams are modelled, why the transported ground variable is corrected for the strong defect, and
gives the reference case: the index changes and the halo of pumped atoms around the defect.
