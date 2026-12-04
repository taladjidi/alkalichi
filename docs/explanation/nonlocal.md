---
file_format: mystnb
kernelspec:
  name: python3
---

# Nonlocal χ(x, y) from ballistic transport

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt
import numpy as np

%config InlineBackend.figure_formats = ["svg"]
plt.style.use("tableau-colorblind10")
plt.rcParams.update({"figure.facecolor": "white", "figure.figsize": (6.4, 3.6)})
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
from alkalichi.doppler import doppler_mesh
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
             mesh=tuple(jnp.asarray(a) for a in doppler_mesh(table.n_velocity)))
cut = intensity[:, CUT]
tier1 = np.asarray(jax.jit(jax.vmap(lambda i: susceptibility(i, **local)))(jnp.asarray(cut)))
delta_n1 = (tier1 - complex(linear_susceptibility(**local))).real / 2
delta_n2 = np.asarray(chi - chi_dark)[:, CUT].real / 2

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
for ax in axes:
    ax.plot(1e3 * x, -delta_n2, "o-", ms=3, label="tier 2 (transport)")
    ax.plot(1e3 * x, -delta_n1, "s--", ms=3, label=r"tier 1 (local, $\Gamma_t$ of the waist)")
    ax.plot(1e3 * x, -delta_n1[CUT] * cut / cut.max(), ":", color="C5", label="beam profile")
    ax.set(xlabel="$x$ (mm)")
axes[1].set_yscale("log")
axes[0].set(ylabel=r"$-\Delta n$ along $y \approx 0$")
axes[0].legend(fontsize="small")
plt.show()

print(f"on axis: tier 2 / tier 1 = {delta_n2[CUT] / delta_n1[CUT]:.3f}")
print(f"mean free path u / gamma_c = {transport.speed / transport.rate * 1e3:.2f} mm")
for a, b in WING_BANDS:
    band = (x >= a) & (x <= b)
    slope = np.polyfit(x[band], np.log(-delta_n2[band]), 1)[0]
    print(f"tier-2 wing, {a * 1e3:.0f}-{b * 1e3:.0f} mm from the axis: falls by e over {-1e3 / slope:.2f} mm")
```

On axis tier 2 is a few per cent stronger (printed above). Outside the beam the two
differ by orders of magnitude: tier 1 follows the local intensity and falls with the
Gaussian, while in tier 2 atoms pumped in the beam fly out of it and carry their
$\Delta n$ along (log panel). This wing is not exponential, because the transport kernel
is not: the length over which it falls by a factor e grows with the distance from the
axis (printed above), on the scale of the mean free path $\ell$.

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-nonlocal-path
    caption: |
      One atom pumped on the beam axis, moved by {func}`~alkalichi.transport.advance` with the
      collisions of tier 2 (fresh transverse velocity at the rate $\gamma_c$): it flies straight
      between collisions until the wall makes it thermal again. Path and lengths to scale; the
      atom and the dots are markers. One random path.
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
PATH_SEED = 4  # one path; the mean number of flights to the wall is R^2/(2 ell^2), 1.3e3 at the default sigma_vc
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
\frac{\mathrm{d}p}{\mathrm{d}t} = S(I, v_z)\,p + \Gamma_\mathrm{loc}\,p_\mathrm{th}, \qquad
S = A - B D^{-1} C,
$$

where $p$ holds the 8 ground populations of one class (5 stored, **Mirror symmetry**),
$p_\mathrm{th}$ their thermal value (1/8 each), and $S$, the Schur complement, is the local
pumping generator at intensity $I$ for the class of axial velocity $v_z$
({func}`~alkalichi.pumping.local_pumping`). The readout and trace of the full state become
rows acting on $p$. Hyperfine populations alone are not enough. The Happer spin-exchange term conserves
the nuclear-spin state, so nuclear alignment is a slow mode, and only the walls relax it.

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
nowhere else. Its dephasing of the optical coherences, about $10^6$ s⁻¹ at the default
value below, is already part of the measured self-broadening, so it is not added again. No
thermal Rb–Rb value of $\sigma_\mathrm{vc}$ of its own is measured. The default
({data}`~alkalichi.constants.VELOCITY_CHANGING_CROSS_SECTION`) is the ground–ground Rb–Rb
cross-section of [Skupin et al., p. 2](https://arxiv.org/pdf/physics/0612200v1#page=2),
2.5e-17 m², which they take from Bali et al., PRA 60, R29 (1999). It is likely a total
cross-section, so an upper bound on $\sigma_\mathrm{vc}$. Then
$\gamma_c = R_\mathrm{SE}\,\sigma_\mathrm{vc}/\sigma_\mathrm{SE}$ = 12.2 $R_\mathrm{SE}$
and $\ell = u/\gamma_c$ = 0.248 mm at 150 °C (printed above). Until 2026-12-04 the default
was $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$, so $\gamma_c = R_\mathrm{SE}$ and
$\ell$ = 3.03 mm; `default_transport(table,
velocity_changing_cross_section=SPIN_EXCHANGE_CROSS_SECTION)` still gives it.

The vapour is dense, $N$ = 1.0e20 m⁻³: 47.9 atoms per (780 nm)³, 215 nm apart. The mean
free path $1/(\sqrt2 N\sigma)$ is nevertheless 3.4 mm for $\sigma_\mathrm{SE}$ and 0.28 mm
for 2.5e-17 m², because the target an atom must hit, $\sqrt{\sigma/\pi}$ = 0.8 nm and
2.8 nm, is tiny next to the spacing. (These mean free paths use the mean speed
$2u/\sqrt\pi$, so they are $2/\sqrt\pi$ times $\ell$.)

Small $q$ gives diffusion, $1/\tilde G \approx \gamma_c + u^2q^2/2\gamma_c$: a transverse
diffusion coefficient $D = u^2/2\gamma_c$. A deviation that relaxes at $R$ then spreads
over $L = \sqrt{D/R} = u/\sqrt{2\gamma_c R} = \sqrt{\ell_\mathrm{vc}\,\ell_R/2}$, with
$\ell_x = u/x$ for each rate; this holds when $\gamma_c \gg R$. With $R = R_\mathrm{SE}$ and
2.5e-17 m², $L$ = 0.61 mm (the estimate $\sqrt{0.28 \times 3.4}$ mm = 0.98 mm uses mean free
paths and drops the 1/2). Large $q$ gives free flight, $1/\tilde G \approx uq/\sqrt\pi$.
With the default $\sigma_\mathrm{vc}$, $\ell$ is 9 times smaller than the 2.23 mm waist
and $L$ is 3.7 times smaller: transport across the beam is diffusive, and flight matters
only within $\ell$ of sharp features (a thin beam, the wall). With
$\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$ there is no diffusive regime: $\ell$ is
comparable to the waist, and transport is ballistic.

Each collision redraws the transverse velocity $v_\perp$ from the Maxwellian and keeps
$v_z$ (BGK closure). Keeping $v_z$ is the limit of slow axial velocity changes: each
Doppler class is transported on its own, and pumping that selects a velocity stays in its
class. {class}`~alkalichi.nonlocal_chi.Transport` with `axial_redistribution=True` takes
the opposite limit: a collision redraws $v_z$ too, class $j$ receives
$\gamma_c \sum_k w_k F_k$ ($w$ the normalised Doppler weights) instead of
$\gamma_c F_j$, and the classes are solved together (method "jax"). At the working point
(5 W, −2.5 GHz, 2.23 mm) this moves $\chi$ by 3.5e-3 of max$\lvert\chi - \chi(0)\rvert$ with
the default $\sigma_\mathrm{vc}$ and by 1.5e-3 with $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$. The populations $F_j(\mathbf{r})$ of class $j$ at the point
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
the beam spectrum: $1/\gamma_c$ for a wide beam and about $w/u$ for a narrow one. The
previous slab's $\delta$ is a good starting guess for the next. Finally, as in tier 1
({doc}`susceptibility`),

$$
\chi(\mathbf{r}) = \sum_j \frac{a_j(\mathbf{r})\cdot F_j(\mathbf{r})}{t_j(\mathbf{r})\cdot F_j(\mathbf{r})},
$$

where the row $a_j$ gives $\tfrac{2Nd^2}{\varepsilon_0\hbar}\,w_j\sum_{g,e}(D_\pi)_{ge}\rho_{eg}/\Omega$
of the full steady state slaved to $F_j$, with $w_j$ the Doppler weight of class $j$, and
the row $t_j$ gives the trace of that state; both are interpolated at the local
intensity.

**Grids.** The convolution with $G$ is done on one of two grids. A plane grid
({func}`~alkalichi.ballistic.plane_grid`) zero-pads the window into a periodic box
centred on the cell axis that holds the cell plus a margin, and multiplies by
$\tilde G(q)$ in Fourier space; the periodic images of the cell then sit $2R$ times
(1 + margin) apart. A radial grid ({func}`~alkalichi.ballistic.radial_grid`), for round
beams and waist scans, uses an order-0 quasi-discrete Hankel transform
([Guizar-Sicairos & Gutiérrez-Vega, JOSA A 21, 53 (2004)](https://doi.org/10.1364/JOSAA.21.000053)),
which treats the convolved field as zero beyond the grid radius, so the grid must reach
a few mean free paths beyond the wall. The transform, the product with $\tilde G(q)$ and the
inverse transform make one matrix, applied in hierarchical low-rank form
({func}`~alkalichi.hierarchical.compress`). {doc}`../reference/tier2-accuracy` gives the
errors and run times of both.

## Results at 150 °C, −2 GHz

These results were measured once (2026-12-04) with the default tables (23 Doppler
classes, 1 to 1e8 W/m²), the default transport ($u$ = 284.5 m/s,
$\gamma_c$ = 1.15e6 s⁻¹, $\ell$ = 0.248 mm, $R$ = 12.7 mm) and a 128² window of 12 mm;
tier 1 takes the transit rate of the waist. They are not recomputed when the page is
built. The last column is the ratio with $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$, the
default until 2026-12-04.

| $P$ (W), $w$ = 2.23 mm | tier-2 $\Delta n$ on axis | tier-1 $\Delta n$ | ratio | ratio at $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$ |
|---|---|---|---|---|
| 0.5 | −3.34e-4 | −2.42e-4 | 1.38 | 1.045 |
| 1 | −4.77e-4 | −3.66e-4 | 1.30 | 1.054 |
| 2 | −6.13e-4 | −5.01e-4 | 1.22 | 1.060 |
| 5 | −7.38e-4 | −6.56e-4 | 1.13 | 1.054 |

On axis, tier 2 is 13 % (5 W) to 38 % (0.5 W) stronger than tier 1. Our reading is that
an atom that diffuses stays longer in the beam than one that flies through it, so it is
pumped more than tier 1's transit rate allows. With $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$ the excess was about
5 %.

The waist scans and the closure check below were measured with
$\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$ = 2.05e-18 m², the default until 2026-12-04, and
have not been repeated with the new default.

Waist scan, $w_0$ = 0.1–4 mm, $P$ = 0.04–0.56 W as in the experiment of
[Baker-Rasooli, thesis, Sorbonne Université (2025), Fig. 1.8](https://theses.hal.science/tel-05554507/document):
we fit the on-axis
$\Delta n = n_2 I/(1 + I/I_s)$ for each waist and then a power law in $w_0$. The scan uses
9 waists in geometric steps and 14 equally spaced powers; tier 2 runs on a radial grid of
radius $R + 4\ell$ (24.8 mm at $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$) with 9.1 µm node spacing, and tier 1 takes the peak intensity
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
that with the default mesh (1043 classes at $w_0$ = 0.1 mm to 1097 at 4 mm) by at most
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
pumping (the Schur generator $S$, readout, trace and $p_\mathrm{th}$ of each class) on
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

## Two beams

A second beam on the D1 line, the defect, can be added to the D2 fluid
({func}`~alkalichi.pumping.build_two_beam_table`, {func}`~alkalichi.nonlocal_chi.chi_maps`).
The two beams share the ground state, so each changes the other's $\chi$ through the
pumped populations. With crossed linear polarisations, the defect is $\pi$ about the
quantisation axis and the fluid is polarised along $x$, so the fluid also creates
$\Delta m = \pm 2$ ground coherences. The slow block therefore holds the 8 populations and
the 5 same-$F$ coherences of the half-turn sector (18 real coordinates). They are
transported like the populations, which is exact at $B = 0$. $S$ and the two readouts are
tabulated on a grid in $(I_f, I_d)$ and interpolated bilinearly in the logarithms of the
intensities. One slab solve then gives both maps. The solve holds $S$ and its
preconditioner for every pixel and class, $n_v \times 18^2 \times 8$ B each per pixel:
2.9 GB each on a 256 × 256 window with 17 classes, 90 MB on a 2048-node radial grid. It
therefore suits radial grids and small plane windows; a plane window of NLSE's size needs a
native port.

At 150 °C, a 5 W fluid ($w$ = 2.3 mm, −8 GHz from F = 2 → F′ = 3) and a 90 mW defect
($w$ = 80 µm, +2 GHz from D1 F = 2 → F′ = 2) give the following on axis (measured once,
radial grid, 17 Doppler classes; the first row is the default, the second takes
`default_transport(table, velocity_changing_cross_section=SPIN_EXCHANGE_CROSS_SECTION)`):

| $\sigma_\mathrm{vc}$ (m²) | D2 $\Delta n$, fluid alone | D2 $\Delta n$ added by the defect | D1 $\Delta n$, defect alone | D1 $\Delta n$ added by the fluid |
|---|---|---|---|---|
| 2.5e-17 (default) | −1.75e-5 | −7.21e-5 | 3.24e-4 | 2.4e-5 |
| 2.05e-18 ($\sigma_\mathrm{SE}$) | −1.34e-5 | −7.32e-5 | 3.12e-4 | 2.0e-5 |

On axis the defect's effect on the fluid's index is 4.1–5.5 times larger than the fluid's own, because the
defect pumps the atoms into F = 1, out of the fluid's resonance. The fluid changes the
defect's index by 6–8 %.
These numbers carry tier 2's slaving of the fast variables, which the strong defect strains: over one
crossing of the defect at $v_\perp = u$ the slaved model pumps 13 % more population into F = 1 than the full
Liouvillian, and 6 % more at $u/4$ ({doc}`../reference/approximations`).

The pumped region outside the defect is the halo. Radii of the defect-induced change of
the F = 1 population (both beams minus the fluid alone), with the defect intensity
itself at 48 µm (HWHM):

| $\sigma_\mathrm{vc}$ (m²) | HWHM | 1/e | 1 % | decay length, 0.5–2 mm | $\Delta\chi_{D2}$ HWHM | $\Delta\chi_{D1}$ HWHM |
|---|---|---|---|---|---|---|
| 2.5e-17 (default) | 158 µm | 202 µm | 1.63 mm | 0.49 mm | 74 µm | 95 µm |
| 2.05e-18 ($\sigma_\mathrm{SE}$) | 139 µm | 168 µm | 1.81 mm | 0.70 mm | 71 µm | 88 µm |

The core of the halo is the defect's own width plus one flight through its strong
pumping; it is 14–20 % wider with the default $\sigma_\mathrm{vc}$ than with $\sigma_\mathrm{SE}$. The tail is the pumped
F = 1 population carried away from the defect and reset by spin exchange: the defect alone
in a dark cell gives the same decay lengths (0.50 mm and 0.70 mm), so the fluid hardly
shortens it. With $\Delta$ that change of the F = 1 population, part of the decay is geometric: a deviation spreading from a thin beam is
diluted as $1/r$ in free flight and as $1/\sqrt r$ in diffusion. With the default
$\sigma_\mathrm{vc}$ the motion is diffusive: $\sqrt r\,\Delta$ decays over 0.62 mm (0.64 mm
for the defect alone), against $\sqrt{\ell_\mathrm{vc}\,\ell_\mathrm{SE}/2}$ = 0.61 mm. With
$\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$ the motion is ballistic: $r\Delta$ decays over
1.7 mm between 0.5 and 2 mm (1.8 mm for the defect alone), shorter than $u/R_\mathrm{SE}$ = 3.0 mm; our reading is that the atoms
that get that far before a spin exchange are the slow ones. Redrawing $v_z$ in collisions (`axial_redistribution=True`)
leaves the $\Delta\chi$ radii within 1 % and narrows the population halo's 1/e radius by
15 % with the default $\sigma_\mathrm{vc}$ and 1 % with $\sigma_\mathrm{SE}$.
