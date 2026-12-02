---
file_format: mystnb
kernelspec:
  name: python3
---

# Tier 2: nonlocal χ(x, y) from ballistic transport

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt
import numpy as np

%config InlineBackend.figure_formats = ["svg"]
plt.style.use("tableau-colorblind10")
plt.rcParams.update({"figure.facecolor": "white", "figure.figsize": (6.4, 3.6)})
```

Tier 1 gives a local χ(I), with the transit rate Γt = Sagle(w) as a single number for the
whole beam. Tier 2 keeps the tier-1 optical Bloch equations at each pixel, but it transports the
ground populations between pixels, so χ(x, y) depends on the whole intensity map of the slab.
It is a pure function: intensity map + grid + cell parameters → complex χ on the map. A
propagator calls it once per z-slab and passes the result to its medium step; alkalichi never
imports the propagator. Tier 2 always computes in float64 and ignores the global precision
toggle ({func}`~alkalichi.set_precision`).

The example below runs two slabs of a 1 W beam of waist 2.23 mm at 150 °C, −2 GHz from
F=2→F′=3, on a 32 × 32 window. It uses a small table (5 Doppler classes, 8 intensity nodes per
decade) so that it builds in seconds; the defaults are listed under *Local pumping* below.

```{code-cell} python
import math

from alkalichi.ballistic import plane_grid
from alkalichi.nonlocal_chi import chi_map, default_transport, nonlocal_medium
from alkalichi.pumping import build_pumping_table

table = build_pumping_table(423.15, -2e9, points_per_decade=8, n_velocity=5)
transport = default_transport(table)  # u, gamma_c = R_SE, R = 12.7 mm
x = (np.arange(32) - 15.5) * (12e-3 / 32)  # window coordinates, m; the cell axis is x = y = 0
medium = nonlocal_medium(plane_grid(x, x, transport.cell_radius), table, transport)
radius = np.hypot(x[:, None], x[None, :])
waist = 2.23e-3
chi_dark, _ = chi_map(medium, np.zeros(radius.shape))
state = None
for power in (1.0, 0.99):  # W; the second slab warm-starts from the first
    intensity = 2 * power / (math.pi * waist**2) * np.exp(-2 * radius**2 / waist**2)
    chi, state = chi_map(medium, intensity, initial=state)
    print(f"P = {power} W: on-axis delta n = {(chi[15, 15] - chi_dark[15, 15]).real / 2:.3e}, "
          f"residual {state.residual:.1e}")
```

The figure compares the second slab with tier 1 along the cut $y \approx 0$: tier 1 is
{func}`~alkalichi.susceptibility.susceptibility` at each pixel's intensity, on the same
5-class Doppler mesh, with the Sagle transit rate of this waist. The dotted line is the
beam profile, scaled to the tier-1 Δn on axis.

```{code-cell} python
:tags: [remove-input]
import jax
import jax.numpy as jnp

from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import collision_rates, core_detuning, linear_susceptibility, susceptibility
from alkalichi.table import production_basis

CUT = 15  # column of the cut y = -0.19 mm, the pixel centre nearest the axis

# Tier 1 with the same cell, detuning and Doppler mesh as the pumping table, Sagle transit.
basis = production_basis()
local = dict(basis=basis, sup=build_superoperators(basis), line="D2",
             delta=core_detuning(basis, table.detuning, table.detuning_reference),
             rates=collision_rates(basis, "D2", table.temperature, waist),
             mesh=tuple(jnp.asarray(a) for a in doppler_mesh(table.n_velocity)))
cut = intensity[:, CUT]
tier1 = np.asarray(jax.jit(jax.vmap(lambda i: susceptibility(i, **local)))(jnp.asarray(cut)))
delta_n1 = (tier1 - complex(linear_susceptibility(**local))).real / 2
delta_n2 = np.asarray(chi - chi_dark)[:, CUT].real / 2

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
for ax in axes:
    ax.plot(1e3 * x, -delta_n2, "o-", ms=3, label="tier 2 (transport)")
    ax.plot(1e3 * x, -delta_n1, "s--", ms=3, label="tier 1 (local, Sagle $\\Gamma_t$)")
    ax.plot(1e3 * x, -delta_n1[CUT] * cut / cut.max(), ":", color="C5", label="beam profile")
    ax.set(xlabel="x (mm)")
axes[1].set_yscale("log")
axes[0].set(ylabel=r"$-\Delta n$ along $y \approx 0$")
axes[0].legend(fontsize="small")
plt.show()
```

On axis tier 2 is about 6 % stronger. Outside the beam the two differ by orders of
magnitude: tier 1 follows the local intensity and falls with the Gaussian, while in tier 2
atoms pumped in the beam fly out of it and carry their Δn along (log panel). This wing is
not exponential, because the kernel is not: between 2 and 6 mm from the axis it falls by
a factor e over 1.1 to 1.5 mm, slower and slower, on the scale of the mean free path
ℓ = 3 mm.

## Model

**Transported state.** These are the 8 ground Zeeman populations p of each Doppler class.
The other variables are local:

- **Optical coherences and excited populations** relax at ≥ Γ = 3.8e7 s⁻¹. An atom moves
  v/Γ ≈ 7 µm during that time, which is below one pixel.
- **Δm ≠ 0 ground coherences** vanish in the Δm = 0 sector.
- **F = 1 ↔ F = 2 coherences** rotate at 6.8 GHz, so they stay local.

The fast block is eliminated exactly. Ordering the tier-1 Liouvillian $L$ ({doc}`obe`, with
$\Gamma_t$ replaced by a local rate $\Gamma_\mathrm{loc}$) as slow rows and columns first,

$$
L = \begin{pmatrix} A & B \\ C & D \end{pmatrix}, \qquad
\frac{\mathrm{d}p}{\mathrm{d}t} = S(I, v_z)\,p + \Gamma_\mathrm{loc}\,p_\mathrm{th}, \qquad
S = A - B D^{-1} C,
$$

where $p$ holds the 8 ground populations of one class, $p_\mathrm{th}$ their thermal value
(1/8 each), and $S$, the Schur complement, is the local pumping generator at intensity $I$
for the class of axial velocity $v_z$
({func}`~alkalichi.pumping.local_pumping`). The readout and trace of the full state become
rows acting on $p$. Hyperfine populations alone are not enough. The Happer spin-exchange term conserves
the nuclear-spin state, so nuclear alignment is a slow mode, and only the walls relax it.

**Transport.** Transport is ballistic, with the steady-state kernel of
[Skupin et al., PRL 98, 263902 (2007), eq. 10](https://arxiv.org/abs/physics/0612200); its
Fourier transform is given in the text after eq. 10:

$$G(r)=\frac{1}{\pi u r}\int_0^\infty e^{-\gamma r/(u\xi)-\xi^2}\,d\xi,\qquad
\tilde G(k)=\frac{\sqrt\pi}{ku}\,\mathrm{erfcx}\!\left(\frac{\gamma}{ku}\right),\qquad
\tilde G(0)=\frac1\gamma .$$

γ is the rate of velocity-randomising collisions. Its default γ_c = R_SE is a modelling
assumption: the velocity-changing cross-section σ_vc is taken equal to the spin-exchange
cross-section σ_SE, which [Shuker et al.](https://arxiv.org/abs/0807.3110) give. The mean free path is then ℓ = u/R_SE = 3.0 mm at 150 °C. Small k gives diffusion
(1/G̃ ≈ γ + u²k²/2γ); large k gives free flight (1/G̃ ≈ uk/√π). Diffusion would be wrong here,
because ℓ is comparable to the waist.

Each collision redraws v⊥ from the Maxwellian and keeps v_z (BGK closure). The populations
$F_j(\mathbf{r})$ of class $j$ at the point $\mathbf{r}$ of the slab, averaged over v⊥, then obey

$$
F_j(\mathbf{r}) = \int G(\mathbf{r} - \mathbf{r}')\,
\big[(\gamma_c + S_j(\mathbf{r}'))\,F_j(\mathbf{r}') + s\big]\,\mathrm{d}^2 r',
\qquad s = \Gamma_\mathrm{loc}\,p_\mathrm{th},
$$

with $S_j(\mathbf{r}') = S(I(\mathbf{r}'), v_{z,j})$. For a uniform beam, $\tilde G(0) = 1/\gamma_c$
turns this into the tier-1 steady state $S_j F_j + s = 0$. This is exact for uniform beams and at first
order in the pumping. Beyond that, it loses the v⊥ memory of an atom across pumping events.

**Wall.** The cell wall depolarises fully
([Walker & Happer, RMP 69, 629 (1997)](https://pages.physics.wisc.edu/~tgwalker/038.rmp.pdf)).
Outside the disk |r| < R = 12.7 mm we set F = p_th. An atom coming from the wall left it
thermal, and a convex cell has no re-crossing, so this thermal reservoir is exact for a
cosine-law wall.

**Local pumping.** S(I, v_z) is tabulated on [0] plus 64 log-spaced nodes per decade. It is
interpolated linearly in I below the first node and linearly in log I above it. v_z is exact
class by class. Γ_loc defaults to 0, because transport replaces transit. Setting
Γ_loc = Γt with no transport reproduces tier 1.

**Slab solve.** Within a slab the field is frozen, and the spin exchange is linear because
⟨S⟩ = 0. So δ = F − p_th solves the linear system

$$\delta - m\,G\circledast[(\gamma_c+S)\delta] = m\,G\circledast[m\,(S-S_0)\,p_{th}],$$

where m is the cell mask (1 inside the cell, 0 outside), $S_0 = S(0, v_z)$ the dark
generator, and $\delta = 0$ in a dark cell. We use JAX GMRES (incremental, restart 30), right-preconditioned
pixel by pixel by (1 − τS)⁻¹. Here τ = ⟨I, G⊛I⟩/⟨I, I⟩ is G̃ averaged over the beam spectrum:
it is 1/γ_c for a wide beam and about w/u for a narrow one. After the solve, the true residual
is checked against 10× the tolerance (default 1e-6), and a failure raises RuntimeError.
δ from the previous slab is the warm start. Finally, as in tier 1 ({doc}`susceptibility`),

$$
\chi(\mathbf{r}) = \sum_j \frac{a_j(\mathbf{r})\cdot F_j(\mathbf{r})}{t_j(\mathbf{r})\cdot F_j(\mathbf{r})},
$$

where the row $a_j$ gives $\tfrac{2Nd^2}{\varepsilon_0\hbar}\,w_j\sum_{g,e}(D_\pi)_{ge}\rho_{eg}/\Omega$
of the full steady state slaved to $F_j$, with $w_j$ the Doppler weight of class $j$, and
the row $t_j$ gives the trace of that state; both are interpolated at the local intensity.

**Grids.** There are two grids:

- **`plane_grid`** zero-pads the caller's window into a periodic box centred on the cell
  axis x = y = 0, wherever the window lies. The box covers the window and the cell plus a 10 %
  margin, and has a 5-smooth FFT size. The convolution is an rfft2 multiplier.
  `nonlocal_medium` raises ValueError if the box does not hold the cell of the transport.
- **`radial_grid`** is an order-0 quasi-discrete Hankel transform
  ([Guizar-Sicairos & Gutiérrez-Vega, JOSA A 21, 53 (2004)](https://doi.org/10.1364/JOSAA.21.000053)),
  used for round beams and waist scans. The Hankel transform treats the convolved field as zero
  beyond the grid radius, so the grid must reach 4 mean free paths beyond the wall (below).

## Limits tested

| Limit | Test | Agreement |
|---|---|---|
| No transport (u = 0), Γ_loc = Γt | tier-1 `susceptibility` pixel by pixel | 1e-10 |
| Uniform beam with transport, no wall | tier-1 `susceptibility` | 1e-10 |
| Dark cell | tier-1 `linear_susceptibility` | 1e-12 |
| Schur reduction, uniform | tier-1 χ(I), χ(0) | 1e-12 |
| Weak Gaussian beam, hyperfine basis, γ_c = R_SE | δ = m G⊛[I S₁ p_th], real-space quadrature of Skupin eq. 10 | 1e-5 |
| ∫G d²r, Hankel transform of G | 1/γ, erfcx form | 1e-6, 1e-8 |
| Ground population, Γ_loc = 0 | Σ_g δ = 0; δ = 0 outside the cell | 1e-11 |
| Off-centre window, x ∈ [−2, 9.8] mm | the same χ as a centred window on the same lattice | 1e-9 (measured 4e-16) |
| Plane 64² window vs radial grid, 2.23 mm beam, 0.5 and 5 W, default table | max \|Δ δχ\| / max \|δχ\| | 3e-4 (measured 1.6e-4, 2.2e-4) |

## Measured at 150 °C, −2 GHz

⁸⁷Rb D2, 150 °C, −2 GHz from F=2→F′=3, 23 Doppler classes, 514 intensity nodes in 1–1e8 W/m²
(1.8 s to build). Transport uses u = 284.5 m/s, γ_c = R_SE = 9.39e4 s⁻¹, ℓ = 3.03 mm, R = 12.7 mm.

| P (W), w = 2.23 mm | tier-2 Δn on axis | tier-1 Δn (Sagle) | ratio |
|---|---|---|---|
| 0.5 | −2.52e-4 | −2.42e-4 | 1.045 |
| 1 | −3.86e-4 | −3.66e-4 | 1.054 |
| 2 | −5.32e-4 | −5.01e-4 | 1.060 |
| 5 | −6.91e-4 | −6.56e-4 | 1.054 |

On axis, tier 2 is about 5 % stronger than tier 1. Pumped atoms also carry Δn into wings that
extend about ℓ beyond the beam, where tier 1 gives zero.

Waist scan, w0 = 0.1–4 mm, P = 0.04–0.56 W as in the experiment of
[Baker-Rasooli, thesis, Sorbonne Université (2025), Fig. 1.8](https://theses.hal.science/tel-05554507/document):
we fit the on-axis
Δn = n2 I/(1 + I/I_s) for each waist and then a power law in w0. With 1σ fit errors:

| | n2 exponent | I_s exponent |
|---|---|---|
| tier 2 | 0.79 ± 0.03 | −0.93 ± 0.03 |
| tier 1 (Sagle Γt) | 0.80 ± 0.03 | −0.98 ± 0.04 |
| Baker-Rasooli (2025), experiment | 1.03 ± 0.08 | −1.10 ± 0.15 |

The local exponents drift with w0: tier 2 gives 0.66 and −0.79 for w0 ≥ 0.5 mm. So a single
power law is only an approximation over 0.1–4 mm.

We repeated the scan at the detuning of that experiment: −2.2 GHz from the ⁸⁵Rb F=3→F′=2/3
crossover, 201 Doppler classes. With 201 classes, tier-1 Δn is within 1e-3 of the 1099-class
default.

| Baker-Rasooli detuning | n2 exponent | I_s exponent |
|---|---|---|
| tier 2 | 0.94 ± 0.04 | −1.03 ± 0.04 |
| tier 1 (Sagle Γt) | 0.97 ± 0.04 | −1.09 ± 0.04 |
| Baker-Rasooli (2025), experiment | 1.03 ± 0.08 | −1.10 ± 0.15 |

At the experiment's detuning, both tiers agree with the measured exponents within the experimental error.
So the exponents depend on the detuning, and ballistic transport changes them only by about 0.04.
Tier 2 gives a larger |n2| and a lower I_s than tier 1 at small waists: at w0 = 0.1 mm, |n2| is
1.12× larger and I_s 0.89×.

## Cost and accuracy of the slab solve

All timings below were measured on an Apple M3 Max, JAX 0.12.1 on CPU in float64, at 150 °C and
−2 GHz, 23 Doppler classes.

**Time per slab.**

| Window | Box | First slab (incl. compile) | Next slab (1 % less power, warm start) |
|---|---|---|---|
| 64² | 150² | 2.4 s | 0.53 s |
| 128² | 300² | 8.3 s | 2.4 s |

**Iterations.** Without the preconditioner, GMRES needs 58–105 matvecs to reach 1e-6; with it,
26–41. A plain (1 − S/γ_c)⁻¹ preconditioner fails at w0 = 0.1 mm (120 matvecs); the τ form needs 33.

**Tolerance.** At 5 W with w = 2.23 mm, the error on Δχ is the following fraction of max |Δχ|:

| GMRES tolerance | Error on Δχ |
|---|---|
| 1e-4 | 3.1e-5 |
| 1e-6 (default) | 3.7e-6 |
| 1e-8 | 8e-11 |

**Box size.** A 5-smooth box size matters. For an rfft2 + irfft2 of 184 fields, a 298² box
(298 = 2 × 149) takes 54 ms and a 300² box takes 12 ms.

**Radial grid radius.** The Hankel transform represents the convolved field only up to the grid
radius R_max, so the transport tail cut beyond it comes back as an error inside the cell. The tail
of G decays on the mean free path ℓ, so `nonlocal_medium` requires R_max ≥ R + 4ℓ
(`RADIAL_WALL_MARGIN`, 24.8 mm at 150 °C). At 5 W, with 15 µm node spacing, the error on δχ
inside the cell, as a fraction of max |δχ|, against a 60 mm grid (rows below 3ℓ against 40 mm,
whose own error is ≤ 3.4e-5):

| R_max − R | w = 2.23 mm | w = 8 mm |
|---|---|---|
| 0.43ℓ (1.3 mm) | 8.9e-4 | 1.1e-2 |
| 1.1ℓ (3.3 mm) | 3.1e-4 | 3.2e-3 |
| 3ℓ | 2.3e-5 | 2.7e-4 |
| 4ℓ (required) | 6.8e-6 | 1.3e-4 |
| 5ℓ | 2.6e-6 | 8.7e-5 |

**Box margin.** The periodic images of the cell sit 2 R (1 + margin) apart, and their
transport tails set the error of the plane grid. Against the radial grid (64² window of 12 mm,
5 W, default table), the error on δχ, as a fraction of max |δχ|, is:

| BOX_MARGIN | Box (64² window) | Error on δχ |
|---|---|---|
| 0.1 (default) | 150² | 2.2e-4 |
| 0.25 | 180² | 6.0e-5 |
| 0.5 | 216² | 1.6e-5 |
| 1.0 | 288² | 8.8e-6 |

The default keeps the box small; 0.25 lowers the error 4× for 1.44× the pixels.
