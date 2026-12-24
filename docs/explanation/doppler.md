---
file_format: mystnb
kernelspec:
  name: python3
---

# Doppler averaging

```{code-cell} python
:tags: [remove-cell]
import figstyle
import matplotlib.pyplot as plt
import numpy as np

%config InlineBackend.figure_formats = ["svg"]
figstyle.apply()
```

An atom moving at velocity $v$ along the beam sees the laser at $\Delta - kv$, with
$\Delta = \omega_L - \omega_0$ the laser detuning from the line centroid and $k = 2\pi/\lambda$.
Its steady state, and so its contribution $\chi_v$ to the susceptibility, depends on $v$.
The vapour's susceptibility is the average over the Maxwell distribution of $v$,

$$
\chi(I) = \int \chi_v(I)\, \frac{e^{-v^2/u^2}}{\sqrt{\pi}\,u}\,\mathrm{d}v
        = \int \chi_{ux}(I)\, \frac{e^{-x^2}}{\sqrt{\pi}}\,\mathrm{d}x,
\qquad u = \sqrt{2k_BT/m},
$$

where $u$ is the most probable speed, $k_B$ the Boltzmann constant, $T$ the temperature,
$m$ the atomic mass and $x = v/u$. Each velocity class is solved independently: transit
and collisions are modelled as rates, not as changes of velocity (see {doc}`tiers` for
what this leaves out). The direct method of
{func}`~alkalichi.table.build_chi_table` solves the steady state of every class at every
intensity; the default pole method sets each class up once and then evaluates it at all
intensities ({doc}`poles`). Both average the classes with the same weights.

At 150 °C the Doppler width $ku/2\pi$ is 365 MHz, twenty times the homogeneous
linewidth. The figure compares the weak-field spectrum of a vapour at rest, all atoms in
the class $v = 0$, with the Doppler-averaged one (150 °C, $w = 2.23$ mm), across the D2
line; dashed lines mark the hyperfine transitions ({doc}`physical-system`).

```{code-cell} python
:tags: [remove-input]
import functools

import jax
import jax.numpy as jnp

from alkalichi.constants import DETUNING_REFERENCES, HZ_PER_MHZ, RB87
from alkalichi.doppler import VELOCITY_CUTOFF, convolution_grid, doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import (
    chi_prefactor,
    coherence_slope,
    collision_rates,
    core_detuning,
    default_velocity_points,
    linear_susceptibility,
)
from alkalichi.table import doppler_tolerance, production_basis

TEMPERATURE = 273.15 + 150.0  # K, reference cell
WAIST = 2.23e-3  # m, 1/e^2 radius of the reference beam
SPAN = (-5.0e9, 8.0e9)  # Hz from F = 2 -> F' = 3: both ground manifolds
REFERENCE_DETUNING = -2.0e9  # Hz, the reference regime of these pages
POINTS_PER_LINEWIDTH = 4  # class-grid nodes per homogeneous FWHM
INDEX_CLIP = 12.0  # 1e-3; the at-rest index reaches 1e-1 and would hide the averaged one
REFERENCE_NODES = 401  # Doppler nodes of the converged reference chi(0)
FINE_NODES = 4801  # x samples of the drawn integrand, spacing 2.5e-3 < gamma_perp / ku
MAX_DRAWN_NODES = 100  # above, the nodes would hide the integrand curve
NODE_SIZE = 4  # pt; markers of the mesh nodes
SIZES = np.arange(5, 46, 2)  # mesh sizes of the convergence figure, odd


def homogeneous_fwhm_hz(basis, rates):
    """Full width at half maximum of one velocity class, 2 gamma_perp / 2 pi, Hz."""
    gamma_perp = (basis.decay_rate["D2"] + float(rates.self_broadening)) / 2 + float(rates.transit)
    return 2 * gamma_perp / (2 * np.pi)


def weak_field(delta, sup, rates, prefactor):
    """Linear chi of every class, from the exact slope of the coherence at Omega = 0."""
    return prefactor * np.asarray(jax.jit(jax.vmap(lambda d: coherence_slope(sup, "D2", d, rates)))(delta))


def hyperfine_transitions():
    """(F, F') mapped to the transition frequency in GHz from F = 2 -> F' = 3, pi light (|F' - F| <= 1)."""
    ground, excited = RB87.ground_shift, RB87.lines["D2"].excited_shift
    offset = RB87.lines["D2"].frequency - DETUNING_REFERENCES["F2_F3p"].frequency
    return {(f, fp): (offset + HZ_PER_MHZ * (excited[fp] - ground[f])) / 1e9
            for f in ground for fp in excited if abs(fp - f) <= 1}


basis = production_basis()
sup = build_superoperators(basis)
rates = collision_rates(basis, "D2", TEMPERATURE, WAIST)
prefactor = float(chi_prefactor(rates.density, basis.reduced_dipole["D2"]))
k = 2 * np.pi / basis.wavelength["D2"]
doppler_width_hz = float(rates.doppler_width) / (2 * np.pi)  # k u / 2 pi

# The weak-field chi of one class on the class grid is the spectrum of a vapour at rest; its
# convolution with the Maxwell distribution is the Doppler average.
step = homogeneous_fwhm_hz(basis, rates) / POINTS_PER_LINEWIDTH
laser, classes, gauss = convolution_grid(SPAN, step, doppler_width_hz)
at_rest = weak_field(jnp.asarray(core_detuning(basis, classes)), sup, rates, prefactor)
averaged = np.convolve(at_rest, gauss, mode="valid")
at_rest = at_rest[(gauss.size - 1) // 2 : -((gauss.size - 1) // 2)]

check = np.argmin(abs(laser - REFERENCE_DETUNING))
reference = complex(linear_susceptibility(
    basis=basis, sup=sup, line="D2", delta=core_detuning(basis, laser[check]), rates=rates,
    mesh=tuple(jnp.asarray(a) for a in doppler_mesh(REFERENCE_NODES))))
transitions = hyperfine_transitions()

fig, (ax_n, ax_a) = plt.subplots(2, 1, figsize=figstyle.TALL_FIGSIZE, sharex=True, layout="constrained")
ax_n.plot(laser / 1e9, 0.5e3 * at_rest.real, color=figstyle.AT_REST_COLOUR, lw=figstyle.AT_REST_LW,
          label=f"atoms at rest (beyond ±{INDEX_CLIP:g} near the lines)")
ax_n.plot(laser / 1e9, 0.5e3 * averaged.real, color=figstyle.DOPPLER_COLOUR, label="Doppler-averaged")
ax_a.semilogy(laser / 1e9, k * at_rest.imag, color=figstyle.AT_REST_COLOUR, lw=figstyle.AT_REST_LW)
ax_a.semilogy(laser / 1e9, k * averaged.imag, color=figstyle.DOPPLER_COLOUR)
for ax in (ax_n, ax_a):
    for at in transitions.values():
        ax.axvline(at, **figstyle.TRANSITION_STYLE)
grounds = sorted({f for f, _ in transitions}, reverse=True)
figstyle.label_top(ax_n, [np.mean([at for (f, _), at in transitions.items() if f == g]) for g in grounds],
                   [f"from F = {g}" for g in grounds])
ax_n.set(ylabel=r"index $n - 1$ ($10^{-3}$)", ylim=(-INDEX_CLIP, INDEX_CLIP))
ax_a.set(ylabel=r"absorption $\alpha$ (m$^{-1}$)", xlabel=figstyle.DETUNING_LABEL)
ax_n.legend(loc="upper left")
plt.show()
print(f"at {laser[check] / 1e9:.3f} GHz: at rest {at_rest[check]:.4e}, averaged {averaged[check]:.4e}, "
      f"linear_susceptibility {reference:.4e}")
```

At rest the six transitions are resolved, each with the Lorentzian shape of its
homogeneous width (the index axis is clipped: at rest $|n - 1|$ reaches $10^{-1}$). The Doppler average replaces each line by its convolution with a
Gaussian of width $ku$: the lines of a ground level merge into one group, and the peak
absorption of an isolated line drops by the factor $\sqrt\pi\,\gamma_\perp/ku$, with
$\gamma_\perp$ the homogeneous half width, in the Doppler limit $\gamma_\perp \ll ku$
({doc}`../derivations/doppler`). Far from resonance the two spectra meet
again, because the Gaussian falls off much faster than the Lorentzian wing: at −2 GHz,
5.5 Doppler widths from the F = 2 group, the average is that of the Lorentzian wing over
classes that are all nearly at rest. This is why the integrand is smooth there and a few
nodes suffice.

## The velocity mesh

alkalichi computes this integral with the trapezoid rule on $x \in [-5, 5]$
({func}`alkalichi.doppler.doppler_mesh`, the mesh of an explicit `n_velocity`; the default mesh
is a shorter rule off resonance and a graded one near it, see the last two sections),

$$
\chi \simeq \sum_{j=-(n-1)/2}^{(n-1)/2} w_j\,\chi_{u x_j}, \qquad
x_j = j h, \quad h = \frac{10}{n-1}, \quad w_j = h\,\frac{e^{-x_j^2}}{\sqrt\pi},
$$

with the two end weights halved; the Gaussian weight at the edges is
$e^{-25} = 1.4\times10^{-11}$ (asserted on a library mesh in {doc}`../derivations/doppler`). The mesh has an odd number $n$ of nodes so that $x = 0$ is
one of them. The figure shows the imaginary part of the integrand
$\chi_{ux}\,e^{-x^2}/\sqrt\pi$ at weak field, at −2 GHz and on the F = 2 → F′ = 3
resonance, with the nodes {func}`~alkalichi.susceptibility.default_velocity_points`
chooses for each.

```{code-cell} python
:tags: [remove-input]
tolerance = doppler_tolerance(basis.wavelength["D2"])


def per_class(x, delta, basis, sup, rates):
    """Weighted weak-field contribution of the velocity class x = v/u."""
    one = (x[None], jnp.ones(1))
    chi = linear_susceptibility(basis=basis, sup=sup, line="D2", delta=delta, rates=rates, mesh=one)
    return chi * jnp.exp(-(x**2)) / jnp.sqrt(jnp.pi)


weighted = jax.jit(jax.vmap(functools.partial(per_class, basis=basis, sup=sup, rates=rates), in_axes=(0, None)))
x_fine = np.linspace(-VELOCITY_CUTOFF, VELOCITY_CUTOFF, FINE_NODES)
fig, axes = plt.subplots(1, 2, figsize=figstyle.PAIR_FIGSIZE, sharey=True, layout="constrained")
for ax, lab in zip(axes, (REFERENCE_DETUNING, 0.0), strict=True):
    delta = core_detuning(basis, lab, "F2_F3p")
    n_nodes = default_velocity_points(basis, "D2", rates, delta, tolerance)
    ax.semilogy(x_fine, np.asarray(weighted(jnp.asarray(x_fine), delta)).imag, color="C0", label="integrand")
    if n_nodes < MAX_DRAWN_NODES:
        x_nodes = doppler_mesh(n_nodes)[0]
        ax.semilogy(x_nodes, np.asarray(weighted(jnp.asarray(x_nodes), delta)).imag, "o", color="C3", ms=NODE_SIZE,
                    label=f"{n_nodes} nodes")
    else:
        ax.plot([], [], ls="none", label=f"{n_nodes} nodes, not drawn")
    ax.set(xlabel="velocity class $x = v/u$")
    ax.legend(loc="upper left", title=f"laser at {lab / 1e9:g} GHz".replace("-", "−"))
axes[0].set(ylabel=r"Im $\chi_{ux}\,e^{-x^2}/\sqrt{\pi}$")
plt.show()
```

At −2 GHz the integrand is smooth: the class resonant with F = 2 → F′ = 3 lies at $x = -5.5$, beyond
the edge of the mesh, where the Gaussian has removed almost all atoms, and the narrow resonances
leave only small bumps. On resonance, each hyperfine line is a Lorentzian peak of half width
$\gamma_\perp/ku \approx 0.02$ in $x$, at a class the Gaussian does not suppress ($x = 0$ for F′ =
3, 0.73 for F′ = 2, 1.16 for F′ = 1), and the trapezoid rule needs a node spacing comparable to that
width.

## How many nodes

The trapezoid rule converges geometrically for a smooth integrand that decays at the
edges. By Poisson summation, its error on one Lorentzian of half width $\gamma_\perp$
centred at $x_r$, averaged over the Gaussian, is the sum of two aliases
({func}`alkalichi.doppler.quadrature_error`), with node spacing $h$ and
$y = \gamma_\perp/(ku)$:

- the pole of the Lorentzian, $\propto e^{-x_r^2 + y^2}\,/\,(e^{2\pi y/h} - 1)$;
- the Gaussian itself, $\propto e^{-\pi^2/h^2}$.

{func}`alkalichi.susceptibility.default_velocity_points` sums this estimate over the weak-field
Lorentzians of every ground–excited pair, with $\gamma_\perp = (\Gamma + \Gamma_\mathrm{self})/2 +
\Gamma_t$, and returns the smallest odd mesh whose estimate is below a tolerance on $|\delta\chi|$.
The tolerance comes from the phase budget of the experiment
({func}`alkalichi.table.doppler_tolerance`): the phase error over a cell of length $L$ is
$kL|\delta\chi|/2$; the budget is π/5000 over 20 cm, a hundredth of π/50, the accuracy the lab
quotes for its interferometric phase measurement (a figure of the lab, not of a publication). The
Doppler average gets one tenth of that budget, with a safety factor 1.15 on the estimate
(`PHASE_TARGET`, `DOPPLER_SHARE` and `DOPPLER_SAFETY` in {mod}`alkalichi.table`). The actual error
reaches 1.006 times the estimate where the estimate exceeds 10⁻¹⁰ of a unit-amplitude line, and the
tolerance is above that: 3.4 × 10⁻⁹ of the summed amplitudes of the line at 150 °C, 3.9 × 10⁻¹⁰ at
200 °C. Below, the estimate leaves out the tails cut at $|x| = 5$, whose error is at most 1.3 ×
10⁻¹¹
([`doppler_safety_floor.py`](https://github.com/taladjidi/alkalichi/blob/490cc882a907ace4bc650958c1104efceb3658c9/docs/research/checks/doppler_safety_floor.py)).

The figure compares the actual error of the weak-field $\chi(0)$ at −2 GHz with that tolerance.

```{code-cell} python
:tags: [remove-input]
delta = core_detuning(basis, REFERENCE_DETUNING, "F2_F3p")
n_chosen = default_velocity_points(basis, "D2", rates, delta, tolerance)


# The weak-field chi on a mesh is the weighted sum of its single-class values: solve every node
# of every mesh in one call, so the solver compiles once, not once per mesh size.
meshes = [doppler_mesh(n) for n in (REFERENCE_NODES, *SIZES)]
class_chi = np.asarray(jax.jit(jax.vmap(lambda x: linear_susceptibility(
    basis=basis, sup=sup, line="D2", delta=delta, rates=rates, mesh=(x[None], jnp.ones(1)))))(
    jnp.asarray(np.concatenate([x for x, _ in meshes]))))
ends = np.cumsum([x.size for x, _ in meshes])
reference, *chi_n = (w @ c for (_, w), c in zip(meshes, np.split(class_chi, ends[:-1]), strict=True))
sizes = SIZES
error = np.abs(np.array(chi_n) - reference)

fig, ax = plt.subplots(layout="constrained")
ax.semilogy(sizes, error, "o-", color="C0", ms=NODE_SIZE, label=r"$|\chi_n(0) - \chi_{401}(0)|$")
ax.axhline(tolerance, color=figstyle.GUIDE_COLOUR, ls="--", label="tolerance")
ax.axvline(n_chosen, color=figstyle.GUIDE_COLOUR, ls=":", label=f"chosen: {n_chosen} nodes")
ax.set(xlabel="number of nodes $n$", ylabel=r"error on $\chi(0)$")
ax.legend(loc="upper right")
plt.show()
print(f"tolerance |delta chi| = {tolerance:.2e}")
```

The estimate is built from the weak-field limit. The test
[`test_default_mesh_nonlinear`](https://github.com/taladjidi/alkalichi/blob/103d8cdfbde415be0eefdef160706a918f91dafa/tests/test_susceptibility.py#L180)
checks that the same mesh also meets the tolerance at saturating intensity.

## Off resonance: a Gauss–Hermite rule

Off resonance the uniform mesh spends its nodes on the Gaussian, not on the light: 15 at −2.5 GHz,
where $\chi_{ux}$ varies little over the thermal distribution. The Gauss–Hermite rule of $n$ nodes
({func}`alkalichi.doppler.hermite_mesh`) has the Gaussian built in: it integrates
$P(x)\,e^{-x^2}/\sqrt{\pi}$ exactly for every polynomial $P$ of degree up to $2n - 1$ ([DLMF
§3.5(v)](https://dlmf.nist.gov/3.5#v)). Its error is therefore set by how well a polynomial follows
$\chi_{ux}$ over the atoms: it falls fast when every resonance lies outside the thermal
distribution, and not at all in practice when one lies inside.

{func}`alkalichi.doppler.hermite_points` takes the smallest rule, from 2 to 16 nodes, whose
weak-field $\chi(0)$ is within a quarter of the tolerance of its exact value, the Faddeeva closed
form of the Voigt profile ({func}`alkalichi.doppler.voigt_error`). The quarter leaves room for
$\chi(I)$, whose error reached 2.7 times the one on $\chi(0)$: over 245 settings of Rb87 D2 the
worst error on $\chi(I)$, from 1 to $10^6$ W/m², was 0.51 of the tolerance. The table builders
then check the rule on $\chi(I)$, as they do the graded mesh (step 2 below), and fall back on the
next mesh when it fails.

## Near resonance: a graded mesh

Near resonance the uniform mesh spends its nodes where nothing happens: the spacing
$\approx y/3$ that one Lorentzian of half width $y = \gamma_\perp/ku \approx 0.02$ needs is
kept over the whole of $x \in [-5, 5]$: 1407 nodes at −0.25 GHz. The default mesh there is
graded instead ({func}`alkalichi.doppler.graded_mesh`): a trapezoid rule in the variable

$$
t(x) = x + \sum_r \operatorname{asinh}\frac{x - x_r}{y},
\qquad
\frac{dt}{dx} = 1 + \sum_r \frac{1}{\sqrt{(x - x_r)^2 + y^2}},
$$

with $x_r$ the poles of the weak-field lines inside the mesh. Uniform steps in $t$ are
steps in $x$ that shrink to a fraction of $y$ on each pole and grow in proportion to the
distance from it, so each Lorentzian is as smooth in $t$ as the Gaussian is, and the rule
keeps the geometric convergence of the trapezoid. The weights are
$w_j = h_t\,e^{-x_j^2} / (\sqrt{\pi}\,dt/dx)$, halved at the two ends.

The size is set in two steps.

1. {func}`alkalichi.doppler.velocity_mesh` takes the smallest size whose weak-field
   $\chi(0)$ is within the tolerance of its exact value
   ({func}`alkalichi.doppler.voigt_error`), and adds a quarter. The uniform mesh is kept when
   it is not larger.
2. $\chi(0)$ does not bound the error at high intensity: a light-shifted feature of width
   $y$ can sit between the poles, as on the F = 1 line (+6.8 GHz from `F2_F3p`) between
   $10^4$ and $3 \times 10^5$ W/m². The table builders therefore compare $\chi(I)$, from
   the pole table at 64 intensities per decade, on the mesh of $n$ nodes and on the mesh
   of $2n - 1$ nodes (the same nodes plus the midpoints in $t$), and double the mesh while
   the two differ by more than the tolerance. The check runs with
   the excitation transfer off, and its mesh also serves the transfer. It needs the native pole
   table: without it (extension not built, fine-structure levels on, or a basis whose pole
   rank is below {func}`alkalichi.native.min_rank`) the default stays uniform.

| Detuning from `F2_F3p` | Uniform | Default |
|---|---|---|
| −5 GHz | 15 | 4 (Gauss–Hermite) |
| −2.5 GHz | 15 | 6 (Gauss–Hermite) |
| −2 GHz | 19 | 10 (Gauss–Hermite) |
| −1 GHz | 1097 | 92 (graded) |
| −0.25 GHz | 1407 | 119 (graded) |
| 0 GHz | 1419 | 119 (graded) |
| +6.8 GHz | 1337 | 433 (graded, doubled twice) |

(Rb87 D2, 150 °C, tier-1 rates at a 2.23 mm waist; the counts of
`tests/test_table.py::test_default_mesh`, which also checks $\chi(I)$ against
a uniform mesh of 8001 nodes.) An explicit `n_velocity` always gives the uniform mesh.

The one-beam pumping table of the nonlocal slab
({func}`~alkalichi.pumping.build_pumping_table`) takes a smaller graded mesh. Its solver leaves
$10^{-5}$ of the light-induced change $\chi(I) - \chi(0)$, which at 150 °C and 5 W is 700 to 2800 times the
tolerance above between −1 and 0 GHz, so a finer mesh costs time and brings nothing. It starts from the graded
meshes whose weak-field $\chi(0)$ misses by $10^{-5}$, then $10^{-6}$, of itself, and keeps the first one that
agrees with the next to $10^{-5}$ of $\chi(I) - \chi(0)$ at every intensity (or to the tolerance). A
Gauss–Hermite rule, small already, is sized to the tolerance as before; only its check on $\chi(I)$ is looser,
which keeps it where the tolerance refused it (+3 GHz, intensities to $10^8$ W/m²: 5 classes in place of 15,
with an error of $4 \times 10^{-7}$ of the change).

| Detuning from `F2_F3p` | Classes, χ(I) table | Classes, pumping table | Slab, before | Slab, after |
|---|---|---|---|---|
| −2.5 GHz | 6 | 6 | – | – |
| −1.5 GHz | 54 | 44 | 90 ms | 75 ms |
| −1 GHz | 92 | 67 | 151 ms | 113 ms |
| −0.25 GHz | 119 | 74 | 193 ms | 123 ms |
| 0 GHz | 119 | 89 | 191 ms | 146 ms |
| +0.5 GHz | 107 | 79 | 176 ms | 131 ms |

(Rb87 D2, 150 °C; a marched slab of 256² pixels over 12.8 mm, 5 W, waist 2.23 mm, `"cuda"` on an RTX 3050,
2026-12-23.) From 80 to 170 °C and −4 to +3 GHz the change of mesh moves $\chi$ of the slab by at most
$6 \times 10^{-7}$ of the light-induced change at 5 W. The check leaves radiation trapping out. With
trapping rates of 0 to $2.6 \times 10^9$ s⁻¹ (100 to 170 °C, same detunings, 135 cases against a uniform mesh of 3001
classes), the local $\chi$ is still within the tolerance, or within $1.3 \times 10^{-5}$ of the change at every intensity.

{func}`~alkalichi.pumping.build_two_beam_table` never takes a graded mesh, and takes a Gauss–Hermite
rule only where a check over the table's intensities passes: a strong defect beam can shift a line
into the thermal distribution, which the weak-field estimate does not see. $\chi(I_f, I_d)$ of both
lines, on a table of one node per decade and at transit rates $10^3$, $10^5$ s⁻¹ and infinity, must
stay within the tolerance of the one on a mesh four times finer. The first rule that passes is kept.
When none does, the uniform mesh is halved in step until $\chi$ at $10^3$ and $10^5$ s⁻¹ moves by
less than $10^{-5}$ of its light-induced change (or twice the weak-field tolerance), with a warning
that gives the class count. The refinement stops before a table of 4 GB
(`pumping.MESH_TABLE_BYTES`). A uniform mesh that already makes a larger one is kept, with a warning
that gives its size: near a line, fewer classes would miss the tolerance. The check and the
refinement need the native extension; without it the uniform mesh is taken as it is, with only the
warning on its size. Near resonance the uniform mesh already passes, but for −2.5 / −2 GHz at 80 °C
(333 classes, refined to 665); under a defect beam of 3 × 10⁷ W/m² it grows from 15 classes to 225
at +3 / +2 GHz (fluid / defect, 146 °C). At an infinite rate the mesh does not set the error: a
class whose populations grow switches how it is solved (`pumping.GROWTH_RATE_LIMIT`), which leaves
up to 6 % of the change (170 °C, −1 / +2 GHz; under 1 % in the 45 other cases that converged, 80 to
170 °C). Between the nodes of that coarse table the error can exceed the tolerance slightly (1.6
times it in the worst case found).
