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
REST_LW = 0.8  # pt; thin curve of the atoms at rest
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
ax_n.plot(laser / 1e9, 0.5e3 * at_rest.real, color=figstyle.AT_REST_COLOUR, lw=REST_LW,
          label=f"atoms at rest (beyond ±{INDEX_CLIP:g} near the lines)")
ax_n.plot(laser / 1e9, 0.5e3 * averaged.real, color=figstyle.DOPPLER_COLOUR, label="Doppler-averaged")
ax_a.semilogy(laser / 1e9, k * at_rest.imag, color=figstyle.AT_REST_COLOUR, lw=REST_LW)
ax_a.semilogy(laser / 1e9, k * averaged.imag, color=figstyle.DOPPLER_COLOUR)
for ax in (ax_n, ax_a):
    for at in transitions.values():
        ax.axvline(at, **figstyle.TRANSITION_STYLE)
top = ax_n.secondary_xaxis("top")
grounds = sorted({f for f, _ in transitions}, reverse=True)
top.set_xticks([np.mean([at for (f, _), at in transitions.items() if f == g]) for g in grounds],
               [f"from F = {g}" for g in grounds], fontsize=figstyle.LEGEND_SIZE)
top.tick_params(length=0, pad=1)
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

alkalichi computes this integral with the trapezoid rule on $x \in [-6, 6]$
({func}`alkalichi.doppler.doppler_mesh`),

$$
\chi \simeq \sum_{j=-(n-1)/2}^{(n-1)/2} w_j\,\chi_{u x_j}, \qquad
x_j = j h, \quad h = \frac{12}{n-1}, \quad w_j = h\,\frac{e^{-x_j^2}}{\sqrt\pi},
$$

with the two end weights halved; the Gaussian weight at the edges is
$e^{-36} = 2.3\times10^{-16}$ (asserted on a library mesh in {doc}`../derivations/doppler`). The mesh has an odd number $n$ of nodes so that $x = 0$ is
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

At −2 GHz the integrand is smooth: the class resonant with F = 2 → F′ = 3 lies at
$x = -5.5$, where the Gaussian has removed almost all atoms, and the narrow resonances
leave only small bumps. On resonance, each hyperfine line is a Lorentzian peak of half
width $\gamma_\perp/ku \approx 0.02$ in $x$, at a class the Gaussian does not suppress
($x = 0$ for F′ = 3, 0.73 for F′ = 2, 1.16 for F′ = 1), and the trapezoid rule needs
a node spacing comparable to that width.

## How many nodes

The trapezoid rule converges geometrically for a smooth integrand that decays at the
edges. By Poisson summation, its error on one Lorentzian of half width $\gamma_\perp$
centred at $x_r$, averaged over the Gaussian, is the sum of two aliases
({func}`alkalichi.doppler.quadrature_error`), with node spacing $h$ and
$y = \gamma_\perp/(ku)$:

- the pole of the Lorentzian, $\propto e^{-x_r^2 + y^2}\,/\,(e^{2\pi y/h} - 1)$;
- the Gaussian itself, $\propto e^{-\pi^2/h^2}$.

{func}`alkalichi.susceptibility.default_velocity_points` sums this estimate over the
weak-field Lorentzians of every ground–excited pair, with
$\gamma_\perp = (\Gamma + \Gamma_\mathrm{self})/2 + \Gamma_t$, and returns the smallest
odd mesh whose estimate is below a tolerance on $|\delta\chi|$. The tolerance comes from
the phase budget of the experiment ({func}`alkalichi.table.doppler_tolerance`): the
phase error over a cell of length $L$ is $kL|\delta\chi|/2$; the budget is π/5000 over
20 cm, a hundredth of π/50, the accuracy the lab quotes for its interferometric phase
measurement (a figure of the lab, not of a publication). The Doppler average gets one
tenth of that budget, with a safety factor 1.15 on the estimate (`PHASE_TARGET`,
`DOPPLER_SHARE` and `DOPPLER_SAFETY` in {mod}`alkalichi.table`). 1.15 covers the largest
ratio of actual to estimated error, 1.14, measured where the estimate exceeds 10⁻¹² of a
unit-amplitude line; below, the ratio reaches 2.2, and 13 between 10⁻¹⁴ and 10⁻¹³ (the
floor of the scan), on errors of at most 1.05 × 10⁻¹², 6.1 × 10⁻¹³ of the line's peak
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
