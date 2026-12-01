---
file_format: mystnb
kernelspec:
  name: python3
---

# Doppler averaging

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt
import numpy as np

%config InlineBackend.figure_formats = ["svg"]
plt.style.use("tableau-colorblind10")
plt.rcParams.update({"figure.facecolor": "white", "figure.figsize": (6.4, 3.6)})
```

An atom moving at velocity $v$ along the beam sees the laser at $\Delta - kv$. Its steady
state, and so its contribution $\chi_v$ to the susceptibility, depends on $v$. The
vapour's susceptibility is the average over the Maxwell distribution of $v$,

$$
\chi(I) = \int \chi_v(I)\, \frac{e^{-v^2/u^2}}{\sqrt{\pi}\,u}\,\mathrm{d}v
        = \int \chi_{ux}(I)\, \frac{e^{-x^2}}{\sqrt{\pi}}\,\mathrm{d}x,
\qquad u = \sqrt{2k_BT/m}.
$$

Each velocity class is solved independently: transit and collisions are modelled as
rates, not as changes of velocity (see {doc}`tiers` for what this leaves out).

## The velocity mesh

alkalichi computes this integral with the trapezoid rule on $x \in [-6, 6]$
({func}`alkalichi.doppler.doppler_mesh`); the Gaussian weight at the edges is
$e^{-36} = 2.3\times10^{-16}$. The mesh has an odd number of nodes so that $x = 0$ is one
of them. The figure shows the integrand $\chi_{ux}\,e^{-x^2}/\sqrt\pi$ at
$I = 10^3$ W/m² in the reference regime (150 °C, $w = 2.23$ mm, −2 GHz from F = 2 → F′ = 3)
and the nodes chosen for it.

```{code-cell} python
:tags: [remove-input]
import jax
import jax.numpy as jnp

from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import (
    collision_rates,
    core_detuning,
    default_velocity_points,
    linear_susceptibility,
    susceptibility,
)
from alkalichi.table import doppler_tolerance, production_basis

basis = production_basis()
sup = build_superoperators(basis)
rates = collision_rates(basis, "D2", 273.15 + 150.0, 2.23e-3)
delta = core_detuning(basis, -2.0e9, "F2_F3p")
tolerance = doppler_tolerance(basis.wavelength["D2"])
n_chosen = default_velocity_points(basis, "D2", rates, delta, tolerance)


def per_class(x, intensity=1e3):
    """Weighted contribution of the velocity class x = v/u."""
    one = (x[None], jnp.ones(1))
    chi = susceptibility(intensity, basis=basis, sup=sup, line="D2", delta=delta, rates=rates, mesh=one)
    return chi * jnp.exp(-(x**2)) / jnp.sqrt(jnp.pi)


x_fine = np.linspace(-6, 6, 2401)
x_nodes, _ = doppler_mesh(n_chosen)
fine = np.asarray(jax.jit(jax.vmap(per_class))(jnp.asarray(x_fine)))
nodes = np.asarray(jax.jit(jax.vmap(per_class))(jnp.asarray(x_nodes)))
resonance = 2 * np.pi * -2.0e9 / float(rates.doppler_width)  # x where Delta - k v = 0

fig, (ax_re, ax_im) = plt.subplots(2, 1, figsize=(6.4, 5), sharex=True, layout="constrained")
ax_re.plot(x_fine, fine.real * 1e3, color="C0")
ax_re.plot(x_nodes, nodes.real * 1e3, "o", color="C1", ms=4, label=f"{n_chosen} nodes")
ax_im.semilogy(x_fine, fine.imag, color="C0")
ax_im.semilogy(x_nodes, nodes.imag, "o", color="C1", ms=4)
ax_re.set(ylabel=r"Re, $10^{-3}$")
ax_im.set(xlabel="velocity class $x = v/u$", ylabel="Im")
ax_re.legend()
fig.suptitle(r"weighted contribution $\chi_{ux}\,e^{-x^2}/\sqrt{\pi}$ at $I = 10^3$ W/m$^2$")
plt.show()
print(f"{n_chosen} nodes; F=2 -> F'=3 is resonant for the class x = {resonance:.2f}")
```

The integrand is smooth because the laser is several Doppler widths from every
resonance: the class that would be resonant with F = 2 → F′ = 3 lies at $|x| > 5$,
where the Gaussian has removed almost all atoms. The narrow resonances still leave a
mark in $\operatorname{Im}\chi_v$, which is why $\operatorname{Im}$ is drawn on a log
scale.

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
20 cm, a hundredth of the π/50 accuracy of the interferometric measurement, and the
Doppler average gets one tenth of it, with a safety factor 1.15 on the estimate
(`alkalichi/table.py`, `PHASE_TARGET`, `DOPPLER_SHARE`, `DOPPLER_SAFETY`).

The figure compares the actual error of the weak-field $\chi(0)$ with that tolerance.

```{code-cell} python
:tags: [remove-input]
linear = jax.jit(lambda mesh: linear_susceptibility(
    basis=basis, sup=sup, line="D2", delta=delta, rates=rates, mesh=mesh))


def chi_zero(n):
    return complex(linear(tuple(jnp.asarray(a) for a in doppler_mesh(n))))


reference = chi_zero(401)
sizes = np.arange(5, 46, 2)
error = np.array([abs(chi_zero(n) - reference) for n in sizes])

fig, ax = plt.subplots(layout="constrained")
ax.semilogy(sizes, error, "o-", ms=4, label=r"$|\chi_n(0) - \chi_{401}(0)|$")
ax.axhline(tolerance, color="C1", ls="--", label="tolerance")
ax.axvline(n_chosen, color="C2", ls=":", label=f"chosen: {n_chosen} nodes")
ax.set(xlabel="number of nodes $n$", ylabel=r"error on $\chi(0)$")
ax.legend()
plt.show()
print(f"tolerance |delta chi| = {tolerance:.2e}")
```

The estimate is built from the weak-field limit. The test
[`test_default_mesh_nonlinear`](https://github.com/taladjidi/alkalichi/blob/103d8cdfbde415be0eefdef160706a918f91dafa/tests/test_susceptibility.py#L180)
checks that the same mesh also meets the tolerance at saturating intensity.
