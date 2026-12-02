---
file_format: mystnb
kernelspec:
  name: python3
---

# Direct and pole methods

{func}`~alkalichi.table.build_chi_table` has two algorithms for the same $\chi(I)$,
chosen by `method=`. This page explains what each one computes and why the pole method,
the default when the native library is built, is much faster for a table of many
intensities.

## The direct method

For each velocity class $v$ and each intensity, the direct method (`method="direct"`,
in JAX) builds the Liouvillian $L$ of {doc}`obe`, solves the linear system of the
steady state for the density matrix, and reads the optical coherence. $\chi(I)$ is then
the weighted sum over the classes ({doc}`doppler`). A table of $N_I$ intensities and
$N_v$ classes costs $N_I N_v$ dense solves of the full system.

## The pole method

The intensity enters $L$ only through the Rabi frequency, and linearly:
$L(\Omega) = A + \Omega R$, where $A$ collects every term but the light coupling. The
variables split into two sectors: an even one, $x_e$, that holds the populations and
the thermal source, and an odd one, $x_o$, that holds the optical coherences read by
$\chi$. $A$ maps each sector to itself and $R$ only couples one to the other. The steady state is

$$A_e x_e + \Omega R_{eo} x_o = b_e, \qquad A_o x_o + \Omega R_{oe} x_e = 0 .$$

Eliminating $x_o = -\Omega A_o^{-1} R_{oe} x_e$ leaves
$(1 - \Omega^2 K)\,x_e = A_e^{-1} b_e$ with $K = A_e^{-1} R_{eo} A_o^{-1} R_{oe}$:
the coherence per Rabi frequency depends on $\Omega$ only through $\Omega^2$, that is
through $I$. $R_{oe}$ has low rank $r$, so $K$ acts on an $r$-dimensional subspace,
where it is an $r \times r$ matrix $H$. With the eigenvalues $\mu_j$ of $H$ and residues
$\gamma_j$ that fold in the source and the readout, the coherence of one class is a sum
of poles in $\Omega^2$:

$$\frac{\rho_{eg}(\Omega)}{\Omega} = \sum_{j=1}^{r} \frac{\gamma_j}{1 - \Omega^2 \mu_j},
\qquad
\chi(I) = \frac{2Nd^2}{\varepsilon_0\hbar} \sum_v w_v \sum_j
\frac{\gamma_{vj}}{1 - \Omega^2 \mu_{vj}} .$$

Each class costs one reduction and one $r \times r$ eigenproblem, whatever the number
of intensities; each intensity then costs $r N_v$ complex divisions. The same numbers give
$\chi(0)$ from $\sum_j \gamma_j$ and the low-intensity slope $\mathrm{d}\chi/\mathrm{d}I$
from $\sum_j \gamma_j \mu_j$, in closed form.

When the eigenvectors of $H$ are ill-conditioned (condition number above $10^8$), the
class falls back to a factorisation per intensity of the reduced system; a singular
class makes {func}`~alkalichi.table.build_chi_table` raise `ValueError`. The pole method
runs in the native C++ library ({func}`alkalichi.native.available` tells whether it is
built); {doc}`../how-to/performance` gives the timings.

## Check: poles against the direct solve

For the reference regime (150 °C, $w$ = 2.23 mm, −2 GHz) and three velocity classes,
compare the pole sum with the steady-state coherence of the direct solve:

```{code-cell} python
import numpy as np

from alkalichi import native
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import coherence, collision_rates, core_detuning, rabi_frequency
from alkalichi.table import production_basis

basis = production_basis()
sup = build_superoperators(basis)
rates = collision_rates(basis, "D2", 423.15, 2.23e-3)
x = np.array([0.0, -1.0, 1.0])  # classes, in units of the most probable speed
theta = np.asarray(native.velocity_theta(core_detuning(basis, -2.0e9), rates, x))
p = native.poles(native.plan(sup, "D2", basis), theta)
print(f"system size {sup.constant.shape[0]}, rank r = {p['mu'].shape[1]}, status {p['status']}")

intensity = np.logspace(0, 6, 7)  # W/m^2
rabi = np.asarray(rabi_frequency(intensity, basis.reduced_dipole["D2"]))
for v in range(x.size):
    pole_sum = (p["gamma"][v] / (1 - rabi[:, None] ** 2 * p["mu"][v])).sum(axis=1)
    solved = np.array([complex(coherence(r, sup=sup, line="D2", detuning=theta[v, 1], rates=rates)) / r for r in rabi])
    print(f"class x = {x[v]:+.0f}: max relative difference {np.max(np.abs(pole_sum / solved - 1)):.1e}")
```

The two agree to rounding (status 0 means every class used the poles). On the production
Zeeman tables (512 points per decade, default mesh) the pole and direct methods agree to
2.5 × 10⁻¹⁴ relative on every node at −2 GHz and 4 × 10⁻¹² on resonance, where the
largest difference, 2.2 × 10⁻¹⁵ in χ, is 3 × 10⁴ times below the Doppler tolerance
(`doppler_tolerance`, 6.8 × 10⁻¹¹).
