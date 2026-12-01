---
file_format: mystnb
kernelspec:
  name: python3
---

# From density matrix to refractive index

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt
import numpy as np

%config InlineBackend.figure_formats = ["svg"]
plt.style.use("tableau-colorblind10")
plt.rcParams.update({"figure.facecolor": "white", "figure.figsize": (6.4, 3.6)})
```

## Susceptibility

The light field $E = \tfrac12\mathcal{E}e^{-i\omega t} + \mathrm{c.c.}$ drives a
polarisation $P = \varepsilon_0\chi E$ of the vapour. For a single transition of dipole
$\mu$, $\chi = 2N\mu\rho_{eg}/(\varepsilon_0\mathcal{E})$
([Aladjidi 2023, §3.2.1](https://theses.hal.science/tel-04391272)). alkalichi sums this
over all the $\pi$ transitions of the D2 line, with $\mu$ written in units of the reduced
dipole $d = \langle J\|er\|J'\rangle$ = 3.584 × 10⁻²⁹ C m
([Steck Table 7](https://steck.us/alkalidata/rubidium87numbers.pdf)), and averages over
velocities with weights $w_v$ ({doc}`doppler`):

$$
\chi(I) = \frac{2Nd^2}{\varepsilon_0\hbar}\sum_v w_v\,
\frac{\sum_{g,e} (D_\pi)_{ge}\,\rho^{(v)}_{eg}(I)}{\Omega(I)},
\qquad \Omega = \frac{d}{\hbar}\sqrt{\frac{2I}{c\varepsilon_0}},
$$

({func}`~alkalichi.susceptibility.chi_prefactor`,
{func}`~alkalichi.susceptibility.rabi_frequency`). Since $\rho_{eg} \propto \Omega$ at
weak field, the ratio has a finite limit; alkalichi computes $\chi(0)$ from the exact
derivative of the steady state at $\Omega = 0$
({func}`~alkalichi.susceptibility.linear_susceptibility`), and the initial slope
$\mathrm{d}\chi/\mathrm{d}I$ at $I = 0$ from its third derivative
({func}`~alkalichi.susceptibility.intensity_slope`).

## Index and absorption

The field propagates as $e^{i n k z}$ with $n = \sqrt{1+\chi}$ and $k = 2\pi/\lambda$.
Here $|\chi| \approx 3\times10^{-3}$, so to first order

$$
n \simeq 1 + \tfrac12\operatorname{Re}\chi, \qquad
\alpha = k\operatorname{Im}\chi,
$$

with $\alpha$ the attenuation coefficient of the **intensity**,
$\mathrm{d}I/\mathrm{d}z = -\alpha I$. The thesis defines
$\alpha = k_0\operatorname{Im}\sqrt{1+\chi}$ (§1.1.1), which is the attenuation of the
field amplitude, half of this one. A positive $\operatorname{Im}\chi$ is absorption; a
laser below resonance (red detuned) sees $\operatorname{Re}\chi > 0$.

## Why χ(I) is not a Kerr law

The usual model of a hot vapour is a saturable Kerr medium. The thesis (§3.3.3) uses
$\Delta n = n_2 I/(1+I/I_s)$; the comparison model below also gives the absorption the same
saturation intensity $I_s$:

$$
\Delta n(I) = \frac{n_2 I}{1 + I/I_s}, \qquad \alpha(I) = \frac{\alpha_0}{1 + I/I_s}.
$$

If this held, inverting each relation with the exact $\chi(I)$ would give the same
constant $I_s$ at every intensity. The figure does this inversion for the reference
regime (150 °C, $w = 2.23$ mm, −2 GHz from F = 2 → F′ = 3), with $n_2$ the exact initial
slope $\tfrac12\operatorname{Re}\,\mathrm{d}\chi/\mathrm{d}I$ and $\alpha_0 = k\operatorname{Im}\chi(0)$.

```{code-cell} python
:tags: [remove-input]
import jax.numpy as jnp

from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import collision_rates, core_detuning, intensity_slope
from alkalichi.table import build_chi_table, production_basis, table_intensities

temperature, waist, detuning = 273.15 + 150.0, 2.23e-3, -2.0e9
table = build_chi_table(temperature, waist, detuning, points_per_decade=32)
intensity = table_intensities(table.intensity_min, table.intensity_max, table.n_points)
basis = production_basis()
slope = complex(intensity_slope(
    basis=basis, sup=build_superoperators(basis), line="D2",
    delta=core_detuning(basis, detuning), rates=collision_rates(basis, "D2", temperature, waist),
    mesh=tuple(jnp.asarray(a) for a in doppler_mesh(table.n_velocity))))
delta_n = 0.5 * (table.chi.real - table.chi_zero.real)
n2 = 0.5 * slope.real
saturation_index = intensity / (n2 * intensity / delta_n - 1)
saturation_absorption = intensity / (table.chi_zero.imag / table.chi.imag - 1)
keep = intensity >= 10.0  # below, both inversions are ratios of tiny differences

fig, ax = plt.subplots(layout="constrained")
ax.loglog(intensity[keep], saturation_index[keep], label=r"from the index, $\Delta n(I)$")
ax.loglog(intensity[keep], saturation_absorption[keep], "--", label=r"from the absorption, $\alpha(I)$")
ax.set(xlabel="intensity $I$ (W/m$^2$)", ylabel="effective $I_s$ (W/m$^2$)")
ax.legend()
plt.show()
print(f"n2 = {n2:.3e} m^2/W, alpha_0 = {2 * np.pi / table.wavelength * table.chi_zero.imag:.1f} m^-1")
ratio = saturation_absorption[keep] / saturation_index[keep]
print(f"I_s(absorption) / I_s(index) from {ratio[0]:.2f} to {ratio[-1]:.2f}")
```

The two effective saturation intensities differ by a factor that grows across the range
(printed above), and neither is constant. The physical reason is optical
pumping between two ground levels: atoms pumped out of F = 2 are not removed, they move
to F = 1, whose transitions are 6.8 GHz further. There they still contribute to the
index, which falls off as $1/\Delta$, but hardly to the absorption, which falls off as
$1/\Delta^2$. Index and absorption therefore saturate with different laws, and the
Doppler average mixes velocity classes that saturate at different intensities.
This is why alkalichi returns the full complex $\chi(I)$ as a table, and why the medium
step of a propagation should use it directly ({doc}`tiers`).
