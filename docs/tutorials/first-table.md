---
file_format: mystnb
kernelspec:
  name: python3
---

# Your first χ(I) table

In this tutorial we compute how the susceptibility $\chi$ of a hot ⁸⁷Rb vapour changes
with the light intensity $I$, and read from it the index change and the absorption of
the vapour. We take the reference regime of these pages: the D2 line at 780 nm, a cell at
150 °C, a beam of waist 2.23 mm, and a laser 2 GHz below the F = 2 → F′ = 3 transition.

Run the cells in order, in a notebook or a Python session started with `uv run` from
the clone (see {doc}`../index` for the install). Each step says what you should see.

## Imports

```{code-cell} python
import matplotlib.pyplot as plt
import numpy as np

from alkalichi.table import build_chi_table, interpolate_chi, table_intensities
```

```{code-cell} python
:tags: [remove-cell]
%config InlineBackend.figure_formats = ["svg"]
plt.style.use("tableau-colorblind10")
plt.rcParams.update({"figure.facecolor": "white", "figure.figsize": (6.4, 3.6)})
```

## Build the table

{func}`~alkalichi.table.build_chi_table` takes the temperature in kelvin, the beam
waist in metres and the laser detuning in hertz, measured from the ⁸⁷Rb F = 2 → F′ = 3
transition.

```{code-cell} python
table = build_chi_table(temperature=273.15 + 150.0, waist=2.23e-3, detuning=-2.0e9)
print(table.n_points, "intensities from", table.intensity_min, "to", table.intensity_max, "W/m^2")
print(table.n_velocity, "velocity classes")
print("method:", table.method)
print("chi(0) =", table.chi_zero)
```

You should see 3073 intensities from 1 to 10⁶ W/m², 23 velocity classes, the method
`"poles"` (or `"direct"` if the native library is not built: the numbers are the same,
it is only slower), and $\chi(0) \approx 2.80\times10^{-3} + 1.16\times10^{-5}\,i$.
`table.chi` holds $\chi$ at each intensity of the grid and `table.chi_zero` the
weak-field value $\chi(0)$.

## Plot the index change and the absorption

The index change caused by the light is
$\Delta n(I) = \tfrac12\operatorname{Re}[\chi(I) - \chi(0)]$, and the intensity
absorption coefficient is $\alpha(I) = k\operatorname{Im}\chi(I)$, with
$k = 2\pi/\lambda$. {func}`~alkalichi.table.table_intensities` gives the intensities of
the grid.

```{code-cell} python
intensity = table_intensities(table.intensity_min, table.intensity_max, table.n_points)
k = 2 * np.pi / table.wavelength
delta_n = 0.5 * (table.chi.real - table.chi_zero.real)
alpha = k * table.chi.imag
alpha_zero = k * table.chi_zero.imag

fig, (ax_n, ax_a) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
ax_n.semilogx(intensity, delta_n * 1e4)
ax_n.set(xlabel="intensity $I$ (W/m$^2$)", ylabel=r"$\Delta n$ ($10^{-4}$)", title="index change")
ax_a.semilogx(intensity, alpha, color="C1")
ax_a.axhline(alpha_zero, color="0.5", ls="--", label=r"$\alpha_0 = k\,\mathrm{Im}\,\chi(0)$")
ax_a.set(xlabel="intensity $I$ (W/m$^2$)", ylabel=r"$\alpha$ (m$^{-1}$)", title="absorption")
ax_a.legend()
plt.show()
print(f"n2 = Delta n / I at the lowest intensity: {delta_n[0] / intensity[0]:.3e} m^2/W")
print(f"Delta n at {intensity[-1]:.0e} W/m^2: {delta_n[-1]:.3e}")
print(f"alpha_0 = {alpha_zero:.1f} m^-1; alpha at {intensity[-1]:.0e} W/m^2: {alpha[-1]:.1f} m^-1")
```

You should see $\Delta n$ start at zero and fall linearly with $I$ at first, with
$n_2 = \Delta n / I \approx -5.99\times10^{-9}$ m²/W, then more and more slowly, down
to about $-7.1\times10^{-4}$ at 10⁶ W/m²; and $\alpha$ start at
$\alpha_0 \approx 93.2$ m⁻¹ and fall to about 30 m⁻¹ at 10⁶ W/m².
The negative $\Delta n$ means the vapour is self-defocusing here; why it saturates, and
why index and absorption saturate differently, is explained in
{doc}`../explanation/susceptibility`.

## Read the table at a beam's intensity

{func}`~alkalichi.table.interpolate_chi` evaluates the table at any intensity. A 1 W
Gaussian beam of waist $w$ has the peak intensity $2P/(\pi w^2)$:

```{code-cell} python
power, waist = 1.0, 2.23e-3  # W, m
peak = 2 * power / (np.pi * waist**2)
chi_peak = interpolate_chi(table, peak)
print(f"peak intensity {peak:.3e} W/m^2")
print(f"Delta n at the peak: {0.5 * (chi_peak.real - table.chi_zero.real):.3e}")
print(f"alpha at the peak: {k * chi_peak.imag:.1f} m^-1")
```

You should see a peak intensity of $1.28\times10^5$ W/m², where
$\Delta n \approx -3.66\times10^{-4}$ and $\alpha \approx 59.5$ m⁻¹, below $\alpha_0$.

```{code-cell} python
:tags: [remove-cell]
# The numbers the text quotes, to the digits it gives.
assert (table.n_points, table.intensity_min, table.intensity_max, table.n_velocity) == (3073, 1.0, 1e6, 23)
assert table.method in ("poles", "direct")
assert (f"{table.chi_zero.real:.2e}", f"{table.chi_zero.imag:.2e}") == ("2.80e-03", "1.16e-05")
assert (f"{delta_n[0] / intensity[0]:.2e}", f"{delta_n[-1]:.1e}") == ("-5.99e-09", "-7.1e-04")
assert (f"{alpha_zero:.1f}", f"{alpha[-1]:.0f}") == ("93.2", "30")
assert (f"{peak:.2e}", f"{0.5 * (chi_peak.real - table.chi_zero.real):.2e}", f"{k * chi_peak.imag:.1f}") == ("1.28e+05", "-3.66e-04", "59.5")
```

## What you learned

- {func}`~alkalichi.table.build_chi_table` gives $\chi$ on a log-spaced intensity grid
  and the exact $\chi(0)$; `table.method` tells which algorithm computed it.
- $\operatorname{Re}\chi$ gives the index change, $\operatorname{Im}\chi$ the absorption.
- {func}`~alkalichi.table.interpolate_chi` evaluates the table at any intensity.

Next, {doc}`use the table in a propagation <../how-to/use-table>`,
{doc}`change the cell parameters <../how-to/cell-parameters>`, or read
{doc}`../explanation/physical-system`.
