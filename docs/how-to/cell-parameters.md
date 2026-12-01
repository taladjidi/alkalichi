---
file_format: mystnb
kernelspec:
  name: python3
---

# Change the temperature, waist or detuning

The cell enters a table through three arguments of
{func}`~alkalichi.table.build_chi_table`: `temperature` in K, `waist` (the 1/e² intensity
radius) in m, and `detuning` in Hz from `detuning_reference`.

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt

%config InlineBackend.figure_formats = ["svg"]
plt.style.use("tableau-colorblind10")
plt.rcParams.update({"figure.facecolor": "white", "figure.figsize": (6.4, 3.6)})
```

## See the rates a cell gives

The temperature sets the density, the self-broadening, the Doppler width and the
spin-exchange rate; the waist sets only the transit rate. Look at them with
{func}`~alkalichi.susceptibility.collision_rates`:

```{code-cell} python
from alkalichi.susceptibility import collision_rates
from alkalichi.table import production_basis

basis = production_basis()
for temperature in (393.15, 423.15):
    for waist in (1.0e-3, 2.23e-3):
        r = collision_rates(basis, "D2", temperature, waist)
        print(f"T = {temperature} K, w = {waist * 1e3:.2f} mm: N = {float(r.density):.2e} m^-3, "
              f"Gamma_t = {float(r.transit):.2e} s^-1, R_SE = {float(r.ground_relaxation):.2e} s^-1")
```

## Scan a parameter

Build one table per value. A coarse intensity grid is enough to compare shapes; keep
the default `points_per_decade` for production tables.

```{code-cell} python
import numpy as np

from alkalichi.table import build_chi_table, table_intensities

fig, ax = plt.subplots(layout="constrained")
for waist in (1.0e-3, 2.23e-3, 4.0e-3):
    table = build_chi_table(423.15, waist, -2.0e9, points_per_decade=16)
    intensity = table_intensities(table.intensity_min, table.intensity_max, table.n_points)
    ax.semilogx(intensity, 0.5 * (table.chi.real - table.chi_zero.real) * 1e4, label=f"w = {waist * 1e3:.2f} mm")
ax.set(xlabel="intensity (W/m$^2$)", ylabel=r"$\Delta n$ ($10^{-4}$)")
ax.legend()
plt.show()
```

A larger waist means a slower transit, so pumped atoms stay longer in the beam and the
index saturates at lower intensity.
