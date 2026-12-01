---
file_format: mystnb
kernelspec:
  name: python3
---

# Use a table in a propagation

alkalichi produces the medium; the propagation itself (diffraction, the $z$ march) is
done by your NLSE code. This page shows how to read a table at arbitrary intensities and
how to write the medium substep ({doc}`../explanation/tiers`).

```{code-cell} python
import numpy as np

from alkalichi.table import build_chi_table, interpolate_chi

table = build_chi_table(423.15, 2.23e-3, -2.0e9, points_per_decade=32)
```

## Evaluate χ at any intensity

{func}`~alkalichi.table.interpolate_chi` accepts an array of intensities in W/m²:

```{code-cell} python
intensity = np.array([0.0, 0.5, 1.0, 3.0e4, 1.0e6, 5.0e6])
print(interpolate_chi(table, intensity))
```

- Between `table.intensity_min` and `table.intensity_max`, $\chi$ is linear in
  $\log I$ between grid nodes.
- Below `intensity_min`, it is linear in $I$ from the exact `chi_zero` at $I = 0$.
- Above `intensity_max`, it is clamped to the last node. Build the table with an
  `intensity_max` above the largest intensity of your beam, or check
  `intensity.max() <= table.intensity_max` in your code.

## Write the medium substep

For a field envelope `field` normalised so that `abs(field) ** 2` is the intensity in
W/m², one medium substep of length `dz` is:

```{code-cell} python
def medium_step(field, table, dz):
    """Apply exp(i k/2 [chi(I) - Re chi(0)] dz) to the field, pointwise."""
    k = 2 * np.pi / table.wavelength
    chi = interpolate_chi(table, np.abs(field) ** 2) - table.chi_zero.real
    return field * np.exp(0.5j * k * chi * dz)


x = np.linspace(-6e-3, 6e-3, 513)
field = np.sqrt(1e5) * np.exp(-(x**2) / 2.23e-3**2)  # peak 1e5 W/m^2, 1/e^2 radius 2.23 mm
after = medium_step(field, table, dz=1e-3)
print(f"centre: |A|^2 ratio {abs(after[256]) ** 2 / abs(field[256]) ** 2:.4f}, "
      f"phase {np.angle(after[256] / field[256]):+.3f} rad")
```

The real part of `chi - Re chi(0)` gives the nonlinear phase, here negative
(self-defocusing); the imaginary part, including the linear absorption, damps the field.
Integrating each substep with a single exponential is first order in `dz` for the
intensity dependence; take steps short compared with the absorption length
$1/(k\operatorname{Im}\chi)$, or integrate the intensity and phase within the substep
with a higher-order scheme as in the tutorial.
