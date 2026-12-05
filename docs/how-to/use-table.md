---
file_format: mystnb
kernelspec:
  name: python3
---

# Use a table in a propagation

alkalichi produces the medium; the propagation itself (diffraction, the $z$ march) is
done by your nonlinear Schrödinger equation (NLSE) code. This page shows how to read a
table at arbitrary intensities, how to write the medium substep, and how to integrate
the transmission of a plane wave through the cell ({doc}`../explanation/tiers` explains
the scheme).

```{code-cell} python
import figstyle
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator

from alkalichi.table import build_chi_table, interpolate_chi

table = build_chi_table(423.15, 2.23e-3, -2.0e9)
k = 2 * np.pi / table.wavelength
```

```{code-cell} python
:tags: [remove-cell]
%config InlineBackend.figure_formats = ["svg"]
figstyle.apply()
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
- Above `intensity_max`, it is clamped to the last node (the last two values printed
  above are equal). Build the table with an `intensity_max` above the largest intensity
  of your beam, or check `intensity.max() <= table.intensity_max` in your code.

## Write the medium substep

For a field envelope `field` normalised so that `abs(field) ** 2` is the intensity in
W/m², one medium substep of length `dz` is:

```{code-cell} python
def medium_step(field, table, dz):
    """Apply exp(i k/2 [chi(I) - Re chi(0)] dz) to the field, pointwise."""
    chi = interpolate_chi(table, np.abs(field) ** 2) - table.chi_zero.real
    return field * np.exp(0.5j * k * chi * dz)


x = np.linspace(-6e-3, 6e-3, 513)
field = np.sqrt(1e5) * np.exp(-(x**2) / 2.23e-3**2)  # peak 1e5 W/m^2, 1/e^2 radius 2.23 mm
centre = x.size // 2
for dz in (1e-3, 1e-4):
    after = medium_step(field, table, dz)
    print(f"dz = {dz * 1e3:g} mm: on axis, intensity ratio {abs(after[centre]) ** 2 / abs(field[centre]) ** 2:.4f}, "
          f"nonlinear phase {np.angle(after[centre] / field[centre]):+.3f} rad")
```

```{code-cell} python
:tags: [remove-cell]
coarse = medium_step(field, table, 1e-3)[centre] / field[centre]  # the dz = 1 mm step the text quotes
assert (f"{np.angle(coarse):.1f}", f"{1 - abs(coarse) ** 2:.0%}") == ("-2.6", "6%")
```

Choose `dz` from the nonlinear phase per step,
$\varphi_\mathrm{NL} = \tfrac{k}{2}\,|\operatorname{Re}[\chi(I_\mathrm{peak}) - \chi(0)]|\,\mathrm{d}z$,
and the fraction of intensity absorbed per step, $k\operatorname{Im}\chi\,\mathrm{d}z$:
both must be small, because the substep freezes $\chi$ at the intensity of the start of
the step and the split-step error grows with $\varphi_\mathrm{NL}$. In this regime the
phase is the binding limit: `dz = 1 mm` gives about −2.6 rad and a 6 % intensity loss
per step on axis (printed above), far too coarse; `dz = 0.1 mm` gives ten times less.
Halve `dz` until the output field stops changing within your tolerance.

## Integrate the transmission of a plane wave

Without diffraction, the intensity obeys $\mathrm{d}I/\mathrm{d}z = -k\operatorname{Im}\chi(I)\,I$.
Integrate it over the 20 cm cell with fourth-order Runge–Kutta steps, and compare with
the Beer–Lambert law of the weak-field $\chi(0)$:

```{code-cell} python
TRANSMISSION_SCALE = 1e-8  # plotted unit of the transmission
length, steps = 0.2, 400  # m, RK4 steps
dz = length / steps


def slope(i):
    return -k * interpolate_chi(table, i).imag * i


input_intensity = np.logspace(0, 6, 61)
i = input_intensity.copy()
for _ in range(steps):
    k1 = slope(i)
    k2 = slope(i + dz / 2 * k1)
    k3 = slope(i + dz / 2 * k2)
    k4 = slope(i + dz * k3)
    i = i + dz / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
transmission = i / input_intensity
beer_lambert = np.exp(-k * table.chi_zero.imag * length)

fig, ax = plt.subplots(layout="constrained")
ax.loglog(input_intensity, transmission / TRANSMISSION_SCALE, color=figstyle.PUMP_COLOUR, label=r"nonlinear $\chi(I)$")
ax.axhline(beer_lambert / TRANSMISSION_SCALE, color=figstyle.GUIDE_COLOUR, ls="--", zorder=3, label=r"Beer–Lambert, $\chi(0)$")
ax.yaxis.set(major_locator=LogLocator(subs=(1, 2, 5)), major_formatter="{x:g}")  # ticks 1, 2, 5, 10, 20
ax.set(xlabel="input intensity $I(0)$ (W/m$^2$)", ylabel="transmission $I(L)/I(0)$ ($10^{-8}$)")
ax.legend(loc="upper left")
plt.show()
print(f"Beer-Lambert transmission exp(-k Im chi(0) L) = {beer_lambert:.2e}")
print(f"transmission gain at 1e6 W/m^2: {transmission[-1] / beer_lambert:.0f}x")
```

Check the step count by doubling `steps`: the transmission should not change at the
precision you need. This plane-wave estimate ignores diffraction and self-defocusing;
for a real beam, alternate `medium_step` with your diffraction step.
