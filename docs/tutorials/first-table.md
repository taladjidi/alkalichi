---
file_format: mystnb
kernelspec:
  name: python3
---

# Your first χ(I) table

In this tutorial we compute how the susceptibility of a hot ⁸⁷Rb vapour changes with
the light intensity, then use it to predict the index change and the transmission of a
20 cm cell. We take a reference regime: the D2 line at 780 nm, a cell
at 150 °C, a beam of waist 2.23 mm, and a laser 2 GHz below the F = 2 → F′ = 3
transition. It takes a few seconds on a laptop.

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt

%config InlineBackend.figure_formats = ["svg"]
plt.style.use("tableau-colorblind10")
plt.rcParams.update({"figure.facecolor": "white", "figure.figsize": (6.4, 3.6)})
```

## Build the table

{func}`~alkalichi.table.build_chi_table` takes the temperature in kelvin, the beam
waist in metres and the laser detuning in hertz. The detuning is measured from a named
transition, here the default `"F2_F3p"` (⁸⁷Rb F = 2 → F′ = 3).

```{code-cell} python
from alkalichi.table import build_chi_table

table = build_chi_table(
    temperature=273.15 + 150.0,
    waist=2.23e-3,
    detuning=-2.0e9,
    detuning_reference="F2_F3p",
    points_per_decade=32,
)
print(table.n_points, "intensities from", table.intensity_min, "to", table.intensity_max, "W/m^2")
print(table.n_velocity, "velocity classes")
print("chi(0) =", table.chi_zero)
```

We asked for 32 points per decade to keep this fast; the default, 512, is what you want
for production. The package chose the number of velocity classes itself, from an error
estimate of the Doppler average (see {doc}`../explanation/doppler`).

`table.chi` holds $\chi$ at each intensity of the grid and `table.chi_zero` the exact
weak-field value $\chi(0)$. The real part of $\chi$ sets the refractive index, the
imaginary part the absorption.

## Plot χ against intensity

The grid intensities come from {func}`~alkalichi.table.table_intensities`.

```{code-cell} python
from alkalichi.table import table_intensities

intensity = table_intensities(table.intensity_min, table.intensity_max, table.n_points)

fig, (ax_re, ax_im) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
ax_re.semilogx(intensity, table.chi.real * 1e3)
ax_re.set(xlabel="intensity $I$ (W/m$^2$)", ylabel=r"Re $\chi$ ($10^{-3}$)", title="dispersion")
ax_im.semilogx(intensity, table.chi.imag * 1e6, color="C1")
ax_im.set(xlabel="intensity $I$ (W/m$^2$)", ylabel=r"Im $\chi$ ($10^{-6}$)", title="absorption")
plt.show()
```

Both parts fall as the intensity grows: the light pumps atoms out of the F = 2 ground
level it is tuned closest to, into F = 1, whose transitions lie about 6.8 GHz higher, so pumped atoms barely
interact with the light.

## The nonlinear index change

The refractive index is $n \simeq 1 + \operatorname{Re}\chi/2$ because
$|\chi| \ll 1$. The part that depends on intensity is

$$\Delta n(I) = \tfrac{1}{2}\operatorname{Re}\left[\chi(I) - \chi(0)\right].$$

```{code-cell} python
delta_n = 0.5 * (table.chi.real - table.chi_zero.real)

fig, (ax_n, ax_n2) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
ax_n.semilogx(intensity, delta_n * 1e4)
ax_n.set(xlabel="intensity $I$ (W/m$^2$)", ylabel=r"$\Delta n$ ($10^{-4}$)")
ax_n2.semilogx(intensity, delta_n / intensity * 1e9)
ax_n2.set(xlabel="intensity $I$ (W/m$^2$)", ylabel=r"$\Delta n / I$ ($10^{-9}$ m$^2$/W)")
plt.show()
print(f"Delta n / I at the lowest intensity: {delta_n[0] / intensity[0]:.3e} m^2/W")
```

$\Delta n$ is negative (self-defocusing). At low intensity $\Delta n / I$ tends to a
constant, the Kerr coefficient $n_2$; at higher intensity it falls as the index change
saturates. The way it falls is not a simple saturable law, see
{doc}`../explanation/susceptibility`.

## Transmission of the cell

For a plane wave the intensity decays as $\mathrm{d}I/\mathrm{d}z = -k\,\operatorname{Im}\chi(I)\,I$,
with $k = 2\pi/\lambda$. {func}`~alkalichi.table.interpolate_chi` gives $\chi$ at any
intensity, so we can integrate this over the 20 cm cell with a few hundred
fourth-order Runge–Kutta steps.

```{code-cell} python
import numpy as np

from alkalichi.table import interpolate_chi

k = 2 * np.pi / table.wavelength
length, steps = 0.2, 400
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
ax.loglog(input_intensity, transmission, label="nonlinear $\\chi(I)$")
ax.axhline(beer_lambert, color="C1", ls="--", label="Beer–Lambert, $\\chi(0)$")
ax.set(xlabel="input intensity (W/m$^2$)", ylabel="transmission $I(L)/I(0)$")
ax.legend()
plt.show()
print(f"Beer-Lambert transmission exp(-k Im chi(0) L) = {beer_lambert:.2e}")
print(f"transmission gain at 1e6 W/m^2: {transmission[-1] / beer_lambert:.0f}x")
```

At low intensity the cell follows the Beer–Lambert law with the linear $\chi(0)$: at
2 GHz from resonance this dense vapour is still opaque over 20 cm. At high intensity
optical pumping bleaches the entrance of the cell and the transmission rises, but it stays
small because the beam weakens as it is absorbed, and the pumping with it. A real Gaussian beam also diffracts and self-defocuses, which this
plane-wave estimate ignores: that is the job of an NLSE propagation
(see {doc}`../explanation/tiers`).

## What you learned

- {func}`~alkalichi.table.build_chi_table` gives $\chi$ on a log-spaced intensity grid
  and the exact $\chi(0)$.
- $\operatorname{Re}\chi$ gives the index change, $\operatorname{Im}\chi$ the absorption.
- {func}`~alkalichi.table.interpolate_chi` evaluates the table at any intensity.

Next, see how to {doc}`change the cell parameters <../how-to/cell-parameters>` or read
{doc}`../explanation/physical-system`.
