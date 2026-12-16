---
file_format: mystnb
kernelspec:
  name: python3
---

# Change the temperature, waist or detuning

The cell enters a table through three arguments of
{func}`~alkalichi.table.build_chi_table`: `temperature` in K, `waist` (the 1/e² intensity
radius) in m, and `detuning` in Hz from `detuning_reference` (by default the ⁸⁷Rb
F = 2 → F′ = 3 transition; {doc}`detuning` covers the others).

```{code-cell} python
import matplotlib.pyplot as plt
import numpy as np

from alkalichi.constants import ISOTOPES
from alkalichi.pumping import build_pumping_table
from alkalichi.susceptibility import collision_rates
from alkalichi.table import build_chi_table, production_basis, table_intensities
```

```{code-cell} python
:tags: [remove-cell]
import figstyle

%config InlineBackend.figure_formats = ["svg"]
figstyle.apply()
```

## See the rates a cell gives

The temperature sets the number density $N$, the self-broadening, the Doppler width and
the spin-exchange rate $R_\mathrm{SE}$; the waist sets only the transit rate $\Gamma_t$,
the rate at which atoms cross the beam, which also grows as $\sqrt{T}$ with the atoms'
speed ({doc}`../reference/notation` lists the symbols).
{func}`~alkalichi.susceptibility.collision_rates` returns them:

```{code-cell} python
basis = production_basis()
for temperature in (393.15, 423.15):
    for waist in (1.0e-3, 2.23e-3):
        r = collision_rates(basis, "D2", temperature, waist)
        print(f"T = {temperature} K, w = {waist * 1e3:.2f} mm: N = {float(r.density):.2e} m^-3, "
              f"Gamma_t = {float(r.transit):.2e} s^-1, R_SE = {float(r.ground_relaxation):.2e} s^-1")
```

You should see $N$ and $R_\mathrm{SE}$ change only with the temperature, and $\Gamma_t$
fall as the waist grows and rise by about 4 % from 120 °C to 150 °C.

## Scan a parameter

Build one table per value. To compare cells you rarely need the whole intensity grid:
`intensity_min`, `intensity_max` and `points_per_decade` choose the nodes, here one per
decade so that the table holds exactly the intensities of interest. Keep the defaults for
production tables. The scan below picks a detuning for the 2.23 mm beam at 150 °C, from
the index change it gives against the linear absorption it costs.

```{code-cell} python
TEMPERATURE = 423.15  # K
WAIST = 2.23e-3  # m
DETUNINGS = np.arange(-6.0e9, -0.9e9, 0.5e9)  # Hz from F = 2 -> F' = 3
INTENSITY_RANGE = (1e3, 1e5)  # W/m^2, one table node per decade
WING = (-6.0e9, -3.0e9)  # Hz, where the printed power laws are measured
DETUNING = -2.0e9  # Hz from F = 2 -> F' = 3, the reference regime, for the isotope comparison
DETUNING_LABEL = "laser detuning from F = 2 → F′ = 3 (GHz)"

detunings = DETUNINGS
tables = [
    build_chi_table(TEMPERATURE, WAIST, d, intensity_min=INTENSITY_RANGE[0], intensity_max=INTENSITY_RANGE[1],
                    points_per_decade=1)
    for d in detunings
]
intensity = table_intensities(tables[0].intensity_min, tables[0].intensity_max, tables[0].n_points)
delta_n = np.array([0.5 * (t.chi.real - t.chi_zero.real) for t in tables])  # (detuning, intensity)
alpha_zero = np.array([2 * np.pi / t.wavelength * t.chi_zero.imag for t in tables])

fig, (ax_n, ax_a) = plt.subplots(1, 2, figsize=(9.0, 3.4), layout="constrained")
for j, color in enumerate(plt.get_cmap("Oranges")(np.linspace(0.35, 0.95, intensity.size))):
    label = f"$I = 10^{{{np.log10(intensity[j]):.0f}}}$ W/m$^2$"
    ax_n.semilogy(detunings / 1e9, -delta_n[:, j], "o-", ms=3, color=color, label=label)
ax_a.semilogy(detunings / 1e9, alpha_zero, "o-", ms=3, color="C3")
ax_n.set(xlabel=DETUNING_LABEL, ylabel=r"index change $-\Delta n$")
ax_a.set(xlabel=DETUNING_LABEL, ylabel=r"linear absorption $\alpha_0$ (m$^{-1}$)")
ax_n.legend(loc="upper left")
plt.show()
far, near = (np.argmin(abs(detunings - d)) for d in WING)
ratio = detunings[far] / detunings[near]
print(f"from {WING[0] / 1e9:g} to {WING[1] / 1e9:g} GHz: Delta n at 1e3 W/m^2 grows as |detuning|^-{np.log(delta_n[near, 0] / delta_n[far, 0]) / np.log(ratio):.1f}, "
      f"alpha_0 as |detuning|^-{np.log(alpha_zero[near] / alpha_zero[far]) / np.log(ratio):.1f}")
closest = np.argmax(detunings)
print(f"at {detunings[closest] / 1e9:g} GHz: Delta n(1e5 W/m^2) / Delta n(1e3 W/m^2) = "
      f"{delta_n[closest, -1] / delta_n[closest, 0]:.1f}")
```

Between −6 and −3 GHz the index change at 10³ W/m² grows faster than $\alpha_0$, and at
−1 GHz it saturates (both printed above; {doc}`../explanation/susceptibility` explains
why). The same loop scans `temperature` or `waist`.

## Model a natural-abundance or enriched cell

The cell is isotopically pure by default: every Rb atom is of the basis isotope. For a
natural-abundance or enriched cell, give {func}`~alkalichi.susceptibility.collision_rates`
the fraction $\eta$ of the Rb atoms that are that isotope (`isotope_fraction`) and pass the
rates to the tier-1 or tier-2 table with `rates=`. Only the density of absorbers, $N = \eta N_\mathrm{Rb}$,
changes; the self-broadening and spin exchange come from collisions with every Rb atom and
keep the total density $N_\mathrm{Rb}$ ({func}`~alkalichi.susceptibility.collision_rates`
cites the sources).

```{code-cell} python
pure = collision_rates(basis, "D2", TEMPERATURE, WAIST)
natural = collision_rates(basis, "D2", TEMPERATURE, WAIST, isotope_fraction=ISOTOPES["Rb87"].abundance)
grid = {"intensity_min": INTENSITY_RANGE[0], "intensity_max": INTENSITY_RANGE[1], "points_per_decade": 1}
for name, r in (("pure", pure), ("natural", natural)):
    chi_table = build_chi_table(TEMPERATURE, WAIST, DETUNING, rates=r, **grid)
    pumping = build_pumping_table(TEMPERATURE, DETUNING, rates=r, **grid)
    print(f"{name:8s}: N = {float(r.density):.3e} m^-3, Gamma_self = {float(r.self_broadening):.3e} rad/s, "
          f"R_SE = {float(r.ground_relaxation):.3e} s^-1, chi(0) = {chi_table.chi_zero:.3e}, "
          f"tier-2 chi(0) = {pumping.readout[0].sum(axis=0) @ pumping.thermal:.3e}")
```

The density, and with it $\chi$ in both tiers (tier 2 reads $\chi(0)$ out of the
thermal populations at the first node), is the pure cell's times the abundance (0.2783 for ⁸⁷Rb,
[Steck Table 2](https://steck.us/alkalidata/rubidium87numbers.pdf#page=17)); the widths
do not move. Two consequences:

- The optical depth of the fluorescence scales with $\eta$ too, so a trapping factor
  `trapping_factor=f` computed for the pure cell overstates the trapping: compute $f$
  again from the $\eta$ rates ({func}`~alkalichi.trapping.absorption_spectrum`,
  {doc}`../explanation/radiation-trapping`). A trapped tier-2 medium
  (`nonlocal_medium(..., trapping=...)`) does not do this yet: its photon side always takes
  the default rates of the pure cell, whatever `rates` its table was built with, so use it
  with the pure cell and the default rates only.
- `ChiTable` and `PumpingTable` record the temperature but not $\eta$, so the temperature
  alone no longer identifies the cell: alkalichi has no save function, so write $\eta$
  beside the table's fields when you save them (`np.savez`).

alkalichi computes the $\chi$ of one isotope: the other isotope's lines are not added, so
$\eta$ alone does not describe a mixed cell at a detuning near them.
