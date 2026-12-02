---
file_format: mystnb
kernelspec:
  name: python3
---

# Switch physics terms on and off

{func}`~alkalichi.table.build_chi_table` includes every term by default. To remove or
rescale one, pass it a modified {class}`~alkalichi.susceptibility.Rates` with `rates=`,
or another level basis with `basis=`. {doc}`../explanation/obe` describes each term.

## Get the default rates

{func}`~alkalichi.susceptibility.collision_rates` gives the rates `build_chi_table` would
use for a temperature and a waist. `Rates` is a named tuple: `_replace` returns a copy
with one rate changed, and a rate of 0 switches its term off.

```{code-cell} python
import numpy as np
from IPython.display import Markdown

from alkalichi.basis import build_basis
from alkalichi.susceptibility import collision_rates
from alkalichi.table import build_chi_table, interpolate_chi, production_basis

common = {"temperature": 423.15, "waist": 2.23e-3, "detuning": -2.0e9, "points_per_decade": 32}
rates = collision_rates(production_basis(), "D2", common["temperature"], common["waist"])
print(rates)
```

## Build a table without one term

```{code-cell} python
no_spin_exchange = build_chi_table(**common, rates=rates._replace(ground_relaxation=0.0))
print(no_spin_exchange.chi_zero, no_spin_exchange.chi[-1])
```

With `rates=`, the temperature and the waist are only recorded in the table; the rates
you pass are the ones used. The table is used as any other ({doc}`use-table`).

## Compare each term with the full model

The table below switches off one term at a time and divides the nonlinear part of the
index, $\operatorname{Re}\chi_\mathrm{NL} = \operatorname{Re}[\chi(I) - \chi(0)]$, and
the absorption $\operatorname{Im}\chi(I)$ by those of the full model, at three
intensities. A ratio of 1 means the term does not matter there.

```{code-cell} python
intensity = np.array([1e3, 1e4, 1e5])  # W/m^2
variants = {
    "self-broadening": {"rates": rates._replace(self_broadening=0.0)},
    "transit": {"rates": rates._replace(transit=0.0)},
    "spin exchange": {"rates": rates._replace(ground_relaxation=0.0)},
    "Zeeman sublevels (hyperfine basis)": {"basis": build_basis("Rb87", ("D2",), "hyperfine")},
}


def nonlinear_and_absorption(table):
    chi = interpolate_chi(table, intensity)
    return (chi - table.chi_zero).real, chi.imag


full = nonlinear_and_absorption(build_chi_table(**common))
rows = []
for name, change in variants.items():
    index, absorption = nonlinear_and_absorption(build_chi_table(**common, **change))
    rows.append(f"| {name} | " + " | ".join(f"{r:.3f}" for r in index / full[0]) + " | "
                + " | ".join(f"{r:.3f}" for r in absorption / full[1]) + " |")
columns = [f"{part} at {i:.0e} W/m²" for part in ("Re χ_NL", "Im χ") for i in intensity]
Markdown("| term switched off | " + " | ".join(columns) + " |\n|---|" + "---|" * len(columns) + "\n"
         + "\n".join(rows))
```

Without self-broadening both ratios fall well below 1; without transit the nonlinear
index is about twice as large at low intensity, and without spin exchange larger by less;
the hyperfine basis stays within a few per cent ({doc}`../explanation/obe` explains why).
Do not switch off both transit and spin exchange: the steady state then no longer
describes a vapour.

## Rescale a rate

For example, use the thesis transit rate $1.128\,u/w$ instead of alkalichi's
$0.958\,u/w$ ({doc}`../explanation/obe`):

```{code-cell} python
from alkalichi.constants import SAGLE_TRANSIT_FACTOR

thesis_transit = rates.transit * (2 / np.sqrt(np.pi)) / SAGLE_TRANSIT_FACTOR
thesis = build_chi_table(**common, rates=rates._replace(transit=thesis_transit))
print(f"transit {float(rates.transit):.3e} -> {float(thesis_transit):.3e} s^-1")
print("chi at 1e5 W/m^2:", interpolate_chi(thesis, 1e5))
```
