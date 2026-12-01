---
file_format: mystnb
kernelspec:
  name: python3
---

# Switch physics terms on and off

{func}`~alkalichi.table.build_chi_table` always includes every term. To remove or
rescale one, call the lower-level {func}`~alkalichi.susceptibility.susceptibility` with
modified {class}`~alkalichi.susceptibility.Rates`. The terms are described in
{doc}`../explanation/obe`.

## Set up the solver

```{code-cell} python
import jax
import jax.numpy as jnp
import numpy as np

from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import collision_rates, core_detuning, susceptibility
from alkalichi.table import production_basis

basis = production_basis()
sup = build_superoperators(basis)
rates = collision_rates(basis, "D2", 423.15, 2.23e-3)
delta = core_detuning(basis, -2.0e9, "F2_F3p")
mesh = tuple(jnp.asarray(a) for a in doppler_mesh(23))
intensity = jnp.asarray([1e2, 1e4, 1e6])


def chi(r):
    """Susceptibility at each intensity for the rates r."""
    return np.asarray(jax.vmap(lambda i: susceptibility(
        i, basis=basis, sup=sup, line="D2", delta=delta, rates=r, mesh=mesh))(intensity))
```

`doppler_mesh(23)` is the mesh `build_chi_table` picks for this regime (its
`n_velocity`); pick another regime's size the same way.

## Remove a term

`Rates` is a named tuple: `_replace` returns a copy with one rate changed.

```{code-cell} python
print("all terms      ", chi(rates))
print("no spin exchange", chi(rates._replace(ground_relaxation=0.0)))
print("no self-broad. ", chi(rates._replace(self_broadening=0.0)))
```

Do not set both `transit` and `ground_relaxation` to zero: nothing then refills the
ground level the light empties, and the steady state no longer represents a vapour
crossed by a beam.

## Rescale a rate

For example, the thesis transit rate $1.128\,u/w$ instead of alkalichi's $0.958\,u/w$
({doc}`../explanation/obe`):

```{code-cell} python
from alkalichi.constants import SAGLE_TRANSIT_FACTOR

thesis_transit = rates.transit * (2 / np.sqrt(np.pi)) / SAGLE_TRANSIT_FACTOR
print(chi(rates._replace(transit=thesis_transit)))
```

## Use the hyperfine basis

Without Zeeman sublevels the system is smaller. Pass the basis to
`build_chi_table`:

```{code-cell} python
from alkalichi.basis import build_basis
from alkalichi.table import build_chi_table

common = {"temperature": 423.15, "waist": 2.23e-3, "detuning": -2.0e9, "points_per_decade": 8}
zeeman = build_chi_table(**common)
hyperfine = build_chi_table(basis=build_basis("Rb87", ("D2",), "hyperfine"), **common)
print("chi(0) relative difference:", abs(hyperfine.chi_zero / zeeman.chi_zero - 1))
print("chi(I_max) relative difference:", abs(hyperfine.chi[-1] / zeeman.chi[-1] - 1))
```

The two agree at weak field. Once the light pumps the atoms they differ: the hyperfine
basis cannot hold unequal populations of the Zeeman sublevels, and it relaxes the ground
populations straight to thermal at $R_\mathrm{SE}$ instead of using the spin-exchange
master equation.
