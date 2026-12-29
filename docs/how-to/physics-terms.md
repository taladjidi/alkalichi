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

The table below switches off one term at a time (or switches on radiation trapping, which
is off by default) and divides the nonlinear part of the index,
$\operatorname{Re}\chi_\mathrm{NL} = \operatorname{Re}[\chi(I) - \chi(0)]$, and the
absorption $\operatorname{Im}\chi(I)$ by those of the full model, at three intensities. A
ratio of 1 means the term does not matter there.

```{code-cell} python
intensity = np.array([1e3, 1e4, 1e5])  # W/m^2
variants = {
    "self-broadening": {"rates": rates._replace(self_broadening=0.0)},
    "transit": {"rates": rates._replace(transit=0.0)},
    "spin exchange": {"rates": rates._replace(ground_relaxation=0.0)},
    "Zeeman sublevels (hyperfine basis)": {"basis": build_basis("Rb87", ("D2",), "hyperfine")},
    "radiation trapping on (f = 0.63)": {"trapping_factor": 0.63},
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
Markdown("| change | " + " | ".join(columns) + " |\n|---|" + "---|" * len(columns) + "\n"
         + "\n".join(rows))
```

Without self-broadening both ratios fall well below 1; without transit the nonlinear
index is about twice as large at low intensity, and without spin exchange larger by less;
the hyperfine basis stays within a few per cent ({doc}`../explanation/obe` explains why).
Do not switch off both transit and spin exchange: the steady state then no longer
describes a vapour. Radiation trapping at $f = 0.63$, an arbitrary example value (not a result, and not the
share $p$ = 0.632 either), raises the nonlinear index; at −2.5 GHz the rise is 18 to 24 % from $10^3$ to
$6.4\times10^5$ W/m² (next section), while this row runs at the page's −2.0 GHz.

## Switch radiation trapping on

Radiation trapping is off by default ($R_\mathrm{trap} = 0$, {doc}`../explanation/obe`).
It has two switches; set one of them, not both.

A fixed rate: `Rates.trapping` is $R_\mathrm{trap}$ in s⁻¹, the rate at which a ground-state
atom absorbs the re-absorbed fluorescence. It enters tier 1 and tier 2
(`build_pumping_table(rates=...)`) like the other rates:

```{code-cell} python
fixed = build_chi_table(**common, rates=rates._replace(trapping=1e5))
print(fixed.method, fixed.chi_zero, fixed.chi[-1])
```

A trapping factor: `trapping_factor=f` closes the rates on the fluorescence at every
intensity, with $f$ the fraction of the trapped photons absorbed again on the spot,
$0 \le f < 1$. The ground levels F = 1 and F = 2 are 6.8 GHz apart, eleven Doppler widths,
so the photons of the lines F′ → F are absorbed only by the atoms in F: the closure has one
rate per ground level, and each level balances its own photons,
$R_{\mathrm{trap},F}\langle a_F\rangle = f_F\,\Gamma\,\big(p\,\langle e_F\rangle + (1-p)\,\langle e_F^\mathrm{trap}\rangle\big)$,
with $\langle a_F\rangle$ the net uptake of F per unit rate (its population less the
stimulated emission back into it), $\langle e_F\rangle$ the excited population that decays
into F, $\langle e_F^\mathrm{trap}\rangle$ the part of it excited by the trapped light and $p$
the share of the laser-excited rest that collisions redistribute onto the line
({doc}`../explanation/obe`), and $f$ a scalar or one $f_F$ per F
({func}`~alkalichi.susceptibility.trapping_balance`).
{func}`~alkalichi.susceptibility.trapping_fixed_point` solves it at one intensity, and
{func}`~alkalichi.susceptibility.excited_population` reads $\langle n_e\rangle$ out.

```{code-cell} python
import jax.numpy as jnp

from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import core_detuning, excited_population, trapping_fixed_point

basis = production_basis()
point_args = {
    "basis": basis,
    "sup": build_superoperators(basis),
    "line": "D2",
    "delta": core_detuning(basis, common["detuning"]),
    "mesh": tuple(jnp.asarray(a) for a in doppler_mesh(21)),
}
rows = []
for f in (0.0, 0.5, 0.9, 0.99):
    point = trapping_fixed_point(1e5, factor=f, rates=rates, **point_args)
    n_e = excited_population(1e5, rates=rates._replace(trapping=point.rate), **point_args)
    rate = ", ".join(f"{r:.3e}" for r in np.asarray(point.rate))
    rows.append(f"| {f} | {rate} | {float(n_e):.3e} | {int(point.steps)} |")
Markdown("| f | R_trap,F (s⁻¹), F = 1, 2 | ⟨n_e⟩ | Newton steps |\n|---|---|---|---|\n" + "\n".join(rows))
```

To sweep $f$ in a table, build one table per value,
`build_chi_table(**common, trapping_factor=f)`. The pole method has no trapping term:
with trapping on, `build_chi_table` falls back to the direct method with a `UserWarning`,
and solves the closure at every intensity. At 64
points per decade (385 intensities, 19 velocity classes, the default until 2026-12-22, float64, one CPU device, second
call once compiled) such a table took 2.4 s on an M3 Max
(`docs/research/checks/trapping_sweep.py`; it varies with load).

Trapping changes $\chi_\mathrm{NL} = \chi(I) - \chi(0)$ in two ways, of opposite signs
(150 °C, −2.5 GHz from the F = 2 → F′ = 3 line, $f = 0.63$, $p$ = 0.632, production basis, 19 velocity
classes, the default until 2026-12-22; changes relative to $\operatorname{Re}\chi_\mathrm{NL}$ at $f = 0$, both against
the trapping-free $\chi(0)$ that `build_chi_table` stores as `chi_zero`):

| I (W/m²) | linear shift $\chi(0, R) - \chi(0, 0)$ | saturation $\chi(I, R) - \chi(0, R)$ | total |
|---|---|---|---|
| $10^3$ | +24.8 % | −0.5 % | +24.3 % |
| $10^4$ | +28.7 % | −4.6 % | +24.1 % |
| $10^5$ | +50.5 % | −27.6 % | +22.8 % |
| $6.4\times10^5$ | +84.6 % | −66.9 % | +17.7 % |

The linear shift is the linear $\chi$ at the rates $R_F(I)$ the closure reaches. It
dominates at every intensity: the trapped light re-excites each atom on the lines of the
level it decayed to, and the decays to the other level carry on the laser's pumping from
F = 2 to F = 1. The saturation by the trapped light grows with $I$. A single rate on both
levels (light flat across the whole line, before 2026-12, with the whole emission trapped, $p$ = 1)
gave +6.1, +0.6, −20.1 and −27.6 %, against +38.5, +37.8, +33.3 and +20.9 % with one rate
per level at $p$ = 1: it let the atoms in F = 1 absorb the photons of the F = 2 lines, a repumper that
no photon balance supplies. $\operatorname{Re}\chi_\mathrm{NL}$ moves by 10 % at $f$ = 0.34, 0.34, 0.35 and 0.41
at the four intensities.
A fixed `Rates.trapping` table stores $\chi(0, R)$ as `chi_zero`, so its
$\chi_\mathrm{NL}$ holds the saturation part only.

Tier 1 does not give $f$ or $R_\mathrm{trap}$: the photon transport sets them
({doc}`../explanation/radiation-trapping`, for the working cell). Tier 2 solves that
transport for the rates $R_F(r)$ of each slab (`nonlocal_medium(..., trapping=...)`, or
`two_beam_medium(..., trapping=...)` for both lines of two beams, {doc}`two-beams`; the closed rates converge to first order in the photon nodes; same page, "In tier 2").

Tier 2 can also let the trapped excitation be lost in collisions (fine-structure transfer,
energy pooling, Penning ionisation; off by default). Give `nonlocal_medium` the rates of
{func}`~alkalichi.rates.excitation_loss`, and switch a channel off by setting its field to 0:

```python
from alkalichi.constants import RB87
from alkalichi.rates import excitation_loss, number_density

loss = excitation_loss(temperature, RB87, number_density(temperature))
medium = nonlocal_medium(grid, trapped.table, transport, trapping=trapped, excitation_loss=loss)
no_pooling = loss._replace(pooling=0.0)  # also switches the Penning ionisation off
```

Its model, rates and effect at the working point are in
{doc}`../explanation/radiation-trapping` ("Collisional loss of the trapped excitation").

## Switch excitation transfer on

Resonant excitation transfer is off by default. In a collision between an excited and a
ground-state atom of the same isotope, the excitation can move to the partner; the same
collisions relax the excited atom's multipoles and the ground atom's electron. alkalichi takes all
of it from one collision kernel: the rotation-invariant, F-resolved map of each partner level on
the atom's density matrix, computed on the resonant $C_3$ potential with the hyperfine structure of
both atoms (`docs/research/checks/excitation_transfer/`). The kernel ships with the package
(`alkalichi/data/rb87_d2_transfer_kernel.npz`, `TRANSFER_KERNEL_FILE`), fitted as a quadratic in
$\ln(T/423.15\ \mathrm{K})$ over 300 to 500 K. `collision_rates(..., transfer=True)` switches it
on; two `Rates` fields carry it:

| `Rates` field | term |
|---|---|
| `transfer_rates` | $N\gamma\bar\lambda^3\,(1, x, x^2)$ in s⁻¹, $x = \ln(T/T_\mathrm{ref})$, the D2 line's $\gamma$ and $\bar\lambda$, $N$ the isotope's density ({func}`~alkalichi.rates.transfer_rates`); 0 switches the transfer off |
| `transfer_field` | the partner populations of each ground $F$ and excited $F'$; `None` switches the transfer off |

The kernel exists for Rb87 D2 only, in the Zeeman basis. For any other isotope or line,
`transfer=True` leaves the transfer off; outside 300 to 500 K it raises `ValueError`. A hyperfine
basis has no transfer terms: building a table with the transfer on in a hyperfine basis raises
`ValueError`.

The mean fields depend on the intensity, so `build_chi_table` solves them at every intensity
({func}`~alkalichi.susceptibility.transfer_fixed_point`) with the direct method. It falls back
from the pole method without a warning. It raises `NotImplementedError` with a
`trapping_factor`, and so does `collision_rates` in a cell that is not isotopically pure.

Tier 2 closes the mean fields on each slab: {func}`~alkalichi.pumping.build_pumping_table`
linearises the table about the tier-1 fields, and {func}`~alkalichi.nonlocal_chi.chi_map` solves
them at every pixel inside the cell, with every method on plane and radial grids. The two-beam
table, the trapping closure, the trajectory tier and the reference beam raise
`NotImplementedError` when `transfer_field` is set. For two beams the kernel is not enough: it has
no 5P₁/₂ partner and no D1 line, which a strong D1 beam fills
({doc}`../reference/approximations`).

```{code-cell} python
transfer = collision_rates(production_basis(), "D2", common["temperature"], common["waist"], transfer=True)
with_transfer = nonlinear_and_absorption(build_chi_table(**common, rates=transfer))
print(with_transfer[0] / full[0])
```

## Switch fine-structure mixing on

The collisions with ground-state atoms that move an excitation between 5P₃/₂ and 5P₁/₂ are off
by default. `collision_rates(basis, "D2", temperature, waist, fine_structure=True)` switches
them on: it sets `Rates.fine_structure` ({func}`~alkalichi.rates.fine_structure_rates` at the
cell's temperature and density) and the `transfer_field` of the fine-structure levels. The
basis must hold the whole D1 and D2 manifolds, `build_basis(isotope, ("D1", "D2"), "zeeman")`,
and the line must be D2: another line or basis raises `ValueError`, and a cell that is not
isotopically pure raises `NotImplementedError`. `build_chi_table` and
{func}`~alkalichi.pumping.build_pumping_table` take them as `rates=` with the same `basis=`;
the trapping closure (`trapping_factor`, `build_trapped_table`) and `build_two_beam_table`
raise `NotImplementedError` with them. {doc}`../explanation/fine-structure-mixing` gives the
rates and their size at the working point.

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
