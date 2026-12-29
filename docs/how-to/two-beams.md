---
file_format: mystnb
kernelspec:
  name: python3
---

# Compute χ(x, y) of two beams

A D2 beam (the fluid) and a D1 beam (the defect) can share one cell: both pump the same
ground state, and tier 2 returns the $\chi$ of each line from that one solve.
{doc}`../explanation/two-beams` explains the model; this page builds the two-beam table and
the medium, and computes $\chi$ of both lines on one slab. Each step mirrors the one-beam
calls of {doc}`nonlocal-slab`.

## Build the table

{func}`~alkalichi.pumping.build_two_beam_table` takes the temperature in K and two lab
detunings in Hz: the fluid's from the ⁸⁷Rb D2 F = 2 → F′ = 3 transition, the defect's from
D1 F = 2 → F′ = 2 ({doc}`detuning`). It tabulates the local pumping on a grid of both
intensities, $(I_f, I_d)$. Here `points_per_decade=2` keeps the page fast; production
runs keep the default, 8.

```{code-cell} python
import numpy as np

from alkalichi.ballistic import plane_grid
from alkalichi.constants import CELL_RADIUS
from alkalichi.nonlocal_chi import chi_maps, default_transport, two_beam_medium
from alkalichi.pumping import build_two_beam_table

TEMPERATURE = 423.15  # K, 150 °C
FLUID_DETUNING = -8e9  # Hz from D2 F = 2 -> F' = 3
DEFECT_DETUNING = 2e9  # Hz from D1 F = 2 -> F' = 2

table = build_two_beam_table(TEMPERATURE, FLUID_DETUNING, DEFECT_DETUNING, points_per_decade=2)
print(f"fluid nodes: {table.fluid_intensities.size}, to {table.fluid_intensities[-1]:.0e} W/m^2")
print(f"defect nodes: {table.defect_intensities.size}, to {table.defect_intensities[-1]:.0e} W/m^2")
print(f"{table.n_velocity} velocity classes")
```

Each axis is 0 then a log grid, to $10^6$ W/m² for the fluid and $3\times10^7$ W/m² for
the defect by default (`fluid_range`, `defect_range`). Above the last node the slab solve
clamps the intensity without a warning, so build the table past the peaks of your beams.

Where a strong defect beam needs more velocity classes than the weak-field estimate gives,
the build adds them and warns, up to a table of 4 GB (with the native extension; without it
the count is not checked). Near a line the weak-field estimate alone can pass 4 GB: the
build keeps it and warns with the size. `n_velocity` sets the count yourself, without a
check. A table read from the cache does not warn again: `table.n_velocity` gives its count.

The table is cached, as those of `build_two_beam_trapped_table`, `build_pumping_table` and
`build_trapped_table` (the last from disk only): an equal call returns the stored table, from memory within a process
and from `~/.cache/alkalichi/tables` across processes (set `ALKALICHI_CACHE_DIR` to move
it, or to an empty string to switch the disk cache off; at most 16 GiB are kept
(`CACHE_MAX_BYTES`), the least recently used evicted). The key covers the arguments, the
collision rates and alkalichi's code, so a new version rebuilds. The cached arrays are
read-only; `cache=False` builds anew.

A loaded table is mapped from its file and read on use. Large tables are built in a temporary
file in the same directory, which needs about three times the largest array free, otherwise
they are built in memory with a warning; keep the directory on a local disk. An empty
`ALKALICHI_CACHE_DIR` also builds in memory: 7.2 GB at the peak instead of 3.2 GB for 1813
classes (120 °C, -1.5/+1.5 GHz, M3 Max).

## Change the rates of the cell

`rates=` takes the {class}`~alkalichi.susceptibility.Rates` of each line, with the meaning they
have for one beam ({doc}`physics-terms`, {doc}`cell-parameters`): a natural-abundance cell, a
fixed radiation-trapping rate, a rate rescaled or switched off. `local_rate` always replaces
their `transit`. Both lines are in one cell, so their density and spin-exchange rate must be
equal. A fixed trapping rate is the same on both ground F: unequal ones would pump the dark cell,
which the transport takes as thermal, and raise `ValueError`; the closure below finds a rate for
each F.

```{code-cell} python
from alkalichi.basis import build_basis
from alkalichi.constants import ISOTOPES
from alkalichi.pumping import TWO_BEAM_LINES, WAIST_FOR_RATES
from alkalichi.susceptibility import collision_rates

basis = build_basis("Rb87", ("D1", "D2"), "zeeman")
rates = {
    line: collision_rates(
        basis, line, TEMPERATURE, WAIST_FOR_RATES, isotope_fraction=ISOTOPES["Rb87"].abundance
    )
    for line in TWO_BEAM_LINES
}
rates["D2"] = rates["D2"]._replace(trapping=5e7)  # s^-1
natural = build_two_beam_table(
    TEMPERATURE, FLUID_DETUNING, DEFECT_DETUNING, rates=rates, points_per_decade=2
)
```

The excitation transfer and the fine-structure mixing of {doc}`physics-terms` have no two-beam
model: `build_two_beam_table` raises `NotImplementedError` on rates that carry them
({doc}`../reference/approximations` gives what is left out).

## Build the medium

Describe the window with {func}`~alkalichi.ballistic.plane_grid`, take the transport of
the cell from {func}`~alkalichi.nonlocal_chi.default_transport`, and combine them with
{func}`~alkalichi.nonlocal_chi.two_beam_medium`. This page uses a 64² window of 200 µm
pixels, small enough to run in seconds; use the propagation's own grid in a real run.

```{code-cell} python
PIXELS = 64  # per side
WINDOW = 12.8e-3  # m, side of the window: 200 µm pixels

x = y = np.linspace(-WINDOW / 2, WINDOW / 2, PIXELS, endpoint=False)
grid = plane_grid(x, y, CELL_RADIUS)
medium = two_beam_medium(grid, table, default_transport(table, CELL_RADIUS))
print("box:", grid.box_shape)
print("chi(0):", {line: f"{chi_zero:.3e}" for line, chi_zero in medium.chi_zero.items()})
```

The box holds the whole cell, so it is larger than the window. `medium.chi_zero` maps each
line to its $\chi$ with both beams off.

## Compute χ of both lines

{func}`~alkalichi.nonlocal_chi.chi_maps` takes the two intensity maps in W/m², each of the
window's shape `(len(x), len(y))`, indexed `[i_x, i_y]`. The defect is widened here to
0.5 mm so that the 200 µm pixels resolve it.

```{code-cell} python
FLUID = (5.0, 2.3e-3)  # W, m: power and 1/e^2 intensity radius
DEFECT = (0.09, 0.5e-3)  # W, m


def gaussian(xx, yy, power, waist):
    """Intensity in W/m^2 of a Gaussian beam of a power in W and a 1/e^2 radius in m."""
    return 2 * power / (np.pi * waist**2) * np.exp(-2 * (xx**2 + yy**2) / waist**2)


xx, yy = np.meshgrid(x, y, indexing="ij")
fluid, defect = gaussian(xx, yy, *FLUID), gaussian(xx, yy, *DEFECT)
chi, state = chi_maps(medium, fluid, defect)
centre = PIXELS // 2
for line, chi_line in chi.items():
    change = complex(chi_line[centre, centre] - medium.chi_zero[line])
    print(f"{line}: shape {chi_line.shape}, {chi_line.dtype}, chi - chi(0) on axis {change:.2e}")
print("state.deviation:", np.shape(state.deviation))
```

```{code-cell} python
:tags: [remove-cell]
# The contract the text states.
assert tuple(chi) == ("D2", "D1")
assert all(c.shape == (PIXELS, PIXELS) and c.dtype == np.complex128 for c in chi.values())
assert fluid.max() < table.fluid_intensities[-1] and defect.max() < table.defect_intensities[-1]
assert np.shape(state.deviation)[0] == table.n_velocity
```

`chi_maps` returns two things:

- a dict from line name to $\chi$ on the window: `chi["D2"]` is the fluid's, `chi["D1"]`
  the defect's, each a complex128 array of the window's shape that includes $\chi(0)$;
  subtract `medium.chi_zero[line]` for the change the light makes;
- a {class}`~alkalichi.slab.SlabState`, the solved ground state of every velocity
  class. Pass it as `initial=` to the next slab's call, which then starts from it.

`method=` picks the solver as in {doc}`nonlocal-slab`: `"native"`, `"metal"`, `"cuda"` or
`"jax"`; by default `"metal"` where it is built and the box is large enough
(`TWO_BEAM_METAL_MIN_BOX_PIXELS`, `TRAPPED_TWO_BEAM_METAL_MIN_BOX_PIXELS` with trapping), else `"native"` where the CPU library is built, else `"jax"`.

## Trap the light of both lines

Radiation trapping is off by default. To switch it on, tabulate the trapping rates of both lines
with {func}`~alkalichi.pumping.build_two_beam_trapped_table`, which takes the arguments of
`build_two_beam_table`, and give the result to the medium. A fixed `trapping` in `rates=` raises
`ValueError` there: the closure sets the rates.

```python
from alkalichi.pumping import build_two_beam_trapped_table

trapped = build_two_beam_trapped_table(TEMPERATURE, FLUID_DETUNING, DEFECT_DETUNING)
medium = two_beam_medium(
    grid, trapped.table, default_transport(trapped.table, CELL_RADIUS), trapping=trapped
)
chi, state = chi_maps(medium, fluid, defect)
print(state.trapping.rates[:, 0])  # s^-1, on the axis: D2 on F = 1, F = 2, then D1 on F = 1, F = 2
```

Each call then closes the rates of the slab ({doc}`../explanation/radiation-trapping`, "Two beams
in tier 2"). Pass `state` to the next slab: it holds the closed rates and their Jacobian, and
a slab started from them takes a few solves, not a few tens. The beams must stay below the
table's last nodes, or `chi_maps` raises: the trapping rates have no table above them.
`photon_nodes` and `excitation_loss` are those of `nonlocal_medium`
({doc}`physics-terms`); the loss acts on the D2 excitation only.

## Propagate both beams with NLSE

NLSE's `NonlocalChi` takes this medium as it takes a one-beam one ({doc}`use-in-nlse`), in
a `CNLSE` whose first component is the fluid, at `table.wavelength["D2"]`, and whose second
is the defect, with `k2` at `table.wavelength["D1"]`. NLSE's
[Two beams in a CNLSE](https://taladjidi.github.io/NLSE/how-to/nonlocal-chi.html#two-beams-in-a-cnlse)
gives the code.
