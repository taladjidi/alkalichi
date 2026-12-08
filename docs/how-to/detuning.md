---
file_format: mystnb
kernelspec:
  name: python3
---

# Choose and convert the detuning reference

The `detuning` of the table builders ({func}`~alkalichi.table.build_chi_table`,
{func}`~alkalichi.pumping.build_pumping_table`) is a lab detuning $\delta$ in Hz, measured
from a named transition: the laser frequency is $f_L = f_\mathrm{ref} + \delta$
({doc}`../reference/notation`). The low-level functions
({func}`~alkalichi.susceptibility.class_state`, {func}`~alkalichi.pumping.local_pumping`,
{func}`~alkalichi.steady.assemble_liouvillian`) take the core detuning $\Delta$ in rad/s,
which {func}`~alkalichi.susceptibility.core_detuning` computes from $\delta$. Pass the name with `detuning_reference`; the default is
`"F2_F3p"`. The same detuning from two references is two different laser frequencies
({doc}`../explanation/physical-system`). The names are:

`F2_F3p` (default)
: the ⁸⁷Rb F = 2 → F′ = 3 transition, the reference used in these pages. The thesis
  quotes detunings from the ⁸⁵Rb crossover
  ([§3.3.3](https://theses.hal.science/tel-04391272/document#page=81)) or from the line
  barycentre ([appendix](https://theses.hal.science/tel-04391272/document#page=160)).

`D2_centroid`
: the ⁸⁷Rb D2 line centroid
  ([Steck Table 3](https://steck.us/alkalidata/rubidium87numbers.pdf#page=18)), close to
  the "line barycentre" of the thesis appendix.

`Rb85_co`
: the ⁸⁵Rb F = 3 → F′ = 2/3 saturated-absorption crossover
  ([Steck, Rb85 D line data](https://steck.us/alkalidata/rubidium85numbers.pdf#page=17),
  Table 3, and [Fig. 2](https://steck.us/alkalidata/rubidium85numbers.pdf#page=25)), the
  reference of thesis [§3.3.3](https://theses.hal.science/tel-04391272/document#page=81)
  ("−2.2 GHz from the crossover").

`D1_F2_F2p`
: the ⁸⁷Rb D1 F = 2 → F′ = 2 transition
  ([Steck Table 4](https://steck.us/alkalidata/rubidium87numbers.pdf#page=18) and
  [Fig. 3](https://steck.us/alkalidata/rubidium87numbers.pdf#page=27)), the reference of a
  beam on the D1 line. It sits 2.258 GHz below the D1 centroid.

`D1_centroid`
: the ⁸⁷Rb D1 line centroid
  ([Steck Table 4](https://steck.us/alkalidata/rubidium87numbers.pdf#page=18)), for reading
  papers that quote the D1 detuning from the line centre.

Each reference belongs to one line, and a detuning from it is the detuning of a beam on that
line: `F2_F3p`, `D2_centroid` and `Rb85_co` for D2, `D1_F2_F2p` and `D1_centroid` for D1.

Their absolute frequencies are in {data}`alkalichi.constants.DETUNING_REFERENCES`:

```{code-cell} python
from alkalichi.constants import DETUNING_REFERENCES

for name, reference in DETUNING_REFERENCES.items():
    print(f"{name:12s} {reference.line}  {reference.frequency / 1e12:.7f} THz")
```

Where these transitions sit on the spectrum the lab locks to is explained in
{doc}`../explanation/saturated-absorption`.

## Convert a detuning to another reference

The laser frequency is the reference frequency plus the detuning, so a detuning
$\delta_1$ from reference 1 is $\delta_2 = \delta_1 + f_1 - f_2$ from reference 2. For
example, the thesis quotes −2.2 GHz from the ⁸⁵Rb crossover (`"Rb85_co"`):

```{code-cell} python
def convert(detuning, source, target):
    """Detuning in Hz from target, for a detuning in Hz from source."""
    return detuning + DETUNING_REFERENCES[source].frequency - DETUNING_REFERENCES[target].frequency


print(f"{convert(-2.2e9, 'Rb85_co', 'F2_F3p') / 1e9:+.4f} GHz from F2_F3p")
```

Both forms describe the same laser, and give the same table:

```{code-cell} python
from alkalichi.table import build_chi_table

common = {"temperature": 423.15, "waist": 2.23e-3, "intensity_max": 10.0, "points_per_decade": 4}
a = build_chi_table(detuning=-2.2e9, detuning_reference="Rb85_co", **common)
b = build_chi_table(detuning=convert(-2.2e9, "Rb85_co", "F2_F3p"), detuning_reference="F2_F3p", **common)
print(a.chi_zero, b.chi_zero)
```

The reference is stored with the table, in `table.detuning_reference`, next to
`table.detuning`.
