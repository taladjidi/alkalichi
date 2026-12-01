---
file_format: mystnb
kernelspec:
  name: python3
---

# Choose and convert the detuning reference

Every detuning in alkalichi is measured from a named transition. Pass the name with
`detuning_reference`; the default is `"F2_F3p"`, the ⁸⁷Rb F = 2 → F′ = 3 transition.
The available names and their absolute frequencies are in
{data}`alkalichi.constants.DETUNING_REFERENCES`:

```{code-cell} python
from alkalichi.constants import DETUNING_REFERENCES

for name, reference in DETUNING_REFERENCES.items():
    print(f"{name:12s} {reference.line}  {reference.frequency / 1e12:.7f} THz")
```

What each reference means is explained in {doc}`../explanation/physical-system`.

## Convert a detuning to another reference

The laser frequency is the reference frequency plus the detuning, so a detuning
$\Delta_1$ from reference 1 is $\Delta_2 = \Delta_1 + f_1 - f_2$ from reference 2. For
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
