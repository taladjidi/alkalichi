# Propagate a beam through the vapour with NLSE

[NLSE](https://taladjidi.github.io/NLSE/) does the propagation (diffraction and the
$z$ march); alkalichi is its medium. NLSE reads alkalichi in two ways: a $\chi(I)$ table
applied at every pixel (tier 1), or $\chi(x, y)$ recomputed for each slab of the cell
with the pumped atoms carried across the beam (tier 2). {doc}`../explanation/tiers`
tells which one a question needs.

The code of this page is not run when the documentation is built, because alkalichi
does not depend on NLSE. The numbers in the comments come from one run of its Python
blocks as they stand, with NLSE [3f8a5db8](https://github.com/taladjidi/NLSE/tree/3f8a5db81c17bcec89498b3549cd1fa3606542c8) and the alkalichi it pins,
[5ba9511](https://github.com/taladjidi/alkalichi/tree/5ba9511086887392ea0d3ecbb8e6592efcdecaa2), on an M3 Max (NLSE's MLX backend); NLSE's gallery example
[`alkalichi_vapour.py`](https://github.com/taladjidi/NLSE/blob/3f8a5db81c17bcec89498b3549cd1fa3606542c8/examples/alkalichi_vapour.py) runs the same two tiers and prints the same fractions of the
power. To re-run it, install both as below and run the Python blocks in order in one
Python session.

## Install both

Neither package is on PyPI. Install NLSE as its
[installation page](https://taladjidi.github.io/NLSE/installation.html) says, then
alkalichi in the same environment. alkalichi needs Python 3.12 or newer:

```bash
uv sync --group alkalichi   # inside a clone of NLSE
pip install git+https://github.com/taladjidi/alkalichi   # anywhere else
```

Either command builds alkalichi's native library: [Build and extras](../contributing.md#build-and-extras)
lists what that needs.

## Tier 1: a χ(I) table

1. Build the table with {func}`~alkalichi.table.build_chi_table`. For a natural-abundance
   or enriched cell, pass it `rates=collision_rates(..., isotope_fraction=eta)`
   ({doc}`cell-parameters`).
2. Hand its nodes, $\chi$ and $\chi(0)$ to NLSE's `ChiTable.from_arrays`.
3. Build an `NLSE` with no medium of its own (`n2=0`, `alpha=0`) at the table's
   wavelength and assign `simu.chi`.
4. After the run, check that the beam stayed inside the table.

```python
import numpy as np

from alkalichi.propagation import field_intensity
from alkalichi.table import build_chi_table, table_intensities
from NLSE import NLSE, ChiTable

TEMPERATURE = 423.15  # K (150 °C), the reference regime of explanation/physical-system
WAIST = 2.23e-3  # m, 1/e² intensity radius of the beam; reference regime
DETUNING = -2.0e9  # Hz from F = 2 → F′ = 3 of the ⁸⁷Rb D2 line; reference regime
LENGTH = 5e-3  # m of vapour; a slice of the 20 cm reference cell, for a short run
WINDOW = 12.8e-3  # m, side of the computation window: 2.9 waists from the axis
POWER = 1.0  # W
TABLE_PIXELS = 256  # per side, 50 µm: 45 per waist


def beam_power(simu, field):
    """Power in W of a field E in V/m, of intensity c ε0 |E|² / 2."""
    pixel = (simu.X[1] - simu.X[0]) * (simu.Y[1] - simu.Y[0])
    return float(np.sum(field_intensity(np.asarray(field)))) * pixel


vapour = build_chi_table(TEMPERATURE, WAIST, DETUNING)
intensity = table_intensities(vapour.intensity_min, vapour.intensity_max, vapour.n_points)
table = ChiTable.from_arrays(
    intensity, vapour.chi, vapour.chi_zero, wavelength=vapour.wavelength
)

simu = NLSE(alpha=0, power=POWER, window=WINDOW, n2=0, V=None, L=LENGTH,
            NX=TABLE_PIXELS, NY=TABLE_PIXELS, wvl=vapour.wavelength)
simu.chi = table
E_in = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)
E_out = simu.out_field(E_in, LENGTH, verbose=False)

assert simu.chi_max_intensity <= vapour.intensity_max  # 1.28e5 against 1e6 W/m²
print(f"{beam_power(simu, E_out):.3f} W")  # 0.689 W
```

Above `vapour.intensity_max` NLSE holds $\chi$ at the last node and warns: rebuild the
table with a larger `intensity_max` in that case. To keep the table in a file, write the
four arrays that NLSE's `ChiTable.from_npz` reads:

```python
np.savez("rb87_chi.npz", intensity=intensity, chi=vapour.chi, chi_zero=vapour.chi_zero,
         wavelength=vapour.wavelength)
table = ChiTable.from_npz("rb87_chi.npz")
```

What NLSE does with the table
(resampling, the step in $\ln I$, what it refuses) is in its
[`ChiTable` section](https://taladjidi.github.io/NLSE/solvers_overview.html#chitable-a-tabulated-susceptibility).

## Tier 2: χ(x, y) per slab

1. Build the pumping table with {func}`~alkalichi.pumping.build_pumping_table` (a
   natural-abundance or enriched cell takes `rates=` as in tier 1). Without `basis=` and `rates=` an equal call returns the same memoised table (the 8 latest are kept), so rebuilding it costs nothing; its arrays are read-only, so copy one before writing to it. Its intensity range is a limit, past which the slab solve clamps without a warning ([Build the medium](nonlocal-slab.md#build-the-medium)).
2. Build the same bare `NLSE` at the table's wavelength.
3. Build alkalichi's medium on the solver's own axes
   ({doc}`nonlocal-slab` details these calls).
4. Wrap it in NLSE's `NonlocalChi` with a slab length and call its `out_field` with
   the solver and the arguments of `simu.out_field`.

```python
from alkalichi.ballistic import plane_grid
from alkalichi.nonlocal_chi import CELL_RADIUS, default_transport, nonlocal_medium
from alkalichi.pumping import build_pumping_table
from NLSE import NonlocalChi

SLAB_LENGTH = 1e-3  # m: χ(x, y) is recomputed every millimetre
SLAB_PIXELS = 128  # per side, 100 µm: each slab solves the pumping on every pixel

pumping = build_pumping_table(TEMPERATURE, DETUNING)
simu = NLSE(alpha=0, power=POWER, window=WINDOW, n2=0, V=None, L=LENGTH,
            NX=SLAB_PIXELS, NY=SLAB_PIXELS, wvl=pumping.wavelength)
E_in = np.exp(-(simu.XX**2 + simu.YY**2) / WAIST**2).astype(np.complex64)

grid = plane_grid(simu.X, simu.Y, CELL_RADIUS)
medium = nonlocal_medium(grid, pumping, default_transport(pumping, CELL_RADIUS))
slabs = NonlocalChi(medium, slab_length=SLAB_LENGTH)
E_out = slabs.out_field(simu, E_in, LENGTH, verbose=False)
print(f"{beam_power(simu, E_out):.3f} W")  # 0.721 W
```

The two tiers are different models of the medium (local $\chi(I)$ against transported
pumping, {doc}`../explanation/tiers`), so the two output powers are not expected to
agree. `NonlocalChi` owns the state of the atoms from one slab to the next. What it does at
the cell wall and what a slab costs is in NLSE's
[`NonlocalChi` section](https://taladjidi.github.io/NLSE/solvers_overview.html#nonlocalchi-a-susceptibility-from-alkalichi).
NLSE's own how-to, [How to drive a nonlocal chi with alkalichi](https://taladjidi.github.io/NLSE/how-to/nonlocal-chi.html),
also solves $\chi$ on a coarser grid than the solver's and runs two beams in a `CNLSE`
({doc}`two-beams`).
