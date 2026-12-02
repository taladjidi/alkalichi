# Make table builds faster

A production table, 512 points per decade over $1$ to $10^6$ W/m², is 3073 intensities,
each a Doppler average over `n_velocity` steady states. These options of
{func}`~alkalichi.table.build_chi_table` trade time for accuracy or use more hardware.

## Native pole method (the default)

When the native CPU extension is built (`uv sync` builds it), `build_chi_table` uses
`method="poles"`: one pole setup per velocity class, then a sum of poles at every
intensity, threaded over the CPU cores in one call. Without the extension it falls back
to `method="direct"`, which solves every (intensity, velocity) steady state with the JAX
solvers. Check which one a table used with `table.method`, and force the JAX path with

```python
table = build_chi_table(423.15, 2.23e-3, -2.0e9, method="direct")
```

On the production Zeeman tables (512 points per decade, default mesh) the two agree to
2.5 × 10⁻¹⁴ relative on every node at −2 GHz and 4 × 10⁻¹² on resonance, where the
largest difference, 2.2 × 10⁻¹⁵ in χ, is 3 × 10⁴ times below the Doppler tolerance
(`doppler_tolerance`, 6.8 × 10⁻¹¹). The pole method ignores `devices` (it still checks
them) and `batch_size`, and uses only the precision of `solver`: `"float32"` runs its
float32 kernels, the other solvers float64. The sections below on devices and mixed
precision apply to `method="direct"`.

## Fewer intensities

`points_per_decade` sets the grid density. The default, 512, keeps the interpolation
error of the phase over a 20 cm cell at 2.83 × 10⁻⁴ rad at −2 GHz, below the π/5000
target (`alkalichi/table.py`, `POINTS_PER_DECADE`). For exploration, 16 to 32 points per
decade are enough to see the shape:

```python
table = build_chi_table(423.15, 2.23e-3, -2.0e9, points_per_decade=32)
```

Narrow the range with `intensity_min` and `intensity_max` (W/m²) if your beam never
reaches the edges.

## More CPU devices

With `method="direct"`, the intensities are split over JAX devices, and JAX exposes one
CPU device by default. Ask for more **before the first JAX computation** of the process:

```python
import jax

jax.config.update("jax_num_cpu_devices", 8)

from alkalichi.table import build_chi_table

table = build_chi_table(423.15, 2.23e-3, -2.0e9, method="direct")
```

The docstring of `build_chi_table` reports a 3.7× end-to-end speed-up on 16 threads of an
M3 Max. Pass `devices=` to choose a subset, and `batch_size=` to set how many
intensities each device solves per step (one at a time on CPU by default).

## Mixed precision

`solver="mixed"` factorises in float32 and refines the solution twice in float64
({func}`alkalichi.steady.steady_state`). It is the default on GPU, where float64 is slow.
Its largest relative error on χ is 2.7 × 10⁻¹⁴ on the −2 GHz Zeeman table
(`alkalichi/steady.py`, `REFINEMENT_STEPS`).

```python
table = build_chi_table(423.15, 2.23e-3, -2.0e9, method="direct", solver="mixed")
```

## Fewer velocity classes

`n_velocity` overrides the Doppler mesh size, which is otherwise chosen to meet the phase
budget ({doc}`../explanation/doppler`). A smaller odd value is faster and less accurate;
check the change of `table.chi` against the default before relying on it.
