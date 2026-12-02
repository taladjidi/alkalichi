# Make table builds faster

A production table, 512 points per decade over $1$ to $10^6$ W/m², is 3073 intensities,
each a Doppler average over `n_velocity` steady states. These options of
{func}`~alkalichi.table.build_chi_table` trade time for accuracy or use more hardware.

## Measured build times

Times of `build_chi_table(423.15, 2.23e-3, detuning, ...)` after a first build that
compiles, best of three, from two runs:

| Method, solver | Detuning | Points per decade (intensities) | `n_velocity` | Time |
|---|---|---|---|---|
| `"poles"`, float64 | −2 GHz | 512 (3073) | 23 | 1.4–1.6 ms |
| `"poles"`, float64 | 0 GHz | 512 (3073) | 1701 | 18–21 ms |
| `"poles"`, `solver="float32"` | −2 GHz | 512 (3073) | 23 | 1.1–1.5 ms |
| `"direct"`, float64 | −2 GHz | 32 (193) | 23 | 0.37–0.41 s |
| `"direct"`, float64 | −2 GHz | 512 (3073) | 23 | 2.7–4.0 s |

Machine: Apple M3 Max (16 cores), CPU only, JAX 0.12.1, Python 3.13, one JAX CPU device.
The machine was running other work at the same time (load average 8 to 14), so these are
upper bounds; compare ratios rather than absolute times. The benchmark scripts of the
repository, and how to run them, are described in
[benchmarks/README.md](https://github.com/taladjidi/alkalichi/blob/main/benchmarks/README.md).

## Native pole method (the default)

When the native CPU extension is built (`uv sync` builds it), `build_chi_table` uses
`method="poles"`: one pole setup per velocity class, then a sum of poles at every
intensity, threaded over the CPU cores in one call ({doc}`../explanation/poles`). Without the extension it falls back
to `method="direct"`, which solves every (intensity, velocity) steady state with the JAX
solvers. It also falls back, with a `UserWarning`, on a hand-built basis whose coupling
rank is below the limit of the native kernels ({doc}`../explanation/poles`). Check which
one a table used with `table.method`, and force the JAX path with

```python
table = build_chi_table(423.15, 2.23e-3, -2.0e9, method="direct")
```

The two give the same production table to 2.5 × 10⁻¹⁴ relative at −2 GHz
({doc}`../explanation/poles`). The pole method ignores `devices` (it still checks
them) and `batch_size`. The sections below on devices and mixed precision apply to
`method="direct"` only.

## Fewer intensities

`points_per_decade` sets the grid density. The default, 512, keeps the interpolation
error of the phase over a 20 cm cell at 2.83 × 10⁻⁴ rad at −2 GHz, below the π/5000
target (`POINTS_PER_DECADE` in {mod}`alkalichi.table`). For exploration, 16 to 32 points per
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

The docstring of `build_chi_table` reports a 3.7× end-to-end speed-up of the direct
method on 16 threads of an M3 Max. It does not apply to the pole method, which already
uses every core and ignores `devices`. Pass `devices=` to choose a subset, and `batch_size=` to set how many
intensities each device solves per step (one at a time on CPU by default).

## Mixed precision

`solver="mixed"` factorises in float32 and refines the solution twice in float64
({func}`alkalichi.steady.steady_state`). It is the default on GPU, where float64 is slow.
Its largest relative error on χ is 2.7 × 10⁻¹⁴ on the −2 GHz Zeeman table
(`REFINEMENT_STEPS` in {mod}`alkalichi.steady`).

```python
table = build_chi_table(423.15, 2.23e-3, -2.0e9, method="direct", solver="mixed")
```

## Fewer velocity classes

`n_velocity` overrides the Doppler mesh size, which is otherwise chosen to meet the phase
budget ({doc}`../explanation/doppler`). A smaller odd value is faster and less accurate;
check the change of `table.chi` against the default before relying on it.

## Choose float32 or float64

The package computes in float64 by default. {func}`alkalichi.set_precision` switches the
whole process to float32, and {func}`alkalichi.using_precision` does it for a block:

```python
from alkalichi import using_precision

with using_precision("float32"):
    table = build_chi_table(423.15, 2.23e-3, -2.0e9)
print(table.solver)  # "float32"
```

The precision sets the default `solver` of `build_chi_table`: `"float32"` under float32,
otherwise `"float64"` on CPU and `"mixed"` on GPU. An explicit `solver=` overrides it.
With `method="poles"` only the precision of the solver matters: `"float32"` runs the
native float32 kernels, `"float64"` and `"mixed"` run in float64. At −2 GHz the float32
pole table differs from the float64 one by 2.5 × 10⁻⁷ of the largest $|\chi|$, and on the
CPU above it is not faster (table above). `table.chi` is complex128 in both cases.
Changing the precision clears the JAX caches, so the next build compiles again. Tier 2
({func}`~alkalichi.nonlocal_chi.chi_map`) always computes in float64.
