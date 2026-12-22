# Make tables and slab solves faster

The first sections are about tier-1 tables; [Slab solves](#slab-solves-tier-2) is about
{func}`~alkalichi.nonlocal_chi.chi_map`.

A production table, 512 points per decade over $1$ to $10^6$ W/m², is 3073 intensities,
each a Doppler average over `n_velocity` steady states. These options of
{func}`~alkalichi.table.build_chi_table` trade time for accuracy or use more hardware.

## Measured build times

Times of `build_chi_table(423.15, 2.23e-3, detuning, ...)` after a first build that
compiles, best of three, from two runs:

| `table.method`, solver | Detuning | Points per decade (intensities) | `n_velocity` | Time |
|---|---|---|---|---|
| `"poles"`, float64 | −2 GHz | 512 (3073) | 23 | 1.4–1.6 ms |
| `"poles"`, float64 | 0 GHz, `n_velocity=1701` (the default uniform mesh until 2026-12-22; it now has 1419 nodes, and the default is graded, 119 classes, not timed here) | 512 (3073) | 1701 | 18–21 ms |
| `"poles"`, `solver="float32"` | −2 GHz | 512 (3073) | 23 | 1.1–1.5 ms |
| `"direct"`, float64 | −2 GHz | 32 (193) | 23 | 0.37–0.41 s |
| `"direct"`, float64 | −2 GHz | 512 (3073) | 23 | 2.7–4.0 s |

The −2 GHz rows were measured on the uniform mesh of 23 classes, the default until 2026-12-22; it
is now a Gauss–Hermite rule of 10.

The `"direct"` rows were measured with `method="direct"` (removed 2026-12-09) with the
extension built; the same JAX solve now runs without the native extension, with trapping
on, or for a rank below `min_rank`.

Machine: Apple M3 Max (16 cores), CPU only, JAX 0.12.1, Python 3.13, one JAX CPU device.
The machine was running other work at the same time (load average 8 to 14), so these are
upper bounds; compare ratios rather than absolute times. The benchmark scripts of the
repository, and how to run them, are described in
[benchmarks/README.md](https://github.com/taladjidi/alkalichi/blob/c292381b6b0501ed5c5b0b261a1598d98f2c083f/benchmarks/README.md).

## Native pole method (the default)

When the native CPU extension is built (`uv sync` builds it), `build_chi_table` uses
the pole method: one pole setup per velocity class, then a sum of poles at every
intensity, threaded over the CPU cores in one call ({doc}`../explanation/poles`). Without the extension it uses
the direct method, which solves every (intensity, velocity) steady state with the JAX
solvers. It also falls back to the direct method, with a `UserWarning`, when radiation
trapping is on and on a hand-built basis whose light couples no level (coupling rank 0,
{doc}`../explanation/poles`). There is no switch between the two; `table.method` records
the one a table used.

The two give the same production table to 2.7 × 10⁻¹⁴ relative at −2 GHz
({doc}`../explanation/poles`). The pole method ignores `devices` (it still checks
them) and `batch_size`, and runs on the CPU whatever JAX's default device is. The sections below on devices and mixed precision apply to
the direct method only. On an x86-64 CPU with AVX2 and FMA the extension runs AVX2
kernels; the environment variable `ALKALICHI_CPU_BASELINE=1` (exactly `1`, read at every
call) forces its baseline kernels, to compare the two on one machine.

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

With the direct method (without the native extension, or with radiation trapping on), the
intensities are split over JAX devices, and JAX exposes one CPU device by default. Ask for
more **before the first JAX computation** of the process; without the extension, this call
takes the direct method:

```python
import jax

jax.config.update("jax_num_cpu_devices", 8)

from alkalichi.table import build_chi_table

table = build_chi_table(423.15, 2.23e-3, -2.0e9)
```

The docstring of `build_chi_table` reports a 3.7× end-to-end speed-up of the direct
method on 16 threads of an M3 Max, for this call. It does not apply to the pole method, which already
uses every core and ignores `devices`. Pass `devices=` to choose a subset, and `batch_size=` to set how many
intensities each device solves per step (one at a time on CPU by default).

## Mixed precision

`solver="mixed"` factorises in float32 and refines the solution twice in float64
({func}`alkalichi.steady.steady_state`). It is the default on GPU, where float64 is slow.
It applies to the direct method; the pole method runs it in float64. Its largest relative
error on χ is 2.7 × 10⁻¹⁴ on the −2 GHz Zeeman table of this call without the native
extension (`REFINEMENT_STEPS` in {mod}`alkalichi.steady`, `benchmarks/precision.py`).

```python
table = build_chi_table(423.15, 2.23e-3, -2.0e9, solver="mixed")
```

## Fewer velocity classes

`n_velocity` replaces the default Doppler mesh, chosen to meet the phase budget (a Gauss–Hermite
rule off resonance, a graded mesh near it: {doc}`../explanation/doppler`), by a uniform mesh of that
size. A smaller odd value is faster and less accurate; check the change of `table.chi`
against the default before relying on it.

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
With the pole method only the precision of the solver matters: `"float32"` runs the
native float32 kernels, `"float64"` and `"mixed"` run in float64. At −2 GHz the float32
pole table differs from the float64 one by 2.5 × 10⁻⁷ of the largest $|\chi|$, and on the
CPU above it is not faster (table above). `table.chi` is complex128 in both cases.
Changing the precision clears the JAX caches, so the next build compiles again. Tier 2
({func}`~alkalichi.nonlocal_chi.chi_map`) always computes in float64.

## Slab solves (tier 2)

{func}`~alkalichi.nonlocal_chi.chi_map` solves one linear system per velocity class with
restarted GMRES ({doc}`../explanation/nonlocal`). Its time is the number of operator
applications ("calls") times the time of one. Five choices set it, largest gain first; the numbers
are at −2.5 GHz, 5 W, 150 °C (19 velocity classes, the default until 2026-12-22; it is now 6), each with the record in
[benchmarks/](https://github.com/taladjidi/alkalichi/blob/c292381b6b0501ed5c5b0b261a1598d98f2c083f/benchmarks/README.md) that gives its commit, its load and its command.
Unless stated they were measured with $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$; with
$\sigma_\mathrm{vc}$ = 2.5e-17 m² (the default from 2026-12-04 to 2026-12-16) each class needs more calls, and a cold slab at 128² takes 4.1
times longer with `"native"` and 2.5 times with `"jax"`.
No time on this page was repeated at the current default, $\sigma_\mathrm{vc}$ = 1.0e-18 m², nor at the two-beam restart length of 30 (`TWO_BEAM_KRYLOV_DIMENSION`, 15 when these were measured: on Metal a smooth 256² march then costs +69 % cold and +18 to +24 % warm and holds 1.75 × the Krylov basis, M3 Max, 2026-12-16).

### Choose the solver

| `method=` | Runs | Use it |
|---|---|---|
| `"native"` | C++ on the CPU threads: the table lookup, the operator, GMRES and the start in the compiled extension, FFTW rows and its own column transforms | a plane window well inside a walled cell is solved on its own pixels, the dark cell around it eliminated ({doc}`nonlocal-slab`); default on a plane window or a radial grid, one beam or two, when the extension is built (`uv sync` builds it) and `"metal"` is not picked |
| `"cuda"` | the same solve on an NVIDIA GPU in float32, one beam or two, each class accepted there by a measured margin or checked in float64, state kept on the device | on request, built with `ALKALICHI_CUDA=1` ({doc}`nonlocal-slab`); a plane window as `"native"`'s, on its own pixels; on a radial grid as `"metal"`'s: every class at once in float32, each class's float64 residual formed on the device (the HODLR product in float64) and corrected while above the tolerance, the readout and trace tables uploaded once per medium |
| `"metal"` | GMRES in float32 on the Mac GPU, one beam or two, each class accepted there by a measured margin or checked in float64 on the CPU, state on the host | default on a Mac from a 288² box (`METAL_MIN_BOX_PIXELS`; 80² with two beams, `TWO_BEAM_METAL_MIN_BOX_PIXELS`) at a tolerance above 2·10⁻⁶ (built by default there, {doc}`nonlocal-slab`); on a radial grid on request: every class at once on the device, then each class checked in float64 on the CPU (the CPU library's HODLR product) and corrected on the device when above the tolerance, as a plane class |
| `"jax"` | JAX on the CPU | fallback; the only one with `axial_redistribution` or without the extension; `chi_map` cannot be called under `jax.jit` (it sums the intensity with NumPy) |

(slab-times)=
#### Slab times

Each row against `"native"` on the same machine (M3 Max, 16 threads; RTX 3050 beside a
Ryzen 3 4100, 8 threads). A march slab starts from the quadratic extrapolation of the last three slabs with one beam, the linear one of the last two with two beams (all linear from 2026-12-12 to 2026-12-22), a cold one
from zero. The quadratic took 71–83 calls a slab at 256² on Metal on a smooth 1 % drift (1 % less power and 1 % more waist per slab) against 104–110 for the linear start, and about twice the linear start's calls on the two-beam NLSE marches of a fit ([profile](https://github.com/taladjidi/alkalichi/blob/c292381b6b0501ed5c5b0b261a1598d98f2c083f/benchmarks/profiles/2026-12-12-plane-metal-profile.md) "Warm start"). The rows below were measured with the quadratic start. One beam: the reduced table of that time (19 classes × 5 populations); the `"jax"` row was measured with $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$, the default until 2026-12-04, and the `"metal"` and `"cuda"` rows with $\sigma_\mathrm{vc}$ = 2.5e-17 m², at which a cold slab takes about three times the operator calls (430–452 against about 150). Two beams: $\sigma_\mathrm{vc}$ = 2.5e-17 m², 19 classes × 10
populations, a wall-less box the size of the window. Tolerance 10⁻⁵ unless stated.

| `method=` | Beams, machine | Window | March slab | Cold slab | `"native"`, march; cold | Source |
|---|---|---|---|---|---|---|
| `"jax"` | one, M3 Max | 128², 512² | – | 3.4 s, 47 s | –; 0.35 s, 5.0 s | [README](https://github.com/taladjidi/alkalichi/blob/c292381b6b0501ed5c5b0b261a1598d98f2c083f/benchmarks/README.md) "Tier-2 slab stages" (76843cf; 8 populations, tolerance 10⁻⁶) |
| `"cuda"` | one, RTX 3050 | 128², 256², 512² | 28–32, 77–88, 284–353 ms (44–48, 147–168, 542–612 ms with every class checked in float64) | 236–238 ms, 621–626 ms, 2.47–2.49 s | 0.16–0.22, 0.79–0.90, 3.04–3.63 s; 1.03–1.23, 4.82–4.90, 20.5–20.8 s | [box-slab](https://github.com/taladjidi/alkalichi/blob/c292381b6b0501ed5c5b0b261a1598d98f2c083f/benchmarks/profiles/2026-12-08-box-slab.md) (79a8698) |
| `"metal"` | one, M3 Max | 128², 256², 512² | 11.4–12.6, 28–33, 126–157 ms (18–21, 52–60, 206–235 ms with every class checked in float64) | 90–92 ms, 256 ms, 1.10–1.12 s | 36–54, 131–165, 546–665 ms; 0.30–0.33, 1.27–1.30, 4.97–5.03 s | [mac-slab](https://github.com/taladjidi/alkalichi/blob/c292381b6b0501ed5c5b0b261a1598d98f2c083f/benchmarks/profiles/2026-12-09-mac-slab.md) (de081e4) |
| `"metal"` | two, M3 Max | 80², 256², 512² | 16.2, 46, 191 ms | 57, 171, 742 ms | 27.1, 170, 871 ms; 103, 855, 3893 ms | [chi-maps](https://github.com/taladjidi/alkalichi/blob/c292381b6b0501ed5c5b0b261a1598d98f2c083f/benchmarks/profiles/2026-12-05-chi-maps.md) "Metal" (cb69544) |
| `"cuda"` | two, RTX 3050 | 256², 512² | 0.19, 0.72 s | 0.54, 2.0 s | 0.93, 5.6 s; 4.6, 21 s | [chi-maps](https://github.com/taladjidi/alkalichi/blob/c292381b6b0501ed5c5b0b261a1598d98f2c083f/benchmarks/profiles/2026-12-05-chi-maps.md) "CUDA" (7895d6d) |

The `"metal"` march times include the start; the one-beam `"native"` ones leave out its start
pass (4 and 16 ms at 256² and 512²). The GPU rows ran with a device margin of 10⁻⁶; the
current 2·10⁻⁶ adds at most 2–3 % to the two-beam rows ([chi-maps](https://github.com/taladjidi/alkalichi/blob/c292381b6b0501ed5c5b0b261a1598d98f2c083f/benchmarks/profiles/2026-12-05-chi-maps.md),
"Device margin at g = 10"). The four methods agree to the tolerance and a state of one starts
another.

With `"metal"`, a $\chi$ readout on a finer intensity also runs on the GPU, in float32 (3.8 × 10⁻⁷
of max |χ − χ(0)| from the CPU's at worst): 5.6 ms against 23 ms on the 16 CPU threads at
1024², f = 4, and 10 ms against 25 ms at f = 2 (warm calls 86 and 302 ms, against 99 and 317 ms
with the CPU readout; `benchmarks/profiles/2026-12-03-metal-solve.md`, "Fine readout", cfced2b).
With `"cuda"` it runs on the GPU in float32, as `"metal"`'s (2.5 × 10⁻⁷ to 2.7 × 10⁻⁷ of
max |χ − χ(0)| from the CPU's): 14 ms against 92 ms on the 8 CPU threads at 1024², f = 2, on the
RTX 3050 (11 ms for an intensity on the device), and 43 ms against 387 ms at 2048², f = 4; `chi_map`
always reads out in float32 there, and the float64 readout, 57 and 210 ms, is kept for a direct
`alkalichi.cuda.slab_fine_chi(..., solver="float64")`
(`benchmarks/profiles/2026-12-03-coarse-readout.md`, "CUDA readout" and "Float32 CUDA readout").

The CPU and CUDA solvers end a velocity class without a last operator application when the
residual formed from its Krylov basis meets the tolerance: 19 calls fewer per solve, one
per class, at any start.

### Keep the reduced table

{func}`~alkalichi.pumping.build_pumping_table` keeps one population per $m \to -m$ pair,
5 of the 8 sublevels, when the table has that symmetry (`use_reflection=True`, the
default). The iteration count is unchanged, the memory and the bytes per call drop to
about 5/8: 1.6 to 1.7 times faster cold on the CPU at 128² to 512² (Ryzen 3 4100,
8 threads), and less device memory in a march with
`"cuda"` (measured GiB in {doc}`nonlocal-slab`). $\chi$ agrees with the full table to 5 × 10⁻¹¹ relative at a solve tolerance of
10⁻¹⁰ ({doc}`../reference/tier2-accuracy`).

### Pass the state from slab to slab

With `initial=state`, the solve starts from the last three solutions (the last two with two
beams) extrapolated one slab ahead ({doc}`nonlocal-slab`). The start is formed in one threaded pass of the library (on
the GPU with `"cuda"`).

The extrapolation assumes evenly spaced slabs. Where the intensity sums show a sustained
decay it is scaled by them, which cuts the growth absorption causes along $z$: on NLSE's
200-slab march ([`examples/alkalichi_vapour.py`](https://github.com/taladjidi/NLSE/blob/b23c3c8/examples/alkalichi_vapour.py)
at NLSE b23c3c8, run over 20 cm, 128² and 256², native, M3 Max) the
calls per slab at slabs 150–200 go from 112 to 64–65 at 1 W, −2 GHz and from 76–80 to
56–59 at 5 W, −2.5 GHz, for 11 774–11 893 calls in all against 19 250–19 392 at 1 W and
9 770–10 038 against 12 261–12 478 at 5 W (`benchmarks/profiles/2026-12-03-march-growth.md`).

### Loosen or tighten the tolerance

`tolerance` is the relative residual at which each class stops; the default
`SOLVE_TOLERANCE` is 10⁻⁵. The GPU methods accept a class on its float32 residual plus a margin
of 2·10⁻⁶. With `"cuda"` that acceptance is off below 3·10⁻⁶ (the margin plus the float32
floor 10⁻⁶), with `"metal"` at or below 2·10⁻⁶; every class is then checked in float64. At
10⁻⁶ a warm 256² CUDA march slab costs 0.22–0.26 s against 0.08–0.095 s at 10⁻⁵ (RTX 3050,
$\sigma_\mathrm{vc}$ = 2.5e-17 m²;
[profile](https://github.com/taladjidi/alkalichi/blob/c292381b6b0501ed5c5b0b261a1598d98f2c083f/benchmarks/profiles/2026-12-04-sigma-vc.md), sections b and c).
The error each tolerance leaves on $\delta\chi$ is in {ref}`tier2-solver-tolerance`. Below,
the calls and seconds are of a quadratic-start (until 2026-12-12) march slab of a drifting
Gaussian beam at 256² (1 % less power and 1 % more waist per slab, $\sigma_\mathrm{vc}$ = 2.5e-17 m²,
M3 Max); the last column is a
200-slab march of a vortex pair over 20 cm at 512² on the same Mac (under intermittent load;
its input field is not in the repository), with $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$
([README](https://github.com/taladjidi/alkalichi/blob/c292381b6b0501ed5c5b0b261a1598d98f2c083f/benchmarks/README.md) "Solve tolerance", 9752f48).

| `tolerance` | Calls per slab | Seconds per slab | 200-slab march, 512², $\sigma_\mathrm{SE}$ |
|---|---|---|---|
| 1e-4 | | | 200 s |
| 1e-5 (default) | 67–84 | 0.12–0.16 | 228 s |
| 1e-6 | 92–121 | 0.18–0.23 | 293 s |

These errors are of one cold solve. Along a warm march each slab stops just under the
tolerance from a start already close to it: on NLSE's 200-slab march at
$\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$ the largest error on
$\delta\chi$ is 1.3e-5 to 1.5e-5 of the contrast at 1 W and 1.4e-5 to 2.1e-5 at 5 W
(`benchmarks/profiles/2026-12-03-march-growth.md`). Before the start was scaled by the
intensity sums it was 2.4e-6 at 128² and 4.4e-6 at 256² at 1 W, against 1.5e-5 and 1.3e-5
after: a closer start stops GMRES nearer the tolerance, in fewer calls.

Between 10⁻⁶ and 10⁻⁵ the exit vortices of that march (plain starts, before that scaling)
moved by 2.5 nm (25 µm pixels) and the transmission by 8 × 10⁻⁷ relative, for 22 % less
time. Pass `tolerance=1e-6` to reproduce results computed at 10⁻⁶. 10⁻⁴ saved
another 12 % of that march for about ten times the error; on the Gaussian beam above the
default sat on the floor of two calls per class at $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$.

### Use thicker slabs

`chi_map` is called once per slab, so the slab thickness sets the number of solves; the
error is that of holding $\chi$ fixed over a slab. In the vortex march above at tolerance
10⁻⁵, 2 mm slabs instead of 1 mm took 134 s instead of 228 s and moved the exit vortices
by 83 nm and the transmission by 1.8 × 10⁻⁴ relative; 4 mm slabs took 82 s, 1.3 µm and
8.5 × 10⁻⁴. Check the change on your own beam before relying on it.
