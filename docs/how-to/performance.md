# Make tables and slab solves faster

The first sections are about tier-1 tables; [Slab solves](#slab-solves-tier-2) is about
{func}`~alkalichi.nonlocal_chi.chi_map`.

A production table, 512 points per decade over $1$ to $10^6$ W/m², is 3073 intensities,
each a Doppler average over `n_velocity` steady states. These options of
{func}`~alkalichi.table.build_chi_table` trade time for accuracy or use more hardware.

(build-times)=
## Measured build times

Builds at the defaults for 87Rb D2 at 150 °C; `build_chi_table` with a 2.23 mm waist and 3073 intensities, the other tables with
`cache=False`. Ranges are two runs on the M3 Max and four on the Ryzen; in parentheses, the velocity classes of the default mesh:

| Table | First build, M3 Max | Repeat, M3 Max | First build, Ryzen 3 4100 | Repeat, Ryzen 3 4100 |
|---|---|---|---|---|
| `build_chi_table`, −2 GHz (10 classes) | 338–341 ms | 2.8–2.9 ms | 550–666 ms | 7.7–7.9 ms |
| `build_chi_table`, 0 GHz (119) | 100–104 ms | 17.7–18.3 ms | 195–203 ms | 48.2–49.9 ms |
| `build_trapped_table`, −2.5 GHz | 373–384 ms | 137–144 ms | 1.14–1.31 s | 555–630 ms |
| `build_trapped_table`, −0.25 GHz | 1.96–1.99 s | 1.62 s | 8.0–8.8 s | 8.4–8.6 s |
| `build_two_beam_table`, −3.64/+2.50 GHz (5) | 791–805 ms | 313–314 ms | 2.59–3.02 s | 1.51–1.89 s |
| `build_two_beam_table`, −2.5/−2 GHz (691) | 7.19–7.25 s | 7.01–7.06 s | – | – |

The rows ran in this order in one process, so a first build is shorter when an earlier row, or the pumping table
built after the χ(I) rows, has compiled part of it. A repeat
is the best of three builds, of one for the trapped tables and the last row, which was not timed on the Ryzen.
The −0.25 GHz trapped row is two later runs on each machine, at eed5784, which cut its velocity classes from 119 to 74
({doc}`../explanation/doppler`): 26 to 37 % less time than before.

Machines: Apple M3 Max (16 cores) and AMD Ryzen 3 4100 (8 threads), JAX 0.12.2, Python 3.13, one JAX CPU device, commit
fad97c1. The configuration, the script and the times before the changes of 21 and 22 December 2026 are in the
[profile](https://github.com/taladjidi/alkalichi/blob/90e97e8e1e4d09bdaa09607f750e06ba7b2b606c/benchmarks/profiles/2026-12-23-defaults.md); the other benchmark
scripts are described in
[benchmarks/README.md](https://github.com/taladjidi/alkalichi/blob/c292381b6b0501ed5c5b0b261a1598d98f2c083f/benchmarks/README.md).

At −2 GHz on a uniform mesh of 23 classes, the default until 2026-12-22, the pole method took 1.4–1.6 ms in float64 and
1.1–1.5 ms with `solver="float32"`. The direct method took 2.7–4.0 s, and 0.37–0.41 s at 32 points per decade (M3 Max
under other work, load average 8 to 14, JAX 0.12.1).

## Native pole method (the default)

When the native CPU extension is built (`uv sync` builds it), `build_chi_table` uses
the pole method: one pole setup per velocity class, then a sum of poles at every
intensity, threaded over the CPU cores in one call ({doc}`../explanation/poles`). Without the extension it uses
the direct method, which solves every (intensity, velocity) steady state with the JAX
solvers. It also uses the direct method, without a warning, with the excitation transfer or the
fine-structure mixing on (`rates.transfer_field` set). It also falls back to the direct method, with a `UserWarning`, when radiation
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

With the direct method (without the native extension, or with radiation trapping, excitation transfer or fine-structure mixing on), the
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
CPU above it is not faster ({ref}`above <build-times>`). `table.chi` is complex128 in both cases.
Changing the precision clears the JAX caches, so the next build compiles again. Tier 2
({func}`~alkalichi.nonlocal_chi.chi_map`) always computes in float64.

## Slab solves (tier 2)

{func}`~alkalichi.nonlocal_chi.chi_map` solves one linear system per velocity class with
restarted GMRES ({doc}`../explanation/nonlocal`). Its time is the number of operator
applications ("calls") times the time of one. Five choices set it, largest gain first; the numbers
are at −2.5 GHz, 5 W, 150 °C, each with the record in
[benchmarks/](https://github.com/taladjidi/alkalichi/blob/c292381b6b0501ed5c5b0b261a1598d98f2c083f/benchmarks/README.md) that gives its commit, its load and its command.
The {ref}`slab times <slab-times>` are at the current defaults. The other numbers are older: 19 velocity classes (the default until
2026-12-22; it is now 6) and, unless stated, $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$; with
$\sigma_\mathrm{vc}$ = 2.5e-17 m² (the default from 2026-12-04 to 2026-12-16) each class needs more calls, and a cold slab at 128² takes 4.1
times longer with `"native"` and 2.5 times with `"jax"`.
None of them was repeated at the current default, $\sigma_\mathrm{vc}$ = 1.0e-18 m², nor at the two-beam restart length of 30 (`TWO_BEAM_KRYLOV_DIMENSION`; 15 when these were measured, and still 15 with `"metal"` on a plane grid).

### Choose the solver

| `method=` | Runs | Use it |
|---|---|---|
| `"native"` | C++ on the CPU threads: the table lookup, the operator, GMRES and the start in the compiled extension, FFTW rows and its own column transforms | a plane window well inside a walled cell is solved on its own pixels, the dark cell around it eliminated ({doc}`nonlocal-slab`); default on a plane window or a radial grid, one beam or two, when the extension is built (`uv sync` builds it) and `"metal"` is not picked |
| `"cuda"` | the same solve on an NVIDIA GPU in float32, one beam or two, each class accepted there by a measured margin or checked in float64, state kept on the device | on request, built with `ALKALICHI_CUDA=1` ({doc}`nonlocal-slab`); a plane window as `"native"`'s, on its own pixels; on a radial grid as `"metal"`'s: every class at once in float32, each class's float64 residual formed on the device (the HODLR product in float64) and corrected while above the tolerance, the readout and trace tables uploaded once per medium |
| `"metal"` | GMRES in float32 on the Mac GPU, one beam or two, each class accepted there by a measured margin or checked in float64 on the CPU, state on the host | default on a Mac from a 288² box (`METAL_MIN_BOX_PIXELS`; 80² with two beams, `TWO_BEAM_METAL_MIN_BOX_PIXELS`, 400² when trapped, `TRAPPED_TWO_BEAM_METAL_MIN_BOX_PIXELS`) at a tolerance above 2·10⁻⁶ (built by default there, {doc}`nonlocal-slab`); on a radial grid on request: every class at once on the device, then each class checked in float64 on the CPU (the CPU library's HODLR product) and corrected on the device when above the tolerance, as a plane class |
| `"jax"` | JAX on the CPU | fallback; the only one with `axial_redistribution` or without the extension; `chi_map` cannot be called under `jax.jit` (it sums the intensity with NumPy) |

(slab-times)=
#### Slab times

A whole {func}`~alkalichi.nonlocal_chi.chi_map` call (`chi_maps` with two beams) at the defaults, $\chi$ on the host included, in a 12.8 mm window: the
ranges are two runs, three on the Ryzen and the RTX 3050, each the best of three marches of 10 slabs
([profile](https://github.com/taladjidi/alkalichi/blob/90e97e8e1e4d09bdaa09607f750e06ba7b2b606c/benchmarks/profiles/2026-12-23-defaults.md)).

- One beam: 5 W at −2.5 GHz, waist 2.23 mm, 6 velocity classes. Two beams: that beam at −3.64 GHz with a defect of 0.14 W,
  waist 1 mm, at +2.50 GHz, 5 classes, no wall.
- A march slab is 1 % weaker than the one before it; its time is the median of slabs 5 to 10. It starts from the
  [quadratic extrapolation](https://github.com/taladjidi/alkalichi/blob/c292381b6b0501ed5c5b0b261a1598d98f2c083f/benchmarks/profiles/2026-12-12-plane-metal-profile.md)
  of the last three slabs with one beam, the linear one of the last two with two beams.
- The first slab starts from zero, on a new medium in a process that has already compiled. With one beam at 256² and 512², `"native"` and `"cuda"` solve the window alone, and the
  first slab of a medium also forms the flights that meet the wall: 0.08 and 0.12 s on the M3 Max, about four fifths of that slab with `"cuda"` (`benchmarks/profiles/2026-12-23-wall-setup.md`).
- The M3 Max rows were timed at 7e189e9, the Ryzen's and the RTX 3050's at 1ffc374 and e8502ac, which have the same code (`benchmarks/profiles/2026-12-23-kernel-counters.md`, "Levers 5 and 6").

| Machine | `method=` | Beams | March slab, 128², 256², 512² | First slab, 128², 256², 512² |
|---|---|---|---|---|
| M3 Max | `"native"` | one | 8.7–9.3 ms; 11.5–11.7 ms; 39.7–39.9 ms | 33.6–39.6 ms; 126–140 ms; 281–283 ms |
| M3 Max | `"native"` | two | 20.9–23.5 ms; 113–114 ms; 515–519 ms | 44.6–44.7 ms; 176–177 ms; 663–686 ms |
| M3 Max | `"metal"` | one | 3.0–3.2 ms; 7.8–7.9 ms; 34.4–35.0 ms | 23.2–23.3 ms; 66.0–71.0 ms; 193–196 ms |
| M3 Max | `"metal"` | two | 8.1–8.4 ms; 23.6–24.2 ms; 106 ms | 26.5–27.4 ms; 53.1–55.1 ms; 140–142 ms |
| Ryzen 3 4100 | `"native"` | one | 37.4–38.9 ms; 45.0–45.9 ms; 177–181 ms | 141–146 ms; 481–486 ms; 1.09–1.10 s |
| Ryzen 3 4100 | `"native"` | two | 89.0–90.8 ms; 559–571 ms; 2.69–2.70 s | 182–186 ms; 794–831 ms; 3.38–3.40 s |
| RTX 3050 | `"cuda"` | one | 9.9–10.0 ms; 13.4–13.5 ms; 33.9–34.4 ms | 30.5–30.7 ms; 323–332 ms; 586–607 ms |
| RTX 3050 | `"cuda"` | two | 28.5–28.6 ms; 95.7–96.0 ms; 365–366 ms | 75.0–75.4 ms; 148 ms; 445–447 ms |

`"jax"` takes 3.4 s and 47 s for a cold one-beam slab at 128² and 512² where `"native"` took 0.35 s and 5.0 s (M3 Max, 76843cf: 19 classes,
8 populations, tolerance 10⁻⁶; [README](https://github.com/taladjidi/alkalichi/blob/c292381b6b0501ed5c5b0b261a1598d98f2c083f/benchmarks/README.md) "Tier-2 slab stages").
The four methods agree to the tolerance and a state of one starts another.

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

With `trapping=` ({ref}`trapped-fine`) the readout also looks up each fine pixel's rates. Warm slabs of a march that
loses 1 % a slab, the 512² solved pixels over the whole cell, χ on the host, ms (median of slabs 3 to 10; 5 W at −2.5 GHz,
waist 2.23 mm; two beams, at −3.6423 GHz with a defect of 0.14 W, waist 0.3 mm, at +2.5036 GHz; default tables, 2026-12-29):

| Machine | `method=` | Beams | bare, f = 1, 2, 4 | trapped, f = 1, 2, 4 |
|---|---|---|---|---|
| M3 Max | `"native"` | one | 42, 53, 80 | 112, 127, 169 |
| M3 Max | `"native"` | two | 367, 393, 452 | 236, 274, 337 |
| M3 Max | `"metal"` | one | 11, 13, 17 | 60, 64, 79 |
| M3 Max | `"metal"` | two | 59, 68, 78 | 131, 147, 169 |
| RTX 3050 | `"cuda"` | one | 31, 43, 119 | 159, 215, 334 |
| RTX 3050 | `"cuda"` | two | 177, 225 to 270, 390 to 590 | 500, 580 to 690, 880 to 1350 |

At 2048² fine pixels two trapped beams hold 268 MB of table nodes and weights on the host during the readout. The
ranges are medians of several runs on the RTX 3050's host, bare ones before and after this readout alike: the short times came
with over 6 GB of its 16 GB free, the long ones with under 3 GB.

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

With `initial=state`, each slab starts from one, two or three (at most two with two beams) of
the last solutions extrapolated one slab ahead, plain or scaled by the intensity sums: the
choice that would have come closest to the slab just solved, on a sample of its entries; the
first slabs take the highest order held ({doc}`nonlocal-slab`). The start is formed in one
threaded pass of the library (on the GPU with `"cuda"`).

The extrapolation assumes evenly spaced slabs. Scaling by the sums cuts the growth absorption
causes along $z$. Measured with the earlier rule of 2026-12-03 (scaled where the sums showed a
sustained decay), on NLSE's 200-slab march
([`examples/alkalichi_vapour.py`](https://github.com/taladjidi/NLSE/blob/b23c3c8/examples/alkalichi_vapour.py)
at NLSE b23c3c8, run over 20 cm, 128² and 256², native, M3 Max): the calls per slab at slabs
150–200 went from 112 to 64–65 at 1 W, −2 GHz and from 76–80 to 56–59 at 5 W, −2.5 GHz, for
11 774–11 893 calls in all against 19 250–19 392 at 1 W and 9 770–10 038 against
12 261–12 478 at 5 W (`benchmarks/profiles/2026-12-03-march-growth.md`).

### Loosen or tighten the tolerance

`tolerance` is the relative residual at which each class stops; the default
`SOLVE_TOLERANCE` is 10⁻⁵. The error each tolerance leaves on $\delta\chi$, along a warm march too, and where the GPU
methods check a class in float64 are in {ref}`tier2-solver-tolerance`. Below,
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

Between 10⁻⁶ and 10⁻⁵ the exit vortices of that march (plain starts)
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
