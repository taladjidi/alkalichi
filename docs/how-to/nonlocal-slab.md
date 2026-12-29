---
file_format: mystnb
kernelspec:
  name: python3
---

# Compute χ(x, y) of a slab

Tier 2 gives the susceptibility on a transverse intensity map, with the pumped atoms
carried across the beam ({doc}`../explanation/nonlocal`). A propagation calls it once
per slab of the cell. This page builds the medium for the reference regime (150 °C,
−2 GHz from F = 2 → F′ = 3) and computes $\chi(x, y)$ for two successive slabs of a
1 W Gaussian beam of waist 2.23 mm.

```{code-cell} python
import math

import matplotlib.pyplot as plt
import numpy as np

from alkalichi.ballistic import plane_grid
from alkalichi.nonlocal_chi import chi_map, default_transport, nonlocal_medium
from alkalichi.pumping import build_pumping_table
```

```{code-cell} python
:tags: [remove-cell]
import figstyle

%config InlineBackend.figure_formats = ["svg"]
figstyle.apply()
```

## Build the medium

1. Tabulate the local pumping of the cell with
   {func}`~alkalichi.pumping.build_pumping_table`: temperature in K, detuning in Hz from
   the default reference. It picks the Doppler mesh and the intensity nodes itself. For a
   natural-abundance or enriched cell, pass `rates=collision_rates(..., isotope_fraction=eta)`
   ({doc}`cell-parameters`). The table's intensity range is a limit: `chi_map` and `chi_maps` clamp any intensity above the table's top node to that node, without a warning (`intensity_max`, $10^6$ W/m² by default; for two beams $10^6$ W/m² on the fluid axis and $3\times10^7$ W/m² on the defect axis). Compare `intensity.max()` with the table before a run and rebuild with a larger `intensity_max` (`fluid_range`, `defect_range`).
2. Get the transport of the cell with {func}`~alkalichi.nonlocal_chi.default_transport`;
   build a {class}`~alkalichi.slab.Transport` yourself to change the speed, the
   collision rate or the cell radius.
3. Describe your window with {func}`~alkalichi.ballistic.plane_grid`: uniform $x$ and
   $y$ coordinates in m, with the cell axis at $x = y = 0$. For a round beam,
   {func}`~alkalichi.ballistic.radial_grid` is the radial alternative.
4. Combine them with {func}`~alkalichi.nonlocal_chi.nonlocal_medium`.

{func}`~alkalichi.ballistic.plane_grid` pads the window to the 5-smooth box (prime
factors 2, 3 and 5 only) that holds the cell at the least modelled FFT cost, because the FFT
of a 298² box takes 4.5× as long as that of a 300² box and an odd size costs 1.4× per point
(a least size of 1118 becomes 1152, not 1125); the errors and run times of each grid are in
{doc}`../reference/tier2-accuracy`.

```{code-cell} python
pumping = build_pumping_table(273.15 + 150.0, -2.0e9)
transport = default_transport(pumping)
n_pixels, width = 64, 12e-3  # pixels per side, window width in m
x = (np.arange(n_pixels) - (n_pixels - 1) / 2) * (width / n_pixels)
medium = nonlocal_medium(plane_grid(x, x, transport.cell_radius), pumping, transport)
print(f"{pumping.n_velocity} velocity classes, speed {transport.speed:.1f} m/s, "
      f"collision rate {transport.rate:.3e} s^-1, cell radius {transport.cell_radius * 1e3:.1f} mm")
```

## Compute χ on a slab, then the next one

{func}`~alkalichi.nonlocal_chi.chi_map` takes the intensity on the window in W/m² and
returns $\chi$ there and a state. The index change is measured from the dark cell, so
compute $\chi$ at zero intensity once. Pass the state of one slab as `initial=` to the
next: the solve starts from the previous solutions extrapolated one slab ahead (from the
previous slab alone on the second slab, linearly on the third, quadratically from the fourth on;
with two beams linearly from the third on) and converges in
fewer iterations when the intensity changes smoothly from slab to slab.
The operator calls and times on this page were measured before 2026-12-16, at
$\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$ or 2.5e-17 m² (the default from 2026-12-04 to
2026-12-16); none was repeated at the current default, 1.0e-18 m².

```{code-cell} python
radius = np.hypot(x[:, None], x[None, :])
waist = 2.23e-3  # m, 1/e^2 intensity radius
chi_dark, _ = chi_map(medium, np.zeros(radius.shape))
centre = n_pixels // 2 - 1  # pixel nearest the axis
state = None
for power in (1.0, 0.99):  # W; the second slab has lost 1 % of the power
    intensity = 2 * power / (math.pi * waist**2) * np.exp(-2 * radius**2 / waist**2)
    chi, state = chi_map(medium, intensity, initial=state)
    delta_n = 0.5 * np.asarray(chi - chi_dark).real
    print(f"P = {power} W: Delta n near the axis {delta_n[centre, centre]:.3e}, "
          f"relative residual {float(state.residual):.1e}")
```

```{code-cell} python
fig, ax = plt.subplots(figsize=(4.8, 3.8), layout="constrained")  # square map and its colorbar
image = ax.pcolormesh(x * 1e3, x * 1e3, -delta_n * 1e4, shading="nearest", cmap="viridis", vmin=0, rasterized=True)
ax.set(xlabel="$x$ (mm)", ylabel="$y$ (mm)", aspect="equal")
fig.colorbar(image, label=r"index change $-\Delta n$ ($10^{-4}$)")
plt.show()
```

`state.residual` is the residual $|b - AMy|/(\tau|m(S - S_0)p_\mathrm{th}|)$ of the linear solve,
relative to the deviation the drive builds in one dwell time $\tau$, the
largest over the velocity classes (the native libraries may form it from the last Krylov
basis instead of applying the operator once more; the CPU library adds a bound of its float32 basis's rounding, so it reports at least the true residual); `chi_map` raises `RuntimeError` if it exceeds ten times
`tolerance` (`SOLVE_TOLERANCE` = 10⁻⁵ by default, in {mod}`alkalichi.nonlocal_chi`; what a
tighter one costs and buys is in {doc}`performance`).
`initial=` must come from a slab on the same medium: a state of another shape raises
`ValueError`. It only starts the solve, and the medium fixes the physics: the state of a medium with
radiation trapping or the excitation transfer may start one without on the same window, which
returns its own χ and a state without the closure, and back, the closure then starting cold.
A trapped plane medium needs a finite cell radius; its window may be smaller than the cell, the
beam being dark outside it ({doc}`../explanation/radiation-trapping`, "In tier 2").

The extrapolation is a polynomial in the slab index, so it assumes evenly spaced slabs of
one march, as in a $z$ march with a fixed step. The state also holds each slab's intensity
summed over the window, weighted by $r$ on a radial grid so that it follows the beam's power
(`state.intensity_sums`). Each slab starts from one, two or three (at most two with two beams)
of the last solutions extrapolated one slab ahead, either plain or scaled by those sums (each
solution divided by its slab's sum and the start multiplied by the new slab's: at weak
pumping, where the deviation is linear in the intensity, that start is exact on a beam of
fixed shape). The choice is the one that would have come closest to the slab just solved,
judged on a sample of its entries (`state.start_rule`); the first slabs take the highest order
held, plain.
Whatever the start, the solve stops
with its residual under `tolerance`; the chi error that leaves depends on the start, 1.3–2.1 ×
10⁻⁵ of the contrast along NLSE's 200-slab marches with $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$ at the default tolerance, measured on 2026-12-03
({ref}`tier2-solver-tolerance`).
Uneven spacing, a change of step or a jump to an unrelated beam cost iterations, as the
extrapolated start may be further off than the last slab's solution. A state from a much
dimmer beam is scaled up to the new one only if its sums lie within `START_SCALE_RANGE` of
the new slab's; else the unscaled start is taken. Where the spacing
changes, restart the state of the first slab of the new spacing before passing it on (in
NLSE's march, $z = 0$ then the slab middles $s/2, 3s/2, \dots$, that is the $s/2$ slab's
state: `state.restart()`). It keeps that slab's solution and drops the history, the older
sums and the start's choice, so the next slab starts from that solution alone and extrapolates again as the new
sequence's slabs accrue.

The state holds the solutions of the last three slabs with one beam, of the last two with two
beams. Each is velocity classes × ground states × pixels of the cell on the box with
`method="native"`, `"cuda"` or `"metal"` (at 512² × 25 µm, 5 × 810 693 float64 per class:
0.18 GiB with the default mesh's 6 classes at −2.5 GHz, 0.57 GiB with 19 uniform classes, 0.92 GiB
with 19 classes and the 8 ground states of `use_reflection=False`; half as much in float32 with `"metal"` at a tolerance above 2·10⁻⁶; 4 × 267 289 per class, 0.05 GiB with 6 classes, where `"native"` or `"cuda"` solves the window alone, see below), and ×
pixels of the padded box with `method="jax"` (2160² there, about 5.8 times more). With
`method="native"` or `"cuda"` the extrapolated start is a new array, formed in one
pass of the library, and the new solution is written over it, never over your state: four
such arrays at the peak during a call (with `"metal"` each velocity class's start is summed
as the class is solved, with no start array, into the GPU's float32 buffer: three and the
new solution), beside the Krylov basis of one velocity class (with `"native"`,
`KRYLOV_DIMENSION` + 1 = 31 float32 vectors and 3 float64 ones of ground states × cell
pixels, 148 bytes per entry, kept with the medium between calls: about 0.56 GiB at
512² × 25 µm, 0.89 GiB with 8 ground states, 0.15 GiB on the window alone). With `method="jax"` the start and the new solution are
separate: about five, four with two beams.

`chi_map` solves in the compiled extension (`method="native"`) when it is built, about ten
times faster than the JAX solve on a plane window; on a radial grid 12 times at 2048 and
4096 nodes, 8 times at 8192 and 7 times at 16384
([radial-native](https://github.com/taladjidi/alkalichi/blob/c292381b6b0501ed5c5b0b261a1598d98f2c083f/benchmarks/profiles/2026-12-11-radial-native.md));
`method="jax"` is the fallback, and the only method with `axial_redistribution` or when the
extension is not built; both agree to the tolerance, and a state from one method starts the
other. Treat the state as opaque (cut its history with `state.restart()` as above): with
`method="native"` its `deviation` is a NumPy array packed on the cell's pixels (or nodes),
not a box. On a plane window inside the cell and away from its wall `"native"` and `"cuda"`
solve the populations on the window alone ({mod}`alkalichi.window`): off it the atoms see no light, so
their populations follow from those on the window, the flights that meet the wall included.
The `deviation` then holds the window's pixels only, solved to 0.6 of `tolerance` (0.5 with two beams).
They solve the whole cell where the estimated error of doing so (`WindowSlab.error`, which grows
towards the wall) is above 0.6 of `tolerance`, below a tolerance of 2·10⁻⁶, on slabs too small for
100 marched ones to repay the setup (`WINDOW_SIZES`, `TWO_BEAM_WINDOW_SIZES`, by the slab's size; at
a tolerance of 3·10⁻⁵ two of the measured cases take longer, 109 and 383 slabs), with two beams on
`"native"` above a tolerance of 10⁻⁵, with `trapping=`, and with the excitation transfer.
A run keeps one grid: its states do not start a slab on another window. On a radial grid the extension applies the convolution in the hierarchical
low-rank form of the JAX solve ({doc}`../explanation/nonlocal`): 1.29 million doubles
(10 MB) for a 2048-node grid, against 3.45 million for a dense matrix on the 1858 nodes
inside the cell. It runs that solve on `RADIAL_THREADS` threads, the nodes on rows of
`RADIAL_ROW`, both tuned on an M3 Max (same profile), and preconditions the nodes at
r < `RADIAL_BLOCK_RADIUS` (0.2 mm) with the exact inverse of their block: with an 80 µm beam
this halves the operator calls of a warm slab (−26 % wall at 2048 nodes, −43 % at 4096). With
a beam of a few mm the block adds about 15 % calls; set `RADIAL_BLOCK_RADIUS = 0` to turn it off.

On an NVIDIA GPU, `method="cuda"` runs the solve on the device: GMRES in float32, aiming
2·10⁻⁶ below `tolerance`. A velocity class whose float32 residual plus 2·10⁻⁶ meets `tolerance`
is accepted on the GPU, and that sum is its residual. As with `"metal"`, the GPU
interpolates the drive between differences $(S_k - S_0) p_{th}$ formed in float64, so a weak
beam does not cancel it in float32: 2·10⁻⁶ covers the float32 error of that residual 1.32 times
(largest r64 − r32 over 2280 one- and two-beam classes at 10 ground states, beam powers ×1 to ×10⁻⁵, 64² and 256²;
`benchmarks/profiles/2026-12-05-chi-maps.md` "Device margin at g = 10"):
measured, not a rigorous bound. Any other class has one residual $r$ formed in float64 on
the GPU and is corrected in float32, a correction being accepted by the same margin relative
to $|r|$ and to the correction's size, else judged by another float64 residual
(`RuntimeError` if it still misses `tolerance`). At a tolerance under 3 × 10⁻⁶ every class
goes that way, from its start and with no float32 drive solve. That float64 residual,
like `"native"`'s, `"jax"`'s and `solver="float64"`, still forms the drive from $S$ and $S_0$,
which cancels below about 10⁻⁵ of the table's first intensity node (relative error 2.7 × 10⁻⁵
at 10⁻⁶ of it, 3 × 10⁻² at 10⁻⁹): there the float32 table solve is the more accurate one, and
the margin above was measured down to 10⁻⁴ W only. A weak beam marches as
fast as a strong one: at 512² a slab takes 181 ms from 0.01 W to 10⁻⁴ W (185 ms at 5 W),
where a drive formed in float32 sent 14 to 18 of the 19 classes to the float64 check (485 to
1254 ms); at 256² 48 ms at every power (125 to 319 ms) (`bench_slab_march.py --power`).
`alkalichi.cuda.configure(certify=True)` accepts nothing on the GPU, so that
`state.residual` is a float64 residual; under `set_precision("float32")` the float32 residual
alone decides. Its slab times against `"native"` are in {ref}`slab-times`. Its $\chi$ is as close to
a float64 solve at 10⁻⁸ as with every class checked: at most 1.5 × 10⁻⁵ of the light-induced
change at 5 W, set by `tolerance`. Two beams
(`chi_maps(method="cuda")`) run the same scheme. It is never picked by default and
needs the CUDA library, built on request with the CUDA toolkit:

```bash
export ALKALICHI_CUDA=1 CUDACXX=/usr/local/cuda/bin/nvcc CUDAHOSTCXX=g++
uv sync
```

`CUDAHOSTCXX` must be a compiler that the toolkit's nvcc accepts: when the default `g++` is
newer than it supports, the build stops at "unsupported GNU version" and an older one has
to be named (`CUDAHOSTCXX=g++-15` for CUDA 13.3 beside GCC 16).
`CUDAARCHS` defaults to the GPU of the machine that builds. Keep these variables exported
for every later `uv run`, or run `uv run --no-sync`: `uv run` rebuilds the package when
`ALKALICHI_CUDA` changes, and without it the rebuild drops the CUDA library, so
`method="cuda"` raises `ValueError`.

That holds for a checkout. When another project installs alkalichi from git, uv keeps the
first build of a commit and reuses it whatever these variables say, even with
`--reinstall-package` (uv 0.11.31 and 0.14.0). If that build had no CUDA library, export the
variables and, after `uv sync`, run this in each environment (the cached build stays as it was):

```bash
uv sync --no-cache --reinstall-package alkalichi
```

With `method="cuda"`, `chi_map` and `chi_maps` take intensities on the device
(`__cuda_array_interface__`, float64, C-contiguous, e.g. CuPy arrays) and then return χ as complex128
`alkalichi.cuda.DeviceArray`s; if one of two beams is on the host, both are copied there. With
trapping or the excitation transfer, and on a radial grid, the intensities are copied down to the host and
χ up, once a slab.

The state of `method="cuda"` stays on the GPU: its `deviation` and `history` are
`alkalichi.cuda.DeviceArray`s, which `np.asarray` copies to the host (they cannot be
copied or pickled as they are). The extrapolated start is formed on the GPU and the
solution written over it, so the device holds your state's solutions (three, two with two beams), one more for
the start and the solution, the Krylov basis (`KRYLOV_DIMENSION` + 4 = 34 float32 vectors of
ground states × cell pixels, 0.51 GiB at 512² × 25 µm on the default table) and the slab. A
512² × 25 µm march took 3.0 GiB with 19 classes and 4.8 GiB with its 8 ground states
(`benchmarks/profiles/2026-12-08-box-slab.md`); 3.5 and 5.5 GiB with a float64 basis (`benchmarks/README.md`, "CUDA slab solve"). These GiB figures were measured with two earlier solutions held, as one beam holds; with two beams one less is held (0.57 and 0.92 GiB for one solution, derived from the shape, not re-measured). A solve that runs out of device memory raises `RuntimeError` naming the
remedies: start without the history (`state._replace(history=())`, 1.14 GiB less with 19 classes,
1.84 GiB with 8 ground states; half with two beams), keep the default reduced table, or use a smaller window. A state of
another method starts `"cuda"` and vice versa: host arrays are uploaded for the call.

On a Mac, `method="metal"` runs GMRES in float32 on the GPU, aiming 2·10⁻⁶ below
`tolerance`. A velocity class whose float32 residual (the one its GMRES ended on, with no
further GPU operator application) plus 2·10⁻⁶ meets `tolerance` is accepted on the GPU,
and that sum is its residual. The GPU interpolates the drive $m (S - S_0) p_{th}$ between
differences $(S_k - S_0) p_{th}$ formed in float64 at the intensity nodes, so a weak beam,
where $S \approx S_0$, does not cancel it in float32: 2·10⁻⁶ covers the float32 error of that
residual 1.22 times (largest r64 − r32 over 2280 one- and two-beam classes at 10 ground states,
`benchmarks/profiles/2026-12-05-chi-maps.md` "Device margin at g = 10"): measured, not a rigorous bound. Any other class has its
residual formed again in float64 on the CPU from the float32 solution widened to float64
(overlapped with the GPU's next class), and is refined if it misses `tolerance`.
`alkalichi.metal.configure(host_check=True)` checks every class that way, so that
`state.residual` is a float64 residual. At a tolerance of 2·10⁻⁶ or less the residual $r$ of a
class's start (of its first float32 solution on a cold solve) is formed in float64, the GPU
solves for the correction $|r|\,e$ in float32, to a tenth of `tolerance`, and the class is accepted
when the float32 residual of that solve plus 2·10⁻⁶ $\max(1, |e|)$, times $|r|$, meets
`tolerance`: one float64 operator application a class for a start close enough; otherwise the class
is checked and corrected again. The state is on the host as with `"native"`, in float32
(`alkalichi.metal.state_dtype`; a refined class is rounded to float32, then checked again, so
`state.residual` is that of the state returned); at a tolerance of 2·10⁻⁶ or less it is float64. A
state of either dtype, or of another method, starts any method. Its $\chi$ differs from
`"native"`'s by at most 1.8 × 10⁻⁵ of the light-induced change on the 4-slab marches of the
three beams at 5 W, 128² to 512² (GMRES stops a step later than native's), 6.4 × 10⁻⁷ with
`host_check`; at 0.01 W by 9.6 × 10⁻⁷ and 4.1 × 10⁻⁷. A weak beam marches as fast as a strong
one: 89 ms at 0.05 W and 0.01 W against 91 ms at 5 W at 512², where a drive formed in
float32 needed a margin that sent 6 to 15 of the 19 classes to the float64 check
(`bench_slab_march.py --power`, quadratic start until 2026-12-12, medians of 9 on an M3 Max,
`benchmarks/profiles/2026-12-03-metal-solve.md` "Drive", before the lanes of 9a293de). Its
slab times against `"native"`, one beam and two, are in {ref}`slab-times`.
`method=None` picks it from a box of 288² pixels (`METAL_MIN_BOX_PIXELS`, the smallest
measured, where it is already the faster) at a tolerance above 2·10⁻⁶ (`metal.DEVICE_MARGIN`,
where its state is float32); smaller boxes and tighter tolerances stay on `"native"`. A trapped
medium closes its rates on `"native"` whichever library solves the plane, and picks it from the same box. Two beams ({func}`~alkalichi.nonlocal_chi.chi_maps`) pick it
from a box of 80² pixels (`TWO_BEAM_METAL_MIN_BOX_PIXELS`), or 400² with trapping
(`TRAPPED_TWO_BEAM_METAL_MIN_BOX_PIXELS`). The Metal library is built by
default on Apple (`ALKALICHI_METAL=0 uv sync` leaves it out, and `method="metal"` then raises
`ValueError`).

The GPU holds the slab and, per class being solved (by default four at once at 128², three at 256²
and two from 512², one there on the first two slabs of a march; the fastest of each measured on the
M3 Max), its Krylov basis and start in float32 and one transform box: 163 MB at 128², 486 MB at 256²
and 1.30 GB at 512² (`alkalichi.metal.slab_stats` on the M3 Max), in memory it shares with the CPU;
at 1024² × 12.5 µm the same per-pixel count gives about 5 GB (a closed form, not measured). These
figures predate four more vectors per class with one beam, three with two (one is 47 MB at 768²,
two lanes, 2026-12-12). `alkalichi.metal.configure` sets process-wide options: `lanes` (1 to 4)
fixes the classes solved at once, each lane holding 40, 161
and 617 MB at 128², 256² and 512²; one lane is 1.9 and 1.3 times slower than the default at 128² and
256² (14.3 against 7.5 ms and 24.9 against 18.6 ms), `overlap=False` checks each class after its
solve, `check_threads` sizes the float64 check.

## Read the ground populations

`state.deviation` holds $\delta = F - p_\mathrm{th}$ per velocity class for the populations
the table keeps: one per $m \to -m$ pair, 5 of the 8 sublevels
({doc}`../explanation/nonlocal`).

1. Put it on the medium's box with {func}`~alkalichi.slab.box_deviation`, whatever
   the method, and take the window: a slab solved on its window alone holds nothing beyond it.
2. Map it to every sublevel with `pumping.orbit`; row $s$ is the sublevel
   `basis.ground[s]` of the table's basis.
3. Label each row with `basis.labels`: its `.f` and `.m`.

```{code-cell} python
from alkalichi.ballistic import crop
from alkalichi.slab import box_deviation
from alkalichi.table import production_basis

basis = production_basis()  # the default basis of build_pumping_table
grid = medium.grid
deviation = crop(box_deviation(medium, state.deviation), grid.window_shape(), grid.offset)
sublevels = np.einsum("sg,vg...->vs...", pumping.orbit, deviation)
for s, level in enumerate(basis.ground):
    label = basis.labels[level]
    print(f"F = {label.f}, m = {label.m:+d}: delta summed over classes and window "
          f"{sublevels[:, s].sum():+.3e}")
```

## Read chi out on a finer grid

The populations vary on the scale the atoms travel between collisions, much more smoothly than
the field: a vortex core or a fringe needs a fine pixel, while the populations do not. Pass
`chi_map` an intensity `f` times finer than the window, and it solves the populations on the
window and reads $\chi$ out on the fine grid, at the cost of a readout instead of a solve on the
fine grid.

There are two ways to ask for it, the same for `chi_map` and `chi_maps`, with the same result to
the bit:

- the keyword: build the medium on the fine axes `x_fine`, `y_fine` and call
  `chi_map(medium, intensity, undersampling=f)`. The medium on every `f`-th point is built on the
  first call and kept in `medium.slabs`;
- the shape: build the medium on every `f`-th point yourself,
  `plane_grid(x_fine[::f], y_fine[::f], R)`, and call `chi_map(medium, intensity)` with the fine
  intensity, shape `(f * len(x_fine[::f]), f * len(y_fine[::f]))`. No fine medium is built, and `f`
  may differ between the axes. Any other shape raises `ValueError`.

With both, the factors multiply. Both work with `trapping=` too ({ref}`trapped-fine`). The example takes the
second way.

```{code-cell} python
factor = 2
x_fine = (np.arange(factor * n_pixels) - (factor * n_pixels - 1) / 2) * (width / (factor * n_pixels))
coarse = nonlocal_medium(plane_grid(x_fine[::factor], x_fine[::factor], transport.cell_radius),
                         pumping, transport)
radius_fine = np.hypot(x_fine[:, None], x_fine[None, :])
intensity_fine = 2 * power / (math.pi * waist**2) * np.exp(-2 * radius_fine**2 / waist**2)
chi_fine, coarse_state = chi_map(coarse, intensity_fine)
print(chi_fine.shape, coarse_state.deviation.shape)
```

Fine pixel `(u, w)` lies at window coordinates `(u / f_x, w / f_y)`: fine pixel `f i` is window
pixel `i`, and the last `f - 1` fine pixels of each axis lie past the window's last pixel, read
from the box beyond it. The populations are solved from the intensity at every `f`-th fine pixel
(point sampling) and interpolated to each fine pixel by a 6-point Lagrange stencil along `x`,
then `y`, through the stencil pixels inside the cell only (quintic, down to constant next to the
wall); $\chi$ is then read out at the fine intensity. Fine pixels outside the cell take the
thermal populations at their own intensity, as on the same grid, so their $\chi$ is $\chi(0)$
only where they are dark; `fine_mask(medium, (f_x, f_y))` gives the fine pixels inside the
cell, a boolean array of the fine window's shape. The state is the
window's, and starts the next call (fine or not) as `initial=`. `method="native"` does the
interpolation and the readout in one pass that never stores the fine populations;
`method="metal"` solves the window on the GPU and reads $\chi$ out there too, in float32, as
the change from the thermal populations' $\chi$ at the pixel's table node (within 3.8 × 10⁻⁷ of
max |χ − χ(0)| of `"native"`'s readout; its times are in {ref}`slab-times`);
`method="cuda"` solves the window on the GPU and does the same pass there, in bands of fine rows
(`native/cuda/fine.cu`), in float32 as `"metal"` (2.5 × 10⁻⁷ to 2.7 × 10⁻⁷ of max |χ − χ(0)|
of `"native"`'s readout at 1024² and 2048²; in float64 as `"native"` through
`alkalichi.cuda.slab_fine_chi(..., solver="float64")`): a host intensity gives a host $\chi$,
and an intensity on the device (`__cuda_array_interface__`, float64, C-contiguous, such as a
`alkalichi.cuda.DeviceArray`) gives a complex128 `DeviceArray`, sampled to the window on the
device; the state is the window's, on the GPU, as for a same-shape call. `method="jax"` is the
plain reference; a radial grid raises `ValueError`.

A state holds neither the factor nor the fine shape: pass the next call the same
`undersampling`. With the shape, nothing records the factor either; keep these yourself:

- the medium on `x_fine[::f]`, `y_fine[::f]`, starting at the first fine point. A medium on
  `x_fine[1::f]` has the same shape and is accepted silently, but every $\chi$ is then one fine
  pixel off; `chi_map` cannot detect it without the axes.
- `len(x_fine) % f == 0` (and for `y`): any other fine shape raises `ValueError`.
- one medium per state: a state from a same-shape call starts a fine call on the same medium and
  back, but a medium built with another `f` has another window, and its state raises
  `ValueError` ("fits neither").

Error against `chi_map` on the fine grid (max over the lit pixels of |χ − χ_fine| /
max |χ_fine − χ(0)|; 150 °C, −2.5 GHz, 512² × 25 µm fine window, commit 0ec07e7, `benchmarks/profiles/2026-12-03-coarse-readout.md`):

| field | f = 2 | f = 4 | f = 8 |
|---|---|---|---|
| Gaussian, 5 W, waist 2.23 mm | 1.8e-5 | 1.8e-5 | 1.8e-5 |
| the same beam two waists from the wall (every pixel) | 5.0e-5 | 3.1e-4 | 8.7e-4 |
| vortex pair 200 µm apart, cores 50 µm, at 4 cm | 8.8e-3 | 1.8e-2 | 3.4e-2 |
| the same pair at 12 cm | 3.0e-4 | 3.8e-3 | 6.1e-2 |

On vortex planes, f = 2 is fine (below 1 % at the rim of the cores, and the 20 cm march of the
pair ends at +50.42° and 438.6 µm against +51.04° and 438.5 µm on the fine grid). f = 4 is
within a few per cent at the cores, and f = 8 is for smooth beams only. The error sits at the
rim of the cores, where the window samples them: a finer interpolant does not lower it.

At 1024² × 12.5 µm on 12 threads of an M3 Max (commit f143dff with this mode), a warm call takes
1.15 s, 0.32 s and 0.086 s at f = 2, 4 and 8, against 4.4 s on the fine grid, and its peak memory is
4.0, 1.3 and 0.68 GB, against 8.7 GB (`benchmarks/profiles/2026-12-03-coarse-readout.md`). With
`method="cuda"` the
readout adds 70 MiB of device memory to the solve's (and the χ it returns on the device), so
the solve sets the limit: at 2048² with f = 2 the cold call fits
in the 8 GB, and the warm one does not (`benchmarks/profiles/2026-12-03-coarse-readout.md`,
section "CUDA readout").

Do not use the mode:

- when the beam is still lit at the window edge: the last `f - 1` fine pixels of each axis lie
  past the window's last pixel, where the solve sees the dark outside the window, and the error
  grows there (5.1e-3 at f = 2 on a 64² × 100 µm window cutting a Gaussian, against 5.1e-6 for
  128² × 100 µm, which holds the beam). Without a wall (infinite cell radius) the window is
  periodic, as the transport is, and those pixels and the first interval interpolate across the
  edge to the opposite side;
- with `f = 8` on a field with vortex cores or fringes a few coarse pixels wide: keep it for
  smooth beams;
- for a radial grid.

### Two beams: `chi_maps(..., undersampling=f)`

`chi_maps` takes the keyword or finer maps as `chi_map` does. It solves the coarse medium from
`fluid[::f, ::f]` and `defect[::f, ::f]` (point sampling; `restriction="averaged"` below takes their averages),
and reads both lines out on the fine grid in one pass, with the stencil, the wall handling and
the fine pixels past the window's last pixel of `chi_map` above. Each row of the readout is
bilinear in $(I_f, I_d)$ at the fine pixel's intensities, as in the solve.

```python
f = 2  # a whole number that divides both window sizes
medium = two_beam_medium(plane_grid(x_fine, y_fine, CELL_RADIUS), table, transport)
chi, state = chi_maps(medium, fluid_fine, defect_fine, undersampling=f)
chi, state = chi_maps(medium, fluid_next, defect_next, initial=state, undersampling=f)
```

`chi["D2"]` and `chi["D1"]` have the fine shape; the state is the coarse medium's, and starts
the next call with the same `f` (a state of another `f`, or of `undersampling=1`, raises
`ValueError`). `undersampling=1`, the default, is the solve on the window. An `f` that is not a
whole number of at least 1, or that does not divide both window sizes, raises `ValueError`, as
does `f > 1` on a radial grid. `method="native"` reads out in float64 without storing the fine
populations; `"metal"` and `"cuda"` read out in float32 as for one beam (within 4.2 × 10⁻⁷ of
max |χ − χ(0)| of `"native"`'s readout, both lines); `"jax"` is the plain reference. The fine
medium is never solved: at 2048² it holds 80 MiB of arrays and takes 0.05 s to build.

Error against the solve on the fine grid (max |χ − χ_fine| / max |χ_fine − χ(0)|, D2 / D1;
the fit's table, 145 × 241 nodes and 17 classes, 512² × 20 µm, a 4.66 W fluid of waist
1.64 mm and a 0.1 W defect 0.98 mm off its centre, one cold slab, fine solve at tolerance
10⁻⁷):

| defect waist | f = 2 | f = 4 |
|---|---|---|
| 157 µm | 8.7e-5 / 1.6e-4 (3.9 coarse pixels a waist) | 1.9e-3 / 2.6e-3 (2.0) |
| 40 µm | 3.7e-2 / 5.3e-2 (1.0) | 1.0e-1 / 1.3e-1 (0.5) |

so, in coarse pixels a beam waist:

| coarse pixels a waist | error of the contrast |
|---|---|
| 4 | 0.01-0.02 % |
| 2 | 0.2-0.3 % |
| 1 | 1-6 % (depends on where the beam sits on the coarse grid) |
| 0.5 | 10-22 % |

Keep the coarse pixel at or below half the narrowest waist for an error under 0.5 %. The
error comes from the coarse solve, not only from the beam's sampling: on a 64² × 50 µm window
with a 0.8 mm defect on a 0.8 mm fluid (tests/test_two_beam_undersampling.py) four coarse
pixels a waist still give 1.5e-3 / 2.0e-3, so check a new regime against the fine solve once.
The rule holds in a propagation, and below it a narrow beam drifts. On a 200 mm cell of
0.5 mm slabs (2048² × 5 µm, both beams on a grid node, NLSE 0de89f27 with `method="metal"`)
the defect self-focuses to a 23 µm filament. At f = 2, two coarse pixels a filament waist,
its exit matches a full solve at 1536²: same centroid, FWHM 22.6 µm, peak within 1 %. At
f = 4, one coarse pixel a waist, the centroid leaves the node by 15 µm on each axis, the
FWHM is 21.1 µm and the peak 13 % higher. A node is an unstable place for a beam that
narrow: with a 20 µm defect a quarter coarse pixel off the node, the centre of one slab's
Re χ bump on D1 sits 1.4 µm beyond the beam at f = 4, against 0.3 µm at f = 1.

`restriction="averaged"`, of `chi_maps` and `chi_map`, solves the coarse medium on the mean of each
intensity about the coarse pixel (the fine pixels within f / 2 of it along each axis, those at f / 2 at half
weight, periodic in the window) instead of its value there; the readout keeps the fine
intensities. It is for a beam about one coarse pixel wide in a propagation: on the cell above
at f = 4 the filament stays within 1.2 µm of its node, with a FWHM of 21.9 µm and a peak 8 %
above the full solve's (one run, the average taken in Python, 2026-12-12). On one slab it
does not lower the error: for the 157 µm defect of the table above an averaged solve read out
with a Catmull-Rom interpolation gives 1.6e-3 / 1.7e-3 at f = 2 where the sampled one gives
3.8e-4 / 4.7e-4, so `"sampled"` stays the default.

(trapped-fine)=
### With radiation trapping

A medium built with `trapping=` takes finer intensities as a bare one does, with one beam or two, in the
same two ways and with every `method=`. Its rates are closed for each beam's mean over the circles about the
axis, taken on the solved pixels (`restriction`): with `"sampled"` a structure they do not resolve aliases into the rates, with `"averaged"` it counts by its mean; the window is solved at them; each fine
pixel then reads $\chi$ at its own intensity and at the rates $R_F(r)$ of its own distance from the axis
({doc}`../explanation/radiation-trapping`, "In tier 2").

```python
medium = two_beam_medium(plane_grid(x_fine, y_fine, CELL_RADIUS), trapped.table, transport,
                         trapping=trapped)  # trapped = build_two_beam_trapped_table(...)
chi, state = chi_maps(medium, fluid_fine, defect_fine, undersampling=4)
```

Error against `undersampling=1` on the same fine window (max |χ − χ_fine| / max |χ_fine − χ(0)|), which
closes the rates the same way: it is the undersampling's alone, not that of the closure
({doc}`../reference/tier2-accuracy`). 1024² × 25 µm over the whole cell, 150 °C, default tables,
tolerance 10⁻⁵, `"cuda"` on an RTX 3050, 2026-12-29; one beam of 5 W, waist 2.23 mm, at −2.5 GHz; two
beams, that one at −3.6423 GHz with a defect of 0.14 W at +2.5036 GHz:

| field | f = 2, bare | f = 2, trapped | f = 4, bare | f = 4, trapped |
|---|---|---|---|---|
| one beam | 1.3e-5 | 3.7e-5 | 2.9e-5 | 1.0e-4 |
| the same with three holes of 1/e radius 0.2 mm | 4.3e-5 | 3.9e-5 | 1.1e-3 | 1.1e-4 |
| the same under eight random waves of 0.2 mm period | 1.0e-3 | 4.8e-5 | 1.4e-2 | 4.4e-4 |
| two beams, defect waist 0.3 mm (D2 / D1) | 3.6e-5 / 3.9e-5 | 2.8e-5 / 6.0e-4 | 1.8e-4 / 4.1e-4 | 7.6e-5 / 6.7e-4 |
| the same, the defect 1.5 mm off the axis | 5.9e-5 / 1.1e-4 | 3.0e-5 / 1.3e-4 | 2.8e-4 / 3.5e-4 | 7.9e-5 / 3.3e-4 |
| two beams, defect a lattice of 0.8 mm period | 3.9e-5 / 4.5e-5 | 2.9e-5 / 1.2e-4 | 1.2e-4 / 1.4e-4 | 7.8e-5 / 3.2e-4 |

The 6 × 10⁻⁴ on D1 sits on the first photon node, 0.04 mm from the axis, where $R_F(r)$, linear between the
nodes, has a kink that the interpolated populations round off.

## Pass the result to the propagation

`chi` has the shape of the intensity map. Use it in the medium substep of your
propagation exactly as the tier-1 $\chi(|A|^2)$ of {doc}`use-table`, with `chi_dark.real`
in place of `table.chi_zero.real`. Tier 2 always computes in float64, whatever
{func}`alkalichi.set_precision` is set to.
