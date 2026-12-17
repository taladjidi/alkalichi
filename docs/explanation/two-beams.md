---
file_format: mystnb
kernelspec:
  name: python3
---

# Two beams

```{code-cell} python
:tags: [remove-cell]
import figstyle
import matplotlib.pyplot as plt
import numpy as np

%config InlineBackend.figure_formats = ["svg"]
figstyle.apply()
```

A weak wide beam on the D2 line (the fluid) and a strong narrow beam on the D1 line (the
defect) can share one cell: the defect carves a hole in the fluid's index and the fluid
reshapes the defect's. This page explains how alkalichi models that situation and why its
slaving of the fast variables was changed for it. It builds on {doc}`nonlocal`, which
introduces tier 2: the ground state is transported by atomic motion and spin exchange, and
everything faster is a local function of it.

## Two beams, one ground state

The beams do not interact in the light. Each drives its own line
({func}`~alkalichi.pumping.two_beam_pumping`; the light shift a beam would add through the
other line is 5.6e-4 of its own, see {doc}`../reference/approximations`). They are coupled
through the ground state: the fluid pumps atoms between the hyperfine levels, which changes
how many are available to the defect, and the other way round. The defect is strong enough
to empty F = 2 for the atoms that cross it, which takes them out of the fluid's
resonance. That is why its effect on the fluid's index is several times the fluid's own
(table below).

## Polarisations and the slow block

The beams co-propagate with crossed linear polarisations. About the quantisation axis the
defect is $\pi$ and the fluid is polarised along $x$, so the fluid also creates
$\Delta m = \pm 2$ ground coherences. The slow block therefore holds the 8 populations and
the 5 same-$F$ coherences of the half-turn sector, 18 real coordinates
({func}`~alkalichi.pumping.ground_block_indices`). The reflection $m \to -m$ leaves the
transport of a symmetric state in 10 combinations of them, so the table keeps 10
(`TwoBeamTable.orbit` maps them back to the 18). Coherences are transported like
populations, which is exact at $B = 0$: each beam alone gives the one-beam map to 1.5e-14.
Everything else (excited populations, optical and Zeeman-split coherences between levels
of different $F$) is a fast variable $f$.

## Two readouts, one transport

The generator and the two readout rows (one per line) are tabulated on a grid in
$(I_f, I_d)$ and interpolated bilinearly in the logarithms of the intensities
({func}`~alkalichi.pumping.build_two_beam_table`). One slab solve transports the ground
block once and gives both maps ({func}`~alkalichi.nonlocal_chi.chi_maps`). With `"jax"`
the solve holds $S$ and its preconditioner for every pixel and class,
$n_v \times 10^2 \times 8$ B each per pixel: 0.89 GB each on a 256 × 256 window with
17 classes, 28 MB on a 2048-node radial grid. `"native"`, the default on a plane window and on a radial grid, keeps
the tables at the $(I_f, I_d)$ nodes and interpolates the four nodes around each pixel as it
applies them, as the one-beam slab does with two. `"metal"` does the same on the Mac GPU in
float32, the default there from a box of 80² pixels, and `"cuda"` on an NVIDIA GPU when asked
for ({doc}`../how-to/nonlocal-slab`). The calls are in {doc}`../how-to/two-beams`.

## Slaving and its limit

Tier 2 writes the Liouvillian of a Doppler class with the slow ground block $s$ first and
the fast variables $f$ second,

$$
\frac{\mathrm{d}}{\mathrm{d}t}\begin{pmatrix} s \\ f \end{pmatrix} =
\begin{pmatrix} A & B \\ C & D \end{pmatrix}\begin{pmatrix} s \\ f \end{pmatrix},
$$

and assumes $f$ follows $s$ at once: $f = Y_0 s$, $Y_0 = -D^{-1}C$, so that $s$ obeys
$\dot s = S_0 s$ with the Schur complement $S_0 = A + B Y_0$. This holds when the
intensity changes slowly against the decay of $f$, a few excited lifetimes $1/\Gamma$. An
atom of the fluid sees a field that varies over millimetres. An atom crossing the defect
does not: the 80 µm waist is crossed at $v_\perp = u$ (the thermal speed, 284 m/s at
150 °C) in $w/v_\perp \approx 280$ ns, about $10/\Gamma$, and at the peak the defect
($\Omega/2\pi$ = 3.15 GHz) puts 12 % of the atoms in the excited state.

The error is not a lag first. $S_0$ conserves the sum of $s$ (the trace row of the
Schur complement is $t_s S_0 = 0$), so inside the beam the slaved model counts the excited
fraction $\rho_{ee}$ as ground atoms, and it applies the pumping rate per ground atom to all
of them. A three-level closed form shows the size: a ground state $g_1$ driven to an
excited state that decays to $g_1$ with probability $1 - b$ and to a dark ground state $g_2$
with probability $b \ll 1$. The exact slow rate out of $g_1$ is
$b\,\Gamma\rho_{ee}$ (an atom is lost to $g_2$ only from the excited state), while
$S_0$ gives $b\,\Gamma\rho_{ee}/(1 - \rho_{ee})$: the rate per atom that is in the
ground state, not per atom. At $\rho_{ee} = 0.12$ this is 14 % too fast, and 50 % at
$\rho_{ee} = 1/3$. In the crossing of the defect this over-pumps the atoms into F = 1.

## The correction

Transport instead $\sigma = s - B D^{-1} f$. The term $-B D^{-1} f$ is the part of the
fast variables that will relax into the ground block, so $\sigma$ counts each ground
state plus what is about to decay into it: the ground population once the fast part has
relaxed. Exactly, $\dot\sigma = S_0 s - \tfrac{\mathrm{d}}{\mathrm{d}t}(B D^{-1})\,f$.
Closing with $f = Y_0 s$ gives $\sigma = K s$ with $K = 1 + B D^{-2} C$ and

$$
\dot\sigma = S_0 K^{-1}\sigma ,
$$

with the readout and trace rows multiplied by $K^{-1}$
({func}`~alkalichi.pumping.build_two_beam_table`; the same elimination serves the
one-beam table). The error left is the closure error $B D^{-1}(f - Y_0 s)$, second order in
the product of $1/\Gamma$ and the rate of change of the field, and the time derivative of
$B D^{-1}$ acting on $f$, which carries no population.

Because $\sigma$ is the ground block once the fast part has decayed back onto it, it does
not jump when the atom enters or leaves the beam, which $s$ does (it drops by the excited
fraction on entering). Several properties are exact:

- the trace row of $\sigma$ is the vector of ones on the populations, so $\sum\sigma$ is
  the number of atoms, and $t_s S_0 K^{-1} = 0$: pumping conserves atoms;
- these two hold at $\Gamma_\mathrm{loc} = 0$, which is the case of the slab tables; with a
  local rate the trace deviates by up to 4e-4 at the default transit rate;
- the steady states are unchanged ($s^* = K^{-1}\sigma^*$ has the same $\chi$), so the
  uniform-beam limit and the agreement with tier 1 are unchanged;
- $K = 1$ in the dark, so the dark node is bit-identical.

In the three-level example it gives $b\,\Gamma\rho_{ee}$ to $O(b)$.

## Accuracy

One atom with $v_z = 0$ crosses the defect through its axis at speed $v_\perp$ in the
fluid; the model and the full 512-coordinate Liouvillian are propagated through the
crossing and the pumped population of F = 1 is compared
([`two_beam_slaving.py`](https://github.com/taladjidi/alkalichi/blob/aa8a9945723a6bf0bf93df09a220fbe98c0cf956/docs/research/checks/two_beam_slaving.py)). The ratio is the F = 1 population change of the model to that of the
full Liouvillian:

| $v_\perp / u$ | plain slaving | $\sigma$ transport |
|---|---|---|
| 1 | 1.128 | 0.9985 |
| 1/4 | 1.058 | 0.9990 |
| 1/16 | 1.021 | 0.9994 |

```{code-cell} python
:tags: [remove-cell]
import math

import jax.numpy as jnp
import scipy.linalg

from alkalichi.basis import build_basis
from alkalichi.liouvillian import build_superoperators
from alkalichi.pumping import (
    TWO_BEAM_LINES,
    TWO_BEAM_POLARISATION,
    TWO_BEAM_REFERENCES,
    ground_block_indices,
    two_beam_pumping,
)
from alkalichi.rates import most_probable_speed
from alkalichi.steady import Drive, assemble_drives
from alkalichi.susceptibility import collision_rates, core_detuning, rabi_frequency

TEMPERATURE = 423.15  # K, 150 C
DETUNINGS = (-8e9, 2e9)  # Hz, fluid from D2 F = 2 -> F' = 3, defect from D1 F = 2 -> F' = 2
DEFECT_POWER, DEFECT_WAIST = 0.09, 80e-6  # W, m
FLUID_INTENSITY = 6e5  # W/m^2, peak of 5 W at w = 2.3 mm
HALF_SPAN = 3.5  # the crossing runs from -HALF_SPAN w to +HALF_SPAN w
STEP = 2e-9  # s, resolves the 26 ns lifetime
THERMAL_F1 = 3 / 8  # thermal F = 1 population of 87Rb (3 of 8 ground Zeeman states)
NS = 1e9  # ns per s

basis = build_basis("Rb87", ("D1", "D2"), "zeeman")
sup = build_superoperators(basis, polarisation=TWO_BEAM_POLARISATION)
slow, fast, coordinates = ground_block_indices(basis, sup)
rates = {line: collision_rates(basis, line, TEMPERATURE, 1.0) for line in TWO_BEAM_LINES}
detuning = [float(core_detuning(basis, hz, TWO_BEAM_REFERENCES[line]))
            for line, hz in zip(TWO_BEAM_LINES, DETUNINGS, strict=True)]
broadening = [float(rates[line].self_broadening) for line in TWO_BEAM_LINES]
spin_exchange = float(rates[TWO_BEAM_LINES[0]].ground_relaxation)
speed = float(most_probable_speed(TEMPERATURE, basis.mass))
peak = 2 * DEFECT_POWER / (math.pi * DEFECT_WAIST**2)  # W/m^2
f1_slow = [k for k, (i, _, part) in enumerate(coordinates) if part == "population" and basis.labels[i].f == 1]


def plain_and_k(liouvillian):
    """Plain slaved generator A + B Y0 and K = 1 + B D^-2 C of the slow block of L."""
    a = liouvillian[np.ix_(slow, slow)]
    b = liouvillian[np.ix_(slow, fast)]
    c = liouvillian[np.ix_(fast, slow)]
    d = liouvillian[np.ix_(fast, fast)]
    y0 = -np.linalg.solve(d, c)
    return a + b @ y0, np.eye(len(slow)) - b @ np.linalg.solve(d, y0)


def step_models(defect_intensity):
    """Full Liouvillian, plain slaved generator, K and sigma generator at one defect intensity."""
    rabi = [float(rabi_frequency(i, basis.reduced_dipole[line]))
            for i, line in zip((FLUID_INTENSITY, defect_intensity), TWO_BEAM_LINES, strict=True)]
    drives = tuple(Drive(line, detuning[k], rabi[k], broadening[k], 0.0) for k, line in enumerate(TWO_BEAM_LINES))
    liouvillian = np.asarray(assemble_drives(sup, drives, 0.0, spin_exchange))
    plain, k = plain_and_k(liouvillian)
    transport = two_beam_pumping(jnp.array(rabi), jnp.array(detuning), sup=sup,
                                self_broadening=jnp.array(broadening), trapping=jnp.zeros(2),
                                transit=0.0, ground_relaxation=spin_exchange, slow=slow, fast=fast)
    return liouvillian, plain, k, np.asarray(transport.generator)


crossing = DEFECT_WAIST / speed  # v_perp = u
times = np.linspace(-HALF_SPAN * crossing, HALF_SPAN * crossing, int(2 * HALF_SPAN * crossing / STEP) + 1)
dt = times[1] - times[0]
full = np.asarray(sup.thermal).copy()
plain = full[slow].copy()
sigma = plain.copy()
history = [[full[slow][f1_slow].sum(), plain[f1_slow].sum(), plain[f1_slow].sum()]]
for t in times[:-1]:
    liouvillian, generator_plain, k, generator_sigma = step_models(peak * math.exp(-2 * ((t + dt / 2) * speed) ** 2 / DEFECT_WAIST ** 2))
    full = scipy.linalg.expm(liouvillian * dt) @ full
    plain = scipy.linalg.expm(generator_plain * dt) @ plain
    sigma = scipy.linalg.expm(generator_sigma * dt) @ sigma
    history.append([full[slow][f1_slow].sum(), plain[f1_slow].sum(), np.linalg.solve(k, sigma)[f1_slow].sum()])
history = np.array(history)
```

The population of F = 1 through the crossing at $v_\perp = u$ shows where the plain slaving overshoots.

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-two-beams-slaving
    caption: |
      F = 1 population of one $v_z = 0$ atom crossing the defect axis at $v_\perp = u$ in the
      fluid: the full 512-coordinate Liouvillian, plain slaving and $\sigma$ transport. The grey
      line is the thermal population, 3/8; the shaded window is where the defect intensity is above
      $1/e^2$ of its peak.
---
REFERENCE_LW, REFERENCE_ALPHA = 4.0, 0.35  # pt; the full Liouvillian is a wide pale band under the two models
fig, ax = plt.subplots(layout="constrained")
ax.plot(NS * (times - times[0]), history[:, 0], color=figstyle.ATOM_COLOUR, lw=REFERENCE_LW, alpha=REFERENCE_ALPHA,
        label="full Liouvillian")
ax.plot(NS * (times - times[0]), history[:, 1], color=figstyle.ATOM_COLOUR, ls="--", label="plain slaving")
ax.plot(NS * (times - times[0]), history[:, 2], color=figstyle.ATOM_COLOUR, ls=":", label=r"$\sigma$ transport")
ax.axhline(THERMAL_F1, color=figstyle.GUIDE_COLOUR, lw=0.8, label="thermal, 3/8")
ax.axvspan(NS * (HALF_SPAN - 1) * crossing, NS * (HALF_SPAN + 1) * crossing, color=figstyle.GUIDE_COLOUR, alpha=0.15, lw=0)
ax.set(xlabel="time $t$ (ns)", ylabel="F = 1 population")
ax.legend(loc="upper left")
plt.show()

pumped = (history[-1, 1:] - THERMAL_F1) / (history[-1, 0] - THERMAL_F1)
print(f"v_perp = u, pumped ratio to the full Liouvillian: plain slaving {pumped[0]:.3f}, sigma transport {pumped[1]:.4f} (table: 1.128, 0.9985)")
```

What remains is smaller and has three sources.

- The readout of D1 lags for fast atoms. Within the crossing the excited share trails the
  field by $1/\Gamma$ (about 10 % of the crossing at $u$), so the instantaneous D1
  susceptibility of an atom is wrong by 4 to 6 % of its swing at $u$. The error is odd in
  $v_\perp$ (the lag is opposite on the two sides of the beam), so it largely cancels in
  the slab's average over $v_\perp$. Removing it takes a velocity-odd term that the
  collision closure cannot carry.
- The Zeeman coherences are damped about 30 % too fast at the peak of the crossing, a
  second-order effect.
- Collisions that change the velocity redistribute $\sigma$ rather than $s$, which includes
  the excited share. The error is of order $\gamma_c n / \Gamma$, where $n$ is the excited
  fraction: negligible, but not zero.

## Effect on the one-beam tables

The correction is in the elimination shared by both tables. At the working point of
{doc}`nonlocal` (5 W, $w$ = 2.23 mm, −2.5 GHz from F = 2 → F′ = 3, 150 °C,
$\sigma_\mathrm{vc}$ = 2.5e-17 m², the default then, radial grid of 2048 nodes to 25 mm, tolerance 1e-10) the axis
$\Delta n$ goes from −4.702086e-4 to −4.707466e-4, and the largest change of $\chi$ is
1.14e-3 of max$\lvert\chi - \chi_0\rvert$, on axis (box GPU, 2026-12-04). The two-beam
table costs more to build, 103 s against 72 s on the GPU (one more linear solve of the 18
slow coordinates per node).

```{code-cell} python
:tags: [remove-cell]
import math

import numpy as np

from alkalichi.ballistic import radial_grid
from alkalichi.basis import build_basis
from alkalichi.constants import SPIN_EXCHANGE_CROSS_SECTION, VELOCITY_CHANGING_CROSS_SECTION
from alkalichi.nonlocal_chi import chi_maps, default_transport, two_beam_medium
from alkalichi.pumping import build_two_beam_table

TEMPERATURE = 423.15  # K, 150 C
FLUID_DETUNING = -8e9  # Hz from D2 F = 2 -> F' = 3
DEFECT_DETUNING = 2e9  # Hz from D1 F = 2 -> F' = 2
FLUID = (5.0, 2.3e-3)  # W, m (power, 1/e^2 radius)
DEFECT = (0.09, 80e-6)  # W, m
POINTS_PER_DECADE = 4  # table nodes per decade; the page value, the reference script uses 8
RADIAL_NODES = 2048  # radial grid nodes to RADIAL_EXTENT; the page value, the reference script uses 2048
RADIAL_EXTENT = 25e-3  # m
FIT_RANGE = (0.5e-3, 2e-3)  # m, decay-length fit window
SIGMAS = (VELOCITY_CHANGING_CROSS_SECTION, SPIN_EXCHANGE_CROSS_SECTION)  # m^2
UM, MM = 1e6, 1e3  # um per m, mm per m


def gauss(r, power, waist):
    """Gaussian intensity of a beam of given power and 1/e^2 radius, W/m^2."""
    return 2 * power / (math.pi * waist**2) * np.exp(-2 * r**2 / waist**2)


def decay_length(r, a, weight=0.0):
    """Decay length of r^weight |a| over FIT_RANGE from a log-linear fit, m."""
    m = (r >= FIT_RANGE[0]) & (r <= FIT_RANGE[1])
    return -1 / np.polyfit(r[m], np.log(r[m] ** weight * np.abs(a[m])), 1)[0]


def solve(medium, f1, n, fluid, defect):
    """chi maps and the F = 1 population deviation for the fluid, the defect and both."""
    out = {}
    for name, a, b in (("fluid", fluid, 0 * defect), ("defect", 0 * fluid, defect), ("both", fluid, defect)):
        chi, state = chi_maps(medium, a, b, method="jax")  # "jax" keeps state.deviation on the grid's nodes; "native" packs the cell's
        dev = np.asarray(state.deviation)[..., :n]
        out[name] = ({k: np.asarray(v) for k, v in chi.items()}, np.einsum("s,vs...->...", f1, dev))
    return out


table = build_two_beam_table(TEMPERATURE, FLUID_DETUNING, DEFECT_DETUNING, points_per_decade=POINTS_PER_DECADE)
grid = radial_grid(RADIAL_NODES, RADIAL_EXTENT)
n = grid.window_shape()[0]
r = np.asarray(grid.radius())[:n]
fluid, defect = gauss(r, *FLUID), gauss(r, *DEFECT)
labels = build_basis("Rb87", ("D1", "D2"), "zeeman").labels
f1 = table.orbit[[k for k, (i, _, part) in enumerate(table.coordinates) if part == "population" and labels[i].f == 1]].sum(axis=0)  # F = 1 weight per kept coordinate
solutions, dark = {}, {}
for sigma in SIGMAS:
    medium = two_beam_medium(grid, table, default_transport(table, velocity_changing_cross_section=sigma))
    solutions[sigma], dark[sigma] = solve(medium, f1, n, fluid, defect), medium.chi_zero
```

## Reference case

At 150 °C, a 5 W fluid ($w$ = 2.3 mm, −8 GHz from F = 2 → F′ = 3) and a 90 mW defect
($w$ = 80 µm, +2 GHz from D1 F = 2 → F′ = 2) give the following on axis (radial grid of
2048 nodes to 25 mm, 8 nodes per decade, 17 Doppler classes, box GPU, 2026-12-16,
[`two_beam_reference.py`](https://github.com/taladjidi/alkalichi/blob/c292381b6b0501ed5c5b0b261a1598d98f2c083f/docs/research/checks/two_beam_reference.py); the first row is the default, the second takes
`default_transport(table, velocity_changing_cross_section=SPIN_EXCHANGE_CROSS_SECTION)`).
$\Delta n$ is the real part of $\Delta\chi/2$; the defect's effect on the fluid is the
$\Delta n$ of both beams minus the fluid alone, and the fluid's effect on the defect likewise:

| $\sigma_\mathrm{vc}$ (m²) | D2 $\Delta n$, fluid alone | D2 $\Delta n$ added by the defect | D1 $\Delta n$, defect alone | D1 $\Delta n$ added by the fluid |
|---|---|---|---|---|
| 1.0e-18 (default) | −1.300e-5 | −7.478e-5 | 3.181e-4 | 2.02e-5 |
| 2.05e-18 ($\sigma_\mathrm{SE}$) | −1.349e-5 | −7.458e-5 | 3.187e-4 | 2.11e-5 |

The on-axis values are the first point of the profiles below.

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-two-beams-index
    caption: |
      Index change along a radius, default $\sigma_\mathrm{vc}$. Left, D2 ($-\Delta n$): the fluid
      alone and the change the defect adds. Right, D1 ($\Delta n$): the defect alone and the change
      the fluid adds; its rise off axis is the fluid's own pumping of D1. The page runs 4 table nodes
      per decade and a radial grid of 2048 nodes to 25 mm; its on-axis values differ from the table
      above by at most 0.9 %.
---
SIGMA_DEFAULT, SIGMA_SE = SIGMAS
SCALE = 1e-5  # index unit of the axes
WINDOW_A = 600e-6  # m, radius shown in the index figure
sol, c0 = solutions[SIGMA_DEFAULT], dark[SIGMA_DEFAULT]
chi = {k: v[0] for k, v in sol.items()}
near = r <= WINDOW_A


def half(x):
    """Index change from a susceptibility change."""
    return x.real / 2


d2 = {"fluid alone": half(chi["fluid"]["D2"] - c0["D2"]), "added by the defect": half(chi["both"]["D2"] - chi["fluid"]["D2"])}
d1 = {"defect alone": half(chi["defect"]["D1"] - c0["D1"]), "added by the fluid": half(chi["both"]["D1"] - chi["defect"]["D1"])}
CURVE_STYLES = ("-", "--")  # a beam alone, then what the other beam adds
fig, (left, right) = plt.subplots(1, 2, figsize=figstyle.PAIR_FIGSIZE, layout="constrained")
for ax, curves, colours, sign in ((left, d2, (figstyle.D2_COLOUR, figstyle.D1_COLOUR), -1),
                                  (right, d1, (figstyle.D1_COLOUR, figstyle.D2_COLOUR), 1)):
    for (label, y), colour, style in zip(curves.items(), colours, CURVE_STYLES, strict=True):
        ax.plot(UM * r[near], sign * y[near] / SCALE, style, color=colour, label=label)
    ax.set(xlabel=r"radius $r$ (µm)")
    ax.legend(loc="upper right")
left.set(ylabel=r"D2 index change $-\Delta n$ ($10^{-5}$)")
right.set(ylabel=r"D1 index change $\Delta n$ ($10^{-5}$)")
plt.show()

TABLE_AXIS = {"fluid alone": -1.300e-5, "added by the defect": -7.478e-5, "defect alone": 3.181e-4, "added by the fluid": 2.02e-5}  # table of the page, default sigma_vc
for label, value in (*d2.items(), *d1.items()):
    print(f"on axis, {label}: {value[0]:.4e}, table {TABLE_AXIS[label]:.4e}, relative difference {value[0] / TABLE_AXIS[label] - 1:+.1e}")
```

On axis the defect's effect on the fluid's index is 5.5–5.8 times larger than the fluid's own, because the
defect pumps the atoms into F = 1, out of the fluid's resonance. The fluid changes the
defect's index by 6–7 %. Against the plain slaving of the first version of this model the
corrected transport changed these numbers by 0.2–6 % (measured at 2.5e-17 m² and $\sigma_\mathrm{SE}$; the largest is the fluid's effect on the defect, which
the strong defect's over-pumping had understated).

The pumped region outside the defect is the halo. Radii of the defect-induced change of
the F = 1 population (both beams minus the fluid alone), with the defect intensity
itself at 48 µm (HWHM):

| $\sigma_\mathrm{vc}$ (m²) | HWHM | 1/e | 1 % | decay length, 0.5–2 mm | $\Delta\chi_{D2}$ HWHM | $\Delta\chi_{D1}$ HWHM |
|---|---|---|---|---|---|---|
| 1.0e-18 (default) | 147 µm | 177 µm | 1.82 mm | 0.69 mm | 70 µm | 84 µm |
| 2.05e-18 ($\sigma_\mathrm{SE}$) | 148 µm | 179 µm | 1.90 mm | 0.70 mm | 70 µm | 85 µm |

The decay length is that of a log-linear fit between 0.5 and 2 mm. $\Delta\chi_{D2}$ is the
change of the D2 susceptibility by the defect (both beams minus the fluid alone),
$\Delta\chi_{D1}$ the same for D1. The core of the halo is the defect's own width plus one flight through its strong
pumping; it is about 1 % narrower with the default $\sigma_\mathrm{vc}$ than with $\sigma_\mathrm{SE}$. The tail is the pumped
F = 1 population carried away from the defect and reset by spin exchange: the defect alone
in a dark cell gives the same decay lengths (0.70 mm for both $\sigma_\mathrm{vc}$), so the fluid hardly
shortens it. With $\Delta$ that change of the F = 1 population, part of the decay is geometric: a deviation spreading from a thin beam is
diluted as $1/r$ in free flight and as $1/\sqrt r$ in diffusion. With both values the motion
is ballistic ($\ell$ = 6.21 and 3.03 mm): $r\Delta$ decays over 1.70 mm with the default and
1.74 mm with $\sigma_\mathrm{SE}$ between 0.5 and 2 mm (1.75 mm and 1.79 mm for the defect alone), shorter than $u/R_\mathrm{SE}$ = 3.0 mm; our reading is that the atoms
that get that far before a spin exchange are the slow ones. With 2.5e-17 m² ($\ell$ =
0.248 mm, the default from 2026-12-04 to 2026-12-16) the motion was diffusive: the halo was
14–21 % wider and $\sqrt r\,\Delta$ decayed over 0.62 mm, against
$\sqrt{\ell_\mathrm{vc}\,\ell_\mathrm{SE}/2}$ = 0.61 mm (2026-12-04 run of the same script).
Redrawing $v_z$ in collisions (`axial_redistribution=True`)
leaves the $\Delta\chi$ radii within 0.03 % and narrows the population halo's 1/e radius by
1.0 % with the default $\sigma_\mathrm{vc}$ and 2.0 % with $\sigma_\mathrm{SE}$.

The two decays are straightened by the weights of the paragraph above.

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-two-beams-halo
    caption: |
      Left, the defect-induced change $\Delta$ of the F = 1 population (both beams minus the fluid
      alone), both $\sigma_\mathrm{vc}$. Right, $r\lvert\Delta\rvert$, each set to 1 at 0.5 mm and
      drawn over the 0.5 to 2 mm window of the decay fit: the decay left once the free-flight
      dilution is taken out.
---
WINDOW_B = 3e-3  # m, radius shown in the halo figure
NORMALISE_AT = FIT_RANGE[0]  # m, radius where the straightened curves are set to 1
halo = {s: solutions[s]["both"][1] - solutions[s]["fluid"][1] for s in SIGMAS}
far = r <= WINDOW_B
ref = np.argmin(np.abs(r - NORMALISE_AT))
fig, (left, right) = plt.subplots(1, 2, figsize=figstyle.PAIR_FIGSIZE, layout="constrained")
fit = (r >= FIT_RANGE[0]) & (r <= FIT_RANGE[1])
for s, style, label in ((SIGMA_DEFAULT, "-", "default"), (SIGMA_SE, "--", r"$\sigma_\mathrm{SE}$")):
    left.plot(MM * r[far], np.abs(halo[s][far]), style, color=figstyle.ATOM_COLOUR, label=label)
weights = ((SIGMA_DEFAULT, 1.0, "-", r"$r\,|\Delta|$, default"), (SIGMA_SE, 1.0, "--", r"$r\,|\Delta|$, $\sigma_\mathrm{SE}$"))
for s, weight, style, label in weights:
    y = r**weight * np.abs(halo[s])
    right.plot(MM * r[fit], y[fit] / y[ref], style, color=figstyle.ATOM_COLOUR, label=label)
for ax in (left, right):
    ax.set(xlabel=r"radius $r$ (mm)", yscale="log")
    ax.legend(loc="upper right")
left.set(ylabel=r"F = 1 population change $|\Delta|$")
right.set(ylabel=r"weighted $|\Delta|$, normalised")
plt.show()

for s, name in ((SIGMA_DEFAULT, "default"), (SIGMA_SE, "sigma_SE")):
    print(f"{name}: decay length {MM * decay_length(r, halo[s]):.2f} mm,"
          f" sqrt(r) {MM * decay_length(r, halo[s], 0.5):.2f} mm, r {MM * decay_length(r, halo[s], 1.0):.2f} mm")
```

The slaving of the fast variables sets the limit of these numbers for the strong defect:
what remains after the correction is listed under Accuracy above.

## Radiation trapping

Each line has its own trapped light: a D2 photon is absorbed again only on D2, a D1 photon
only on D1. The generator of a Doppler class therefore takes one trapping rate per line,
$(R_{\mathrm{trap},f}, R_{\mathrm{trap},d})$ on (D2, D1), each with the term of {doc}`obe`
built on the decay of that line (argument `trapping` of
{func}`~alkalichi.pumping.two_beam_pumping`). The lines share the ground state, so the
trapped light of either one pumps the populations that both beams read. The trapped D2 light
is absorbed on all the hyperfine lines of D2, so it repumps F = 1 as well as depumping
F = 2 ([The local limit](radiation-trapping.md#the-local-limit)) and moves the populations
the defect reads. Fine-structure mixing, which would turn D2 light into D1 light, is left out
([What is left out](radiation-trapping.md#what-is-left-out)).

The tables and the results of this page have no trapped light.
{func}`~alkalichi.pumping.build_two_beam_table` takes the
{func}`~alkalichi.susceptibility.collision_rates` of each line, whose trapping rate is 0,
and has no argument to change it; the slaving check under **Accuracy** passes
`trapping=jnp.zeros(2)` because the full Liouvillian it is compared with is built without
trapping. Setting both rates in {func}`~alkalichi.pumping.two_beam_pumping` gives the slow
generator, readouts and trace of one class in the trapped light of both lines, at fixed
rates as tier 2 has for one beam ({doc}`nonlocal`, radiation trapping): nothing ties them to
the fluorescence of either beam. {doc}`radiation-trapping` computes the rate for one D2 beam,
5 W at −2.5 GHz, where it is at least a hundred transit rates on the axis near the entrance.
The fluid here is farther from resonance (−8 GHz), and neither its trapped rate nor that of
the defect on D1 is computed.
