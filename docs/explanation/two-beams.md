# Two beams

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
({func}`~alkalichi.pumping.ground_block_indices`). Coherences are transported like
populations, which is exact at $B = 0$: each beam alone gives the one-beam map to 1.5e-14.
Everything else (excited populations, optical and Zeeman-split coherences between levels
of different $F$) is a fast variable $f$.

## Two readouts, one transport

The generator and the two readout rows (one per line) are tabulated on a grid in
$(I_f, I_d)$ and interpolated bilinearly in the logarithms of the intensities
({func}`~alkalichi.pumping.build_two_beam_table`). One slab solve transports the ground
block once and gives both maps ({func}`~alkalichi.nonlocal_chi.chi_maps`). The solve holds
$S$ and its preconditioner for every pixel and class, $n_v \times 18^2 \times 8$ B each per
pixel: 2.9 GB each on a 256 × 256 window with 17 classes, 90 MB on a 2048-node radial grid.
It therefore suits radial grids and small plane windows; a plane window of NLSE's size needs
a native port.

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
{doc}`nonlocal` (5 W, $w$ = 2.23 mm, −2.5 GHz from F = 2 → F′ = 3, 150 °C, default
$\sigma_\mathrm{vc}$, radial grid of 2048 nodes to 25 mm, tolerance 1e-10) the axis
$\Delta n$ goes from −4.702086e-4 to −4.707466e-4, and the largest change of $\chi$ is
1.14e-3 of max$\lvert\chi - \chi_0\rvert$, on axis (box GPU, 2026-12-04). The two-beam
table costs more to build, 103 s against 72 s on the GPU (one more linear solve of the 18
slow coordinates per node).

## Reference case

At 150 °C, a 5 W fluid ($w$ = 2.3 mm, −8 GHz from F = 2 → F′ = 3) and a 90 mW defect
($w$ = 80 µm, +2 GHz from D1 F = 2 → F′ = 2) give the following on axis (radial grid of
2048 nodes to 25 mm, 8 nodes per decade, 17 Doppler classes, box GPU, 2026-12-04,
[`two_beam_reference.py`](https://github.com/taladjidi/alkalichi/blob/aa8a9945723a6bf0bf93df09a220fbe98c0cf956/docs/research/checks/two_beam_reference.py); the first row is the default, the second takes
`default_transport(table, velocity_changing_cross_section=SPIN_EXCHANGE_CROSS_SECTION)`).
$\Delta n$ is the real part of $\Delta\chi/2$; the defect's effect on the fluid is the
$\Delta n$ of both beams minus the fluid alone, and the fluid's effect on the defect likewise:

| $\sigma_\mathrm{vc}$ (m²) | D2 $\Delta n$, fluid alone | D2 $\Delta n$ added by the defect | D1 $\Delta n$, defect alone | D1 $\Delta n$ added by the fluid |
|---|---|---|---|---|
| 2.5e-17 (default) | −1.752e-5 | −7.353e-5 | 3.306e-4 | 2.57e-5 |
| 2.05e-18 ($\sigma_\mathrm{SE}$) | −1.349e-5 | −7.458e-5 | 3.187e-4 | 2.11e-5 |

On axis the defect's effect on the fluid's index is 4.2–5.5 times larger than the fluid's own, because the
defect pumps the atoms into F = 1, out of the fluid's resonance. The fluid changes the
defect's index by 7–8 %. Against the plain slaving of the first version of this model the
corrected transport changes these numbers by 0.2–6 % (the largest is the fluid's effect on the defect, which
the strong defect's over-pumping had understated).

The pumped region outside the defect is the halo. Radii of the defect-induced change of
the F = 1 population (both beams minus the fluid alone), with the defect intensity
itself at 48 µm (HWHM):

| $\sigma_\mathrm{vc}$ (m²) | HWHM | 1/e | 1 % | decay length, 0.5–2 mm | $\Delta\chi_{D2}$ HWHM | $\Delta\chi_{D1}$ HWHM |
|---|---|---|---|---|---|---|
| 2.5e-17 (default) | 168 µm | 216 µm | 1.67 mm | 0.49 mm | 72 µm | 91 µm |
| 2.05e-18 ($\sigma_\mathrm{SE}$) | 147 µm | 178 µm | 1.89 mm | 0.70 mm | 70 µm | 85 µm |

The decay length is that of a log-linear fit between 0.5 and 2 mm. $\Delta\chi_{D2}$ is the
change of the D2 susceptibility by the defect (both beams minus the fluid alone),
$\Delta\chi_{D1}$ the same for D1. The core of the halo is the defect's own width plus one flight through its strong
pumping; it is 14–21 % wider with the default $\sigma_\mathrm{vc}$ than with $\sigma_\mathrm{SE}$. The tail is the pumped
F = 1 population carried away from the defect and reset by spin exchange: the defect alone
in a dark cell gives the same decay lengths (0.50 mm and 0.70 mm), so the fluid hardly
shortens it. With $\Delta$ that change of the F = 1 population, part of the decay is geometric: a deviation spreading from a thin beam is
diluted as $1/r$ in free flight and as $1/\sqrt r$ in diffusion. With the default
$\sigma_\mathrm{vc}$ the motion is diffusive: $\sqrt r\,\Delta$ decays over 0.62 mm (0.64 mm
for the defect alone), against $\sqrt{\ell_\mathrm{vc}\,\ell_\mathrm{SE}/2}$ = 0.61 mm. With
$\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$ the motion is ballistic: $r\Delta$ decays over
1.7 mm between 0.5 and 2 mm (1.8 mm for the defect alone), shorter than $u/R_\mathrm{SE}$ = 3.0 mm; our reading is that the atoms
that get that far before a spin exchange are the slow ones. Redrawing $v_z$ in collisions (`axial_redistribution=True`)
leaves the $\Delta\chi$ radii within 0.3 % and narrows the population halo's 1/e radius by
16 % with the default $\sigma_\mathrm{vc}$ and 2 % with $\sigma_\mathrm{SE}$.

The slaving of the fast variables sets the limit of these numbers for the strong defect:
what remains after the correction is listed under Accuracy above.
