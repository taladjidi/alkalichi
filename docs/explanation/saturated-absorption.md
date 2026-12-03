---
file_format: mystnb
kernelspec:
  name: python3
---

# Saturated-absorption spectrum

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown

from alkalichi.constants import DETUNING_REFERENCES, SPEED_OF_LIGHT

%config InlineBackend.figure_formats = ["svg"]
plt.style.use("tableau-colorblind10")
plt.rcParams.update({"figure.facecolor": "white", "figure.figsize": (6.4, 3.6)})

ZERO_CELSIUS = 273.15  # K
GHZ = 1e9  # Hz per GHz
TRANSITION_STYLE = {"color": "0.25", "ls": "--", "lw": 0.7}  # hyperfine transitions
CROSSOVER_STYLE = {"color": "0.6", "ls": "--", "lw": 0.7}  # saturated-absorption crossovers
REFERENCE_STYLES = {"F2_F3p": ("C0", "-"), "D2_centroid": ("C1", "--"), "Rb85_co": ("C4", ":")}  # colour, style
LABEL_SIZE = 7  # pt; transition labels on the top axis
REFERENCE_LW = 1.2  # pt; DETUNING_REFERENCES lines


def mark_transitions(ax, positions, labels, styles):
    """Draws dashed vertical lines at positions, labelled on a top axis."""
    for x, style in zip(positions, styles, strict=True):
        ax.axvline(x, **style)
    top = ax.secondary_xaxis("top")
    top.set_xticks(positions, labels, rotation=90, fontsize=LABEL_SIZE)
    top.tick_params(length=0, pad=1)


def mark_references(ax, origin, window):
    """Draws every DETUNING_REFERENCES entry inside window (Hz from origin), at GHz from origin."""
    for name, (colour, ls) in REFERENCE_STYLES.items():
        position = DETUNING_REFERENCES[name].frequency - origin
        if window[0] < position < window[1]:
            ax.axvline(position / GHZ, color=colour, ls=ls, lw=REFERENCE_LW, label=f"{name} ({position / GHZ:+.3f} GHz)")
```

In the lab, the laser frequency is locked or calibrated on the saturated-absorption
(SAS) spectrum of a natural-Rb reference cell, and the detuning references of
{doc}`../how-to/detuning` are features of that spectrum. This page shows where they lie.

In an SAS setup, a strong pump and a weak probe at the same frequency $\nu$
cross the cell in opposite directions, so an atom moving at $v$ along the probe sees the
probe at $\nu - v/\lambda$ and the pump at $\nu + v/\lambda$. The pump burns a hole in
the velocity distribution, and the probe absorbs less where both beams address the same
atoms: at each transition $\nu_i$ ($v = 0$), a Doppler-free dip, and halfway between two
transitions $\nu_i$, $\nu_j$ that share a level, $\nu = (\nu_i + \nu_j)/2$, where the
atoms with $v/\lambda = (\nu_j - \nu_i)/2$ see the probe on one transition and the pump
on the other, a crossover.

The figure is an illustrative SAS model, not a fit to a measured spectrum. Each ground
level F of an isotope and the excited levels F′ it couples to form a closed V atom, in
which every F′ decays back into F at the rate $\Gamma$. In the frame of an atom at $v$ the
pump drives all the transitions of its V atom at once, with the saturation parameter
$s = \Omega^2/2\gamma_\perp\Gamma_1 = I/2I_\mathrm{sat}(0)$ of a unit-strength transition
({doc}`../derivations/saturated-absorption`), here with $\gamma_\perp = \Gamma/2$ and
$\Gamma_1 = \Gamma$. {func}`~alkalichi.steady.steady_state` solves the pumped atom of
each velocity class exactly, at all orders in $s$, and the weak probe is read from its
populations alone, through the difference $D_i = \rho_{gg} - \rho_{ii}$ the pump leaves
on its transition $i$:

$$
A(\nu) \propto \sum_i p_i S_i \int \mathrm{d}v\, G(v)\,
L\!\left(\nu - \nu_i - \frac{v}{\lambda}\right) D_i\!\left(\nu + \frac{v}{\lambda}\right),
\qquad L(x) = \frac{\nu_h^2}{x^2 + \nu_h^2},
$$

where $i$ runs over the allowed D2 transitions F → F′ of both isotopes, at the
frequencies $\nu_i$ of {func}`~alkalichi.constants.transition_frequency`;
$S_i = S_{FF'}$ is the relative strength factor
([Steck Rb87](https://steck.us/alkalidata/rubidium87numbers.pdf#page=20) and
[Rb85](https://steck.us/alkalidata/rubidium85numbers.pdf#page=19) Table 8, computed by
{func}`~alkalichi.basis.reduced_f_ratio`); $p_i = \eta\,(2F + 1)/[2(2I_n + 1)]$ is the
fraction of Rb atoms in the ground level F, with $\eta$ the natural abundance of the
isotope ([Rb87](https://steck.us/alkalidata/rubidium87numbers.pdf#page=17) and
[Rb85](https://steck.us/alkalidata/rubidium85numbers.pdf#page=16) Table 2) and $I_n$ its
nuclear spin; $G(v)$ is the Maxwell–Boltzmann distribution of the isotope; $\nu_h$
is the natural half width $\Gamma/4\pi$, in Hz; and $D_i(f)$ is taken with the pump at
the frequency $f$ in the atom frame. To first order in $s$,
$D_i = 1 - s\sum_j c_{ij}\,L(f - \nu_j)$ with $c_{ij} = S_j\,(1 + \delta_{ij})$, over the
transitions $j$ that share the ground level of $i$: the pump on $j$ empties that level,
and for $j = i$ also fills the probed excited level. At the $s$ of the figure this is not
enough: in the class $v = 0$ of ⁸⁷Rb F = 2 → F′ = 3, the hole $1 - D_i$ is 0.41, where
the first order gives $2sS_i = 0.70$.

The model leaves out the decay of F′ into the other ground level, the optical pumping
that changes the relative depths of dips and crossovers in a real cell
([Smith & Hughes 2004](https://doi.org/10.1119/1.1652039)). On a transition that is not
cycling, this pumping sets the saturation in a real cell, whereas the closed V atom has,
at $v = 0$ on resonance, the hole $2sS_i/(1 + 2sS_i)$ of a two-level atom (within $1.3\times10^{-3}$ on every
transition, from the pump on the other F′ of the group). Of the figure, only the positions of the
features carry over to a measured spectrum, and the depths of the cycling dips only within
the limits below. The closed V atom also leaves out the Λ pairs, two
transitions from different ground levels that share F′, where the probe on one would see
the F′ population the pump makes on the other and its decay into the probed level: their
crossover, like any of two transitions from different ground levels, needs $v/\lambda$ of
half their separation, where $G$ is below $10^{-9}$ of its peak. The pump solve keeps the coherence $\rho_{21}$ that the pump drives between
two excited levels of a V atom, but reading the probe from the populations drops its
coupling through $\rho_{21}$ and the pump–probe terms at the beat frequency of the two
beams. A probe solved with these terms (a first-order Floquet calculation,
[`sas_floquet_probe.py`](https://github.com/taladjidi/alkalichi/blob/490cc882a907ace4bc650958c1104efceb3658c9/docs/research/checks/sas_floquet_probe.py)) gives
feature depths between 0.88 and 1.04 times those of the figure at its $s$, 0.88 and
0.89 for the two cycling dips. The model also has one level per F (no Zeeman sublevels), a probe too
weak to saturate, and neither collisions nor transit.

The figure plots what the photodiode behind the cell records, the probe transmission
$T(\nu) = \exp[-d\,A(\nu)/\max A_0]$, where $A_0$ is the absorption with the pump off
and $d$ its peak optical depth: a Doppler-free dip of the absorption is a narrow peak
of the transmission.

```{code-cell} python
:tags: [remove-cell]
import itertools
import math

from alkalichi.basis import Basis, Level, reduced_f_ratio
from alkalichi.constants import GROUND_J, ISOTOPES, transition_frequency
from alkalichi.doppler import VELOCITY_CUTOFF, convolution_grid, doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.rates import most_probable_speed
from alkalichi.steady import assemble_liouvillian, steady_state
from numpy.lib.stride_tricks import sliding_window_view

SAS_LINE = "D2"
SAS_TEMPERATURE = 298.15  # K; room-temperature reference cell (illustrative)
SAS_SATURATION = 0.5  # dimensionless pump saturation s = I / 2 I_sat(0) of a unit-strength transition (illustrative)
SAS_OPTICAL_DEPTH = 1.0  # dimensionless peak optical depth d of the cell with the pump off (illustrative)
SAS_HALF_WIDTH = ISOTOPES["Rb87"].lines[SAS_LINE].decay_rate / (4 * math.pi)  # Hz; natural HWHM Gamma/4pi, same Gamma for Rb85
SAS_MESH_POINTS = 4001  # Doppler nodes of the first-order check; Doppler-shift step 0.9 MHz at 298 K, under a third of SAS_HALF_WIDTH
SAS_ORIGIN = DETUNING_REFERENCES["F2_F3p"].frequency  # Hz; x axis origin
SAS_FULL_SPAN = (-1.2e9, 7.4e9)  # Hz from SAS_ORIGIN; all four Doppler groups
SAS_ZOOM_MARGIN = 0.07e9  # Hz; zoom window beyond the outermost feature of a group
SAS_FULL_STEP = 0.8e6  # Hz; laser and Doppler-shift step of the figure, under a third of SAS_HALF_WIDTH
SAS_CHUNK = 500  # frequency nodes per block of probe_terms, to bound memory
PUMP_STEP = 0.1e6  # Hz; lattice of the pump frequencies: laser grids start and step on it, so D_i is solved at every node used
PUMP_LATTICE_TOL = 1.0  # Hz; a misaligned grid is off by kHz or more; float64 resolution at 9 GHz is 2e-6 Hz
GROUP_LABELS = {("Rb87", 2): "⁸⁷Rb F = 2", ("Rb85", 3): "⁸⁵Rb F = 3",
                ("Rb85", 2): "⁸⁵Rb F = 2", ("Rb87", 1): "⁸⁷Rb F = 1"}  # in frequency order


def sas_transitions():
    """Allowed D2 transitions: (isotope, F, F', Hz from SAS_ORIGIN, ground fraction p, S_FF')."""
    rows = []
    for name, isotope in ISOTOPES.items():
        line = isotope.lines[SAS_LINE]
        n_ground = sum(2 * f + 1 for f in isotope.ground_shift)
        for f, fp in itertools.product(isotope.ground_shift, line.excited_shift):
            strength = reduced_f_ratio(f, fp, GROUND_J, line.excited_j, isotope.nuclear_spin) ** 2
            if strength > 0.0:  # S_FF' = 0 is a dipole-forbidden |F - F'| > 1 pair
                fraction = isotope.abundance * (2 * f + 1) / n_ground
                rows.append((name, f, fp, transition_frequency(isotope, SAS_LINE, f, fp) - SAS_ORIGIN, fraction, strength))
    return rows


def lorentzian(detuning):
    """Unit-height Lorentzian L of half width SAS_HALF_WIDTH; detuning in Hz."""
    return SAS_HALF_WIDTH**2 / (detuning**2 + SAS_HALF_WIDTH**2)


def doppler_width(name, temperature):
    """Most probable Doppler shift u / lambda of the isotope name on SAS_LINE, Hz."""
    isotope = ISOTOPES[name]
    return float(most_probable_speed(temperature, isotope.mass)) * isotope.lines[SAS_LINE].frequency / SPEED_OF_LIGHT


def doppler_shifts(name, temperature):
    """Doppler shifts v / lambda on the doppler_mesh nodes, Hz, and their weights."""
    x, w = doppler_mesh(SAS_MESH_POINTS)
    return x * doppler_width(name, temperature), w


def closed_v_atom(name, members):
    """Basis of the closed V atom: one ground level and the excited levels of members, rows sharing that level."""
    isotope = ISOTOPES[name]
    line = isotope.lines[SAS_LINE]
    size = len(members) + 1
    dipole, jumps = np.zeros((size, size)), []
    for k, row in enumerate(members, start=1):
        dipole[0, k] = dipole[k, 0] = math.sqrt(row[5])
        jumps.append(np.outer(np.eye(size)[0], np.eye(size)[k]))  # |g><e_k|: e_k decays to g only
    return Basis(
        isotope=name, resolution="hyperfine", lines=(SAS_LINE,),
        labels=(Level("ground", members[0][1], None), *(Level(SAS_LINE, row[2], None) for row in members)),
        ground=np.array([0]), excited={SAS_LINE: np.arange(1, size)},
        energy=2 * math.pi * np.array([0.0, *(row[3] for row in members)]),  # rad/s from SAS_ORIGIN
        pi_dipole={SAS_LINE: dipole}, decay={SAS_LINE: tuple(jumps)}, rho_thermal=np.eye(size)[0],
        decay_rate={SAS_LINE: line.decay_rate}, reduced_dipole={SAS_LINE: line.reduced_dipole},
        wavelength={SAS_LINE: SPEED_OF_LIGHT / line.frequency}, mass=isotope.mass,
    )


def pump_differences(rows, saturation, pump):
    """Exact D_i = rho_gg - rho_ii of every row, at pump frequencies in Hz from SAS_ORIGIN (atom frame): shape (pump.size, len(rows))."""
    differences = np.empty((pump.size, len(rows)))
    for name, f in {row[:2] for row in rows}:
        indices = [i for i, row in enumerate(rows) if row[:2] == (name, f)]
        sup = build_superoperators(closed_v_atom(name, [rows[i] for i in indices]))
        gamma = ISOTOPES[name].lines[SAS_LINE].decay_rate
        gamma_perp = gamma / 2  # no collisions nor transit; Gamma_1 = Gamma
        rabi = math.sqrt(2 * saturation * gamma_perp * gamma)  # s = Omega^2 / (2 gamma_perp Gamma_1)
        liouvillian = assemble_liouvillian(sup, SAS_LINE, 2 * math.pi * pump, rabi, 0.0, 0.0, 0.0)
        populations = np.asarray(steady_state(liouvillian, np.zeros_like(sup.thermal), sup.trace_row))[:, : len(indices) + 1]
        differences[:, indices] = populations[:, [0]] - populations[:, 1:]
    return differences


def pump_lattice(span, step, temperature):
    """Pump frequencies in the atom frame on the PUMP_STEP lattice, Hz from SAS_ORIGIN: span plus the widest reach of convolution_grid."""
    reach = VELOCITY_CUTOFF * max(doppler_width(name, temperature) for name in ISOTOPES) + step  # its reach rounds up to a step
    return np.arange(math.floor((span[0] - reach) / PUMP_STEP), math.ceil((span[1] + reach) / PUMP_STEP) + 1) * PUMP_STEP


def probe_terms(span, step, rows, lattice, differences, temperature):
    """Laser frequencies on span (Hz from SAS_ORIGIN), Doppler profile A_0 and pump-induced change A_0 - A.

    differences[:, i] is D_i on lattice; span[0] and step are multiples of PUMP_STEP. On the grid of
    convolution_grid an atom of Doppler shift m step sees the probe and the pump at the class
    frequencies m nodes below and above the laser.
    """
    profile, change = 0.0, 0.0
    for name in ISOTOPES:
        laser, classes, weights = convolution_grid(span, step, doppler_width(name, temperature))
        index = np.rint((classes - lattice[0]) / PUMP_STEP).astype(int)
        assert index[0] >= 0 and index[-1] < lattice.size and np.allclose(lattice[index], classes, rtol=0, atol=PUMP_LATTICE_TOL), "classes off the pump lattice"
        for i in (i for i, row in enumerate(rows) if row[0] == name):
            probe = sliding_window_view(lorentzian(classes - rows[i][3]), weights.size)  # probe at laser - m step
            hole = sliding_window_view(1.0 - differences[index, i], weights.size)[:, ::-1]  # pump at laser + m step
            profile = profile + rows[i][4] * rows[i][5] * np.convolve(lorentzian(classes - rows[i][3]), weights, mode="valid")
            change = change + rows[i][4] * rows[i][5] * np.concatenate(
                [(probe[k : k + SAS_CHUNK] * hole[k : k + SAS_CHUNK]) @ weights[::-1] for k in range(0, laser.size, SAS_CHUNK)])
    return laser, profile, change


def probe_transmission(absorption, peak):
    """Transmission exp(-d A / peak) of the cell for the probe absorption A, with d = SAS_OPTICAL_DEPTH at A = peak."""
    return np.exp(-SAS_OPTICAL_DEPTH * absorption / peak)


def sas_features(rows):
    """Doppler-free features of each ground level: {(isotope, F): sorted [(Hz from SAS_ORIGIN, label, is_crossover)]}."""
    groups = {}
    for name, f, fp, centre, _, _ in rows:
        groups.setdefault((name, f), []).append((fp, centre))
    features = {}
    for key, lines in groups.items():
        found = [(centre, f"F′={fp}", False) for fp, centre in lines]
        found += [(0.5 * (c1 + c2), f"co {a}′,{b}′", True)
                  for (a, c1), (b, c2) in itertools.combinations(lines, 2)]
        features[key] = sorted(found)
    return features


sas_rows = sas_transitions()
sas_feats = sas_features(sas_rows)
sas_lattice = pump_lattice(SAS_FULL_SPAN, SAS_FULL_STEP, SAS_TEMPERATURE)
sas_differences = pump_differences(sas_rows, SAS_SATURATION, sas_lattice)
full, full_profile, full_change = probe_terms(SAS_FULL_SPAN, SAS_FULL_STEP, sas_rows, sas_lattice, sas_differences, SAS_TEMPERATURE)
```

```{code-cell} python
:tags: [remove-input]
FAN_SPACING = 0.17e9  # Hz between the fanned F' labels of one group on the full span
LEADER_TOP, LABEL_Y, GROUP_Y = 1.1, 1.22, 1.62  # transmission axis: dashed line top, F' label, group label
LEADER_LW = 0.5  # pt; line from a dashed line to its fanned label

scale = full_profile.max()
fig = plt.figure(figsize=(7.2, 8.4), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=(1.0, 1.6))
ax = top.subplots()
ax.plot(full / GHZ, probe_transmission(full_profile - full_change, scale), color="k", lw=0.8)
mark_references(ax, SAS_ORIGIN, SAS_FULL_SPAN)
for key, feats in sas_feats.items():
    dips = [(p, label) for p, label, crossover in feats if not crossover]
    centre = np.mean([p for p, _ in dips])
    for n, (p, label) in enumerate(dips):
        ax.vlines(p / GHZ, 0.0, LEADER_TOP, **TRANSITION_STYLE)
        ax.annotate(label, (p / GHZ, LEADER_TOP), ((centre + (n - (len(dips) - 1) / 2) * FAN_SPACING) / GHZ, LABEL_Y),
                    ha="center", va="bottom", rotation=90, fontsize=LABEL_SIZE,
                    arrowprops={"arrowstyle": "-", "lw": LEADER_LW, "color": TRANSITION_STYLE["color"],
                                "shrinkA": 0, "shrinkB": 0})
    ax.text(centre / GHZ, GROUP_Y, GROUP_LABELS[key], ha="center", fontsize=8)
ax.set(xlabel="detuning from F2_F3p (GHz)", ylabel="probe transmission", ylim=(0, GROUP_Y + 0.15))
top.legend(loc="outside lower center", ncols=3, fontsize="x-small")
axes = bottom.subplots(2, 2).ravel()
for ax_z, key in zip(axes, GROUP_LABELS, strict=True):
    feats = sas_feats[key]
    window = (feats[0][0] - SAS_ZOOM_MARGIN, feats[-1][0] + SAS_ZOOM_MARGIN)
    zoom = (window[0] <= full) & (full <= window[1])
    ax_z.plot(full[zoom] / GHZ, probe_transmission(full_profile[zoom], scale), color="0.6", lw=0.8,
              label="pump off (Doppler profile)")
    ax_z.plot(full[zoom] / GHZ, probe_transmission(full_profile[zoom] - full_change[zoom], scale), color="k",
              lw=0.8, label="pump on")
    mark_transitions(ax_z, [p / GHZ for p, _, _ in feats], [label for _, label, _ in feats],
                     [CROSSOVER_STYLE if crossover else TRANSITION_STYLE for _, _, crossover in feats])
    mark_references(ax_z, SAS_ORIGIN, window)
    ax_z.set_title(GROUP_LABELS[key], fontsize=9, loc="left")
    ax_z.tick_params(labelsize=7)
for ax_z in axes[2:]:
    ax_z.set_xlabel("detuning from F2_F3p (GHz)", fontsize=8)
for ax_z in axes[::2]:
    ax_z.set_ylabel("probe transmission", fontsize=8)
handles, labels = axes[0].get_legend_handles_labels()
bottom.legend(handles[:2], labels[:2], loc="outside lower center", ncols=2, fontsize="x-small")
plt.show()
```

```{code-cell} python
:tags: [remove-input]
from alkalichi.constants import HZ_PER_MHZ

doppler = {name: doppler_width(name, SAS_TEMPERATURE) for name in ISOTOPES}
sas_params = [
    ("cell temperature", f"{SAS_TEMPERATURE - ZERO_CELSIUS:.0f} °C"),
    ("Doppler width $u/\\lambda$ (⁸⁵Rb, ⁸⁷Rb)", f"{doppler['Rb85'] / HZ_PER_MHZ:.0f} MHz, {doppler['Rb87'] / HZ_PER_MHZ:.0f} MHz"),
    ("pump saturation $s$", f"{SAS_SATURATION}"),
    ("peak optical depth $d$, pump off", f"{SAS_OPTICAL_DEPTH}"),
    ("natural half width $\\nu_h = \\Gamma/4\\pi$", f"{SAS_HALF_WIDTH / HZ_PER_MHZ:.2f} MHz"),
    ("natural abundance $\\eta$ (⁸⁵Rb, ⁸⁷Rb)", f"{ISOTOPES['Rb85'].abundance:.2%}, {ISOTOPES['Rb87'].abundance:.2%}"),
]
Markdown("| SAS model parameter | value |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in sas_params))
```

The top panel spans the four Doppler-broadened groups of natural Rb, one per ground
hyperfine level, with the named references and a dashed line at each F → F′ transition;
the bottom panels zoom on each group, with the pump off (grey, the Doppler profile) and on
(black). Each dashed line is a Doppler-free transmission peak, the dip of an F → F′
transition (F′) or a crossover (co), at the frequency given by the constants:
`F2_F3p` is the ⁸⁷Rb F = 2 → F′ = 3 dip, `Rb85_co` the ⁸⁵Rb F = 3 crossover between
F′ = 2 and F′ = 3, and `D2_centroid`, the ⁸⁷Rb line without its hyperfine structure, falls
between the groups, where the cell barely absorbs. In this closed-V model the cycling
transitions F = 2 → F′ = 3 of ⁸⁷Rb and F = 3 → F′ = 4 of ⁸⁵Rb give the strongest feature of
their group, and a crossover can be stronger than a dip: in ⁸⁵Rb F = 3, the pump removes
about twice as much absorption at the co 3′,4′ crossover as at the F′ = 3 dip.

```{code-cell} python
:tags: [remove-cell]
SAS_CHECK_HALF_SPAN = 2.0e6  # Hz; search window around each expected feature
SAS_CHECK_STEP = PUMP_STEP  # Hz; laser step of the search window
SAS_POSITION_TOL = 0.1e6  # Hz; measured worst offset 89 kHz (⁸⁵Rb F = 2 -> F' = 1), from the power-broadened tails of the features 15 MHz away; a 50 kHz step moves it by 80 Hz
SAS_REFERENCE_TOL = 1.0  # Hz; float64 resolution of the reference frequencies is 0.06 Hz
CROSSOVER_DEPTH_RATIO = 2.0  # co 3',4' / F'=3 depth in ⁸⁵Rb F = 3, as quoted in the text; measured 2.01
CROSSOVER_RATIO_TOL = 0.05  # relative; the text says "about"
SAS_LIMIT_SATURATION = 1e-4  # s of the first-order limit check
SAS_LIMIT_TOL = 2.0  # relative difference of A_0 - A at every feature, in units of SAS_LIMIT_SATURATION; measured 1.05 at s = 1e-5, 1e-4 and 1e-3
QUOTED_HOLE, QUOTED_FIRST_ORDER = "0.41", "0.70"  # hole 1 - D_i of ⁸⁷Rb F = 2 -> F' = 3 at v = 0, as quoted in the text
HOLE_TOL = 2e-3  # absolute, hole at v = 0 against the two-level 2sS / (1 + 2sS), every row; measured 1.25e-3 (⁸⁵Rb F = 2 -> F' = 1, the pump on F' = 2 29 MHz away), 6.9e-6 on ⁸⁷Rb F = 2 -> F' = 3
LAMBDA_WEIGHT_MAX = 1e-9  # G at half the separation of two transitions from different ground levels, relative to its peak, as quoted in the text; measured 9.7e-10 (⁸⁵Rb)
N_GROUND, N_EXCITED = 1, 1  # n_g, and n_e for j = i, of c_ij = S_j (n_g + n_e delta_ij): the pump empties g, and fills the probed e


def first_order_change(frequency, rows, temperature):
    """A_0 - A per unit s to first order, on the doppler_mesh nodes: c_ij = S_j (n_g + n_e delta_ij) over j sharing the ground level of i."""
    change = np.zeros_like(frequency)
    for probe in rows:
        shift, weight = doppler_shifts(probe[0], temperature)
        nu = frequency[:, None]
        hole = sum(pump[5] * (N_GROUND + N_EXCITED * (pump == probe)) * lorentzian(nu - pump[3] + shift) for pump in rows if pump[:2] == probe[:2])
        change += probe[4] * probe[5] * (lorentzian(nu - probe[3] - shift) * hole) @ weight
    return change


def doppler_free_peak(position, rows, lattice, differences):
    """Frequency (Hz) and height of the largest A_0 - A near position, by a parabola through the top three nodes."""
    span = (PUMP_STEP * math.floor((position - SAS_CHECK_HALF_SPAN) / PUMP_STEP), position + SAS_CHECK_HALF_SPAN)
    grid, _, signal = probe_terms(span, SAS_CHECK_STEP, rows, lattice, differences, SAS_TEMPERATURE)
    top = int(np.argmax(signal))
    assert 0 < top < grid.size - 1, f"no Doppler-free peak within {SAS_CHECK_HALF_SPAN} Hz of {position} Hz"
    left, centre, right = signal[top - 1 : top + 2]
    curvature = left - 2 * centre + right
    return grid[top] + 0.5 * SAS_CHECK_STEP * (left - right) / curvature, centre - (left - right) ** 2 / (8 * curvature)


limit_differences = pump_differences(sas_rows, SAS_LIMIT_SATURATION, sas_lattice)
depth, worst_offset, limit_error = {}, 0.0, 0.0
for key, feats in sas_feats.items():
    depth[key] = {}
    for position, label, _ in feats:
        peak, depth[key][label] = doppler_free_peak(position, sas_rows, sas_lattice, sas_differences)
        worst_offset = max(worst_offset, abs(peak - position))
        assert abs(peak - position) < SAS_POSITION_TOL, f"{label}: Doppler-free peak {peak - position:.0f} Hz from the constants"
        node = PUMP_STEP * round(position / PUMP_STEP)
        exact = probe_terms((node, node), SAS_CHECK_STEP, sas_rows, sas_lattice, limit_differences, SAS_TEMPERATURE)[2]
        first = SAS_LIMIT_SATURATION * first_order_change(np.array([node]), sas_rows, SAS_TEMPERATURE)
        limit_error = max(limit_error, abs(exact[0] / first[0] - 1))
assert limit_error < SAS_LIMIT_TOL * SAS_LIMIT_SATURATION, limit_error
crossover_85 = next(p for p, label, _ in sas_feats[("Rb85", 3)] if label == "co 2′,3′")
assert abs(crossover_85 - (DETUNING_REFERENCES["Rb85_co"].frequency - SAS_ORIGIN)) < SAS_REFERENCE_TOL
assert abs(next(p for p, label, _ in sas_feats[("Rb87", 2)] if label == "F′=3")) < SAS_REFERENCE_TOL
for key, cycling in ((("Rb87", 2), "F′=3"), (("Rb85", 3), "F′=4")):
    assert max(depth[key], key=depth[key].get) == cycling, depth[key]
assert abs(depth[("Rb85", 3)]["co 3′,4′"] / depth[("Rb85", 3)]["F′=3"] / CROSSOVER_DEPTH_RATIO - 1) < CROSSOVER_RATIO_TOL

first_order_hole = (N_GROUND + N_EXCITED) * SAS_SATURATION * np.array([row[5] for row in sas_rows])  # 2 s S_i
holes = 1.0 - np.diag(pump_differences(sas_rows, SAS_SATURATION, np.array([row[3] for row in sas_rows])))  # class v = 0, each on its resonance
assert np.max(np.abs(holes - first_order_hole / (1 + first_order_hole))) < HOLE_TOL
cycling_87 = next(i for i, row in enumerate(sas_rows) if row[:3] == ("Rb87", 2, 3))
assert f"{holes[cycling_87]:.2f}" == QUOTED_HOLE and f"{first_order_hole[cycling_87]:.2f}" == QUOTED_FIRST_ORDER
for name in ISOTOPES:
    rows = [row for row in sas_rows if row[0] == name]
    separation = min(abs(probe[3] - pump[3]) for probe in rows for pump in rows if probe[1] != pump[1])
    assert math.exp(-((separation / 2 / doppler_width(name, SAS_TEMPERATURE)) ** 2)) < LAMBDA_WEIGHT_MAX
```

