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

The figure is an illustrative SAS model, to first order in the pump saturation $s$, and
not a fit to a measured spectrum. The probe absorption is

$$
A(\nu) \propto \sum_i p_i S_i \int \mathrm{d}v\, G(v)\,
L\!\left(\nu - \nu_i - \frac{v}{\lambda}\right)
\left[1 - s\sum_j c_{ij}\, L\!\left(\nu - \nu_j + \frac{v}{\lambda}\right)\right],
\qquad L(x) = \frac{\nu_h^2}{x^2 + \nu_h^2},
$$

where $i$ and $j$ run over the allowed D2 transitions F → F′ of both isotopes, at the
frequencies $\nu_i$ of {func}`~alkalichi.constants.transition_frequency`;
$S_i = S_{FF'}$ is the relative strength factor
([Steck Rb87](https://steck.us/alkalidata/rubidium87numbers.pdf#page=20) and
[Rb85](https://steck.us/alkalidata/rubidium85numbers.pdf#page=19) Table 8, computed by
{func}`~alkalichi.basis.reduced_f_ratio`); $p_i = \eta\,(2F + 1)/[2(2I_n + 1)]$ is the
fraction of Rb atoms in the ground level F, with $\eta$ the natural abundance of the
isotope ([Rb87](https://steck.us/alkalidata/rubidium87numbers.pdf#page=17) and
[Rb85](https://steck.us/alkalidata/rubidium85numbers.pdf#page=16) Table 2) and $I_n$ its
nuclear spin; $G(v)$ is the Maxwell–Boltzmann distribution of the isotope; and $\nu_h$
is the natural half width $\Gamma/4\pi$, in Hz. The pump on transition $j$ removes atoms from
its ground level and puts them in its excited level, so $c_{ij} = S_j\,(n_g + n_e)$,
where $n_g$ ($n_e$) is 1 if $i$ and $j$ are transitions of the same isotope that share
their ground (excited) level and 0 otherwise. For $i = j$, $c_{ii} = 2S_i$ is the
two-level saturation $1 - 2\rho_{ee}$. The model leaves out the optical pumping between
the two ground hyperfine levels, which changes the relative depths of dips and
crossovers in a real cell
([Smith & Hughes 2004](https://doi.org/10.1119/1.1652039)).

The figure plots what the photodiode behind the cell records, the probe transmission
$T(\nu) = \exp[-d\,A(\nu)/\max A_0]$, where $A_0$ is the absorption with the pump off
and $d$ its peak optical depth: a Doppler-free dip of the absorption is a narrow peak
of the transmission.

```{code-cell} python
:tags: [remove-cell]
import itertools
import math

from alkalichi.basis import reduced_f_ratio
from alkalichi.constants import GROUND_J, ISOTOPES, transition_frequency
from alkalichi.doppler import doppler_mesh
from alkalichi.rates import most_probable_speed

SAS_LINE = "D2"
SAS_TEMPERATURE = 298.15  # K; room-temperature reference cell (illustrative)
SAS_SATURATION = 0.5  # dimensionless pump saturation s, kept below 1 for the first-order model (illustrative)
SAS_OPTICAL_DEPTH = 1.0  # dimensionless peak optical depth d of the cell with the pump off (illustrative)
SAS_HALF_WIDTH = ISOTOPES["Rb87"].lines[SAS_LINE].decay_rate / (4 * math.pi)  # Hz; natural HWHM Gamma/4pi
SAS_MESH_POINTS = 4001  # Doppler nodes; Doppler-shift step 0.9 MHz at 298 K, under a third of SAS_HALF_WIDTH
SAS_ORIGIN = DETUNING_REFERENCES["F2_F3p"].frequency  # Hz; x axis origin
SAS_FULL_SPAN = (-1.2e9, 7.4e9)  # Hz from SAS_ORIGIN; all four Doppler groups
SAS_ZOOM_MARGIN = 0.07e9  # Hz; zoom window beyond the outermost feature of a group
SAS_FULL_POINTS = 10751  # frequency nodes of the full span, 0.8 MHz apart, so no dip is undersampled
SAS_ZOOM_POINTS = 1201  # frequency nodes of each zoom
SAS_CHUNK = 500  # frequency nodes per block of probe_terms, to bound memory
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


def pump_coupling(probe, pump):
    """c_ij: pump strength S_j times the number of levels the two transitions share in one isotope."""
    same_isotope = probe[0] == pump[0]
    return pump[5] * same_isotope * ((probe[1] == pump[1]) + (probe[2] == pump[2]))


def doppler_shifts(name, temperature):
    """Doppler shifts v / lambda on the doppler_mesh nodes, Hz, and their weights."""
    isotope = ISOTOPES[name]
    x, w = doppler_mesh(SAS_MESH_POINTS)
    speed = most_probable_speed(temperature, isotope.mass)
    return x * speed * isotope.lines[SAS_LINE].frequency / SPEED_OF_LIGHT, w


def probe_terms(frequency, rows, temperature):
    """Doppler profile A_0 and pump dip H of the model, A(nu) = A_0 - s H, at frequencies in Hz from SAS_ORIGIN."""
    profile, dip = np.zeros_like(frequency), np.zeros_like(frequency)
    for probe in rows:
        shift, weight = doppler_shifts(probe[0], temperature)
        pumps = [(pump_coupling(probe, pump), pump[3]) for pump in rows if pump_coupling(probe, pump) > 0.0]
        for start in range(0, frequency.size, SAS_CHUNK):
            nu = frequency[start : start + SAS_CHUNK, None]
            hole = sum(coupling * lorentzian(nu - centre + shift) for coupling, centre in pumps)
            probe_line = lorentzian(nu - probe[3] - shift)
            block = slice(start, start + SAS_CHUNK)
            profile[block] += probe[4] * probe[5] * probe_line @ weight
            dip[block] += probe[4] * probe[5] * (probe_line * hole) @ weight
    return profile, dip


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
```

```{code-cell} python
:tags: [remove-input]
FAN_SPACING = 0.17e9  # Hz between the fanned F' labels of one group on the full span
LEADER_TOP, LABEL_Y, GROUP_Y = 1.1, 1.22, 1.62  # transmission axis: dashed line top, F' label, group label
LEADER_LW = 0.5  # pt; line from a dashed line to its fanned label

full = np.linspace(*SAS_FULL_SPAN, SAS_FULL_POINTS)
full_profile, full_dip = probe_terms(full, sas_rows, SAS_TEMPERATURE)
scale = full_profile.max()
fig = plt.figure(figsize=(7.2, 8.4), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=(1.0, 1.6))
ax = top.subplots()
ax.plot(full / GHZ, probe_transmission(full_profile - SAS_SATURATION * full_dip, scale), color="k", lw=0.8)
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
    zoom = np.linspace(*window, SAS_ZOOM_POINTS)
    zoom_profile, zoom_dip = probe_terms(zoom, sas_rows, SAS_TEMPERATURE)
    ax_z.plot(zoom / GHZ, probe_transmission(zoom_profile, scale), color="0.6", lw=0.8,
              label="pump off (Doppler profile)")
    ax_z.plot(zoom / GHZ, probe_transmission(zoom_profile - SAS_SATURATION * zoom_dip, scale), color="k",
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

doppler = {name: most_probable_speed(SAS_TEMPERATURE, iso.mass) * iso.lines[SAS_LINE].frequency / SPEED_OF_LIGHT
           for name, iso in ISOTOPES.items()}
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
between the groups, where the cell barely absorbs. The cycling
transitions F = 2 → F′ = 3 of ⁸⁷Rb and F = 3 → F′ = 4 of ⁸⁵Rb give the strongest feature of
their group, and a crossover can be stronger than a dip: in ⁸⁵Rb F = 3, the pump removes
more than twice as much absorption at the co 3′,4′ crossover as at the F′ = 3 dip.

```{code-cell} python
:tags: [remove-cell]
SAS_CHECK_HALF_SPAN = 2.0e6  # Hz; search window around each expected feature
SAS_CHECK_POINTS = 81  # nodes, 50 kHz apart; 401 nodes move the worst offset by 21 Hz
SAS_POSITION_TOL = 50e3  # Hz; measured worst offset 39 kHz (⁸⁵Rb F = 2 -> F' = 1), from the Lorentzian tails of neighbours 15 MHz away
SAS_REFERENCE_TOL = 1.0  # Hz; float64 resolution of the reference frequencies is 0.06 Hz
CROSSOVER_DEPTH_RATIO = 2.0  # co 3',4' / F'=3 depth in ⁸⁵Rb F = 3, as quoted in the text


def doppler_free_peak(position, rows):
    """Frequency of the largest pump-induced absorption change near position, Hz, by a parabola through the top three nodes."""
    grid = position + np.linspace(-SAS_CHECK_HALF_SPAN, SAS_CHECK_HALF_SPAN, SAS_CHECK_POINTS)
    signal = SAS_SATURATION * probe_terms(grid, rows, SAS_TEMPERATURE)[1]  # A(s = 0) - A(s)
    top = int(np.argmax(signal))
    assert 0 < top < SAS_CHECK_POINTS - 1, f"no Doppler-free peak within {SAS_CHECK_HALF_SPAN} Hz of {position} Hz"
    left, centre, right = signal[top - 1 : top + 2]
    return grid[top] + 0.5 * (grid[1] - grid[0]) * (left - right) / (left - 2 * centre + right)


for feats in sas_feats.values():
    for position, label, _ in feats:
        offset = doppler_free_peak(position, sas_rows) - position
        assert abs(offset) < SAS_POSITION_TOL, f"{label}: Doppler-free peak {offset:.0f} Hz from the constants"
crossover_85 = next(p for p, label, _ in sas_feats[("Rb85", 3)] if label == "co 2′,3′")
assert abs(crossover_85 - (DETUNING_REFERENCES["Rb85_co"].frequency - SAS_ORIGIN)) < SAS_REFERENCE_TOL
assert abs(next(p for p, label, _ in sas_feats[("Rb87", 2)] if label == "F′=3")) < SAS_REFERENCE_TOL
depth = {}
for key, feats in sas_feats.items():
    at = np.array([p for p, _, _ in feats])
    change = SAS_SATURATION * probe_terms(at, sas_rows, SAS_TEMPERATURE)[1]
    depth[key] = dict(zip([label for _, label, _ in feats], change, strict=True))
for key, cycling in ((("Rb87", 2), "F′=3"), (("Rb85", 3), "F′=4")):
    assert max(depth[key], key=depth[key].get) == cycling, depth[key]
assert depth[("Rb85", 3)]["co 3′,4′"] > CROSSOVER_DEPTH_RATIO * depth[("Rb85", 3)]["F′=3"]
```
