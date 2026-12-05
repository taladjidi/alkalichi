---
file_format: mystnb
kernelspec:
  name: python3
---

# Saturated-absorption spectrum

```{code-cell} python
:tags: [remove-cell]
import figstyle
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown

from alkalichi.constants import DETUNING_REFERENCES, SPEED_OF_LIGHT

%config InlineBackend.figure_formats = ["svg"]
figstyle.apply()

ZERO_CELSIUS = 273.15  # K
GHZ = 1e9  # Hz per GHz
CROSSOVER_STYLE = {**figstyle.TRANSITION_STYLE, "linestyle": ":"}  # saturated-absorption crossovers
REFERENCE_STYLES = {  # DETUNING_REFERENCES key: legend name, line style
    "F2_F3p": ("⁸⁷Rb F = 2 → F′ = 3", "-"),
    "D2_centroid": ("⁸⁷Rb D2 centroid", "-."),
    "Rb85_co": ("⁸⁵Rb F = 3 → F′ = 2, 3 crossover", ":"),
}
REFERENCE_LW = 1.2  # pt; DETUNING_REFERENCES lines


def mark_transitions(ax, positions, labels, styles, title):
    """Draws vertical lines at positions, labelled on a top axis named title."""
    for x, style in zip(positions, styles, strict=True):
        ax.axvline(x, **style)
    top = ax.secondary_xaxis("top")
    top.set_xticks(positions, labels, rotation=90, fontsize=figstyle.LEGEND_SIZE)
    top.set_xlabel(title, fontsize=figstyle.LEGEND_SIZE)
    top.tick_params(length=0, pad=1)


def mark_references(ax, origin, window):
    """Draws every DETUNING_REFERENCES entry inside window (Hz from origin) but the origin, at GHz from origin."""
    for key, (name, ls) in REFERENCE_STYLES.items():
        position = DETUNING_REFERENCES[key].frequency - origin
        if window[0] < position < window[1] and position != 0.0:  # the origin is named by the x label
            ax.axvline(position / GHZ, color=figstyle.GUIDE_COLOUR, ls=ls, lw=REFERENCE_LW,
                       label=f"{name} ({position / GHZ:+.3f} GHz)".replace("-", "−"))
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

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-sas-setup
    caption: |
      The SAS setup seen from above, a sketch not to scale. The splitter sends the weak probe
      (thin, blue) through the cell to the photodiode, and the strong pump (thick, orange) back through the same
      volume in the opposite direction. An atom moving at $v$ along the probe sees the pump at
      $f = \nu + v/\lambda$ and the probe at $\nu - v/\lambda$.
---
from cartoons import setup_figure

setup_figure(r"atom at $v$:   pump at $f = \nu + v/\lambda$,   probe at $\nu - v/\lambda$")
plt.show()
```

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-sas-classes
    caption: |
      Which atoms make a feature, a sketch with the levels not to scale: the pump (thick, orange) and the
      probe (thin, blue) in the frame of each velocity class. Left, at $\nu = \nu_1$ the class $v = 0$
      sees both beams on F → F′₁, so the probe meets the hole the pump burns: a Lamb dip. Right,
      at $\nu = (\nu_1 + \nu_2)/2$ the class $+v$, $v/\lambda = (\nu_2 - \nu_1)/2$, sees the pump
      on F′₂ and the probe on F′₁, and the class $-v$ the reverse: both beams address the same
      atoms, a crossover.
---
from cartoons import classes_figure

classes_figure(r"probe: $\nu - v/\lambda = \nu_i$        pump: $\nu + v/\lambda = \nu_j$")
plt.show()
```

The spectrum figure ({numref}`fig-sas-spectrum`) is an illustrative SAS model, not a fit to a measured spectrum. Each isotope
is an open atom with one level per F: its two ground levels F and its four excited levels
F′ ({func}`~alkalichi.basis.build_basis`, hyperfine resolution), each F′ decaying into
both F at the total rate $\Gamma$, with the branching ratios
$b_{F'F} = S_{FF'}\,(2F + 1)(2J' + 1)/[(2F' + 1)(2J + 1)]$
(from [Steck Rb87, eqs. (35) and (36)](https://steck.us/alkalidata/rubidium87numbers.pdf#page=9)
and [eqs. (40) and (41)](https://steck.us/alkalidata/rubidium87numbers.pdf#page=10)). An atom crosses the beams in a time of order $1/\Gamma_t$ and is replaced by a
thermal one: the transit rate $\Gamma_t$ of {func}`~alkalichi.rates.transit_rate` for
beams of waist $w$, with the collision rates of
{func}`~alkalichi.susceptibility.collision_rates`. In the frame of an atom at $v$ the
pump drives all the transitions at once, with the saturation parameter
$s = \Omega^2/2\gamma_\perp\Gamma_1 = I/2I_\mathrm{sat}(0)$ of a unit-strength transition
({doc}`../derivations/saturated-absorption`), here with $\gamma_\perp = \Gamma/2$ and
$\Gamma_1 = \Gamma$. {func}`~alkalichi.susceptibility.class_state` solves the pumped atom
of each velocity class exactly, at all orders in $s$, and the weak probe is read from its
populations alone, through the difference
$D_i = (\rho_{FF} - \rho_{F'F'})/\rho^\mathrm{th}_{FF}$ the pump leaves on its transition
$i$, in units of the thermal population $\rho^\mathrm{th}_{FF}$ of its ground level:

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
the frequency $f$ in the atom frame.

The comparison is the closed V atom of {doc}`../derivations/saturated-absorption`: one
ground level F and the excited levels F′ it couples to, every F′ decaying back into F,
without transit, solved in the same way by {func}`~alkalichi.steady.steady_state`. To
first order in $s$, $D_i = 1 - s\sum_j c_{ij}\,L(f - \nu_j)$ with
$c_{ij} = S_j\,(1 + \delta_{ij})$, over the transitions $j$ that share the ground level of
$i$: the pump on $j$ empties that level, and for $j = i$ also fills the probed excited
level. At the $s$ of the spectrum this is not enough: in the class $v = 0$ of ⁸⁷Rb
F = 2 → F′ = 3, the hole $1 - D_i$ is 0.41, where the first order gives $2sS_i = 0.70$;
at $v = 0$ on resonance the closed V atom has the hole $2sS_i/(1 + 2sS_i)$ of a two-level
atom (within $1.3\times10^{-3}$ on every transition, from the pump on the other F′ of the
group).

Opening the atom adds hyperfine pumping
([Smith & Hughes 2004](https://doi.org/10.1119/1.1652039)): an atom excited on a
transition $j$ with $b_j = b_{F'F} < 1$ falls into the other ground level with the
probability $1 - b_j$, out of reach of a pump tuned near F, and only the transit brings
thermal atoms back. With the excited fractions $sS_jL(f - \nu_j)$ of the pump on the
transitions $j$ from F, the rate equations give, to first order in these fractions,

$$
D_i = \frac{1 - sS_iL(f - \nu_i)}
{1 + s\sum_j S_j L(f - \nu_j)\left[1 + (1 - b_j)\,\dfrac{\Gamma}{\Gamma_t}\right]},
$$

where $s$ and $L$ carry the widths $\gamma_\perp = \Gamma/2 + \Gamma_\mathrm{self}/2 + \Gamma_t$
and $\Gamma_1 = \Gamma + \Gamma_t$ of {doc}`../derivations/saturated-absorption` (broader by
under 1.3 % here). For the cycling transitions ($b_j = 1$) it is the closed atom to first
order. Every other transition carries the extra term $(1 - b_j)\Gamma/\Gamma_t$, the
decays into the other ground level per atom and per transit, with $\Gamma/\Gamma_t = 167$
for the $w$ = 1 mm beams of the spectrum: hyperfine pumping ({numref}`fig-sas-pumping`) saturates a transition at
$s \approx \Gamma_t/[(1 - b_j)S_j\Gamma]$, 0.048 on ⁸⁷Rb F = 2 → F′ = 2, where the closed
atom needs $s = 1/2S_j = 2$. The transit sets this scale: without a refill of its ground levels an open atom
ends in the other ground level and stops absorbing, and $\Gamma_t \propto 1/w$, so a wider beam
saturates at a lower intensity. In the class $v = 0$ ({numref}`fig-sas-holes`), the open and closed
holes of the cycling F = 2 → F′ = 3 nearly coincide, and those of F′ = 2 and F′ = 1 reach
half their full depth at a pump about $[1 + (1 - b_j)\Gamma/\Gamma_t]/2$ = 42 and 70 times
weaker; the formula above follows the exact solve within 1 % on every transition at
$s \le 10^{-2}$.

```{code-cell} python
:tags: [remove-cell]
import itertools
import math

from alkalichi.basis import SQRT3, Basis, Level, build_basis, reduced_f_ratio
from alkalichi.constants import GROUND_J, ISOTOPES, transition_frequency
from alkalichi.doppler import VELOCITY_CUTOFF, convolution_grid, doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.rates import most_probable_speed
from alkalichi.steady import assemble_liouvillian, steady_state
from alkalichi.susceptibility import class_state, collision_rates, core_detuning
from numpy.lib.stride_tricks import sliding_window_view

SAS_LINE = "D2"
SAS_TEMPERATURE = 298.15  # K; room-temperature reference cell (illustrative)
SAS_SATURATION = 0.5  # dimensionless pump saturation s = I / 2 I_sat(0) of a unit-strength transition (illustrative)
SAS_OPTICAL_DEPTH = 1.0  # dimensionless peak optical depth d of the cell with the pump off (illustrative)
SAS_HALF_WIDTH = ISOTOPES["Rb87"].lines[SAS_LINE].decay_rate / (4 * math.pi)  # Hz; natural HWHM Gamma/4pi, same Gamma for Rb85
SAS_WAIST = 1e-3  # m; 1/e^2 intensity radius of the pump and probe, sets the transit rate (illustrative SAS beam)
SAS_MESH_POINTS = 4001  # Doppler nodes of the first-order check; Doppler-shift step 0.9 MHz at 298 K, under a third of SAS_HALF_WIDTH
SAS_REFERENCE = "F2_F3p"  # DETUNING_REFERENCES key of the x axis origin
SAS_ORIGIN = DETUNING_REFERENCES[SAS_REFERENCE].frequency  # Hz; x axis origin
SAS_FULL_SPAN = (-1.2e9, 7.4e9)  # Hz from SAS_ORIGIN; all four Doppler groups
SAS_ZOOM_MARGIN = 0.07e9  # Hz; zoom window beyond the outermost feature of a group
SAS_FULL_STEP = 0.8e6  # Hz; laser and Doppler-shift step of the figure, under a third of SAS_HALF_WIDTH
SAS_CHUNK = 500  # frequency nodes per block of probe_terms, to bound memory
PUMP_STEP = 0.1e6  # Hz; lattice of the pump frequencies: laser grids start and step on it, so D_i is solved at every node used
PUMP_LATTICE_TOL = 1.0  # Hz; a misaligned grid is off by kHz or more; float64 resolution at 9 GHz is 2e-6 Hz
OPEN_CHUNK = 10_000  # pump frequencies per batched open-atom solve; its 36 x 36 float64 Liouvillians take 0.1 GB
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


def unit_rabi(name, saturation):
    """Rabi frequency (rad/s) of a unit-strength transition of the isotope name at s = Omega^2 / (2 gamma_perp Gamma_1)."""
    gamma = ISOTOPES[name].lines[SAS_LINE].decay_rate
    gamma_perp = gamma / 2  # s measures the intensity, I / 2 I_sat(0): natural widths, Gamma_1 = Gamma
    return math.sqrt(2 * saturation * gamma_perp * gamma)


def closed_differences(rows, saturation, pump):
    """Exact D_i = rho_gg - rho_ii of every row in its closed V atom, at pump frequencies in Hz from SAS_ORIGIN (atom frame): shape (pump.size, len(rows))."""
    differences = np.empty((pump.size, len(rows)))
    for name, f in {row[:2] for row in rows}:
        indices = [i for i, row in enumerate(rows) if row[:2] == (name, f)]
        sup = build_superoperators(closed_v_atom(name, [rows[i] for i in indices]))
        rabi = unit_rabi(name, saturation)  # no collisions nor transit
        liouvillian = assemble_liouvillian(sup, SAS_LINE, 2 * math.pi * pump, rabi, 0.0, 0.0, 0.0)
        populations = np.asarray(steady_state(liouvillian, np.zeros_like(sup.thermal), sup.trace_row))[:, : len(indices) + 1]
        differences[:, indices] = populations[:, [0]] - populations[:, 1:]
    return differences


def open_atom(name):
    """Hyperfine basis of the isotope name on SAS_LINE (every F and F') and its rates at SAS_TEMPERATURE and SAS_WAIST."""
    basis = build_basis(name, (SAS_LINE,), "hyperfine")
    return basis, collision_rates(basis, SAS_LINE, SAS_TEMPERATURE, SAS_WAIST)


def open_populations(basis, rates, saturation, pump):
    """Level populations of the open atom, shape (pump.size, levels), at pump frequencies in Hz from SAS_ORIGIN (atom frame)."""
    sup = build_superoperators(basis)
    rabi = SQRT3 * unit_rabi(basis.isotope, saturation)  # the hyperfine basis couples F and F' by sqrt(S_FF' / 3)
    detuning = core_detuning(basis, pump, SAS_REFERENCE)
    blocks = [class_state(rabi, sup=sup, line=SAS_LINE, detuning=detuning[k : k + OPEN_CHUNK], rates=rates)
              for k in range(0, pump.size, OPEN_CHUNK)]
    return np.concatenate([np.asarray(block)[:, : basis.energy.size] for block in blocks])


def open_differences(rows, saturation, pump):
    """Exact D_i = (rho_FF - rho_F'F') / rho_FF(thermal) of every row in the open atom of its isotope, as closed_differences."""
    differences = np.empty((pump.size, len(rows)))
    for name in {row[0] for row in rows}:
        basis, rates = open_atom(name)
        indices = [i for i, row in enumerate(rows) if row[0] == name]
        ground = [basis.labels.index(Level("ground", rows[i][1], None)) for i in indices]
        excited = [basis.labels.index(Level(SAS_LINE, rows[i][2], None)) for i in indices]
        populations = open_populations(basis, rates, saturation, pump)
        differences[:, indices] = (populations[:, ground] - populations[:, excited]) / basis.rho_thermal[ground]
    return differences


def branching_ratio(name, f, fp):
    """b_F'F, the fraction of the decays of F' that end in F: S_FF' (2F + 1)(2J' + 1) / [(2F' + 1)(2J + 1)], Steck eqs. (35), (36), (40)."""
    isotope = ISOTOPES[name]
    excited_j = isotope.lines[SAS_LINE].excited_j
    strength = reduced_f_ratio(f, fp, GROUND_J, excited_j, isotope.nuclear_spin) ** 2
    return strength * float((2 * f + 1) * (2 * excited_j + 1) / ((2 * fp + 1) * (2 * GROUND_J + 1)))


def rate_equation_holes(rows, saturation, rates, pump):
    """Hole 1 - D_i of every row of one ground level from the rate equations of the open atom, first order in the excited fractions.

    D_i = (1 - s S_i L_i) / (1 + s sum_j S_j L_j [1 + (1 - b_j) Gamma / Gamma_t]) at the pump frequency pump (Hz from
    SAS_ORIGIN, atom frame), with s and L at gamma_perp = Gamma/2 + Gamma_self/2 + Gamma_t and Gamma_1 = Gamma + Gamma_t.
    """
    gamma = ISOTOPES[rows[0][0]].lines[SAS_LINE].decay_rate
    gamma_perp = gamma / 2 + float(rates.self_broadening) / 2 + float(rates.transit)  # rad/s
    saturation = saturation * (gamma / 2) * gamma / (gamma_perp * (gamma + float(rates.transit)))  # same Omega, broadened widths
    half_width = gamma_perp / (2 * math.pi)  # Hz
    excited = np.array([saturation * row[5] * half_width**2 / ((pump - row[3]) ** 2 + half_width**2) for row in rows])
    leaks = np.array([1 + (1 - branching_ratio(*row[:3])) * gamma / float(rates.transit) for row in rows])
    return 1 - (1 - excited) / (1 + excited @ leaks)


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
sas_closed = closed_differences(sas_rows, SAS_SATURATION, sas_lattice)
sas_open = open_differences(sas_rows, SAS_SATURATION, sas_lattice)
full, full_profile, closed_change = probe_terms(SAS_FULL_SPAN, SAS_FULL_STEP, sas_rows, sas_lattice, sas_closed, SAS_TEMPERATURE)
open_change = probe_terms(SAS_FULL_SPAN, SAS_FULL_STEP, sas_rows, sas_lattice, sas_open, SAS_TEMPERATURE)[2]
```

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-sas-pumping
    caption: |
      Hyperfine pumping on the ⁸⁷Rb D2 line, levels not to scale. The pump on F = 2 → F′ = 2
      excites atoms that fall back into F = 2 with the branching ratio $b$ and into F = 1 with
      $1 - b$, where they are dark to the pump; only the transit replaces them by thermal atoms,
      at the rate $\Gamma_t$. The cycling F = 2 → F′ = 3 ($b$ = 1) loses no atom, as the closed
      atom. F′ = 0 (grey) is not reached from F = 2. $b$, $S$ of F = 2 → F′ = 2, $\Gamma/\Gamma_t$
      and the two saturation parameters are computed by the page, for the $w$ = 1 mm beams.
---
from cartoons import exact_fraction, pumping_figure

PUMPED_F, OPEN_FP, CYCLING_FP = 2, 2, 3  # the worked example and the cycling transition of Rb87

gamma = ISOTOPES["Rb87"].lines[SAS_LINE].decay_rate
transit = float(open_atom("Rb87")[1].transit)
open_b = exact_fraction(branching_ratio("Rb87", PUMPED_F, OPEN_FP))
strength = exact_fraction(next(row[5] for row in sas_rows if row[:3] == ("Rb87", PUMPED_F, OPEN_FP)))
branching = {
    (CYCLING_FP, PUMPED_F): f"$b$ = {exact_fraction(branching_ratio('Rb87', PUMPED_F, CYCLING_FP))}",
    (OPEN_FP, PUMPED_F): f"$b$ = {open_b}",
    (OPEN_FP, PUMPED_F - 1): f"$1 - b$ = {1 - open_b}",
}
pumping_s = transit / (float((1 - open_b) * strength) * gamma)
notes = (f"$S$ = {strength}", rf"$\Gamma/\Gamma_t$ = {gamma / transit:.0f}")
equations = (
    rf"open atom: $s \approx \Gamma_t/[(1 - b)S\Gamma]$ = {pumping_s:.3f}",
    rf"closed atom: $s = 1/2S$ = {1 / (2 * strength)}",
)
pumping_figure(branching, notes, equations)
plt.show()
```

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-sas-holes
    caption: |
      Hole $1 - D_i$ of the class $v = 0$ against the pump saturation $s$, ⁸⁷Rb F = 2, one curve
      per F′: open atom (solid), closed V atom (dashed) and rate equations (circles); the grey
      line is the $s$ of the spectrum.
---
HOLE_GROUP = ("Rb87", 2)  # ground level of the hole curves
HOLE_SATURATIONS = np.geomspace(1e-4, 1.0, 25)  # s of the hole curves
RATE_EQUATION_MAX_S = 0.1  # largest s drawn for the rate equations, first order in s S_j <= 0.07

hole_rows = [row for row in sas_rows if row[:2] == HOLE_GROUP]
hole_resonances = np.array([row[3] for row in hole_rows])  # class v = 0, each transition on its resonance
open_holes = np.array([1 - np.diag(open_differences(hole_rows, s, hole_resonances)) for s in HOLE_SATURATIONS])
closed_holes = np.array([1 - np.diag(closed_differences(hole_rows, s, hole_resonances)) for s in HOLE_SATURATIONS])
hole_rates = open_atom(HOLE_GROUP[0])[1]
drawn = HOLE_SATURATIONS <= RATE_EQUATION_MAX_S
rate_holes = np.array([[rate_equation_holes(hole_rows, s, hole_rates, nu)[k] for k, nu in enumerate(hole_resonances)]
                       for s in HOLE_SATURATIONS[drawn]])

END_LABEL_ROOM = 4.0  # x span beyond the largest s, for the F' labels at the curve ends

fig, ax = plt.subplots(layout="constrained")
for k, row in enumerate(hole_rows):
    first = k == 0  # one legend entry per model
    ax.semilogx(HOLE_SATURATIONS, open_holes[:, k], color=figstyle.ATOM_COLOUR, label="open atom" if first else None)
    ax.semilogx(HOLE_SATURATIONS, closed_holes[:, k], color=figstyle.ATOM_COLOUR, ls="--",
                label="closed V atom" if first else None)
    ax.semilogx(HOLE_SATURATIONS[drawn], rate_holes[:, k], color=figstyle.ATOM_COLOUR, ls="none", marker="o",
                mfc="none", ms=4, label="rate equations" if first else None)
    for end in {round(open_holes[-1, k], 2), round(closed_holes[-1, k], 2)}:  # one label where the models meet
        ax.annotate(f"F′ = {row[2]}", (HOLE_SATURATIONS[-1], end), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=figstyle.LEGEND_SIZE)
ax.axvline(SAS_SATURATION, color=figstyle.GUIDE_COLOUR, lw=0.7, label="$s$ of the spectrum")
ax.set(xlabel="pump saturation $s$", ylabel="hole $1 - D_i$ at $v = 0$", ylim=(0, 1),
       xlim=(HOLE_SATURATIONS[0], END_LABEL_ROOM * HOLE_SATURATIONS[-1]))
ax.legend(loc="upper left", title=f"{GROUP_LABELS[HOLE_GROUP]}, $w$ = {SAS_WAIST * 1e3:.0f} mm")
plt.show()
```

The hole figure shows the atoms of the class $v = 0$, not a photodiode signal. The model
is still a sketch of a real cell, so the positions of the features carry over to a measured
spectrum and their depths only as orders of magnitude: one level per F, so neither Zeeman
pumping nor the polarisations of the beams, and a saturated transition equalises the
populations of F and F′ where a real atom equalises those of their sublevels; one transit rate for all atoms, where real atoms cross
the beams in times spread around $1/\Gamma_t$; and a probe too weak to saturate. It leaves
out the Λ pairs, two transitions from different ground levels that share F′, where the
probe on one would see the F′ population the pump makes on the other and the atoms it
pumps into the probed level: their crossover, like any of two transitions from different
ground levels, needs $v/\lambda$ of half their separation, where $G$ is below $10^{-9}$
of its peak. The pump solve keeps the coherence $\rho_{F'_1F'_2}$ that the pump drives
between two excited levels, but reading the probe from the populations drops its
coupling through that coherence and the pump–probe terms at the beat frequency of the two
beams. In the closed V atom, a probe solved with these terms (a first-order Floquet
calculation,
[`sas_floquet_probe.py`](https://github.com/taladjidi/alkalichi/blob/490cc882a907ace4bc650958c1104efceb3658c9/docs/research/checks/sas_floquet_probe.py))
gives feature depths between 0.88 and 1.04 times those of the populations alone at the
$s$ of the spectrum, 0.88 and 0.89 for the two cycling dips; this ratio is not measured for
the open atom.

The spectrum ({numref}`fig-sas-spectrum`) plots what the photodiode behind the cell records, the probe transmission
$T(\nu) = \exp[-d\,A(\nu)/\max A_0]$, where $A_0$ is the absorption with the pump off
and $d$ its peak optical depth: a Doppler-free dip of the absorption is a narrow peak
of the transmission.

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-sas-spectrum
    caption: |
      Probe transmission of the illustrative SAS model of natural Rb with the pump on, open
      atom: the four Doppler groups, a dashed line at each F → F′ transition and the named
      references. {numref}`fig-sas-zooms` zooms on each group.
---
SAS_LINE_LW = 0.8  # pt; transmission curves, thin enough for the narrow peaks
TRANSMISSION_YLIM = (0.0, 1.05)  # the transmission is at most 1

scale = full_profile.max()
fig, ax = plt.subplots(layout="constrained")
ax.plot(full / GHZ, probe_transmission(full_profile - open_change, scale), color=figstyle.PROBE_COLOUR,
        lw=SAS_LINE_LW, label="pump on, open atom")
mark_references(ax, SAS_ORIGIN, SAS_FULL_SPAN)
for feats in sas_feats.values():
    for p, _, crossover in feats:
        if not crossover:
            ax.axvline(p / GHZ, **figstyle.TRANSITION_STYLE)
top = ax.secondary_xaxis("top")
top.set_xticks([np.mean([p for p, _, _ in sas_feats[key]]) / GHZ for key in GROUP_LABELS], list(GROUP_LABELS.values()),
               fontsize=figstyle.LEGEND_SIZE)
top.tick_params(length=0, pad=1)
ax.set(xlabel=figstyle.DETUNING_LABEL, ylabel="probe transmission $T$", ylim=TRANSMISSION_YLIM)
fig.legend(loc="outside lower center", ncols=2)
plt.show()
```

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-sas-zooms
    caption: |
      Each Doppler group of {numref}`fig-sas-spectrum` zoomed, with the pump off and on, for
      the closed V atom and the open atom: dashed lines are the F → F′ dips, dotted lines the
      crossovers (co).
---
fig = plt.figure(figsize=figstyle.TALL_FIGSIZE, layout="constrained")
panels = fig.subfigures()  # its supxlabel sits above the legend outside the figure bottom
axes = panels.subplots(2, 2, sharey=True)
for ax_z, key in zip(axes.ravel(), GROUP_LABELS, strict=True):
    feats = sas_feats[key]
    window = (feats[0][0] - SAS_ZOOM_MARGIN, feats[-1][0] + SAS_ZOOM_MARGIN)
    zoom = (window[0] <= full) & (full <= window[1])
    ax_z.plot(full[zoom] / GHZ, probe_transmission(full_profile[zoom], scale), color=figstyle.GUIDE_COLOUR,
              lw=SAS_LINE_LW, label="pump off (Doppler profile)")
    ax_z.plot(full[zoom] / GHZ, probe_transmission(full_profile[zoom] - closed_change[zoom], scale),
              color=figstyle.PROBE_COLOUR, ls="--", lw=SAS_LINE_LW, label="pump on, closed V atom")
    ax_z.plot(full[zoom] / GHZ, probe_transmission(full_profile[zoom] - open_change[zoom], scale),
              color=figstyle.PROBE_COLOUR, lw=SAS_LINE_LW, label="pump on, open atom")
    mark_transitions(ax_z, [p / GHZ for p, _, _ in feats], [label for _, label, _ in feats],
                     [CROSSOVER_STYLE if crossover else figstyle.TRANSITION_STYLE for _, _, crossover in feats],
                     GROUP_LABELS[key])
    mark_references(ax_z, SAS_ORIGIN, window)
for ax_z in axes[:, 0]:
    ax_z.set_ylabel("probe transmission $T$")
panels.supxlabel(figstyle.DETUNING_LABEL, fontsize=plt.rcParams["axes.labelsize"])
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles[:3], labels[:3], loc="outside lower center", ncols=3)
plt.show()
```

```{code-cell} python
:tags: [remove-input]
from alkalichi.constants import HZ_PER_MHZ

doppler = {name: doppler_width(name, SAS_TEMPERATURE) for name in ISOTOPES}
transit = {name: float(open_atom(name)[1].transit) for name in ISOTOPES}
sas_params = [
    ("cell temperature", f"{SAS_TEMPERATURE - ZERO_CELSIUS:.0f} °C"),
    ("Doppler width $u/\\lambda$ (⁸⁵Rb, ⁸⁷Rb)", f"{doppler['Rb85'] / HZ_PER_MHZ:.0f} MHz, {doppler['Rb87'] / HZ_PER_MHZ:.0f} MHz"),
    ("pump saturation $s$", f"{SAS_SATURATION}"),
    ("beam waist $w$ (1/e² intensity radius)", f"{SAS_WAIST * 1e3:.0f} mm"),
    ("transit rate $\\Gamma_t$ (⁸⁵Rb, ⁸⁷Rb)", f"{transit['Rb85']:,.0f} s⁻¹, {transit['Rb87']:,.0f} s⁻¹"),
    ("peak optical depth $d$, pump off", f"{SAS_OPTICAL_DEPTH}"),
    ("natural half width $\\nu_h = \\Gamma/4\\pi$", f"{SAS_HALF_WIDTH / HZ_PER_MHZ:.2f} MHz"),
    ("natural abundance $\\eta$ (⁸⁵Rb, ⁸⁷Rb)", f"{ISOTOPES['Rb85'].abundance:.2%}, {ISOTOPES['Rb87'].abundance:.2%}"),
]
Markdown("| SAS model parameter | value |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in sas_params))
```

{numref}`fig-sas-spectrum` spans the four Doppler-broadened groups of natural Rb, one per ground
hyperfine level, with the named references and a dashed line at each F → F′ transition;
{numref}`fig-sas-zooms` zooms on each group, with the pump off (grey, the Doppler profile) and on,
for the closed V atom (dashed) and the open atom (solid). Each dashed or dotted line is a
Doppler-free transmission peak, the dip of an F → F′ transition (F′) or a crossover (co),
at the frequency given by the constants: within 0.1 MHz in the closed V atom, while in the
open atom the broader features pull each other by up to 0.93 MHz (⁸⁵Rb F = 2, where
F′ = 1 and F′ = 2 are 29 MHz apart) and the named references by under 0.05 MHz. `F2_F3p`
is the ⁸⁷Rb F = 2 → F′ = 3 dip, `Rb85_co` the ⁸⁵Rb F = 3 crossover between F′ = 2 and
F′ = 3, and `D2_centroid`, the ⁸⁷Rb line without its hyperfine structure, falls between the
groups, where the cell barely absorbs.

The table gives, for ⁸⁷Rb, the fraction $(A_0 - A)/A_0$ of the probe absorption the pump
removes at each feature frequency, which also counts the broad background the pumping
removes around it. In the closed V atom the cycling transitions F = 2 → F′ = 3 of ⁸⁷Rb and
F = 3 → F′ = 4 of ⁸⁵Rb give the strongest feature of their group. Opening the atom leaves
the ⁸⁷Rb cycling dip unchanged within 0.1 % and changes the ⁸⁵Rb one by 3.4 %, and deepens every feature that a
non-cycling transition pumps: the ⁸⁷Rb Lamb dips by factors 4.0 to 22, the crossovers by
4.2 to 29. The largest factors go to F = 2 → F′ = 1 and its crossovers, the weakest
transition of the closed atom ($S_{FF'}$ = 1/20), whose excited atoms fall into F = 1 with
the probability 5/6. The strongest ⁸⁷Rb F = 2 feature is now the co 2′,3′ crossover, where
the probe on the cycling transition reads the atoms the pump on F′ = 2 has removed. The
cycling F = 1 → F′ = 0 of ⁸⁷Rb, 72 MHz from the open F′ = 1, gains 40 % from the pumping of
its neighbours.

```{code-cell} python
:tags: [remove-input]
TABLE_GROUPS = (("Rb87", 2), ("Rb87", 1))  # ground levels of the depth table


def removed_fraction(position, differences):
    """(A_0 - A) / A_0 at the PUMP_STEP node nearest position (Hz from SAS_ORIGIN), for the pump differences D_i on sas_lattice."""
    node = PUMP_STEP * round(position / PUMP_STEP)
    _, profile, change = probe_terms((node, node), PUMP_STEP, sas_rows, sas_lattice, differences, SAS_TEMPERATURE)
    return change[0] / profile[0]


removed = {model: {key: {label: removed_fraction(position, differences) for position, label, _ in feats}
                   for key, feats in sas_feats.items()}
           for model, differences in (("closed", sas_closed), ("open", sas_open))}
table = [f"| {GROUP_LABELS[key]}, {label} | {removed['closed'][key][label]:.3f} | {removed['open'][key][label]:.3f} "
         f"| {removed['open'][key][label] / removed['closed'][key][label]:.1f} |"
         for key in TABLE_GROUPS for _, label, _ in sas_feats[key]]
Markdown("| feature | $(A_0 - A)/A_0$, closed V atom | open atom | open / closed |\n|---|---|---|---|\n" + "\n".join(table))
```

```{code-cell} python
:tags: [remove-cell]
SAS_CHECK_HALF_SPAN = 2.0e6  # Hz; search window around each expected feature
SAS_CHECK_STEP = PUMP_STEP  # Hz; laser step of the search window
SAS_POSITION_TOL = 0.1e6  # Hz; measured worst offset 89 kHz (⁸⁵Rb F = 2 -> F' = 1), from the power-broadened tails of the features 15 MHz away; a 50 kHz step moves it by 80 Hz
SAS_REFERENCE_TOL = 1.0  # Hz; float64 resolution of the reference frequencies is 0.06 Hz
OPEN_POSITION_TOL = 1.0e6  # Hz; open atom, measured worst offset 0.93 MHz (⁸⁵Rb F = 2 -> F' = 1), as quoted in the text
QUOTED_OPEN_OFFSET = "0.93"  # MHz, worst open-atom offset, as quoted in the text
OPEN_REFERENCE_TOL = 0.05e6  # Hz; open-atom offset of the named references, as quoted in the text; measured 44 kHz (Rb85_co)
RATE_CHECK_SATURATION = 1e-2  # s of the rate-equation check, as quoted in the text
RATE_CHECK_TOL = 1e-2  # relative, hole at v = 0 against rate_equation_holes, every row, as quoted in the text; measured 6.8e-3 (⁸⁷Rb F = 2 -> F' = 3), 7.0e-4 at s = 1e-3
BROADENING_MAX = 1.3e-2  # relative excess of gamma_perp and Gamma_1 over the natural widths, as quoted in the text; measured 1.24e-2
QUOTED_GAMMA_RATIO = "167"  # Gamma / Gamma_t of ⁸⁷Rb at SAS_WAIST, as quoted in the text
QUOTED_PUMPING_S, QUOTED_CLOSED_S = "0.048", "2"  # pumping and closed saturation s of ⁸⁷Rb F = 2 -> F' = 2, as quoted in the text
QUOTED_WEAKER = ("42", "70")  # [1 + (1 - b) Gamma / Gamma_t] / 2 of ⁸⁷Rb F = 2 -> F' = 2 and F' = 1, as quoted in the text
QUOTED_S_F1, QUOTED_B_F1 = 1 / 20, 5 / 6  # S_FF' and b_F'F of ⁸⁷Rb F = 2 -> F' = 1, as quoted in the text
FRACTION_TOL = 1e-12  # absolute, float64 rounding of S_FF' and b_F'F
CYCLING_87_TOL = 1e-3  # |open / closed - 1| of the ⁸⁷Rb F = 2 -> F' = 3 dip, "within 0.1 %" in the text; measured 8e-4
QUOTED_CYCLING_85 = "3.4"  # %, |open / closed - 1| of the ⁸⁵Rb F = 3 -> F' = 4 dip, as quoted in the text
QUOTED_DIP_GROWTH = ("4.0", "22")  # range of open / closed over the non-cycling ⁸⁷Rb dips, as quoted in the text
QUOTED_CROSSOVER_GROWTH = ("4.2", "29")  # range of open / closed over the ⁸⁷Rb crossovers, as quoted in the text
QUOTED_F0_GAIN, QUOTED_F0_SPACING = "40", "72"  # % gain of ⁸⁷Rb F = 1 -> F' = 0, and MHz to F' = 1, as quoted in the text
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
    """Frequency (Hz) of the largest A_0 - A near position, by a parabola through the top three nodes."""
    span = (PUMP_STEP * math.floor((position - SAS_CHECK_HALF_SPAN) / PUMP_STEP), position + SAS_CHECK_HALF_SPAN)
    grid, _, signal = probe_terms(span, SAS_CHECK_STEP, rows, lattice, differences, SAS_TEMPERATURE)
    top = int(np.argmax(signal))
    assert 0 < top < grid.size - 1, f"no Doppler-free peak within {SAS_CHECK_HALF_SPAN} Hz of {position} Hz"
    left, centre, right = signal[top - 1 : top + 2]
    return grid[top] + 0.5 * SAS_CHECK_STEP * (left - right) / (left - 2 * centre + right)


def growth_range(feats):
    """(min, max) of the open / closed removed fractions over feats, (group key, feature label) pairs."""
    ratios = [removed["open"][key][label] / removed["closed"][key][label] for key, label in feats]
    return min(ratios), max(ratios)


limit_differences = closed_differences(sas_rows, SAS_LIMIT_SATURATION, sas_lattice)
limit_error, open_offsets = 0.0, {}
for key, feats in sas_feats.items():
    for position, label, _ in feats:
        peak = doppler_free_peak(position, sas_rows, sas_lattice, sas_closed)
        assert abs(peak - position) < SAS_POSITION_TOL, f"{label}: Doppler-free peak {peak - position:.0f} Hz from the constants"
        open_offsets[key, label] = doppler_free_peak(position, sas_rows, sas_lattice, sas_open) - position
        node = PUMP_STEP * round(position / PUMP_STEP)
        exact = probe_terms((node, node), SAS_CHECK_STEP, sas_rows, sas_lattice, limit_differences, SAS_TEMPERATURE)[2]
        first = SAS_LIMIT_SATURATION * first_order_change(np.array([node]), sas_rows, SAS_TEMPERATURE)
        limit_error = max(limit_error, abs(exact[0] / first[0] - 1))
assert limit_error < SAS_LIMIT_TOL * SAS_LIMIT_SATURATION, limit_error
worst_open = max(abs(offset) for offset in open_offsets.values())
assert worst_open < OPEN_POSITION_TOL and f"{worst_open / HZ_PER_MHZ:.2f}" == QUOTED_OPEN_OFFSET, open_offsets
assert max(abs(open_offsets[("Rb87", 2), "F′=3"]), abs(open_offsets[("Rb85", 3), "co 2′,3′"])) < OPEN_REFERENCE_TOL
crossover_85 = next(p for p, label, _ in sas_feats[("Rb85", 3)] if label == "co 2′,3′")
assert abs(crossover_85 - (DETUNING_REFERENCES["Rb85_co"].frequency - SAS_ORIGIN)) < SAS_REFERENCE_TOL
assert abs(next(p for p, label, _ in sas_feats[("Rb87", 2)] if label == "F′=3")) < SAS_REFERENCE_TOL

for key, cycling, open_strongest in ((("Rb87", 2), "F′=3", "co 2′,3′"), (("Rb85", 3), "F′=4", "co 3′,4′")):
    assert max(removed["closed"][key], key=removed["closed"][key].get) == cycling, removed["closed"][key]
    assert max(removed["open"][key], key=removed["open"][key].get) == open_strongest, removed["open"][key]
cycling_ratio = {key: removed["open"][key][label] / removed["closed"][key][label] for key, label in ((("Rb87", 2), "F′=3"), (("Rb85", 3), "F′=4"))}
assert abs(cycling_ratio[("Rb87", 2)] - 1) < CYCLING_87_TOL and f"{abs(cycling_ratio[('Rb85', 3)] - 1):.1%}" == f"{QUOTED_CYCLING_85}%"
open_dips = [(row[:2], f"F′={row[2]}") for row in sas_rows if row[0] == "Rb87" and branching_ratio(*row[:3]) < 1 - FRACTION_TOL]
dip_growth = growth_range(open_dips)
assert [f"{dip_growth[0]:.1f}", f"{dip_growth[1]:.0f}"] == list(QUOTED_DIP_GROWTH), dip_growth
crossover_growth = growth_range([(key, label) for key in TABLE_GROUPS for _, label, crossover in sas_feats[key] if crossover])
assert [f"{crossover_growth[0]:.1f}", f"{crossover_growth[1]:.0f}"] == list(QUOTED_CROSSOVER_GROWTH), crossover_growth
ranked = sorted(removed["open"][("Rb87", 2)], key=lambda label: removed["open"][("Rb87", 2)][label] / removed["closed"][("Rb87", 2)][label])
assert set(ranked[-3:]) == {"F′=1", "co 1′,2′", "co 1′,3′"}, ranked
f1_row = next(row for row in sas_rows if row[:3] == ("Rb87", 2, 1))
assert abs(f1_row[5] - QUOTED_S_F1) < FRACTION_TOL and abs(1 - branching_ratio(*f1_row[:3]) - QUOTED_B_F1) < FRACTION_TOL
f0_gain = removed["open"][("Rb87", 1)]["F′=0"] / removed["closed"][("Rb87", 1)]["F′=0"] - 1
f0_spacing = next(row[3] for row in sas_rows if row[:3] == ("Rb87", 1, 1)) - next(row[3] for row in sas_rows if row[:3] == ("Rb87", 1, 0))
assert f"{f0_gain:.0%}" == f"{QUOTED_F0_GAIN}%" and f"{f0_spacing / HZ_PER_MHZ:.0f}" == QUOTED_F0_SPACING, (f0_gain, f0_spacing)

rates_87 = open_atom("Rb87")[1]
gamma_87 = ISOTOPES["Rb87"].lines[SAS_LINE].decay_rate
assert f"{gamma_87 / float(rates_87.transit):.0f}" == QUOTED_GAMMA_RATIO
for name in ISOTOPES:
    rates = open_atom(name)[1]
    gamma = ISOTOPES[name].lines[SAS_LINE].decay_rate
    assert (float(rates.self_broadening) + 2 * float(rates.transit)) / gamma < BROADENING_MAX  # gamma_perp / (Gamma / 2) - 1
    assert float(rates.transit) / gamma < BROADENING_MAX  # Gamma_1 / Gamma - 1
f2_row = next(row for row in sas_rows if row[:3] == ("Rb87", 2, 2))
pumping_s = float(rates_87.transit) / ((1 - branching_ratio(*f2_row[:3])) * f2_row[5] * gamma_87)
assert f"{pumping_s:.3f}" == QUOTED_PUMPING_S and f"{1 / (2 * f2_row[5]):.0f}" == QUOTED_CLOSED_S
weaker = [(1 + (1 - branching_ratio(*row[:3])) * gamma_87 / float(rates_87.transit)) / 2 for row in (f2_row, f1_row)]
assert [f"{x:.0f}" for x in weaker] == list(QUOTED_WEAKER), weaker

rate_error = 0.0
for name, f in {row[:2] for row in sas_rows}:
    rows = [row for row in sas_rows if row[:2] == (name, f)]
    resonances = np.array([row[3] for row in rows])  # class v = 0, each on its resonance
    exact = 1 - np.diag(open_differences(rows, RATE_CHECK_SATURATION, resonances))
    rates = open_atom(name)[1]
    approx = np.array([rate_equation_holes(rows, RATE_CHECK_SATURATION, rates, nu)[k] for k, nu in enumerate(resonances)])
    rate_error = max(rate_error, np.max(np.abs(approx / exact - 1)))
assert rate_error < RATE_CHECK_TOL, rate_error

first_order_hole = (N_GROUND + N_EXCITED) * SAS_SATURATION * np.array([row[5] for row in sas_rows])  # 2 s S_i
holes = 1.0 - np.diag(closed_differences(sas_rows, SAS_SATURATION, np.array([row[3] for row in sas_rows])))  # class v = 0, each on its resonance
assert np.max(np.abs(holes - first_order_hole / (1 + first_order_hole))) < HOLE_TOL
cycling_87 = next(i for i, row in enumerate(sas_rows) if row[:3] == ("Rb87", 2, 3))
assert f"{holes[cycling_87]:.2f}" == QUOTED_HOLE and f"{first_order_hole[cycling_87]:.2f}" == QUOTED_FIRST_ORDER
for name in ISOTOPES:
    rows = [row for row in sas_rows if row[0] == name]
    separation = min(abs(probe[3] - pump[3]) for probe in rows for pump in rows if probe[1] != pump[1])
    assert math.exp(-((separation / 2 / doppler_width(name, SAS_TEMPERATURE)) ** 2)) < LAMBDA_WEIGHT_MAX
```

