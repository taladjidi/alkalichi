---
file_format: mystnb
kernelspec:
  name: python3
---

# The physical system

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt
import numpy as np

from alkalichi.constants import DETUNING_REFERENCES

%config InlineBackend.figure_formats = ["svg"]
plt.style.use("tableau-colorblind10")
plt.rcParams.update({"figure.facecolor": "white", "figure.figsize": (6.4, 3.6)})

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

A continuous laser beam crosses a glass cell filled with an isotopically pure ⁸⁷Rb
vapour. The laser is tuned a few GHz away from the D2 line (5²S₁/₂ → 5²P₃/₂, 780 nm),
so the vapour is mostly transparent but has a large refractive index that depends on the
light intensity. That intensity dependence is what makes the light behave as a fluid in
these experiments ([Aladjidi 2023, ch. 1](https://theses.hal.science/tel-04391272/document#page=14)), and
it is what alkalichi computes.

The reference regime used throughout these pages is a 20 cm cell
at 150 °C, a Gaussian beam of waist $w = 2.23$ mm (1/e² intensity radius), linear
polarisation, no applied magnetic field, and a laser detuned by −2 to −5 GHz from the
F = 2 → F′ = 3 transition.

## Levels

The ground state 5²S₁/₂ has two hyperfine levels, F = 1 and F = 2. The D2 excited state
5²P₃/₂ has four, F′ = 0 to 3, and the D1 excited state 5²P₁/₂ has two, F′ = 1 and 2.
The diagrams follow Steck's
[Rb87 Fig. 2 (D2)](https://steck.us/alkalidata/rubidium87numbers.pdf#page=26),
[Rb85 Fig. 2 (D2)](https://steck.us/alkalidata/rubidium85numbers.pdf#page=25) and
[Rb87 Fig. 3 (D1)](https://steck.us/alkalidata/rubidium87numbers.pdf#page=27), redrawn from the
constants in {mod}`alkalichi.constants`: the levels are to scale within each manifold, but
not between manifolds, and the optical gap is not to scale. The arrows give the splittings
between neighbouring levels, and the D lines their vacuum wavelength and centroid
frequency (Table 3 and 4 of [Rb87](https://steck.us/alkalidata/rubidium87numbers.pdf#page=18)
and [Rb85](https://steck.us/alkalidata/rubidium85numbers.pdf#page=17)).
alkalichi solves the ⁸⁷Rb D2 line; the ⁸⁵Rb D2 levels give half of the
[saturated-absorption spectrum](#saturated-absorption-spectrum) below, and D1 is shown for
comparison.

```{code-cell} python
:tags: [remove-input]
from alkalichi.constants import ISOTOPES, SPEED_OF_LIGHT

NM_PER_M = 1e9  # nm per m
THZ = 1e12  # Hz per THz
MHZ_PER_GHZ = 1e3  # MHz per GHz
TERM_X, STUB_START = 0.5, 0.6  # diagram x: right end of the term label, start of the centroid stub
STUB, FAN, LEVEL_END = 2.2, 3.4, 8.0  # diagram x: centroid stub end, fan end, level end
ARROW_X, SPLIT_X = 1.4, 7.2  # diagram x of the optical arrow and of the splitting arrows
TEXT_PAD, ARROW_TEXT_PAD = 0.1, 0.15  # diagram x between a line and its text
GROUND_Y, GROUND_HEIGHT = 1.4, 2.6  # diagram y of the ground centroid, and its manifold span
EXCITED_Y = 7.6  # diagram y of the excited centroid
EXCITED_HEIGHT = {"D2": 2.8, "D1": 1.6}  # diagram span of each excited manifold
DIAGRAM_XLIM, DIAGRAM_YLIM = (-1.6, 9.6), (-0.4, 9.4)  # diagram units
MIN_LABEL_GAP = 0.45  # diagram y; a splitting label goes below the pair when their gap is smaller
LABEL_DROP = 0.3  # diagram y below the lower level for such a label
CENTROID_LW, FAN_LW, LEVEL_LW, SPLIT_LW, OPTICAL_LW = 1.0, 0.6, 1.8, 0.7, 1.4  # pt
FAN_COLOUR = "0.6"  # grey of the centroid-to-level fan
TERM_SIZE, LEVEL_LABEL_SIZE, SPLIT_LABEL_SIZE = 11, 9, 8  # pt
TERMS = {"D2": "5²P₃/₂", "D1": "5²P₁/₂"}
ISOTOPE_LABELS = {"Rb87": "⁸⁷Rb", "Rb85": "⁸⁵Rb"}
LINE_COLOURS = {"D2": "C5", "D1": "C0"}
LEVEL_PANELS = (("Rb87", "D2"), ("Rb85", "D2"), ("Rb87", "D1"))  # (isotope, line) per panel


def level_heights(shifts, centre, height):
    """Diagram y of each level: its shift in MHz scaled so that the manifold spans height."""
    span = max(shifts.values()) - min(shifts.values())
    return {f: centre + height * shift / span for f, shift in shifts.items()}


def splitting_text(mhz):
    """Splitting in MHz written in MHz, or in GHz above 1 GHz."""
    return f"{mhz / MHZ_PER_GHZ:.4f} GHz" if mhz > MHZ_PER_GHZ else f"{mhz:.1f} MHz"


def draw_manifold(ax, term, shifts, centre, height, prime):
    """Draws a centroid stub, its fan to the hyperfine levels, F labels and splitting arrows."""
    heights = level_heights(shifts, centre, height)
    ax.hlines(centre, STUB_START, STUB, color="k", lw=CENTROID_LW)
    ax.text(TERM_X, centre, term, ha="right", va="center", fontsize=TERM_SIZE)
    for f, y in heights.items():
        ax.plot([STUB, FAN], [centre, y], color=FAN_COLOUR, lw=FAN_LW)
        ax.hlines(y, FAN, LEVEL_END, color="k", lw=LEVEL_LW)
        ax.text(LEVEL_END + TEXT_PAD, y, f"F{prime} = {f}", va="center", fontsize=LEVEL_LABEL_SIZE)
    ordered = sorted(heights, key=heights.get)
    for lo, hi in zip(ordered, ordered[1:]):
        ax.annotate("", (SPLIT_X, heights[hi]), (SPLIT_X, heights[lo]),
                    arrowprops={"arrowstyle": "<->", "lw": SPLIT_LW, "shrinkA": 0, "shrinkB": 0})
        gap = heights[hi] - heights[lo]
        y = 0.5 * (heights[lo] + heights[hi]) if gap > MIN_LABEL_GAP else heights[lo] - LABEL_DROP
        ax.text(SPLIT_X - TEXT_PAD, y, splitting_text(shifts[hi] - shifts[lo]), ha="right", va="center",
                fontsize=SPLIT_LABEL_SIZE)


def draw_line(ax, isotope_name, name):
    """Draws one D line of one isotope: ground and excited manifolds and the optical arrow between centroids."""
    isotope = ISOTOPES[isotope_name]
    data = isotope.lines[name]
    draw_manifold(ax, "5²S₁/₂", isotope.ground_shift, GROUND_Y, GROUND_HEIGHT, "")
    draw_manifold(ax, TERMS[name], data.excited_shift, EXCITED_Y, EXCITED_HEIGHT[name], "′")
    colour = LINE_COLOURS[name]
    ax.annotate("", (ARROW_X, EXCITED_Y), (ARROW_X, GROUND_Y),
                arrowprops={"arrowstyle": "-|>", "lw": OPTICAL_LW, "color": colour, "shrinkA": 0, "shrinkB": 0})
    wavelength = SPEED_OF_LIGHT / data.frequency * NM_PER_M
    ax.text(ARROW_X + ARROW_TEXT_PAD, 0.5 * (GROUND_Y + EXCITED_Y),
            f"{name}\n{wavelength:.6f} nm\n{data.frequency / THZ:.7f} THz", va="center", fontsize=SPLIT_LABEL_SIZE,
            color=colour)
    ax.set(xlim=DIAGRAM_XLIM, ylim=DIAGRAM_YLIM, title=f"{ISOTOPE_LABELS[isotope_name]} {name}")
    ax.axis("off")


fig, axes = plt.subplots(1, 3, figsize=(10.0, 4.8), layout="constrained")
for ax, (isotope_name, name) in zip(axes, LEVEL_PANELS, strict=True):
    draw_line(ax, isotope_name, name)
plt.show()
```

alkalichi keeps every Zeeman sublevel $m_F$ of the eight D2 hyperfine levels.
Linearly polarised light along the quantisation axis drives only $\Delta m_F = 0$
transitions, and with no magnetic field the atoms never leave the set of coherences with
$m_e - m_g = 0$; the solver keeps only that sector, 106 real unknowns instead of 576
(see {doc}`obe`).

## Light–atom coupling

The laser field $E = \tfrac12\mathcal{E}e^{-i\omega_L t} + \mathrm{c.c.}$, of intensity
$I = c\varepsilon_0\mathcal{E}^2/2$, couples the ground and excited levels with the Rabi
frequency
({func}`~alkalichi.susceptibility.rabi_frequency`)

$$
\Omega = \frac{d\,\mathcal{E}}{\hbar} = \frac{d}{\hbar}\sqrt{\frac{2I}{c\varepsilon_0}},
\qquad d = \langle J\|er\|J'\rangle,
$$

with $d$ the reduced dipole of the D2 line
([Steck Table 7](https://steck.us/alkalidata/rubidium87numbers.pdf#page=20)). In the frame
rotating at $\omega_L$, an atom moving at velocity $v$ along the beam has the Hamiltonian

$$
H = \sum_j \hbar\omega_j\,|j\rangle\langle j| - \hbar(\Delta - kv)\,P_e
- \frac{\hbar\Omega}{2}\,D_\pi ,
$$

where $\omega_j$ is the shift of level $j$ from its manifold centroid (Steck
[Fig. 2](https://steck.us/alkalidata/rubidium87numbers.pdf#page=26) and
[Fig. 3](https://steck.us/alkalidata/rubidium87numbers.pdf#page=27)), $\Delta = \omega_L - \omega_0$ is the laser detuning from the D2
centroid $\omega_0$ ({func}`~alkalichi.susceptibility.core_detuning`), $k = 2\pi/\lambda$,
$P_e$ projects on the excited levels, and $D_\pi$ holds the $\pi$ dipole matrix elements
in units of $d$. Averaged over $m_F$, $|(D_\pi)_{ge}|^2 = S_{FF'}/3$, with $S_{FF'}$ the
relative hyperfine strength factors of
[Steck Table 8](https://steck.us/alkalidata/rubidium87numbers.pdf#page=20). The density
matrix $\rho$ of each velocity class is the steady state of the optical Bloch equations,

$$
\frac{\mathrm{d}\rho}{\mathrm{d}t} = -\frac{i}{\hbar}[H, \rho] + \mathcal{R}[\rho] = 0,
\qquad \operatorname{Tr}\rho = 1,
$$

where $\mathcal{R}$ collects spontaneous emission at the natural rate $\Gamma$,
self-broadening $\Gamma_\mathrm{self}$, transit $\Gamma_t$ and spin exchange
$R_\mathrm{SE}$; {doc}`obe` writes each term. The optical coherences $\rho_{eg}$ give the
susceptibility, averaged over the Doppler weights $w_v$ of the Maxwell–Boltzmann
velocity distribution ({doc}`susceptibility`, {doc}`doppler`):

$$
\chi(I) = \frac{2Nd^2}{\varepsilon_0\hbar}\sum_v w_v\,
\frac{\sum_{g,e} (D_\pi)_{ge}\,\rho^{(v)}_{eg}(I)}{\Omega(I)},
\qquad n \simeq 1 + \tfrac12\operatorname{Re}\chi, \qquad \alpha = k\operatorname{Im}\chi,
$$

with $N$ the atomic density, $n$ the refractive index and $\alpha$ the intensity
absorption coefficient. In a weak field the ground levels keep their thermal populations
$\rho^\mathrm{th}_{gg}$ (1/8 per ground sublevel), and $\chi$ reduces to one complex
Lorentzian per transition and velocity class, a sum of Voigt profiles once averaged over $v$:

$$
\chi(0) = \frac{Nd^2}{\varepsilon_0\hbar}\sum_v w_v \sum_{g,e}
\frac{\rho^\mathrm{th}_{gg}\,(D_\pi)_{ge}^2}{\omega_e - \omega_g - \Delta + kv - i\gamma_\perp},
\qquad \gamma_\perp = \frac{\Gamma + \Gamma_\mathrm{self}}{2} + \Gamma_t .
$$

Each transition absorbs when the Doppler-shifted detuning $\Delta - kv$ equals its
offset $\omega_e - \omega_g$; the figure at the end of this page compares this weak-field
$\chi$ with and without the velocity average.

## The rates that matter

The vapour density, the line widths and the relaxation rates set every scale of the
problem. This table is computed by {func}`alkalichi.susceptibility.collision_rates` for
the reference regime.

```{code-cell} python
:tags: [remove-input]
from IPython.display import Markdown

from alkalichi.susceptibility import collision_rates
from alkalichi.table import production_basis

basis = production_basis()
temperature, waist = 273.15 + 150.0, 2.23e-3
rates = collision_rates(basis, "D2", temperature, waist)
gamma = basis.decay_rate["D2"]
two_pi = 2 * np.pi
rows = [
    ("atomic density $N$", f"{float(rates.density):.3e} m⁻³",
     "[Steck eq. (1)](https://steck.us/alkalidata/rubidium87numbers.pdf), Alcock vapour pressure"),
    ("natural width $\\Gamma/2\\pi$", f"{gamma / two_pi / 1e6:.3f} MHz",
     "[Steck Table 3](https://steck.us/alkalidata/rubidium87numbers.pdf)"),
    ("self-broadening $\\Gamma_\\mathrm{self}/2\\pi$", f"{float(rates.self_broadening) / two_pi / 1e6:.2f} MHz",
     "[Weller et al. 2011, eq. (3)](https://arxiv.org/abs/1107.3092)"),
    ("Doppler width $ku/2\\pi$", f"{float(rates.doppler_width) / two_pi / 1e6:.1f} MHz",
     "$u = \\sqrt{2k_BT/m}$, most probable speed"),
    ("transit rate $\\Gamma_t$", f"{float(rates.transit):.3e} s⁻¹",
     "[Sagle et al. 1996, eq. (8)](https://doi.org/10.1088/0953-4075/29/12/023)"),
    ("spin-exchange rate $R_\\mathrm{SE}$", f"{float(rates.ground_relaxation):.3e} s⁻¹",
     "[Shuker et al. 2008, §IV.A](https://arxiv.org/abs/0807.3110)"),
]
table = "| quantity | value | source |\n|---|---|---|\n"
table += "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rows)
Markdown(table)
```

Three groups of time scales appear. The optical coherences decay in tens of
nanoseconds: resonant collisions with other Rb atoms (self-broadening) make the homogeneous
width 2.7 times the natural width. The Doppler width is much larger still, so the velocity average
matters. The ground-state populations, in contrast, relax only by atoms leaving the beam
(transit) and by spin-exchange collisions, both around $10^5$ s⁻¹: the ground state has
a long memory, and even a weak beam pumps it. This separation drives all the nonlinear
behaviour (see {doc}`obe` and {doc}`susceptibility`).

### Density

alkalichi takes the saturated vapour pressure $P_v$ from
[Steck eq. (1)](https://steck.us/alkalidata/rubidium87numbers.pdf#page=3) (§2, the Alcock
form, quoted to ±5 % over 298–550 K), with separate solid and liquid branches. The
branches do not meet: at the melting point, 39.30 °C, the solid branch is 3.4 % below the
liquid one, a step within the ±5 % accuracy of the fit:

$$
\log_{10}\frac{P_v}{\mathrm{torr}} = 2.881 + 4.857 - \frac{4215\ \mathrm{K}}{T}\ \ \text{(solid)},
\qquad
\log_{10}\frac{P_v}{\mathrm{torr}} = 2.881 + 4.312 - \frac{4040\ \mathrm{K}}{T}\ \ \text{(liquid)},
$$

and the ideal-gas law $N = P_v/(k_BT)$ ({func}`~alkalichi.rates.vapour_pressure`,
{func}`~alkalichi.rates.number_density`). The thesis uses a different form, eq. (3.21) in
[§3.3.1](https://theses.hal.science/tel-04391272/document#page=76),

$$
\log_{10}\frac{P_v}{\mathrm{torr}} = 15.88253 - \frac{4529.635\ \mathrm{K}}{T}
+ 0.00058663\,\frac{T}{\mathrm{K}} - 2.99138\log_{10}\frac{T}{\mathrm{K}},
$$

converted at 133.23 Pa per torr and with the same $N = P_v/(k_BT)$. It gives a lower
density over the whole range of hot-vapour experiments. The figure starts at 25 °C, the
lower end of Steck's validity range:

```{code-cell} python
:tags: [remove-input]
from alkalichi.constants import BOLTZMANN, MELTING_POINT, TORR
from alkalichi.rates import number_density, vapour_pressure

ZERO_CELSIUS = 273.15  # K
THESIS_PA_PER_TORR = 133.23  # Pa per torr, as written in thesis eq. (3.21)
THESIS_A, THESIS_B, THESIS_C, THESIS_D = 15.88253, 4529.635, 0.00058663, 2.99138  # thesis eq. (3.21); B in K, C in 1/K
CELSIUS_RANGE = (25.0, 200.0)  # °C; plotted range, from the 298 K floor of Steck eq. (1)
OPERATING_CELSIUS = 150.0  # °C; reference regime
MELTING_STEP_TEXT = 0.034  # solid / liquid branch step at the melting point, as quoted in the text
VALUE_BOX = (0.03, 0.97)  # axes fraction of the 150 °C density values


def thesis_pressure(t):
    """Vapour pressure of thesis eq. (3.21), Pa, at temperature t in K."""
    log_torr = THESIS_A - THESIS_B / t + THESIS_C * t - THESIS_D * np.log10(t)
    return THESIS_PA_PER_TORR * 10**log_torr


celsius = np.linspace(*CELSIUS_RANGE, 361)
kelvin = celsius + ZERO_CELSIUS
steck_p = np.asarray(vapour_pressure(kelvin))
thesis_p = thesis_pressure(kelvin)
steck_n = np.asarray(number_density(kelvin))
thesis_n = thesis_p / (BOLTZMANN * kelvin)
t_op = OPERATING_CELSIUS + ZERO_CELSIUS
n_op = {"Steck eq. (1)": float(number_density(t_op)), "thesis eq. (3.21)": float(thesis_pressure(t_op) / (BOLTZMANN * t_op))}
melting_step = 1.0 - float(vapour_pressure(np.nextafter(MELTING_POINT, 0.0)) / vapour_pressure(MELTING_POINT))
assert round(melting_step, 3) == MELTING_STEP_TEXT, melting_step

fig, (ax_p, ax_n) = plt.subplots(1, 2, figsize=(8.0, 3.6), layout="constrained")
for ax, steck, thesis in ((ax_p, steck_p, thesis_p), (ax_n, steck_n, thesis_n)):
    ax.semilogy(celsius, steck, label="Steck eq. (1), used by alkalichi")
    ax.semilogy(celsius, thesis, ls="--", label="thesis eq. (3.21)")
    ax.axvline(OPERATING_CELSIUS, color="k", ls=":", lw=1.0, label=f"operating point, {OPERATING_CELSIUS:.0f} °C")
    ax.axvline(MELTING_POINT - ZERO_CELSIUS, color="0.6", ls="-.", lw=0.8, label=f"melting point: Steck solid branch {melting_step:.1%} below liquid")
    ax.set_xlabel("temperature (°C)")
ax_p.set_ylabel("saturated vapour pressure (Pa)")
ax_p.secondary_yaxis("right", functions=(lambda p: p / TORR, lambda p: p * TORR)).set_ylabel("(torr)")
ax_n.set_ylabel("atomic density $N$ (m$^{-3}$)")
values = [f"$N$ at {OPERATING_CELSIUS:.0f} °C:"]
for i, (name, n) in enumerate(n_op.items()):
    ax_n.plot(OPERATING_CELSIUS, n, "o", color=f"C{i}", ms=4)
    values.append(f"{name.split()[0]}: {n:.2e} m⁻³")
ax_n.text(*VALUE_BOX, "\n".join(values), transform=ax_n.transAxes, va="top", fontsize=8)
handles, labels = ax_p.get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=2, fontsize="small")
plt.show()
steck_op, thesis_op = n_op.values()
print(f"at {OPERATING_CELSIUS:.0f} °C: Steck / thesis = {steck_op / thesis_op:.3f}; "
      f"over {CELSIUS_RANGE[0]:.0f}–{CELSIUS_RANGE[1]:.0f} °C the ratio runs from "
      f"{np.min(steck_n / thesis_n):.2f} to {np.max(steck_n / thesis_n):.2f}")
```

Steck's compilation is the more recent and documented source, so it is the one we use;
the difference rescales $\chi$, which is proportional to $N$.

## Detuning references

The literature measures the laser detuning from different points of the spectrum, and a
"−2 GHz" can mean three different frequencies. alkalichi always pairs a detuning with a
named reference from {data}`alkalichi.constants.DETUNING_REFERENCES`:

`F2_F3p` (default)
: the ⁸⁷Rb F = 2 → F′ = 3 transition, the reference used in these pages (the thesis quotes detunings from the ⁸⁵Rb crossover, [§3.3.3](https://theses.hal.science/tel-04391272/document#page=81), or the line barycentre, [appendix](https://theses.hal.science/tel-04391272/document#page=160); see {doc}`../how-to/detuning`);

`D2_centroid`
: the ⁸⁷Rb D2 line centroid ([Steck Table 3](https://steck.us/alkalidata/rubidium87numbers.pdf)),
  close to the "line barycentre" of the thesis appendix;

`Rb85_co`
: the ⁸⁵Rb F = 3 → F′ = 2/3 saturated-absorption crossover
  ([Steck, Rb85 D line data](https://steck.us/alkalidata/rubidium85numbers.pdf)), used
  as the reference in thesis [§3.3.3](https://theses.hal.science/tel-04391272/document#page=81) ("−2.2 GHz from the crossover").

### Saturated-absorption spectrum

In the lab these references are found on the saturated-absorption (SAS) spectrum of a
natural-Rb reference cell. A strong pump and a weak probe at the same frequency $\nu$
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
\qquad L(x) = \frac{\gamma^2}{x^2 + \gamma^2},
$$

where $i$ and $j$ run over the allowed D2 transitions F → F′ of both isotopes, at the
frequencies $\nu_i$ of {func}`~alkalichi.constants.transition_frequency`;
$S_i = S_{FF'}$ is the relative strength factor
([Steck Rb87](https://steck.us/alkalidata/rubidium87numbers.pdf#page=20) and
[Rb85](https://steck.us/alkalidata/rubidium85numbers.pdf#page=19) Table 8, computed by
{func}`~alkalichi.basis.reduced_f_ratio`); $p_i = \eta\,(2F + 1)/[2(2I + 1)]$ is the
fraction of Rb atoms in the ground level F, with $\eta$ the natural abundance of the
isotope ([Rb87](https://steck.us/alkalidata/rubidium87numbers.pdf#page=17) and
[Rb85](https://steck.us/alkalidata/rubidium85numbers.pdf#page=16) Table 2) and $I$ its
nuclear spin; $G(v)$ is the Maxwell–Boltzmann distribution of the isotope; and $\gamma$
is the natural half width $\Gamma/4\pi$. The pump on transition $j$ removes atoms from
its ground level and puts them in its excited level, so $c_{ij} = S_j\,(n_g + n_e)$,
where $n_g$ ($n_e$) is 1 if $i$ and $j$ are transitions of the same isotope that share
their ground (excited) level and 0 otherwise. For $i = j$, $c_{ii} = 2S_i$ is the
two-level saturation $1 - 2\rho_{ee}$. The model leaves out the optical pumping between
the two ground hyperfine levels, which changes the relative depths of dips and
crossovers in a real cell
([Smith & Hughes 2004](https://doi.org/10.1119/1.1652039)).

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
SAS_HALF_WIDTH = ISOTOPES["Rb87"].lines[SAS_LINE].decay_rate / (4 * math.pi)  # Hz; natural HWHM Gamma/4pi
SAS_MESH_POINTS = 4001  # Doppler nodes; Doppler-shift step 0.9 MHz at 298 K, under a third of SAS_HALF_WIDTH
SAS_ORIGIN = DETUNING_REFERENCES["F2_F3p"].frequency  # Hz; x axis origin
SAS_FULL_SPAN = (-1.2e9, 7.4e9)  # Hz from SAS_ORIGIN; all four Doppler groups
SAS_ZOOM_MARGIN = 0.07e9  # Hz; zoom window beyond the outermost feature of a group
SAS_FULL_POINTS = 10751  # frequency nodes of the full span, 0.8 MHz apart, so no dip is undersampled
SAS_ZOOM_POINTS = 1201  # frequency nodes of each zoom
SAS_CHUNK = 500  # frequency nodes per block of probe_absorption, to bound memory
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


def probe_absorption(frequency, rows, saturation, temperature):
    """A(nu) of the weak-saturation pump-probe model, at frequencies in Hz from SAS_ORIGIN."""
    total = np.zeros_like(frequency)
    for probe in rows:
        shift, weight = doppler_shifts(probe[0], temperature)
        pumps = [(pump_coupling(probe, pump), pump[3]) for pump in rows if pump_coupling(probe, pump) > 0.0]
        for start in range(0, frequency.size, SAS_CHUNK):
            nu = frequency[start : start + SAS_CHUNK, None]
            hole = sum(coupling * lorentzian(nu - centre + shift) for coupling, centre in pumps)
            probe_line = lorentzian(nu - probe[3] - shift)
            total[start : start + SAS_CHUNK] += probe[4] * probe[5] * (probe_line * (1.0 - saturation * hole)) @ weight
    return total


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
LEADER_TOP, LABEL_Y, GROUP_Y = 1.1, 1.22, 1.62  # normalised absorption: dashed line top, F' label, group label
LEADER_LW = 0.5  # pt; line from a dashed line to its fanned label

full = np.linspace(*SAS_FULL_SPAN, SAS_FULL_POINTS)
scale = probe_absorption(full, sas_rows, 0.0, SAS_TEMPERATURE).max()
fig = plt.figure(figsize=(7.2, 8.4), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=(1.0, 1.6))
ax = top.subplots()
ax.plot(full / GHZ, probe_absorption(full, sas_rows, SAS_SATURATION, SAS_TEMPERATURE) / scale, color="k", lw=0.8)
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
ax.set(xlabel="detuning from F2_F3p (GHz)", ylabel="probe absorption (norm.)", ylim=(0, GROUP_Y + 0.15))
top.legend(loc="outside lower center", ncols=3, fontsize="x-small")
axes = bottom.subplots(2, 2).ravel()
for ax_z, key in zip(axes, GROUP_LABELS, strict=True):
    feats = sas_feats[key]
    window = (feats[0][0] - SAS_ZOOM_MARGIN, feats[-1][0] + SAS_ZOOM_MARGIN)
    zoom = np.linspace(*window, SAS_ZOOM_POINTS)
    ax_z.plot(zoom / GHZ, probe_absorption(zoom, sas_rows, 0.0, SAS_TEMPERATURE) / scale, color="0.6", lw=0.8,
              label="pump off (Doppler profile)")
    ax_z.plot(zoom / GHZ, probe_absorption(zoom, sas_rows, SAS_SATURATION, SAS_TEMPERATURE) / scale, color="k",
              lw=0.8, label="pump on")
    mark_transitions(ax_z, [p / GHZ for p, _, _ in feats], [label for _, label, _ in feats],
                     [CROSSOVER_STYLE if crossover else TRANSITION_STYLE for _, _, crossover in feats])
    mark_references(ax_z, SAS_ORIGIN, window)
    ax_z.set_title(GROUP_LABELS[key], fontsize=9, loc="left")
    ax_z.tick_params(labelsize=7)
for ax_z in axes[2:]:
    ax_z.set_xlabel("detuning from F2_F3p (GHz)", fontsize=8)
for ax_z in axes[::2]:
    ax_z.set_ylabel("probe absorption (norm.)", fontsize=8)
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
    ("homogeneous half width $\\gamma = \\Gamma/4\\pi$", f"{SAS_HALF_WIDTH / HZ_PER_MHZ:.2f} MHz"),
    ("natural abundance $\\eta$ (⁸⁵Rb, ⁸⁷Rb)", f"{ISOTOPES['Rb85'].abundance:.2%}, {ISOTOPES['Rb87'].abundance:.2%}"),
]
Markdown("| SAS model parameter | value |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in sas_params))
```

The top panel spans the four Doppler-broadened groups of natural Rb, one per ground
hyperfine level, with the named references and a dashed line at each F → F′ transition;
the bottom panels zoom on each group, with the pump off (grey, the Doppler profile) and on
(black). Each dashed line is a Doppler-free dip (F′) or a crossover (co) at the frequency
given by the constants:
`F2_F3p` is the ⁸⁷Rb F = 2 → F′ = 3 dip, `Rb85_co` the ⁸⁵Rb F = 3 crossover between
F′ = 2 and F′ = 3, and `D2_centroid`, the ⁸⁷Rb line without its hyperfine structure, falls
between the groups, where the cell barely absorbs. The cycling
transitions F = 2 → F′ = 3 of ⁸⁷Rb and F = 3 → F′ = 4 of ⁸⁵Rb give the deepest feature of
their group, and a crossover can be deeper than a dip: in ⁸⁵Rb F = 3, the co 3′,4′
crossover is more than twice as deep as the F′ = 3 dip.

```{code-cell} python
:tags: [remove-cell]
SAS_CHECK_HALF_SPAN = 2.0e6  # Hz; search window around each expected feature
SAS_CHECK_POINTS = 401  # nodes, 10 kHz apart
SAS_POSITION_TOL = 50e3  # Hz; measured worst offset 39 kHz (⁸⁵Rb F = 2 -> F' = 1), from the Lorentzian tails of neighbours 15 MHz away
SAS_REFERENCE_TOL = 1.0  # Hz; float64 resolution of the reference frequencies is 0.06 Hz
CROSSOVER_DEPTH_RATIO = 2.0  # co 3',4' / F'=3 depth in ⁸⁵Rb F = 3, as quoted in the text


def doppler_free_peak(position, rows):
    """Frequency of the largest pump-induced absorption change near position, Hz, by a parabola through the top three nodes."""
    grid = position + np.linspace(-SAS_CHECK_HALF_SPAN, SAS_CHECK_HALF_SPAN, SAS_CHECK_POINTS)
    signal = probe_absorption(grid, rows, 0.0, SAS_TEMPERATURE) - probe_absorption(grid, rows, SAS_SATURATION, SAS_TEMPERATURE)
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
    change = probe_absorption(at, sas_rows, 0.0, SAS_TEMPERATURE) - probe_absorption(at, sas_rows, SAS_SATURATION, SAS_TEMPERATURE)
    depth[key] = dict(zip([label for _, label, _ in feats], change, strict=True))
for key, cycling in ((("Rb87", 2), "F′=3"), (("Rb85", 3), "F′=4")):
    assert max(depth[key], key=depth[key].get) == cycling, depth[key]
assert depth[("Rb85", 3)]["co 3′,4′"] > CROSSOVER_DEPTH_RATIO * depth[("Rb85", 3)]["F′=3"]
```

### Absorption and index of the cell

The figure shows the weak-field susceptibility of the reference cell (isotopically pure
⁸⁷Rb at 150 °C) from {func}`alkalichi.susceptibility.linear_susceptibility`: the absorption
coefficient $\alpha = k\operatorname{Im}\chi$ and the index change
$n - 1 = \tfrac12\operatorname{Re}\chi$, around the two ⁸⁷Rb groups (the axis is broken
between them). It uses the hyperfine basis, one level per F, which gives the same
weak-field $\chi$ as the Zeeman basis of the production table (checked to $10^{-12}$ when
the page is built). The thin curve is the same $\chi$ for atoms at rest ($v = 0$), rescaled
to the same peak: each hyperfine transition is a Lorentzian of half width $\gamma_\perp$ in
$\operatorname{Im}\chi$ and a dispersion curve in $\operatorname{Re}\chi$, and the Doppler
average merges them into one Voigt profile per ground level.

```{code-cell} python
:tags: [remove-input]
import jax
import jax.numpy as jnp

from alkalichi.basis import build_basis
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import chi_prefactor, core_detuning, linear_susceptibility

CHI_MESH_POINTS = 801  # Doppler nodes
CHI_WINDOWS = {2: (-2.8e9, 1.1e9), 1: (5.95e9, 7.0e9)}  # Hz from F2_F3p, per ground F: laser and F = 2 group, F = 1 group
CHI_POINTS = {2: 781, 1: 421}  # frequency nodes per window, 5 MHz and 2.5 MHz apart; the Voigt width is 0.5 GHz
CHI_REST_POINTS = {2: 7801, 1: 2101}  # nodes of the v = 0 curve, 0.5 MHz apart, well inside gamma_perp/2pi = 8 MHz
REST_COLOUR = "C1"  # atoms at rest; C0 is the F2_F3p reference
LASER_DETUNING = -2.0e9  # Hz from F2_F3p; reference regime

hyperfine = build_basis("Rb87", ("D2",), "hyperfine")
sup = build_superoperators(hyperfine)
hf_rates = collision_rates(hyperfine, "D2", temperature, waist)
mesh = tuple(jnp.asarray(a) for a in doppler_mesh(CHI_MESH_POINTS))
rest = (jnp.zeros(1), jnp.ones(1))  # a single velocity class at v = 0
k = 2 * np.pi / hyperfine.wavelength["D2"]
chi_of = jax.jit(jax.vmap(
    lambda d, x, w: linear_susceptibility(basis=hyperfine, sup=sup, line="D2", delta=d, rates=hf_rates, mesh=(x, w)),
    in_axes=(0, None, None)))
origin = SAS_ORIGIN  # F2_F3p, as for the SAS figure and sas_rows
lab = {f: np.linspace(*CHI_WINDOWS[f], CHI_POINTS[f]) for f in CHI_WINDOWS}
delta = {f: jnp.asarray([core_detuning(hyperfine, d, "F2_F3p") for d in lab[f]]) for f in CHI_WINDOWS}
chi = {f: np.asarray(chi_of(delta[f], *mesh)) for f in CHI_WINDOWS}
lab_rest = {f: np.linspace(*CHI_WINDOWS[f], CHI_REST_POINTS[f]) for f in CHI_WINDOWS}
chi_rest = {f: np.asarray(chi_of(jnp.asarray(core_detuning(hyperfine, lab_rest[f], "F2_F3p")), *rest)) for f in CHI_WINDOWS}
transitions = jnp.asarray(core_detuning(hyperfine, np.array([row[3] for row in sas_rows if row[0] == "Rb87"]), "F2_F3p"))
rest_peak = float(np.max(np.asarray(chi_of(transitions, *rest)).imag))  # v = 0 peak, at the transition frequencies
rescale = max(c.imag.max() for c in chi.values()) / rest_peak
chi_laser = complex(chi_of(jnp.asarray([core_detuning(hyperfine, LASER_DETUNING, "F2_F3p")]), *mesh)[0])

fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.6), sharex="col", sharey="row", width_ratios=(2.0, 1.0), layout="constrained")
for col, f in enumerate(CHI_WINDOWS):
    x, x_rest = lab[f] / GHZ, lab_rest[f] / GHZ
    ax_a, ax_n = axes[0, col], axes[1, col]
    ax_a.plot(x, k * chi[f].imag, color="k", label="Doppler-averaged")
    ax_a.plot(x_rest, k * chi_rest[f].imag * rescale, color=REST_COLOUR, lw=0.7, label=f"atoms at rest, ×{rescale:.3f}")
    ax_n.plot(x, 0.5 * chi[f].real, color="k")
    ax_n.plot(x_rest, 0.5 * chi_rest[f].real * rescale, color=REST_COLOUR, lw=0.7)
    group = [(position, fp) for name, fg, fp, position, _, _ in sas_rows if name == "Rb87" and fg == f]
    positions = [position / GHZ for position, _ in group]
    labels = [f"F={f}→F′={fp}" for _, fp in group]
    for ax in (ax_a, ax_n):
        mark_references(ax, origin, CHI_WINDOWS[f])
        for xp in positions:
            ax.axvline(xp, **TRANSITION_STYLE)
    mark_transitions(ax_a, positions, labels, [TRANSITION_STYLE] * len(positions))
    ax_n.set_xlabel("detuning from F2_F3p (GHz)")
for ax in axes[:, 0]:
    ax.axvline(LASER_DETUNING / GHZ, color="C5", ls="-.", lw=1.2,
               label=f"laser, reference regime: α = {k * chi_laser.imag:.2f} m⁻¹, n − 1 = {0.5 * chi_laser.real:.2e}")
axes[0, 0].set_ylabel(r"$\alpha = k\,\mathrm{Im}\,\chi$ (m$^{-1}$)")
axes[1, 0].set_ylabel(r"$n - 1 = \mathrm{Re}\,\chi/2$")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=2, fontsize="small")
plt.show()
```

```{code-cell} python
:tags: [remove-cell]
CLOSED_FORM_RTOL = 1e-12  # relative to max |chi|; measured 6.4e-15 on this grid
ZEEMAN_RTOL = 1e-12  # relative to max |chi|; hyperfine against Zeeman basis, measured 4.1e-15
ZEEMAN_STRIDE = 40  # every 40th node of the F = 2 window
REST_PEAK_RTOL = 1e-3  # v = 0 curve maximum against rest_peak; (0.25 MHz / 8 MHz)^2 at worst on the 0.5 MHz grid

energy = np.asarray(hyperfine.energy)
g, e = np.asarray(hyperfine.ground), np.asarray(hyperfine.excited["D2"])
weights = (np.asarray(hyperfine.rho_thermal)[g][:, None] * np.asarray(hyperfine.pi_dipole["D2"])[np.ix_(g, e)] ** 2).ravel()
offsets = (energy[e][None, :] - energy[g][:, None]).ravel()
gamma_perp = (hyperfine.decay_rate["D2"] + float(hf_rates.self_broadening)) / 2 + float(hf_rates.transit)
x_nodes, w_nodes = (np.asarray(a) for a in mesh)
kv = float(hf_rates.doppler_width) * x_nodes
for f in CHI_WINDOWS:
    d = np.asarray(delta[f])
    denominator = offsets[None, None, :] - d[:, None, None] + kv[None, :, None] - 1j * gamma_perp
    closed = 0.5 * float(chi_prefactor(float(hf_rates.density), hyperfine.reduced_dipole["D2"])) * np.sum(
        w_nodes[None, :, None] * weights[None, None, :] / denominator, axis=(1, 2))
    assert np.max(np.abs(closed - chi[f])) < CLOSED_FORM_RTOL * np.max(np.abs(chi[f]))
zeeman_sup = build_superoperators(basis)
zeeman_chi = np.asarray(jax.vmap(lambda d: linear_susceptibility(
    basis=basis, sup=zeeman_sup, line="D2", delta=d, rates=rates, mesh=mesh))(delta[2][::ZEEMAN_STRIDE]))
assert np.max(np.abs(zeeman_chi - chi[2][::ZEEMAN_STRIDE])) < ZEEMAN_RTOL * np.max(np.abs(chi[2]))
assert abs(max(c.imag.max() for c in chi_rest.values()) / rest_peak - 1.0) < REST_PEAK_RTOL
```

At −2 GHz the laser sits in the red wing of the F = 2 group, where
$\operatorname{Re}\chi > 0$ (the index is above 1) and the absorption is a small fraction of
its peak: the regime in which the vapour is mostly transparent but strongly refractive.
The thesis quotes detunings from the `Rb85_co` crossover ([§3.3.3](https://theses.hal.science/tel-04391272/document#page=81)) and, in its
[appendix](https://theses.hal.science/tel-04391272/document#page=160), from the line barycentre; the code removes the ambiguity by naming the reference.
{doc}`../how-to/detuning` shows how to convert between them.
