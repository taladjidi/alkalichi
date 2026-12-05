---
file_format: mystnb
kernelspec:
  name: python3
---

# The physical system

```{code-cell} python
:tags: [remove-cell]
import figstyle
import matplotlib.pyplot as plt
import numpy as np

from alkalichi.constants import DETUNING_REFERENCES

%config InlineBackend.figure_formats = ["svg"]
figstyle.apply()

GHZ = 1e9  # Hz per GHz
REFERENCE_STYLES = {  # DETUNING_REFERENCES key: legend name, line style
    "F2_F3p": ("⁸⁷Rb F = 2 → F′ = 3", "-"),
    "D2_centroid": ("⁸⁷Rb D2 centroid", "-."),
    "Rb85_co": ("⁸⁵Rb F = 3 → F′ = 2, 3 crossover", ":"),
}
REFERENCE_LW = 1.2  # pt; DETUNING_REFERENCES lines


def label_transitions(ax, positions, labels, title):
    """Writes labels at positions on a top axis named title."""
    top = ax.secondary_xaxis("top")
    top.set_xticks(positions, labels, fontsize=figstyle.LEGEND_SIZE)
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

A continuous laser beam crosses a glass cell filled with an isotopically pure ⁸⁷Rb
vapour. The laser is tuned a few GHz away from the D2 line (5²S₁/₂ → 5²P₃/₂, 780 nm),
so the vapour absorbs little over one wavelength, though it is opaque over the whole cell,
and its refractive index changes strongly with the light intensity (the numbers are at
the end of this page). That intensity dependence is what makes the light behave as a fluid in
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
{doc}`saturated-absorption spectrum <saturated-absorption>` of a natural-Rb reference cell,
and D1 is shown for comparison.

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
TERM_SIZE, LEVEL_LABEL_SIZE, SPLIT_LABEL_SIZE = 11, 10, 9  # pt
TERMS = {"D2": "5²P₃/₂", "D1": "5²P₁/₂"}
ISOTOPE_LABELS = {"Rb87": "⁸⁷Rb", "Rb85": "⁸⁵Rb"}
LINE_COLOURS = {"D2": figstyle.D2_COLOUR, "D1": figstyle.D1_COLOUR}
# in; three level diagrams side by side: the width of PAIR_FIGSIZE, the height of the manifolds
LEVELS_FIGSIZE = (figstyle.PAIR_FIGSIZE[0], 4.4)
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


fig, axes = plt.subplots(1, 3, figsize=LEVELS_FIGSIZE, layout="constrained")
for ax, (isotope_name, name) in zip(axes, LEVEL_PANELS, strict=True):
    draw_line(ax, isotope_name, name)
plt.show()
```

alkalichi keeps the 24 Zeeman sublevels $m_F$ of the six D2 hyperfine levels.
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

with $N$ the number density of the isotope, $n$ the refractive index and $\alpha$ the intensity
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
     "[Steck eq. (1)](https://steck.us/alkalidata/rubidium87numbers.pdf#page=3), Alcock vapour pressure"),
    ("natural width $\\Gamma/2\\pi$", f"{gamma / two_pi / 1e6:.3f} MHz",
     "[Steck Table 3](https://steck.us/alkalidata/rubidium87numbers.pdf#page=18)"),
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

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-rate-scales
    caption: |
      The rates of the table on one axis, with the time 1/rate on top. The arrow gives the ratio
      between the two groups' closest rates, computed from the table.
---
from cartoons import rate_scales_figure

scales = {  # s^-1, increasing
    r"$R_\mathrm{SE}$": float(rates.ground_relaxation),
    r"$\Gamma_t$": float(rates.transit),
    r"$\Gamma$": gamma,
    r"$\Gamma_\mathrm{self}$": float(rates.self_broadening),
    r"$ku$": float(rates.doppler_width),
}
groups = {
    "ground\npopulations": [r"$R_\mathrm{SE}$", r"$\Gamma_t$"],
    "optical\ncoherences": [r"$\Gamma$", r"$\Gamma_\mathrm{self}$"],
    "Doppler": [r"$ku$"],
}
rate_scales_figure(scales, groups)
plt.show()
```

### Density

alkalichi takes the saturated vapour pressure $P_v$ from
[Steck eq. (1)](https://steck.us/alkalidata/rubidium87numbers.pdf#page=3), the Alcock
form, quoted to ±5 % over 298–550 K, with separate solid and liquid branches, and the
ideal-gas law $N_\mathrm{Rb} = P_v/(k_BT)$ ({func}`~alkalichi.rates.vapour_pressure`,
{func}`~alkalichi.rates.number_density`). For liquid Rb, above 39.30 °C,

$$
\log_{10}\frac{P_v}{\mathrm{torr}} = 2.881 + 4.312 - \frac{4040\ \mathrm{K}}{T}.
$$

The thesis uses another fit, eq. (3.21) in
[§3.3.1](https://theses.hal.science/tel-04391272/document#page=76),

$$
\log_{10}\frac{P_v}{\mathrm{torr}} = 15.88253 - \frac{4529.635\ \mathrm{K}}{T}
+ 0.00058663\,\frac{T}{\mathrm{K}} - 2.99138\log_{10}\frac{T}{\mathrm{K}},
$$

converted at 133.23 Pa per torr. It gives a lower density:

```{code-cell} python
:tags: [remove-input]
from alkalichi.constants import BOLTZMANN
from alkalichi.rates import number_density

THESIS_PA_PER_TORR = 133.23  # Pa per torr, as written in thesis eq. (3.21)
THESIS_A, THESIS_B, THESIS_C, THESIS_D = 15.88253, 4529.635, 0.00058663, 2.99138  # thesis eq. (3.21); B in K, C in 1/K


def thesis_density(t):
    """Number density of thesis eq. (3.21) and the ideal-gas law, m^-3, at temperature t in K."""
    log_torr = THESIS_A - THESIS_B / t + THESIS_C * t - THESIS_D * np.log10(t)
    return THESIS_PA_PER_TORR * 10**log_torr / (BOLTZMANN * t)


steck_n, thesis_n = float(number_density(temperature)), thesis_density(temperature)
print(f"N at {temperature - 273.15:.0f} °C: Steck eq. (1) {steck_n:.3e} m^-3, thesis eq. (3.21) {thesis_n:.3e} m^-3, "
      f"ratio {steck_n / thesis_n:.3f}")
```

Steck's compilation is the more recent and documented source, so it is the one we use;
the difference rescales $\chi$, which is proportional to $N$.

## Detuning references

The literature measures the laser detuning from different points of the spectrum, and a
"−2 GHz" can mean three different frequencies. alkalichi always pairs a detuning with a
named reference; {doc}`../how-to/detuning` lists them and converts between them, and
{doc}`saturated-absorption` shows where they lie on the lab's reference spectrum.

The density matrix equations use the core detuning $\Delta$, in rad/s, from the centroid
$f_0$ of the reference's line (the hyperfine-weighted line centre of the isotope of the
basis), $\Delta = 2\pi\,(\delta + f_\mathrm{ref} - f_0)$.
{func}`~alkalichi.susceptibility.core_detuning` does this conversion, and the table
builders call it for you. For the default reference, a lab detuning of −2 GHz gives

```{code-cell} python
from alkalichi.susceptibility import core_detuning

delta_core = core_detuning(basis, -2.0e9)
print(f"Delta / 2 pi = {float(delta_core) / (2 * np.pi) / 1e9:.4f} GHz")
```

below the D2 centroid of ⁸⁷Rb, which lies above F = 2 → F′ = 3.

## Absorption and index of the cell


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
from alkalichi.constants import ISOTOPES, transition_frequency
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import chi_prefactor, core_detuning, linear_susceptibility

CHI_MESH_POINTS = 801  # Doppler nodes
CHI_WINDOWS = {2: (-2.8e9, 1.1e9), 1: (5.95e9, 7.0e9)}  # Hz from F2_F3p, per ground F: laser and F = 2 group, F = 1 group
CHI_POINTS = {2: 196, 1: 106}  # frequency nodes per window, 20 MHz and 10 MHz apart; the Voigt width is 0.5 GHz
CHI_REST_POINTS = {2: 7801, 1: 2101}  # nodes of the v = 0 curve, 0.5 MHz apart, well inside gamma_perp/2pi = 8 MHz
REST_LW = 0.7  # pt; thin curve of the atoms at rest
LASER_LW = 1.2  # pt
LASER_DETUNING = -2.0e9  # Hz from F2_F3p; reference regime
ALPHA_UNIT, INDEX_UNIT = 1e5, 1e-3  # m^-1 and 1 per axis unit: O(1) ticks

hyperfine = build_basis("Rb87", ("D2",), "hyperfine")
sup = build_superoperators(hyperfine)
hf_rates = collision_rates(hyperfine, "D2", temperature, waist)
mesh = tuple(jnp.asarray(a) for a in doppler_mesh(CHI_MESH_POINTS))
rest = (jnp.zeros(1), jnp.ones(1))  # a single velocity class at v = 0
k = 2 * np.pi / hyperfine.wavelength["D2"]
chi_of = jax.jit(jax.vmap(
    lambda d, x, w: linear_susceptibility(basis=hyperfine, sup=sup, line="D2", delta=d, rates=hf_rates, mesh=(x, w)),
    in_axes=(0, None, None)))
origin = DETUNING_REFERENCES["F2_F3p"].frequency  # Hz; x axis origin
rb87_rows = [(f, fp, transition_frequency(ISOTOPES["Rb87"], "D2", f, fp) - origin)
             for f in (1, 2) for fp in range(4) if abs(f - fp) <= 1]  # (F, F', Hz from origin), dipole-allowed
lab = {f: np.linspace(*CHI_WINDOWS[f], CHI_POINTS[f]) for f in CHI_WINDOWS}
lab_rest = {f: np.linspace(*CHI_WINDOWS[f], CHI_REST_POINTS[f]) for f in CHI_WINDOWS}
transition_lab = np.array([row[2] for row in rb87_rows])
# one call per mesh, so chi_of compiles twice, not once per array length
averaged = np.asarray(chi_of(jnp.asarray(core_detuning(hyperfine, np.concatenate([*lab.values(), [LASER_DETUNING]]), "F2_F3p")), *mesh))
at_rest = np.asarray(chi_of(jnp.asarray(core_detuning(hyperfine, np.concatenate([*lab_rest.values(), transition_lab]), "F2_F3p")), *rest))
ends = np.cumsum([lab[f].size for f in CHI_WINDOWS])
chi = dict(zip(CHI_WINDOWS, np.split(averaged[:-1], ends[:-1]), strict=True))
chi_laser = complex(averaged[-1])
rest_ends = np.cumsum([lab_rest[f].size for f in CHI_WINDOWS])
chi_rest = dict(zip(CHI_WINDOWS, np.split(at_rest[: rest_ends[-1]], rest_ends[:-1]), strict=True))
rest_peak = float(np.max(at_rest[rest_ends[-1] :].imag))  # v = 0 peak, at the transition frequencies
rescale = max(c.imag.max() for c in chi.values()) / rest_peak
delta = {f: jnp.asarray(core_detuning(hyperfine, lab[f], "F2_F3p")) for f in CHI_WINDOWS}  # for the checks below

fig = plt.figure(figsize=figstyle.TALL_FIGSIZE, layout="constrained")
panels = fig.subfigures()  # its supxlabel sits above the legend outside the figure bottom
axes = panels.subplots(2, 2, sharex="col", sharey="row", width_ratios=(2.0, 1.0))
for col, f in enumerate(CHI_WINDOWS):
    x, x_rest = lab[f] / GHZ, lab_rest[f] / GHZ
    ax_a, ax_n = axes[0, col], axes[1, col]
    ax_a.plot(x, k * chi[f].imag / ALPHA_UNIT, color=figstyle.DOPPLER_COLOUR, label="Doppler-averaged")
    ax_a.plot(x_rest, k * chi_rest[f].imag * rescale / ALPHA_UNIT, color=figstyle.AT_REST_COLOUR, lw=REST_LW,
              label=f"atoms at rest, ×{rescale:.3f} (same peak)")
    ax_n.plot(x, 0.5 * chi[f].real / INDEX_UNIT, color=figstyle.DOPPLER_COLOUR)
    ax_n.plot(x_rest, 0.5 * chi_rest[f].real * rescale / INDEX_UNIT, color=figstyle.AT_REST_COLOUR, lw=REST_LW)
    group = [(position, fp) for fg, fp, position in rb87_rows if fg == f]
    positions = [position / GHZ for position, _ in group]
    for ax in (ax_a, ax_n):
        mark_references(ax, origin, CHI_WINDOWS[f])
        for xp in positions:
            ax.axvline(xp, **figstyle.TRANSITION_STYLE)
    label_transitions(ax_a, positions, [f"{fp}" for _, fp in group], f"F = {f} → F′")
for ax in axes[:, 0]:
    ax.axvline(LASER_DETUNING / GHZ, color=figstyle.PUMP_COLOUR, lw=LASER_LW, label="laser, reference regime")
axes[0, 0].set_ylabel(r"absorption $\alpha$ ($10^5$ m$^{-1}$)")
axes[1, 0].set_ylabel(r"index $n - 1$ ($10^{-3}$)")
panels.supxlabel(figstyle.DETUNING_LABEL, fontsize=plt.rcParams["axes.labelsize"])
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncols=2)
plt.show()
```

```{code-cell} python
:tags: [remove-cell]
CLOSED_FORM_RTOL = 1e-12  # relative to max |chi|; measured 6.4e-15 on this grid
ZEEMAN_RTOL = 1e-12  # relative to max |chi|; hyperfine against Zeeman basis, measured 4.1e-15
ZEEMAN_STRIDE = 10  # every 10th node of the F = 2 window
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

```{code-cell} python
:tags: [remove-input]
CELL_LENGTH = 0.2  # m; reference cell
alpha_laser = k * chi_laser.imag
print(f"at {LASER_DETUNING / GHZ:+.0f} GHz: alpha = {alpha_laser:.1f} m^-1, n - 1 = {0.5 * chi_laser.real:.2e}")
print(f"absorbed over one wavelength: alpha lambda = {alpha_laser * hyperfine.wavelength['D2']:.1e}")
print(f"over the {CELL_LENGTH * 100:.0f} cm cell: alpha L = {alpha_laser * CELL_LENGTH:.1f}, "
      f"weak-field transmission exp(-alpha L) = {np.exp(-alpha_laser * CELL_LENGTH):.1e}")
```

At −2 GHz the laser sits in the red wing of the F = 2 group, where
$\operatorname{Re}\chi > 0$ (the index is above 1) and the absorption is a small fraction
of its peak. The vapour absorbs little over one wavelength, so the index is well defined
and large, but a weak beam is absorbed over the 20 cm cell (printed above). How the
absorption and the index change with intensity is the subject of {doc}`susceptibility`.
