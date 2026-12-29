---
file_format: mystnb
kernelspec:
  name: python3
---

# Fine-structure mixing: trapped D2 excitation reaches D1

```{code-cell} python
:tags: [remove-cell]
import figstyle
import matplotlib.pyplot as plt
import numpy as np
from alkalichi import rates
from alkalichi.constants import FINE_STRUCTURE_CROSS_SECTION, RB87
from IPython.display import Markdown

%config InlineBackend.figure_formats = ["svg"]
figstyle.apply()
TEMPERATURE = 423.15  # K; 150 °C, the working point
LOW_CROSS_SECTION = 3.0e-19  # m² (30 Å²); the high-density measurement quoted below (abstract only)
# Escape factors g of the unbleached (D2, D1) lines in the working cell, per emission bound;
# measured by docs/research/checks/trapping_mixing.py.
ESCAPE = {"Voigt": (2.35e-3, 2.80e-3), "Doppler core": (6.46e-5, 2.70e-4)}
ESCAPE_RANGE = (1e-5, 1e-1)  # dimensionless; span of the escape factor on the figure
ANGSTROM2 = 1e-20  # m² per Å²
CROSS_SECTION_STYLE = {FINE_STRUCTURE_CROSS_SECTION: "-", LOW_CROSS_SECTION: "--"}  # linestyle of each Q

density = float(rates.number_density(TEMPERATURE))
down, up = (float(k) for k in rates.fine_structure_rates(TEMPERATURE, RB87, density))
gamma_d2, gamma_d1 = (RB87.lines[line].decay_rate for line in ("D2", "D1"))
```

A rubidium atom in 5P₃/₂ that collides with a ground-state atom can leave the collision in
5P₁/₂, and the reverse:

$$
\mathrm{Rb}(5P_{3/2}) + \mathrm{Rb}(5S) \;\rightleftharpoons\; \mathrm{Rb}(5P_{1/2}) + \mathrm{Rb}(5S) + \Delta E ,
$$

with $\Delta E / hc$ = 237.6 cm⁻¹, the difference of the D2 and D1 line centroids
(384.230 and 377.107 THz,
[Steck, ⁸⁷Rb D line data](https://steck.us/alkalidata/rubidium87numbers.pdf), Tables 3
and 4). The excitation that the laser put on D2 then decays on D1, at 795 nm. This is
fine-structure mixing, also called sensitised fluorescence. In one excited-state lifetime it
almost never happens. It matters because of radiation trapping
({doc}`radiation-trapping`): a trapped excitation is re-emitted and re-absorbed hundreds of
times before it leaves the cell, and each of those lifetimes is another chance to collide.

**What this page finds.** At 150 °C a trapped D2 excitation reaches 5P₁/₂ before it escapes
with a probability of 0.27 to 0.93, depending on the emission spectrum taken for the
trapped light (the two bounds of {doc}`radiation-trapping`). The D1 line then carries a
trapped pumping rate of its own, 2 to 4 % of the D2 one, and the D2 rate drops by 5 to 8 %.
On the axis at the working point this moves $\chi_\mathrm{D2}$ by 5 % at most and the
$\chi_\mathrm{D1}$ of a weak defect beam by 13 to 30 %. The effect is computed on the photon
side only ({func}`~alkalichi.trapping.mixed_holstein_solve`); the $\chi$ tables do not carry
it.

## The rates

Rae and Krause measured the transfer in pure rubidium vapour below 10⁻⁵ torr, where
nothing is trapped, from the ratio of the two fluorescence lines
([Can. J. Phys. 43, 1574 (1965)](https://doi.org/10.1139/p65-149), Table IV p. 1587):
$Q(3/2 \to 1/2)$ = 68 ± 9 Å² at 87 °C and 72 ± 11 Å² at 107 °C. alkalichi takes the value
closest to 150 °C ({data}`~alkalichi.constants.FINE_STRUCTURE_CROSS_SECTION`). The rate per
excited atom is their eq. 6 with the mean relative speed of two atoms (p. 1581),

$$
k_\downarrow = N\, Q\, \bar v_\mathrm{rel}, \qquad
\bar v_\mathrm{rel} = \sqrt{\frac{16\, k_B T}{\pi m}} ,
$$

and the reverse rate follows from detailed balance between the two levels, of degeneracies
$2J' + 1$ = 4 and 2 (the nuclear factor is the same on both and cancels):

$$
k_\uparrow = k_\downarrow\, \frac{g_{3/2}}{g_{1/2}}\, e^{-\Delta E / k_B T}
= 2\, e^{-\Delta E / k_B T}\, k_\downarrow .
$$

Rae and Krause measured the reverse cross section too, and their ratio
$Q(1/2 \to 3/2)/Q(3/2 \to 1/2)$ = 0.78 ± 0.06 and 0.83 ± 0.12 agrees with
$2 e^{-\Delta E/k_B T}$ = 0.774 and 0.814 at their two temperatures (Table III p. 1586).
{func}`~alkalichi.rates.fine_structure_rates` returns both rates:

```{code-cell} python
:tags: [remove-input]
Markdown(
    f"| quantity at 150 °C | value |\n|---|---|\n"
    f"| density $N$ | {density:.3e} m⁻³ |\n"
    f"| $k_\\downarrow$ (5P₃/₂ → 5P₁/₂) | {down:.3e} s⁻¹ |\n"
    f"| $k_\\uparrow$ (5P₁/₂ → 5P₃/₂) | {up:.3e} s⁻¹ |\n"
    f"| $k_\\uparrow / k_\\downarrow$ | {up / down:.3f} |\n"
    f"| transfer per D2 decay, $k_\\downarrow / (\\Gamma_2 + k_\\downarrow)$ | {down / (gamma_d2 + down):.1e} |"
)
```

One excitation in a thousand is transferred before it decays. Without trapping, the transfer
rate per atom is $k_\downarrow n_e$ with an excited fraction $n_e$ of a few percent, far
below the transit rate of 1.2 × 10⁵ s⁻¹: fine-structure mixing can be left out of the
optical Bloch equations. With the local trapping closure of {doc}`obe` switched on it moves
$\mathrm{Re}\,\chi$ by 0.14 percentage points at most (a one-off calculation on a D1 + D2
basis at the working point, 10³ to 6.4 × 10⁵ W/m², $f$ = 0.63, not part of the package), so
the atom side does not carry it.

## A trapped excitation

A trapped excitation of line $l$ leaves the cell at the rate $g_l \Gamma_l$, where $g_l$ is
the escape factor of the line ({func}`~alkalichi.trapping.escape_factor`) and
$1/g_l$ the number of scatterings. The collision competes with that slow escape, not with
the decay, so the share of the trapped D2 excitation that reaches 5P₁/₂ before it escapes is

$$
p = \frac{k_\downarrow}{g_2 \Gamma_2 + k_\downarrow} .
$$

The escape factor depends on the spectrum of the re-emitted light, which
{doc}`radiation-trapping` brackets between two bounds under complete frequency
redistribution: the Voigt profile, whose Lorentzian wings let photons out, and its Doppler
core alone, which holds them longer. D1 has its own optical depth and its own escape factor.

```{code-cell} python
:tags: [remove-input]
def escaping_on_d1(escape, down, up):
    """Share of the D2 source photons that leave on D1, steady state of one annulus."""
    out_d2, out_d1 = escape[0] * gamma_d2, escape[1] * gamma_d1
    return down * out_d1 / ((out_d2 + down) * (out_d1 + up) - down * up)


rows = [
    f"| {name} | {q / ANGSTROM2:.0f} | {escape[0]:.2e} | {escape[1]:.2e} "
    f"| {scale * down / (escape[0] * gamma_d2 + scale * down):.2f} "
    f"| {escaping_on_d1(escape, scale * down, scale * up):.2f} |"
    for name, escape in ESCAPE.items()
    for q in CROSS_SECTION_STYLE
    for scale in [q / FINE_STRUCTURE_CROSS_SECTION]
]
Markdown(
    "| emission | $Q$ (Å²) | $g_2$ (D2) | $g_1$ (D1) | share $p$ reaching 5P₁/₂ "
    "| photons leaving on D1 |\n|---|---|---|---|---|---|\n" + "\n".join(rows)
)
```

The last column counts the return: a 5P₁/₂ excitation is trapped too, and can be carried
back to 5P₃/₂ at $k_\uparrow$ before it escapes on D1. The 30 Å² rows are a sensitivity
case: a measurement at high density reports that value
([Chin. J. Quantum Electron. 22, 863 (2005)](https://researching.cn/articles/OJ948059a64e3ae50d),
abstract only), 2.4 times below Rae and Krause.

```{code-cell} python
:tags: [remove-input]
escape = np.geomspace(*ESCAPE_RANGE, 200)
fig, ax = plt.subplots(figsize=figstyle.FIGSIZE)
for q, style in CROSS_SECTION_STYLE.items():
    rate = down * q / FINE_STRUCTURE_CROSS_SECTION
    ax.semilogx(
        escape,
        rate / (escape * gamma_d2 + rate),
        style,
        color=figstyle.FLUORESCENCE_COLOUR,
        label=f"Q = {q / ANGSTROM2:.0f} Å²",
    )
for name, (escape_d2, _) in ESCAPE.items():
    ax.axvline(escape_d2, color=figstyle.GUIDE_COLOUR, linewidth=figstyle.AT_REST_LW)
    ax.annotate(name, (escape_d2, 0.5), rotation=90, va="center", ha="right", fontsize="small")
ax.set_xlabel("escape factor $g_2$ of the D2 line")
ax.set_ylabel("share reaching 5P₁/₂ before escape")
ax.legend(fontsize=figstyle.LEGEND_SIZE)
plt.show()
```

## Two coupled lines

{func}`~alkalichi.trapping.mixed_holstein_solve` solves the Holstein equation of
{doc}`radiation-trapping` for both levels at once. On every annulus of the cylinder, with
$n_l$ the excited fraction of level $l$, $s_l$ what the direct excitation alone would give,
$M_l$ the re-absorption operator of the line and $l'$ the other level,

$$
(\Gamma_l + k_l)\, n_l = \Gamma_l\,(s_l + M_l\, n_l) + k_{l'}\, n_{l'} ,
$$

where $k_l$ is the collisional rate out of level $l$ ($k_\downarrow$ for 5P₃/₂,
$k_\uparrow$ for 5P₁/₂). These are the rate equations of Rae and Krause (eqs. 1 and 2
p. 1575) with the re-absorbed light of each line added. Three limits are tested
(`tests/test_trapping.py`):

- with both rates at zero it is {func}`~alkalichi.trapping.holstein_solve` on each line;
- collisions move the excitation without loss, so the photons that escape on the two lines
  together equal the two sources;
- on a single annulus $M_l = 1 - g_l$ and the equations become those of two levels that
  decay at the effective rates $g_l \Gamma_l$, the model of Huennekens and Gallagher
  ([Phys. Rev. A 27, 1851 (1983)](https://doi.org/10.1103/PhysRevA.27.1851), eq. 5 p. 1853).
  With a source on D2 only, $n_1 / n_2 = k_\downarrow / (g_1 \Gamma_1 + k_\uparrow)$, and
  with rates much faster than the escape the two levels reach the thermal ratio
  $k_\downarrow / k_\uparrow$.

## Effect at the working point

The record script
[`trapping_mixing.py`](https://github.com/taladjidi/alkalichi/blob/4a7885da1e6fbd16f9a88b1a7c315a2474de2a8f/docs/research/checks/trapping_mixing.py)
runs the coupled solve in the working cell (150 °C, radius 12.7 mm, 128 annuli, the laser's
D2 excitation at the entrance as the source, each line bleached uniformly by its on-axis
factor) and feeds the two trapped rates on the axis to tier 1, with a D2 fluid beam of
6.4 × 10⁵ W/m² at −2.5 GHz and a D1 defect beam at +2.5 GHz.

| | Voigt | Doppler core |
|---|---|---|
| trapped rate on D2, mixing off (s⁻¹) | 1.75 × 10⁸ | 3.26 × 10⁸ |
| the same, mixing on | 1.66 × 10⁸ | 2.99 × 10⁸ |
| trapped rate on D1, mixing on (s⁻¹) | 4.2 × 10⁶ | 1.2 × 10⁷ |
| excited fraction on the axis, 5P₃/₂ and 5P₁/₂ | 0.56 and 0.04 | 0.56 and 0.09 |
| $\chi_\mathrm{D2}$, defect at 10 W/m² (real, imaginary) | +0.2 %, −2.3 % | −1.3 %, −5.9 % |
| $\chi_\mathrm{D2}$, defect at 2.5 × 10⁷ W/m² | +3.1 %, 0.0 % | +5.4 %, −0.7 % |
| $\chi_\mathrm{D1}$, defect at 10 W/m² | +13 %, −13 % | +30 %, −31 % |
| $\chi_\mathrm{D1}$, defect at 2.5 × 10⁷ W/m² | +1.9 %, −4.2 % | +1.5 %, −8.7 % |

The changes of $\chi$ are mixing on minus mixing off, over the modulus with mixing off. At
30 Å² the larger entries are 0.4 to 0.7 of these. For scale, trapping itself moves $\mathrm{Re}\,\chi_\mathrm{D2}$
by −81 to −90 % in the same runs. So fine-structure mixing is a correction to the trapped
D2 response, and a first-order term only for a weak D1 beam, whose line the trapped D1
light bleaches and pumps where the beam itself does nothing.

## What limits these numbers

- **The emission bound.** Every number above is given for the Voigt and the Doppler-core
  emission; {doc}`radiation-trapping` places the trapped excitation nearer the Voigt bound.
- **The cross section.** 72 Å² was measured at 107 °C and is used unchanged at 150 °C; Rae
  and Krause saw no dependence on temperature between 87 and 107 °C.
- **Hyperfine-resolved trapping is larger.** The runs above apply each line's trapped rate
  to both ground levels F = 1 and F = 2. The two components trap as separate lines
  ([Huennekens and Colbert, JQSRT 41, 439 (1989)](https://www.lehigh.edu/~jph7/website/Publications/OnRadiativeTransport.pdf#page=5)),
  and balancing each on its own moves $\chi_\mathrm{D2}$ by 14 to 48 %
  (`docs/research/checks/trapping_hyperfine.py`), three to ten times the effect of mixing.
- **Energy pooling.** At the on-axis excited fraction of these runs, 5P + 5P → 5D, 7S
  collisions run at about 7 × 10⁴ s⁻¹ per excited atom, above $k_\downarrow$. They are not
  modelled here; tier 2 has them, with $k_\downarrow$, as an opt-in loss of the trapped
  excitation ({doc}`radiation-trapping`, "Collisional loss of the trapped excitation").
- **Reach.** The coupled solve is a photon-side tool. Tier 2 closes the trapping of
  one beam (`nonlocal_medium(..., trapping=...)`, {doc}`radiation-trapping`) and of both lines
  of a two-beam slab (`two_beam_medium(..., trapping=...)`) without the mixing: each line's
  light is trapped on its own; and the pole method of the native
  solver refuses a trapping rate. `build_two_beam_table` refuses rates with the mixing
  (`NotImplementedError`): without trapping it moves the phase of either line over 200 mm by at
  most 2 rad of 930 on the axis, at 150 °C and -3.64 / +2.50 GHz, 5 W and defects to
  2.5 × 10⁷ W/m² (tier 1).
