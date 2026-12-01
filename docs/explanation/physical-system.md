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

%config InlineBackend.figure_formats = ["svg"]
plt.style.use("tableau-colorblind10")
plt.rcParams.update({"figure.facecolor": "white", "figure.figsize": (6.4, 3.6)})
```

A continuous laser beam crosses a glass cell filled with an isotopically pure ⁸⁷Rb
vapour. The laser is tuned a few GHz away from the D2 line (5²S₁/₂ → 5²P₃/₂, 780 nm),
so the vapour is mostly transparent but has a large refractive index that depends on the
light intensity. That intensity dependence is what makes the light behave as a fluid in
these experiments ([Aladjidi 2023, ch. 1](https://theses.hal.science/tel-04391272)), and
it is what alkalichi computes.

The reference regime used throughout these pages is a 20 cm cell
at 150 °C, a Gaussian beam of waist $w = 2.23$ mm (1/e² intensity radius), linear
polarisation, no applied magnetic field, and a laser detuned by −2 to −5 GHz from the
F = 2 → F′ = 3 transition.

## Levels

The ground state has two hyperfine levels F = 1 and F = 2, split by 6.8 GHz; the excited
5²P₃/₂ state has four, F′ = 0 to 3, spread over about 0.5 GHz
([Steck, Rb87 D line data, Fig. 2 and Tables 3–4](https://steck.us/alkalidata/rubidium87numbers.pdf)).
alkalichi keeps every Zeeman sublevel $m_F$ of these eight hyperfine levels. The figure
is drawn from the constants in {mod}`alkalichi.constants`; the energy scale is broken
because the ground splitting is about 14 times the excited one.

```{code-cell} python
:tags: [remove-input]
from alkalichi.constants import DETUNING_REFERENCES, RB87

ground = RB87.ground_shift
excited = RB87.lines["D2"].excited_shift
nudge = {0: -22.0, 1: 22.0}  # MHz; F'=0 and F'=1 are 72 MHz apart, keep labels apart
fig, (ax_e, ax_g) = plt.subplots(2, 1, figsize=(6.4, 5.2), layout="constrained")
for f, shift in excited.items():
    ax_e.hlines(shift, 0, 1, color="k")
    ax_e.text(1.03, shift + nudge.get(f, 0.0), f"F′ = {f}   ({shift:+.1f} MHz)", va="center")
for f, shift in ground.items():
    ax_g.hlines(shift, 0, 1, color="k")
    ax_g.text(1.03, shift, f"F = {f}   ({shift:+.1f} MHz)", va="center")
ax_e.set(ylim=(-380, 280), ylabel="MHz from centroid", title="5²P₃/₂ (excited)")
ax_g.set(ylim=(-5500, 3800), ylabel="MHz from centroid", title="5²S₁/₂ (ground)")
for ax in (ax_e, ax_g):
    ax.set_xlim(0, 1.6)
    ax.set_xticks([])
plt.show()
```

The D2 centroid is at 384.2304844685 THz
([Steck Table 3](https://steck.us/alkalidata/rubidium87numbers.pdf)). Linearly polarised
light along the quantisation axis drives only $\Delta m_F = 0$ transitions, and with no
magnetic field the atoms never leave the set of coherences with $m_e - m_g = 0$; the
solver keeps only that sector, 106 real unknowns instead of 576 (see {doc}`obe`).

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

alkalichi takes the vapour pressure from
[Steck eq. (1)](https://steck.us/alkalidata/rubidium87numbers.pdf) (§2, the Alcock
form for liquid Rb above 39.3 °C, quoted to ±5 % over 298–550 K) and the ideal-gas law
$N = P/(k_BT)$. The thesis uses a different form, eq. (3.21) in
[§3.3.1](https://theses.hal.science/tel-04391272), which gives a lower density:

```{code-cell} python
:tags: [remove-input]
from alkalichi.constants import BOLTZMANN

t = temperature
thesis_pressure = 133.23 * 10 ** (15.88253 - 4529.635 / t + 0.00058663 * t - 2.99138 * np.log10(t))
thesis_density = thesis_pressure / (BOLTZMANN * t)
print(f"Steck eq. (1):     N = {float(rates.density):.3e} m^-3")
print(f"thesis eq. (3.21): N = {thesis_density:.3e} m^-3")
print(f"ratio:             {float(rates.density) / thesis_density:.3f}")
```

Steck's compilation is the more recent and documented source, so it is the one we use;
the difference rescales $\chi$, which is proportional to $N$.

## Detuning references

The literature measures the laser detuning from different points of the spectrum, and a
"−2 GHz" can mean three different frequencies. alkalichi always pairs a detuning with a
named reference from {data}`alkalichi.constants.DETUNING_REFERENCES`:

`F2_F3p` (default)
: the ⁸⁷Rb F = 2 → F′ = 3 transition, the reference used in these pages (the thesis quotes detunings from the ⁸⁵Rb crossover or the line barycentre; see {doc}`../how-to/detuning`);

`D2_centroid`
: the ⁸⁷Rb D2 line centroid ([Steck Table 3](https://steck.us/alkalidata/rubidium87numbers.pdf)),
  close to the "line barycentre" of the thesis appendix;

`Rb85_co`
: the ⁸⁵Rb F = 3 → F′ = 2/3 saturated-absorption crossover
  ([Steck, Rb85 D line data](https://steck.us/alkalidata/rubidium85numbers.pdf)), used
  as the reference in thesis §3.3.3 ("−2.2 GHz from the crossover").

The figure shows the weak-field absorption spectrum of the reference cell, from
{func}`alkalichi.susceptibility.linear_susceptibility`, with the three references and
the laser of the reference regime, 2 GHz below F = 2 → F′ = 3.

```{code-cell} python
:tags: [remove-input]
import jax
import jax.numpy as jnp

from alkalichi.basis import build_basis
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import core_detuning, linear_susceptibility

hyperfine = build_basis("Rb87", ("D2",), "hyperfine")
sup = build_superoperators(hyperfine)
hf_rates = collision_rates(hyperfine, "D2", temperature, waist)
mesh = tuple(jnp.asarray(a) for a in doppler_mesh(801))
centroid = DETUNING_REFERENCES["D2_centroid"].frequency
chi_at = jax.jit(lambda d: linear_susceptibility(
    basis=hyperfine, sup=sup, line="D2", delta=d, rates=hf_rates, mesh=mesh))
laser_ghz = np.linspace(-6.0, 6.0, 241)
chi0 = np.array([complex(chi_at(core_detuning(hyperfine, f * 1e9, "D2_centroid"))) for f in laser_ghz])
k = 2 * np.pi / hyperfine.wavelength["D2"]

fig, ax = plt.subplots(layout="constrained")
ax.semilogy(laser_ghz, k * chi0.imag, color="k")
styles = {"F2_F3p": "-", "D2_centroid": "--", "Rb85_co": ":"}
for i, (name, ls) in enumerate(styles.items()):
    f = (DETUNING_REFERENCES[name].frequency - centroid) / 1e9
    ax.axvline(f, color=f"C{i}", ls=ls, label=f"{name} ({f:+.3f} GHz)")
laser = (DETUNING_REFERENCES["F2_F3p"].frequency - 2.0e9 - centroid) / 1e9
ax.axvline(laser, color="C3", ls="-.", label=f"laser, reference regime ({laser:+.3f} GHz)")
ax.set(xlabel="laser frequency − D2 centroid (GHz)",
       ylabel=r"absorption $k\,\mathrm{Im}\,\chi(0)$ (m$^{-1}$)")
fig.legend(loc="outside lower center", ncols=2, fontsize="small")
plt.show()
```

The left peak is absorption from F = 2, the right one from F = 1; each is a Doppler
broadened group of hyperfine transitions. The thesis quotes detunings from the
`Rb85_co` crossover (§3.3.3) and, in its appendix, from the line barycentre; the code
removes the ambiguity by naming the reference. {doc}`../how-to/detuning` shows how to
convert between them.
