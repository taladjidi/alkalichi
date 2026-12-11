---
file_format: mystnb
kernelspec:
  name: python3
---

# The dense-vapour regime

```{code-cell} python
:tags: [remove-cell]
import figstyle
import matplotlib.pyplot as plt

%config InlineBackend.figure_formats = ["svg"]
figstyle.apply()
```

alkalichi describes each atom with its own optical Bloch equations ({doc}`obe`): the
other atoms enter only through self-broadening, a dephasing rate proportional to the
density, and through spin exchange. This page checks that picture at the working point of
the experiment, where the vapour is dense on the scale of the wavelength: isotopically
pure ⁸⁷Rb, D2 line, 150 °C, a 20 cm cell, a 5 W beam of waist $w$ = 2.23 mm, and a laser
−2.5 GHz from F = 2 → F′ = 3. It lists which dense-vapour effects the model leaves out,
how large each is here, and which ones are not negligible. The values below are computed
when the page is built, with the package's rates and its weak-field
susceptibility ({func}`~alkalichi.susceptibility.collision_rates`,
{func}`~alkalichi.susceptibility.linear_susceptibility`, hyperfine basis as in
{doc}`physical-system`).

```{code-cell} python
:tags: [remove-input]
import math

import jax.numpy as jnp
import numpy as np
from IPython.display import Markdown

from alkalichi.basis import build_basis
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import collision_rates, core_detuning, linear_susceptibility

TEMPERATURE = 273.15 + 150.0  # K; working point
WAIST = 2.23e-3  # m; working point
LASER_DETUNING = -2.5e9  # Hz from F2_F3p; working point
CELL_LENGTH = 0.2  # m; working point
MESH_POINTS = 801  # Doppler nodes, as in physical-system
MHZ, GHZ = 1e6, 1e9  # Hz per MHz, per GHz
UM = 1e-6  # m per µm
CM3 = 1e-6  # m^3 per cm^3
COLLISIONAL_SHIFT = -0.25e-7 * CM3  # Hz m^3; Delta_col / (2 pi N), Keaveney et al. 2012, Fig. 4
TRAPPING_ONSET = 5e11 / CM3  # m^-3; reabsorption inside a 2 mm beam, Matsko et al. 2001, p. 8
WELLER_ISOTOPE = "Rb85"  # main isotope of Weller et al.'s natural-abundance cell, p. 3
WELLER_TEMPERATURES = (273.15 + 55.0, 273.15 + 170.0)  # K; their coldest and hottest spectra, p. 3
TEMPERATURE_STEP = 1.0  # K; for the temperature sensitivity of the transmission

basis = build_basis("Rb87", ("D2",), "hyperfine")
sup = build_superoperators(basis)
rates = collision_rates(basis, "D2", TEMPERATURE, WAIST)
mesh = tuple(jnp.asarray(a) for a in doppler_mesh(MESH_POINTS))
wavelength = basis.wavelength["D2"]
k = 2 * np.pi / wavelength
gamma = basis.decay_rate["D2"]
density, gamma_self = float(rates.density), float(rates.self_broadening)
speed = float(rates.doppler_width) / k  # most probable speed u, m/s


def weak_field_chi(detuning, cell_rates):
    """Doppler-averaged chi(0) at a detuning in Hz from F2_F3p."""
    delta = core_detuning(basis, detuning, "F2_F3p")
    return complex(linear_susceptibility(basis=basis, sup=sup, line="D2", delta=delta, rates=cell_rates, mesh=mesh))


chi_resonant = weak_field_chi(0.0, rates)
chi_laser = weak_field_chi(LASER_DETUNING, rates)
alpha_resonant, alpha_laser = k * chi_resonant.imag, k * chi_laser.imag
rows = [
    ("atomic density $N$", f"{density:.3e} m⁻³ = {density * CM3:.2e} cm⁻³"),
    ("atoms per $\\lambda^3$, $N\\lambda^3$", f"{density * wavelength**3:.0f}"),
    ("$N/k^3$", f"{density / k**3:.2f}"),
    ("mean spacing $N^{-1/3}$", f"{density ** (-1 / 3) * 1e9:.0f} nm"),
    ("reduced wavelength $\\lambda/2\\pi = 1/k$", f"{1e9 / k:.0f} nm"),
    ("natural width $\\Gamma/2\\pi$", f"{gamma / (2 * np.pi * MHZ):.2f} MHz"),
    ("self-broadening $\\Gamma_\\mathrm{self}/2\\pi$",
     f"{gamma_self / (2 * np.pi * MHZ):.1f} MHz = {gamma_self / gamma:.1f} Γ"),
    ("Doppler width $ku/2\\pi$", f"{float(rates.doppler_width) / (2 * np.pi * MHZ):.0f} MHz"),
    ("resonant absorption length $1/\\alpha$, F = 2 → F′ = 3", f"{1 / alpha_resonant / UM:.1f} µm"),
    (f"absorption $\\alpha$ at {LASER_DETUNING / GHZ:+.1f} GHz", f"{alpha_laser:.1f} m⁻¹"),
    (f"weak-field optical depth $\\alpha L$ of the {CELL_LENGTH * 100:.0f} cm cell", f"{alpha_laser * CELL_LENGTH:.1f}"),
]
Markdown("| quantity | value |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows))
```

There are about 50 atoms in a cube of side $\lambda$, and $N/k^3 \approx 0.2$ atoms in a
cube of side $\lambda/2\pi$: the mean spacing is below $\lambda$ but still above
$\lambda/2\pi$, where the near-field dipole–dipole coupling dominates
({numref}`fig-dense-atoms`). The self-broadening is already
larger than the natural width. The vapour is opaque on resonance over a few µm, and still
absorbs strongly at −2.5 GHz over the length of the cell ({numref}`fig-dense-scales`).

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-dense-atoms
    caption: |
      The vapour at the scale of its light, lengths to scale: the atoms of a slice one mean
      spacing $N^{-1/3}$ thick, seen face on, have the mean spacing of the gas in the plane of
      the slice. Positions are random, the discs are markers. The wave has the wavelength
      $\lambda$ of the D2 line; the dashed circle of radius $1/k = \lambda/2\pi$ around one atom
      marks the near field, and the bars compare the three lengths. $N\lambda^3$ and $N/k^3$
      count the atoms in a cube of side $\lambda$ and $1/k$.
---
from cartoons import DENSE_SPAN, dense_atoms_figure

SLICE_SEED = 7  # random positions of the drawn atoms
NM = 1e-9  # m per nm

assert round(density * wavelength**3, -1) == 50  # "about 50 atoms in a cube of side lambda"
assert round(density / k**3, 1) == 0.2  # "N/k^3 ~ 0.2"
spacing = density ** (-1 / 3)  # m
rng = np.random.default_rng(SLICE_SEED)
atoms = rng.uniform(0.0, DENSE_SPAN, (rng.poisson(density * spacing * (DENSE_SPAN * wavelength) ** 2), 2))  # in lambda
bars = {
    rf"$\lambda$ = {wavelength / NM:.0f} nm": 1.0,
    rf"$N^{{-1/3}}$ = {spacing / NM:.0f} nm": spacing / wavelength,
    rf"$1/k$ = {1 / (k * NM):.0f} nm": 1 / (k * wavelength),
}
lines = (rf"$N\lambda^3$ = {density * wavelength**3:.0f}", rf"$N/k^3$ = {density / k**3:.2f}")
dense_atoms_figure(atoms, 1 / (k * wavelength), bars, lines)
plt.show()
```

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-dense-scales
    caption: |
      The lengths of the regime on one logarithmic axis, to scale: $1/k$, the mean spacing,
      $\lambda$ and the resonant absorption length $1/\alpha_0$ on F = 2 → F′ = 3, then the
      waist $w$, the absorption length $1/\alpha$ at −2.5 GHz and the cell length $L$. The arrow
      gives the ratio $\alpha_0 w$: a photon emitted on resonance is absorbed deep inside the beam.
      At −2.5 GHz the optical depth of the cell is $\alpha L = 11.5$.
---
from cartoons import length_scales_figure

lengths = {  # m, increasing
    r"$1/k$": 1 / k,
    r"$N^{-1/3}$": spacing,
    r"$\lambda$": wavelength,
    r"$1/\alpha_0$": 1 / alpha_resonant,
    r"$w$": WAIST,
    r"$1/\alpha$": 1 / alpha_laser,
    r"$L$": CELL_LENGTH,
}
assert list(lengths.values()) == sorted(lengths.values())
assert round(alpha_laser * CELL_LENGTH, 1) == 11.5  # "at an optical depth of 11.5"
groups = {
    "light and atoms": [r"$1/k$", r"$N^{-1/3}$", r"$\lambda$", r"$1/\alpha_0$"],
    "beam and cell": [r"$w$", r"$1/\alpha$", r"$L$"],
}
length_scales_figure(lengths, groups)
plt.show()
```

## Negligible here

**Local field.** In a dense medium each dipole is driven by the local field
$E + P/3\varepsilon_0$, not by the macroscopic field $E$. This gives the Lorentz–Lorenz law
$\chi \to \chi/(1 - \chi/3)$
([Keaveney et al., PRL 108, 173601 (2012), eq. 3](https://arxiv.org/pdf/1201.5251v1#page=1)),
which alkalichi does not apply. To first order this changes $\chi$ by the relative amount
$\chi/3$. For a single two-level line it is the Lorentz–Lorenz shift of the resonance,
written $\Delta_\mathrm{LL} = -\pi(N/k^3)\Gamma$ by
[Peyrot et al., PRL 120, 243401 (2018), after eq. 1](https://arxiv.org/pdf/1801.01773#page=1)
and $\Delta_\mathrm{LL}/N = -2\pi\Gamma k^{-3}$ for the Rb D2 line by Keaveney et al.
([eq. 5](https://arxiv.org/pdf/1201.5251v1#page=1), D2 form on
[p. 4](https://arxiv.org/pdf/1201.5251v1#page=4)); the two differ by a factor 2 from the
dipole moment they use. Whether the mean-field shift applies at all is not settled:
classical electrodynamics simulations of a dense, homogeneously broadened sample find no
overt Lorentz–Lorenz shift, and adding inhomogeneous broadening, as the Doppler effect does
in a hot vapour, "restores the usual mean-field phenomenology"
([Javanainen et al., PRL 112, 113603 (2014), abstract](https://arxiv.org/abs/1308.6254)).

**Cooperative Lamb shift.** Keaveney et al. measured it in a nanometre-thin layer, where it
oscillates with the thickness $\ell$:
$\Delta_\mathrm{dd} = -|\Delta_\mathrm{LL}| + \tfrac34|\Delta_\mathrm{LL}|\,(1 - \sin 2k\ell/2k\ell)$
([eq. 7](https://arxiv.org/pdf/1201.5251v1#page=2)). For a cell much thicker than
$\lambda$ this tends to $-|\Delta_\mathrm{LL}|/4$ (our estimate, from their formula).

**Collisional shift.** Keaveney et al. measured
$\Delta_\mathrm{col}/2\pi = -0.25\times10^{-7}$ Hz cm³ × $N$ for Rb D2
([Fig. 4 and p. 4](https://arxiv.org/pdf/1201.5251v1#page=4)), in nanocells and from the
linear high-density region, $N > 10^{16}$ cm⁻³, where the hyperfine lines have merged into
one ([p. 3](https://arxiv.org/pdf/1201.5251v1#page=3)). Applying it at our density, 100
times lower, is our estimate.

```{code-cell} python
:tags: [remove-input]
peyrot = np.pi * density / k**3 * gamma / (2 * np.pi)  # Hz; |Delta_LL| / 2 pi in the Peyrot form
keaveney = 2 * peyrot  # Hz; Keaveney form
rows = [
    ("local field, $\\chi/3$ at the laser", f"{abs(chi_laser) / 3:.1e}", "relative change of $\\chi$"),
    ("Lorentz–Lorenz shift, Peyrot form", f"{peyrot / MHZ:.1f} MHz",
     f"{peyrot / abs(LASER_DETUNING):.1e} of the detuning"),
    ("Lorentz–Lorenz shift, Keaveney form", f"{keaveney / MHZ:.1f} MHz",
     f"{keaveney / abs(LASER_DETUNING):.1e} of the detuning"),
    ("cooperative Lamb shift, thick cell (estimate)", f"{keaveney / 4 / MHZ:.1f} MHz",
     f"{keaveney / 4 / abs(LASER_DETUNING):.1e} of the detuning"),
    ("collisional shift (estimate)", f"{COLLISIONAL_SHIFT * density / MHZ:.1f} MHz",
     f"{abs(COLLISIONAL_SHIFT * density / LASER_DETUNING):.1e} of the detuning"),
]
Markdown("| effect | size | at −2.5 GHz |\n|---|---|---|\n" + "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rows))
```

All of these are a few MHz against a 2.5 GHz detuning, and change $\chi$ by at most a few
parts in $10^3$. The local-field factor $\chi/3$ is smaller than the two-level shift over
the detuning because the D2 line spreads its strength over several hyperfine transitions
and both ground levels; it is the form that applies to the model's $\chi$.

## Not negligible

**Radiation trapping.** A photon emitted on resonance is reabsorbed within a few µm (the
resonant absorption length above, {numref}`fig-dense-scales`), so the fluorescence of the pumped atoms does not leave
the beam. In the model it does: spontaneous emission returns the atom to its ground
levels and the photon is lost, unless `Rates.trapping` switches a local trapping rate on
({doc}`../how-to/physics-terms`); {doc}`radiation-trapping` computes the photon transport
for the working cell. Trapped light is nearly unpolarised, so it randomises the Zeeman
populations that the laser aligns; but each photon is re-absorbed on the lines of the
ground level it decayed to, 6.8 GHz from the other one, so it carries on the laser's
hyperfine pumping instead of undoing it ({doc}`../how-to/physics-terms`). Matsko et
al. measured the decay of a Zeeman coherence on the ⁸⁷Rb D1 line with a 2 mm beam and
estimate that reabsorption inside the beam becomes significant above about
$5\times10^{11}$ cm⁻³
([Matsko et al., PRL 87, 133601 (2001), p. 8](https://arxiv.org/pdf/quant-ph/0101147v1#page=8)),
and in optically thick spin-exchange cells "optically thick cells cannot be polarized
without some means of counteracting the relaxation from radiation trapping"; the
remedies they discuss are a large magnetic field or a quenching gas
([Lancor & Walker, PRA 82, 043417 (2010), Sec. V](https://pages.physics.wisc.edu/~tgwalker/096.Quenching.pdf#page=5)).
Our cell has no buffer gas, and its density is far above that onset:

```{code-cell} python
:tags: [remove-input]
print(f"N / onset = {density / TRAPPING_ONSET:.0f}")
```

The light the vapour absorbs at −2.5 GHz is mostly re-emitted on resonance, not at the
laser frequency. In the weak-field limit and in the impact regime, the collisions
redistribute a fraction $\Gamma_\mathrm{self}/(\Gamma + \Gamma_\mathrm{self})$ of the
scattered light to the atomic resonance, and the rest is Rayleigh scattering at the laser
frequency. This is our estimate, from the redistribution rate $w$ with $g = \gamma$ of
[Reynaud & Cohen-Tannoudji (1981), eq. 18](https://www.phys.ens.psl.eu/~cct/articles/dans-livres/collision-effects-1981.pdf#page=6).
That fraction is printed below, with the split of the model's absorption at the laser
computed by switching self-broadening off.

**Impact approximation.** Self-broadening is a dephasing rate only in the impact regime,
$|\Delta| < \omega_w$, with $\omega_w$ the Weisskopf frequency
([Weller et al., J. Phys. B 44, 195006 (2011), Sec. II](https://arxiv.org/pdf/1107.3092#page=2)).
Weller et al. write $\omega_w \approx 2\pi\times\sqrt{v_0^3/3\beta}$, with $v_0$ the most
probable speed and $\beta = \Gamma_\mathrm{self}/N$: the square root, evaluated in s⁻¹, is
$\omega_w/2\pi$ in Hz. They find about 2π × 4 GHz for D1 at their temperatures, and their
measurements stay inside it ("the detunings from resonance accessible with our apparatus
are less than the Weisskopf frequency"). The cell below repeats their D1 number with the
package's $\beta$, then evaluates the same formula for D2 at 150 °C. The laser at −2.5 GHz
is inside the impact regime, but only by a factor of about 1.4: close to its limit. Their
binary-collision condition $N r_w^3 \ll 1$, with $r_w = \sqrt{\beta/2v_0}$, holds
(printed below).

```{code-cell} python
:tags: [remove-input]
chi_natural = weak_field_chi(LASER_DETUNING, rates._replace(self_broadening=0.0))
alpha_natural = k * chi_natural.imag
doppler_factor = math.exp(-((2 * np.pi * LASER_DETUNING / float(rates.doppler_width)) ** 2))


def weisskopf(isotope, line, temperature):
    """omega_w / 2pi in Hz, Weller et al. 2011 Sec. II, and beta = Gamma_self / N in rad m^3/s."""
    line_basis = build_basis(isotope, (line,), "hyperfine")
    line_rates = collision_rates(line_basis, line, temperature, WAIST)
    line_beta = float(line_rates.self_broadening) / float(line_rates.density)
    line_speed = float(line_rates.doppler_width) * line_basis.wavelength[line] / (2 * np.pi)
    return math.sqrt(line_speed**3 / (3 * line_beta)), line_beta


weller_d1 = [weisskopf(WELLER_ISOTOPE, "D1", t)[0] for t in WELLER_TEMPERATURES]
omega_w, beta = weisskopf("Rb87", "D2", TEMPERATURE)
r_w = math.sqrt(beta / (2 * speed))  # m
warm_rates = collision_rates(basis, "D2", TEMPERATURE + TEMPERATURE_STEP, WAIST)
alpha_warm = k * weak_field_chi(LASER_DETUNING, warm_rates).imag
print(f"Doppler factor exp(-(Delta/ku)^2) at {LASER_DETUNING / GHZ:+.1f} GHz: {doppler_factor:.0e}")
print(f"absorption at {LASER_DETUNING / GHZ:+.1f} GHz: {alpha_laser:.1f} m^-1, "
      f"{1 - alpha_natural / alpha_laser:.0%} from self-broadening, {alpha_natural / alpha_laser:.0%} natural")
print(f"impact-limit redistributed fraction Gamma_self / (Gamma + Gamma_self) = {gamma_self / (gamma + gamma_self):.0%}")
print(f"Weller's D1 case ({WELLER_ISOTOPE}, {WELLER_TEMPERATURES[0] - 273.15:.0f}-{WELLER_TEMPERATURES[1] - 273.15:.0f} C): "
      f"omega_w / 2pi = {weller_d1[0] / GHZ:.1f}-{weller_d1[1] / GHZ:.1f} GHz (they quote about 4 GHz)")
print(f"D2 at {TEMPERATURE - 273.15:.0f} C: omega_w / 2pi = {omega_w / GHZ:.1f} GHz, "
      f"{omega_w / abs(LASER_DETUNING):.2f} times the laser detuning")
print(f"r_w = {r_w * 1e9:.0f} nm, N r_w^3 = {density * r_w**3:.1e}")
print(f"weak-field transmission of the {CELL_LENGTH * 100:.0f} cm cell: {math.exp(-alpha_laser * CELL_LENGTH):.1e}; "
      f"natural wing only {math.exp(-alpha_natural * CELL_LENGTH):.1e}")
print(f"per +{TEMPERATURE_STEP:.0f} K: density +{float(warm_rates.density) / density - 1:.1%}, "
      f"alpha L +{(alpha_warm - alpha_laser) * CELL_LENGTH:.2f}, "
      f"transmission x {math.exp(-(alpha_warm - alpha_laser) * CELL_LENGTH):.2f}")
```

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-dense-wing
    caption: |
      The weak-field absorption $\alpha$ of the model (blue) between the F = 2 lines and the laser
      (orange), and with self-broadening switched off (dashed): at the laser the gap (arrow) is
      the share of the self-broadened wing. In the grey band the detuning from F = 2 → F′ = 3 is
      beyond the Weisskopf frequency $\omega_w$ computed above, outside the impact regime, where
      the wing is no longer this Lorentzian. The detuning axis, and with it the edge of the band,
      is measured from F = 2 → F′ = 3, the page's convention. Computed with the page's
      susceptibility.
---
from cartoons import wing_figure

WING_SPAN = (-5.0e9, 1.0e9)  # Hz from F2_F3p: past the impact edge, the laser and the F = 2 lines
WING_POINTS = 241  # detunings of the curves, 25 MHz apart

assert round(omega_w / abs(LASER_DETUNING), 1) == 1.4  # "only by a factor of about 1.4"
assert alpha_natural < alpha_laser / 2  # "most of it comes from self-broadening"
wing = np.linspace(*WING_SPAN, WING_POINTS)
natural_rates = rates._replace(self_broadening=0.0)
wing_figure(
    wing / GHZ,
    np.array([k * weak_field_chi(d, rates).imag for d in wing]),
    np.array([k * weak_field_chi(d, natural_rates).imag for d in wing]),
    LASER_DETUNING / GHZ,
    -omega_w / GHZ,
    f"self-broadening\n{1 - alpha_natural / alpha_laser:.0%}",
)
plt.show()
```

At −2.5 GHz the Doppler-resonant atoms contribute nothing (the Gaussian factor above),
so the model's absorption is all Lorentzian wing, and most of it comes from
self-broadening ({numref}`fig-dense-wing`). Outside the impact regime the wing is not a Lorentzian of width
$\Gamma_\mathrm{self}$: the redistribution and absorption rates then depend on the
detuning through two different effective parameters, and the Bloch equations with a
fixed dephasing rate cannot reproduce both
([Reynaud & Cohen-Tannoudji (1981), eqs. 18–19](https://www.phys.ens.psl.eu/~cct/articles/dans-livres/collision-effects-1981.pdf#page=6)).
We found no measurement of the self-broadened Rb D2 wing between 1 and 4 GHz.

## The decisive measurement

The weak-field transmission of the 20 cm cell at −2.5 GHz tests both points at once. The
model, with the impact-limit wing, gives $10^{-5}$; the natural wing alone would give
about 1 % (printed above). A measured value between the two would size the self-broadened
wing at this detuning, and with it the share of absorbed light that is re-emitted on
resonance and trapped. The measurement needs the vapour temperature to a fraction of a
kelvin: at an optical depth of 11.5 one kelvin changes $\alpha L$ by about 1, a factor of
about 2.6 in transmission (printed above), because the density and the self-broadening
both grow with it.
