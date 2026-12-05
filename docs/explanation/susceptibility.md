---
file_format: mystnb
kernelspec:
  name: python3
---

# From density matrix to refractive index

```{code-cell} python
:tags: [remove-cell]
import figstyle
import matplotlib.pyplot as plt
import numpy as np

%config InlineBackend.figure_formats = ["svg"]
figstyle.apply()
```

## Susceptibility

The light field $E = \tfrac12\mathcal{E}e^{-i\omega t} + \mathrm{c.c.}$ drives a
polarisation $P = \varepsilon_0\chi E$ of the vapour. For a single transition of dipole
$\mu$, $\chi = 2N\mu\rho_{eg}/(\varepsilon_0\mathcal{E})$
([Aladjidi 2023, §3.2.1](https://theses.hal.science/tel-04391272)), with $N$ the number
density of the isotope and $\rho_{eg}$ the steady-state optical coherence ({doc}`obe`). alkalichi
sums this over all the $\pi$ transitions of the D2 line, with $\mu$ written in units of the
reduced dipole $d = \langle J\|er\|J'\rangle$ = 3.584 × 10⁻²⁹ C m
([Steck Table 7](https://steck.us/alkalidata/rubidium87numbers.pdf#page=20)), and averages over
velocities with weights $w_v$ ({doc}`doppler`):

$$
\chi(I) = \frac{2Nd^2}{\varepsilon_0\hbar}\sum_v w_v\,
\frac{\sum_{g,e} (D_\pi)_{ge}\,\rho^{(v)}_{eg}(I)}{\Omega(I)},
\qquad \Omega = \frac{d}{\hbar}\sqrt{\frac{2I}{c\varepsilon_0}},
$$

where $(D_\pi)_{ge}$ is the $\pi$ dipole matrix element between the ground sublevel $g$
and the excited sublevel $e$ in units of $d$, $\rho^{(v)}$ the steady state of the
velocity class $v$, $\Omega$ the Rabi frequency of the reduced dipole at intensity $I$,
$c$ the speed of light, $\varepsilon_0$ the vacuum permittivity and $\hbar$ the reduced
Planck constant ({func}`~alkalichi.susceptibility.chi_prefactor`,
{func}`~alkalichi.susceptibility.rabi_frequency`). Since $\rho_{eg} \propto \Omega$ at
weak field, the ratio has a finite limit; alkalichi computes $\chi(0)$ from the exact
derivative of the steady state at $\Omega = 0$
({func}`~alkalichi.susceptibility.linear_susceptibility`), and the initial slope
$\mathrm{d}\chi/\mathrm{d}I$ at $I = 0$ from its third derivative
({func}`~alkalichi.susceptibility.intensity_slope`).

## Index and absorption

The field propagates as $e^{i n k z}$ with $n = \sqrt{1+\chi}$ and $k = 2\pi/\lambda$
the vacuum wavenumber. Here $|\chi| \lesssim 10^{-2}$, so to first order

$$
n - 1 \simeq \tfrac12\operatorname{Re}\chi, \qquad
\alpha = k\operatorname{Im}\chi,
$$

with $\alpha$ the attenuation coefficient of the **intensity**,
$\mathrm{d}I/\mathrm{d}z = -\alpha I$. The thesis defines
$\alpha = k_0\operatorname{Im}\sqrt{1+\chi}$ (§1.1.1), which is the attenuation of the
field amplitude, half of this one. A positive $\operatorname{Im}\chi$ is absorption; a
laser below resonance (red detuned) sees $\operatorname{Re}\chi > 0$.

## An estimate by hand

Far from resonance, where the laser is many Doppler and homogeneous widths from every
transition, each Lorentzian of the weak-field $\chi$ ({doc}`physical-system`) reduces
to its wing, and the velocity average to the atom at rest:

$$
\chi(0) \approx \frac{Nd^2}{\varepsilon_0\hbar}\sum_{g,e}
\frac{\rho^\mathrm{th}_{gg}\,(D_\pi)_{ge}^2}{\omega_e - \omega_g - \Delta}.
$$

The crudest form puts every atom at the same detuning $\Delta$:
$\chi(0) \approx s\,Nd^2/(\varepsilon_0\hbar|\Delta|)$, with
$s = \sum_{g,e}\rho^\mathrm{th}_{gg}(D_\pi)_{ge}^2$ the total $\pi$ strength. For the
reference regime (150 °C, $w$ = 2.23 mm, −2 GHz from F = 2 → F′ = 3):

```{code-cell} python
:tags: [remove-input]
import math

from alkalichi.constants import HBAR, VACUUM_PERMITTIVITY
from alkalichi.susceptibility import collision_rates, core_detuning
from alkalichi.table import build_chi_table, production_basis

estimate_basis = production_basis()
estimate_rates = collision_rates(estimate_basis, "D2", 273.15 + 150.0, 2.23e-3)
density, dipole_d = float(estimate_rates.density), estimate_basis.reduced_dipole["D2"]
scale = density * dipole_d**2 / (VACUUM_PERMITTIVITY * HBAR)  # N d^2 / (eps0 hbar), s^-1
g, e = np.asarray(estimate_basis.ground), np.asarray(estimate_basis.excited["D2"])
weight = np.asarray(estimate_basis.rho_thermal)[g][:, None] * np.asarray(estimate_basis.pi_dipole["D2"])[np.ix_(g, e)] ** 2
energy = np.asarray(estimate_basis.energy)
offset = energy[e][None, :] - energy[g][:, None]  # omega_e - omega_g, rad/s
lab = -2.0e9  # Hz from F = 2 -> F' = 3
model = build_chi_table(273.15 + 150.0, 2.23e-3, lab, intensity_max=10.0, points_per_decade=1).chi_zero
print(f"N = {density:.3e} m^-3, d = {dipole_d:.3e} C m, N d^2/(eps0 hbar) = {scale:.3e} s^-1, s = {weight.sum():.4f}")
print(f"Gamma_t = {float(estimate_rates.transit):.3e} s^-1 and the other widths drop out of the wing")
print(f"one detuning, s N d^2 / (eps0 hbar 2 pi x 2 GHz): Re chi = {scale * weight.sum() / (2 * math.pi * abs(lab)):.3e}")
print(f"every transition at its own detuning:            Re chi = {scale * np.sum(weight / (offset - float(core_detuning(estimate_basis, lab)))):.3e}")
print(f"model chi(0) (build_chi_table):                   Re chi = {model.real:.3e}, Im chi = {model.imag:.2e}")
```

The crude form overestimates $\chi$ because the F = 1 atoms, 3/8 of the total, sit
6.8 GHz further away. With each transition at its own detuning the estimate is within a
few per cent of the model; the rest is the Doppler average, which adds a term of order
$(ku/\Delta)^2$. $\operatorname{Im}\chi$ is more than two hundred times smaller than
$\operatorname{Re}\chi$ here: the far-wing absorption falls off as $1/\Delta^2$ and the
index as $1/\Delta$.

## The spectrum

The figure shows $n - 1$ and $\alpha$ against the laser detuning across the whole D2 line
of the reference cell (150 °C, $w = 2.23$ mm), at weak field and at three intensities,
with a zoom on the F = 2 group. Dashed lines mark the hyperfine transitions; the level
structure is drawn in {doc}`physical-system`.

```{code-cell} python
:tags: [remove-input]
import jax
import jax.numpy as jnp

from alkalichi.constants import DETUNING_REFERENCES, HZ_PER_MHZ, RB87
from alkalichi.doppler import convolution_grid, doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import (
    chi_prefactor,
    coherence,
    coherence_slope,
    collision_rates,
    core_detuning,
    default_velocity_points,
    rabi_frequency,
    susceptibility,
)
from alkalichi.table import doppler_tolerance, production_basis

TEMPERATURE = 273.15 + 150.0  # K, reference cell
WAIST = 2.23e-3  # m, 1/e^2 radius of the reference beam
SPAN = (-5.0e9, 8.0e9)  # Hz from F = 2 -> F' = 3: both ground manifolds
ZOOM = (-1.0, 0.6)  # GHz from F = 2 -> F' = 3: the F = 2 group
INTENSITIES = (1e2, 1e4, 1e6)  # W/m^2, from nearly linear to power broadened
WING_DETUNINGS = (-2.0e9, -5.0e9)  # Hz, the experiments' range, for the printed index change
REFERENCE_DETUNING = -2.0e9  # Hz, the reference regime of these pages
POINTS_PER_LINEWIDTH = 4  # class-grid nodes per homogeneous FWHM
TABLE_POINTS_PER_DECADE = 32  # intensity nodes of the table used for the I_s inversion
INVERSION_FLOOR = 10.0  # W/m^2; below, both I_s inversions are ratios of tiny differences
SATURATION_UNIT = 1e5  # W/m^2 per axis unit of the I_s figure: O(1) ticks


def homogeneous_fwhm_hz(basis, rates):
    """Full width at half maximum of one velocity class, 2 gamma_perp / 2 pi, Hz."""
    gamma_perp = (basis.decay_rate["D2"] + float(rates.self_broadening)) / 2 + float(rates.transit)
    return 2 * gamma_perp / (2 * np.pi)


def weak_field(delta, sup, rates, prefactor):
    """Linear chi of every class, from the exact slope of the coherence at Omega = 0."""
    return prefactor * np.asarray(jax.jit(jax.vmap(lambda d: coherence_slope(sup, "D2", d, rates)))(delta))


def at_intensity(delta, rabi, sup, rates, prefactor):
    """chi of every class at one Rabi frequency, rad/s."""
    solve = jax.jit(jax.vmap(lambda d: coherence(rabi, sup=sup, line="D2", detuning=d, rates=rates)))
    return prefactor * np.asarray(solve(delta)) / rabi


def hyperfine_transitions():
    """(F, F') mapped to the transition frequency in GHz from F = 2 -> F' = 3, pi light (|F' - F| <= 1)."""
    ground, excited = RB87.ground_shift, RB87.lines["D2"].excited_shift
    offset = RB87.lines["D2"].frequency - DETUNING_REFERENCES["F2_F3p"].frequency
    return {
        (f, fp): (offset + HZ_PER_MHZ * (excited[fp] - ground[f])) / 1e9
        for f in ground
        for fp in excited
        if abs(fp - f) <= 1
    }


def mark_transitions(ax, transitions, lo, hi):
    """Dashed vertical line at each transition inside [lo, hi] GHz."""
    for at in transitions.values():
        if lo <= at <= hi:
            ax.axvline(at, **figstyle.TRANSITION_STYLE)


def label_top(ax, positions, labels, title):
    """Writes labels at positions on a top axis named title."""
    top = ax.secondary_xaxis("top")
    top.set_xticks(positions, labels, fontsize=figstyle.LEGEND_SIZE)
    top.set_xlabel(title, fontsize=figstyle.LEGEND_SIZE)
    top.tick_params(length=0, pad=1)


basis = production_basis()
sup = build_superoperators(basis)
rates = collision_rates(basis, "D2", TEMPERATURE, WAIST)
dipole = basis.reduced_dipole["D2"]
prefactor = float(chi_prefactor(rates.density, dipole))
k = 2 * np.pi / basis.wavelength["D2"]
doppler_width_hz = float(rates.doppler_width) / (2 * np.pi)  # k u / 2 pi
step = homogeneous_fwhm_hz(basis, rates) / POINTS_PER_LINEWIDTH
laser, classes, gauss = convolution_grid(SPAN, step, doppler_width_hz)
class_delta = jnp.asarray(core_detuning(basis, classes))

spectra = {"weak field": np.convolve(weak_field(class_delta, sup, rates, prefactor), gauss, mode="valid")}
for intensity in INTENSITIES:
    chi_class = at_intensity(class_delta, float(rabi_frequency(intensity, dipole)), sup, rates, prefactor)
    spectra[intensity] = np.convolve(chi_class, gauss, mode="valid")

# Check one point against susceptibility on its own default mesh.
check = np.argmin(abs(laser - REFERENCE_DETUNING))
delta_check = core_detuning(basis, laser[check])
n_check = default_velocity_points(basis, "D2", rates, delta_check, doppler_tolerance(basis.wavelength["D2"]))
mesh = tuple(jnp.asarray(a) for a in doppler_mesh(n_check))
reference = complex(susceptibility(INTENSITIES[1], basis=basis, sup=sup, line="D2", delta=delta_check, rates=rates, mesh=mesh))
print(f"at {laser[check] / 1e9:.3f} GHz, {INTENSITIES[1]:.0e} W/m^2: relative difference to susceptibility "
      f"{abs(spectra[INTENSITIES[1]][check] / reference - 1):.1e}")

transitions = hyperfine_transitions()
fig = plt.figure(figsize=figstyle.TALL_FIGSIZE, layout="constrained")
panels = fig.subfigures()  # its supxlabel sits above the legend outside the figure bottom
axes = panels.subplots(2, 2, sharex="col", width_ratios=(1.7, 1))
for col, (lo, hi) in enumerate([(SPAN[0] / 1e9, SPAN[1] / 1e9), ZOOM]):
    keep = (laser / 1e9 >= lo) & (laser / 1e9 <= hi)
    for (key, chi), color in zip(spectra.items(), figstyle.intensity_shades(len(spectra)), strict=True):
        label = key if isinstance(key, str) else f"$10^{{{np.log10(key):.0f}}}$ W/m$^2$"
        axes[0, col].plot(laser[keep] / 1e9, 0.5 * chi[keep].real * 1e3, color=color, label=label)
        axes[1, col].semilogy(laser[keep] / 1e9, k * chi[keep].imag, color=color)
    for row in range(2):
        mark_transitions(axes[row, col], transitions, lo, hi)
centres = [np.mean([at for (f, _), at in transitions.items() if f == g]) for g in (2, 1)]
label_top(axes[0, 0], centres, ["from F = 2", "from F = 1"], "")
zoomed = {fp: at for (f, fp), at in transitions.items() if f == 2 and ZOOM[0] <= at <= ZOOM[1]}
label_top(axes[0, 1], list(zoomed.values()), [f"{fp}" for fp in zoomed], "F = 2 → F′")
axes[0, 0].set(ylabel=r"index $n - 1$ ($10^{-3}$)")
axes[1, 0].set(ylabel=r"absorption $\alpha$ (m$^{-1}$)")
panels.supxlabel(figstyle.DETUNING_LABEL, fontsize=plt.rcParams["axes.labelsize"])
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=len(spectra))
plt.show()
for intensity in INTENSITIES:
    rabi_mhz = float(rabi_frequency(intensity, dipole)) / (2 * np.pi * 1e6)
    change = [abs(spectra[intensity][j].real / spectra["weak field"][j].real - 1)
              for j in (np.argmin(abs(laser - d)) for d in WING_DETUNINGS)]
    print(f"{intensity:.0e} W/m^2: Omega / 2 pi = {rabi_mhz:.0f} MHz; change of n - 1 from weak field "
          + ", ".join(f"{100 * c:.1f} % at {d / 1e9:g} GHz" for c, d in zip(change, WING_DETUNINGS, strict=True)))
```

At weak field each ground level gives one Doppler-broadened group: adjacent hyperfine
lines of a group lie closer together than the Doppler width $ku/2\pi$ = 365 MHz (157 and
267 MHz apart from F = 2, 72 and 157 MHz from F = 1), so they merge into a single absorption peak with the dispersive $n - 1$ around it, positive
below resonance and negative above. The F = 2 group is the stronger one because it holds
5/8 of the atoms. As the intensity grows, the light empties the ground level it is tuned
to into the other one (optical pumping, {doc}`obe`): near each group the absorption drops
by orders of magnitude and the dispersion flattens. Far in the wings, where the experiments
work (−2 to −5 GHz), the same pumping changes $n - 1$ much less (printed above): by
3.9 % at −2 GHz and 0.3 % at −5 GHz for $10^4$ W/m², by 51 % and 13 % for
$10^6$ W/m². This change is the nonlinear index. At $10^6$ W/m² the Rabi frequency (printed above) exceeds the Doppler
width, and the whole spectrum is power broadened.

The spectrum averages each velocity class once over a uniform grid of class detunings
instead of calling {func}`~alkalichi.susceptibility.susceptibility` at every laser
detuning (see {doc}`doppler`); the printed check compares one point with it.

## Index and absorption against intensity

{doc}`../tutorials/first-table` plots $\Delta n(I) = \tfrac12\operatorname{Re}[\chi(I) - \chi(0)]$
and $\alpha(I)$ for the reference regime. $\Delta n$ is negative (self-defocusing): red
of resonance the vapour raises the index, and the light lowers that contribution by
pumping atoms out of the F = 2 ground level it is tuned closest to, into F = 1, whose
transitions lie about 6.8 GHz higher. At low intensity $\Delta n$ grows linearly,
$\Delta n \simeq n_2 I$; it then saturates, and the absorption drops by the same
pumping. The two do not saturate with the same law (next section).

For the transmission of the cell this has a limited effect. At low intensity the cell
follows the Beer–Lambert law with the weak-field $\chi(0)$: at 2 GHz from resonance
this dense vapour is opaque over 20 cm ({doc}`physical-system`). At high intensity
optical pumping bleaches the entrance of the cell and the transmission rises, but it
stays small, because the beam weakens as it is absorbed and the pumping with it
({doc}`../how-to/use-table` integrates this for a plane wave). A real Gaussian beam also
diffracts and self-defocuses, which needs a propagation ({doc}`tiers`).

## Scans of detuning, temperature and waist

Towards resonance, the weak-field index $n - 1$ grows as $1/|\Delta|$ in the wing of
each line and the linear absorption $\alpha_0$ as $1/\Delta^2$. The nonlinear index
change needs both: the light must pump atoms, at a rate that follows the absorption, and
each pumped atom changes the index by an amount that follows $n - 1$. It therefore grows
towards resonance faster than $\alpha_0$, so a detuning nearer resonance buys more index
change per unit of absorption; {doc}`../how-to/cell-parameters` measures both power laws
on tables. Nearer resonance the pumping rate per unit intensity is larger, so the index
change also saturates at lower intensity.

The temperature sets the density, hence the size of $\chi$, and the collision rates.
The waist sets only the transit rate: a larger waist means a slower transit, so pumped
atoms stay longer in the beam, the pumping builds up further, and the index change
saturates at lower intensity.

## Why χ(I) is not a Kerr law

The usual model of a hot vapour is a saturable Kerr medium. The thesis (§3.3.3) uses
$\Delta n = n_2 I/(1+I/I_s)$; the comparison model below also gives the absorption the same
saturation intensity $I_s$:

$$
\Delta n(I) = \frac{n_2 I}{1 + I/I_s}, \qquad \alpha(I) = \frac{\alpha_0}{1 + I/I_s}.
$$

If this held, inverting each relation with the exact $\chi(I)$ would give the same
constant $I_s$ at every intensity. The figure does this inversion for the reference
regime (150 °C, $w = 2.23$ mm, −2 GHz from F = 2 → F′ = 3), with $n_2$ the exact initial
slope $\tfrac12\operatorname{Re}\,\mathrm{d}\chi/\mathrm{d}I$ and $\alpha_0 = k\operatorname{Im}\chi(0)$.

```{code-cell} python
:tags: [remove-input]
from alkalichi.susceptibility import intensity_slope
from alkalichi.table import build_chi_table, table_intensities

table = build_chi_table(TEMPERATURE, WAIST, REFERENCE_DETUNING, points_per_decade=TABLE_POINTS_PER_DECADE)
intensity = table_intensities(table.intensity_min, table.intensity_max, table.n_points)
slope = complex(intensity_slope(
    basis=basis, sup=sup, line="D2", delta=core_detuning(basis, REFERENCE_DETUNING), rates=rates,
    mesh=tuple(jnp.asarray(a) for a in doppler_mesh(table.n_velocity))))
delta_n = 0.5 * (table.chi.real - table.chi_zero.real)
n2 = 0.5 * slope.real
saturation_index = intensity / (n2 * intensity / delta_n - 1)
saturation_absorption = intensity / (table.chi_zero.imag / table.chi.imag - 1)
keep = intensity >= INVERSION_FLOOR

fig, ax = plt.subplots(layout="constrained")
ax.semilogx(intensity[keep], saturation_index[keep] / SATURATION_UNIT, color="C0",
            label=r"from the index, $\Delta n(I)$")
ax.semilogx(intensity[keep], saturation_absorption[keep] / SATURATION_UNIT, color="C3", ls="--",
            label=r"from the absorption, $\alpha(I)$")
ax.set(xlabel="intensity $I$ (W/m$^2$)", ylabel="effective saturation intensity $I_s$ ($10^5$ W/m$^2$)")
ax.legend(loc="upper left")
plt.show()
print(f"n2 = {n2:.3e} m^2/W, alpha_0 = {k * table.chi_zero.imag:.1f} m^-1")
ratio = saturation_absorption[keep] / saturation_index[keep]
print(f"I_s(absorption) / I_s(index) from {ratio[0]:.2f} to {ratio[-1]:.2f}")
```

The two effective saturation intensities differ by a factor that grows across the range
(printed above), and neither is constant. The physical reason is optical
pumping between two ground levels: atoms pumped out of F = 2 are not removed, they move
to F = 1, whose transitions are 6.8 GHz further. There they still contribute to the
index, which falls off as $1/\Delta$, but hardly to the absorption, which falls off as
$1/\Delta^2$. Index and absorption therefore saturate with different laws, and the
Doppler average mixes velocity classes that saturate at different intensities.
This is why alkalichi returns the full complex $\chi(I)$ as a table, and why the medium
step of a propagation should use it directly ({doc}`tiers`).
