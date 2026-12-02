---
file_format: mystnb
kernelspec:
  name: python3
---

# Notation and units

The symbols used across these pages, with their unit and where they live in the code.
Arguments and attributes are SI, except the lab detuning, which is in Hz.

## Symbols

| Symbol | Meaning | Unit | In the code |
|---|---|---|---|
| $I$ | light intensity | W/m² | `intensity` arguments; the grid of {class}`~alkalichi.table.ChiTable` |
| $I_n$ | nuclear spin | — | {doc}`../explanation/obe`, {doc}`../explanation/saturated-absorption` |
| $I_s$ | saturation intensity of the fit $\Delta n = n_2 I/(1 + I/I_s)$ | W/m² | {doc}`../explanation/susceptibility` |
| $\lambda$, $k$ | wavelength of the line, optical wavenumber $2\pi/\lambda$ | m, rad/m | `ChiTable.wavelength`, `Basis.wavelength[line]` |
| $d$ | reduced dipole $\langle J\Vert er\Vert J'\rangle$ | C m | `Basis.reduced_dipole[line]` |
| $\Omega$ | Rabi frequency $d\sqrt{2I/(c\varepsilon_0)}/\hbar$ | rad/s | {func}`~alkalichi.susceptibility.rabi_frequency` |
| $\Gamma$ | natural decay rate of the excited state | s⁻¹ | `Basis.decay_rate[line]` |
| $\Gamma_\mathrm{self}$ | self-broadening rate | s⁻¹ | `Rates.self_broadening` |
| $\Gamma_t$ | transit rate | s⁻¹ | `Rates.transit` |
| $R_\mathrm{SE}$ | spin-exchange rate | s⁻¹ | `Rates.ground_relaxation` |
| $\gamma_\perp$ | half width of the optical coherence, $(\Gamma + \Gamma_\mathrm{self})/2 + \Gamma_t$ | s⁻¹ | — |
| $\gamma_c$ | rate of velocity-randomising collisions in tier 2 (default $R_\mathrm{SE}$) | s⁻¹ | `Transport.rate` |
| $T$ | cell temperature | K | `temperature` arguments |
| $N$ | number density of the isotope | m⁻³ | `Rates.density`, {func}`~alkalichi.rates.number_density` |
| $u$ | most probable speed $\sqrt{2k_BT/m}$ | m/s | {func}`~alkalichi.rates.most_probable_speed`, `Transport.speed` |
| $ku$ | Doppler width | rad/s | `Rates.doppler_width` |
| $v$ | atomic velocity along the beam | m/s | velocity classes, `n_velocity` |
| $\ell$ | mean free path $u/\gamma_c$ | m | — |
| $w$ | beam waist, 1/e² intensity radius | m | `waist` arguments |
| $R$, $L$ | inner radius and length of the cell | m | `Transport.cell_radius`; $L$ = 0.2 m in these pages |
| $q$ | transverse Fourier wavenumber of tier 2 | rad/m | `PlaneGrid.wavenumber()` |
| $\delta$ | lab detuning of the laser from a named reference | Hz | `detuning` arguments |
| $\Delta$ | core detuning $\omega_L - \omega_0$ | rad/s | {func}`~alkalichi.susceptibility.core_detuning` |
| $\chi$ | electric susceptibility (dimensionless) | — | `ChiTable.chi`, `ChiTable.chi_zero` |
| $\Delta n$ | index change $\tfrac12\operatorname{Re}[\chi(I) - \chi(0)]$ | — | — |
| $n_2$ | Kerr coefficient, $\Delta n/I$ at low intensity | m²/W | — |
| $\alpha$, $\alpha_0$ | intensity absorption coefficient $k\operatorname{Im}\chi(I)$, its weak-field value | m⁻¹ | — |
| $\nu_h$ | natural half width $\Gamma/4\pi$ of a saturated-absorption line | Hz | {doc}`../explanation/saturated-absorption` |

All rates are angular frequencies in s⁻¹ (rad/s), not Hz: on D2,

```{code-cell} python
import math

from alkalichi.table import production_basis

basis = production_basis()  # the default basis: Rb87, D2, Zeeman sublevels
gamma = basis.decay_rate["D2"]
print(f"Gamma = {gamma:.4e} s^-1 = 2 pi x {gamma / (2 * math.pi) / 1e6:.4f} MHz")
```

## Detuning conventions

{func}`~alkalichi.susceptibility.core_detuning` maps a lab detuning $\delta$ from the
reference frequency $f_\mathrm{ref}$ to the core detuning $\Delta$ from the centroid $f_0$
of the reference's line:

$$\Delta = 2\pi\,(\delta + f_\mathrm{ref} - f_0).$$

```{eval-rst}
.. py:data:: DETUNING_REFERENCES
   :module: alkalichi.constants

   Named absolute frequencies a lab detuning is measured from: name mapped to a
   :class:`~alkalichi.constants.DetuningReference` (line, frequency in Hz).

.. py:data:: DEFAULT_DETUNING_REFERENCE
   :module: alkalichi.constants

   Name of the reference used when ``detuning_reference`` is not given: ``"F2_F3p"``,
   the ⁸⁷Rb F = 2 → F′ = 3 transition of D2.
```
