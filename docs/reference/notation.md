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
| $I_\mathrm{sat}(\Delta)$ | intensity that halves $\chi$ of a two-level atom at the detuning $\Delta$; not the fitted $I_s$ | W/m² | {doc}`../derivations/two-level` |
| $\lambda$, $k$ | wavelength of the line, optical wavenumber $2\pi/\lambda$ | m, rad/m | `ChiTable.wavelength`, `Basis.wavelength[line]` |
| $d$ | reduced dipole $\langle J\Vert er\Vert J'\rangle$ | C m | `Basis.reduced_dipole[line]` |
| $\Omega$ | Rabi frequency $d\sqrt{2I/(c\varepsilon_0)}/\hbar$ | rad/s | {func}`~alkalichi.susceptibility.rabi_frequency` |
| $\Omega_s$ | saturation Rabi frequency of the open Λ, in place of $\sqrt{\gamma_\perp\Gamma_1}$ | rad/s | {doc}`../derivations/lambda-kerr` |
| $a_1$, $a_3$ | linear and cubic Taylor coefficients of the coherence, $\rho_{eg} = a_1\Omega + a_3\Omega^3 + \dots$ | s, s³ | {func}`~alkalichi.susceptibility.coherence_slope`, {func}`~alkalichi.susceptibility.coherence_cubic` |
| $\Gamma$ | natural decay rate of the excited state | s⁻¹ | `Basis.decay_rate[line]` |
| $\Gamma_\mathrm{self}$ | self-broadening rate | s⁻¹ | `Rates.self_broadening` |
| $\Gamma_t$ | transit rate | s⁻¹ | `Rates.transit` |
| $\Gamma_1$ | decay rate of the excited population, $\Gamma + \Gamma_t$ | s⁻¹ | {doc}`../derivations/two-level` |
| $R_\mathrm{SE}$ | spin-exchange rate | s⁻¹ | `Rates.ground_relaxation` |
| $R_\mathrm{trap}$ | radiation-trapping rate: absorption rate of a ground-state atom in the re-absorbed, unpolarised, isotropic light, flat across each group of lines F′ → F; one rate $R_{\mathrm{trap},F}$ per ground level F | s⁻¹ | `Rates.trapping`, {func}`~alkalichi.liouvillian.trapping_complex` |
| $f$ | trapping factor: fraction of the trapped photons (the share $p$ of the laser-excited emission and all the trapping-excited emission) absorbed again on the spot, $R_{\mathrm{trap},F}\langle a_F\rangle = f_F\Gamma\,(p\langle e_F\rangle + (1-p)\langle e_F^\mathrm{trap}\rangle)$ ($a_F$ net uptake), $0 \le f_F < 1$, scalar or one per ground F | — | `trapping_factor` of {func}`~alkalichi.table.build_chi_table`, {func}`~alkalichi.susceptibility.trapping_fixed_point` |
| $p$ | share of the laser-excited emission that collisions redistribute onto the line and trapping takes, $\Gamma_\mathrm{self}/(\Gamma+\Gamma_\mathrm{self})$ (0.632 at 150 °C) | — | {func}`~alkalichi.rates.redistributed_share` |
| $\langle e_F^\mathrm{trap}\rangle$ | part of $\langle e_F\rangle$ excited by the trapped light, $\sum_G T_{GF}\,R_{\mathrm{trap},G}\langle a_G\rangle/\Gamma$ with $T = qC$, $q = \Gamma/(\Gamma+\Gamma_t)$ | — | {func}`~alkalichi.liouvillian.component_transfer` |
| $\langle n_e\rangle$ | Doppler-averaged excited population per atom | — | {func}`~alkalichi.susceptibility.excited_population` |
| $\gamma_\perp$ | half width of the optical coherence, $(\Gamma + \Gamma_\mathrm{self})/2 + \Gamma_t$ | s⁻¹ | — |
| $\gamma_c$ | rate of velocity-changing collisions in tier 2, $N\sigma_\mathrm{vc}\langle v_\mathrm{rel}\rangle$ = $R_\mathrm{SE}\,\sigma_\mathrm{vc}/\sigma_\mathrm{SE}$ (12.2 $R_\mathrm{SE}$ by default): the velocity is redrawn, the internal state kept | s⁻¹ | `Transport.rate`, {func}`~alkalichi.nonlocal_chi.default_transport` |
| $\sigma_\mathrm{SE}$ | spin-exchange cross-section, 2.05e-18 | m² | {data}`~alkalichi.constants.SPIN_EXCHANGE_CROSS_SECTION` |
| $\sigma_\mathrm{vc}$ | velocity-changing cross-section, default 2.5e-17; its source and uncertainty are in {doc}`approximations` (tier 3) | m² | {data}`~alkalichi.constants.VELOCITY_CHANGING_CROSS_SECTION`, `velocity_changing_cross_section` of {func}`~alkalichi.nonlocal_chi.default_transport` |
| $T$ | cell temperature | K | `temperature` arguments |
| $N$ | number density of the isotope, $\eta N_\mathrm{Rb}$ | m⁻³ | `Rates.density` |
| $N_\mathrm{Rb}$ | number density of all Rb atoms, from the vapour pressure; sets $\Gamma_\mathrm{self}$, $R_\mathrm{SE}$ and $\gamma_c$ | m⁻³ | {func}`~alkalichi.rates.number_density`, `Kinetics.density` |
| $\eta$ | isotope fraction: share of the Rb atoms that are the basis isotope, 1 (default) in a pure cell | — | `isotope_fraction` of {func}`~alkalichi.susceptibility.collision_rates` |
| $u$ | most probable speed $\sqrt{2k_BT/m}$ | m/s | {func}`~alkalichi.rates.most_probable_speed`, `Transport.speed` |
| $ku$ | Doppler width | rad/s | `Rates.doppler_width` |
| $v$ | atomic velocity along the beam | m/s | velocity classes, `n_velocity` |
| $\ell$ | transport length $u/\gamma_c$, the most probable speed times the mean time between collisions, 0.248 mm at 150 °C by default; the mean free path $1/(\sqrt2 N\sigma_\mathrm{vc})$, at the mean speed $2u/\sqrt\pi$, is $2/\sqrt\pi$ times longer (0.280 mm) | m | — |
| $F$, $F'$ | total angular momentum of a ground and of an excited hyperfine level, as in F = 2 → F′ = 3 | — | — |
| $G$, $\tilde G(q)$ | transport kernel of tier 2, $F = G\circledast Q$ ([Skupin et al., eq. (10)](https://arxiv.org/pdf/physics/0612200v1#page=3)), and its Fourier transform, $\tilde G(0) = 1/\gamma_c$ | s/m², s | {func}`~alkalichi.ballistic.kernel`, {func}`~alkalichi.ballistic.kernel_multiplier` |
| $S$, $S_j$ | local pumping generator of tier 2 at the intensity $I$, of the Doppler class $j$ | s⁻¹ | `generator` of {class}`~alkalichi.pumping.PumpingTable` |
| $M$, $Q$ | Maxwellian of $v_\perp$, $e^{-v_\perp^2/u^2}/\pi u^2$, and source $Q = (\gamma_c + S)F + s$ of the tier-2 kinetic equation | s²/m², s⁻¹ | {doc}`../derivations/ballistic-kernel` |
| $w$ | beam waist, 1/e² intensity radius | m | `waist` arguments |
| $R$, $L$ | inner radius and length of the cell | m | `Transport.cell_radius`; $L$ = 0.2 m in these pages |
| $q$ | transverse Fourier wavenumber of tier 2 | rad/m | `PlaneGrid.wavenumber()` |
| $\delta$ | lab detuning of the laser from a named reference | Hz | `detuning` arguments |
| $\Delta$ | core detuning $\omega_L - \omega_0$ | rad/s | {func}`~alkalichi.susceptibility.core_detuning` |
| $\omega_\mathrm{hfs}$ | hyperfine splitting of the ground state | rad/s | {doc}`../derivations/lambda-kerr` |
| $\mu_F$, $b_F$, $p_F$ | double Λ, ground level $F$: dipole element in units of $d$, branching ratio of its excited level to the other ground level, thermal population | — | {doc}`../derivations/lambda-kerr` |
| $b_{F'F}$ | branching ratio, fraction of the decays of $F'$ that end in the ground level $F$ | — | {doc}`../explanation/saturated-absorption` |
| $H$, $\beta$, $\tau$ | pole method: reduced matrix, source and readout, $\rho_{eg}/\Omega = \tau(1 - \Omega^2H)^{-1}\beta$ | s², —, s | `h`, `q`, `t` of `build_reduced` in `native/cpu/poles.cpp`; {doc}`../derivations/poles` |
| $\mu_j$, $\gamma_j$ | pole method: eigenvalues of $H$ and residues, $\rho_{eg}/\Omega = \sum_j\gamma_j/(1 - \Omega^2\mu_j)$ | s², s | {doc}`../explanation/poles` |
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

## Letters with more than one meaning

The table above gives the meaning a letter has unless a page says otherwise. These
letters are used again, with the meaning below, on the pages named:

| Letter | Other meaning | Where |
|---|---|---|
| $w$ | Faddeeva function $w(z) = e^{-z^2}\operatorname{erfc}(-iz)$, always written with its argument | {doc}`../derivations/doppler` |
| $F$, $F_j$ | ground populations of tier 2 averaged over $v_\perp$, of the Doppler class $j$ | {doc}`../explanation/nonlocal`, {doc}`../derivations/ballistic-kernel` |
| $F(x)$ | Dawson integral | {doc}`../derivations/doppler` |
| $G(z)$ | Doppler average $\langle 1/(z - x)\rangle$ over the Gaussian $x$ | {doc}`../derivations/doppler` |
| $S$ | $P_g - P_e$, which flips the sign of the optical coherences | {doc}`../derivations/poles` |
| $S_i$, $S_j$, $S_k$ | relative strength factor of a hyperfine transition | {doc}`../explanation/saturated-absorption`, {doc}`../derivations/saturated-absorption` |
| $R$ | light-coupling matrix of the Liouvillian $L(\Omega) = A + \Omega R$, and its blocks $R_{eo}$, $R_{oe}$ | {doc}`../explanation/poles`, {doc}`../derivations/poles` |
| $L$ | Liouvillian | {doc}`../explanation/poles`, {doc}`../explanation/nonlocal` |
| $L_q$ | jump operators of spontaneous emission, $q \in \{-1, 0, 1\}$ | {doc}`../explanation/obe`, {doc}`../derivations/poles` |
| $L_F$ | complex Lorentzian $1/(\Delta_F + i\gamma_\perp)$ of the ground level $F$ | {doc}`../derivations/lambda-kerr` |
| $L(x)$ | Lorentzian of unit height | {doc}`../explanation/saturated-absorption`, {doc}`../derivations/saturated-absorption` |
| $H$ | Hamiltonian, written $H/\hbar$ | {doc}`../explanation/obe`, {doc}`../explanation/physical-system`, {doc}`../derivations/two-level` |
| $H_i$, $H_\mathrm{co}$ | depths of a Lamb dip and of a crossover | {doc}`../derivations/saturated-absorption` |
| $\beta$ | $e^{2\pi iz/h}$, the ratio of the aliasing series | {doc}`../derivations/doppler` |
| $\tau$ | $\tilde G$ averaged over the beam | {doc}`../explanation/nonlocal`, {doc}`tier2-accuracy` |
| $\tau$ | reduced time $\gamma_c t$ | {doc}`../derivations/ballistic-kernel` |
| $s$ | saturation parameter $\Omega^2/2\gamma_\perp\Gamma_1$ of a unit-strength transition | {doc}`../explanation/saturated-absorption`, {doc}`../derivations/saturated-absorption` |
| $s$ | total $\pi$ strength $\sum_{g,e}\rho^\mathrm{th}_{gg}(D_\pi)_{ge}^2$ | {doc}`../explanation/susceptibility` |
| $s$ | source of the pumping equation | {doc}`../explanation/nonlocal`, {doc}`../derivations/ballistic-kernel` |
| $b_F$ | branching ratio of the excited level of ground level $F$ to the *other* ground level | {doc}`../derivations/lambda-kerr` |
| $b_{F'F}$ | fraction of the decays of $F'$ that end *in* $F$ | {doc}`../explanation/saturated-absorption` |
| $D_\pi$ | matrix of the $\pi$ dipole elements, in units of $d$ | {doc}`../explanation/obe`, {doc}`../explanation/physical-system` |
| $D$ | FWHM diameter of the beam, $w\sqrt{2\ln 2}$ | {doc}`../explanation/obe` |
| $D$ | complex detuning $\Delta + i\gamma_\perp$ | {doc}`../derivations/doppler` |
| $D$ | diffusion constant $u^2/(2\gamma_c)$ | {doc}`../derivations/ballistic-kernel` |
| $D_i$ | population difference the pump leaves on transition $i$: $\rho_{gg} - \rho_{ii}$ in the closed V atom, $(\rho_{FF} - \rho_{F'F'})/\rho^\mathrm{th}_{FF}$ in the open atom | {doc}`../explanation/saturated-absorption` |
| $n$ | refractive index, $n - 1 = \tfrac12\operatorname{Re}\chi$ | {doc}`../explanation/physical-system`, {doc}`../derivations/two-level` |
| $n$ | number of nodes of the Doppler mesh | {doc}`../explanation/doppler`, {doc}`../derivations/doppler` |
| $n$, $n_e$, $n_o$ | numbers of real coordinates of the density matrix, all, even and odd | {doc}`../explanation/poles`, {doc}`../derivations/poles` |

The subscript tells the $\gamma$ and the $\mu$ apart: $\gamma_\perp$ and $\gamma_c$ are
rates, $\gamma_j$ a residue; $\mu_F$ is a dipole element, $\mu_j$ a pole.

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
