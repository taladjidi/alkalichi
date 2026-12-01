---
file_format: mystnb
kernelspec:
  name: python3
---

# The optical Bloch equations

```{code-cell} python
:tags: [remove-cell]
import matplotlib.pyplot as plt
import numpy as np

%config InlineBackend.figure_formats = ["svg"]
plt.style.use("tableau-colorblind10")
plt.rcParams.update({"figure.facecolor": "white", "figure.figsize": (6.4, 3.6)})
```

Each atom is described by its density matrix $\rho$ over the 24 Zeeman sublevels of the
⁸⁷Rb D2 line. For one velocity class $v$ along the beam, in the frame rotating at the
laser frequency, alkalichi solves the steady state of

$$
\frac{\mathrm{d}\rho}{\mathrm{d}t} =
-\frac{i}{\hbar}[H, \rho]
+ \Gamma \sum_{q} \left(L_q \rho L_q^\dagger - \tfrac12\{L_q^\dagger L_q, \rho\}\right)
- \frac{\Gamma_\mathrm{self}}{2}\,\rho_{ge}
- \Gamma_t\left(\rho - \rho_\mathrm{th}\right)
+ R_\mathrm{SE}\left(\mathbf{S}\cdot\rho\,\mathbf{S} - \tfrac34\rho\right)_{gg},
$$

with one term per physical process. The code writes the same equation as a real linear
system $\dot{x} = L x + \Gamma_t x_\mathrm{th}$ on the Hermitian coordinates $x$ of
$\rho$, with
$L = L_0 + \Delta L_\Delta + \Omega L_\Omega + \Gamma_\mathrm{self}L_\mathrm{self}
+ \Gamma_t L_t + R_\mathrm{SE}L_\mathrm{SE}$
({func}`alkalichi.steady.assemble_liouvillian`), and replaces one equation by
$\operatorname{Tr}\rho = 1$ ({func}`alkalichi.steady.steady_state`).

## The terms

Light
: $H = \sum_j \hbar\omega_j |j\rangle\langle j| - \hbar\Delta P_e - \tfrac{\hbar\Omega}{2}D_\pi$,
  where $\omega_j$ are the hyperfine energies, $P_e$ projects on the excited levels, and
  $D_\pi$ holds the $\pi$ dipole matrix elements in units of the reduced dipole
  $\langle J\|e r\|J'\rangle$, from the Wigner 3j and 6j reduction of
  [Steck §3.3, eqs. (35)–(36)](https://steck.us/alkalidata/rubidium87numbers.pdf).
  A moving atom sees the Doppler shifted detuning $\Delta - kv$. The Rabi frequency is
  $\Omega = \langle J\|er\|J'\rangle\sqrt{2I/(c\varepsilon_0)}/\hbar$
  ({func}`~alkalichi.susceptibility.rabi_frequency`).

Spontaneous emission
: each excited sublevel decays at $\Gamma$ to the ground sublevels with the branching
  ratios of the same dipole elements. This is how light moves atoms from F = 2 to F = 1:
  F′ = 1 and 2 can decay to both ground levels, while F′ = 3 decays only to F = 2.

Self-broadening
: resonant dipole–dipole collisions between Rb atoms damp the optical coherences
  $\rho_{ge}$ at $\Gamma_\mathrm{self}/2$, with
  $\Gamma_\mathrm{self} = 2\pi\sqrt2\,\Gamma(\lambda/2\pi)^3 N$ on D2
  ([Weller et al. 2011, eqs. (1) and (3)](https://arxiv.org/abs/1107.3092)). Weller et al.
  Table I quotes a measured $1.10 \pm 0.17$ (their ref. [24]) against the theoretical $1.03$ (×10⁻⁷ Hz cm³), and the
  form holds for detunings below about 2π × 4 GHz (impact regime).

Transit
: atoms cross the beam in a finite time. Every element of $\rho$ is lost at the transit
  rate $\Gamma_t$ and replaced by thermal atoms, $\rho_\mathrm{th}$, which have their
  ground population spread over the 8 ground sublevels and no coherence. alkalichi uses
  $\Gamma_t = 0.958\,u/w$ with $u = \sqrt{2k_BT/m}$ and $w$ the 1/e² radius: this is
  [Sagle et al. 1996, eq. (8)](https://doi.org/10.1088/0953-4075/29/12/023),
  $\Gamma_t = 1.13\,u/D$ with the beam's FWHM diameter $D = w\sqrt{2\ln 2}$; Sagle et al.
  measured $(1.13 \pm 0.20)\,u/D$ on the Cs D1 line.

Spin exchange
: Rb–Rb collisions exchange electron spins. With unpolarised electron spin,
  $\langle\mathbf{S}\rangle = 0$, the master equation
  $\dot\rho = R_\mathrm{SE}[\varphi(1 + 4\langle\mathbf{S}\rangle\cdot\mathbf{S}) - \rho]$,
  $\varphi = \rho/4 + \mathbf{S}\cdot\rho\,\mathbf{S}$
  ([Tang & Zhao, eqs. (1) and (5)](https://arxiv.org/abs/2407.16419), after
  [Appelt et al. 1998](https://doi.org/10.1103/PhysRevA.58.1412)) reduces to the term
  above on the ground block. It relaxes the F = 1 / F = 2 population imbalance but
  conserves the nuclear spin. The rate is $R_\mathrm{SE} = N\sigma\bar v_\mathrm{rel}$
  with $\bar v_\mathrm{rel} = \sqrt{16k_BT/(\pi m)}$ and
  $\sigma = 2.05\times10^{-14}$ cm² ([Shuker et al. 2008, §IV.A](https://arxiv.org/abs/0807.3110)).

The rates of the reference regime are in the table of {doc}`physical-system`.
Transit and spin exchange are the only processes that refill F = 2 after the light has
pumped atoms out of it.

## What each term does

The figure switches off one relaxation term at a time in the reference regime
(150 °C, $w = 2.23$ mm, −2 GHz from F = 2 → F′ = 3), using
{func}`~alkalichi.susceptibility.susceptibility` with modified
{class}`~alkalichi.susceptibility.Rates`.

```{code-cell} python
:tags: [remove-input]
import jax
import jax.numpy as jnp

from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import collision_rates, core_detuning, susceptibility
from alkalichi.table import production_basis

basis = production_basis()
sup = build_superoperators(basis)
rates = collision_rates(basis, "D2", 273.15 + 150.0, 2.23e-3)
delta = core_detuning(basis, -2.0e9, "F2_F3p")
mesh = tuple(jnp.asarray(a) for a in doppler_mesh(23))
intensity = np.logspace(0, 6, 49)
cases = {
    "all terms": rates,
    r"no spin exchange ($R_\mathrm{SE}=0$)": rates._replace(ground_relaxation=0.0),
    r"no self-broadening ($\Gamma_\mathrm{self}=0$)": rates._replace(self_broadening=0.0),
    r"no transit ($\Gamma_t=0$)": rates._replace(transit=0.0),
}
fig, (ax_re, ax_im) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
for (label, r), ls in zip(cases.items(), ["-", "--", "-.", ":"], strict=True):
    chi = np.asarray(jax.jit(jax.vmap(lambda i, r=r: susceptibility(
        i, basis=basis, sup=sup, line="D2", delta=delta, rates=r, mesh=mesh)))(intensity))
    ax_re.semilogx(intensity, chi.real * 1e3, ls=ls, label=label)
    ax_im.semilogx(intensity, chi.imag * 1e6, ls=ls)
ax_re.set(xlabel="intensity (W/m$^2$)", ylabel=r"Re $\chi$ ($10^{-3}$)")
ax_im.set(xlabel="intensity (W/m$^2$)", ylabel=r"Im $\chi$ ($10^{-6}$)")
fig.legend(loc="outside lower center", ncols=2, fontsize="small")
plt.show()
```

Self-broadening sets most of $\operatorname{Im}\chi$: far from resonance the
absorption is the Lorentzian wing, proportional to the homogeneous width. It barely
changes $\operatorname{Re}\chi$ at low intensity, but it speeds up pumping at high
intensity, because the off-resonant excitation rate scales with the same width. Spin exchange and
transit both refill F = 2: removing either one lets the light pump more atoms into F = 1
at a given intensity, so $\chi$ drops sooner. Removing both leaves no process that
refills F = 2, and the steady state is then fully pumped at any nonzero intensity.

## Zeeman sector

With $\pi$ light and no magnetic field, $H$ and every relaxation term above couple
$\rho_{ij}$ only to elements with the same $m_i - m_j$. The steady state starts from the
thermal, diagonal $\rho_\mathrm{th}$, so only the $m_i = m_j$ elements are ever nonzero.
{func}`alkalichi.liouvillian.build_superoperators` keeps that sector: 106 real unknowns
for the D2 line instead of $24^2 = 576$. The test
[`test_sector_matches_full_zeeman`](https://github.com/taladjidi/alkalichi/blob/103d8cdfbde415be0eefdef160706a918f91dafa/tests/test_susceptibility.py#L261)
checks it against the full system.

## Compared with the thesis model

The thesis builds three- and four-level models of the same vapour
([Aladjidi 2023, §3.2–3.3](https://theses.hal.science/tel-04391272)). alkalichi differs
on purpose in these points:

- **Transit rate.** The thesis uses $\Gamma_t = \langle v\rangle/w_0 = \sqrt{8k_BT/(\pi m w_0^2)} = 1.128\,u/w$
  (eq. (3.23)). Both use the mean speed over a length; Sagle et al. take the mean chord of
  the beam's FWHM disc as that length and confirm it by measurement, which gives a rate
  $\sqrt{2\ln2} = 1.18$ times smaller.
- **Excited hyperfine structure.** The thesis neglects it (§3.2). At a few GHz from
  resonance it matters for pumping: only F′ = 1 and 2 transfer atoms from F = 2 to
  F = 1, and they lie 267 and 424 MHz below F′ = 3, so alkalichi keeps all four F′ levels and their Zeeman
  sublevels.
- **Branching.** The thesis splits each decay equally between the two ground levels
  (eqs. (3.25)–(3.26)); alkalichi uses the dipole branching ratios of
  [Steck §3.3](https://steck.us/alkalidata/rubidium87numbers.pdf).
- **Collisions.** The thesis Lindblad equation (eq. (3.28)) has neither self-broadening
  nor spin exchange, and dephases the ground coherence at $\Gamma_t$ only (eq. (3.27)).
  At 150 °C the self-broadening exceeds the natural width and the spin-exchange rate is
  comparable with $\Gamma_t$ (table in {doc}`physical-system`), so alkalichi includes both.
