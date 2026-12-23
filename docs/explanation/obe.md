---
file_format: mystnb
kernelspec:
  name: python3
---

# The optical Bloch equations

```{code-cell} python
:tags: [remove-cell]
import figstyle
import matplotlib.pyplot as plt
import numpy as np

%config InlineBackend.figure_formats = ["svg"]
figstyle.apply()
```

Each atom is described by its density matrix $\rho$ over the 24 Zeeman sublevels of the
⁸⁷Rb D2 line: the 8 ground sublevels $g$ (F = 1, 2) and the 16 excited sublevels $e$
(F′ = 0 to 3). For one velocity class $v$ along the beam, in the frame rotating at the
laser frequency, alkalichi solves the steady state of

$$
\frac{\mathrm{d}\rho}{\mathrm{d}t} =
-\frac{i}{\hbar}[H, \rho]
+ \Gamma \sum_{q} \left(L_q \rho L_q^\dagger - \tfrac12\{L_q^\dagger L_q, \rho\}\right)
- \frac{\Gamma_\mathrm{self}}{2}\left(\rho_{ge} + \rho_{eg}\right)
- \Gamma_t\left(\rho - \rho_\mathrm{th}\right)
+ R_\mathrm{SE}\left(\mathbf{S}\cdot\rho\,\mathbf{S} - \tfrac34\rho\right)_{gg}
+ \frac{g_g}{g_e}R_\mathrm{trap}\sum_q\left(\mathcal{D}[L_q]\rho + \mathcal{D}[L_q^\dagger]\rho\right),
$$

with one term per physical process, each defined below: the light $H$, spontaneous
emission at the natural linewidth $\Gamma$ through the jump operators $L_q$, the damping
of the optical coherences $\rho_{ge}$, $\rho_{eg}$ by self-broadening $\Gamma_\mathrm{self}$,
transit $\Gamma_t$ towards the thermal state $\rho_\mathrm{th}$, and spin exchange
$R_\mathrm{SE}$ through the electron spin $\mathbf{S}$, acting on the ground block $gg$ only,
and radiation trapping $R_\mathrm{trap}$ (off by default), with the degeneracies
$g_g = 2J+1$ and $g_e = 2J'+1$ of the ground and excited levels ($g_g/g_e = \tfrac12$ on D2,
1 on D1) and
$\mathcal{D}[A]\rho = A\rho A^\dagger - \tfrac12\{A^\dagger A, \rho\}$. This is the degenerate-level master equation of
[Steck §4.3, eq. (53)](https://steck.us/alkalidata/rubidium87numbers.pdf#page=13) extended to all
the hyperfine levels of the line at once, with the collision and transit terms added.

Two further collision terms are opt-in and not written here: resonant excitation transfer
({doc}`../how-to/physics-terms`, "Switch excitation transfer on") and fine-structure mixing
({doc}`fine-structure-mixing`).

The code writes the same equation as a real linear system on the vector $x$ of the
Hermitian coordinates of $\rho$ (real and imaginary parts),

$$
\dot{x} = L x + \Gamma_t x_\mathrm{th}, \qquad
L = L_0 + \Delta L_\Delta + \Omega L_\Omega + \Gamma_\mathrm{self}L_\mathrm{self}
+ \Gamma_t L_t + R_\mathrm{SE}L_\mathrm{SE} + R_\mathrm{trap}L_\mathrm{trap},
$$

where $x_\mathrm{th}$ holds $\rho_\mathrm{th}$, $L_0$ the hyperfine energies and
spontaneous emission, and each other $L_\bullet$ is the term of the master equation per
unit of its parameter ({func}`alkalichi.steady.assemble_liouvillian`). The steady state
solves $L x = -\Gamma_t x_\mathrm{th}$ with one row replaced by
$\operatorname{Tr}\rho = 1$ ({func}`alkalichi.steady.steady_state`). The "direct" method
of {func}`~alkalichi.table.build_chi_table` does this solve for every velocity class and
every intensity; the "poles" method (the default when
the native library is built, and excitation transfer and fine-structure mixing are off) gets the same steady state for all intensities
at once from one reduction per class ({doc}`poles`).

## The terms

Light
: $H/\hbar = \sum_j \omega_j |j\rangle\langle j| - \Delta P_e - \tfrac{\Omega}{2}D_\pi$,
  where $\omega_j$ are the hyperfine energies of the sublevels $j$ relative to their
  manifold, $\Delta = \omega_L - \omega_0$ is the detuning of the laser from the line
  centroid $\omega_0$, $P_e = \sum_e |e\rangle\langle e|$ projects on the excited levels, and
  $D_\pi$ holds the $\pi$ dipole matrix elements in units of the reduced dipole
  $\langle J\|e r\|J'\rangle$, from the Wigner 3j and 6j reduction of
  [Steck §3.3, eqs. (35)–(36)](https://steck.us/alkalidata/rubidium87numbers.pdf#page=9).
  A moving atom sees the Doppler shifted detuning $\Delta - kv$, with $k = 2\pi/\lambda$. The Rabi frequency is
  $\Omega = \langle J\|er\|J'\rangle\sqrt{2I/(c\varepsilon_0)}/\hbar$
  ({func}`~alkalichi.susceptibility.rabi_frequency`).

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-obe-light
    caption: |
      A moving atom sees the laser at $\omega_L - kv$, drawn here red of its transition as in
      the experiments, $\Delta - kv < 0$; the light couples $g$ and $e$ at the Rabi frequency $\Omega$.
---
from cartoons import light_figure

light_figure(r"$\Omega = \langle J\|er\|J'\rangle\sqrt{2I/(c\varepsilon_0)}/\hbar$")
plt.show()
```

Spontaneous emission
: each excited sublevel decays at $\Gamma$ to the ground sublevels with the branching
  ratios of the same dipole elements. The jump operator $L_q$ is the part of the dipole
  operator, in units of $\langle J\|er\|J'\rangle$, that lowers $m$ by
  $q \in \{-1, 0, 1\}$; $\sum_q L_q^\dagger L_q = P_e$, so every excited sublevel decays
  at the same rate $\Gamma$. This is how light moves atoms from F = 2 to F = 1:
  F′ = 1 and 2 can decay to both ground levels, while F′ = 3 decays only to F = 2.

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-obe-decay
    caption: |
      The laser from F = 2 reaches F′ = 1, 2 and 3; their decays carry the branching ratios of the
      jump operators $L_q$, and only F′ = 1 and 2 lead to F = 1. F′ = 0 (grey) is not reached
      from F = 2 and decays only to F = 1. Levels not to scale.
---
from alkalichi.basis import build_basis
from alkalichi.constants import HZ_PER_MHZ
from cartoons import decay_figure, exact_fraction

hyperfine = build_basis("Rb87", ("D2",), "hyperfine")
branching = {}  # (F', F): branching ratio F' -> F
for e in hyperfine.excited["D2"]:
    for g in hyperfine.ground:
        ratio = exact_fraction(sum(float(jump[g, e]) ** 2 for jump in hyperfine.decay["D2"]))
        if ratio > 0:
            branching[hyperfine.labels[e].f, hyperfine.labels[g].f] = str(ratio)
gamma = hyperfine.decay_rate["D2"]
decay_figure(branching, rf"$\Gamma/2\pi$ = {gamma / (2 * np.pi) / HZ_PER_MHZ:.2f} MHz")
plt.show()
```

Self-broadening
: resonant dipole–dipole collisions between Rb atoms damp the optical coherences
  $\rho_{ge}$ at $\Gamma_\mathrm{self}/2$, with
  $\Gamma_\mathrm{self} = 2\pi\sqrt2\,\Gamma(\lambda/2\pi)^3 N$ on D2
  ([Weller et al. 2011, eqs. (1) and (3)](https://arxiv.org/abs/1107.3092)).
  $N$ counts every Rb atom at any excitation: a ground-state partner perturbs the upper
  level and an excited one the lower level, at equal rates per partner by exchange
  symmetry (check record `docs/research/checks/excitation_transfer/coh_symmetry.py`). Weller et al.
  Table I quotes a measured $1.10 \pm 0.17$ (their ref. [24]) against the theoretical $1.03$ (×10⁻⁷ Hz cm³).
  This form holds in the impact regime, $|\Delta| \lesssim 2\pi \times 4$ GHz for the
  temperatures of Weller et al. (D1 data, up to about 170 °C;
  [Weller et al. 2011, p. 2](https://arxiv.org/abs/1107.3092)), so a detuning of −5 GHz
  lies outside it.

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-obe-self
    caption: |
      Each resonant collision (dotted) kicks the phase of one atom's coherence (purple); averaged
      over the atoms, the kicks damp $\rho_{ge}$ at $\Gamma_\mathrm{self}/2$ (black). A sketch:
      the collision times and phase kicks are made up.
---
from cartoons import self_broadening_figure

self_broadening_figure(r"$\Gamma_\mathrm{self} = 2\pi\sqrt{2}\,\Gamma(\lambda/2\pi)^3N$")
plt.show()
```

Transit
: atoms cross the beam in a finite time. Every element of $\rho$ is lost at the transit
  rate $\Gamma_t$ and replaced by thermal atoms,
  $\rho_\mathrm{th} = \tfrac18\sum_g |g\rangle\langle g|$, spread over the 8 ground
  sublevels with no coherence. alkalichi uses
  $\Gamma_t = 0.958\,u/w$ with $u = \sqrt{2k_BT/m}$ and $w$ the 1/e² radius: this is
  [Sagle et al. 1996, eq. (8)](https://doi.org/10.1088/0953-4075/29/12/023),
  $\Gamma_t = 1.13\,u/D$ with the beam's FWHM diameter $D = w\sqrt{2\ln 2}$; Sagle et al.
  measured $(1.13 \pm 0.20)\,u/D$ on the Cs D1 line.

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-obe-transit
    caption: |
      Two atoms with $v_z = 0$ cross a 1 W beam at −2 GHz (left: $w$ is the 1/e² radius, dashed,
      and $u = \sqrt{2k_BT/m}$ the most probable speed). The light pumps them out of F = 2 while
      they are inside, the slower one further, and both leave still pumped (right, computed with
      {func}`~alkalichi.trajectory.advance`). The model replaces this by the single rate $\Gamma_t$.
---
import math

import jax.numpy as jnp

from alkalichi.constants import SAGLE_TRANSIT_FACTOR
from alkalichi.liouvillian import build_superoperators
from alkalichi.rates import most_probable_speed
from alkalichi.susceptibility import collision_rates, core_detuning, rabi_frequency
from alkalichi.table import production_basis
from alkalichi.trajectory import advance, thermal_states
from cartoons import transit_figure

TEMPERATURE, WAIST, POWER = 273.15 + 150.0, 2.23e-3, 1.0  # K, m, W; reference cell and beam
DETUNING = -2.0e9  # Hz from F = 2 -> F' = 3, reference regime
SPEEDS = (0.5, 1.5)  # speed of each atom across the beam, in units of u
PATH_HALF_LENGTH = 2.3  # in w: each path starts and ends where I/I0 = exp(-2 x 2.3^2) = 2.6e-5
STEPS = 300  # constant-field steps per path; the midpoint rule is second order
US_PER_S = 1e6

basis = production_basis()
sup = build_superoperators(basis)
rates = collision_rates(basis, "D2", TEMPERATURE, WAIST)
u = float(most_probable_speed(TEMPERATURE, basis.mass))
peak = 2 * POWER / (math.pi * WAIST**2)  # W/m^2, on axis
f2 = np.array([i for i in basis.ground if basis.labels[i].f == 2])  # populations are x[:n]
position = (np.arange(STEPS) + 0.5) / STEPS * 2 * PATH_HALF_LENGTH - PATH_HALF_LENGTH  # step midpoints, in w
rabi = np.asarray(rabi_frequency(peak * np.exp(-2 * position**2), basis.reduced_dipole["D2"]))
speed = u * np.asarray(SPEEDS)
step = 2 * PATH_HALF_LENGTH * WAIST / STEPS / speed  # s, per atom
states = thermal_states(sup, len(SPEEDS))
population = []
for omega in rabi:  # Gamma_t = 0: the atoms leave the beam explicitly
    states = advance(states, jnp.full(len(SPEEDS), omega), jnp.zeros(len(SPEEDS)), step, sup=sup, line="D2",
                     detuning=float(core_detuning(basis, DETUNING)), rates=rates._replace(transit=0.0))
    population.append(np.asarray(states[:, f2].sum(axis=1)))
times = [US_PER_S * position * WAIST / v for v in speed]
thermal = float(np.sum(basis.rho_thermal[f2]))
transit_figure(times, np.array(population).T, SPEEDS, thermal, SAGLE_TRANSIT_FACTOR, PATH_HALF_LENGTH)
plt.show()
```

Spin exchange
: Rb–Rb collisions exchange electron spins. With unpolarised electron spin,
  $\langle\mathbf{S}\rangle = 0$, Happer's master equation
  $\dot\rho = R_\mathrm{SE}[\varphi(1 + 4\langle\mathbf{S}\rangle\cdot\mathbf{S}) - \rho]$,
  $\varphi = \rho/4 + \mathbf{S}\cdot\rho\,\mathbf{S}$
  ([Appelt, …, Happer 1998](https://doi.org/10.1103/PhysRevA.58.1412), in the form of
  [Tang & Zhao, eqs. (1) and (5)](https://arxiv.org/abs/2407.16419)) reduces to the term
  $R_\mathrm{SE}(\mathbf{S}\cdot\rho\,\mathbf{S} - \tfrac34\rho)_{gg}$ above, with
  $\mathbf{S}$ the electron spin operator on the ground levels
  ({func}`alkalichi.liouvillian.spin_exchange_complex`). Since
  $\varphi = \operatorname{Tr}_S(\rho)\otimes\tfrac12$, each collision randomises the
  electron spin and keeps the nuclear spin: $m_I$ is conserved. An atom in F = 2, m = 2
  ($m_I = 3/2$), for instance, leaves at $\tfrac12 R_\mathrm{SE}$, three quarters of it to
  F = 1, m = 1 and one quarter to F = 2, m = 1. One collision leaves the nuclear spin as it was, but the hyperfine coupling mixes it with
  the electron spin before the next one, so the term relaxes the alignment too, only more
  slowly: on the populations it relaxes the F = 1 / F = 2 imbalance at $R_\mathrm{SE}$ and
  one alignment mode, shared by the two levels, at $\tfrac38 R_\mathrm{SE}$ (3.5e4 s⁻¹ at 150 °C, the
  slowest dark eigenvalue in
  [tier2_variants.py](https://github.com/taladjidi/alkalichi/blob/c9351476a6404d2523af6a9fe98c1706a662b954/docs/research/checks/tier2_variants.py#L18-L20)). It also mixes the F = 1 / F = 2 coherences with each other
  and with the populations, so they have no single decay rate. This is the operator of the
  production basis (Zeeman sublevels, {func}`~alkalichi.table.production_basis`).

  The hyperfine basis (one level per F, the ablation of {doc}`../how-to/physics-terms`)
  cannot hold $m_I$. There alkalichi relaxes the ground populations straight to
  $\tfrac18\operatorname{Tr}\rho_g$ per sublevel at $R_\mathrm{SE}$, and the F = 1 / F = 2
  coherences at $\tfrac{6I_\mathrm{n}+1}{8I_\mathrm{n}+4}R_\mathrm{SE} = \tfrac58 R_\mathrm{SE}$,
  with $I_\mathrm{n} = 3/2$ the nuclear spin: the low-polarisation rates of
  [Gharavipour et al., NJP 19, 063027 (2017), eqs. (3)–(4)](https://libra.unine.ch/bitstreams/3c284b85-f081-4534-8c76-425b79f5e2cb/download)
  ({func}`alkalichi.liouvillian.ground_relaxation_complex`).

  In both bases the rate is $R_\mathrm{SE} = N_\mathrm{Rb}\sigma\bar v_\mathrm{rel}$
  with $N_\mathrm{Rb}$ the number density of all Rb atoms, $\bar v_\mathrm{rel} = \sqrt{16k_BT/(\pi m)}$ the mean
  relative speed and $\sigma = 2.05\times10^{-14}$ cm²
  ([Shuker et al. 2008, §IV.A](https://arxiv.org/abs/0807.3110)).

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-obe-spin
    caption: |
      In a collision the electrons swap spins and the nuclei keep theirs (left); with unpolarised
      partners this randomises the electron spin. Out of F = 2, m = 2 it moves atoms at the rates
      of {func}`~alkalichi.liouvillian.spin_exchange_complex` (right).
---
from alkalichi.liouvillian import spin_exchange_complex
from alkalichi.table import production_basis
from cartoons import exact_fraction, spin_exchange_figure

basis = production_basis()
n = basis.energy.size
start = next(i for i in basis.ground if (basis.labels[i].f, basis.labels[i].m) == (2, 2))
rho = np.zeros((n, n))
rho[start, start] = 1.0
flow = (spin_exchange_complex(basis) @ rho.reshape(-1)).reshape(n, n).real  # d rho / dt per unit R_SE
transfers = {}  # (F, m): rate from F = 2, m = 2
for g in basis.ground:
    rate = exact_fraction(flow[g, g])
    if g != start and rate > 0:
        transfers[basis.labels[g].f, basis.labels[g].m] = rf"{rate} $R_\mathrm{{SE}}$"
spin_exchange_figure(transfers, r"$R_\mathrm{SE} = N\sigma\bar v_\mathrm{rel}$")
plt.show()
```

Radiation trapping
: off by default (`Rates.trapping` = 0). Fluorescence re-absorbed in the vapour reaches
  each atom as broadband light, isotropic, unpolarised and flat across each group of lines
  F′ → F that ends on one ground level F: the groups are 6.8 GHz apart, eleven Doppler
  widths, so a photon of one group is absorbed only by the atoms of its own F. Such light
  drives every dipole-allowed transition, absorption and stimulated emission at the same rate
  per unit line strength: the thermal-bath term of
  [Matsko et al. 2001, eq. (1)](https://arxiv.org/pdf/quant-ph/0101147#page=5), here applied to the jump
  operators $L_q$ of spontaneous emission ({func}`alkalichi.liouvillian.trapping_complex`).
  $R_{\mathrm{trap},F}$ is the rate at which a ground-state atom in F absorbs the light of
  its group (`Rates.trapping` is one rate per F, or one for both). With equal rates every ground
  sublevel absorbs at $R_\mathrm{trap}$ (the factor $g_g/g_e$ normalises it), and every
  excited sublevel is stimulated down at $(g_g/g_e)R_\mathrm{trap}$. The optical coherences
  are damped at $(1 + g_g/g_e)R_\mathrm{trap}/2$, $\tfrac34 R_\mathrm{trap}$ on D2 and
  $R_\mathrm{trap}$ on D1. Starting from the thermal state, the light creates no coherence
  and keeps the ground uniform. With the laser off,
  $\sum_e\rho_{ee} = R_\mathrm{trap}/(\Gamma + \Gamma_t + (1 + g_g/g_e)R_\mathrm{trap})$.
  In the hyperfine basis the absorption jumps carry the level degeneracies,
  $K = W^{1/2}L^\top W^{-1/2}$ with $W = 2F+1$, and the rates are the same.

  Equal rates on both groups give this single operator exactly in the hyperfine basis; in
  the Zeeman basis the groups drop its F = 1/F = 2 cross terms, which moves $\chi$ by 2e-6
  relative at $10^8$ s⁻¹.

  The rates can be set by hand, or closed self-consistently, one photon balance per group,
  $R_{\mathrm{trap},F}\langle a_F\rangle = f_F\,\Gamma\,\big(p\,\langle e_F\rangle + (1-p)\,\langle e_F^\mathrm{trap}\rangle\big)$, $\langle e_F^\mathrm{trap}\rangle = \sum_G T_{GF}\,R_{\mathrm{trap},G}\langle a_G\rangle/\Gamma$
  (`build_chi_table(trapping_factor=f)`, $f$ a scalar or one $f_F$ per ground F,
  {func}`~alkalichi.susceptibility.trapping_fixed_point`). Here
  $\langle a_F\rangle$ is the Doppler-averaged net uptake of F per unit rate: absorption
  less the stimulated emission by the same light, $\langle p_F\rangle -
  (g_g/g_e)\langle e_F\rangle$ with $g_g/g_e = 2/4$ on D2
  ([Hilborn 2002, eqs. 10–13](https://arxiv.org/pdf/physics/0202029#page=3)), and $\langle e_F\rangle$ the
  excited population weighted by its branching into F
  ({func}`~alkalichi.susceptibility.trapping_balance`), $\sum_F\langle e_F\rangle =
  \langle n_e\rangle$ ({func}`~alkalichi.susceptibility.excited_population`), and $f$ is the
  fraction of the trapped photons absorbed again on the spot. $\langle e_F^\mathrm{trap}\rangle$
  is the part of it that the trapped light itself excited ($T = qC$, $C$ the decay branching of
  {func}`~alkalichi.liouvillian.component_transfer`, $q = \Gamma/(\Gamma+\Gamma_t)$); the rest
  is excited by the laser, and only its share
  $p = \Gamma_\mathrm{self}/(\Gamma+\Gamma_\mathrm{self})$
  ({func}`~alkalichi.rates.redistributed_share`) is trapped. At $p = 1$ and summed over F, this
  is the photon-number closure of
  [Lancor & Walker 2010, eq. (19)](https://pages.physics.wisc.edu/~tgwalker/096.Quenching.pdf#page=6)
  (there $f = 1$). This $f$ plays the role of the ratio $r_a/r_e$ of
  [Matsko et al. 2001, eq. (3)](https://arxiv.org/pdf/quant-ph/0101147#page=5); it is not
  Matsko's own $f$, defined by $r_a/r_e = f/(1+f)$. The stimulated term is
  $(g_g/g_e)R_{\mathrm{trap},F}/(f\Gamma)$ of the balance: 3.5 % (F = 1) and 25 % (F = 2) at
  150 °C, −2.5 GHz, $6.4\times10^5$ W/m² and $f = 0.9$ with $p = 1$. At
  first order in $I$ it gives the photon balance
  $\langle n_e\rangle(f) = \langle n_e\rangle(0)\,(1 - (1-p) f q)/(1 - f q)$,
  which is $\langle n_e\rangle(0)\,(1 - (1-p) f)/(1-f)$ for $\Gamma_t = 0$. $f \ge 1$ has no steady state.
  The closure is local: it ignores where the photons travel and the spectrum they are
  re-emitted with. Under collisions a fraction
  $\Gamma_\mathrm{self}/(\Gamma + \Gamma_\mathrm{self}) \approx 0.63$ of the fluorescence is
  redistributed over the whole line at 150 °C (impact limit; the photon solves emit it with
  the Voigt profile, {func}`~alkalichi.trapping.voigt_emission`), while the rest stays at the laser
  frequency and is not trapped: this is the share $p$ above. The pole method has no trapping term, so
  `build_chi_table` falls back to "direct" when trapping is on.

```{code-cell} python
---
tags: [remove-input]
mystnb:
  figure:
    name: fig-obe-trap
    caption: |
      Fluorescence from an atom excited in the beam (centre) is absorbed and re-emitted by other
      atoms and reaches every atom from all directions. The model keeps only its rate. A sketch.
---
from cartoons import trapping_figure

trapping_figure(r"$R_{\mathrm{trap},F}\,\langle a_F\rangle = f\,\Gamma\,(p\,\langle e_F\rangle + (1-p)\,\langle e_F^\mathrm{trap}\rangle)$", "isotropic, unpolarised, flat across each ground F")
plt.show()
```

The rates of the reference regime are in the table of {doc}`physical-system`.
Transit and spin exchange are the only processes that refill F = 2 after the light has
pumped atoms out of it.

## What each term does

The Doppler average hides the hyperfine structure ({doc}`doppler`), so the figure looks
at the atoms at rest, $v = 0$, in the reference cell (150 °C, $w = 2.23$ mm). It scans
the laser across the three transitions from F = 2 at $I = 10$ W/m²
($\Omega/2\pi$ = 4.7 MHz, below the linewidth), with all terms and with one relaxation
term switched off at a time. The top panel is the contribution of these atoms to
$\operatorname{Im}\chi$ (absorption); the bottom panel is the population left in F = 2,
5/8 for thermal atoms. Dashed lines mark the transitions ({doc}`physical-system`).

```{code-cell} python
:tags: [remove-input]
import jax
import jax.numpy as jnp

from alkalichi.constants import HZ_PER_MHZ, RB87
from alkalichi.liouvillian import build_superoperators
from alkalichi.steady import assemble_liouvillian, steady_state
from alkalichi.susceptibility import chi_prefactor, collision_rates, core_detuning, rabi_frequency
from alkalichi.table import production_basis

INTENSITY = 10.0  # W/m^2; weak enough to resolve the pumping dips, strong enough to pump
TEMPERATURE = 273.15 + 150.0  # K, reference cell
WAIST = 2.23e-3  # m, 1/e^2 radius of the reference beam
SCAN = (-0.6e9, 0.2e9)  # Hz from F = 2 -> F' = 3: the three lines from F = 2
SCAN_STEP = 1e6  # Hz, well below the homogeneous FWHM
CASE_STYLES = ("-", "--", "-.", ":")  # one per case, all terms first

basis = production_basis()
sup = build_superoperators(basis)
rates = collision_rates(basis, "D2", TEMPERATURE, WAIST)
dipole = basis.reduced_dipole["D2"]
prefactor = float(chi_prefactor(rates.density, dipole))
rabi = float(rabi_frequency(INTENSITY, dipole))
f2 = np.array([i for i in basis.ground if basis.labels[i].f == 2])  # populations are x[:n]
laser = np.arange(*SCAN, SCAN_STEP)
delta = jnp.asarray(core_detuning(basis, laser))


def at_rest(delta, rates, sup, rabi, prefactor, f2):
    """chi and F = 2 population (indices f2) of the class v = 0 at Rabi frequency rabi, rad/s."""
    liouvillian = assemble_liouvillian(
        sup, "D2", delta, rabi, rates.self_broadening, rates.transit, rates.ground_relaxation)
    x = steady_state(liouvillian, rates.transit * sup.thermal, sup.trace_row)
    return prefactor * (x @ sup.readout["D2"]) / rabi, jnp.sum(x[f2])


cases = {
    "all terms": rates,
    r"no spin exchange ($R_\mathrm{SE}=0$)": rates._replace(ground_relaxation=0.0),
    r"no transit ($\Gamma_t=0$)": rates._replace(transit=0.0),
    r"no self-broadening ($\Gamma_\mathrm{self}=0$)": rates._replace(self_broadening=0.0),
}
excited = RB87.lines["D2"].excited_shift
transitions = {fp: HZ_PER_MHZ * (excited[fp] - excited[3]) / 1e9 for fp in (1, 2, 3)}

fig, (ax_chi, ax_pop) = plt.subplots(2, 1, figsize=figstyle.TALL_FIGSIZE, sharex=True, layout="constrained")
for (label, r), ls in zip(cases.items(), CASE_STYLES, strict=True):
    chi, population = jax.jit(jax.vmap(lambda d, r=r: at_rest(d, r, sup, rabi, prefactor, f2)))(delta)
    ax_chi.semilogy(laser / 1e9, np.asarray(chi).imag, color=figstyle.ATOM_COLOUR, ls=ls, label=label)
    ax_pop.plot(laser / 1e9, np.asarray(population), color=figstyle.ATOM_COLOUR, ls=ls)
for at in transitions.values():
    for ax in (ax_chi, ax_pop):
        ax.axvline(at, **figstyle.TRANSITION_STYLE)
figstyle.label_top(ax_chi, list(transitions.values()), [f"{fp}" for fp in transitions], "F = 2 → F′")
ax_chi.set(ylabel=r"absorption Im $\chi$ at $v = 0$")
ax_pop.set(ylabel="population of F = 2", xlabel=figstyle.DETUNING_LABEL)
fig.legend(loc="outside lower center", ncols=2)
plt.show()
```

On F′ = 3 the atoms cycle: F′ = 3 decays only to F = 2, and the absorption is that of a
closed two-level line. On F′ = 1 and F′ = 2 the excited atoms can decay to F = 1, which
the laser no longer reaches, and F = 2 empties down to the level where transit and spin
exchange refill it, which lowers the absorption on these two lines.
Removing either refill process deepens the pumping dips; removing both would leave
every atom in F = 1 at any nonzero intensity. Self-broadening sets the width of every
line and, far from resonance, the height of its Lorentzian wing; this wing is the whole
absorption at the −2 to −5 GHz detunings of the experiments, and the off-resonant
pumping rate scales with it.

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
  F = 1, and F′ = 2 lies 267 MHz and F′ = 1 lies 424 MHz below F′ = 3, so alkalichi keeps
  all four F′ levels and their Zeeman sublevels.
- **Branching.** The thesis splits each decay equally between the two ground levels
  (eqs. (3.25)–(3.26)); alkalichi uses the dipole branching ratios of
  [Steck §3.3](https://steck.us/alkalidata/rubidium87numbers.pdf#page=9).
- **Collisions.** The thesis Lindblad equation (eq. (3.28)) has neither self-broadening
  nor spin exchange, and dephases the ground coherence at $\Gamma_t$ only (eq. (3.27)).
  At 150 °C the self-broadening exceeds the natural width and the spin-exchange rate is
  comparable with $\Gamma_t$ (table in {doc}`physical-system`), so alkalichi includes both.
