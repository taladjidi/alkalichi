"""Photon Monte Carlo of radiation trapping: is the CFR bracket of chi(r) worth a PFR model?

One-off calculation record (not part of alkalichi). Question: the trapping operator of
alkalichi.trapping assumes complete frequency redistribution (CFR) and brackets the emission
between the full Voigt profile (voigt_emission) and the Doppler core (doppler_emission); the
bracket is the largest uncertainty of R_trap(r) and of the phase in chi(r). Where does partial
frequency redistribution (PFR), followed photon by photon, land between the two bounds?

Geometry and opacity are those of the operator: infinite cylinder of radius CELL_RADIUS with
absorbing walls, uniform k(nu) = b k_package(nu) (k of trapping.absorption_spectrum, bleached by
b), z-uniform Gaussian source. Flights are exponential with that k; the transverse step is the
flight times sin(theta). Absorptions are tallied per history (standard errors from the
history-to-history spread).

Emission models.
  voigt, doppler: CFR; each emission draws a node j of the package grid with probability
    phi_j dnu_j (voigt_emission / doppler_emission) and flies with k_j: the operator's
    quadrature exactly, so the MC must reproduce it (validation).
  PFR (dephase, dephase_iso, dephase_mixF, transfer): atom-frame physics with velocity.
    Absorption of a photon (nu, n): line l = (F, F') drawn with weight S_l H(a, x_l), then the
    velocity along n from f(u) ~ exp(-u^2) / ((x_l - u)^2 + a^2) (Zheng & Miralda-Escude, ApJ
    578, 33 (2002), eq. 4 and appendix, https://arxiv.org/abs/astro-ph/0203287), the two other
    components thermal. The atom keeps this velocity through the event.
    With probability 1 - p (p = Gamma_self / (Gamma + Gamma_self), the share of excitations a
    collision interrupts; Colbert thesis (Lehigh 1990) eq. 7.2.1a and p. 147,
    https://preserve.lehigh.edu/system/files/derivatives/coverpage/425321.pdf#page=144) the
    scattering is coherent in the atom frame (R_II): same atom-frame offset from the line,
    final ground F'' drawn with the F' branching (Raman to the other ground level shifts the
    photon by the ground splitting), direction from the phase function
    E1 (3/8)(1 + mu^2) + (1 - E1) / 2 (Dijkstra, arXiv:1704.03416, eq. 114 and section 11.1,
    https://arxiv.org/pdf/1704.03416#page=67: E1 = 1/2 at the J = 1/2 -> 3/2 resonance, 0 at
    J' = 1/2, and E1 -> 1 in the wings, where the photon scatters through both J' levels at once
    (Stenflo 1980, eq. 115 and fig. 50 on p. 69, which also shows hyperfine structure raising E1
    slightly in hydrogen). The detunings followed here (the package grid, |nu| <= 1 THz) are small
    against the Rb fine-structure splitting (7.1 THz), so E1 = 1/2 is the default; E1 = 1 and
    E1 = 0 are variants. The Rb hyperfine value is not computed.
    With probability p a collision redistributes it in the atom frame (R_III): emission a
    Lorentzian of the total width around the line centre, isotropic. R_II / R_III as in
    Alves-Pereira & Nunes-Pereira, arXiv:physics/0701209, eqs. 8-9 (velocity unchanged by
    the scattering); the lab frequency follows from the new direction, x_out = x_in - u +
    u mu + w sqrt(1 - mu^2) (Dijkstra eq. 66).
    What the collision does to the atom is not settled by the sources read (resonance
    broadening is an exchange of excitation, Barklem, Piskunov & O'Mara, arXiv:astro-ph/0010022
    section 4.3), so it is a variant:
      dephase       velocity and F' kept (pure dephasing), E1 = 1/2
      dephase_dip1  as dephase, E1 = 1 (the wing value of Dijkstra section 11.1)
      dephase_iso   as dephase, isotropic coherent scattering (E1 = 0, below the source's
                    range: a sensitivity bound)
      dephase_mixF  velocity kept, F' statistical (the collision also mixes F')
      transfer      excitation handed to a thermal partner: velocity redrawn, F' statistical;
                    the collisional share then emits exactly the Voigt profile
    Limit checks (check mode): p = 1 with transfer gives CFR voigt; p = 1, transfer and
    emission at the line centre gives CFR doppler. Stationarity: R_II and R_III are symmetric
    with int R(nu', nu) dnu' = phi(nu), so isotropic photons drawn from the Voigt profile come
    out with the Voigt profile again, for every variant and for pure coherent scattering
    (limit_coherent, p = 0, Raman included). Velocity memory (check mode): for coherent
    scattering on one closed line, of a photon x (Doppler units) along n, the lab frequency out is
    y = (x - u) + u mu + w sqrt(1 - mu^2), w thermal, so with H + i L = w(x + i a) (Faddeeva):
    E[x - u] = a L / H, E[(x - u)^2] = a / (sqrt(pi) H) - a^2, and
    E[y] = E[x - u], E[y^2] = E[(x - u)^2] + E[u^2] <mu^2> + (1 - <mu^2>) / 2,
    E[y mu] = E[u] <mu^2>, with <mu^2> = 2 E1 / 5 + (1 - E1) / 3.
    Raman (check mode): coherent scattering of a photon at the centre of an open line (F, F')
    comes out nearer the line of the other ground level F'' with probability branching(F' -> F'')
    (the offsets are a few Doppler widths, the ground splitting about 19 of them).
    Geometry (check mode): a photon of uniform k leaving a point at radius r0 isotropically
    escapes with probability (1 / 2 pi) int dphi Ki_2(k l(phi)), l = -r0 cos phi +
    sqrt(R^2 - r0^2 sin^2 phi); one flight from the axis that stays inside moves it by
    E[rho^2] = E[s^2] <sin^2 theta> = 4 / (3 k^2).

Source. A history starts with a laser photon (DETUNING from F = 2 -> F' = 3, along z) absorbed
at a point of the beam profile exp(-2 r^2 / w^2) (or on the axis). Without --rayleigh the first
emission is the redistributed one (share p; operator convention, source factor 1): CFR models
draw it from their profile, PFR models apply the collisional branch to the laser absorption.
With --rayleigh, share 1 - p scatters coherently (CFR: Rayleigh photon at nu_L, isotropic,
which splits again at each absorption; PFR: the coherent branch) and is followed.

Tallies. From the axis: first-flight escape (next-event estimator Ki_2(k R) of the first
emission), mean number of reabsorptions before escape, and the escape factor g from the tail
g = 1 / E[N - n0 | N > n0] (geometric tail of the fundamental mode). From the beam:
n(r) / s(0) = <exp(-2 r^2 / w^2)>_bin + (pi w^2 / 2) C / (H p_src A) over bins of area A
around PROFILE_RADII (C absorptions in the bin, H histories, p_src = p with --rayleigh, else 1),
with the operator's n averaged over the same bins for comparison. Wing share: emissions farther
than WING_DOPPLER Doppler half widths from every line.

Checks. Every comparison prints z = (MC - reference) / error; check and record end with an
AssertionError listing every comparison with |z| >= Z_MAX (after all output is printed). The
operator reference of record carries a discretisation error |Richardson - n = 512| added in
quadrature to the MC error. The history-to-history errors of the Doppler core at b = 1 are
conservative rather than a calibrated 1 sigma (review: seed-to-seed spread / quoted error
0.56 - 0.97 over 6 seeds).

Position and phase. t is evaluated at each bound's own feed b (b_V and b_D) and applied to the
self-consistent feed phases phi_V, phi_D; the phase window is the 1-sigma statistical spread
over the PFR variants and both b, not a bound on the systematics listed below.

Not modelled: coherence between F' paths in the coherent scattering (amplitudes summed
incoherently), polarisation, velocity-changing collisions, finite cell length, the radial
variation of the bleaching, the self-consistent b of PFR (each model is run at the feed b of
both bounds), and the response of the phase to R_trap (taken linear in ln R_trap between the
two bounds of the feed).

Findings (package at 9690d61, seed SEED; `record 10000 <all models> 0.1266,0.0983,0.0741,0.0616`
and `record 3000 <all models> 1.0`, all models = voigt, doppler and the five PFR variants; 60 of
60 comparisons within |z| < Z_MAX):
  CFR against the operator: largest |z| 2.49 (lines "vs operator").
  t of the PFR variants (block "position t", lines "t range over variants", with and without
  --rayleigh): at the feed b 0.05 to 0.57 on the axis (errors up to 0.14), 0.13 to 0.31 at 2 mm
  (errors up to 0.03), 0.14 to 0.23 at 6 mm (errors up to 0.03); at b = 1 0.02 to 0.17 / 0.07 to
  0.10 / 0.03 to 0.09. PFR sits near the Voigt bound.
  Variants: largest spread 3.6 standard errors (2 mm, b = 0.0741, --rayleigh): they differ, by
  less than 0.12 in t away from the axis.
  Phase window (lines "PFR window"): source factor 1 removes 49 % / 83 % / 93 % of the CFR
  bracket at r = 0, 2, 6 mm (windows -7.94 to -8.17, -4.34 to -4.56, -0.62 to -0.70 rad/mm);
  source factor 1.2958 removes 23 % / 85 % / 90 % (-8.16 to -8.41, -4.63 to -4.80, -0.69 to
  -0.80 rad/mm). On the axis the bracket is narrow (0.46 and 0.32 rad/mm) and the statistical
  window covers half or more of it.
  Conclusion: no photon Monte Carlo is needed in the model; the CFR operator with the Voigt
  emission is the closer bound.

Usage (scratch copy of the repo, its own venv):
    uv run --no-sync python docs/research/checks/photon_mc.py check
    uv run --no-sync python docs/research/checks/photon_mc.py operator 0.1266
    uv run --no-sync python docs/research/checks/photon_mc.py run voigt 1.0 axis 10000
    uv run --no-sync python docs/research/checks/photon_mc.py record
"""

import math
import sys
import time
from typing import NamedTuple

import numpy as np
from scipy import special

import trapping_profile as tp
from alkalichi import trapping
from alkalichi.ballistic import radial_grid
from alkalichi.basis import build_basis
from alkalichi.constants import CELL_RADIUS
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import collision_rates, core_detuning

SEED = 20261203  # numpy Generator seed
Z_MAX = 4.0  # |z| at or above which a comparison fails (review)
PROFILE_RADII = (0.0, 2e-3, 6e-3)  # m, tally bin centres (brief)
BIN_HALF_WIDTH = 0.25e-3  # m; bins [0, h] on the axis, [r - h, r + h] elsewhere
WING_DOPPLER = 3.0  # Doppler 1/e half widths from every line: the Lorentzian wings (brief)
TAIL_STARTS = (2.0, 3.0)  # n0 / <N> of the tail estimator of g; from the axis the residual mean converges to 1 / g slowly (Voigt b = 1: 2.02e-3 at n0 = 0, 2.30e-3 at 3 <N>)
OPERATOR_NODES = (256, 512)  # radial nodes of the reference operator; Richardson in 1/n (as trapping_profile)
VELOCITY_GRID = np.linspace(0.0, 60.0, 6001)  # |x| grid of the sampler parameter tables
SAMPLER_STEPS = 400  # candidate parameters per |x| when tabulating the sampler
SPLIT_DISTANCES = (1e-2, 1e3)  # range of d = |x| - reach tried for the two-term bound, Doppler units
THERMAL_SIGMA = math.sqrt(0.5)  # std of one velocity component in units of the most probable speed (exp(-u^2))
DIPOLE_SHARE = 0.5  # E1 at the J = 1/2 -> 3/2 resonance (Dijkstra arXiv:1704.03416 section 11.1, p. 67); 1 in the far wings (p. 68-69): variant dephase_dip1
FRAME_SWITCH = 0.9  # |n_z| above which the frame helper vector is x instead of z
DIRECTION_FLOOR = 1e-300  # transverse direction norm floor (photons along z never reach the wall)
RAYLEIGH_FACTOR = 1.2958  # source factor with the Rayleigh share followed (trapping_feed.py output at ba8404c)
# Bleaching of the self-consistent feed (trapping_feed.py output at ba8404c): emission, source factor -> b
FEED_BLEACH = {("voigt", 1.0): 0.1266, ("voigt", RAYLEIGH_FACTOR): 0.0983,
               ("doppler", 1.0): 0.0741, ("doppler", RAYLEIGH_FACTOR): 0.0616}
# Phase of chi at those points, rad/mm, r = 0, 2, 6 mm (same output, column "rad/mm (R)")
FEED_PHASE = {("voigt", 1.0): (-7.9434, -4.1984, -0.47670), ("voigt", RAYLEIGH_FACTOR): (-8.1847, -4.4479, -0.56123),
              ("doppler", 1.0): (-8.3985, -5.4623, -1.5680), ("doppler", RAYLEIGH_FACTOR): (-8.5057, -5.5242, -1.5736)}
SOURCE_BIN_POINTS = 2001  # radial points of the bin average of the source
OPERATOR_FINE_POINTS = 200001  # radial points of the bin average of the operator's n
OPERATOR_CONVERGENCE_NODES = (256, 512, 1024)  # node counts printed by the operator mode
FIRST_FLIGHT_SAMPLES = 1_000_000  # first emissions of the next-event escape estimate (wing emissions are rare: ~0.4 %)
CHECK_SAMPLES = 1_000_000  # draws per sampler / limit / stationarity / correlation / geometry check
LINE_CORE = 1e-3  # k / k_max above which the line model is held to LINE_TOLERANCE
LINE_TOLERANCE = 1e-4  # max relative deviation of the line model from the package k (measured 6.2e-6)
STRENGTH_TOLERANCE = 1e-9  # relative spread allowed in S_l / ((2F'+1) branching)
SAMPLER_CHECK_X = (-3.0, 0.0, 1.5, 3.0, 5.0, 12.0, 80.0)  # |x| range of the sampler, both signs
SAMPLER_QUADRATURE_MARGIN = 6.0  # Doppler units beyond 0 and x of the quadrature of f(u)
SAMPLER_QUADRATURE_POINTS = 400001
NEAR_LORENTZ = 5.0  # |u - x| < NEAR_LORENTZ a: the Lorentz-dominated share of f(u)
CORRELATION_LINE = (1, 3)  # (ground, excited) index of the closed F = 2 -> F' = 3 line
CORRELATION_X = (-2.0, 0.0, 1.0, 4.0)  # incoming Doppler-unit offsets from that line
CORRELATION_DIPOLE = (0.0, 0.5, 1.0)  # E1 values of the correlation check
RAMAN_LINES = ((0, 1), (1, 2))  # (ground, excited) index of the open F = 1 -> F' = 1 and F = 2 -> F' = 2 lines
GEOMETRY_KR = (0.3, 1.0, 3.0)  # k R of the escape check
GEOMETRY_START = (0.0, 0.5)  # start radius / R of the escape check
GEOMETRY_ANGLES = 20001  # azimuth points of the closed-form escape quadrature
DISPLACEMENT_KR = 100.0  # k R of the displacement check (escape ~ Ki_2(100), negligible)
RECORD_HISTORIES = 40000  # histories per production run (t at r = 0 to about +-0.03)


class Medium(NamedTuple):
    detuning: np.ndarray  # Hz, package grid (reference of core_detuning)
    absorption: np.ndarray  # 1/m, package k
    emission: dict  # CFR name -> weights phi_j dnu_j
    centre: np.ndarray  # (L,) Hz, allowed (F, F') lines
    strength: np.ndarray  # (L,) rho_F pi_FF'^2
    lower: np.ndarray  # (L,) ground index
    upper: np.ndarray  # (L,) excited index
    line_of: np.ndarray  # (ground, excited) -> line index, -1 if forbidden
    branching: np.ndarray  # (excited, ground) P(F'' | F')
    doppler: float  # Hz, 1/e half width
    hwhm: float  # Hz, Lorentz half width gamma_perp / 2 pi
    p: float  # collisional share
    laser: float  # Hz
    alpha: float  # 1/m, k at the laser


class Model(NamedTuple):
    name: str
    cfr: str | None  # emission name for CFR models
    collision: str = "dephase"  # "dephase" or "transfer"
    mix_upper: bool = False  # collision draws F' statistically
    dipole: float = DIPOLE_SHARE  # E1 of the coherent phase function
    p: float | None = None  # override of the collisional share (limit checks)
    centre_only: bool = False  # collisional emission at the line centre (limit check)


MODELS = {m.name: m for m in (
    Model("voigt", "voigt"),
    Model("doppler", "doppler"),
    Model("dephase", None),
    Model("dephase_dip1", None, dipole=1.0),
    Model("dephase_iso", None, dipole=0.0),
    Model("dephase_mixF", None, mix_upper=True),
    Model("transfer", None, collision="transfer"),
    Model("limit_voigt", None, collision="transfer", p=1.0),
    Model("limit_doppler", None, collision="transfer", p=1.0, centre_only=True),
    Model("limit_coherent", None, p=0.0),
)}


class Sampler(NamedTuple):
    zheng: np.ndarray  # (grid,) bool, ZM02 method better
    u0: np.ndarray  # (grid,) ZM02 split point
    reach: np.ndarray  # (grid,) |x| - d of the two-term bound


def build_medium():
    """Package spectrum, CFR profiles and the line table of Rb87 D2 at the working point."""
    basis = build_basis("Rb87", ("D2",), "hyperfine")
    sup = build_superoperators(basis)
    rates = collision_rates(basis, "D2", tp.TEMPERATURE, tp.WAIST)
    spectrum = trapping.absorption_spectrum(basis, sup, "D2", rates)
    emission = {"voigt": trapping.voigt_emission(spectrum),
                "doppler": trapping.doppler_emission(spectrum, basis, "D2", rates)}
    energy, ground, excited = np.asarray(basis.energy), np.asarray(basis.ground), np.asarray(basis.excited["D2"])
    centres = (energy[excited][None, :] - energy[ground][:, None] - core_detuning(basis, 0.0)) / (2 * math.pi)
    strengths = np.asarray(basis.rho_thermal)[ground][:, None] * np.asarray(basis.pi_dipole["D2"])[np.ix_(ground, excited)] ** 2
    jumps = sum(np.abs(np.asarray(j)) ** 2 for j in basis.decay["D2"])[np.ix_(ground, excited)]
    lower, upper = np.nonzero(strengths > 0)
    line_of = -np.ones(strengths.shape, dtype=int)
    line_of[lower, upper] = np.arange(lower.size)
    gamma = basis.decay_rate["D2"]
    gamma_perp = (gamma + float(rates.self_broadening)) / 2 + float(rates.transit)
    return Medium(
        spectrum.detuning, spectrum.absorption, emission, centres[lower, upper], strengths[lower, upper],
        lower, upper, line_of, (jumps / jumps.sum(axis=0)).T, float(rates.doppler_width) / (2 * math.pi),
        gamma_perp / (2 * math.pi), float(rates.self_broadening) / (gamma + float(rates.self_broadening)),
        tp.DETUNING, float(np.interp(tp.DETUNING, spectrum.detuning, spectrum.absorption)),
    )


def voigt_h(a, x):
    """Voigt function H(a, x) = Re w(x + i a); int H dx = sqrt(pi)."""
    return special.wofz(x + 1j * a).real


def line_model(medium, nu):
    """Sum_l S_l H(a, x_l), unnormalised, at lab detunings nu (Hz)."""
    a = medium.hwhm / medium.doppler
    return voigt_h(a, (np.asarray(nu)[..., None] - medium.centre) / medium.doppler) @ medium.strength


def zheng_efficiency(a, x, u0):
    """Acceptance of the ZM02 sampler (appendix A) at |x| with split point u0 <= x."""
    theta = np.arctan((u0 - x) / a)
    return math.pi * voigt_h(a, x) / ((theta + math.pi / 2) + np.exp(-u0**2) * (math.pi / 2 - theta))


def split_efficiency(a, x, reach):
    """Acceptance of the two-term bound exp(-u^2) / d^2 + exp(-m^2) L(u), d = x - reach, m = max(reach, 0)."""
    d = x - reach
    return (math.pi * voigt_h(a, x) / a) / (math.sqrt(math.pi) / d**2 + np.exp(-np.maximum(reach, 0) ** 2) * math.pi / a)


def build_sampler(a):
    """Best parameter of each method on VELOCITY_GRID, and the better method there."""
    x = VELOCITY_GRID[:, None]
    u0 = x * np.linspace(0.0, 1.0, SAMPLER_STEPS)[None, :]
    reach = x - np.geomspace(*SPLIT_DISTANCES, SAMPLER_STEPS)[None, :]
    ez, es = zheng_efficiency(a, x, u0), split_efficiency(a, x, reach)
    iz, is_ = ez.argmax(axis=1), es.argmax(axis=1)
    rows = np.arange(x.shape[0])
    return Sampler(ez[rows, iz] >= es[rows, is_], u0[rows, iz], reach[rows, is_])


def parallel_velocity(sampler, a, x, rng):
    """u from f(u) ~ exp(-u^2) / ((x - u)^2 + a^2), by rejection; x (n,)."""
    sign = np.where(x < 0, -1.0, 1.0)
    ax = np.abs(x)
    index = np.searchsorted(VELOCITY_GRID, ax, side="right") - 1  # grid point below: its parameters stay valid at ax
    zheng, u0, reach = sampler.zheng[index], sampler.u0[index], sampler.reach[index]
    u = np.empty_like(ax)
    pending = np.arange(ax.size)
    while pending.size:
        z = zheng[pending]
        trial = np.where(z, zheng_trial(a, ax[pending], u0[pending], rng), split_trial(a, ax[pending], reach[pending], rng))
        accept = np.where(z, zheng_accept(trial, u0[pending], rng), split_accept(a, ax[pending], reach[pending], trial, rng))
        u[pending[accept]] = trial[accept]
        pending = pending[~accept]
    return sign * u


def zheng_trial(a, x, u0, rng):
    theta0 = np.arctan((u0 - x) / a)
    edge = np.exp(-u0**2)
    left = (theta0 + math.pi / 2) / ((1 - edge) * theta0 + (1 + edge) * math.pi / 2)
    low = rng.random(x.size) <= left
    theta = np.where(low, -math.pi / 2 + (theta0 + math.pi / 2) * rng.random(x.size),
                     theta0 + (math.pi / 2 - theta0) * rng.random(x.size))
    return x + a * np.tan(theta)


def zheng_accept(u, u0, rng):
    return rng.random(u.size) <= np.where(u <= u0, np.exp(-u**2), np.exp(u0**2 - u**2))


def split_trial(a, x, reach, rng):
    d = x - reach
    gauss = math.sqrt(math.pi) / d**2
    lorentz = np.exp(-np.maximum(reach, 0) ** 2) * math.pi / a
    pick = rng.random(x.size) * (gauss + lorentz) < gauss
    return np.where(pick, rng.normal(0.0, THERMAL_SIGMA, x.size), x + a * np.tan(math.pi * (rng.random(x.size) - 0.5)))


def split_accept(a, x, reach, u, rng):
    d = x - reach
    f = np.exp(-u**2) / ((x - u) ** 2 + a**2)
    bound = np.exp(-u**2) / d**2 + np.exp(-np.maximum(reach, 0) ** 2) / ((x - u) ** 2 + a**2)
    return rng.random(u.size) * bound <= f


def isotropic(n, rng):
    mu = 2 * rng.random(n) - 1
    phi = 2 * math.pi * rng.random(n)
    s = np.sqrt(1 - mu**2)
    return np.stack([s * np.cos(phi), s * np.sin(phi), mu], axis=1)


def frame(direction):
    """Two unit vectors orthogonal to each direction (n, 3) and to each other."""
    helper = np.where(np.abs(direction[:, 2:3]) < FRAME_SWITCH, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    e1 = np.cross(direction, helper)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    return e1, np.cross(direction, e1)


def dipole_cosine(n, share, rng):
    """mu from share (3/8)(1 + mu^2) + (1 - share) / 2 on [-1, 1]."""
    mu = 2 * rng.random(n) - 1
    pending = np.nonzero(rng.random(n) < share)[0]
    while pending.size:
        trial = 2 * rng.random(pending.size) - 1
        ok = rng.random(pending.size) * 2 <= 1 + trial**2
        mu[pending[ok]] = trial[ok]
        pending = pending[~ok]
    return mu


def turn(direction, e1, e2, mu, rng):
    phi = 2 * math.pi * rng.random(mu.size)
    s = np.sqrt(1 - mu**2)
    return mu[:, None] * direction + s[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)


def pick(weights, rng):
    """Row-wise categorical draw from unnormalised weights (n, L)."""
    cum = np.cumsum(weights, axis=1)
    return (cum < rng.random(weights.shape[0])[:, None] * cum[:, -1:]).sum(axis=1)


def statistical_line(medium, n, rng):
    return pick(np.broadcast_to(medium.strength, (n, medium.strength.size)), rng)


def branch_line(medium, upper, rng):
    """Line (F'', F') with F'' from the branching of F'."""
    lower = (rng.random(upper.size) >= medium.branching[upper, 0]).astype(int)
    return medium.line_of[lower, upper]


def scatter(medium, model, sampler, nu, direction, coherent_allowed, rng):
    """PFR scattering of photons (nu, direction) by the atoms that absorb them; returns (nu, direction)."""
    n = nu.size
    a = medium.hwhm / medium.doppler
    p = medium.p if model.p is None else model.p
    x = (nu[:, None] - medium.centre) / medium.doppler
    line = pick(medium.strength * voigt_h(a, x), rng)
    u = parallel_velocity(sampler, a, x[np.arange(n), line], rng)
    e1, e2 = frame(direction)
    w = rng.normal(0.0, THERMAL_SIGMA, (n, 2))
    velocity = u[:, None] * direction + w[:, :1] * e1 + w[:, 1:] * e2  # units of the most probable speed
    offset = nu - medium.doppler * u - medium.centre[line]  # Hz, atom frame, from the absorbing line
    coherent = coherent_allowed & (rng.random(n) >= p)
    out_line = branch_line(medium, medium.upper[line], rng)
    out = np.empty_like(direction)
    out[coherent] = turn(direction[coherent], e1[coherent], e2[coherent], dipole_cosine(int(coherent.sum()), model.dipole, rng), rng)
    out[~coherent] = isotropic(int((~coherent).sum()), rng)
    lorentz = 0.0 if model.centre_only else medium.hwhm * np.tan(math.pi * (rng.random(n) - 0.5))
    if model.collision == "transfer":
        redrawn = rng.normal(0.0, THERMAL_SIGMA, (n, 3))
        velocity = np.where(coherent[:, None], velocity, redrawn)
    if model.collision == "transfer" or model.mix_upper:
        out_line = np.where(coherent, out_line, statistical_line(medium, n, rng))
    frame_nu = medium.centre[out_line] + np.where(coherent, offset, lorentz)
    return frame_nu + medium.doppler * (velocity * out).sum(axis=1), out


def cfr_emission(medium, model, n, rng):
    """Node j with probability phi_j dnu_j."""
    cdf = np.cumsum(medium.emission[model.cfr])
    return np.minimum(np.searchsorted(cdf, rng.random(n) * cdf[-1]), cdf.size - 1)


def opacity(medium, nu, node, b):
    k = np.where(node >= 0, medium.absorption[np.maximum(node, 0)], np.interp(nu, medium.detuning, medium.absorption))
    return b * k


def wall_distance(pos, unit):
    proj = (pos * unit).sum(axis=1)
    return -proj + np.sqrt(np.maximum(proj**2 + CELL_RADIUS**2 - (pos**2).sum(axis=1), 0.0))


def fly(pos, direction, k, rng):
    """Exponential flight; returns the new transverse position and the escaped mask."""
    perp = np.maximum(np.hypot(direction[:, 0], direction[:, 1]), DIRECTION_FLOOR)
    unit = direction[:, :2] / perp[:, None]
    with np.errstate(divide="ignore"):
        step = rng.exponential(size=k.size) / k * perp
    escaped = step >= wall_distance(pos, unit)
    return pos + np.where(escaped, 0.0, step)[:, None] * unit, escaped


def in_wing(medium, nu):
    return np.abs(nu[:, None] - medium.centre).min(axis=1) > WING_DOPPLER * medium.doppler


def bin_index(radius):
    """Tally bin of each radius, -1 outside the bins."""
    index = -np.ones(radius.size, dtype=int)
    index[radius <= BIN_HALF_WIDTH] = 0
    for j, r in enumerate(PROFILE_RADII[1:], start=1):
        index[np.abs(radius - r) <= BIN_HALF_WIDTH] = j
    return index


def bin_area(j):
    r = PROFILE_RADII[j]
    return math.pi * BIN_HALF_WIDTH**2 if j == 0 else math.pi * ((r + BIN_HALF_WIDTH) ** 2 - (r - BIN_HALF_WIDTH) ** 2)


def first_event(medium, model, sampler, n, rayleigh, rng):
    """Emission of the laser-excited atoms: (nu, direction, node, rayleigh tag)."""
    if model.cfr is None:
        laser = np.zeros((n, 3))
        laser[:, 2] = 1.0
        nu, direction = scatter(medium, model, sampler, np.full(n, medium.laser), laser, rayleigh, rng)
        return nu, direction, -np.ones(n, dtype=int), np.zeros(n, dtype=bool)
    tag = rayleigh & (rng.random(n) >= medium.p)
    node = np.where(tag, -1, cfr_emission(medium, model, n, rng))
    nu = np.where(tag, medium.laser, medium.detuning[np.maximum(node, 0)])
    return nu, isotropic(n, rng), node, tag


def reemit(medium, model, sampler, nu, direction, node, tag, rng):
    """New emission of absorbed photons."""
    if model.cfr is None:
        nu, direction = scatter(medium, model, sampler, nu, direction, np.ones(nu.size, dtype=bool), rng)
        return nu, direction, node, tag
    tag = tag & (rng.random(nu.size) >= medium.p)
    node = np.where(tag, -1, cfr_emission(medium, model, nu.size, rng))
    return np.where(tag, medium.laser, medium.detuning[np.maximum(node, 0)]), isotropic(nu.size, rng), node, tag


class Tally(NamedTuple):
    count: np.ndarray  # (H,) reabsorptions
    bins: np.ndarray  # (H, bins) absorptions per bin
    wing: np.ndarray  # (H,) wing emissions
    emitted: np.ndarray  # (H,) emissions


def transport(medium, model, sampler, b, start, histories, rayleigh, rng):
    """Follow histories photons to escape; per-history tallies."""
    match start:
        case "axis":
            pos = np.zeros((histories, 2))
        case "beam":
            pos = rng.normal(0.0, tp.WAIST / 2, (histories, 2))
        case _:
            raise ValueError(f"unknown start {start!r}: axis or beam")
    nu, direction, node, tag = first_event(medium, model, sampler, histories, rayleigh, rng)
    hist = np.arange(histories)
    count, wing, emitted = np.zeros(histories), in_wing(medium, nu).astype(float), np.ones(histories)
    bins = np.zeros((histories, len(PROFILE_RADII)))
    while hist.size:
        pos, escaped = fly(pos, direction, opacity(medium, nu, node, b), rng)
        keep = ~escaped
        hist, pos, direction, nu, node, tag = hist[keep], pos[keep], direction[keep], nu[keep], node[keep], tag[keep]
        count += np.bincount(hist, minlength=histories)
        where = bin_index(np.hypot(pos[:, 0], pos[:, 1]))
        for j in range(len(PROFILE_RADII)):
            bins[:, j] += np.bincount(hist[where == j], minlength=histories)
        nu, direction, node, tag = reemit(medium, model, sampler, nu, direction, node, tag, rng)
        wing += np.bincount(hist, weights=in_wing(medium, nu), minlength=histories)
        emitted += np.bincount(hist, minlength=histories)
    return Tally(count, bins, wing, emitted)


def first_flight(medium, model, sampler, b, rayleigh, rng):
    """Next-event escape of the first emission from the axis: E[Ki_2(b k R)], mean and error."""
    nu, _, node, _ = first_event(medium, model, sampler, FIRST_FLIGHT_SAMPLES, rayleigh, rng)
    return mean_error(np.asarray(trapping.bickley(2, opacity(medium, nu, node, b) * CELL_RADIUS)))


def mean_error(values):
    return float(values.mean()), float(values.std(ddof=1) / math.sqrt(values.size))


def tail_escape(count, start):
    """g = 1 / E[N - n0 | N > n0] with n0 = start <N>, and its error."""
    n0 = math.floor(start * count.mean())
    tail = count[count > n0] - n0
    g = 1 / tail.mean()
    return g, g / math.sqrt(tail.size), tail.size


def source_bins():
    """Bin average of exp(-2 r^2 / w^2)."""
    out = []
    for j, r in enumerate(PROFILE_RADII):
        lo, hi = (0.0, BIN_HALF_WIDTH) if j == 0 else (r - BIN_HALF_WIDTH, r + BIN_HALF_WIDTH)
        grid = np.linspace(lo, hi, SOURCE_BIN_POINTS)
        out.append(np.trapezoid(np.exp(-2 * grid**2 / tp.WAIST**2) * grid, grid) / np.trapezoid(grid, grid))
    return np.array(out)


def profile(tally, rayleigh, p):
    """n(r) / s(0) per bin: mean and error, and the trapped part (n - s) / s(0) per history."""
    scale = math.pi * tp.WAIST**2 / 2 / (p if rayleigh else 1.0)
    areas = np.array([bin_area(j) for j in range(len(PROFILE_RADII))])
    trapped = tally.bins * scale / areas
    return source_bins(), trapped


def summary(medium, model, sampler, tally, b, start, rayleigh, rng):
    """One line per run."""
    count, dcount = mean_error(tally.count)
    wing = tally.wing.sum() / tally.emitted.sum()
    text = f"<N> = {count:.4e} +- {dcount:.1e}, wing share {wing:.4f}"
    if start == "axis":
        esc, desc = first_flight(medium, model, sampler, b, rayleigh, rng)
        text += f", first-flight escape {esc:.4e} +- {desc:.1e}"
        for s in TAIL_STARTS:
            g, dg, m = tail_escape(tally.count, s)
            text += f", g(n0={s:g}<N>) = {g:.4e} +- {dg:.1e} [{m}]"
    else:
        base, trapped = profile(tally, rayleigh, medium.p)
        for j, r in enumerate(PROFILE_RADII):
            m, e = mean_error(trapped[:, j])
            text += f", n/s({r*1e3:g} mm) = {base[j] + m:.4e} +- {e:.1e}"
    return text


def run(medium, sampler, name, b, start, histories, rayleigh, rng):
    model = MODELS[name]
    clock = time.perf_counter()
    tally = transport(medium, model, sampler, b, start, histories, rayleigh, rng)
    print(f"{name:13s} b={b:.4f} {start:4s} rayleigh={rayleigh!s:5s} H={histories}: {summary(medium, model, sampler, tally, b, start, rayleigh, rng)} "
          f"[{time.perf_counter()-clock:.1f} s]", flush=True)
    return tally


def trapped_profile(medium, tally, rayleigh):
    """(n - s) / s(0) per bin: mean (bins,) and error (bins,)."""
    _, trapped = profile(tally, rayleigh, medium.p)
    return trapped.mean(axis=0), trapped.std(axis=0, ddof=1) / math.sqrt(trapped.shape[0])


def position(pfr, voigt, doppler):
    """t = ln(pfr / voigt) / ln(doppler / voigt) per bin (0 at the Voigt bound, 1 at the Doppler core), and its error."""
    (mp, ep), (mv, ev), (md, ed) = pfr, voigt, doppler
    span = np.log(md / mv)
    t = np.log(mp / mv) / span
    dt = np.sqrt((ep / mp) ** 2 + (1 - t) ** 2 * (ev / mv) ** 2 + t**2 * (ed / md) ** 2) / np.abs(span)
    return t, dt


def verdict(label, value, error, reference, ledger):
    """Print a value against its reference with z = (value - reference) / error, and log (label, z) in ledger."""
    z = (value - reference) / error if error > 0 else (0.0 if value == reference else math.inf)
    print(f"  {label}: {value:.5e} +- {error:.1e} vs {reference:.5e} (z {z:+.2f})", flush=True)
    ledger.append((label, z))


def settle(ledger):
    """End of a mode: AssertionError listing every comparison with |z| >= Z_MAX."""
    failures = [f"{label} (z {z:+.2f})" for label, z in ledger if not abs(z) < Z_MAX]
    print(f"\n{len(ledger) - len(failures)} of {len(ledger)} comparisons within |z| < {Z_MAX:g}")
    assert not failures, f"{len(failures)} comparisons with |z| >= {Z_MAX:g}: " + "; ".join(failures)


def variant_spread(values):
    """Largest pairwise |ln R_i - ln R_j| / error over the PFR variants, per bin; values: [(mean, error)]."""
    worst = np.zeros(len(PROFILE_RADII))
    for i, (mi, ei) in enumerate(values):
        for mj, ej in values[i + 1:]:
            worst = np.maximum(worst, np.abs(np.log(mi / mj)) / np.hypot(ei / mi, ej / mj))
    return worst


def record(medium, sampler, histories, names, bleaches, rng):
    """All models at all b: axis and beam runs, CFR against the operator; then the position of each PFR variant in the bracket."""
    unknown = [name for name in names if name not in MODELS]
    if unknown:
        raise ValueError(f"unknown models {unknown}; known: {', '.join(MODELS)}")
    if not {"voigt", "doppler"} <= set(names):
        raise ValueError("record needs both CFR bounds, voigt and doppler, in the model list")
    ledger, profiles = [], {}
    for b in bleaches:
        for name in names:
            axis = run(medium, sampler, name, b, "axis", histories, False, rng)
            for rayleigh in (False, True):
                beam = run(medium, sampler, name, b, "beam", histories, rayleigh, rng)
                profiles[name, b, rayleigh] = trapped_profile(medium, beam, rayleigh)
            if MODELS[name].cfr is not None:
                against_operator(medium, MODELS[name], sampler, b, axis, profiles[name, b, False], rng, ledger)
    if 1.0 in bleaches:
        print("note: the doppler error bars at b = 1 are conservative, not a calibrated 1 sigma "
              "(review: seed-to-seed spread / quoted error 0.56 - 0.97 over 6 seeds)")
    pfr = [name for name in names if MODELS[name].cfr is None]
    radii = ", ".join(f"{r*1e3:g}" for r in PROFILE_RADII)
    print(f"\nposition t = ln(R_PFR / R_V) / ln(R_D / R_V) of the trapped part n - s at r = {radii} mm")
    for b in bleaches:
        for rayleigh in (False, True):
            bounds = profiles["voigt", b, rayleigh], profiles["doppler", b, rayleigh]
            rows = [position(profiles[name, b, rayleigh], *bounds) for name in pfr]
            for name, (t, dt) in zip(pfr, rows, strict=True):
                print(f"{name:13s} b={b:.4f} rayleigh={rayleigh!s:5s}: " + ", ".join(f"{v:+.3f} +- {e:.3f}" for v, e in zip(t, dt, strict=True)))
            if rows:
                t, dt = np.array([t for t, _ in rows]), np.array([dt for _, dt in rows])
                spread = variant_spread([profiles[name, b, rayleigh] for name in pfr])
                print(f"  t range over variants b={b:.4f} rayleigh={rayleigh!s:5s}: "
                      + ", ".join(f"[{lo:+.3f}, {hi:+.3f}] (errors <= {e:.3f}, largest variant spread {s:.1f} standard errors)"
                                  for lo, hi, e, s in zip(t.min(axis=0), t.max(axis=0), dt.max(axis=0), spread, strict=True)))
    print(f"\nphase of chi(r), rad/mm, at r = {radii} mm: phi_V + t (phi_D - phi_V), t at b_V and b_D of the feed"
          f" (source factor 1: no Rayleigh; {RAYLEIGH_FACTOR}: --rayleigh runs); window statistical only")
    for factor, rayleigh in ((1.0, False), (RAYLEIGH_FACTOR, True)):
        pv, pd = np.array(FEED_PHASE["voigt", factor]), np.array(FEED_PHASE["doppler", factor])
        print(f"source factor {factor}: Voigt {pv}, Doppler core {pd}")
        phases = []
        for name in pfr:
            for key in ("voigt", "doppler"):
                b = FEED_BLEACH[key, factor]
                if (name, b, rayleigh) in profiles:
                    t, dt = position(profiles[name, b, rayleigh], profiles["voigt", b, rayleigh], profiles["doppler", b, rayleigh])
                    phase, error = pv + t * (pd - pv), dt * np.abs(pd - pv)
                    phases += [phase - error, phase + error]
                    print(f"  {name:13s} t at b_{key[0].upper()} = {b}: phase " + ", ".join(f"{v:+.3f} +- {e:.3f}" for v, e in zip(phase, error, strict=True)))
        if phases:
            low, high = np.min(phases, axis=0), np.max(phases, axis=0)
            print(f"  PFR window source factor {factor} (variants, both b, 1 sigma): "
                  + ", ".join(f"[{lo:+.3f}, {hi:+.3f}] removes {1-(hi-lo)/abs(d-v):.0%} of the bracket"
                              for lo, hi, v, d in zip(low, high, pv, pd, strict=True)))
    settle(ledger)


def against_operator(medium, model, sampler, b, axis, beam, rng, ledger):
    """MC CFR run against the operator (Richardson); the operator's discretisation error |Richardson - finest| enters z in quadrature."""
    reference, finest = operator_reference(medium, model.cfr, b)
    count = mean_error(axis.count)
    escape = first_flight(medium, model, sampler, b, False, rng)
    g, dg, _ = tail_escape(axis.count, TAIL_STARTS[-1])
    base = source_bins()
    mc = [count, escape, (g, dg)] + [(base[j] + beam[0][j], beam[1][j]) for j in range(len(PROFILE_RADII))]
    labels = ["<N> axis", "first flight", "g", *(f"n/s({r*1e3:g} mm)" for r in PROFILE_RADII)]
    order = [1, 0, 2, *range(3, 3 + len(PROFILE_RADII))]  # operator rows: escape[0], <N>, g, bins
    print(f"  {model.name} b={b:.4f} vs operator (error: MC and |Richardson - n={OPERATOR_NODES[-1]}| in quadrature):")
    for label, (value, error), i in zip(labels, mc, order, strict=True):
        verdict(f"{model.name} b={b:.4f} {label}", value, math.hypot(error, reference[i] - finest[i]), reference[i], ledger)


def operator_rows(medium, name, b, nodes):
    """Per node count: operator numbers from the axis (escape[0], <N>, g) and n / s(0) averaged over the tally bins."""
    rows = []
    for count in nodes:
        radius = radial_grid(count, CELL_RADIUS).r
        source = np.exp(-2 * radius**2 / tp.WAIST**2)
        op, n = tp.solve(radius, trapping.Spectrum(medium.detuning, b * medium.absorption, None), medium.emission[name], source)
        fine = np.linspace(0, CELL_RADIUS, OPERATOR_FINE_POINTS)
        nf = np.interp(fine, radius, n)
        avg = []
        for j, r in enumerate(PROFILE_RADII):
            lo, hi = (0.0, BIN_HALF_WIDTH) if j == 0 else (r - BIN_HALF_WIDTH, r + BIN_HALF_WIDTH)
            m = (fine >= lo) & (fine <= hi)
            avg.append(np.trapezoid(nf[m] * fine[m], fine[m]) / np.trapezoid(fine[m], fine[m]))
        rows.append(np.array([op.escape[0], trapping.scattering_count(op)[0], trapping.escape_factor(op), *avg]))
    return rows


def operator_reference(medium, name, b):
    """Richardson in 1/n from OPERATOR_NODES (n, 2n), and the finer row."""
    coarse, fine = operator_rows(medium, name, b, OPERATOR_NODES)
    return 2 * fine - coarse, fine


def operator_table(medium, bleaches):
    """Operator numbers at OPERATOR_CONVERGENCE_NODES and the Richardson of OPERATOR_NODES."""
    for name in ("voigt", "doppler"):
        for b in bleaches:
            rows = dict(zip(OPERATOR_CONVERGENCE_NODES, operator_rows(medium, name, b, OPERATOR_CONVERGENCE_NODES), strict=True))
            rows["Richardson"] = 2 * rows[OPERATOR_NODES[1]] - rows[OPERATOR_NODES[0]]
            for label, ref in rows.items():
                print(f"operator {name} b={b:.4f} {label}: escape[0] {ref[0]:.4e}, <N> axis {ref[1]:.4e}, g {ref[2]:.4e}, bin n/s "
                      + ", ".join(f"{v:.4e}" for v in ref[3:]), flush=True)


def check(medium, sampler, rng):
    """Line model and data, sampler, velocity memory, geometry, PFR limits and stationarity; fails on any |z| >= Z_MAX."""
    ledger = []
    a = medium.hwhm / medium.doppler
    model = line_model(medium, medium.detuning)
    core = medium.absorption > LINE_CORE * medium.absorption.max()
    scale = (model[core] @ medium.absorption[core]) / (model[core] @ model[core])
    rel = np.abs(scale * model / medium.absorption - 1)
    print(f"a = {a:.5f}, Doppler 1/e half width {medium.doppler/1e6:.2f} MHz, HWHM {medium.hwhm/1e6:.3f} MHz, p = {medium.p:.4f}, alpha = {medium.alpha:.3f} /m")
    print(f"line model vs package k: max |rel| {rel[core].max():.2e} where k > {LINE_CORE:g} k_max (tolerance {LINE_TOLERANCE:g}), {rel.max():.2e} everywhere")
    ledger.append(("line model", 0.0 if rel[core].max() < LINE_TOLERANCE else math.inf))
    ratio = medium.strength / ((2 * medium.upper + 1) * medium.branching[medium.upper, medium.lower])
    print(f"S_l / ((2F'+1) branching(F' -> F)): {ratio.min():.6f} - {ratio.max():.6f} (equal: statistical F' x branching = S); lines (F, F', centre GHz, S): "
          + "; ".join(f"({f+1},{e}, {c/1e9:+.4f}, {s:.4f})" for f, e, c, s in zip(medium.lower, medium.upper, medium.centre, medium.strength, strict=True)))
    ledger.append(("line strengths", 0.0 if ratio.max() - ratio.min() < STRENGTH_TOLERANCE * ratio.mean() else math.inf))
    sampler_check(medium, sampler, rng, ledger)
    correlation_check(medium, sampler, rng, ledger)
    raman_check(medium, sampler, rng, ledger)
    geometry_check(rng, ledger)
    for name, cfr in (("limit_voigt", "voigt"), ("limit_doppler", "doppler")):
        laser = np.zeros((CHECK_SAMPLES, 3))
        laser[:, 2] = 1.0
        nu, _ = scatter(medium, MODELS[name], sampler, np.full(CHECK_SAMPLES, medium.laser), laser, np.ones(CHECK_SAMPLES, dtype=bool), rng)
        compare_spectrum(medium, f"{name} (laser in)", nu, cfr, ledger)
    for name in [n for n, m in MODELS.items() if m.cfr is None]:
        incoming = cfr_emission(medium, MODELS["voigt"], CHECK_SAMPLES, rng)  # fresh per variant: independent z
        nu, _ = scatter(medium, MODELS[name], sampler, medium.detuning[incoming], isotropic(CHECK_SAMPLES, rng), np.ones(CHECK_SAMPLES, dtype=bool), rng)
        target = "doppler" if MODELS[name].centre_only else "voigt"
        compare_spectrum(medium, f"{name} (Voigt, isotropic in: stationarity)", nu, target, ledger)
    settle(ledger)


def sampler_check(medium, sampler, rng, ledger):
    """Mean of u and the Lorentz-dominated share of f(u) against quadrature, both signs of x."""
    a = medium.hwhm / medium.doppler
    for x in SAMPLER_CHECK_X:
        u = parallel_velocity(sampler, a, np.full(CHECK_SAMPLES, x), rng)
        grid = np.linspace(min(x, 0.0) - SAMPLER_QUADRATURE_MARGIN, max(x, 0.0) + SAMPLER_QUADRATURE_MARGIN, SAMPLER_QUADRATURE_POINTS)
        f = np.exp(-grid**2) / ((x - grid) ** 2 + a**2)
        norm = np.trapezoid(f, grid)
        near = np.trapezoid(f * (np.abs(grid - x) < NEAR_LORENTZ * a), grid) / norm
        index = min(np.searchsorted(VELOCITY_GRID, abs(x)), VELOCITY_GRID.size - 1)
        eff = zheng_efficiency(a, abs(x), sampler.u0[index]) if sampler.zheng[index] else split_efficiency(a, abs(x), sampler.reach[index])
        print(f"sampler x = {x:+5.1f}: method {'ZM02' if sampler.zheng[index] else 'split'}, acceptance {float(eff):.3f}")
        verdict(f"sampler x={x:+g} <u>", *mean_error(u), np.trapezoid(grid * f, grid) / norm, ledger)
        verdict(f"sampler x={x:+g} share |u - x| < {NEAR_LORENTZ:g} a", np.mean(np.abs(u - x) < NEAR_LORENTZ * a),
                math.sqrt(near * (1 - near) / CHECK_SAMPLES), near, ledger)
    minimum = min(float(zheng_efficiency(a, x, u0)) if z else float(split_efficiency(a, x, r))
                  for x, z, u0, r in zip(VELOCITY_GRID, sampler.zheng, sampler.u0, sampler.reach, strict=True))
    print(f"lowest sampler acceptance on the grid: {minimum:.3f}")


def correlation_check(medium, sampler, rng, ledger):
    """Coherent scattering on one closed line: moments of the lab frequency out against the closed forms (docstring)."""
    a = medium.hwhm / medium.doppler
    line = medium.line_of[CORRELATION_LINE]
    single = medium._replace(strength=np.where(np.arange(medium.strength.size) == line, medium.strength, 0.0))
    incoming = np.zeros((CHECK_SAMPLES, 3))
    incoming[:, 2] = 1.0
    print(f"velocity memory: coherent scattering on (F, F') = ({CORRELATION_LINE[0]+1}, {CORRELATION_LINE[1]}), photon along z; y = (nu_out - centre) / Doppler")
    for share in CORRELATION_DIPOLE:
        model = MODELS["limit_coherent"]._replace(dipole=share)
        mu2 = 2 * share / 5 + (1 - share) / 3
        for x in CORRELATION_X:
            nu, out = scatter(single, model, sampler, np.full(CHECK_SAMPLES, medium.centre[line] + x * medium.doppler), incoming,
                              np.ones(CHECK_SAMPLES, dtype=bool), rng)
            y = (nu - medium.centre[line]) / medium.doppler
            faddeeva = special.wofz(x + 1j * a)
            offset = a * faddeeva.imag / faddeeva.real  # E[x - u]
            offset2 = a / (math.sqrt(math.pi) * faddeeva.real) - a**2  # E[(x - u)^2]
            u1, u2 = x - offset, x**2 - 2 * x * offset + offset2
            for label, values, exact in (("E[y]", y, offset), ("E[y^2]", y**2, offset2 + u2 * mu2 + THERMAL_SIGMA**2 * (1 - mu2)),
                                         ("E[y mu]", y * out[:, 2], u1 * mu2)):
                verdict(f"memory E1={share:g} x={x:+g} {label}", *mean_error(values), exact, ledger)


def raman_check(medium, sampler, rng, ledger):
    """Coherent scattering at the centre of an open line: share emitted on the other ground level against the branching."""
    incoming = np.zeros((CHECK_SAMPLES, 3))
    incoming[:, 2] = 1.0
    for ground, excited in RAMAN_LINES:
        line, partner = medium.line_of[ground, excited], medium.line_of[1 - ground, excited]
        single = medium._replace(strength=np.where(np.arange(medium.strength.size) == line, medium.strength, 0.0))
        nu, _ = scatter(single, MODELS["limit_coherent"], sampler, np.full(CHECK_SAMPLES, medium.centre[line]), incoming,
                        np.ones(CHECK_SAMPLES, dtype=bool), rng)
        shifted = np.abs(nu - medium.centre[partner]) < np.abs(nu - medium.centre[line])
        share = float(medium.branching[excited, 1 - ground])
        verdict(f"Raman share (F, F') = ({ground+1}, {excited}) -> F'' = {2-ground}", float(shifted.mean()),
                math.sqrt(share * (1 - share) / CHECK_SAMPLES), share, ledger)


def geometry_check(rng, ledger):
    """One flight of uniform k: escape against the azimuthal Ki_2 quadrature, and the mean square transverse step."""
    phi = np.linspace(0.0, 2 * math.pi, GEOMETRY_ANGLES)
    for start in GEOMETRY_START:
        r0 = start * CELL_RADIUS
        chord = -r0 * np.cos(phi) + np.sqrt(CELL_RADIUS**2 - (r0 * np.sin(phi)) ** 2)
        pos = np.zeros((CHECK_SAMPLES, 2))
        pos[:, 0] = r0
        for kr in GEOMETRY_KR:
            k = kr / CELL_RADIUS
            _, escaped = fly(pos, isotropic(CHECK_SAMPLES, rng), np.full(CHECK_SAMPLES, k), rng)
            exact = float(np.trapezoid(np.asarray(trapping.bickley(2, k * chord)), phi) / (2 * math.pi))
            verdict(f"geometry escape r0={start:g} R, k R={kr:g}", escaped.mean(), math.sqrt(exact * (1 - exact) / CHECK_SAMPLES), exact, ledger)
    k = DISPLACEMENT_KR / CELL_RADIUS
    moved, escaped = fly(np.zeros((CHECK_SAMPLES, 2)), isotropic(CHECK_SAMPLES, rng), np.full(CHECK_SAMPLES, k), rng)
    verdict(f"geometry k^2 E[rho^2] of one flight, k R={DISPLACEMENT_KR:g}", *mean_error(k**2 * (moved[~escaped] ** 2).sum(axis=1)), 4 / 3, ledger)


def compare_spectrum(medium, label, nu, cfr, ledger):
    """Escape from the axis E[Ki_2(kR)], <ln k> and wing share of emitted nu against a CFR profile."""
    k = np.interp(nu, medium.detuning, medium.absorption)
    weights = medium.emission[cfr] / medium.emission[cfr].sum()
    print(f"{label} against {cfr}:")
    verdict(f"{label} E[Ki_2(kR)]", *mean_error(np.asarray(trapping.bickley(2, k * CELL_RADIUS))),
            float(np.asarray(trapping.bickley(2, medium.absorption * CELL_RADIUS)) @ weights), ledger)
    verdict(f"{label} <ln k>", *mean_error(np.log(k)), float(weights @ np.log(medium.absorption)), ledger)
    share = float(weights @ in_wing(medium, medium.detuning))
    verdict(f"{label} wing share", float(in_wing(medium, nu).mean()), math.sqrt(share * (1 - share) / nu.size), share, ledger)


def main(argv):
    rng = np.random.default_rng(SEED)
    medium = build_medium()
    sampler = build_sampler(medium.hwhm / medium.doppler)
    mode = argv[1] if len(argv) > 1 else "check"
    match mode:
        case "check":
            check(medium, sampler, rng)
        case "operator":
            operator_table(medium, [float(v) for v in argv[2:]] or sorted({1.0, *FEED_BLEACH.values()}, reverse=True))
        case "run":
            name, b, start, histories = argv[2], float(argv[3]), argv[4], int(argv[5])
            run(medium, sampler, name, b, start, histories, "--rayleigh" in argv, rng)
        case "record":
            histories = int(argv[2]) if len(argv) > 2 else RECORD_HISTORIES
            names = argv[3].split(",") if len(argv) > 3 else [n for n in MODELS if not n.startswith("limit")]
            bleaches = [float(v) for v in argv[4].split(",")] if len(argv) > 4 else [1.0, *FEED_BLEACH.values()]
            record(medium, sampler, histories, names, bleaches, rng)
        case _:
            raise ValueError(f"unknown mode {mode!r}: check, operator, run or record")


if __name__ == "__main__":
    main(sys.argv)
