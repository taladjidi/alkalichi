"""Radiation trapping at the working point: escape, R_trap(r), kernel range, z coupling, bleaching.

One-off calculation record (not part of alkalichi). Question: how strong and how nonlocal is
the pumping by trapped resonance photons in the 150 C pure Rb87 cell (12.7 mm radius) driven
by a 5 W, w = 2.23 mm beam at -2.5 GHz from F = 2 -> F' = 3?

Model (alkalichi.trapping): linear k(nu) of the package (hyperfine basis), complete frequency
redistribution (CFR) with two emission profiles (full Voigt, phi ~ k; Doppler core only),
infinite cylinder with a z-uniform source and absorbing walls, Holstein steady state
n = s + M n on annuli centred on radial_grid(n, R) nodes.
Source: the laser excites R_L(r) = alpha I(r) / (N hbar omega) per atom (linear alpha);
a fraction p = Gamma_self / (Gamma + Gamma_self) of these excitations is redistributed onto
the resonance lines (the rest is Rayleigh light at nu_L, k = alpha), so
s(r) = p R_L(r) / Gamma. The Rayleigh light re-absorbed in the cylinder (1 - Ki_2(alpha R)
from the axis) splits again with p, which gives p_eff = p / (1 - (1 - p)(1 - Ki_2(alpha R)));
the source scale p_eff / p is the upper variant below (it puts the re-absorbed Rayleigh
excitations on the beam profile, which overstates the axis). Saturation and optical pumping
lower alpha I; the tier-1 ratio Im chi(I0) / Im chi(0) on axis is printed.

Rates. Gamma M n is the NET absorption rate per atom of the trapped light: k already counts
the stimulated emission. The gross rate per ground-state atom, R_trap (the quantity of
Rates.trapping), follows from net = R_trap (1 - (1 + g_g / g_e) n_e) = R_trap (1 - 1.5 n_e) on
D2. In the linear solve n_e -> 0 and both coincide. In the bleached estimate (uniform
k -> b k with b = 1 - 1.5 n(0)) the model's photon flux times the unbleached k is
R_trap = R_net / b at every radius (= R_net / (1 - 1.5 n(0)) on axis).

Bleached variants: source scale in SOURCE_SCALES x {source fixed, source x b (the laser
absorption bleached like the lines)} x {Voigt, Doppler-core emission}; the printed ranges
are over these variants. Every number holds near the entrance window only (the laser decays
over 1/alpha = 17 mm).

Usage (scratch copy of the repo, its own venv; a few minutes on an M3 Max):
    uv run --no-sync python docs/research/checks/trapping_profile.py
"""

import math

import jax.numpy as jnp
import numpy as np
from scipy import integrate

from alkalichi import trapping
from alkalichi.ballistic import kernel as ballistic_kernel, radial_grid
from alkalichi.basis import build_basis
from alkalichi.constants import CELL_RADIUS, HBAR
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.rates import most_probable_speed, spin_exchange_rate, transit_rate
from alkalichi.susceptibility import (
    collision_rates,
    core_detuning,
    default_velocity_points,
    susceptibility,
)
from alkalichi.table import doppler_tolerance, production_basis

TEMPERATURE = 273.15 + 150.0  # K
WAIST = 2.23e-3  # m, 1/e^2 intensity radius
POWER = 5.0  # W
DETUNING = -2.5e9  # Hz from F = 2 -> F' = 3
CELL_LENGTH = 0.20  # m (the laser is absorbed long before; the cylinder is taken infinite)
NODES = (256, 512)  # radial nodes; g and the profile converge as 1/n, Richardson from these two
BLEACH_NODES = 128  # radial nodes of the bleaching bisection (estimate only)
BLEACH_STEPS = 16  # bisection steps in ln b on [ln BLEACH_FLOOR, 0]: 1e-4 in ln b
BLEACH_FLOOR = 1e-3  # lowest b searched; the printed residual n(0) - (1 - b) / 1.5 checks the bracket
SOURCE_SCALES = (None, 1.0, 0.5, 0.25, 0.1)  # None: p_eff / p (Rayleigh re-absorption); 0.5: tier-1 saturation; lower: z-localisation, F' and saturation margins
DEGENERACY_RATIO = 8 / 16  # g(5S1/2) / g(5P3/2) of Rb87, (2J+1)(2I+1): stimulated emission share
PROFILE_RADII = (0.0, 0.5e-3, 1e-3, 2e-3, 3e-3, 4e-3, 6e-3, 8e-3, 10e-3, 12e-3, 12.6e-3)  # m
RANGES = (1e-4, 1e-3, 1e-2)  # m; shares of reabsorption from beyond these distances
AZAM_RANGE = 70e-6  # m; nonlocal range at 160 C, Azam et al. 2021, arXiv:2103.06637
DZ = 1e-2  # m; share of on-axis reabsorption from |dz| > DZ
SPIN_EXCHANGE = 9.4e4  # s^-1, R_SE at 150 C (docs/explanation/nonlocal.md)


def tier1_saturation(intensity):
    """Im chi(I) / Im chi(0) of tier 1 (production basis) at the working detuning."""
    basis = production_basis()
    sup = build_superoperators(basis)
    rates = collision_rates(basis, "D2", TEMPERATURE, WAIST)
    delta = core_detuning(basis, DETUNING)
    n = default_velocity_points(basis, "D2", rates, delta, doppler_tolerance(basis.wavelength["D2"]))
    mesh = tuple(jnp.asarray(a) for a in doppler_mesh(n))
    kw = dict(basis=basis, sup=sup, line="D2", delta=delta, rates=rates, mesh=mesh)
    return float(susceptibility(intensity, **kw).imag) / float(susceptibility(1e-6, **kw).imag)


def solve(radius, spectrum, emission, source):
    op = trapping.cylinder_operator(radius, CELL_RADIUS, spectrum.absorption, emission)
    n = trapping.holstein_solve(op, source)
    return op, n


def at(radius, values, r):
    return np.interp(r, radius, values)


def ballistic_share(distance, speed, rate):
    """Share of the ballistic kernel beyond distance: rate int_s^inf 2 pi r G(r) dr."""
    value = integrate.quad(ballistic_ring, distance, np.inf, args=(speed, rate), limit=200)[0]
    return rate * value


def ballistic_ring(r, speed, rate):
    return 2 * math.pi * r * ballistic_kernel(r, speed, rate)


def axis_z_share(absorption, emission, dz):
    """On-axis emitter in the cylinder: P(absorbed with |dz| > dz) / P(absorbed).

    A photon leaving the axis with |cos theta| = mu is absorbed inside the cylinder if its
    flight rho < R / sqrt(1 - mu^2); |dz| = rho mu.
    """
    mu, w = np.polynomial.legendre.leggauss(400)
    mu, w = (mu + 1) / 2, w / 2
    reach = CELL_RADIUS / np.sqrt(1 - mu**2)  # (q,)
    k = absorption[:, None]
    absorbed = 1 - np.exp(-k * reach)
    far = np.clip(np.exp(-k * dz / mu) - np.exp(-k * reach), 0, None)
    return float(emission @ far @ w / (emission @ absorbed @ w))


def bleached_solve(spectrum, emission, radius, source, bleach_source, b):
    """Holstein solve with k -> b k, and the source times b if bleach_source."""
    scaled = source * b if bleach_source else source
    return solve(radius, spectrum._replace(absorption=b * spectrum.absorption), emission, scaled)


def bleached_axis(spectrum, emission, radius, source, bleach_source):
    """Uniform bleaching b: k -> b k, with the on-axis excited fraction n(0) = (1 - b) / (1 + g_g / g_e)."""
    beta = 1 + DEGENERACY_RATIO
    lo, hi = math.log(BLEACH_FLOOR), 0.0
    for _ in range(BLEACH_STEPS):
        mid = (lo + hi) / 2
        b = math.exp(mid)
        _, n = bleached_solve(spectrum, emission, radius, source, bleach_source, b)
        if n[0] > (1 - b) / beta:
            hi = mid
        else:
            lo = mid
    b = math.exp((lo + hi) / 2)
    op, n = bleached_solve(spectrum, emission, radius, source, bleach_source, b)
    return b, n, trapping.reabsorbed(op, n), trapping.escape_factor(op)


def span(values):
    return f"{min(values):.2e} - {max(values):.2e}"


def validity(spectrum, basis, rates, gamma, gself, alpha, p):
    """Holstein regime numbers (Huennekens & Gallagher, PRA 28, 238 (1983), eqs. 8b, 9b, 10, 11) and the budget."""
    dop = float(rates.doppler_width) / (2 * math.pi)  # Hz, 1/e half width
    hwhm = (gamma + gself) / (4 * math.pi)  # Hz, Lorentz HWHM
    strength = spectrum.absorption @ spectrum.weight  # 1/m Hz
    k0 = spectrum.absorption.max()
    kp = strength / (math.pi * hwhm)  # peak of a pure Lorentzian of the same area
    print(f"Voigt a = HWHM / (1/e half width) = {hwhm/dop:.4f} (natural only {gamma/(4*math.pi)/dop:.4f}); "
          f"k0 R = {k0*CELL_RADIUS:.1f}; k0 R a = {k0*CELL_RADIUS*hwhm/dop:.2f} (H&G eq. 11 Doppler regime needs < 1)")
    print(f"Holstein Doppler eq. 8b with k0 R: g = {1.60/(k0*CELL_RADIUS*math.sqrt(math.pi*math.log(k0*CELL_RADIUS))):.3e}")
    valley = (spectrum.detuning > 1e9) & (spectrum.detuning < 5.5e9)
    cut = spectrum.detuning[valley][np.argmin(spectrum.absorption[valley])]
    low = (spectrum.absorption * spectrum.weight)[spectrum.detuning < cut].sum() / strength
    single = 1.115 / math.sqrt(math.pi * kp * CELL_RADIUS)
    groups = sum(share * share ** -0.5 for share in (low, 1 - low)) * single
    print(f"k_p = int k dnu / (pi HWHM) = {kp:.4e} /m, k_p R = {kp*CELL_RADIUS:.4e}; Holstein Lorentz eq. 9b: "
          f"g = {single:.3e} (one line) to {groups:.3e} (two hyperfine groups, split at {cut/1e9:.2f} GHz, low share {low:.3f})")
    print(f"Gamma_Br / (Gamma_Br + Gamma_N) = {gself/(gself+gamma):.3f} (H&G eq. 10 asks > 0.7); "
          f"escape detuning ~ HWHM sqrt(k_p R) = {hwhm*math.sqrt(kp*CELL_RADIUS)/1e9:.2f} GHz")
    ki2 = float(trapping.bickley(2, alpha * CELL_RADIUS))
    p_eff = p / (1 - (1 - p) * (1 - ki2))
    print(f"Rayleigh: alpha R = {alpha*CELL_RADIUS:.4f}, re-absorbed from the axis 1 - Ki_2(alpha R) = {1-ki2:.4f}; "
          f"p_eff = {p_eff:.4f}, source x {p_eff/p:.4f}")
    omega = 2 * math.pi * 299792458.0 / basis.wavelength["D2"]
    redistributed = p * POWER / (HBAR * omega)
    density = float(rates.density)
    print(f"budget: {POWER/(HBAR*omega):.4e} photons/s, {redistributed:.4e} redistributed; cell holds "
          f"{density*math.pi*CELL_RADIUS**2*CELL_LENGTH:.4e} atoms, the beam (pi w^2 / 2) over 1/alpha {density*math.pi*WAIST**2/2/alpha:.4e}")
    return p_eff / p, redistributed


def main():
    basis = build_basis("Rb87", ("D2",), "hyperfine")
    sup = build_superoperators(basis)
    rates = collision_rates(basis, "D2", TEMPERATURE, WAIST)
    gamma = basis.decay_rate["D2"]
    gself = float(rates.self_broadening)
    p = gself / (gamma + gself)
    spectrum = trapping.absorption_spectrum(basis, sup, "D2", rates)
    alpha = float(np.interp(DETUNING, spectrum.detuning, spectrum.absorption))
    density = float(rates.density)
    omega = 2 * math.pi * 299792458.0 / basis.wavelength["D2"]
    intensity0 = 2 * POWER / (math.pi * WAIST**2)
    excite0 = alpha * intensity0 / (density * HBAR * omega)  # s^-1 per atom, on axis
    ne0 = excite0 / gamma
    speed = most_probable_speed(TEMPERATURE, basis.mass)
    print(f"N = {density:.4e} m^-3, Gamma/2pi = {gamma/2/math.pi/1e6:.4f} MHz, Gamma_self/2pi = {gself/2/math.pi/1e6:.3f} MHz, p = {p:.4f}")
    print(f"spectrum: {spectrum.detuning.size} nodes, k_max = {spectrum.absorption.max():.4e} /m (1/k = {1e6/spectrum.absorption.max():.2f} um), k(nu_L) = {alpha:.3f} /m")
    print(f"on axis: I0 = {intensity0:.4e} W/m^2, R_L = alpha I0 / (N hbar omega) = {excite0:.4e} s^-1, n_e(0) = R_L / Gamma = {ne0:.4e}, s(0) = p n_e(0) = {p*ne0:.4e}")
    sat = tier1_saturation(intensity0)
    print(f"tier 1 (production basis, this waist): Im chi(I0) / Im chi(0) = {sat:.4f} on axis")
    rt = float(transit_rate(TEMPERATURE, basis.mass, WAIST)); rse = float(spin_exchange_rate(TEMPERATURE, basis.mass, density))
    print(f"transit_rate = {rt:.4e} s^-1, spin_exchange_rate = {rse:.4e} s^-1 (brief: {SPIN_EXCHANGE:.2e})")
    rayleigh, redistributed = validity(spectrum, basis, rates, gamma, gself, alpha, p)
    variants = []
    emissions = {"voigt": trapping.voigt_emission(spectrum), "doppler": trapping.doppler_emission(spectrum, basis, "D2", rates)}
    for name, emission in emissions.items():
        print(f"\n=== emission: {name}; <k> = {emission @ spectrum.absorption:.4e} /m, emission share with k < 1/R: {emission[spectrum.absorption < 1/CELL_RADIUS].sum():.4e}")
        rows = {}
        for n_nodes in NODES:
            radius = radial_grid(n_nodes, CELL_RADIUS).r
            source = p * excite0 / gamma * np.exp(-2 * radius**2 / WAIST**2)
            op, n = solve(radius, spectrum, emission, source)
            first = gamma * trapping.reabsorbed(op, source)
            total = gamma * trapping.reabsorbed(op, n)
            rows[n_nodes] = dict(radius=radius, op=op, n=n, first=first, total=total, source=source,
                                 g=trapping.escape_factor(op), esc0=op.escape[0], count0=trapping.scattering_count(op)[0])
            print(f"n={n_nodes}: g = {rows[n_nodes]['g']:.5e}, first-flight escape from axis = {op.escape[0]:.5e}, "
                  f"mean scatterings from axis = {rows[n_nodes]['count0']:.5e}, n(0)/s(0) = {n[0]/source[0]:.5e}, "
                  f"steady escape check = {(op.area*op.escape)@n/(op.area@source)-1:.1e}")
        a, b = (rows[k] for k in NODES)
        g_rich = 2 * b['g'] - a['g']
        print(f"Richardson: g = {g_rich:.4e}, mean scatterings from axis = {2 * b['count0'] - a['count0']:.4e}; "
              f"budget: excited atoms for steady escape = redistributed / (g Gamma) = {redistributed/(g_rich*gamma):.4e}")
        print(f"linear trapped excited fraction on axis n(0) = {b['n'][0]:.3e} (direct n_e(0) = {ne0:.3e})"
              + ("  <-- > 0.5: linear Holstein model invalid, the resonance lines are bleached" if b['n'][0] > 0.5 else ""))
        print("linear rates: n_e -> 0, so net = gross = R_trap = Gamma M n")
        print("r (mm)   R_trap (s^-1)   first   multiple   R_trap/(Gamma n_e(0))   first/(..)   [n=256 R_trap/(..)]")
        for r in PROFILE_RADII:
            tot, fst = at(b["radius"], b["total"], r), at(b["radius"], b["first"], r)
            print(f"{r*1e3:5.2f}  {tot:12.4e}  {fst:10.4e}  {tot-fst:10.4e}  {tot/(gamma*ne0):12.4e}  {fst/(gamma*ne0):10.4e}  [{at(a['radius'], a['total'], r)/(gamma*ne0):.4e}]")
        f0 = (2 * b["total"][0] - a["total"][0]) / (gamma * ne0)
        print(f"f(0) = R_trap(0)/(Gamma n_e(0)) = {f0:.4e} Richardson (n=512: {b['total'][0]/(gamma*ne0):.4e}, n=256: {a['total'][0]/(gamma*ne0):.4e})")
        # where the on-axis pumping comes from (emitter radius = distance for the axis annulus)
        m = (b["op"].area[:, None] * b["op"].transfer).T / b["op"].area[:, None]
        for label, ex in (("first", b["source"]), ("total", b["n"])):
            contrib = m[0] * ex
            shares = [contrib[b["radius"] > d].sum() / contrib.sum() for d in RANGES]
            print(f"on-axis {label} reabsorption from emitters beyond " + ", ".join(f"{d*1e3:g} mm: {s:.4f}" for d, s in zip(RANGES, shares)))
        # kernel shape, z-integrated, infinite medium
        tperp = trapping.transverse_transmission(np.array(RANGES + (AZAM_RANGE,)), spectrum.absorption, emission)
        grid = np.geomspace(1e-7, 2e-2, 400)
        tg = trapping.transverse_transmission(grid, spectrum.absorption, emission)
        median = float(np.interp(0.5, tg[::-1], grid[::-1]))
        slope = np.gradient(np.log(tg), np.log(grid))
        print(f"kernel (z-integrated, infinite medium): median transverse flight {median*1e6:.2f} um; "
              f"T_perp beyond 100 um, 1 mm, 1 cm, 70 um = {', '.join(f'{t:.4f}' for t in tperp)}; "
              f"d ln T_perp / d ln s at 0.1, 1, 10 mm = {', '.join(f'{np.interp(math.log(s), np.log(grid), slope):.3f}' for s in RANGES)}")
        shares = [axis_z_share(spectrum.absorption, emission, d) for d in (DZ, 1 / alpha)]
        print(f"on-axis emitter in the cylinder: share of its absorbed photons with |dz| > {DZ*1e2:g} cm = {shares[0]:.2e}, "
              f"> 1/alpha = {1e3/alpha:.1f} mm = {shares[1]:.2e} (first flight only)")
        coarse = radial_grid(BLEACH_NODES, CELL_RADIUS).r
        base = p * excite0 / gamma * np.exp(-2 * coarse**2 / WAIST**2)
        print("bleached variants (uniform k -> b k, n(0) = (1 - b) / 1.5); R_net = Gamma M n, R_trap = R_net / b (gross per ground-state atom)")
        print("scale  src x b   b        n(0)   resid     g          R_net(0)   R_trap(0)  R_net(6mm) R_trap(6mm)  R_trap(0)/transit R_trap(6mm)/transit")
        for scale in SOURCE_SCALES:
            factor = rayleigh if scale is None else scale
            for bleach_source in (False, True):
                bl, nb, mb, gb = bleached_axis(spectrum, emission, coarse, factor * base, bleach_source)
                net0, net6 = gamma * mb[0], gamma * np.interp(6e-3, coarse, mb)
                row = dict(b=bl, n0=nb[0], net0=net0, gross0=net0 / bl, net6=net6, gross6=net6 / bl)
                variants.append((name, row))
                print(f"{factor:5.3f}  {str(bleach_source):6s}  {bl:.4f}  {nb[0]:.3f}  {nb[0]-(1-bl)/1.5:+.1e}  {gb:.3e}  {net0:.3e}  {net0/bl:.3e}  "
                      f"{net6:.3e}  {net6/bl:.3e}  {net0/bl/rt:9.1f}  {net6/bl/rt:9.2f}", flush=True)
    print("\nranges over the bleached variants (R_net = R_trap (1 - 1.5 n_e); transit = " f"{rt:.4e} s^-1)")
    for name in (*emissions, "all"):
        rows = [row for label, row in variants if name in (label, "all")]
        print(f"{name:8s} n(0) {span([r['n0'] for r in rows])}; R_net(0) {span([r['net0'] for r in rows])}; R_trap(0) {span([r['gross0'] for r in rows])}; "
              f"R_net(6mm) {span([r['net6'] for r in rows])}; R_trap(6mm) {span([r['gross6'] for r in rows])}; "
              f"R_trap(0)/transit {min(r['gross0'] for r in rows)/rt:.0f} - {max(r['gross0'] for r in rows)/rt:.0f}; "
              f"R_trap(6mm)/transit {min(r['gross6'] for r in rows)/rt:.1f} - {max(r['gross6'] for r in rows)/rt:.1f}")
    print("\nballistic kernel (u / R_SE): share beyond 100 um, 1 mm, 1 cm = "
          + ", ".join(f"{ballistic_share(d, speed, SPIN_EXCHANGE):.4f}" for d in RANGES) + f"; mean free path {speed/SPIN_EXCHANGE*1e3:.3f} mm")


if __name__ == "__main__":
    main()
