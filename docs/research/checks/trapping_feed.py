"""Feed the bleached R_trap(r) of trapping_profile.py into tier 1 (Rates.trapping), per radius.

One-off calculation record (not part of alkalichi). Question: what does the trapped light do
to chi(r) near the entrance window at the working point (150 C, 5 W, w = 2.23 mm, -2.5 GHz)?

Photon side: trapping_profile.py's uniform-bleaching Holstein solve (k -> b k, infinite
cylinder, two CFR emission bounds). Its source scale (laser absorption relative to the linear
alpha) was a free parameter there (SOURCE_SCALES); here it is closed with tier 1 at every
radius, by fixed-point iteration: s(r) = f p R_L(r) / Gamma x Im chi(I(r), R_trap(r)) / Im chi(0, 0).
f brackets the Rayleigh light re-absorbed in the cell: 1 (none) to p_eff / p (all of it put
back on the beam profile, at the linear alpha; trapping_profile.py's upper variant).
Atom side: tier 1 on the production basis at (I(r), R_trap(r)), against the same atom at
(I(r), 0). The gross rate is R_trap = R_net / (1 - (1 + g_g / g_e) n(r)), the stimulated
emission of the local excited fraction. (R_net / b at every radius, trapping_profile.py's
conversion, is not used off axis: atoms fed with it absorb 3.6 times the photon side's net.)

shortcut: one bleaching factor b (the on-axis one) for the photon transport at every radius,
no z dependence; upgrade to an (r, z) operator with local k(r) when the numbers are to be more
than a bracket. Expected bias, not tested: the real periphery absorbs more than b k
(k(r) >= b k), so the model overstates the escape and R_trap(0) is probably a low estimate.

Checks printed. (1) Photon balance: the trapped light the tier-1 atoms absorb net,
sum_a A_a R (1 - (1 + g_g / g_e) n_e), over the photon side's net absorption; 1 if the atom
side takes what the transport delivers. (2) Tier 1's n_e against the Holstein n(r): given
R_trap this is tier 1's rate-equation limit R / (Gamma + (1 + g_g / g_e) R) under the trapped
light, up to the direct laser excitation that the Holstein n leaves out; it does not test the
transport. (3) The residual of the fixed point.

Usage (repo venv, through the job queue; a few minutes on an M3 Max):
    uv run --no-sync python docs/research/checks/trapping_feed.py
"""

import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import trapping_profile as tp
from alkalichi import trapping
from alkalichi.ballistic import radial_grid
from alkalichi.basis import build_basis
from alkalichi.constants import CELL_RADIUS, HBAR, SPEED_OF_LIGHT
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.rates import transit_rate
from alkalichi.susceptibility import (
    collision_rates,
    core_detuning,
    default_velocity_points,
    excited_population,
    susceptibility,
)
from alkalichi.table import doppler_tolerance, production_basis

INTENSITY_FLOOR = 1e-6  # W/m^2; stands for I = 0 (susceptibility needs I > 0), as in trapping_profile.py
SOURCE_ITERATIONS = 20  # cap of the fixed point; it contracts by about 0.3 per step (slope of Im chi with the source)
SOURCE_TOLERANCE = 1e-3  # largest change of I(r) / I0 x Im chi / Im chi(0, 0) between steps; the bisection in ln b resolves 1e-4
GAUSSIAN_EXPONENT = 2.0  # I(r) = I0 exp(-2 r^2 / w^2) with I0 = 2 P / (pi w^2): w is the 1/e^2 intensity radius
PHASE_PER_CHI = 0.5  # d phi / dz = (k / 2) Re chi, paraxial propagation (docs/explanation/tiers.md)
MILLIMETRE = 1e-3  # m
BICKLEY_ORDER = 2  # Ki_2(alpha R): share of the Rayleigh light from the axis that reaches the wall (trapping_profile.py)


class Photon(NamedTuple):
    """Photon side at the working point: spectrum, emission bounds and the linear laser source."""

    spectrum: trapping.Spectrum
    emissions: dict
    radius: np.ndarray  # m
    beam: np.ndarray  # I(r) / I0 on the nodes
    source: np.ndarray  # excited fraction per atom fed by the unsaturated laser
    rayleigh: float  # p_eff / p, the upper source factor
    gamma: float  # s^-1
    intensity0: float  # W/m^2, on axis
    transit: float  # s^-1
    wavenumber: float  # rad/m


class Solved(NamedTuple):
    """One Holstein solve: bleaching factor, excited fraction, net and gross rates, annulus areas."""

    bleach: float
    excited: np.ndarray  # Holstein n(r), without the direct laser excitation
    net: np.ndarray  # s^-1 per atom
    rate: np.ndarray  # gross R_trap(r), s^-1 per ground-state atom
    area: np.ndarray  # m^2


def photon_side() -> Photon:
    basis = build_basis("Rb87", ("D2",), "hyperfine")
    sup = build_superoperators(basis)
    rates = collision_rates(basis, "D2", tp.TEMPERATURE, tp.WAIST)
    gamma = basis.decay_rate["D2"]
    gself = float(rates.self_broadening)
    p = gself / (gamma + gself)
    spectrum = trapping.absorption_spectrum(basis, sup, "D2", rates)
    alpha = float(np.interp(tp.DETUNING, spectrum.detuning, spectrum.absorption))
    wavenumber = math.tau / basis.wavelength["D2"]
    intensity0 = GAUSSIAN_EXPONENT * tp.POWER / (math.pi * tp.WAIST**2)
    excite0 = alpha * intensity0 / (float(rates.density) * HBAR * wavenumber * SPEED_OF_LIGHT)
    radius = radial_grid(tp.BLEACH_NODES, CELL_RADIUS).r
    beam = np.exp(-GAUSSIAN_EXPONENT * np.square(radius / tp.WAIST))
    reach_wall = float(trapping.bickley(BICKLEY_ORDER, alpha * CELL_RADIUS))
    emissions = {
        "voigt": trapping.voigt_emission(spectrum),
        "doppler": trapping.doppler_emission(spectrum, basis, "D2", rates),
    }
    return Photon(
        spectrum, emissions, radius, beam,
        source=p * excite0 / gamma * beam,
        rayleigh=1 / (1 - (1 - p) * (1 - reach_wall)),
        gamma=gamma,
        intensity0=intensity0,
        transit=float(transit_rate(tp.TEMPERATURE, basis.mass, tp.WAIST)),
        wavenumber=wavenumber,
    )


def response(intensity, rate, *, rates, kw):
    """Tier-1 chi and <n_e> at intensity (W/m^2) under the trapping rate (s^-1)."""
    trapped = rates._replace(trapping=rate)
    chi = susceptibility(intensity, rates=trapped, **kw)
    return chi, excited_population(intensity, rates=trapped, **kw)


def tier1_atom():
    """Jitted response(intensities, rates), over arrays, of tier 1 on the production basis."""
    basis = production_basis()
    sup = build_superoperators(basis)
    rates = collision_rates(basis, "D2", tp.TEMPERATURE, tp.WAIST)
    delta = core_detuning(basis, tp.DETUNING)
    n = default_velocity_points(basis, "D2", rates, delta, doppler_tolerance(basis.wavelength["D2"]))
    mesh = tuple(jnp.asarray(a) for a in doppler_mesh(n))
    kw = dict(basis=basis, sup=sup, line="D2", delta=delta, mesh=mesh)
    return jax.jit(jax.vmap(functools.partial(response, rates=rates, kw=kw)))


def evaluate(atom, intensity, rate):
    """chi (complex) and <n_e> of tier 1 on the nodes, as numpy arrays."""
    chi, excited = atom(jnp.asarray(intensity), jnp.asarray(rate))
    return np.asarray(chi), np.asarray(excited)


def holstein(source, photon, emission) -> Solved:
    """Uniform-bleaching Holstein solve for the source, and the gross rate of the local excited fraction."""
    b, n, absorbed, _ = tp.bleached_axis(photon.spectrum, emission, photon.radius, source, False)
    operator, _ = tp.bleached_solve(photon.spectrum, emission, photon.radius, source, False, b)
    net = photon.gamma * absorbed
    return Solved(b, n, net, net / (1 - (1 + tp.DEGENERACY_RATIO) * n), operator.area)


def close_source(photon, emission, atom, absorption, factor):
    """Fixed point of the laser source with tier 1's local absorption: saturation(r), solve, residual, steps."""
    intensity = np.maximum(photon.intensity0 * photon.beam, INTENSITY_FLOOR)
    saturation = np.ones_like(photon.radius)
    for step in range(1, SOURCE_ITERATIONS + 1):
        solved = holstein(factor * saturation * photon.source, photon, emission)
        update = evaluate(atom, intensity, solved.rate)[0].imag / absorption
        residual = float(np.max(np.abs(update - saturation) * photon.beam))
        if residual < SOURCE_TOLERANCE:
            return saturation, solved, residual, step
        saturation = update
    raise RuntimeError(f"source fixed point not converged: residual {residual:.2e} after {SOURCE_ITERATIONS} steps")


def profile(photon, atom, linear, rate):
    """Columns on the nodes: tier 1 with and without the trapping rate (s^-1), as phase rate and absorption ratio."""
    intensity = np.maximum(photon.intensity0 * photon.beam, INTENSITY_FLOOR)
    bare, _ = evaluate(atom, intensity, np.zeros_like(rate))
    fed, excited = evaluate(atom, intensity, rate)
    to_phase = PHASE_PER_CHI * photon.wavenumber * MILLIMETRE  # rad/mm per unit Re chi
    return {
        "I/I0": photon.beam,
        "R_trap (s^-1)": rate,
        "/transit": rate / photon.transit,
        "rad/mm (R=0)": np.real(bare - linear) * to_phase,
        "rad/mm (R)": np.real(fed - linear) * to_phase,
        "Im/Im_lin (R=0)": np.imag(bare) / np.imag(linear),
        "Im/Im_lin (R)": np.imag(fed) / np.imag(linear),
        "n_e tier 1": excited,
    }


def photon_balance(columns, solved):
    """Net trapped light absorbed by the tier-1 atoms over the photon side's net absorption."""
    atoms = solved.rate * (1 - (1 + tp.DEGENERACY_RATIO) * columns["n_e tier 1"])
    return float(solved.area @ atoms / (solved.area @ solved.net))


def print_table(radius, columns):
    print("r (mm)  " + "  ".join(f"{name:>15}" for name in columns))
    for r in tp.PROFILE_RADII:
        values = "  ".join(f"{float(np.interp(r, radius, column)):15.4e}" for column in columns.values())
        print(f"{r/MILLIMETRE:6.2f}  {values}", flush=True)


def report(name, factor, photon, atom, linear):
    saturation, solved, residual, steps = close_source(photon, photon.emissions[name], atom, linear.imag, factor)
    columns = profile(photon, atom, linear, solved.rate) | {"Holstein n": solved.excited}
    weight = solved.area * photon.beam
    print(f"=== emission {name}, source factor {factor:.4f}: b = {solved.bleach:.4f}, "
          f"R_trap(0) = {solved.rate[0]:.3e} s^-1 = {solved.rate[0]/photon.transit:.0f} transit rates; "
          f"laser absorption / linear {saturation[0]:.4f} on axis, {weight @ saturation / weight.sum():.4f} beam average; "
          f"fixed point residual {residual:.1e} after {steps} steps; photon balance {photon_balance(columns, solved):.4f}")
    print_table(photon.radius, columns)


def main():
    photon = photon_side()
    atom = tier1_atom()
    linear = complex(evaluate(atom, [INTENSITY_FLOOR], [0.0])[0][0])
    print(f"I0 = {photon.intensity0:.4e} W/m^2, transit = {photon.transit:.4e} s^-1, chi(0, 0) = {linear:.6e}; "
          f"(k/2) Re chi(0, 0) = {PHASE_PER_CHI*photon.wavenumber*linear.real*MILLIMETRE:.3f} rad/mm; "
          f"Rayleigh source factor p_eff / p = {photon.rayleigh:.4f}")
    for name in photon.emissions:
        for factor in (1.0, photon.rayleigh):
            report(name, factor, photon, atom, linear)


if __name__ == "__main__":
    main()
