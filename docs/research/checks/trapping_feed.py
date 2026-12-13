"""Feed the bleached R_trap(r) of trapping_profile.py into tier 1 (Rates.trapping), per radius.

One-off calculation record (not part of alkalichi). Question: what does the trapped light do
to chi(r) near the entrance window at the working point (150 C, 5 W, w = 2.23 mm, -2.5 GHz)?

Photon side: Holstein solve in an infinite cylinder, two CFR emission bounds, with three
bleaching models side by side. The first two treat the D2 line as one line with one rate on
both ground F. Uniform: trapping_profile.py's k -> b k with one b, the on-axis one
(bleached_axis). Local: k(r, nu) = b(r) k(nu) (cylinder_operator's scale), with
b_i = 1 - (1 + g_g / g_e) n_i on every node, the Holstein n of the operator built from b; the
vector fixed point is solved by Newton-Krylov in ln b (scipy newton_krylov with restarted
GMRES): the map b -> 1 - 1.5 n(b) has slope ~ -7 on axis, so Picard diverges; Anderson mixing
took 4 times the operator builds of Newton (118 vs 31, Voigt); newton_krylov's default LGMRES,
which carries Krylov vectors across Newton steps, stalled at |b - 1 + 1.5 n| = 0.47 on the
Doppler case, where GMRES converges (51 builds).
Components: the F = 1 and F = 2 lines (6.8 GHz apart) trap as two lines
(trapping.component_spectra: k_F(nu) absorbed only by atoms in F, with its own emission), each
bleached by its own atoms, k_F(r, nu) = b_F(r) k_F(nu), b_F = a_F / p_th,F with a_F the
net uptake of tier 1 (susceptibility.TrappingBalance) at the node, and coupled by the decay
branching C[G, F] (liouvillian.component_transfer, trapping.component_holstein_solve). Tier 1
gets one gross rate per F, R_F = Gamma (M_F e_F) / a_F, so that it absorbs net what the
photon side delivers on each component. Unknowns ln b_F and the laser absorption of each F,
Newton-Krylov as for the local model, with tier 1 in every residual; the first case started
from the local model's rate on both F, each next one from the components solution of the case
before (compare).
The source scale (laser absorption relative to the linear alpha) was a free parameter in
trapping_profile.py (SOURCE_SCALES); here it is closed with tier 1 at every radius, by
fixed-point iteration for the one-line models: s(r) = f p R_L(r) / Gamma x Im chi(I(r),
R_trap(r)) / Im chi(0, 0), and in the Newton unknowns for the components, where component G
gets s_G from Im chi_G, the laser absorption of the atoms in G (liouvillian.component_readouts).
f brackets the Rayleigh light re-absorbed in the cell: 1 (none) to p_eff / p (all of it put
back on the beam profile, at the linear alpha; trapping_profile.py's upper variant).
Atom side: tier 1 on the production basis at (I(r), R_trap,F(r)), against the same atom at
(I(r), 0). For the one-line models the gross rate is R_trap = R_net / (1 - (1 + g_g / g_e) n(r)),
the stimulated emission of the local excited fraction, the same on both F. (R_net / b at every
radius, trapping_profile.py's conversion, is not used off axis: atoms fed with it absorb 3.6
times the photon side's net.)

shortcuts: no z dependence (an (r, z) operator when the numbers are to be more than a
bracket); the components keep the shape k_F(nu) of the thermal populations (separable in r and
nu within each F). The uniform model overstates the escape (its periphery absorbs b k < b(r)
k); the local model gives the size of that bias. At a fixed source that bias lowers R_trap(0);
with the source closed by tier 1, the brighter periphery of the local model also lowers the
laser absorption in the beam wings, so R_trap(0) can move either way (summary table at the end).

Checks printed. (1) Photon balance: the trapped light the tier-1 atoms absorb net,
sum_a A_a R_F <a_F>, over the photon side's net absorption: summed over F for the one-line
models, per F for the components (where it is the closure, 1 to the Newton tolerance).
(2) Components: tier 1's decay into F, sum_a A_a <e_F>, over the Holstein e_F of the photon
side: 1 if the laser source split and the transport carry what tier 1 emits, up to transit.
(3) The residual of the source fixed point (one-line models). (4) The residual of the bleaching:
|b - 1 + 1.5 n| on axis for the uniform model, the largest over the nodes for the local one;
the largest of |ln b_F - ln(a_F / p_th,F)| and the laser-absorption residual for the components.
g is the escape factor 1 - lambda_max(P) of each operator at the solution, one per component.

Usage (repo venv, through the job queue; about 7 minutes on an M3 Max for the one-line models,
95-115 s per case, plus the components; --nodes 32 for a quick run):
    uv run --no-sync python docs/research/checks/trapping_feed.py [--nodes N]
"""

import argparse
import functools
import math
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy import optimize

import trapping_profile as tp
from alkalichi import trapping
from alkalichi.ballistic import radial_grid
from alkalichi.basis import build_basis
from alkalichi.constants import CELL_RADIUS, HBAR, SPEED_OF_LIGHT
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import (
    build_superoperators,
    component_readouts,
    component_transfer,
    delta_m_sector,
    ground_projectors,
    hermitian_maps,
)
from alkalichi.rates import transit_rate
from alkalichi.susceptibility import (
    TrappingBalance,
    chi_prefactor,
    class_state,
    collision_rates,
    core_detuning,
    default_velocity_points,
    rabi_frequency,
    state_balance,
)
from alkalichi.table import doppler_tolerance, production_basis

INTENSITY_FLOOR = 1e-6  # W/m^2; stands for I = 0 (susceptibility needs I > 0), as in trapping_profile.py
SOURCE_ITERATIONS = 20  # cap of the fixed point; it contracts by about 0.3 per step (slope of Im chi with the source)
SOURCE_TOLERANCE = 1e-3  # largest change of I(r) / I0 x Im chi / Im chi(0, 0) between steps; the bisection in ln b resolves 1e-4
GAUSSIAN_EXPONENT = 2.0  # I(r) = I0 exp(-2 r^2 / w^2) with I0 = 2 P / (pi w^2): w is the 1/e^2 intensity radius
PHASE_PER_CHI = 0.5  # d phi / dz = (k / 2) Re chi, paraxial propagation (docs/explanation/tiers.md)
MILLIMETRE = 1e-3  # m
BICKLEY_ORDER = 2  # Ki_2(alpha R): share of the Rayleigh light from the axis that reaches the wall (trapping_profile.py)
BETA = 1 + tp.DEGENERACY_RATIO  # 1 + g_g / g_e: net absorption is b = 1 - BETA n_e of the unbleached k
BLEACH_TOLERANCE = 1e-6  # max over nodes of |b - 1 + BETA n| of the local fixed point; Newton went 6e-5 -> 2e-9 in one step (128 nodes, Voigt)
BLEACH_ITERATIONS = 20  # cap of Newton steps; the Voigt test above took 3 (31 operator builds), Doppler x 1.2958 51 builds
KRYLOV_STEP = 1e-6  # relative finite-difference step in ln b of the Jacobian-vector products (newton_krylov rdiff)
KRYLOV_METHOD = "gmres"  # inner solver of newton_krylov; its default lgmres stalled on the Doppler case (module docstring)
KRYLOV_VECTORS = 40  # GMRES Krylov vectors per Newton step (newton_krylov inner_maxiter); 128 gave the same 51 builds, Doppler x 1.2958
COMPONENT_TOLERANCE = 1e-6  # max over nodes and F of |ln b_F - ln(a_F / p_th,F)| and of the laser-absorption residual (dimensionless)
SUMMARY_RADII = (0.0, 2e-3, 6e-3)  # m; radii of the side-by-side summary
FAR_RADIUS = 6e-3  # m; radius of the "R at 6 mm" row
LINE = "D2"


class Photon(NamedTuple):
    """Photon side at the working point: spectra, emission bounds and the linear laser source."""

    spectrum: trapping.Spectrum
    emissions: dict  # name -> one-line emission weights
    components: tuple  # Spectrum of the F = 1 and F = 2 lines (component_spectra)
    component_emissions: dict  # name -> (emission of F = 1, emission of F = 2)
    transfer: np.ndarray  # C[G, F], decay branching (component_transfer)
    thermal: np.ndarray  # p_th,F, (2,)
    radius: np.ndarray  # m
    beam: np.ndarray  # I(r) / I0 on the nodes
    source: np.ndarray  # excited fraction per atom fed by the unsaturated laser
    rayleigh: float  # p_eff / p, the upper source factor
    gamma: float  # s^-1
    intensity0: float  # W/m^2, on axis
    transit: float  # s^-1
    wavenumber: float  # rad/m
    linear: complex = math.nan  # chi(0, 0) of tier 1, set by main once tier 1 is built


class Tier1(NamedTuple):
    """Tier 1 on the nodes: chi, chi of each F (laser absorption of the atoms in F), and the TrappingBalance, (n, 2)."""

    chi: np.ndarray
    components: np.ndarray
    balance: TrappingBalance


class Solved(NamedTuple):
    """One one-line Holstein solve: bleaching profile, excited fraction, net and gross rates, annulus areas."""

    bleach: np.ndarray  # b(r) of the transport; uniform for the on-axis model
    excited: np.ndarray  # Holstein n(r), without the direct laser excitation
    net: np.ndarray  # s^-1 per atom
    rate: np.ndarray  # gross R_trap(r), s^-1 per ground-state atom
    area: np.ndarray  # m^2
    residual: float  # |b - 1 + BETA n|: on axis (uniform), largest over the nodes (local)
    escape: float  # g = 1 - lambda_max(P) of the operator


class Closed(NamedTuple):
    """Source fixed point: laser absorption over linear per node, the Holstein solve, residual and steps."""

    saturation: np.ndarray
    solved: Solved
    residual: float
    steps: int


class Components(NamedTuple):
    """Components solution, per F (2, n): bleaching, laser absorption over linear, Holstein e_F, net and gross rates."""

    bleach: np.ndarray
    saturation: np.ndarray  # Im chi_F / Im chi(0, 0)
    excited: np.ndarray  # e_F of the photon side
    net: np.ndarray  # Gamma M_F e_F, s^-1 per atom
    rate: np.ndarray  # R_F, s^-1 per unit net uptake
    area: np.ndarray  # m^2
    escape: np.ndarray  # g_F, (2,)
    tier: Tier1
    residual: float
    evaluations: int
    unknowns: np.ndarray  # (ln b_F, laser absorption of F over linear), (2, 2, n); the next case starts here


def photon_side(nodes) -> Photon:
    basis = build_basis("Rb87", (LINE,), "hyperfine")
    sup = build_superoperators(basis)
    rates = collision_rates(basis, LINE, tp.TEMPERATURE, tp.WAIST)
    gamma = basis.decay_rate[LINE]
    gself = float(rates.self_broadening)
    p = gself / (gamma + gself)
    spectrum = trapping.absorption_spectrum(basis, sup, LINE, rates)
    components = trapping.component_spectra(basis, sup, LINE, rates)
    alpha = float(np.interp(tp.DETUNING, spectrum.detuning, spectrum.absorption))
    wavenumber = math.tau / basis.wavelength[LINE]
    intensity0 = GAUSSIAN_EXPONENT * tp.POWER / (math.pi * tp.WAIST**2)
    excite0 = alpha * intensity0 / (float(rates.density) * HBAR * wavenumber * SPEED_OF_LIGHT)
    radius = radial_grid(nodes, CELL_RADIUS).r
    beam = np.exp(-GAUSSIAN_EXPONENT * np.square(radius / tp.WAIST))
    reach_wall = float(trapping.bickley(BICKLEY_ORDER, alpha * CELL_RADIUS))
    emissions = {
        "voigt": trapping.voigt_emission(spectrum),
        "doppler": trapping.doppler_emission(spectrum, basis, LINE, rates),
    }
    component_emissions = {
        "voigt": tuple(trapping.voigt_emission(c) for c in components),
        "doppler": tuple(trapping.doppler_emission(c, basis, LINE, rates, f) for f, c in enumerate(components)),
    }
    return Photon(
        spectrum, emissions, components, component_emissions,
        transfer=component_transfer(basis, LINE),
        thermal=ground_projectors(basis).diagonal(axis1=1, axis2=2) @ np.asarray(basis.rho_thermal),
        radius=radius,
        beam=beam,
        source=p * excite0 / gamma * beam,
        rayleigh=1 / (1 - (1 - p) * (1 - reach_wall)),
        gamma=gamma,
        intensity0=intensity0,
        transit=float(transit_rate(tp.TEMPERATURE, basis.mass, tp.WAIST)),
        wavenumber=wavenumber,
    )


def velocity_response(rabi, velocity, *, rows, rates, basis, sup, delta):
    """One velocity class: readout of each F, and its TrappingBalance."""
    x = class_state(rabi, sup=sup, line=LINE, detuning=delta - rates.doppler_width * velocity, rates=rates)
    return rows @ x, state_balance(x, basis=basis, sup=sup, line=LINE)


def response(intensity, rate, *, rows, rates, basis, sup, delta, mesh):
    """Tier-1 chi of each F (summing to chi) and the Doppler-averaged TrappingBalance at intensity (W/m^2), rates R_F (s^-1, (2,))."""
    x, w = mesh
    rabi = rabi_frequency(intensity, basis.reduced_dipole[LINE])
    per_class = functools.partial(velocity_response, rabi, rows=rows, rates=rates._replace(trapping=rate),
                                  basis=basis, sup=sup, delta=delta)
    coherences, balance = jax.vmap(per_class)(x)
    chi = chi_prefactor(rates.density, basis.reduced_dipole[LINE]) * (w @ coherences) / rabi
    return chi, TrappingBalance(*(w @ field for field in balance))


def restricted_rows(basis, sup):
    """component_readouts in the coordinates of sup (the delta-m = 0 sector of the production basis)."""
    rows = component_readouts(basis, LINE, hermitian_maps(basis.energy.size)[0])
    readout = np.asarray(sup.readout[LINE])
    kept = rows if rows.shape[1] == readout.size else rows[:, delta_m_sector(basis)]
    if not np.allclose(kept.sum(axis=0), readout, rtol=0, atol=trapping.READOUT_ATOL):
        raise ValueError("component readouts do not sum to the readout of the production superoperators")
    else:
        return jnp.asarray(kept)


def tier1_atom():
    """Jitted response(intensities, rates (n, 2)), over the nodes, of tier 1 on the production basis."""
    basis = production_basis()
    sup = build_superoperators(basis)
    rates = collision_rates(basis, LINE, tp.TEMPERATURE, tp.WAIST)
    delta = core_detuning(basis, tp.DETUNING)
    n = default_velocity_points(basis, LINE, rates, delta, doppler_tolerance(basis.wavelength[LINE]))
    mesh = tuple(jnp.asarray(a) for a in doppler_mesh(n))
    kw = dict(rows=restricted_rows(basis, sup), rates=rates, basis=basis, sup=sup, delta=delta, mesh=mesh)
    return jax.jit(jax.vmap(functools.partial(response, **kw)))


def evaluate(atom, intensity, rate) -> Tier1:
    """Tier 1 on the nodes; rate is R(r), (n,), on both F, or R_F(r), (2, n)."""
    intensity = np.asarray(intensity, dtype=float)
    per_f = np.broadcast_to(np.asarray(rate, dtype=float), (2, intensity.size)).T
    components, balance = atom(jnp.asarray(intensity), jnp.asarray(per_f))
    components = np.asarray(components)
    return Tier1(components.sum(axis=1), components, TrappingBalance(*(np.asarray(f) for f in balance)))


def holstein_uniform(source, photon, emission, guess) -> Solved:
    """Uniform-bleaching Holstein solve for the source, and the gross rate of the local excited fraction.

    guess is not used (the bisection brackets b itself); it keeps close_source's solver signature.
    """
    b, n, absorbed, _ = tp.bleached_axis(photon.spectrum, emission, photon.radius, source, False)
    operator, _ = tp.bleached_solve(photon.spectrum, emission, photon.radius, source, False, b)
    net = photon.gamma * absorbed
    return Solved(np.full_like(n, b), n, net, net / (1 - BETA * n), operator.area, abs(b - 1 + BETA * n[0]),
                  trapping.escape_factor(operator))


def local_solve(bleach, photon, emission, source):
    """Operator with absorption b(r) k(nu) and its Holstein excited fraction."""
    operator = trapping.cylinder_operator(photon.radius, CELL_RADIUS, photon.spectrum.absorption, emission, bleach)
    return operator, trapping.holstein_solve(operator, source)


def bleach_residual(log_bleach, photon, emission, source):
    """b - 1 + BETA n(b) per node, b = exp(log_bleach): zero at the local fixed point."""
    bleach = np.exp(log_bleach)
    return bleach - 1 + BETA * local_solve(bleach, photon, emission, source)[1]


def holstein_local(source, photon, emission, guess) -> Solved:
    """Local-bleaching Holstein solve, b(r) = 1 - BETA n(r), by Newton-Krylov in ln b from the guess b(r)."""
    residual = functools.partial(bleach_residual, photon=photon, emission=emission, source=source)
    log_bleach = optimize.newton_krylov(residual, np.log(guess), f_tol=BLEACH_TOLERANCE, rdiff=KRYLOV_STEP,
                                        method=KRYLOV_METHOD, inner_maxiter=KRYLOV_VECTORS, maxiter=BLEACH_ITERATIONS)
    bleach = np.exp(log_bleach)
    operator, n = local_solve(bleach, photon, emission, source)
    net = photon.gamma * trapping.reabsorbed(operator, n)
    return Solved(bleach, n, net, net / (1 - BETA * n), operator.area, float(np.max(np.abs(bleach - 1 + BETA * n))),
                  trapping.escape_factor(operator))


def intensities(photon):
    """I(r) on the nodes, floored at INTENSITY_FLOOR."""
    return np.maximum(photon.intensity0 * photon.beam, INTENSITY_FLOOR)


def close_source(photon, emission, atom, absorption, factor, solve, saturation, guess) -> Closed:
    """Fixed point of the laser source with tier 1's local absorption, from saturation(r) and the bleaching guess b(r)."""
    for step in range(1, SOURCE_ITERATIONS + 1):
        solved = solve(factor * saturation * photon.source, photon, emission, guess)
        update = evaluate(atom, intensities(photon), solved.rate).chi.imag / absorption
        residual = float(np.max(np.abs(update - saturation) * photon.beam))
        if residual < SOURCE_TOLERANCE:
            return Closed(saturation, solved, residual, step)
        saturation, guess = update, solved.bleach
    raise RuntimeError(f"source fixed point not converged: residual {residual:.2e} after {SOURCE_ITERATIONS} steps")


def component_state(unknowns, photon, emissions, atom, absorption, factor):
    """Photon side and tier 1 at the unknowns (ln b_F, laser absorption of F over linear), each (2, n)."""
    log_bleach, saturation = unknowns.reshape(2, 2, -1)
    bleach = np.exp(log_bleach)
    operators = [trapping.cylinder_operator(photon.radius, CELL_RADIUS, c.absorption, e, b)
                 for c, e, b in zip(photon.components, emissions, bleach, strict=True)]
    excited = trapping.component_holstein_solve(operators, factor * saturation * photon.source, photon.transfer)
    net = photon.gamma * np.array([trapping.reabsorbed(op, e) for op, e in zip(operators, excited, strict=True)])
    rate = net / (photon.thermal[:, None] * bleach)
    tier = evaluate(atom, intensities(photon), rate)
    uptake = np.maximum(tier.balance.uptake.T / photon.thermal[:, None], tp.BLEACH_FLOOR)
    # in ln b: the residual b_F - a_F / p_th,F stalled Newton-Krylov (line-search steps 7e-5, 16 nodes)
    residual = np.stack([log_bleach - np.log(uptake),
                         saturation - tier.components.imag.T / absorption])
    return operators, excited, net, rate, tier, residual


def component_residual(unknowns, photon, emissions, atom, absorption, factor, count):
    """Residual of component_state, flattened; count[0] counts the evaluations."""
    count[0] += 1
    return component_state(unknowns, photon, emissions, atom, absorption, factor)[-1].ravel()


def local_guess(photon, atom, absorption, start):
    """Unknowns of tier 1 at the gross rate of the local model on both F, (2, 2, n)."""
    tier = evaluate(atom, intensities(photon), start.solved.rate)
    return np.stack([np.log(np.maximum(tier.balance.uptake.T / photon.thermal[:, None], tp.BLEACH_FLOOR)),
                     tier.components.imag.T / absorption])


def solve_components(name, factor, photon, atom, absorption, guess) -> Components:
    """Newton-Krylov in (ln b_F, laser absorption of F) from guess, (2, 2, n)."""
    emissions, count = photon.component_emissions[name], [0]
    residual = functools.partial(component_residual, photon=photon, emissions=emissions, atom=atom,
                                 absorption=absorption, factor=factor, count=count)
    unknowns = optimize.newton_krylov(residual, guess.ravel(), f_tol=COMPONENT_TOLERANCE, rdiff=KRYLOV_STEP,
                                      method=KRYLOV_METHOD, inner_maxiter=KRYLOV_VECTORS, maxiter=BLEACH_ITERATIONS)
    operators, excited, net, rate, tier, left = component_state(unknowns, photon, emissions, atom, absorption, factor)
    log_bleach, saturation = unknowns.reshape(2, 2, -1)
    return Components(np.exp(log_bleach), saturation, excited, net, rate, operators[0].area,
                      np.array([trapping.escape_factor(op) for op in operators]), tier,
                      float(np.max(np.abs(left))), count[0], unknowns.reshape(2, 2, -1))


def profile(photon, bare, fed, rate):
    """Columns on the nodes: tier 1 with and without the trapping rate, as phase rate and absorption ratio."""
    linear = photon.linear
    to_phase = PHASE_PER_CHI * photon.wavenumber * MILLIMETRE  # rad/mm per unit Re chi
    return {
        "I/I0": photon.beam,
        "R_trap (s^-1)": rate,
        "/transit": rate / photon.transit,
        "rad/mm (R=0)": np.real(bare.chi - linear) * to_phase,
        "rad/mm (R)": np.real(fed.chi - linear) * to_phase,
        "Im/Im_lin (R=0)": np.imag(bare.chi) / np.imag(linear),
        "Im/Im_lin (R)": np.imag(fed.chi) / np.imag(linear),
        "n_e tier 1": fed.balance.decay.sum(axis=1),
    }


def print_table(radius, columns):
    print("r (mm)  " + "  ".join(f"{name:>15}" for name in columns))
    for r in tp.PROFILE_RADII:
        values = "  ".join(f"{float(np.interp(r, radius, column)):15.4e}" for column in columns.values())
        print(f"{r/MILLIMETRE:6.2f}  {values}", flush=True)


def at(radius, photon, column):
    """column interpolated at radius (m)."""
    return float(np.interp(radius, photon.radius, column))


def pair(values, fmt):
    """Per-F values as 'F=1 / F=2'."""
    return " / ".join(format(v, fmt) for v in values)


def summary(photon, columns, bleach, rate, saturation, escape, balance, residual):
    """Summary entries of one case: per-F quantities as 'F=1 / F=2' strings, one-line ones as numbers."""
    phase = [at(r, photon, columns["rad/mm (R)"]) for r in SUMMARY_RADII]
    return {
        **{f"b({r/MILLIMETRE:g}mm)": pair([at(r, photon, b) for b in bleach], ".4f") for r in SUMMARY_RADII},
        "R(0) s^-1": pair([b[0] for b in rate], ".3e"),
        "R(0)/transit": pair([b[0] / photon.transit for b in rate], ".0f"),
        "R(6mm)/transit": pair([at(FAR_RADIUS, photon, b) / photon.transit for b in rate], ".0f"),
        "laser abs/lin (0)": f"{saturation:.4f}",
        **{f"rad/mm({r/MILLIMETRE:g}mm)": f"{v:+.3f}" for r, v in zip(SUMMARY_RADII, phase)},
        "axis - 2mm": f"{phase[0] - phase[1]:+.3f}",
        "g": pair(escape, ".3e"),
        "balance": pair(balance, ".4f"),
        "residual": residual,
    }


def report_line(name, factor, model, closed, photon, atom, bare):
    """Print one closed one-line case with its profile table; return its summary entries."""
    solved = closed.solved
    fed = evaluate(atom, intensities(photon), solved.rate)
    columns = profile(photon, bare, fed, solved.rate) | {"Holstein n": solved.excited, "b": solved.bleach}
    weight = solved.area * photon.beam
    balance = float(solved.area @ (solved.rate * fed.balance.uptake.sum(axis=1)) / (solved.area @ solved.net))
    print(f"=== {model} b, emission {name}, source factor {factor:.4f}: b(0) = {solved.bleach[0]:.4f}, "
          f"R_trap(0) = {solved.rate[0]:.3e} s^-1 = {solved.rate[0]/photon.transit:.0f} transit rates; g = {solved.escape:.3e}; "
          f"laser absorption / linear {closed.saturation[0]:.4f} on axis, {weight @ closed.saturation / weight.sum():.4f} beam average; "
          f"fixed point residual {closed.residual:.1e} after {closed.steps} steps; photon balance {balance:.4f}; "
          f"b residual {solved.residual:.1e}")
    print_table(photon.radius, columns)
    return summary(photon, columns, [solved.bleach], [solved.rate], closed.saturation[0], [solved.escape], [balance],
                   f"{closed.residual:.0e}/{closed.steps}, b {solved.residual:.0e}")


def report_components(name, factor, solved, photon, bare):
    """Print one components case with its profile table; return its summary entries."""
    tier = solved.tier
    balance = (solved.area @ (solved.rate.T * tier.balance.uptake)) / (solved.area @ solved.net.T)
    emission = (solved.area @ tier.balance.decay) / (solved.area @ solved.excited.T)
    saturation = solved.saturation.sum(axis=0)
    columns = profile(photon, bare, tier, solved.rate.sum(axis=0)) | {
        "R_1": solved.rate[0], "R_2": solved.rate[1], "b_1": solved.bleach[0], "b_2": solved.bleach[1],
        "e_1 Holstein": solved.excited[0], "e_2 Holstein": solved.excited[1],
        "e_1 tier 1": tier.balance.decay[:, 0], "e_2 tier 1": tier.balance.decay[:, 1],
        "Im_1/Im_lin": solved.saturation[0], "Im_2/Im_lin": solved.saturation[1]}
    print(f"=== components, emission {name}, source factor {factor:.4f}: b_F(0) = {solved.bleach[0, 0]:.4f} / "
          f"{solved.bleach[1, 0]:.4f}, R_F(0) = {solved.rate[0, 0]:.3e} / {solved.rate[1, 0]:.3e} s^-1; "
          f"g_F = {solved.escape[0]:.3e} / {solved.escape[1]:.3e}; laser absorption / linear {saturation[0]:.4f} on axis; "
          f"photon balance per F {balance[0]:.4f} / {balance[1]:.4f}; tier-1 over Holstein e_F {emission[0]:.4f} / "
          f"{emission[1]:.4f}; residual {solved.residual:.1e} after {solved.evaluations} evaluations "
          f"(R_trap column: R_1 + R_2)")
    print_table(photon.radius, columns)
    return summary(photon, columns, solved.bleach, solved.rate, saturation[0], solved.escape, balance,
                   f"{solved.residual:.0e}/{solved.evaluations}")


def compare(name, factor, photon, atom, bare, progress, previous):
    """Uniform, local, then components for one emission and source factor; each starts from the previous one.

    The components start from previous, the components unknowns of the case before, if any, else
    from local_guess: from the local model's rate on both F, R_1 starts 10 times too high
    (2.2e7 vs 3.0e8 s^-1 on axis, Voigt x 1) and Newton-Krylov crept on the Doppler case
    (max residual 4.1e-2 -> 3.5e-2 over 8 steps, 32 nodes; a dense finite-difference Jacobian,
    cond 1.1e3, crept the same).
    """
    absorption = photon.linear.imag
    emission, ones = photon.emissions[name], np.ones_like(photon.radius)
    uniform = close_source(photon, emission, atom, absorption, factor, holstein_uniform, ones, ones)
    progress("uniform")
    guess = np.maximum(1 - BETA * uniform.solved.excited, tp.BLEACH_FLOOR)
    local = close_source(photon, emission, atom, absorption, factor, holstein_local, uniform.saturation, guess)
    progress("local")
    guess = local_guess(photon, atom, absorption, local) if previous is None else previous
    components = solve_components(name, factor, photon, atom, absorption, guess)
    progress("components")
    return components.unknowns, {(name, factor, "uniform"): report_line(name, factor, "uniform", uniform, photon, atom, bare),
            (name, factor, "local"): report_line(name, factor, "local", local, photon, atom, bare),
            (name, factor, "components"): report_components(name, factor, components, photon, bare)}


def print_summary(name, cases, bare_columns, photon):
    """Quantities down, cases across, for one emission; per-F entries as F=1 / F=2."""
    none = summary(photon, bare_columns | {"rad/mm (R)": bare_columns["rad/mm (R=0)"]}, [np.ones_like(photon.radius)],
                   [np.zeros_like(photon.radius)], bare_columns["Im/Im_lin (R=0)"][0], [math.nan], [math.nan], "")
    keys = [key for key in cases if key[0] == name]
    print(f"\n=== summary, emission {name} (rad/mm: (k/2) Re(chi - chi(0, 0)); per-F entries F=1 / F=2; "
          f"residual: source/steps and b for one-line models, max residual/evaluations for components)")
    print(f"{'':>18}  {'no trapping':>23}  " + "  ".join(f"{f'{m} x{f:.4f}':>23}" for _, f, m in keys))
    for quantity in none:
        print(f"{quantity:>18}  {str(none[quantity]):>23}  " + "  ".join(f"{str(cases[k][quantity]):>23}" for k in keys))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nodes", type=int, default=tp.BLEACH_NODES, help="radial nodes of the photon side")
    nodes = parser.parse_args().nodes
    start = time.perf_counter()
    atom = tier1_atom()
    linear = complex(evaluate(atom, [INTENSITY_FLOOR], [0.0]).chi[0])
    photon = photon_side(nodes)._replace(linear=linear)
    bare = evaluate(atom, intensities(photon), np.zeros_like(photon.radius))
    bare_columns = profile(photon, bare, bare, np.zeros_like(photon.radius))
    print(f"{nodes} radial nodes; I0 = {photon.intensity0:.4e} W/m^2, transit = {photon.transit:.4e} s^-1, "
          f"chi(0, 0) = {linear:.6e}; (k/2) Re chi(0, 0) = {PHASE_PER_CHI*photon.wavenumber*linear.real*MILLIMETRE:.3f} "
          f"rad/mm; Rayleigh source factor p_eff / p = {photon.rayleigh:.4f}; transfer C[G, F] = "
          f"{np.array2string(photon.transfer, precision=4)}; p_th,F = {np.array2string(photon.thermal, precision=5)}",
          flush=True)
    steps = [(name, factor) for name in photon.emissions for factor in (1.0, photon.rayleigh)]
    cases, previous = {}, None
    for done, (name, factor) in enumerate(steps):
        progress = functools.partial(log_progress, start=start, case=f"{name} x{factor:.4f}",
                                     done=done, total=len(steps))
        previous, case = compare(name, factor, photon, atom, bare, progress, previous)
        cases |= case
    for name in photon.emissions:
        print_summary(name, cases, bare_columns, photon)


def log_progress(model, *, start, case, done, total):
    """Progress line: case, model, cases done / total, elapsed and a linear ETA."""
    elapsed = time.perf_counter() - start
    finished = done + {"uniform": 1 / 3, "local": 2 / 3, "components": 1}[model]
    print(f"[progress] {case} {model}: {finished:.2f}/{total} cases, {elapsed:.0f} s elapsed, "
          f"ETA {elapsed * (total - finished) / finished:.0f} s", flush=True)


if __name__ == "__main__":
    main()
