"""Revised elastic (Poisson atom) chi noise from alkalichi's atomic physics, no fitted N_b.

One-off record (noise_2026-12-13, follow-up of vapour_elastic_noise.py and
vapour_elastic_data.py). Those checks predict, for 85Rb D2 at 423 K, -1.5 GHz from
F = 3 -> F' = 4, 0.1 W in a 4 mm waist, L = 1 cm, T = 0.2 and 100 ns pulses, a Poisson
elastic term n_el = kappa k0^2 |chi|^2 Phi0 L T / (4 N) = 8.46 photons a mode on the axis,
3.6 times what the measured S(k) of Steinhauer et al. allow
(https://arxiv.org/pdf/2102.08279, Fig. 2, supp. p. 10-12). Here each atomic correction
is a factor on that term, from the per-sublevel dipoles of alkalichi's Zeeman basis
(Steck, "Rubidium 85 D Line Data" rev. 2.3.4, eqs. 35-36, https://steck.us/alkalidata/rubidium85numbers.pdf#page=19):

1. Which scattered light beats with the beam. The camera integrates E0* E_s over the
   pulse, so only z-polarised (pi, the beam's), frequency-unshifted light counts: the
   state-preserving amplitude <F m| alpha_zz |F m> (quantisation along the polarisation).
   Hyperfine Raman (+-3.04 GHz) averages out; Delta m = +-1 Raman leaves in the orthogonal
   polarisation. The factor is kappa with the per-sublevel alpha_zz over kappa with one
   scalar per F (what vapour_elastic_noise.polarisability_spread uses).
2. Collisional redistribution (Carlsten, Szoke & Raymer, PRA 15, 1029 (1977),
   https://doi.org/10.1103/PhysRevA.15.1029): in the impact limit a weakly driven atom
   emits the share Gamma / (2 gamma_perp) coherently (the mean dipole, at omega_L) and the
   rest at its own resonance. The noise term is the mean dipole's, |a(gamma_perp)|^2,
   which the page's collision-broadened chi already holds: no factor. The redistributed
   light that lands in the pulse's band is term A (trajectory.emission_readout, D7:
   <= 1.1 % of S - 1).
3. Pumping during the pulse: trajectory.advance over the page's 100 ns pulse on the
   axis; the factor is <|a|^2> of the pumped ground populations, intensity-weighted over
   the pulse, over the thermal one.
The factors scale the beating term only, and the fitted a is a_old / product. The
Raman and cross-polarised light (a third of the scattering) adds positive S - 1, not
bounded here. The fluence calibration (measured ROI counts against the model's exit
fluence) is a separate row, not an atomic factor.
4. Other mechanisms: hyperfine-changing spin exchange during the pulse (telegraph
   average), the Lorentz-Lorenz local field, and an 87Rb admixture at fixed T (an enriched
   cell is 98 % 85Rb): 87Rb's in-core pole absorbs, so N falls for the same alpha L. It is a
   bracket (87Rb weak field / saturated at I0), outside the product: it moves Re chi as much
   as n_el, and the pure-85Rb model already gives T = 0.196 at the stated 150 C.

Run: uv run python docs/research/checks/vapour_elastic_revised.py [path/to/S_k/data_m]
"""

import sys
from pathlib import Path

import numpy as np
from scipy.constants import c
from scipy.optimize import brentq

import vapour_elastic_data as data
import vapour_elastic_noise as elastic
from alkalichi.basis import build_basis
from alkalichi.constants import DETUNING_REFERENCES, RB85, transition_frequency
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import (
    chi_prefactor,
    collision_rates,
    core_detuning,
    linear_susceptibility,
    rabi_frequency,
)
from alkalichi.trajectory import advance, readout, thermal_states

LINE = "D2"
REFERENCE = "Rb85_co"  # the page's detuning origin (NLSE examples/cosmological_particle_creation_vapour.py:131)
DETUNING = -1.5e9  # Hz from 85Rb F = 3 -> F' = 4, the page's DETUNING
N_VELOCITY = 161  # Doppler classes, the page's N_VELOCITY: 85Rb's poles sit >= 4 ku away (alias e^-16)
N_DENSE = 4001  # Doppler classes for 87Rb's in-core pole: 2 pi y / h = 46 at y = gamma_perp / ku = 0.022 (doppler.quadrature_error)
N_SATURATED = (161, 321)  # Doppler classes of the saturated 87Rb run (power-broadened, y ~ 0.2) and its convergence twin
MESH_RTOL = 1e-6  # relative, 85Rb kappa at N_VELOCITY against N_DENSE
SATURATED_RTOL = 0.02  # relative, the saturated 87Rb chi and <|chi|^2> at N_SATURATED[0] against [1]
RISE = 10e-9  # s, the page's linear rise
RAMP_STEPS = 40  # constant-field steps over the rise, the page's RAMP_STEPS
FLAT_STEP = 5e-9  # s, constant-field steps after the rise (5 ns: 20 steps at 0.1 W)
WEAK = 1e-2  # W/m^2, the page's WEAK: the linear limit of the trajectory
FAR = 2 * np.pi * 1e13  # rad/s, 10 THz: far beyond every hyperfine splitting, within the fine structure
# m-averaged sum_m' |<F m|d_z|F' m'>|^2 = S_FF' / 3: alkalichi's <F||er||F'> (basis.reduced_f_ratio) gives
# sum_{q, m'} = S_FF' in units of basis.reduced_dipole; isotropy splits it equally over q (Steck eq. 40).
Z_SHARE = 1 / 3
PI_SHARE = {"D1": 1 / 3, "D2": 2 / 3}
# Beating share of all radiative scattering, far detuned: the J = 1/2 pi-pi branching
# |<1/2 1/2|d_z P_J' d_z|1/2 1/2>|^2 / <1/2 1/2|d_z P_J' d^2 P_J' d_z|1/2 1/2> = PI_SHARE (Steck eq. 39).
FAR_RTOL = 1e-6  # relative, the far-detuned limit at 10 THz: corrections HFS / FAR ~ 3e-4 squared
TENSOR_RTOL = 1e-12  # relative, the scalar limit (excited hyperfine structure collapsed)
CHI_RTOL = 1e-10  # relative, sum_g p_g a_g against alkalichi.linear_susceptibility
WEAK_RTOL = 1e-6  # relative, kappa of the weak-field trajectory against the thermal one
OBE_RTOL = 1e-9  # relative, the two-level steady state against its closed form
TWO_LEVEL_SATURATION = 1e-3  # s = Omega^2 gamma_perp / (Gamma (Delta^2 + gamma_perp^2)) of the two-level check (1 + w ~ s: no cancellation)
IMPURITY = (0.005, 0.02, 0.05, 0.07, 0.10)  # 87Rb fraction: 0.5 % (arXiv 1208.1879), 2 % (Thorlabs' 98 % 85Rb cells), up to 10 %
ADMIXTURE_RTOL = 1e-5  # relative, the brentq'd Im chi (85Rb + 87Rb) against the pure cell's alpha L
FRACTION_XTOL = 1e-5  # absolute, the 87Rb fraction at which n_el reaches the fitted a
M_PATTERN_RTOL = 1e-12  # relative, alpha_zz(m) against alpha_0 + alpha_2 (3 m^2 - F(F+1)) / (F (2F - 1))
D7_TERM_A = 0.011  # term A over S - 1 at most, NOTES.md "D7" (logs/d7.log)
OLD_KAPPA = elastic.polarisability_spread()  # vapour_elastic_noise.py's kappa (1.270: older Steck shifts, real a)


def vapour(isotope, *, scale=1.0, fraction=1.0, n_velocity=N_VELOCITY):
    """Return the page's vapour of isotope: basis, superoperators, rates, core detuning, Doppler mesh.

    scale multiplies the total Rb density N(423 K) (and Gamma_self, which all Rb atoms cause);
    fraction is the isotope's share of it.
    """
    basis = build_basis(isotope, (LINE,), "zeeman")
    laser = transition_frequency(RB85, LINE, 3, 4) - DETUNING_REFERENCES[REFERENCE].frequency + DETUNING
    rates = collision_rates(basis, LINE, elastic.TEMPERATURE, elastic.WAIST)._replace(transit=0.0)
    rates = rates._replace(
        density=float(rates.density) * scale * fraction,
        self_broadening=float(rates.self_broadening) * scale,
    )
    nodes, weights = doppler_mesh(n_velocity)
    return {
        "basis": basis,
        "sup": build_superoperators(basis),
        "rates": rates,
        "delta": float(core_detuning(basis, laser, REFERENCE)),
        "mesh": (nodes, weights / weights.sum()),
    }


def gamma_perp(model):
    """Return the optical coherence decay (Gamma + Gamma_self) / 2, rad/s."""
    gamma = float(model["basis"].decay_rate[LINE])
    return (gamma + float(model["rates"].self_broadening)) / 2


def denominators(model, *, delta=None, width=None, doppler=True, collapse=False):
    """Return delta - k v - (E_e - E_g) + i gamma_perp, shape (velocity, ground, excited), rad/s.

    collapse puts every excited level at the excited centroid (the scalar limit).
    """
    basis = model["basis"]
    delta = model["delta"] if delta is None else delta
    width = gamma_perp(model) if width is None else width
    shift = -float(model["rates"].doppler_width) * model["mesh"][0] * doppler
    excited = 0.0 * basis.energy[basis.excited[LINE]] if collapse else basis.energy[basis.excited[LINE]]
    ground = basis.energy[basis.ground]
    return delta + shift[:, None, None] - (excited[None, None, :] - ground[None, :, None]) + 1j * width


def amplitudes(basis, den):
    """Return the pi-in scattering amplitudes A[out][v, g', g] = sum_e <g'|d_out|e><e|d_z|g> / den, d in <J||er||J'>."""
    g, e = basis.ground, basis.excited[LINE]
    into = basis.pi_dipole[LINE][np.ix_(e, g)]
    out = {"z": basis.pi_dipole[LINE], **basis.transverse_dipole[LINE]}
    return {axis: np.einsum("pe,eg,vge->vpg", d[np.ix_(g, e)], into, 1 / den) for axis, d in out.items()}


def beating(basis, den):
    """Return a[v, g] = <g|alpha_zz|g>, the amplitude that beats with the pi beam (d_z keeps m)."""
    g, e = basis.ground, basis.excited[LINE]
    return np.sum(np.abs(basis.pi_dipole[LINE][np.ix_(g, e)]) ** 2 / den, axis=2)


def per_f(basis, a):
    """Return a with each ground F replaced by its m-average: one scalar polarisability per F."""
    f = np.array([basis.labels[i].f for i in basis.ground])
    out = a.copy()
    for level in np.unique(f):
        out[:, f == level] = a[:, f == level].mean(axis=1, keepdims=True)
    return out


def moments(a, populations, weights):
    """Return <a> and <|a|^2> over the Doppler weights and the ground populations (velocity, ground)."""
    return np.sum(weights[:, None] * populations * a), np.sum(weights[:, None] * populations * np.abs(a) ** 2)


def spread(a, populations, weights):
    """Return kappa = <|a|^2> / |<a>|^2."""
    first, second = moments(a, populations, weights)
    return second / abs(first) ** 2


def thermal(model):
    """Return the thermal ground populations broadcast over the velocity classes."""
    basis = model["basis"]
    return np.broadcast_to(basis.rho_thermal[basis.ground], (model["mesh"][0].size, basis.ground.size))


def atom_chi(model):
    """Return chi of one atom (density 1) per unit a: chi = N sum w p atom_chi a, from alkalichi's sign convention."""
    return -float(chi_prefactor(1.0, model["basis"].reduced_dipole[LINE])) / 2


def beat_share(basis, den, populations, weights):
    """Return the beating light (pi, state-preserving) over all radiative scattering, thermal average."""
    amps = amplitudes(basis, den)
    total = sum(np.sum(np.abs(amp) ** 2, axis=1) for amp in amps.values())
    return moments(beating(basis, den), populations, weights)[1] / np.sum(weights[:, None] * populations * total)


def check_limits(model, linear):
    """Assert the closed-form limits of the per-sublevel amplitude, in physical variables."""
    basis, weights = model["basis"], model["mesh"][1]
    a = beating(basis, denominators(model))
    chi = model["rates"].density * atom_chi(model) * moments(a, thermal(model), weights)[0]
    assert abs(chi / linear - 1) < CHI_RTOL, (chi, linear)
    collapsed = beating(basis, denominators(model, collapse=True))
    assert np.allclose(collapsed, per_f(basis, collapsed), rtol=TENSOR_RTOL, atol=0), "tensor left with no excited HFS"
    pi = np.abs(basis.pi_dipole[LINE][np.ix_(basis.ground, basis.excited[LINE])]) ** 2
    f = np.array([basis.labels[i].f for i in basis.ground])
    fp = np.array([basis.labels[i].f for i in basis.excited[LINE]])
    for level in np.unique(f):
        for upper in np.unique(fp):
            mean = pi[np.ix_(f == level, fp == upper)].sum(axis=1).mean()
            strength = float(elastic.STRENGTH[level].get(upper, 0.0))
            assert abs(mean - Z_SHARE * strength) < 1e-12, (level, upper, mean, strength)
    for line in ("D1", "D2"):
        far = far_share(line)
        assert abs(far / PI_SHARE[line] - 1) < FAR_RTOL, (line, far)
        print(f"  far-detuned (10 THz) beating share, {line}: {far:.9f}, closed form {PI_SHARE[line]:.9f}")
    print(f"  sum p a = alkalichi linear chi to {abs(chi / linear - 1):.1e}; collapsed excited HFS: scalar per F;"
          f" m-averaged |d_z|^2 = S_FF' / 3 for every F, F' (Steck eq. 40)")


def check_m_pattern(basis, a):
    """Assert alpha_zz(F, m) = alpha_0 + alpha_2 (3 m^2 - F(F+1)) / (F (2F - 1)) at every velocity (pi light: no vector part)."""
    labels = [basis.labels[i] for i in basis.ground]
    f = np.array([lab.f for lab in labels])
    m = np.array([lab.m for lab in labels])
    for level in np.unique(f):
        rows = f == level
        tensor = (3 * m[rows] ** 2 - level * (level + 1)) / (level * (2 * level - 1))
        design = np.stack([np.ones_like(tensor), tensor], axis=1)
        coeffs = np.linalg.lstsq(design, a[:, rows].T, rcond=None)[0]
        residual = np.abs(design @ coeffs - a[:, rows].T).max() / np.abs(a[:, rows]).max()
        assert residual < M_PATTERN_RTOL, (level, residual)


def far_share(line):
    """Return the beating share of 85Rb's thermal ground state FAR below line, no Doppler, no collisions."""
    basis = build_basis("Rb85", (line,), "zeeman")
    g, e = basis.ground, basis.excited[line]
    den = (FAR - (basis.energy[e][None, :] - basis.energy[g][:, None]) + 0j)[None]
    into = basis.pi_dipole[line][np.ix_(e, g)]
    out = {"z": basis.pi_dipole[line], **basis.transverse_dipole[line]}
    amps = {axis: np.einsum("pe,eg,vge->vpg", d[np.ix_(g, e)], into, 1 / den) for axis, d in out.items()}
    total = sum(np.sum(np.abs(amp) ** 2, axis=1) for amp in amps.values())
    diag = np.einsum("vgg->vg", amps["z"])
    p = basis.rho_thermal[g][None]
    return np.sum(p * np.abs(diag) ** 2) / np.sum(p * total)


def two_level_coherent_share(rabi, detuning, gamma, gamma_self):
    """Return |rho_eg|^2 Gamma / (Gamma rho_ee) of a driven two-level atom: the coherent share of its emission.

    Steady state of the optical Bloch equations (rotating frame, impact-limit dephasing
    gamma_self / 2 on the coherence) solved as a linear system in (u, v, w); weak field.
    """
    width = (gamma + gamma_self) / 2
    generator = np.array([
        [-width, -detuning, 0.0],
        [detuning, -width, -rabi],
        [0.0, rabi, -gamma],
    ])
    u, v, w = np.linalg.solve(generator, [0.0, 0.0, gamma])  # d/dt (u, v, w) = G (u, v, w) - (0, 0, gamma)
    excited = (1 + w) / 2  # w = rho_ee - rho_gg, rho_ee + rho_gg = 1
    return (u**2 + v**2) / 4 / excited


def check_two_level(model):
    """Assert the two-level coherent share against Gamma / (2 gamma_perp (1 + s)); return its weak limit Gamma / (2 gamma_perp)."""
    gamma = float(model["basis"].decay_rate[LINE])
    gamma_self = float(model["rates"].self_broadening)
    width = (gamma + gamma_self) / 2
    detuning = model["delta"]
    rabi = np.sqrt(TWO_LEVEL_SATURATION * gamma * (detuning**2 + width**2) / width)
    share = two_level_coherent_share(rabi, detuning, gamma, gamma_self)
    closed = gamma / (2 * width * (1 + TWO_LEVEL_SATURATION))
    assert abs(share / closed - 1) < OBE_RTOL, (share, closed)
    return gamma / (2 * width)


def pulse_edges():
    """Return the ends of the page's constant-field steps over the pulse, s."""
    return np.unique(np.round(np.concatenate([
        np.linspace(0, RISE, RAMP_STEPS + 1), np.arange(RISE + FLAT_STEP, elastic.PULSE + FLAT_STEP / 2, FLAT_STEP)
    ]), 12))


def pulse_history(model, peak):
    """Advance the page's atoms under the pulse of peak intensity; per step: ramp, duration, ground pops, class chi."""
    basis, sup, rates = model["basis"], model["sup"], model["rates"]
    nodes, _ = model["mesh"]
    doppler = -float(rates.doppler_width) * nodes
    dipole = basis.reduced_dipole[LINE]
    states = thermal_states(sup, nodes.size)
    ramps, lengths, populations, chis = [], [], [], []
    edges = pulse_edges()
    for start, end in zip(edges[:-1], edges[1:], strict=True):
        level = min((start + end) / 2 / RISE, 1.0)
        rabi = float(rabi_frequency(peak * level, dipole))
        states = advance(states, np.full(nodes.size, rabi), doppler, end - start,
                         sup=sup, line=LINE, detuning=model["delta"], rates=rates)
        ramps.append(level)
        lengths.append(end - start)
        populations.append(np.asarray(states)[:, basis.ground])
        chis.append(float(chi_prefactor(1.0, dipole)) * np.asarray(readout(states, sup, LINE)) / rabi)
    return np.array(ramps), np.array(lengths), np.array(populations), np.array(chis)


def pulse_spread(model, a, peak):
    """Return kappa at the pulse's end, kappa and <|a|^2> intensity-weighted over the pulse (the camera's beat weight I(t)).

    The weighted <|a|^2> stands for <|int I a dt|^2> / (int I dt)^2: it neglects each atom's
    change of a during the pulse, of the order of the pumped fraction 1 - <a>/<a>_0 ~ 1e-3.
    """
    ramps, lengths, populations, _ = pulse_history(model, peak)
    weights = model["mesh"][1]
    steps = [moments(a, pop, weights) for pop in populations]
    weight = ramps * lengths / np.sum(ramps * lengths)
    first = np.sum(weight * np.array([s[0] for s in steps]))
    second = np.sum(weight * np.array([s[1] for s in steps]))
    end = steps[-1][1] / abs(steps[-1][0]) ** 2
    return end, second / abs(first) ** 2, second


def telegraph(x):
    """Return the variance of a telegraph signal averaged over a window, over its unaveraged variance: 2 (x - 1 + e^-x) / x^2."""
    return 2 * (x + np.expm1(-x)) / x**2


def spin_exchange_factor(model, kappa, kappa_f):
    """Return the factor on <|a|^2>: the F part of the variance, kappa_f - 1, averaged by R_SE over the pulse."""
    x = float(model["rates"].ground_relaxation) * elastic.HELD
    assert abs(telegraph(1e-3) - (1 - 1e-3 / 3)) < 1e-7 and abs(telegraph(1e3) * 1e3 / 2 - 1) < 2e-3  # x -> 0: 1 - x/3; x -> inf: 2 / x
    return (kappa - (kappa_f - 1) * (1 - telegraph(x))) / kappa, x


def admixture(fraction, saturated87):
    """Return (density scale x, n_el ratio, Re chi ratio) for an 87Rb fraction at the pure cell's alpha L.

    saturated87: None for 87Rb in the weak field; else (Im chi, <|chi|^2>) per 87Rb atom at I0
    from the pulse (the 87Rb Doppler core is saturated, s0 ~ 160): the two brackets.
    """
    pure = vapour("Rb85")
    target = linear_chi(pure).imag
    base = rayleigh_per_atom(pure)
    scale = brentq(absorption_residual, 1e-3, 1.0, args=(fraction, saturated87, target), xtol=1e-6)
    assert abs(absorption_residual(scale, fraction, saturated87, target) / target) < ADMIXTURE_RTOL, scale
    m85 = vapour("Rb85", scale=scale, fraction=1 - fraction)
    noise = float(m85["rates"].density) * rayleigh_per_atom(m85) + other(scale, fraction, saturated87)[1]
    re = (linear_chi(m85).real + other(scale, fraction, saturated87)[2]) / linear_chi(pure).real
    return scale, noise / (float(pure["rates"].density) * base), re


def absorption_residual(scale, fraction, saturated87, target):
    """Return Im chi of the mixed cell at density scale x minus the pure cell's (target): zero at the same alpha L."""
    own = linear_chi(vapour("Rb85", scale=scale, fraction=1 - fraction)).imag
    return own + other(scale, fraction, saturated87)[0] - target


def fraction_residual(fraction, saturated87, needed):
    """Return the n_el ratio of the mixed cell minus the needed factor."""
    return admixture(fraction, saturated87)[1] - needed


def other(scale, fraction, saturated87):
    """Return 87Rb's (Im chi, N <|chi_atom|^2>, Re chi) at density scale x, weak field or saturated."""
    m87 = vapour("Rb87", scale=scale, fraction=fraction, n_velocity=N_DENSE)
    density = float(m87["rates"].density)
    match saturated87:
        case None:
            chi = linear_chi(m87)
            return chi.imag, density * rayleigh_per_atom(m87), chi.real
        case (chi_atom, square):
            return density * chi_atom.imag, density * square, density * chi_atom.real


def linear_chi(model):
    """Return alkalichi's Doppler-averaged weak-field chi of the model."""
    return complex(linear_susceptibility(basis=model["basis"], sup=model["sup"], line=LINE,
                                         delta=model["delta"], rates=model["rates"], mesh=model["mesh"]))


def rayleigh_per_atom(model):
    """Return <|chi_atom|^2> over the thermal sublevels and the Doppler classes, weak field."""
    a = beating(model["basis"], denominators(model))
    return atom_chi(model) ** 2 * moments(a, thermal(model), model["mesh"][1])[1]


def saturated_87(n_velocity):
    """Return 87Rb's per-atom chi and <|chi_atom|^2> (class mean dipoles), intensity-weighted over the flat top at I0."""
    m87 = vapour("Rb87", n_velocity=n_velocity)
    ramps, lengths, _, chis = pulse_history(m87, elastic.I0)
    flat = ramps >= 1.0
    weight = lengths[flat] / lengths[flat].sum()
    chi = np.sum(weight[:, None] * chis[flat] * m87["mesh"][1])
    square = np.sum(weight[:, None] * np.abs(chis[flat]) ** 2 * m87["mesh"][1])
    return chi, square


def converged_87():
    """Return saturated_87 at N_SATURATED[1], asserted against N_SATURATED[0]."""
    coarse, fine = (saturated_87(n) for n in N_SATURATED)
    assert all(abs(x / y - 1) < SATURATED_RTOL for x, y in zip(coarse, fine, strict=True)), (coarse, fine)
    return fine


def n_el_axis():
    """Return vapour_elastic_noise's n_el on the axis, photons a mode: kappa k0^2 |chi|^2 Phi0 L T / (4 N)."""
    return (OLD_KAPPA * elastic.K0**2 * abs(elastic.CHI) ** 2 * elastic.PHI0 * elastic.L_CELL
            * elastic.TRANSMISSION / (4 * elastic.DENSITY))


def fluence_calibration(counts):
    """Return the measured exit fluence over the model's: ROI counts / expected_electrons, rescaled from
    expected_electrons' P_exit t_p to the model's P T HELD (PHI0 at the exit)."""
    electrons = np.mean(list(counts.values())) * data.CONVERSION
    nominal = data.P_EXIT * elastic.PULSE / (elastic.POWER * elastic.TRANSMISSION * elastic.HELD)
    return electrons / data.expected_electrons() * nominal, electrons / data.expected_electrons(), 1 / nominal


def revised_fit(path, factor):
    """Print the revised model against the 11 measured curves: a, rms, shape, against the paper's N_b."""
    k_all, measured, theory, counts = data.load_measured(path)
    keep = k_all <= data.K_SHOW[-1] + 0.01e6
    k = k_all[keep]
    foci = list(data.TESTS)
    taus = (np.array(foci) * 1e-3 + data.FOCUS_OFFSET) / c
    base, steps = data.elastic_steps(k, taus)
    revised = factor * steps["x MTF"]
    band = (k >= data.K_FIT[0]) & (k <= data.K_FIT[1])
    excess = np.array([measured[f][keep] - 1 for f in foci])
    paper = np.array([theory[f][keep] - 1 for f in foci])
    target = (excess - data.mtf(k) * (base - 1))[:, band]
    print(f"  paper theory (N_b = 1.3): rms {np.sqrt(np.mean((excess - paper)[:, band] ** 2)):.3f}")
    print(f"  revised elastic as predicted (a = 1): rms {np.sqrt(np.mean((target - revised[:, band]) ** 2)):.3f}")
    a_old, rms_old = data.fit_amplitude(target, steps["x MTF"][:, band])
    a_new, rms_new = data.fit_amplitude(target, revised[:, band])
    assert abs(a_new * factor / a_old - 1) < 1e-12, (a_new, a_old, factor)
    print(f"  previous model: a = {a_old:.4f}, rms {rms_old:.3f}; revised (x atomic product): a = a_old / product"
          f" = {a_new:.4f}, rms {rms_new:.3f} (the rms is scale-free: unchanged)")
    calibration, ratio, model_exit = fluence_calibration(counts)
    print(f"  calibration (not atomic): measured ROI counts {ratio:.3f} of Q P_exit t_p erf^2; the model's exit"
          f" fluence P T HELD is {model_exit:.3f} of P_exit t_p, so n_el x {calibration:.4f}")
    a_cal = a_new / calibration
    print(f"  revised and calibrated: a = a_old / (product x calibration) = {a_cal:.4f}, rms {rms_new:.3f}")
    floor = (excess + data.mtf(k)) / revised
    middle = (k >= 0.05e6) & (k <= data.K_FIT[1])
    print(f"  cap S - 1 >= MTF (dS - 1): (S-1 + MTF) / (MTF dS) over [0.05, 0.25]/um, revised:"
          f" {floor[:, middle].min():.3f} to {floor[:, middle].max():.3f} (the model needs >= 1)")
    data.print_shape(k, {"measured": excess, "paper theory": paper, "revised elastic (x MTF)": revised})
    return a_new, a_cal


def main():
    """Print each factor with its check, the table, and the revised model against the data."""
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else data.DATA
    model = vapour("Rb85")
    basis, weights = model["basis"], model["mesh"][1]
    linear = linear_chi(model)
    print(f"85Rb D2, {elastic.TEMPERATURE} K, {DETUNING * 1e-9} GHz, N {float(model['rates'].density):.4e} /m^3,"
          f" chi {linear:.5e} (page {elastic.CHI:.5e}), Gamma_self/2pi {float(model['rates'].self_broadening) / 2e6 / np.pi:.2f} MHz")
    print("limit checks:")
    check_limits(model, linear)

    den = denominators(model)
    a = beating(basis, den)
    pops = thermal(model)
    kappa_scalar = spread(per_f(basis, a), pops, weights)
    kappa_tensor = spread(a, pops, weights)
    dense = vapour("Rb85", n_velocity=N_DENSE)
    kappa_dense = spread(beating(basis, denominators(dense)), thermal(dense), dense["mesh"][1])
    assert abs(kappa_dense / kappa_tensor - 1) < MESH_RTOL, (kappa_dense, kappa_tensor)
    check_m_pattern(basis, a)
    share = beat_share(basis, den, pops, weights)
    print(f"1. kappa: script {OLD_KAPPA:.4f} (older Steck shifts, real a), scalar per F"
          f" {kappa_scalar:.5f}, per sublevel {kappa_tensor:.5f}; beating share of radiative scattering {share:.4f}"
          f" (Raman and polarisation change {1 - share:.4f}, never in the model)")
    print(f"   the factors below scale the beating term only; the other {1 - share:.1%} (Raman, cross-polarised) is"
          f" incoherent light that adds positive S - 1, not bounded here")
    f3 = a[N_VELOCITY // 2, [basis.labels[i].f == 3 for i in basis.ground]]
    print(f"   alpha_zz(F = 3, m = -3..3) / mean at v = 0 (alpha_0 + alpha_2 tensor pattern asserted): {', '.join(f'{x:.4f}' for x in (f3 / f3.mean()).real)}")

    closed = check_two_level(model)
    print(f"2. coherent share of the emission Gamma / (2 gamma_perp) = {closed:.3f} (two-level OBE asserted); the"
          f" beating mean dipole is already the page's collision-broadened chi (gamma_perp's effect on kappa is in"
          f" 'constants'): no factor; in-band redistributed light = term A <= {D7_TERM_A:.1%}")

    weak_end, weak_avg, _ = pulse_spread(model, a, WEAK)
    assert abs(weak_end / kappa_tensor - 1) < WEAK_RTOL and abs(weak_avg / kappa_tensor - 1) < WEAK_RTOL, (weak_end, kappa_tensor)
    pumped_end, pumped_avg, pumped_second = pulse_spread(model, a, elastic.I0)
    pumping = pumped_second / moments(a, pops, weights)[1]
    print(f"3. pumping over the pulse at I0 = {elastic.I0:.0f} W/m^2 (weak-field run = thermal, asserted): kappa"
          f" {kappa_tensor:.5f} -> {pumped_end:.5f} at {elastic.PULSE * 1e9:.0f} ns, {pumped_avg:.5f} intensity-weighted; <|a|^2> x {pumping:.5f};"
          f" transit: atoms move u t_p = {elastic.U1 * elastic.PULSE * 1e6:.0f} um in a {elastic.WAIST * 1e3:.0f} mm beam, all thermal")

    kappa_f = spread(per_f(basis, beating(basis, denominators(model, doppler=False))), pops, weights)
    exchange, x = spin_exchange_factor(model, kappa_tensor, kappa_f)
    local = (1 + linear.real / 3) ** 2
    print(f"4a. spin exchange R_SE t = {x:.4f}, F-only kappa {kappa_f:.4f}: factor {exchange:.5f}")
    print(f"4b. Lorentz-Lorenz local field (1 + chi/3)^2 = {local:.5f}")
    sat = converged_87()
    print(f"4c. 87Rb at the same laser (373 MHz below, red of, its F = 2 -> F' = 3, inside the Doppler core): per atom"
          f" Im chi {rayleigh_ratio_text(model, sat)}")
    for fraction in IMPURITY:
        for label, bracket in (("weak field", None), ("saturated at I0", sat)):
            scale, noise, re = admixture(fraction, bracket)
            print(f"    {fraction:.1%} 87Rb, {label}: N x {scale:.3f} for the same alpha L; n_el x {noise:.3f}; Re chi x {re:.3f}")

    factors = {
        "1. per-sublevel alpha_zz against scalar per F (Raman, pol. change excluded)": kappa_tensor / kappa_scalar,
        "3. pumping over the pulse, intensity-weighted <|a|^2> over the thermal one": pumping,
        "4a. spin exchange during the pulse": exchange,
        "4b. Lorentz-Lorenz local field": local,
        f"constants: alkalichi Steck 2.3.4 + gamma_perp against the script's kappa {OLD_KAPPA:.3f}": kappa_scalar / OLD_KAPPA,
    }
    print(f"factor table (on the beating term n_el = {n_el_axis():.2f} a mode on the axis):")
    for name, value in factors.items():
        print(f"  {value:8.5f}  {name}")
    product = float(np.prod(list(factors.values())))
    print(f"  product {product:.4f}: n_el {n_el_axis() * product:.2f} a mode on the axis")
    print("revised model against the 11 measured curves (k in [0.02, 0.25]/um):")
    a_new, a_cal = revised_fit(path, product)
    for label, needed in (("revised", a_new), ("revised and calibrated", a_cal)):
        fraction = brentq(fraction_residual, IMPURITY[2], IMPURITY[-1], args=(sat, needed), xtol=FRACTION_XTOL)
        scale, noise, re = admixture(fraction, sat)
        print(f"87Rb (saturated bracket) reaches the {label} a = {needed:.4f} at {fraction:.2%} 87Rb:"
              f" N x {scale:.3f}, n_el x {noise:.4f}, Re chi x {re:.3f}")


def rayleigh_ratio_text(model, sat):
    """Return the 87Rb/85Rb per-atom absorption and Rayleigh ratios, weak field and saturated, as text."""
    m87 = vapour("Rb87", n_velocity=N_DENSE)
    im = linear_chi(m87).imag / float(m87["rates"].density) / (linear_chi(model).imag / float(model["rates"].density))
    ray = rayleigh_per_atom(m87) / rayleigh_per_atom(model)
    im_sat = sat[0].imag / (linear_chi(model).imag / float(model["rates"].density))
    ray_sat = sat[1] / rayleigh_per_atom(model)
    return f"x {im:.0f} (weak) / {im_sat:.0f} (I0), <|chi_atom|^2> x {ray:.0f} (weak) / {ray_sat:.1f} (I0) of 85Rb's"


if __name__ == "__main__":
    main()
