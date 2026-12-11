"""Fine-structure mixing of trapped excitation (5P3/2 <-> 5P1/2): how much it moves chi on axis.

One-off calculation record (not part of alkalichi). Question: at the working point (150 C,
5 W, w = 2.23 mm, -2.5 GHz from D2 F = 2 -> F' = 3, D1 defect beam), how much does the
collisional transfer of trapped excitation between 5P3/2 and 5P1/2 change chi_D2 and chi_D1?

Photon side: trapping_profile.py's uniform bleaching model, extended to two lines. D2 and D1
Holstein operators on the same annuli (Rb87 hyperfine spectra, Voigt or Doppler-core CFR
emission), the D2 source of trapping_profile.py (redistributed laser excitation, linear alpha,
times SOURCE_SCALE), no D1 source, and trapping.mixed_holstein_solve with the rates of
rates.fine_structure_rates (on) or zero (off). Each line is bleached uniformly by its on-axis
b: k_D2 ~ N_g - (g_g / g_e) N_3/2 gives b_D2 = 1 - n_1/2 - 1.5 n_3/2, and
k_D1 ~ N_g - N_1/2 gives b_D1 = 1 - 2 n_1/2 - n_3/2 (ground fraction 1 - n_1/2 - n_3/2;
g(5S) = 8, g(5P3/2) = 16, g(5P1/2) = 8). The two b are a root of scipy hybr in ln b.
Gross rates per ground-state atom on axis: R_l = Gamma_l (M_l n_l)(0) / b_l (trapping_profile.py
R_net / b).
Atom side: tier 1 two-beam on axis, the Zeeman half-turn basis of the two-beam tables
(TWO_BEAM_POLARISATION, co-propagating), Rates.trapping = R_l per line, the D2 beam at
I0 = 2 P / (pi w^2), the D1 beam at DEFECT_INTENSITIES and DEFECT_DETUNING, Doppler average on
the larger default mesh of the two lines; chi_l = prefactor_l sum_v w <readout_l> / Omega_l.

shortcuts: the source is held fixed between off and on (the laser absorption is not closed
with tier 1 as in trapping_feed.py); uniform bleaching; on axis only; the D1 beam own
scattering is not a source. Upgrade to trapping_feed.py local closure, run per line, if the
effect matters.

Usage (scratch copy of the repo, its own venv):
    uv run --no-sync python docs/research/checks/trapping_mixing.py
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from alkalichi import trapping
from alkalichi.ballistic import radial_grid
from alkalichi.basis import build_basis
from alkalichi.constants import (
    CELL_RADIUS,
    FINE_STRUCTURE_CROSS_SECTION,
    HBAR,
    RB87,
    SPEED_OF_LIGHT,
)
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.pumping import TWO_BEAM_LINES, TWO_BEAM_POLARISATION, TWO_BEAM_REFERENCES
from alkalichi.rates import fine_structure_rates, mean_relative_speed
from alkalichi.steady import Drive, assemble_drives, steady_state
from alkalichi.susceptibility import (
    chi_prefactor,
    collision_rates,
    core_detuning,
    default_velocity_points,
    rabi_frequency,
    velocity_class_drives,
)
from alkalichi.table import doppler_tolerance
from scipy import optimize

TEMPERATURE = 273.15 + 150.0  # K
WAIST = 2.23e-3  # m, 1/e^2 intensity radius of the D2 beam
POWER = 5.0  # W
FLUID_DETUNING = -2.5e9  # Hz from D2 F = 2 -> F' = 3
DEFECT_DETUNING = (
    2.5e9  # Hz from D1 F = 2 -> F' = 2 (swimmer fit p100mW_w1.7_f-4_d+2.5)
)
DEFECT_INTENSITIES = (
    1e1,
    2.5e7,
)  # W/m^2; DEFECT_INTENSITY_MIN and the 140 mW, 60 um peak (alkalichi/pumping.py:75)
NODES = 128  # radial nodes, as trapping_profile.py BLEACH_NODES
SOURCE_SCALE = 0.5  # laser absorption over linear: tier-1 saturation on axis (trapping_profile.py SOURCE_SCALES)
GAUSSIAN_EXPONENT = 2.0  # I(r) = I0 exp(-2 r^2 / w^2)
D2_BLEACH = (1.0, 1.5)  # b_D2 = 1 - n_1/2 - 1.5 n_3/2: coefficients of (n_1/2, n_3/2)
D1_BLEACH = (2.0, 1.0)  # b_D1 = 1 - 2 n_1/2 - n_3/2
ROOT_TOLERANCE = 1e-8  # hybr xtol in ln b
BOUNDS = ("voigt", "doppler")  # CFR emission bounds of trapping_profile.py
# Lower bound on Q(3/2 -> 1/2): 30 A^2, Chinese J. Quantum Electron. 22(6), 863 (2005), abstract,
# https://researching.cn/articles/OJ948059a64e3ae50d ; the rates scale linearly with Q.
LOW_CROSS_SECTION = 3.0e-19  # m^2
# Energy pooling 5P3/2 + 5P3/2 -> 5D, 7S, total sigma (+-45 %): Mu et al. 2006,
# https://pubmed.ncbi.nlm.nih.gov/17112020/ (abstract); rate sigma v N n_e per excited atom.
POOLING_CROSS_SECTION = 2.8e-18  # m^2


def vapour_line(line, lines):
    """(basis, rates, Spectrum, emissions) of one line of the hyperfine Rb87 vapour."""
    basis = build_basis("Rb87", lines, "hyperfine")
    sup = build_superoperators(basis)
    rates = collision_rates(basis, line, TEMPERATURE, WAIST)
    spectrum = trapping.absorption_spectrum(basis, sup, line, rates)
    emissions = {
        "voigt": trapping.voigt_emission(spectrum),
        "doppler": trapping.doppler_emission(spectrum, basis, line, rates),
    }
    return basis, rates, spectrum, emissions


def d2_source(radius):
    """The source of trapping_profile.py: p R_L(r) / Gamma, p = Gamma_self / (Gamma + Gamma_self), times SOURCE_SCALE."""
    basis, rates, spectrum, _ = VAPOUR["D2"]
    gamma = basis.decay_rate["D2"]
    gself = float(rates.self_broadening)
    alpha = float(np.interp(FLUID_DETUNING, spectrum.detuning, spectrum.absorption))
    intensity0 = GAUSSIAN_EXPONENT * POWER / (math.pi * WAIST**2)
    omega = 2 * math.pi * SPEED_OF_LIGHT / basis.wavelength["D2"]
    excite0 = alpha * intensity0 / (float(rates.density) * HBAR * omega)
    beam = np.exp(-GAUSSIAN_EXPONENT * (radius / WAIST) ** 2)
    return SOURCE_SCALE * gself / (gamma + gself) * excite0 / gamma * beam


@functools.cache
def operator(line, bound, b):
    """Cylinder operator of one line, bleached uniformly by b (cached: hybr revisits b)."""
    _, _, spectrum, emissions = VAPOUR[line]
    return trapping.cylinder_operator(
        RADIUS, CELL_RADIUS, spectrum.absorption, emissions[bound], np.full(NODES, b)
    )


def excited(bound, b2, b1, mixing):
    """Operators, decay rates and the mixed Holstein solve (n_D2, n_D1) at bleaching (b2, b1)."""
    ops = (operator("D2", bound, b2), operator("D1", bound, b1))
    decay = (RB87.lines["D2"].decay_rate, RB87.lines["D1"].decay_rate)
    n = trapping.mixed_holstein_solve(ops, (SOURCE, np.zeros(NODES)), decay, mixing)
    return ops, decay, n


def residual(log_b, bound, mixing):
    """Bleaching residuals b - (1 - bleaching by the on-axis n) of both lines."""
    b2, b1 = np.exp(log_b)
    _, _, (n2, n1) = excited(bound, float(b2), float(b1), mixing)
    return (
        b2 - (1 - D2_BLEACH[0] * n1[0] - D2_BLEACH[1] * n2[0]),
        b1 - (1 - D1_BLEACH[0] * n1[0] - D1_BLEACH[1] * n2[0]),
    )


def photon_state(bound, mixing):
    """Bleaching, on-axis excited fractions and gross rates (R_D2, R_D1), s^-1."""
    root = optimize.root(
        residual,
        (math.log(0.1), 0.0),
        args=(bound, mixing),
        method="hybr",
        options={"xtol": ROOT_TOLERANCE},
    )
    if not root.success:
        raise RuntimeError(f"bleaching root failed: {root.message}")
    b2, b1 = (float(v) for v in np.exp(root.x))
    ops, decay, n = excited(bound, b2, b1, mixing)
    rates = tuple(
        d * trapping.reabsorbed(op, x)[0] / b
        for d, op, x, b in zip(decay, ops, n, (b2, b1), strict=True)
    )
    return {
        "b": (b2, b1),
        "n": (n[0][0], n[1][0]),
        "rates": rates,
        "residual": np.abs(root.fun).max(),
    }


def atom_side():
    """Two-beam Zeeman basis, superoperators, rates, core detunings and Doppler mesh of tier 1."""
    basis = build_basis("Rb87", ("D1", "D2"), "zeeman")
    sup = build_superoperators(basis, polarisation=TWO_BEAM_POLARISATION)
    rates = {
        line: collision_rates(basis, line, TEMPERATURE, WAIST)
        for line in TWO_BEAM_LINES
    }
    delta = {
        line: core_detuning(basis, hz, TWO_BEAM_REFERENCES[line])
        for line, hz in zip(
            TWO_BEAM_LINES, (FLUID_DETUNING, DEFECT_DETUNING), strict=True
        )
    }
    n_velocity = max(
        default_velocity_points(
            basis,
            line,
            rates[line],
            delta[line],
            doppler_tolerance(basis.wavelength[line]),
        )
        for line in TWO_BEAM_LINES
    )
    return basis, sup, rates, delta, doppler_mesh(n_velocity)


def class_readout(velocity, drives, *, sup, rates):
    """Readouts of both lines in the velocity class u * velocity (co-propagating beams)."""
    widths = {line: rates[line].doppler_width for line in TWO_BEAM_LINES}
    shifted = velocity_class_drives(drives, widths, velocity)
    first = rates[TWO_BEAM_LINES[0]]
    liouvillian = assemble_drives(sup, shifted, first.transit, first.ground_relaxation)
    x = steady_state(liouvillian, first.transit * sup.thermal, sup.trace_row)
    return jnp.stack([x @ sup.readout[line] for line in TWO_BEAM_LINES])


def chi_pair(atom, defect_intensity, trapped):
    """(chi_D2, chi_D1) on axis with Rates.trapping = trapped[l] per line."""
    basis, sup, rates, delta, (velocity, weight) = atom
    intensities = (GAUSSIAN_EXPONENT * POWER / (math.pi * WAIST**2), defect_intensity)
    rabi = {
        line: rabi_frequency(intensity, basis.reduced_dipole[line])
        for line, intensity in zip(TWO_BEAM_LINES, intensities, strict=True)
    }
    drives = tuple(
        Drive(line, delta[line], rabi[line], rates[line].self_broadening, trap)
        for line, trap in zip(TWO_BEAM_LINES, trapped, strict=True)
    )
    per_class = jax.vmap(
        functools.partial(class_readout, drives=drives, sup=sup, rates=rates)
    )(jnp.asarray(velocity))
    mean = jnp.asarray(weight) @ per_class
    return tuple(
        complex(
            chi_prefactor(rates[line].density, basis.reduced_dipole[line])
            * mean[k]
            / rabi[line]
        )
        for k, line in enumerate(TWO_BEAM_LINES)
    )


# D1 on a D1 + D2 basis: the default reference of absorption_spectrum sits on D2.
VAPOUR = {"D2": vapour_line("D2", ("D2",)), "D1": vapour_line("D1", ("D1", "D2"))}
RADIUS = radial_grid(NODES, CELL_RADIUS).r
SOURCE = d2_source(RADIUS)


def report(atom, bound, mixing, pooling):
    """Print the photon side off and on, and chi of both lines at each defect intensity."""
    decay2 = RB87.lines["D2"].decay_rate
    g = [trapping.escape_factor(operator(line, bound, 1.0)) for line in ("D2", "D1")]
    share = {
        name: k[0] / (g[0] * decay2 + k[0]) for name, k in mixing.items() if k[0] > 0
    }
    print(
        f"\n=== {bound}: unbleached g_D2 = {g[0]:.4e}, g_D1 = {g[1]:.4e}; transfer per trapped D2 "
        f"excitation (no return) kd / (g Gamma + kd) = {share}"
    )
    states = {name: photon_state(bound, k) for name, k in mixing.items()}
    for name, s in states.items():
        print(
            f"{name:3s}: b = ({s['b'][0]:.4f}, {s['b'][1]:.4f}), n(0) = ({s['n'][0]:.4e}, {s['n'][1]:.4e}), "
            f"R_trap(0) = (D2 {s['rates'][0]:.4e}, D1 {s['rates'][1]:.4e}) s^-1, residual {s['residual']:.1e}; "
            f"pooling sigma v N n_D2(0) = {pooling * s['n'][0]:.3e} s^-1"
        )
    for defect in DEFECT_INTENSITIES:
        chi = {name: chi_pair(atom, defect, s["rates"]) for name, s in states.items()}
        chi["none"] = chi_pair(atom, defect, (0.0, 0.0))
        for k, line in enumerate(TWO_BEAM_LINES):
            off, none = chi["off"][k], chi["none"][k]
            t = off - none
            print(
                f"  defect {defect:.1e} W/m^2, chi_{line}: none {none:.4e}, off {off:.4e}; "
                f"off - none over |none| = ({t.real / abs(none.real):+.3e}, {t.imag / abs(none.imag):+.3e})"
            )
            for name in states.keys() - {"off"}:
                on = chi[name][k]
                d = on - off
                print(
                    f"    {name}: {on:.4e}; on - off = {d.real:+.3e} {d.imag:+.3e}j, / |off| = "
                    f"({d.real / abs(off.real):+.3e}, {d.imag / abs(off.imag):+.3e})"
                )


def main():
    density = float(VAPOUR["D2"][1].density)
    rates = tuple(float(k) for k in fine_structure_rates(TEMPERATURE, RB87, density))
    low = LOW_CROSS_SECTION / FINE_STRUCTURE_CROSS_SECTION
    mixing = {
        "off": (0.0, 0.0),
        "on_72A2": rates,
        "on_30A2": (rates[0] * low, rates[1] * low),
    }
    pooling = (
        POOLING_CROSS_SECTION
        * density
        * float(mean_relative_speed(TEMPERATURE, RB87.mass))
    )
    print(
        f"fine-structure rates at {TEMPERATURE - 273.15:.0f} C: down = {rates[0]:.4e} s^-1, "
        f"up = {rates[1]:.4e} s^-1, up / down = {rates[1] / rates[0]:.5f}; "
        f"pooling sigma v N = {pooling:.4e} s^-1"
    )
    print(f"D2 source s(0) = {SOURCE[0]:.4e} (SOURCE_SCALE {SOURCE_SCALE})")
    atom = atom_side()
    print(f"atom side: lines {atom[0].lines}, {len(atom[4][0])} velocity classes")
    for bound in BOUNDS:
        report(atom, bound, mixing, pooling)


if __name__ == "__main__":
    main()
