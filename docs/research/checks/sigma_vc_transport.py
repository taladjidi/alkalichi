"""Velocity-changing cross-section of tier 2 from the Rb-Rb transport cross-sections.

Question: which BGK rate gamma_c = N sigma_vc v_rel reproduces the self-diffusion of Rb in
its own vapour, and how does that sigma_vc compare with the 2.5e-17 m^2 of Skupin et al.
(PRL 98, 263902 (2007), p. 2, https://arxiv.org/pdf/physics/0612200#page=2), the default of
alkalichi.constants.VELOCITY_CHANGING_CROSS_SECTION from 2026-12-04 to 2026-12-16?

Method:
- Potentials: Rb2 X 1Sigma_g+ (singlet) and a 3Sigma_u+ (triplet) of Strauss et al.,
  PRA 82, 052514 (2010), https://arxiv.org/pdf/1009.2075, Tables I and II (analytic forms,
  energies in cm^-1, R in Angstrom). Two ground-state atoms meet on the singlet with
  weight 1/4 and on the triplet with weight 3/4.
- Classical deflection angle chi(b, E) on each potential; transport cross-sections
  Q(l)(E) = 2 pi int (1 - cos^l chi) b db; the Chapman-Enskog averages over x = E / kT,
  sigma_D = (1/2) int e^-x x^2 Q(1) dx and sigma_eta = (1/4) int e^-x x^3 Q(2) dx, both pi d^2
  for hard spheres of diameter d.
- First Chapman-Enskog approximation: D = (3/16) sqrt(2 pi kT / mu) / (N sigma_D) and
  eta = (5/16) sqrt(pi m kT) / sigma_eta. The BGK rate that gives the same D is gamma = kT / (m D), i.e.
  sigma_vc = gamma / (N v_rel) = (2/3) sigma_D with v_rel = sqrt(16 kT / (pi m)), the mean
  relative speed of alkalichi.rates.spin_exchange_rate. Upper end of the bracket: if spin exchange
  moves the spin label like resonant charge exchange moves a charge (momentum transfer about
  2 sigma_exchange, an analogy, unverified), (2/3)(sigma_D + 2 sigma_SE).
- Total cross-section, for comparison: eikonal phase 2 delta = (3 pi / 8) C6 / (hbar v b^5),
  sigma = 8 pi int sin^2(delta) b db (closed form), C6 = 4688 a.u.; Maxwell-averaged <sigma v> against
  the room-temperature trap-loss measurement 6.44e-15 m^3/s of
  https://arxiv.org/abs/2208.12805 (87Rb trap, background at 294 K).
- Self-checks: the deflection solver against the closed form chi = pi (1 - b / sqrt(b^2 + A/E))
  of V = A / r^2; the collision-integral chain against pi d^2 with the hard-sphere deflection
  chi = 2 arccos(b / d).

Usage (numpy and scipy, about 25 s):
    uv run --no-sync python docs/research/checks/sigma_vc_transport.py

Result (Apple M3 Max, 2026-12-16):
checks: deflection vs A/r^2 closed form 2.1e-08, hard spheres vs pi d^2 5.0e-11
T = 423.15 K, N = 1.009e+20 m^-3
singlet sigma_D 206.6 A^2, sigma_eta 203.9 A^2; triplet sigma_D 103.4 A^2, sigma_eta 121.0 A^2
weighted sigma_D = 1.292e-18 m^2, sigma_eta = 1.418e-18 m^2
D = 1.026e+00 m^2/s, eta = 1.135e-05 Pa s
gamma = kT/(m D) = 3.945e+04 s^-1, sigma_vc = gamma/(N v_rel) = 8.612e-19 m^2 (2/3 sigma_D = 8.612e-19), ell = u/gamma = 7.21 mm
upper end, spin label moved by spin exchange too: (2/3)(sigma_D + 2 sigma_SE) = 3.59e-18 m^2
eikonal <sigma_tot v> at 294 K, atom at rest: 6.394e-15 m^3/s (measured 6.44e-15), sigma_tot = 2.389e-17 m^2
thermal pairs at 423.15 K: sigma_tot = 1.934e-17 m^2, rate 8.860e+05 s^-1; Skupin 2.5e-17 m^2 = 29 sigma_vc

sigma_D agrees with the earlier audit's 1.29e-18 m^2; its eta divided by an extra pi. The default
VELOCITY_CHANGING_CROSS_SECTION is 0.86e-18 rounded up to 1.0e-18 m^2.
"""

import math

import numpy as np
from alkalichi.constants import BOLTZMANN, HBAR, RB87, SPIN_EXCHANGE_CROSS_SECTION
from alkalichi.rates import mean_relative_speed, most_probable_speed, number_density
from scipy import integrate, optimize, special

TEMPERATURE = 423.15  # K, 150 C, the working point
TRAP_BACKGROUND_TEMPERATURE = (
    294.0  # K, background gas of the trap-loss measurement, arXiv:2208.12805
)
MEASURED_TRAP_RATE_COEFFICIENT = (
    6.44e-15  # m^3/s, <sigma_tot v> Rb-Rb, arXiv:2208.12805 abstract
)
SKUPIN_CROSS_SECTION = 2.5e-17  # m^2, Skupin et al. 2007 p. 2
SPEED_OF_LIGHT = 2.99792458e8  # m/s, exact (SI)
PLANCK = 2 * math.pi * HBAR  # J s
WAVENUMBER_ENERGY = PLANCK * SPEED_OF_LIGHT * 100.0  # J per cm^-1
HARTREE = 4.3597447222071e-18  # J, CODATA 2018
BOHR = 5.29177210903e-11  # m, CODATA 2018
C6_ATOMIC_UNITS = 4688.0  # Eh a0^6, Rb-Rb, arXiv:2208.12805 abstract
SQUARE_ANGSTROM = 1e-20  # m^2
SINGLET_WEIGHT, TRIPLET_WEIGHT = 0.25, 0.75  # spin statistics of two 2S1/2 atoms
TURNING_XTOL = (
    1e-15  # Angstrom, brentq tolerance on the turning point r0 (r0 >= 0.8 Angstrom)
)
DEFLECTION_NODES = (
    400  # Gauss-Legendre nodes of the deflection integral in t, r = r0 / (1 - t^2)
)
TURNING_GRID = np.geomspace(0.8, 200.0, 40000)[
    ::-1
]  # Angstrom, outermost first: brackets r0
IMPACT_PARAMETERS = np.concatenate(
    [np.linspace(0.0, 25.0, 1500)[1:], np.linspace(25.0, 60.0, 200)[1:]]
)  # Angstrom; chi < 1e-3 rad beyond 25 Angstrom at kT
ENERGY_NODES = 24  # Gauss-Laguerre nodes in x = E / kT
CHECK_RTOL = 1e-6  # self-checks against the closed forms (measured: see Result)
CHECK_HARD_SPHERE_DIAMETER = 5.0  # Angstrom
CHECK_INVERSE_SQUARE = 50.0  # cm^-1 Angstrom^2, A of V = A / r^2
CHECK_ENERGY = 200.0  # cm^-1, collision energy of the V = A / r^2 check
CHECK_IMPACT = np.array(
    [1.0, 2.0, 5.0, 10.0]
)  # Angstrom; r0 = sqrt(b^2 + A/E) >= 1.1, inside TURNING_GRID
EIKONAL_EXPONENT = 0.4  # 2/5: sigma_tot scales as (C6 / hbar v)^(2/5) for a 1/r^6 tail
SPEED_SPAN = 6.0  # Maxwell averages up to this many most probable speeds

# fmt: off
# Strauss et al. 2010, long-range part common to both states (Table I/II), cm^-1 and Angstrom.
C6, C8, C10, C26 = 0.2270032e8, 0.7782886e9, 0.2868869e11, 0.2819810e26
EXCHANGE_A, EXCHANGE_GAMMA, EXCHANGE_BETA = 0.1317786e5, 5.317689, 2.093816
SINGLET = {  # X 1Sigma_g+, Table I
    "r_short": 3.126, "r_long": 11.0, "n_short": 4.53389, "u1": -0.638904880e4,
    "u2": 0.112005361e7, "b": -0.13, "r_m": 4.209912760, "exchange_sign": -1,
    "a": [-3993.592873, 0.0, 0.282069372972346137e5, 0.560425000209256905e4,
          -0.423962138510562945e5, -0.598558066508841584e5, -0.162613532034769596e5,
          -0.405142102246254944e5, 0.195237415352729586e6, 0.413823663033582852e6,
          -0.425543284828921501e7, 0.546674790157210198e6, 0.663194778861331940e8,
          -0.558341849704095051e8, -0.573987344918535471e9, 0.102010964189156187e10,
          0.300040150506311035e10, -0.893187252759830856e10, -0.736002541483347511e10,
          0.423130460980355225e11, -0.786351477693491840e10, -0.102470557344862152e12,
          0.895155811349267578e11, 0.830355322355692902e11, -0.150102297761234375e12,
          0.586778574293387070e11],
}
TRIPLET = {  # a 3Sigma_u+, Table II
    "r_short": 5.07, "r_long": 11.0, "n_short": 4.5338950, "u1": -0.619088543e3,
    "u2": 0.956231677e6, "b": -0.33, "r_m": 6.0933451, "exchange_sign": +1,
    "a": [-241.503352, -0.672503402304666542, 0.195494577140503543e4,
          -0.141544168453406223e4, -0.221166468149940465e4, 0.165443726445793004e4,
          -0.596412188910614259e4, 0.654481694231538040e4, 0.261413416681972012e5,
          -0.349701859112702878e5, -0.328185277155018630e5, 0.790208849885562522e5,
          -0.398783520249289213e5],
}
# fmt: on


def strauss_potential(r, state):
    """Potential of one Strauss 2010 state at r (Angstrom), cm^-1."""
    r = np.atleast_1d(np.asarray(r, dtype=float))
    out = np.empty_like(r)
    short = r < state["r_short"]
    long = r > state["r_long"]
    middle = ~(short | long)
    out[short] = state["u1"] + state["u2"] / r[short] ** state["n_short"]
    xi = (r[middle] - state["r_m"]) / (r[middle] + state["b"] * state["r_m"])
    out[middle] = np.polynomial.polynomial.polyval(xi, state["a"])
    rl = r[long]
    out[long] = (
        -C6 / rl**6
        - C8 / rl**8
        - C10 / rl**10
        - C26 / rl**26
        + state["exchange_sign"]
        * EXCHANGE_A
        * rl**EXCHANGE_GAMMA
        * np.exp(-EXCHANGE_BETA * rl)
    )
    return out


def inverse_square_potential(r, strength):
    """V = A / r^2 (cm^-1, r in Angstrom), the closed-form check of the deflection angle."""
    return strength / np.atleast_1d(np.asarray(r, dtype=float)) ** 2


def radial_factor(r, b, energy, potential, args):
    """F(r) = 1 - b^2 / r^2 - V(r) / E, whose outermost zero is the turning point."""
    return 1 - b**2 / r**2 - potential(r, *args)[0] / energy


def turning_point(b, energy, potential, args, grid_potential):
    """Outermost zero r0 of F(r), Angstrom; grid_potential is V on TURNING_GRID."""
    radial = 1 - b**2 / TURNING_GRID**2 - grid_potential / energy
    inside = np.flatnonzero(radial < 0)
    if inside.size == 0:
        raise ValueError(f"no turning point at b = {b} A, E = {energy} cm^-1")
    return optimize.brentq(
        radial_factor,
        TURNING_GRID[inside[0]],
        TURNING_GRID[inside[0] - 1],
        args=(b, energy, potential, args),
        xtol=TURNING_XTOL,
    )


def deflection_angle(b, energy, potential, args, grid_potential, nodes, weights):
    """Classical deflection chi = pi - 2 b int_r0^inf dr / (r^2 sqrt(F(r))), rad."""
    r0 = turning_point(b, energy, potential, args, grid_potential)
    w = 1 - nodes**2
    radial = 1 - (b / r0) ** 2 * w**2 - potential(r0 / w, *args) / energy
    radial = np.where(radial > 0, radial, np.nan)
    return math.pi - 2 * (b / r0) * np.nansum(weights * 2 * nodes / np.sqrt(radial))


def transport_cross_sections(chi, impact):
    """Q(1) and Q(2) = 2 pi int (1 - cos^l chi) b db for chi(b), in the units of b^2."""
    q1 = integrate.trapezoid(2 * np.pi * impact * (1 - np.cos(chi)), impact)
    q2 = integrate.trapezoid(2 * np.pi * impact * (1 - np.cos(chi) ** 2), impact)
    return q1, q2


def collision_cross_sections(q1, q2, energy_nodes, energy_weights):
    """sigma_D and sigma_eta from Q(1), Q(2) at E = x kT (Gauss-Laguerre in x); pi d^2 for hard spheres."""
    sigma_d = np.sum(energy_weights * energy_nodes**2 * q1) / 2.0
    sigma_eta = np.sum(energy_weights * energy_nodes**3 * q2) / 4.0
    return sigma_d, sigma_eta


def state_cross_sections(state, thermal_energy, legendre, laguerre):
    """sigma_D and sigma_eta (Angstrom^2) of one Strauss state at kT (cm^-1)."""
    grid_potential = strauss_potential(TURNING_GRID, state)
    q = np.array([
        transport_cross_sections(
            np.array([deflection_angle(b, x * thermal_energy, strauss_potential, (state,), grid_potential, *legendre)
                      for b in IMPACT_PARAMETERS]),
            IMPACT_PARAMETERS,
        )
        for x in laguerre[0]
    ])  # fmt: skip
    return collision_cross_sections(q[:, 0], q[:, 1], *laguerre)


def check_deflection(legendre):
    """Largest relative error of the deflection solver against V = A / r^2's closed form."""
    grid_potential = inverse_square_potential(TURNING_GRID, CHECK_INVERSE_SQUARE)
    numeric = np.array([
        deflection_angle(b, CHECK_ENERGY, inverse_square_potential, (CHECK_INVERSE_SQUARE,), grid_potential, *legendre)
        for b in CHECK_IMPACT
    ])  # fmt: skip
    exact = np.pi * (
        1
        - CHECK_IMPACT / np.sqrt(CHECK_IMPACT**2 + CHECK_INVERSE_SQUARE / CHECK_ENERGY)
    )
    return np.max(np.abs(numeric / exact - 1))


def check_hard_sphere(laguerre):
    """Largest relative error of sigma_D, sigma_eta against pi d^2 for hard spheres."""
    impact = np.linspace(0.0, CHECK_HARD_SPHERE_DIAMETER, 200001)
    chi = 2 * np.arccos(impact / CHECK_HARD_SPHERE_DIAMETER)
    q1, q2 = transport_cross_sections(chi, impact)
    count = laguerre[0].size
    sigmas = collision_cross_sections(np.full(count, q1), np.full(count, q2), *laguerre)
    return max(abs(s / (math.pi * CHECK_HARD_SPHERE_DIAMETER**2) - 1) for s in sigmas)


def eikonal_total_cross_section(speed, c6):
    """Total cross-section of the C6 tail in the eikonal approximation, m^2, at relative speed v.

    With 2 delta = a / b^5, sigma = 8 pi int sin^2(delta) b db = 8 pi (a/2)^s F(s) / 5 with s = 2/5 and
    F(s) = int_0^inf sin^2(t) t^(-1-s) dt = -2^(s-1) Gamma(-s) cos(pi s / 2) (0 < s < 2).
    """
    scale = (3 * math.pi / 8) * c6 / (HBAR * speed)  # m^5: 2 delta = scale / b^5
    s = EIKONAL_EXPONENT
    shape = -(2 ** (s - 1)) * special.gamma(-s) * math.cos(math.pi * s / 2)
    return 8 * math.pi * (scale / 2) ** s * shape / 5


def maxwell_speed_density(g, width):
    """Maxwell density of a speed g with most probable speed width, s/m."""
    return 4 / math.sqrt(math.pi) * g**2 / width**3 * math.exp(-((g / width) ** 2))


def rate_integrand(g, width, c6):
    """Maxwell density times g sigma_tot(g), the integrand of <sigma_tot g>."""
    return maxwell_speed_density(g, width) * g * eikonal_total_cross_section(g, c6)


def maxwell_rate_coefficient(temperature, reduced_mass, c6):
    """<sigma_tot g> over the Maxwell distribution of the relative speed g, m^3/s."""
    width = math.sqrt(
        2 * BOLTZMANN * temperature / reduced_mass
    )  # m/s, most probable g
    return integrate.quad(
        rate_integrand, 1.0, SPEED_SPAN * width, args=(width, c6), limit=200
    )[0]


def main():
    """Print the checks, the transport cross-sections, D, gamma and sigma_vc, and sigma_tot."""
    mass = RB87.mass
    reduced = mass / 2
    kt = BOLTZMANN * TEMPERATURE
    density = float(number_density(TEMPERATURE))
    t_nodes, t_weights = np.polynomial.legendre.leggauss(DEFLECTION_NODES)
    legendre = (0.5 * (t_nodes + 1), 0.5 * t_weights)
    laguerre = np.polynomial.laguerre.laggauss(ENERGY_NODES)

    deflection_error, hard_sphere_error = (
        check_deflection(legendre),
        check_hard_sphere(laguerre),
    )
    print(
        f"checks: deflection vs A/r^2 closed form {deflection_error:.1e}, hard spheres vs pi d^2 {hard_sphere_error:.1e}"
    )
    if max(deflection_error, hard_sphere_error) > CHECK_RTOL:
        raise RuntimeError(
            "a self-check failed; the numbers below would not be trustworthy"
        )

    thermal = kt / WAVENUMBER_ENERGY  # cm^-1
    singlet = state_cross_sections(SINGLET, thermal, legendre, laguerre)
    triplet = state_cross_sections(TRIPLET, thermal, legendre, laguerre)
    sigma_d, sigma_eta = (
        SQUARE_ANGSTROM * (SINGLET_WEIGHT * s + TRIPLET_WEIGHT * t)
        for s, t in zip(singlet, triplet, strict=True)
    )
    print(f"T = {TEMPERATURE} K, N = {density:.4g} m^-3")
    print(
        f"singlet sigma_D {singlet[0]:.1f} A^2, sigma_eta {singlet[1]:.1f} A^2;"
        f" triplet sigma_D {triplet[0]:.1f} A^2, sigma_eta {triplet[1]:.1f} A^2"
    )
    print(f"weighted sigma_D = {sigma_d:.3e} m^2, sigma_eta = {sigma_eta:.3e} m^2")

    diffusion = (
        3 / 16 * math.sqrt(2 * math.pi * kt / reduced) / (density * sigma_d)
    )  # m^2/s
    viscosity = 5 / 16 * math.sqrt(math.pi * mass * kt) / sigma_eta  # Pa s
    rate = kt / (mass * diffusion)  # s^-1, BGK rate with the same D
    relative = float(mean_relative_speed(TEMPERATURE, mass))
    speed = float(most_probable_speed(TEMPERATURE, mass))
    sigma_vc = rate / (density * relative)
    print(f"D = {diffusion:.3e} m^2/s, eta = {viscosity:.3e} Pa s")
    print(
        f"gamma = kT/(m D) = {rate:.3e} s^-1, sigma_vc = gamma/(N v_rel) = {sigma_vc:.3e} m^2"
        f" (2/3 sigma_D = {2 / 3 * sigma_d:.3e}), ell = u/gamma = {1e3 * speed / rate:.2f} mm"
    )
    upper = (
        2 / 3 * (sigma_d + 2 * SPIN_EXCHANGE_CROSS_SECTION)
    )  # m^2, top of the bracket
    print(
        f"upper end, spin label moved by spin exchange too: (2/3)(sigma_D + 2 sigma_SE) = {upper:.2e} m^2"
    )

    c6 = C6_ATOMIC_UNITS * HARTREE * BOHR**6
    trap = maxwell_rate_coefficient(
        TRAP_BACKGROUND_TEMPERATURE, mass, c6
    )  # trapped atom at rest
    trap_speed = math.sqrt(
        8 * BOLTZMANN * TRAP_BACKGROUND_TEMPERATURE / (math.pi * mass)
    )
    pairs = maxwell_rate_coefficient(TEMPERATURE, reduced, c6)
    print(
        f"eikonal <sigma_tot v> at {TRAP_BACKGROUND_TEMPERATURE:.0f} K, atom at rest: {trap:.3e} m^3/s"
        f" (measured {MEASURED_TRAP_RATE_COEFFICIENT:.3g}), sigma_tot = {trap / trap_speed:.3e} m^2"
    )
    print(
        f"thermal pairs at {TEMPERATURE} K: sigma_tot = {pairs / relative:.3e} m^2, rate {density * pairs:.3e} s^-1;"
        f" Skupin {SKUPIN_CROSS_SECTION:.2g} m^2 = {SKUPIN_CROSS_SECTION / sigma_vc:.0f} sigma_vc"
    )


if __name__ == "__main__":
    main()
