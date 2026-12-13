"""Elastic scattering from Poisson atoms against S(k) - 1 on the vapour page.

One-off record (noise_2026-12-13, D7 extension). It checks the independent trial
estimate n_el = k0^2 |chi|^2 Phi0 L T / (4 N), reconciles it with Steinhauer et al.'s
Eq. (S7)-(S10) (https://arxiv.org/pdf/2102.08279#page=10), and propagates the
phase-quadrature source through the page's Bogoliubov moment equations.

Run: uv run --no-sync python docs/research/checks/vapour_elastic_noise.py (numpy, scipy).
"""

import numpy as np
from scipy.constants import atomic_mass, c, hbar
from scipy.constants import k as k_b
from scipy.integrate import solve_ivp
from scipy.special import erf

# The page's configuration, examples/cosmological_particle_creation_vapour.py and its
# built output docs/auto_examples/cosmological_particle_creation_vapour.rst (NLSE 0aff9d5b).
WAVELENGTH = 780.241e-9  # m, 85Rb D2
L_CELL = 10e-3  # m
POWER = 0.1  # W
WAIST = 4e-3  # m
HELD = 95e-9  # s, PULSE - RISE / 2: the pulse's energy over its peak power
TEMPERATURE = 423.15  # K
MASS = 84.911789738 * atomic_mass  # kg, 85Rb
DENSITY = 1.01e20  # 1/m^3, rst line 1017
CHI = 3.7801e-3 + 2.0302e-5j  # rst line 874, weak-field steady chi
TRANSMISSION = 0.1956  # rst line 1223
DN_IN = 5.84e-6  # |dn| at the entrance, 85 ns slice, rst line 1226
TAUS = np.array([0, 20, 53, 87, 153]) * 1e-12  # s
K_MAX = 0.15e6  # 1/m, the page's K_MAX
WINDOW = 6e-3  # m, the page's WINDOW and the paper's L_s

# Steinhauer et al., supplementary p. 10, "Spontaneous and superradiant emission".
Q_PAPER = 0.5  # fraction of emitted photons with the beam's polarisation
N_GS = 12  # 85Rb ground sublevels
LINEWIDTH = 6e5  # 1/s, the laser's spectral width
PULSE = 100e-9  # s, t_p

# 85Rb D2 hyperfine data, Steck, "Rubidium 85 D Line Data" rev. 2.3.3, Tables 6-7, MHz from
# the D2 centroid, and the relative strengths S_FF' (Table 10).
GROUND = {3: 1264.888516, 2: -1770.843922}
EXCITED = {4: 100.205, 3: -20.435, 2: -83.835, 1: -113.208}
STRENGTH = {
    3: {4: 9 / 14, 3: 5 / 18, 2: 5 / 63},
    2: {3: 14 / 45, 2: 7 / 18, 1: 3 / 10},
}
LASER = EXCITED[4] - GROUND[3] - 1500.0  # MHz, -1.5 GHz from F = 3 to F' = 4

K0 = 2 * np.pi / WAVELENGTH
ALPHA = -np.log(TRANSMISSION) / L_CELL  # 1/m, on intensity
I0 = 2 * POWER / (np.pi * WAIST**2)  # W/m^2, on the axis
PHI0 = I0 * HELD / (hbar * c * K0)  # photons/m^2 through the axis over the pulse
U1 = np.sqrt(k_b * TEMPERATURE / MASS)  # m/s, 1D thermal speed


def paper_count():
    """Return the paper's N_t (S7) and N_m (S9, S10)."""
    clipped = POWER * erf(WINDOW / (np.sqrt(2) * WAIST)) ** 2
    scattered = clipped * PULSE / (hbar * c * K0) * (1 - TRANSMISSION)
    modes = 4 * np.pi * WINDOW**2 / WAVELENGTH**2
    total = scattered * Q_PAPER / N_GS / modes
    rate = np.log1p(total) / PULSE
    per_mode = rate / (LINEWIDTH - rate) * (1 - np.exp(-PULSE * (LINEWIDTH - rate)))
    return total, per_mode


def polarisability_spread():
    """Return <|a|^2> / |<a>|^2 over the ground hyperfine levels and the Doppler classes.

    Far from the excited hyperfine structure each F level has a scalar polarisability
    sum_F' S_FF' / delta_FF'; the levels hold (2F + 1) / 12 of the atoms.
    """
    velocity = np.linspace(-6, 6, 4001) * U1
    weight = np.exp(-0.5 * (velocity / U1) ** 2)
    weight /= weight.sum()
    shift = K0 * velocity / (2 * np.pi) * 1e-6  # MHz
    first, second = 0.0, 0.0
    for f, lines in STRENGTH.items():
        share = (2 * f + 1) / 12
        a = sum(s / (LASER - shift - (EXCITED[e] - GROUND[f])) for e, s in lines.items())
        first += share * np.sum(weight * a)
        second += share * np.sum(weight * a**2)
    return second / first**2


def window_weight(window=WINDOW):
    """Return <Phi^2>/<Phi> over a centred square of side window, in units of Phi0 (Gaussian beam)."""
    # per axis, int exp(-4 x^2 / w^2) over int exp(-2 x^2 / w^2), |x| < window / 2
    one = erf(window / WAIST) / (np.sqrt(2) * erf(window / (np.sqrt(2) * WAIST)))
    return one**2


def motion(q, held=HELD):
    """Return the average over a square pulse of length held of the scatterers' field correlation exp(-(q u t)^2 / 2)."""
    s = np.linspace(0, 1, 20001)
    return 2 * np.trapezoid((1 - s) * np.exp(-0.5 * (q * U1 * held * s) ** 2), s)


def spectra(k, source, taus=TAUS, dn_in=DN_IN, phase_only=True):
    """Return S(k, tau) at each of taus from the page's moment equations, with source(z) photons per m a mode.

    With phase_only the source adds 4 s to C_vv (a real delta chi only kicks the phase quadrature);
    otherwise it adds 2 s to both C_uu and C_vv (an incoherent population, the same photon count).
    """
    on_u, on_v = (0.0, 4.0) if phase_only else (2.0, 2.0)
    free = k**2 / (2 * K0)

    def rhs(z, m):
        cuu, cuv, cvv = m.reshape(3, -1)
        inside = free + 2 * K0 * dn_in * np.exp(-ALPHA * z)
        added = source(z)
        return np.concatenate(
            [
                -ALPHA * cuu + 2 * free * cuv + ALPHA + on_u * added,
                -ALPHA * cuv + free * cvv - inside * cuu,
                -ALPHA * cvv - 2 * inside * cuv + ALPHA + on_v * added,
            ]
        )

    start = np.concatenate([np.ones_like(k), np.zeros_like(k), np.ones_like(k)])
    end = solve_ivp(rhs, (0, L_CELL), start, method="DOP853", rtol=1e-10, atol=1e-12).y[:, -1]
    cuu, cuv, cvv = end.reshape(3, -1)
    turn = free[None] * c * np.asarray(taus)[:, None]
    return np.cos(turn) ** 2 * cuu + np.sin(2 * turn) * cuv + np.sin(turn) ** 2 * cvv


def main():
    """Print the counts, the factor budget and the S(k) shifts."""
    total, per_mode = paper_count()
    print(f"paper: N_t (S7) {total:.3f}, N_m (S9-S10) {per_mode:.3f}")

    trial = K0**2 * abs(CHI) ** 2 * PHI0 * L_CELL * TRANSMISSION / (4 * DENSITY)
    # The same count from Rayleigh's cross-section and the dipole's forward lobe.
    elastic = K0**4 * abs(CHI) ** 2 / (6 * np.pi * DENSITY)  # 1/m, N sigma_el
    forward = PHI0 * elastic * L_CELL * TRANSMISSION * 3 * WAVELENGTH**2 / (8 * np.pi)
    assert np.isclose(trial, forward, rtol=1e-12), (trial, forward)
    print(f"trial n_el {trial:.3f} (Rayleigh, forward lobe {forward:.3f}); alpha_el {elastic:.1f}"
          f" of alpha {ALPHA:.1f} 1/m")

    window = window_weight()
    budget = {
        "polarisation kept forward, 1 against q = 1/2": 1 / Q_PAPER,
        "dipole lobe forward against isotropic 4 pi": 1.5,
        "photons reaching the exit: alpha_el L T against (1 - T) / n_gs": elastic * L_CELL
        * TRANSMISSION / ((1 - TRANSMISSION) / N_GS),
        "axis fluence against the window's mean": 1 / (erf(WINDOW / (np.sqrt(2) * WAIST)) ** 2
        * np.pi * WAIST**2 / (2 * WINDOW**2)),
        "95 ns held against 100 ns": HELD / PULSE,
        "S9-S10 (linewidth, superradiance) undone": total / per_mode,
    }
    for name, factor in budget.items():
        print(f"  {factor:6.3f}  {name}")
    product = np.prod(list(budget.values()))
    print(f"  product {product:.3f}, trial / paper {trial / per_mode:.3f}")
    assert np.isclose(product, trial / per_mode, rtol=1e-9)

    spread = polarisability_spread()
    print(f"<|a|^2>/|<a>|^2 (F = 2, 3 and Doppler) {spread:.3f}; window <Phi^2>/<Phi> {window:.3f} Phi0")
    for q in (0.01e6, 0.05e6, 0.1e6, 0.15e6):
        print(f"  motion factor at k {q * 1e-6:.2f}/um: {motion(q):.3f}")

    k = np.linspace(2 * np.pi / WINDOW, K_MAX, 600)
    base = spectra(k, lambda z: 0.0)
    rate = spread * K0**2 * abs(CHI) ** 2 * PHI0 / (4 * DENSITY)  # photons per m a mode at z = 0
    factor = np.array([motion(q) for q in k])
    cases = {
        "frozen, axis": spectra(k, lambda z: rate * np.exp(-ALPHA * z)),
        "moving, axis": spectra(k, lambda z: factor * rate * np.exp(-ALPHA * z)),
        "moving, window": spectra(k, lambda z: window * factor * rate * np.exp(-ALPHA * z)),
    }
    n_axis = spread * trial
    print(f"n_el with the spread, axis: {n_axis:.2f} a mode (isotropic S - 1 would be {2 * n_axis:.1f})")
    print("tau ps | max|S-1| page | " + " | ".join(f"{name}: min, max dS" for name in cases))
    for i, tau in enumerate(TAUS):
        row = [f"{tau * 1e12:5.0f}", f"{np.abs(base[i] - 1).max():.3f}"]
        row += [f"{(s[i] - base[i]).min():.2f}, {(s[i] - base[i]).max():.2f}" for s in cases.values()]
        print(" | ".join(row))
    for q in (0.01e6, 0.05e6, 0.1e6, 0.15e6):
        j = np.argmin(abs(k - q))
        shifts = ", ".join(f"{cases['moving, axis'][i, j] - base[i, j]:.2f}" for i in range(len(TAUS)))
        print(f"  moving, axis, dS at k {k[j] * 1e-6:.3f}/um over TAUS: {shifts}")


if __name__ == "__main__":
    main()
