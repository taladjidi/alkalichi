"""Two-beam reference case: axis index changes, halo radii and decay lengths of docs/explanation/two-beams.md.

Question: with the corrected slaving (pumping._eliminate transports sigma), what are the numbers
of the two-beam reference tables?

Configuration: Rb87 D1 + D2 Zeeman basis, 150 C (423.15 K), fluid on D2 5 W, w = 2.3 mm, -8 GHz
from F = 2 -> F' = 3; defect on D1 90 mW, w = 80 um, +2 GHz from D1 F = 2 -> F' = 2; crossed
linear polarisations. Table: build_two_beam_table, 8 nodes/decade, default Doppler mesh
(17 classes), Gamma_loc = 0. Radial grid of 2048 nodes to 25 mm. Two rows: the default
velocity-changing cross-section (1.0e-18 m^2 since 2026-12-16, 2.5e-17 m^2 before) and
SPIN_EXCHANGE_CROSS_SECTION.

Definitions: Delta n = Re(Delta chi) / 2 on axis (self: beam alone minus dark cell; added: both
beams minus the other beam alone). The halo is Delta, the sum over the F = 1 populations of the
deviation from thermal, both beams minus the fluid alone; its HWHM, 1/e and 1 % radii are where
|Delta| falls to 1/2, 1/e, 1 % of its axis value (linear interpolation), the decay length is the
slope of ln|Delta| between 0.5 and 2 mm (least squares). Delta chi_D2 is chi_D2(both) -
chi_D2(fluid alone), Delta chi_D1 is chi_D1(both) - chi_D1(fluid alone), radii of |Delta chi|.
"Defect alone" is the halo of the defect in a dark cell (fluid off).

Usage (JAX x64; the table takes about 2 min on the GPU):
    uv run --no-sync python docs/research/checks/two_beam_reference.py

Result (RTX 3050, box aladjidi, 2026-12-04, default then 2.5e-17 m^2):
table: build 105.9 s, generator (34, 54, 17, 18, 18), n_velocity 17
sigma_vc 2.5e-17 m^2
  D2 self -1.7524e-05  D2 added -7.3525e-05  D1 self 3.3057e-04  D1 added 2.5691e-05
  halo axis 2.3438: HWHM 167.9 um, 1/e 215.6 um, 1% 1.673 mm, decay 0.491 mm
  dchi_D2 HWHM 72.3 um, dchi_D1 HWHM 90.9 um
  defect alone: decay 0.501 mm, sqrt(r) decay 0.640 mm, r decay 0.886 mm
  with fluid: sqrt(r) decay 0.624 mm, r decay 0.854 mm
  axial_redistribution=True vs False (relative change): halo 1/e -0.1598, dchi_D2 HWHM +0.0027, dchi_D1 HWHM -0.0019
sigma_vc 2.05e-18 m^2
  D2 self -1.3489e-05  D2 added -7.4582e-05  D1 self 3.1873e-04  D1 added 2.1071e-05
  halo axis 2.4098: HWHM 147.1 um, 1/e 177.7 um, 1% 1.885 mm, decay 0.695 mm
  dchi_D2 HWHM 70.1 um, dchi_D1 HWHM 84.8 um
  defect alone: decay 0.702 mm, sqrt(r) decay 1.009 mm, r decay 1.791 mm
  with fluid: sqrt(r) decay 0.994 mm, r decay 1.743 mm
  axial_redistribution=True vs False (relative change): halo 1/e -0.0200, dchi_D2 HWHM +0.0003, dchi_D1 HWHM -0.0002

Result (RTX 3050, box aladjidi, 2026-12-16, default 1.0e-18 m^2; chi_maps(method="jax") so that
state.deviation stays on the grid's nodes):
table: build 0.6 s, generator (34, 54, 17, 10, 10), n_velocity 17
sigma_vc 1e-18 m^2
  D2 self -1.2999e-05  D2 added -7.4782e-05  D1 self 3.1806e-04  D1 added 2.0218e-05
  halo axis 2.4361: HWHM 146.5 um, 1/e 176.5 um, 1% 1.820 mm, decay 0.688 mm
  dchi_D2 HWHM 69.9 um, dchi_D1 HWHM 84.4 um
  defect alone: decay 0.695 mm, sqrt(r) decay 0.994 mm, r decay 1.745 mm
  with fluid: sqrt(r) decay 0.980 mm, r decay 1.703 mm
  axial_redistribution=True vs False (relative change): halo 1/e -0.0103, dchi_D2 HWHM +0.0001, dchi_D1 HWHM -0.0001
sigma_vc 2.05e-18 m^2
  D2 self -1.3489e-05  D2 added -7.4581e-05  D1 self 3.1873e-04  D1 added 2.1074e-05
  halo axis 2.4220: HWHM 147.9 um, 1/e 178.7 um, 1% 1.896 mm, decay 0.695 mm
  dchi_D2 HWHM 70.1 um, dchi_D1 HWHM 84.8 um
  defect alone: decay 0.702 mm, sqrt(r) decay 1.009 mm, r decay 1.791 mm
  with fluid: sqrt(r) decay 0.993 mm, r decay 1.743 mm
  axial_redistribution=True vs False (relative change): halo 1/e -0.0202, dchi_D2 HWHM +0.0003, dchi_D1 HWHM -0.0002
"""

import dataclasses
import math
import time

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from alkalichi.ballistic import radial_grid  # noqa: E402
from alkalichi.basis import build_basis  # noqa: E402
from alkalichi.constants import SPIN_EXCHANGE_CROSS_SECTION, VELOCITY_CHANGING_CROSS_SECTION  # noqa: E402
from alkalichi.nonlocal_chi import chi_maps, default_transport, two_beam_medium  # noqa: E402
from alkalichi.pumping import build_two_beam_table  # noqa: E402

TEMPERATURE = 423.15  # K, 150 C
FLUID_DETUNING = -8e9  # Hz from D2 F=2 -> F'=3
DEFECT_DETUNING = 2e9  # Hz from D1 F=2 -> F'=2
FLUID = (5.0, 2.3e-3)  # W, m
DEFECT = (0.09, 80e-6)  # W, m
POINTS_PER_DECADE = 8
RADIAL_NODES = 2048
RADIAL_EXTENT = 25e-3  # m
FIT_RANGE = (0.5e-3, 2e-3)  # m, decay-length fit window
SIGMAS = (VELOCITY_CHANGING_CROSS_SECTION, SPIN_EXCHANGE_CROSS_SECTION)  # m^2
UM = 1e6


def gauss(r, power, waist):
    """Gaussian intensity of a beam of given power and 1/e^2 radius, W/m^2."""
    return 2 * power / (math.pi * waist**2) * np.exp(-2 * r**2 / waist**2)


def radius(r, a, frac):
    """First radius where |a| falls to frac of |a[0]|, linear interpolation, m."""
    a = np.abs(a)
    k = np.argmax(a < frac * a[0])
    return r[k - 1] + (r[k] - r[k - 1]) * (a[k - 1] - frac * a[0]) / (a[k - 1] - a[k])


def decay_length(r, a, weight=0.0):
    """Decay length of r^weight |a| over FIT_RANGE from a log-linear fit, m."""
    m = (r >= FIT_RANGE[0]) & (r <= FIT_RANGE[1])
    slope = np.polyfit(r[m], np.log(r[m] ** weight * np.abs(a[m])), 1)[0]
    return -1 / slope


def solve(medium, f1, n, fluid, defect):
    """chi maps and the F = 1 deviation for the beams on, off."""
    out = {}
    for name, a, b in (("fluid", fluid, 0 * defect), ("defect", 0 * fluid, defect), ("both", fluid, defect)):
        chi, state = chi_maps(medium, a, b, method="jax")  # "jax" keeps state.deviation on the grid's nodes; "native" packs the cell's
        dev = np.asarray(state.deviation)[..., :n]
        out[name] = ({k: np.asarray(v) for k, v in chi.items()}, np.einsum("s,vs...->...", f1, dev))
    return out


def report_axis(res, c0):
    """The four axis Delta n of the first table."""
    chi = {k: v[0] for k, v in res.items()}
    half = lambda x: x.real / 2  # noqa: E731
    print(f"  D2 self {half(chi['fluid']['D2'][0] - c0['D2']):.4e}"
          f"  D2 added {half(chi['both']['D2'][0] - chi['fluid']['D2'][0]):.4e}"
          f"  D1 self {half(chi['defect']['D1'][0] - c0['D1']):.4e}"
          f"  D1 added {half(chi['both']['D1'][0] - chi['defect']['D1'][0]):.4e}")


def report_halo(res, r):
    """Halo radii, decay lengths and Delta chi radii of the second table."""
    halo = res["both"][1] - res["fluid"][1]
    alone = res["defect"][1]
    d2 = res["both"][0]["D2"] - res["fluid"][0]["D2"]
    d1 = res["both"][0]["D1"] - res["fluid"][0]["D1"]
    print(f"  halo axis {halo[0]:.4f}: HWHM {radius(r, halo, 0.5) * UM:.1f} um, 1/e {radius(r, halo, math.exp(-1)) * UM:.1f} um,"
          f" 1% {radius(r, halo, 0.01) * 1e3:.3f} mm, decay {decay_length(r, halo) * 1e3:.3f} mm")
    print(f"  dchi_D2 HWHM {radius(r, d2, 0.5) * UM:.1f} um, dchi_D1 HWHM {radius(r, d1, 0.5) * UM:.1f} um")
    print(f"  defect alone: decay {decay_length(r, alone) * 1e3:.3f} mm, sqrt(r) decay {decay_length(r, alone, 0.5) * 1e3:.3f} mm,"
          f" r decay {decay_length(r, alone, 1.0) * 1e3:.3f} mm")
    print(f"  with fluid: sqrt(r) decay {decay_length(r, halo, 0.5) * 1e3:.3f} mm, r decay {decay_length(r, halo, 1.0) * 1e3:.3f} mm")
    return halo, d2, d1


def report_axial(table, sigma, grid, f1, n, r, fluid, defect, ref):
    """Change of the radii when a collision also redraws v_z."""
    transport = dataclasses.replace(default_transport(table, velocity_changing_cross_section=sigma), axial_redistribution=True)
    res = solve(two_beam_medium(grid, table, transport), f1, n, fluid, defect)
    halo = res["both"][1] - res["fluid"][1]
    d2 = res["both"][0]["D2"] - res["fluid"][0]["D2"]
    d1 = res["both"][0]["D1"] - res["fluid"][0]["D1"]
    e = math.exp(-1)
    print("  axial_redistribution=True vs False (relative change):"
          f" halo 1/e {radius(r, halo, e) / radius(r, ref[0], e) - 1:+.4f},"
          f" dchi_D2 HWHM {radius(r, d2, 0.5) / radius(r, ref[1], 0.5) - 1:+.4f},"
          f" dchi_D1 HWHM {radius(r, d1, 0.5) / radius(r, ref[2], 0.5) - 1:+.4f}")


def main():
    t = time.time()
    table = build_two_beam_table(TEMPERATURE, FLUID_DETUNING, DEFECT_DETUNING, points_per_decade=POINTS_PER_DECADE)
    print(f"table: build {time.time() - t:.1f} s, generator {table.generator.shape}, n_velocity {table.n_velocity}")
    grid = radial_grid(RADIAL_NODES, RADIAL_EXTENT)
    n = grid.window_shape()[0]
    r = np.asarray(grid.radius())[:n]
    fluid, defect = gauss(r, *FLUID), gauss(r, *DEFECT)
    labels = build_basis("Rb87", ("D1", "D2"), "zeeman").labels
    f1 = table.orbit[[k for k, (i, _, part) in enumerate(table.coordinates) if part == "population" and labels[i].f == 1]].sum(axis=0)  # F = 1 weight per kept coordinate
    for sigma in SIGMAS:
        transport = default_transport(table, velocity_changing_cross_section=sigma)
        medium = two_beam_medium(grid, table, transport)
        print(f"sigma_vc {sigma:.3g} m^2")
        res = solve(medium, f1, n, fluid, defect)
        report_axis(res, medium.chi_zero)
        ref = report_halo(res, r)
        report_axial(table, sigma, grid, f1, n, r, fluid, defect, ref)


if __name__ == "__main__":
    main()
