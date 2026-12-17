"""0-D excitation budget of the trapped working point: which losses compete with wall escape?

One-off calculation record (not part of alkalichi). Question (owner, 2026-12-17): before energy
pooling, Penning ionisation or fine-structure mixing goes into the trapped closure, what share
of the excitation throughput does each take, and what does that do to the index?

Input: closure_radial256.npz, the closed tier-2 state at the working point (87Rb, 150 C,
-2.5 GHz from F2_F3p, 5 W, w 2.23 mm, radial 256, 64 photon nodes), written at b0085ef by
closure_table.py then closure_measure.py (same directory; 26 s + 23 s on the M3 Max).

Method, per unit length of the cell, rates per atom:
- source s(r) = p Im chi(r) I(r) / (hbar c N): redistributed share of the laser absorption;
- throughput T = int s dA, excited atoms E = int n dA, wall escape rate L = T / E;
- each channel's rate at the closure's own n(r), integrated over the cell, as a share of T
  ("first order": the closure's n(r) has no such loss, so this overstates it). It counts
  excitations over the cell; it is not the effect on the axis, where the closure's balance is
  set by the radial flow of photons (the source there is 6.6 L per excited atom);
- "self-limited": n(r) -> a n(r) with the source fixed, a from the closed-form balance
  T = a (T + Q1) + a^2 Q2 (Q1 linear channels, Q2 quadratic ones): understates the losses,
  since a less bleached vapour absorbs more laser light;
- local ratios of each loss to the source at three radii, to show where the losses sit;
- index: the trapped phase rate against a uniform source scale, from the three columns (scale
  0, 1, 1.296) of the record table of docs/explanation/radiation-trapping.md. Plausible range,
  not a bound: from the secant of scales 1 and 1.296 taken at the self-limited scale of
  pooling and Penning alone (D1 light counted as trapped light like the D2 light), to the
  chord to scale 0 taken at 1 - every first-order share.

Not in the budget: the radial shape of the losses in the index estimate (the record's source
scale is uniform), what trapped D1 light does to the ground state, ion and electron losses,
trapping of the 420 nm line (it would return up to 7 % more), excitation transfer (it moves
excitations between atoms and conserves their number).

    uv run --no-sync python docs/research/checks/excitation_budget/budget.py
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from alkalichi.constants import HBAR, RB87, SPEED_OF_LIGHT
from alkalichi.rates import (
    fine_structure_rates,
    number_density,
    redistributed_share,
    self_broadening_rate,
)

CLOSURE_FILE = Path(__file__).with_name("closure_radial256.npz")
TEMPERATURE = 423.15  # K; owner regime 150 C (closure_table.py)
POWER = 5.0  # W; closure_measure.py
WAIST = 2.23e-3  # m; closure_measure.py

# Energy pooling 5P3/2 + 5P3/2 -> 5D (both J) + 5S at 450 K, d[5D]/dt = k [5P3/2]^2 (so 2 k per
# 5P3/2 atom): Barbier & Cheret, J. Phys. B 16, 3213 (1983), eq. 10 p. 3219,
# https://hal.science/hal-04684233. Measured at [5P3/2] 1e10-1e11 cm^-3, 3 decades below here.
POOLING = 1.5e-15  # m^3/s
POOLING_BAND = (0.9e-15, 2.1e-15)  # m^3/s; the same, +-0.6e-9 cm^3/s
# Penning ionisation 5D + 5P3/2 -> Rb+ + e + 5S at 450 K: the same, reaction (e) p. 3220.
PENNING = 3.5e-14  # m^3/s
# Common fit over 7P, 5D, 6P, which the paper leaves ambiguous: Cheret et al., J. Phys. B 15,
# 3463 (1982), p. 3474, https://cea.hal.science/cea-01498986. Neither value has an error bar.
PENNING_HIGH = 5.6e-14  # m^3/s
# 5D5/2 lifetime: Sheng, Perez Galvan & Orozco, https://arxiv.org/abs/0811.4010 (5D3/2 246.3 ns).
LIFETIME_5D = 238.5e-9  # s
# Branching of 5D5/2 (776 nm to 5P3/2; 5.2 um to 6P3/2) and of 6P3/2 to 5S (420 nm, the only
# cascade step that returns no 5P atom): Safronova, Williams & Clark, PRA 69, 022509 (2004),
# https://arxiv.org/abs/physics/0307057, Tables I, II, IV. With thin 776 nm light 5D3/2 returns
# the same share (0.925); the "776 nm trapped" scenario treats both J as 5D5/2.
BRANCH_5D_5P = 0.67
BRANCH_5D_6P = 0.33
BRANCH_6P_5S = 0.24
# Share of the returned 5P atoms that land in 5P1/2, 0.30-0.40: derived from the same branching
# tables with the 5D5/2 : 5D3/2 split 1.32 : 1.18 of Mu et al. (2006), abstract only,
# https://pubmed.ncbi.nlm.nih.gov/17112020/. Unverified.
RETURN_TO_5P12 = 0.35
# Fine-structure cross-section band: alkalichi uses 72 A^2 (constants.FINE_STRUCTURE_CROSS_SECTION);
# 30 A^2 is the high-density value of Chin. J. Quantum Electron. 22, 863 (2005), abstract only.
CROSS_SECTION_LOW = 30 / 72
# Escape of D1 over D2 light: D1 has half the D2 opacity (oscillator strengths 0.342 and 0.696,
# Steck Rb87 Tables 3 and 4, https://steck.us/alkalidata/rubidium87numbers.pdf); escape scales as opacity^-1/2 on
# Lorentz wings and opacity^-1 on a Doppler core (Holstein, Phys. Rev. 83, 1159 (1951),
# https://doi.org/10.1103/PhysRev.83.1159).
D1_ESCAPE = (2**0.5, 2.0)

# Phase rate (k/2)[Re chi - Re chi(I -> 0)], rad/mm, at source scale 0 (no trapping), 1 and
# SOURCE_SCALE_HIGH (Voigt emission): table of "Fed back into tier 1",
# https://github.com/taladjidi/alkalichi/blob/32101cc/docs/explanation/radiation-trapping.md?plain=1#L720-L734
SOURCE_SCALE_HIGH = 1.296
PHASE_RATE = {
    "axis": (-3.22, -7.57, -7.86),
    "2 mm": (-1.52, -6.52, -6.98),
    "axis - 2 mm": (-1.71, -1.05, -0.89),
}
LOCAL_RADII = (0.0, 2e-3, 4e-3)  # m; where the local loss-to-source ratios are printed


@dataclass(frozen=True)
class Scenario:
    """Rate constants of one budget.

    Attributes:
        name: Label of the row.
        pooling: Pooling rate constant k, m^3/s.
        penning: Penning rate constant, m^3/s.
        escape_776: Escape probability of the 776 nm photon, 1 (thin) or 0 (fully trapped).
        cross_section: Fine-structure cross-section over alkalichi's.
        d1_escape: D1 wall escape rate over the D2 one.
    """

    name: str
    pooling: float = POOLING
    penning: float = PENNING
    escape_776: float = 1.0
    cross_section: float = 1.0
    d1_escape: float = D1_ESCAPE[0]


NOMINAL = Scenario("nominal")
SCENARIOS = (
    NOMINAL,
    replace(NOMINAL, name="pooling low", pooling=POOLING_BAND[0]),
    replace(NOMINAL, name="pooling high", pooling=POOLING_BAND[1]),
    replace(NOMINAL, name="Penning high", penning=PENNING_HIGH),
    replace(NOMINAL, name="776 nm trapped", escape_776=0.0),
    replace(NOMINAL, name="Q 30 A^2", cross_section=CROSS_SECTION_LOW),
    replace(NOMINAL, name="D1 escape x2", d1_escape=D1_ESCAPE[1]),
)


def area_integral(radius, values):
    """Integral of values(r) over the disc, values taken constant inside the first node."""
    r = np.concatenate([[0.0], radius])
    v = np.concatenate([[values[0]], values])
    return np.trapezoid(2 * np.pi * r * v, r)


def beam(radius):
    """Intensity of the Gaussian beam, W/m^2."""
    return 2 * POWER / (np.pi * WAIST**2) * np.exp(-2 * radius**2 / WAIST**2)


def source(radius, chi, density, share):
    """Redistributed laser absorption per atom, s^-1: p Im chi I / (hbar c N)."""
    return share * chi.imag * beam(radius) / (HBAR * SPEED_OF_LIGHT * density)


def quadratic_losses(excited, density, scenario):
    """Rates per atom of the channels fed by pooling, s^-1.

    A pooling event takes two 5P atoms and makes one 5D atom, which returns `back` 5P atoms
    unless it ionises first (share `ionised`), taking one more 5P atom with it.

    Returns:
        (pooling, penning, to_half): excitations lost to pooling with its cascade, lost to
        Penning ionisation, and returned into 5P1/2.
    """
    events = scenario.pooling * density * excited**2
    direct = BRANCH_5D_5P * scenario.escape_776
    decay = (direct + BRANCH_5D_6P) / LIFETIME_5D
    back = (direct + BRANCH_5D_6P * (1 - BRANCH_6P_5S)) / (direct + BRANCH_5D_6P)
    ionised = scenario.penning * density * excited
    ionised = ionised / (decay + ionised)
    return (
        events * (2 - back),
        events * ionised * (back + 1),
        events * (1 - ionised) * back * RETURN_TO_5P12,
    )


def fine_structure(excited, density, escape, scenario):
    """Collisional feed of 5P1/2 per atom, s^-1, and the share of 5P1/2 atoms that leave as D1 light.

    A 5P1/2 atom goes back up at `up g` or leaves by the D1 wall escape, g = 1 - n the ground
    fraction (local steady state).
    """
    down, up = (
        scenario.cross_section * float(rate)
        for rate in fine_structure_rates(TEMPERATURE, RB87, density)
    )
    ground = 1 - excited
    d1_escape = scenario.d1_escape * escape
    return down * ground * excited, d1_escape / (up * ground + d1_escape)


def channels(excited, density, escape, scenario):
    """Loss rates per atom, s^-1: pooling, Penning, moved to 5P1/2, D1 escape of the moved and of the cascade."""
    pooling, penning, to_half = quadratic_losses(excited, density, scenario)
    moved, leaves = fine_structure(excited, density, escape, scenario)
    return pooling, penning, moved, moved * leaves, to_half * leaves


def amplitude(throughput, linear, quadratic):
    """Scale a of n(r) that balances T = a (T + Q1) + a^2 Q2 (closed form, cancellation-free)."""
    total = throughput + linear
    return (
        2 * throughput / (total + np.hypot(total, 2 * np.sqrt(quadratic * throughput)))
    )


def phase_range(least_loss, most_loss):
    """Relative change of the trapped phase rate per PHASE_RATE key, (least, most).

    least: secant of scales 1 and SOURCE_SCALE_HIGH at scale 1 - least_loss; most: chord to
    scale 0 at scale 1 - most_loss.
    """
    return {
        key: (
            (high - one) / one * -least_loss / (SOURCE_SCALE_HIGH - 1),
            (one - none) / one * -most_loss,
        )
        for key, (none, one, high) in PHASE_RATE.items()
    }


def budget(radius, excited, throughput, density, scenario):
    """Shares of the throughput per channel, (first order, self-limited), and the phase range.

    Returns:
        (shares, phases): five (first, limited) pairs in the order of `channels` then the
        wall escape; phase_range of the scenario.
    """
    escape = throughput / area_integral(radius, excited)
    pooling, penning, moved, d1, d1_cascade = (
        area_integral(radius, rate) / throughput
        for rate in channels(excited, density, escape, scenario)
    )
    quadratic = pooling + penning + d1_cascade
    remaining = 1 - quadratic - d1
    assert remaining > 0, "first-order losses exceed the throughput"
    a = amplitude(1.0, d1, quadratic)
    shares = [(pooling, a**2 * pooling), (penning, a**2 * penning), (moved, a * moved)]
    shares += [(d1, a * d1), (d1_cascade, a**2 * d1_cascade), (remaining, a)]
    return shares, phase_range(
        1 - amplitude(1.0, 0.0, pooling + penning), 1 - remaining
    )


def self_check(radius):
    """Closed forms: the amplitude's limits and the Gaussian beam's power on the source grid."""
    assert amplitude(1.0, 0.0, 0.0) == 1.0
    assert np.isclose(amplitude(1.0, 0.25, 0.0), 0.8)
    assert np.isclose(amplitude(1.0, 0.0, 1e-6), 1 - 1e-6, rtol=0, atol=1e-11)
    a = amplitude(1.0, 0.3, 0.7)
    assert np.isclose(a * 1.3 + a**2 * 0.7, 1.0)
    assert np.isclose(area_integral(radius, beam(radius)), POWER, rtol=1e-3)
    for key, (least, most) in phase_range(1.0, 1.0).items():
        none, one, _ = PHASE_RATE[key]
        assert np.isclose(one * (1 + most), none), key


def row(scenario, shares, phases):
    """One Markdown row: shares in percent (first order / self-limited), phase changes (least / most)."""
    cells = [f"{100 * first:.1f} / {100 * limited:.1f}" for first, limited in shares]
    cells += [
        f"{100 * least:+.1f} / {100 * most:+.1f}" for least, most in phases.values()
    ]
    return f"| {scenario.name} | " + " | ".join(cells) + " |"


def local_row(position, radius, excited, laser, rates):
    """One Markdown row: n and each channel's rate over the source at `position`."""
    ratios = " | ".join(
        f"{np.interp(position, radius, rate / laser):.2f}" for rate in rates
    )
    return f"| {1e3 * position:.0f} | {np.interp(position, radius, excited):.3f} | {ratios} |"


def main():
    data = np.load(CLOSURE_FILE)
    self_check(data["radius"])
    density = float(number_density(TEMPERATURE))
    line = RB87.lines["D2"]
    share = float(
        redistributed_share(line.decay_rate, self_broadening_rate("D2", line, density))
    )
    radius, excited = data["photon_radius"], data["ne0"]
    laser = source(data["radius"], data["chi0"], density, share)
    throughput = area_integral(data["radius"], laser)
    escape = throughput / area_integral(radius, excited)
    print(
        f"N {density:.3e} m^-3, p {share:.4f}, n(0) {excited[0]:.4f}, n(wall) {excited[-1]:.4f}"
    )
    print(
        f"source on axis {laser[0]:.3e} s^-1 per atom; per excited atom {laser[0] / excited[0]:.3e} s^-1"
    )
    print(
        f"wall escape rate L = T / E = {escape:.3e} s^-1 per excited atom (cell average)"
    )
    print("\nNominal rates over the local source\n")
    print(
        "| r (mm) | n | pooling + cascade | Penning | moved to 5P1/2 | D1 escape | D1 escape of the cascade |"
    )
    print("|" + "---|" * 7)
    rates = channels(excited, density, escape, NOMINAL)
    local_source = np.interp(radius, data["radius"], laser)
    for position in LOCAL_RADII:
        print(local_row(position, radius, excited, local_source, rates))
    print(
        "\nShares of the throughput in % (first order / self-limited); phase rate change in % (least / most)\n"
    )
    print(
        "| scenario | pooling + cascade | Penning | moved to 5P1/2 | D1 escape | D1 escape of the cascade "
        "| wall escape | " + " | ".join(f"phase {key}" for key in PHASE_RATE) + " |"
    )
    print("|" + "---|" * (7 + len(PHASE_RATE)))
    for scenario in SCENARIOS:
        print(row(scenario, *budget(radius, excited, throughput, density, scenario)))


if __name__ == "__main__":
    main()
