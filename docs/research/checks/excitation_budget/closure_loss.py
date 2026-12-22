"""Prototype: excitation losses in the photon side of the trapped closure, at the working point.

One-off calculation record (not part of alkalichi). Question (owner, 2026-12-17): the 0-D
budget (budget.py) gives pooling, Penning ionisation and the fine-structure route to D1 light
13-31 %, 5-11 % and 15-23 % of the excitation throughput; what do they do to chi once the
closure carries them?

Model. An excited atom is lost at the rate lambda(n) of budget.channels, n the excited
fraction of its photon node, besides its decay Gamma and the table's local rate: it re-emits
with the probability w q instead of q = Gamma / (Gamma + Gamma_loc),
w = 1 / (1 + q lambda / Gamma). The photon solve of the closure
(nonlocal_chi._photon_rates) becomes, per node,
e_F = w sum_G T[G, F] (s_G + M_G e_G)
(trapping.component_holstein_solve is w = 1), with the sources unchanged: they are defined
by T^T s = p x the laser emission, and the loss scales both sides by w. The atom side is the
table's, unchanged: lambda / Gamma < 5e-3, so the loss changes the local steady state by
that much, and the trapping rates R_F by the number of scatterings times it. n is the
slab's excited fraction (sum_F of the decay rows) at each closure evaluation, without w
(second order).

The D1 route is a loss here: 5P1/2 atoms leave as D1 light at d1_escape x the D2 wall
escape of the cell (budget.fine_structure), and that light does nothing more. "D1 all
lost" drops the return to 5P3/2: the upper bound of the route.

Not in the model: what D1 light does to the ground state, the ions and electrons, the
return of the lost atoms to the ground state by another branching than the line's.

    uv run --no-sync python docs/research/checks/excitation_budget/closure_loss.py <table.pkl>

builds the record table (closure_table.py's, 26 s on the M3 Max) into <table.pkl> if it is
not there, then closes the slab once per variant (cold, 137 evaluations and 23 s each at
b0085ef). Output of 2026-12-17 at 435c658: closure_loss.out. Its L is budget.py's to 0.7 %
(the throughput from the emission rows here, from Im chi there); its no-loss phase rates
are 1.7 % under the record table of radiation-trapping.md (128 nodes, an older tree).
"""

import pickle
import sys
import time
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
from alkalichi import nonlocal_chi, trapping
from alkalichi.ballistic import radial_grid
from alkalichi.constants import RB87, SPEED_OF_LIGHT
from alkalichi.nonlocal_chi import chi_map, default_transport, nonlocal_medium
from alkalichi.pumping import (
    build_trapped_table,
    trapped_slice,
    trapping_rate_nodes,
)
from alkalichi.rates import number_density
from budget import (
    CROSS_SECTION_LOW,
    NOMINAL,
    POOLING_BAND,
    TEMPERATURE,
    Scenario,
    area_integral,
    beam,
    channels,
)

DETUNING = -2.5e9  # Hz from F2_F3p (closure_table.py)
N_VELOCITY = 19  # Doppler nodes of the record table (closure_table.py)
RADIAL_NODES = 256  # closure_measure.py's run of closure_radial256.npz
RADIAL_EXTENT = 25e-3  # m; closure_measure.py
PHOTON_NODES = 64  # closure_measure.py
METHOD = "native"
PROBE_RADIUS = 2e-3  # m; second radius of the record table of radiation-trapping.md
NO_RETURN = (
    1e12  # D1 escape over the D2 one of "D1 all lost": no 5P1/2 atom goes back up
)
SELF_CHECK_SURVIVAL = 0.9  # uniform w of the self-check
SELF_CHECK_LOSS = 0.2  # q lambda / Gamma on the axis of the self-check's radial w
SELF_CHECK_SOURCES = (
    1.0,
    0.3,
)  # source of each component on the axis in the self-check
CLOSURE_CHI_SHARE = 2e-5  # of the stock contrast |chi - chi outside the cell|, two closures to SOLVE_TOLERANCE in ln R on forms with one fixed point; measured 4.4e-6 (native, M3 Max, 2026-12-22)


@dataclass(frozen=True)
class Variant:
    """One closure: a budget scenario and the budget.channels entries that are lost.

    Attributes:
        name: Label of the row.
        scenario: Rate constants (budget.Scenario).
        lost: Indices into budget.channels: 0 pooling + cascade, 1 Penning, 3 D1 escape of
            the atoms moved to 5P1/2, 4 D1 escape of the cascade's.
    """

    name: str
    scenario: Scenario = NOMINAL
    lost: tuple[int, ...] = ()


QUADRATIC = (0, 1, 4)
EVERY = (0, 1, 3, 4)
VARIANTS = (
    Variant("no loss"),
    Variant("pooling + Penning", lost=QUADRATIC),
    Variant("D1 route", lost=(3,)),
    Variant("all", lost=EVERY),
    Variant(
        "all, low rates",
        replace(NOMINAL, pooling=POOLING_BAND[0], cross_section=CROSS_SECTION_LOW),
        EVERY,
    ),
    Variant("all, pooling high", replace(NOMINAL, pooling=POOLING_BAND[1]), EVERY),
    Variant("all, D1 all lost", replace(NOMINAL, d1_escape=NO_RETURN), EVERY),
)


def loss_rate(excited, density, escape, variant):
    """lambda: loss rate per excited atom on the nodes, s^-1."""
    rates = channels(excited, density, escape, variant.scenario)
    return sum(rates[index] for index in variant.lost) / excited


def lossy_solve(operators, sources, transfer, survival):
    """e_F = w sum_G T[G, F] (s_G + M_G e_G): component_holstein_solve with a survival w per annulus."""
    count, size = sources.shape
    reabsorption = [trapping._reabsorption_matrix(operator) for operator in operators]
    coupling = np.block(
        [
            [
                transfer[absorbed, emitted] * reabsorption[absorbed]
                for absorbed in range(count)
            ]
            for emitted in range(count)
        ]
    )
    weights = np.tile(survival, count)
    excited = np.linalg.solve(
        np.eye(count * size) - weights[:, None] * coupling,
        weights * (transfer.T @ sources).ravel(),
    )
    return excited.reshape(count, size)


def lossy_photon_rates(photon, _rates, decay, uptake, pumped, *, loss, record):
    """The closure's photon side with the survival of loss(n), from the light the atoms take up (Phi of 635ac13; same fixed point as nonlocal_chi._photon_rates); record takes the node values."""
    decay_rate = photon.trapped.decay_rate
    bleach = uptake / photon.thermal[:, None]
    operators = [
        trapping.cylinder_operator(
            photon.radius, photon.cell_radius, k, e, b, table=chords
        )
        for k, e, b, chords in zip(
            photon.absorption, photon.emission, bleach, photon.chords, strict=True
        )
    ]
    sources = photon.redistributed * (
        np.linalg.solve(photon.transfer.T, decay) - pumped / decay_rate
    )
    rate = loss(decay.sum(axis=0))
    survival = 1 / (1 + photon.transfer[0].sum() * rate / decay_rate)
    excitation = lossy_solve(operators, sources, photon.transfer, survival)
    record |= {
        "created": decay_rate * (photon.transfer.T @ sources).sum(axis=0),
        "lost": rate * excitation.sum(axis=0),
        "excited": survival * decay.sum(axis=0),
    }
    gross = trapping.trapped_rates(
        operators, excitation, bleach, photon.thermal, decay_rate
    )
    return gross, bleach


def self_check(photon):
    """Limits of lossy_solve, and its balance with a w that varies with the radius.

    w = 1 and a uniform w are component_holstein_solve at T and w T. Per annulus area, what
    the excited atoms take, sum_F e_F / w, is the sources plus the reabsorbed light, of
    which the share q of each component's row of T decays again: created = lost + escaped.
    """
    share = photon.transfer.sum(axis=1)
    assert np.allclose(share, share[0]), (
        "one survival per node needs one q for all components"
    )
    operators = [
        trapping.cylinder_operator(
            photon.radius, photon.cell_radius, k, e, table=chords
        )
        for k, e, chords in zip(
            photon.absorption, photon.emission, photon.chords, strict=True
        )
    ]
    profile = np.exp(-((photon.radius / PROBE_RADIUS) ** 2))
    sources = profile * np.array(SELF_CHECK_SOURCES)[:, None]
    for uniform in (1.0, SELF_CHECK_SURVIVAL):
        reference = trapping.component_holstein_solve(
            operators, sources, uniform * photon.transfer
        )
        ours = lossy_solve(
            operators, sources, photon.transfer, np.full(photon.radius.size, uniform)
        )
        assert np.allclose(ours, reference, rtol=1e-12, atol=0), uniform
    survival = 1 / (1 + SELF_CHECK_LOSS * profile)
    excited = lossy_solve(operators, sources, photon.transfer, survival)
    area = operators[0].area
    reabsorbed = sum(
        q * area @ ((1 - operator.escape) * e)
        for q, operator, e in zip(share, operators, excited, strict=True)
    )
    created = area @ (photon.transfer.T @ sources).sum(axis=0)
    assert np.isclose(
        area @ (excited.sum(axis=0) / survival), created + reabsorbed, rtol=1e-10
    )


def closed(medium, intensity, loss):
    """chi, the closure record, the node values and the wall time of one cold closure with loss.

    The closure's Jacobian stays the lossless one (_photon_gap); its residual, hence the fixed point, has the loss.
    """
    record = {}
    stock = nonlocal_chi._photon_rates
    nonlocal_chi._photon_rates = partial(lossy_photon_rates, loss=loss, record=record)
    clock = time.perf_counter()
    try:
        chi, state = chi_map(medium, intensity, None, method=METHOD)
    finally:
        nonlocal_chi._photon_rates = stock
    return np.asarray(chi), state.trapping, record, time.perf_counter() - clock


def wall_escape(medium, intensity):
    """L = T / E of the stock closure, s^-1 per excited atom (budget.py), and its chi."""
    photon = medium.trapping
    chi, state = chi_map(medium, intensity, None, method=METHOD)
    rates = state.trapping.rates
    tables = trapped_slice(photon.trapped, nonlocal_chi._axis_rates(rates))[:3]
    decay, uptake = nonlocal_chi._contracted_rows(
        photon, rates, (photon.trapped.decay, photon.trapped.uptake)
    )
    pumped = uptake * nonlocal_chi._axis_rates(rates).T[None, :, None, :, None]
    decay, uptake, pumped = nonlocal_chi._node_values(
        medium, photon, intensity, (state.deviation, tables), (decay, uptake, pumped)
    )
    created = (
        photon.trapped.decay_rate
        * photon.redistributed
        * (decay - photon.transfer.T @ (pumped / photon.trapped.decay_rate)).sum(axis=0)
    )
    throughput = area_integral(photon.radius, created)
    return throughput / area_integral(photon.radius, decay.sum(axis=0)), np.asarray(chi)


def phase_rates(chi, radius, wavenumber):
    """(k/2) [Re chi - Re chi(I -> 0)] on the axis and at PROBE_RADIUS, rad/mm; chi(I -> 0) is chi outside the cell."""
    rate = 1e-3 * wavenumber / 2 * (chi.real - chi.real[-1])
    return rate[0], np.interp(PROBE_RADIUS, radius, rate)


def row(variant, chi, closure, record, wall, radius, photon_radius, wavenumber):
    """One Markdown row of a closed variant."""
    axis, probe = phase_rates(chi, radius, wavenumber)
    share = area_integral(photon_radius, record["lost"]) / area_integral(
        photon_radius, record["created"]
    )
    cells = [
        variant.name,
        f"{100 * share:.1f}",
        f"{record['excited'][0]:.4f}",
        " / ".join(f"{value:.3e}" for value in closure.rates[:, 0]),
        f"{axis:.3f}",
        f"{probe:.3f}",
        f"{axis - probe:.3f}",
        f"{1e6 * chi.imag[0]:.4f}",
        f"{closure.evaluations}",
        f"{closure.residual:.1e}",
        f"{wall:.1f}",
    ]
    return "| " + " | ".join(cells) + " |"


def main():
    path = Path(sys.argv[1])
    if not path.exists():
        path.write_bytes(
            pickle.dumps(
                build_trapped_table(TEMPERATURE, DETUNING, n_velocity=N_VELOCITY)
            )
        )
        print(f"table built into {path}", flush=True)
    trapped = pickle.loads(path.read_bytes())
    assert np.allclose(
        trapped.rates,
        trapping_rate_nodes(trapped.decay_rate, trapped.rate_max, trapped.rates.size),
        rtol=1e-12,
        atol=0,
    ), "the pickled table has another rate axis: delete it and rerun"
    grid = radial_grid(RADIAL_NODES, RADIAL_EXTENT)
    radius = np.asarray(grid.r)
    medium = nonlocal_medium(
        grid,
        trapped.table,
        default_transport(trapped.table),
        trapping=trapped,
        photon_nodes=PHOTON_NODES,
    )
    photon = medium.trapping
    self_check(photon)
    density = float(number_density(TEMPERATURE))
    wavenumber = 2 * np.pi * RB87.lines[trapped.table.line].frequency / SPEED_OF_LIGHT
    intensity = beam(radius)
    escape, stock_chi = wall_escape(medium, intensity)
    print(f"stock closure: L = {escape:.3e} s^-1 per excited atom", flush=True)
    print(
        "\n| variant | lost, % of the redistributed laser excitations | n_e(0) | R_F(0), s^-1 "
        "| phase rate axis, rad/mm | 2 mm | axis - 2 mm | Im chi(0), 1e-6 | evaluations "
        "| residual | wall, s |"
    )
    print("|" + "---|" * 11, flush=True)
    for done, variant in enumerate(VARIANTS, start=1):
        loss = partial(loss_rate, density=density, escape=escape, variant=variant)
        chi, closure, record, wall = closed(medium, intensity, loss)
        if not variant.lost:
            assert np.max(np.abs(chi - stock_chi)) <= CLOSURE_CHI_SHARE * np.max(
                np.abs(stock_chi - stock_chi[-1])
            ), "no loss differs from the stock closure"
        print(
            row(variant, chi, closure, record, wall, radius, photon.radius, wavenumber),
            flush=True,
        )
        left = wall * (len(VARIANTS) - done)
        print(
            f"closure {done}/{len(VARIANTS)} in {wall:.0f} s, about {left:.0f} s left",
            file=sys.stderr,
            flush=True,
        )


if __name__ == "__main__":
    main()
