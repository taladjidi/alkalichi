"""Radiation trapping of two beams: the joint closure of both lines' rates on a slab (closures._trapped_chi_maps).

The one-beam closure is tested in test_nonlocal_chi, the table in test_pumping, the listed-node slab
in test_listed_slab.
"""

import dataclasses

import numpy as np
import pytest
from alkalichi import closures, cuda, trapping
from alkalichi.ballistic import plane_grid, radial_grid
from alkalichi.constants import CELL_RADIUS, ISOTOPES
from alkalichi.nonlocal_chi import (
    SOLVE_TOLERANCE,
    chi_map,
    chi_maps,
    default_transport,
    nonlocal_medium,
    two_beam_medium,
)
from alkalichi.pumping import (
    TWO_BEAM_LINES,
    build_trapped_table,
    build_two_beam_trapped_table,
)
from alkalichi.rates import excitation_loss, number_density
from alkalichi.slab import Transport
from conftest import (
    OWNER_TEMPERATURE,
    OWNER_WAIST,
    chi_error,
    contrast_error,
    gaussian,
    needs_cuda,
    needs_metal,
    needs_native,
)

DETUNINGS = (-3.6423e9, 2.5036e9)  # Hz; D2 fluid, D1 defect: the two-beam working point
FLUID = (5.0, OWNER_WAIST)  # W, m
DEFECT = (0.14, 1e-3)  # W, m; 8.9e4 W/m^2 on the axis
WEAK_DEFECT = 1e-6  # share of DEFECT's power: a beam far below the first defect node (0.09 of 10 W/m^2); at 1e-8 the slab's own error, 1e-9, is a tenth of its light and its rates do not close
WARM = 0.99  # power of the next slab over the last's
POINTS_PER_DECADE = 2  # intensity nodes per decade of the tests' table
VELOCITIES = 3  # Doppler classes of the tests' table
LOCAL_RATE = 1e4  # s^-1; Gamma_loc of the tests' table, any positive value
RADIAL = radial_grid(256, 1.05 * CELL_RADIUS)
PLANE_AXIS = (np.arange(96) - 47.5) * 2.1 * CELL_RADIUS / 96  # m
PLANE = plane_grid(PLANE_AXIS, PLANE_AXIS, CELL_RADIUS)
PHOTON_NODES = {"radial": 16, "plane": 8}
LOCAL = Transport(0.0, 1e5, CELL_RADIUS)  # no transport: each node its own atoms
CLOSED_RTOL = (
    1e-4  # closed rates against a balance formed apart; the closure ends at 3e-5
)
CLOSURE_CHI_RTOL = (
    3e-4  # chi of two methods, of the light-induced change: each closes ln R to 3e-5
)
FINE_POINTS_PER_DECADE = 8  # the tables' default; both beams' coarse stencil takes every second node, so 2 a decade is off by 2.5e-2 of the trapping effect, 4 by 4.4e-3, 8 by 9.0e-4
ONE_BEAM_SHARE = 3e-3  # defect off, chi against the one-beam closure's, of its trapping effect at FINE_POINTS_PER_DECADE
ONE_BEAM_RATE_RTOL = 6e-3  # likewise the rates of each annulus; measured 4.4e-3 at 3 classes, 2.7e-3 at the default 5
TRIANGLE_RTOL = 1e-3  # chi at zero rates against the untrapped medium's, of the light-induced change: a pixel reads 3 corners of its intensity cell instead of 4; measured 4.0e-4
METHODS = [
    pytest.param("native", marks=needs_native),
    pytest.param("metal", marks=needs_metal),
    pytest.param("cuda", marks=needs_cuda),
    "jax",
]


def _beams(grid, fluid_share=1.0, defect_share=1.0):
    """I_f and I_d on the grid's window, W/m^2, at shares of the working point's powers."""
    radius = (
        np.asarray(grid.r)
        if hasattr(grid, "r")
        else np.hypot(grid.x[:, None], grid.y[None])
    )
    return (
        np.asarray(gaussian(radius, fluid_share * FLUID[0], FLUID[1])),
        np.asarray(gaussian(radius, defect_share * DEFECT[0], DEFECT[1])),
    )


@pytest.fixture(scope="module")
def trapped():
    """A coarse TwoBeamTrappedTable at the working point."""
    return _table(POINTS_PER_DECADE)


def _table(points_per_decade):
    return build_two_beam_trapped_table(
        OWNER_TEMPERATURE,
        *DETUNINGS,
        points_per_decade=points_per_decade,
        n_velocity=VELOCITIES,
        local_rate=LOCAL_RATE,
    )


def _medium(trapped, grid=RADIAL, transport=None, **kwargs):
    nodes = PHOTON_NODES["radial" if grid is RADIAL else "plane"]
    return two_beam_medium(
        grid,
        trapped.table,
        transport or default_transport(trapped.table, CELL_RADIUS),
        trapping=trapped,
        **{"photon_nodes": nodes, **kwargs},
    )


@pytest.fixture(scope="module")
def medium(trapped):
    return _medium(trapped)


@pytest.fixture(scope="module")
def closed(medium):
    """The cold slab at the working point, native or JAX: (chi, state)."""
    return chi_maps(medium, *_beams(RADIAL))


def _evaluated(medium, beams, state):
    """The closure's evaluation at a state's closed rates, both lines lit."""
    closure = closures._Closure(
        medium, medium.trapping, np.stack(beams), None, SOLVE_TOLERANCE, "jax"
    )
    return closure.evaluate(np.log(state.trapping.rates).ravel())


def test_local_closure_is_the_tier_one_balance_of_each_line(trapped):
    """No transport, uniform beams, one annulus: R_F a_F = (1 - g_F) Gamma e_F on each line.

    e = p d + (1 - p) T^T (R a / Gamma), g_F the escape factor at the closed bleach, as
    test_local_trapping_scales_only_the_laser_emission.
    """
    medium = _medium(trapped, transport=LOCAL, photon_nodes=1)
    beams = tuple(np.full(RADIAL.r.size, value) for value in (3e5, 5e4))  # W/m^2
    _, state = chi_maps(medium, *beams)
    rows = closures._by_line(medium.trapping, _evaluated(medium, beams, state).sources)
    for side, (rates, decay, uptake, _) in rows:
        bleach = uptake / side.thermal[:, None]
        escape = [
            trapping.escape_factor(operator)
            for operator in closures._photon_operators(side, bleach, 1)
        ]
        share = side.redistributed
        emission = (
            share * decay
            + (1 - share) * side.transfer.T @ (rates * uptake) / side.decay_rate
        )
        np.testing.assert_allclose(
            rates * uptake,
            (1 - np.array(escape))[:, None] * side.decay_rate * emission,
            rtol=CLOSED_RTOL,
        )


def test_one_lit_line_closes_to_its_holstein_solve(trapped, medium):
    """Fluid off: D2's rates are 0, D1's those of its laser emission trapped alone (component_holstein_solve)."""
    fluid, defect = _beams(RADIAL, fluid_share=0.0)
    _, state = chi_maps(medium, fluid, defect)
    record = state.trapping
    assert not record.rates[:2].any() and not record.bleach[:2].any()
    side = medium.trapping.lines["D1"]
    lone = medium.trapping._replace(lines={"D1": side})
    evaluation = closures._Closure(
        medium, lone, np.stack((fluid, defect)), None, SOLVE_TOLERANCE, "jax"
    ).evaluate(np.log(record.rates[2:]).ravel())
    _, decay, uptake, pumped = evaluation.sources
    bleach = uptake / side.thermal[:, None]
    operators = closures._photon_operators(side, bleach, 1)
    laser = decay - side.transfer.T @ pumped / side.decay_rate
    excitation = trapping.component_holstein_solve(
        operators,
        side.redistributed * np.linalg.solve(side.transfer.T, laser),
        side.transfer,
        None,
    )
    want = trapping.trapped_rates(
        operators, excitation, bleach, side.thermal, side.decay_rate
    )
    np.testing.assert_allclose(record.rates[2:], want, rtol=CLOSED_RTOL)


def test_defect_off_is_the_one_beam_closure():
    """D2's chi and rates are the one-beam closure's on the same nodes, classes and local rate."""
    fluid, defect = _beams(RADIAL, defect_share=0.0)
    trapped = _table(FINE_POINTS_PER_DECADE)
    chi, state = chi_maps(_medium(trapped), fluid, defect)
    table = trapped.table
    lone = build_trapped_table(
        OWNER_TEMPERATURE,
        DETUNINGS[0],
        intensity_min=table.fluid_intensities[1],
        intensity_max=table.fluid_intensities[-1],
        points_per_decade=FINE_POINTS_PER_DECADE,
        n_velocity=VELOCITIES,
        local_rate=LOCAL_RATE,
    )
    np.testing.assert_allclose(lone.table.intensities, table.fluid_intensities)
    transport = default_transport(lone.table, CELL_RADIUS)
    one = nonlocal_medium(
        RADIAL,
        lone.table,
        transport,
        trapping=lone,
        photon_nodes=PHOTON_NODES["radial"],
    )
    want, one_state = chi_map(one, fluid)
    bare, _ = chi_map(nonlocal_medium(RADIAL, lone.table, transport), fluid)
    effect = np.abs(np.asarray(want) - np.asarray(bare)).max()
    assert np.abs(np.asarray(chi["D2"]) - np.asarray(want)).max() <= (
        ONE_BEAM_SHARE * effect
    )
    np.testing.assert_allclose(
        state.trapping.rates[:2], one_state.trapping.rates, rtol=ONE_BEAM_RATE_RTOL
    )
    assert not state.trapping.rates[2:].any()


def test_no_redistributed_light_is_no_trapping(trapped, medium):
    """Rayleigh light alone (p = 0) is not trapped: the rates are 0 and chi the untrapped medium's."""
    lines = {
        line: side._replace(redistributed=0.0)
        for line, side in medium.trapping.lines.items()
    }
    rayleigh = dataclasses.replace(
        medium, trapping=medium.trapping._replace(lines=lines)
    )
    bare = dataclasses.replace(medium, trapping=None)
    chi, state = chi_maps(rayleigh, *_beams(RADIAL))
    assert not state.trapping.rates.any()
    want, _ = chi_maps(bare, *_beams(RADIAL))
    assert max(contrast_error(chi, want, medium.chi_zero).values()) <= TRIANGLE_RTOL


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", ("radial", "plane"))
def test_methods_agree_on_a_march(trapped, kind, method):
    """Chi of a cold and a warm slab against the JAX closure of the radial grid, or the native one of the plane."""
    grid, reference = (RADIAL, "jax") if kind == "radial" else (PLANE, None)
    if kind == "plane" and method == "jax":
        pytest.skip("the plane's JAX closure takes minutes; radial covers it")
    marches = []
    for solver in (reference, method):
        medium, state, maps = _medium(trapped, grid), None, []
        for power in (1.0, WARM):
            chi, state = chi_maps(
                medium, *_beams(grid, power, power), state, method=solver
            )
            maps.append(chi)
        assert state.trapping.rates.shape == (
            4,
            medium.trapping.lines["D2"].radius.size,
        )
        marches.append(maps)
    for want, chi in zip(*marches, strict=True):
        errors = contrast_error(chi, want, medium.chi_zero)
        assert max(errors.values()) <= CLOSURE_CHI_RTOL, errors


def test_trapping_changes_both_lines(medium, closed):
    chi, _ = closed
    bare, _ = chi_maps(dataclasses.replace(medium, trapping=None), *_beams(RADIAL))
    for line in TWO_BEAM_LINES:
        assert chi_error(chi[line], bare[line], medium.chi_zero[line]) > ONE_BEAM_SHARE


def test_warm_slab_takes_fewer_evaluations_and_a_restart_does_not_drift(medium, closed):
    _, cold = closed
    assert not cold.trapping.drift.any()
    _, warm = chi_maps(medium, *_beams(RADIAL, WARM, WARM), cold)
    assert warm.trapping.evaluations < cold.trapping.evaluations
    assert warm.trapping.drift.any()
    _, restarted = chi_maps(medium, *_beams(RADIAL, WARM, WARM), warm.restart())
    np.testing.assert_allclose(
        restarted.trapping.rates, warm.trapping.rates, rtol=CLOSED_RTOL
    )


def test_a_line_that_goes_dark_starts_cold(medium, closed):
    """The state of two lit lines is no start for one: its rows are dropped, the closure still closes."""
    _, both = closed
    fluid, defect = _beams(RADIAL, defect_share=0.0)
    chi, state = chi_maps(medium, fluid, defect, both)
    want, _ = chi_maps(medium, fluid, defect)
    assert not state.trapping.rates[2:].any() and not state.trapping.drift.any()
    assert max(contrast_error(chi, want, medium.chi_zero).values()) <= CLOSURE_CHI_RTOL


def test_no_light_has_no_rates(medium):
    chi, state = chi_maps(medium, *_beams(RADIAL, 0.0, 0.0))
    assert not state.trapping.rates.any()
    for line, zero in medium.chi_zero.items():
        np.testing.assert_allclose(np.asarray(chi[line]), zero, rtol=1e-12)


def test_a_weak_beam_keeps_its_line(medium):
    """No threshold drops a weak beam: its line's rates close, in proportion to its power."""
    rates = []
    for share in (WEAK_DEFECT, 2 * WEAK_DEFECT):
        _, state = chi_maps(medium, *_beams(RADIAL, defect_share=share))
        assert np.all(state.trapping.rates > 0)
        rates.append(state.trapping.rates)
    np.testing.assert_allclose(rates[1][2:], 2 * rates[0][2:], rtol=CLOSED_RTOL)


def test_excitation_loss_lowers_the_d2_light(trapped, medium, closed):
    """The loss of 5P3/2 excitation acts in the D2 photon solve only."""
    loss = excitation_loss(
        OWNER_TEMPERATURE, ISOTOPES["Rb87"], number_density(OWNER_TEMPERATURE)
    )
    lossy = _medium(trapped, excitation_loss=loss)
    assert lossy.trapping.lines["D2"].loss is loss
    assert lossy.trapping.lines["D1"].loss is None
    _, state = chi_maps(lossy, *_beams(RADIAL))
    assert np.all(state.trapping.rates[:2, 0] < closed[1].trapping.rates[:2, 0])


def test_media_and_slabs_that_cannot_close_raise(trapped, medium):
    transport = default_transport(trapped.table, CELL_RADIUS)
    loss = excitation_loss(
        OWNER_TEMPERATURE, ISOTOPES["Rb87"], number_density(OWNER_TEMPERATURE)
    )
    with pytest.raises(ValueError, match="excitation_loss"):
        two_beam_medium(RADIAL, trapped.table, transport, excitation_loss=loss)
    with pytest.raises(ValueError, match=r"trapping\.table"):
        two_beam_medium(
            RADIAL, dataclasses.replace(trapped.table), transport, trapping=trapped
        )
    with pytest.raises(ValueError, match="finite"):
        _medium(trapped, transport=default_transport(trapped.table, np.inf))
    with pytest.raises(ValueError, match="hold no "):
        _medium(trapped, PLANE, photon_nodes=PLANE_AXIS.size)
    fluid, defect = _beams(RADIAL)
    with pytest.raises(ValueError, match="D1 beam"):
        chi_maps(medium, fluid, defect + 2 * trapped.table.defect_intensities[-1])


def test_a_trapped_slab_has_no_fine_readout(trapped):
    medium = _medium(trapped, PLANE)
    with pytest.raises(NotImplementedError, match="undersampling"):
        chi_maps(medium, *_beams(PLANE), undersampling=2)
    fine = np.zeros(tuple(2 * n for n in PLANE.window_shape()))
    with pytest.raises(NotImplementedError, match="fine intensities"):
        chi_maps(medium, fine, fine)


def test_a_ceiling_below_the_closed_rates_names_its_line(trapped, closed):
    """A table whose D1 ceiling is below the closed D1 rates: RuntimeError, not clamped rates."""
    low = build_two_beam_trapped_table(
        OWNER_TEMPERATURE,
        *DETUNINGS,
        rate_max=(2e8, 0.5 * closed[1].trapping.rates[2:].max()),
        points_per_decade=POINTS_PER_DECADE,
        n_velocity=VELOCITIES,
        local_rate=LOCAL_RATE,
    )
    with pytest.raises(RuntimeError, match="closed D1 rates"):
        chi_maps(_medium(low), *_beams(RADIAL))


def _media(beams, trapped):
    """The trapped and the bare medium of one table on RADIAL, and the solve's function and intensities, for 1 or 2 beams."""
    if beams == 2:
        bare = two_beam_medium(
            RADIAL, trapped.table, default_transport(trapped.table, CELL_RADIUS)
        )
        return _medium(trapped), bare, chi_maps, _beams(RADIAL)
    else:
        one = build_trapped_table(
            OWNER_TEMPERATURE,
            DETUNINGS[0],
            points_per_decade=POINTS_PER_DECADE,
            trapping_points_per_decade=POINTS_PER_DECADE,
            n_velocity=VELOCITIES,
            local_rate=LOCAL_RATE,
        )
        transport = default_transport(one.table, CELL_RADIUS)
        closed = nonlocal_medium(
            RADIAL,
            one.table,
            transport,
            trapping=one,
            photon_nodes=PHOTON_NODES["radial"],
        )
        bare = nonlocal_medium(RADIAL, one.table, transport)
        return closed, bare, chi_map, _beams(RADIAL)[:1]


def _error(chi, reference, chi_zero):
    """Largest error of one line's chi or of both lines', of the light-induced change."""
    if isinstance(reference, dict):
        return max(contrast_error(chi, reference, chi_zero).values())
    else:
        return chi_error(chi, reference, chi_zero)


@pytest.mark.parametrize("beams", [1, 2])
@pytest.mark.parametrize("method", METHODS)
def test_a_state_starts_a_medium_without_its_closure_and_back(beams, method, trapped):
    """The medium fixes the physics: a trapped state gives a bare medium's chi and no closure, a bare state the closed chi."""
    closed, bare, solve, intensities = _media(beams, trapped)
    trapped_chi, trapped_state = solve(closed, *intensities, method=method)
    bare_chi, bare_state = solve(bare, *intensities, method=method)
    chi, state = solve(bare, *intensities, trapped_state, method=method)
    assert state.trapping is None
    assert _error(chi, bare_chi, bare.chi_zero) <= CLOSURE_CHI_RTOL
    chi, state = solve(closed, *intensities, bare_state, method=method)
    assert state.trapping is not None
    assert _error(chi, trapped_chi, bare.chi_zero) <= CLOSURE_CHI_RTOL
    assert _error(trapped_chi, bare_chi, bare.chi_zero) > 10 * CLOSURE_CHI_RTOL


@needs_cuda
@pytest.mark.parametrize("beams", [1, 2])
def test_device_beams_of_a_trapped_slab_give_the_host_chi_on_the_device(beams, trapped):
    closed, _, solve, intensities = _media(beams, trapped)
    host, _ = solve(closed, *intensities, method="cuda")
    device = [cuda.DeviceArray.from_host(values) for values in intensities]
    chi, _ = solve(closed, *device, method="cuda")
    if beams == 1:
        host, chi = {"D2": host}, {"D2": chi}
    for line, expected in host.items():
        assert isinstance(chi[line], cuda.DeviceArray)
        assert chi[line].dtype == np.complex128
        np.testing.assert_array_equal(np.asarray(chi[line]), np.asarray(expected))
