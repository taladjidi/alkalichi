import contextlib
import dataclasses
import functools
import itertools
import math
import mmap
from typing import Any
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import disk_cache, elimination, native, nonlocal_chi, pumping
from alkalichi.ballistic import plane_grid, radial_grid
from alkalichi.basis import build_basis
from alkalichi.doppler import doppler_mesh, velocity_mesh, velocity_points
from alkalichi.liouvillian import build_superoperators
from alkalichi.nonlocal_chi import (
    CELL_RADIUS,
    chi_map,
    default_transport,
    nonlocal_medium,
)
from alkalichi.pumping import (
    TRAPPED_GROUND_COUNT,
    TRAPPING_POINTS_PER_DECADE,
    TWO_BEAM_LINES,
    WAIST_FOR_RATES,
    _eliminate,
    _ground_reflection,
    _is_table_symmetric,
    _reflection_orbit,
    build_pumping_table,
    build_trapped_table,
    build_two_beam_table,
    build_two_beam_trapped_table,
    interpolate_grid,
    interpolate_rows,
    interpolation_weights,
    pixel_nodes,
    slow_fast_indices,
    table_nodes,
    trapped_slice,
    two_beam_slice,
)
from alkalichi.rates import transit_rate
from alkalichi.susceptibility import (
    collision_rates,
    core_detuning,
    linear_susceptibility,
    susceptibility,
    voigt_target,
)
from alkalichi.table import (
    INTENSITY_MAX,
    build_chi_table,
    doppler_tolerance,
    production_basis,
)
from conftest import (
    CHI_SLACK,
    NATURAL_FRACTION,
    OWNER_DETUNING as DETUNING,
    OWNER_POWER as POWER,
    OWNER_TEMPERATURE as TEMPERATURE,
    OWNER_WAIST as WAIST,
    OWNER_WINDOW_WIDTH as WINDOW_WIDTH,
    gaussian,
    needs_native,
)
from scipy.special import wofz

ISOTOPE_RTOL = (
    1e-14  # relative; readout ratio measured 3.3e-16 (5 classes, 3 nodes, -2 GHz)
)
N_VELOCITY = 5  # Doppler nodes; small for speed, the identities hold at any count
N_SUBLEVELS = 8  # Rb87 ground sublevels: 2 (2I + 1), I = 3/2
N_KEPT = 5  # one per m -> -m orbit: F = 1 m = -1, 0 and F = 2 m = -2, -1, 0
MULTIPLICITY = (2, 1, 2, 2, 1)  # sublevels per kept population: +-m, or m = 0
THERMAL_SUBLEVEL = 1 / 8  # 1/(2(2I + 1)) per ground sublevel (docs/explanation/obe.md)
ASYMMETRY = 1e-10  # relative to max |S|: 100 x native.REFLECTION_RTOL; measured symmetry residual 1.1e-15
WINDOW = 32  # pixels per side of the plane window
WINDOW_CENTRE = (WINDOW - 1) / 2  # pixel index of the window centre
RADIAL_NODES, RADIAL_EXTENT = 256, 25e-3  # radial grid of tests/test_nonlocal_chi.py, m
TIGHT_TOLERANCE = 1e-10  # relative residual of the reduced-against-full solves
DEVIATION_SLACK = 100.0  # max |d delta| / max |delta| over tolerance; measured 25 radial, 0.77 jax (6.9 native with a float64 basis, ac65898)
NATIVE_DEVIATION_FLOOR = 2e-6  # max |d delta| / max |delta| at any tolerance: the float32 Krylov basis (native/cpu/slab_solve.cpp) leaves 2-3e-7 of max |delta| in the population mode, which the exact solution lacks (sum over g 1e-13) and the residual barely sees (2.4e-7 reduced against full at 1e-10, 82-88 % of the error in that mode; 2.5e-7 against a 1e-13 solve at 1e-5, 1e-7 and 1e-10; M3 Max)
REDUCTION_CASES = [
    pytest.param(
        "native",
        marks=needs_native,
    ),
    "jax",
    "radial",
]  # chi_map methods on the plane window, then the radial grid (jax)

CACHED_VELOCITIES = 3  # Doppler classes of the disk-cache tests' tables: small, the round trip holds at any count
CACHED_POINTS_PER_DECADE = 8  # their intensity nodes a decade, likewise
CACHED_WAIST = 1e-3  # m; waist of their own rates, any value other than WAIST_FOR_RATES
COMPILE_EVENT = "/jax/core/compile/backend_compile_duration"  # jax.monitoring event of one XLA backend compile
NEW_SHAPE_TEMPERATURE = 150.0  # C
NEW_SHAPE_DETUNINGS = (
    -3.0e9,
    -4.0e9,
)  # Hz from F2_F3p, the warming table and the new-shape table
NEW_SHAPE_CLASSES = (
    21,
    25,
)  # odd class counts of one power-of-two bucket (32), two shapes
NEW_SHAPE_INTENSITY_DIVISOR = 3.0  # intensity_max / 3: another node count
NEW_SHAPE_TABLE_COMPILES = (
    2  # the two native ffi calls (zero and nodes); none of the rest
)

TRAPPED_NODES = 21  # Chebyshev nodes per rate of the TrappedTable fixture (the default)
SMALL_BATCH_CLASSES = (
    1  # classes per batch: less than one rate pair's, so every pair is a batch
)
BATCH_RTOL = 1e-13  # of max |default|, of 1 for the trace correction; the same arithmetic per class in another batch
TRAPPED_FIELDS = ("generator", "readout", "trace", "decay", "laser", "uptake")
MESH_COUNT_NODES = 3  # Chebyshev nodes per rate: small, the count of mesh decisions does not depend on it
TRAPPED_GRID: dict[str, Any] = {
    "intensity_min": 1e3,
    "intensity_max": 1e6,
    "points_per_decade": 16,
}  # full grid of the TrappedTable tests: 3 decades, every second node on the coarse grid (8 per decade)
FULL_PER_COARSE = (
    2  # full-grid nodes per coarse node in TRAPPED_GRID (16 against 8 per decade)
)
SOME_NODES_SHARE = (
    0.1  # share of the slab-table nodes of the partial-slice test, dimensionless
)
SOME_NODES_RTOL = 1e-13  # partial against whole slice, over each array's largest value: float64 round-off
TRAPPED_NODE_PAIR = (3, 17)  # indices of the rates of the node test
RECORD_SCALE_RATES = [
    (2.5e7, 2.1e8),
    (3.4e7, 2.8e8),
    (1.2e8, 6.4e8),
]  # s^-1; rates over which the chi scale is taken (m1b records)
TRAPPED_CHI_TOLERANCE = 2e-3  # of max |chi - chi(0, 0)|; measured 8.6e-4 coarse-I + 8e-8 Chebyshev (m1c, m1d)
INTERPOLATION_RATES = (
    1e5,
    1e7,
    7.0e8,
    3.4e9,
)  # s^-1; trapping rates of the rate-axis test, off the nodes, up to near TRAPPING_RATE_MAX
INTERPOLATION_CHI_TOLERANCE = 1e-7  # of max |chi - chi(0, 0)|, on the coarse intensities; measured 2.4e-8 with s = ln(1 + R / Gamma), 2.8e-6 with s = R / (R + sqrt(Gamma rate_max)), 9.1e-3 with s = R / (R + Gamma) (rate_max 3.6e9, 2026-12-22)
TRAPPED_NODE_RTOL = 1e-12  # relative; the same builds at the same nodes
BALANCE_RTOL = 1e-9  # relative; excitation against decay of the steady state, roundoff of the elimination
BALANCE_INTENSITY = 1e5  # W/m^2
BALANCE_LOCAL_RATE = (
    1e6  # s^-1; Gamma_loc of the second balance case (Gamma_loc / Gamma = 0.026)
)
TRANSIT_WAIST = 2.23e-3  # m; Sagle beam waist of the chi probe

GAMMA = 2 * np.pi * 6e6  # rad/s; decay rate of the three-level model (D1 line scale)
BRANCH = 1e-3  # dimensionless; fraction of the excited decay into the dark ground state
THREE_LEVEL_RABI = (1.0, 10.0)  # Rabi frequency over GAMMA, resonant
N_LEVELS = 3  # g1, g2 (dark sink), e
LEVEL_G1, LEVEL_G2, LEVEL_E = 0, 1, 2  # level indices of the three-level model
LINDBLAD_ANTICOMMUTATOR = (
    0.5  # dimensionless; coefficient of {c^dagger c, rho} in the Lindblad dissipator
)
SINK_SLOW = [
    0,
    4,
]  # vec(rho) indices of the populations of g1 and g2 (row-major, 3 levels)
THREE_LEVEL_TRACE = np.eye(N_LEVELS).reshape(-1)  # ones on the three populations

TWO_BEAM_DETUNINGS = (-3.6423e9, 2.5036e9)  # Hz, D2 and D1; working point 2026-12-28
TWO_BEAM_COARSE = {
    "fluid_range": (1e3, 1e6),
    "defect_range": (1e3, 1e5),
    "points_per_decade": 1,
    "n_velocity": 3,
}  # a small two-beam table: 5 x 4 nodes, for what holds on any grid
NEAR_POLE_TABLE = {
    "temperature": 393.15,
    "fluid_detuning": -1.5e9,
    "defect_detuning": 1.5e9,
    "fluid_range": (1e4, 1e6),
    "defect_range": (1e5, 3e7),
    "n_velocity": 9,
}  # K, Hz, W/m^2: a slaved block nearly singular, at the top intensities of the default grid
SCRATCH_TEST_BYTES = 1024  # bytes; SCRATCH_MIN_BYTES of the file-backed build test
CHUNKED_CLASSES = 9  # velocity classes of the block-build tests
CHUNKED_BLOCK = 4  # classes per factor block there: blocks of 4, 4 and 1
CHUNKED_BUFFER = 2  # classes per write of the change there: 4 writes and a rest of 1
MIXED_GROWTH_LIMIT = 0.0  # s^-1; GROWTH_RATE_LIMIT of the block test of plain: about the median growth of its grid (the trace mode's roundoff, 4e-9 at most), so plain has both values
TWO_BEAM_RATES = np.array(
    [[[0.0, 3e7, 1e8], [0.0, 8e7, 1e6]], [[0.0, 1e7, 2e6], [0.0, 2e7, 4e7]]]
)  # s^-1; line, ground F, annulus: none, about the closed rates of the working point, uneven ones
TWO_BEAM_RADII = np.array([0.0, 1e-3, 3e-3])  # m; annuli of TWO_BEAM_RATES
TWO_BEAM_CHI_TOLERANCE = 1e-3  # of max |chi - chi(0)| over the rates; the accepted error of the table (2026-12-28)
BOUNDING_RTOL = 1e-12  # of each readout's largest value; measured 6.2e-15, and 5.3e-5 / 2.0e-5 on the decays of D2 / D1 when dark_decay keeps the N of the dark pair (2026-12-28)
DARK_BALANCE_RTOL = 1e-3  # of the largest decay; the same table error
SIMPLEX_RTOL = 1e-12  # of the largest generator entry: float64 round-off
WITHOUT_LIBRARY_RTOL = 1e-6  # of max |table|: float32 storage and the least squares for K, through two eliminations

BASIS = production_basis()
SUP = build_superoperators(BASIS)
RATES = collision_rates(BASIS, "D2", TEMPERATURE, WAIST)
TRANSIT = float(RATES.transit)
MESH = tuple(jnp.asarray(a) for a in doppler_mesh(N_VELOCITY))
DELTA = core_detuning(BASIS, DETUNING)
TABLE = build_pumping_table(
    TEMPERATURE,
    DETUNING,
    local_rate=TRANSIT,
    intensity_min=1e3,
    intensity_max=1e5,
    points_per_decade=1,
    n_velocity=N_VELOCITY,
)
CONSERVING = build_pumping_table(
    TEMPERATURE,
    DETUNING,
    intensity_min=1e3,
    intensity_max=1e5,
    points_per_decade=1,
    n_velocity=N_VELOCITY,
)
CONSERVING_FULL = build_pumping_table(
    TEMPERATURE,
    DETUNING,
    intensity_min=1e3,
    intensity_max=1e5,
    points_per_decade=1,
    n_velocity=N_VELOCITY,
    use_reflection=False,
)


def _local_chi(table, node):
    """Tier-2 chi with no transport: p_j = -S_j^-1 s per class."""
    populations = np.linalg.solve(
        table.generator[node],
        -np.broadcast_to(table.source, (table.n_velocity, table.source.size))[
            ..., None
        ],
    )[..., 0]
    readout = np.einsum("vg,vg->v", table.readout[node], populations)
    trace = np.einsum("vg,vg->v", table.trace[node], populations)
    return np.sum(readout / trace)


TRAPPING_RATE = 1e6  # s^-1; fixed R_trap of the tier-2 check


@pytest.mark.parametrize("node", [1, 3])
def test_trapping_rate_reproduces_tier1(node):
    """A fixed R_trap passed through rates= enters tier 2 as in tier 1."""
    rates = RATES._replace(trapping=TRAPPING_RATE)
    table = build_pumping_table(
        TEMPERATURE,
        DETUNING,
        local_rate=TRANSIT,
        rates=rates,
        intensity_min=1e3,
        intensity_max=1e5,
        points_per_decade=1,
        n_velocity=N_VELOCITY,
    )
    intensity = float(table.intensities[node])
    expected = complex(
        susceptibility(
            intensity,
            basis=BASIS,
            sup=SUP,
            line="D2",
            delta=DELTA,
            rates=rates,
            mesh=MESH,
        )
    )
    assert _local_chi(table, node) == pytest.approx(expected, rel=1e-12)
    assert _local_chi(table, node) != pytest.approx(_local_chi(TABLE, node), rel=1e-6)


@pytest.mark.parametrize("node", [1, 3])
def test_local_populations_reproduce_tier1(node):
    intensity = float(TABLE.intensities[node])
    expected = complex(
        susceptibility(
            intensity,
            basis=BASIS,
            sup=SUP,
            line="D2",
            delta=DELTA,
            rates=RATES,
            mesh=MESH,
        )
    )
    assert _local_chi(TABLE, node) == pytest.approx(expected, rel=1e-12)


def test_isotope_fraction_scales_the_readout_only():
    """The fraction eta scales chi (the readout); pumping and R_SE, set by N_Rb, are unchanged."""
    rates = collision_rates(
        BASIS, "D2", TEMPERATURE, WAIST, isotope_fraction=NATURAL_FRACTION
    )
    natural = build_pumping_table(
        TEMPERATURE,
        DETUNING,
        local_rate=TRANSIT,
        rates=rates,
        intensity_min=1e3,
        intensity_max=1e5,
        points_per_decade=1,
        n_velocity=N_VELOCITY,
    )
    np.testing.assert_array_equal(natural.generator, TABLE.generator)
    np.testing.assert_array_equal(natural.trace, TABLE.trace)
    assert natural.spin_exchange_rate == TABLE.spin_exchange_rate
    np.testing.assert_allclose(
        natural.readout, NATURAL_FRACTION * TABLE.readout, rtol=ISOTOPE_RTOL, atol=0
    )


def test_zero_node_readout_is_linear_susceptibility():
    expected = complex(
        linear_susceptibility(
            basis=BASIS, sup=SUP, line="D2", delta=DELTA, rates=RATES, mesh=MESH
        )
    )
    assert complex(np.sum(TABLE.readout[0] @ TABLE.thermal)) == pytest.approx(
        expected, rel=1e-12
    )


NEAR_RESONANCE = (
    -0.25e9
)  # Hz from F2_F3p; the default mesh is graded here (119 classes, trapezoid 1407)
LOOSE_VELOCITY = 74  # classes of the default pumping mesh there; measured 2026-12-23
HERMITE_DETUNING, HERMITE_INTENSITY = 3e9, 1e8  # Hz from F2_F3p, W/m^2
HERMITE_VELOCITY = 5  # classes kept there, 15 at the tolerance; error measured 2.9e-10, 4e-7 of the contrast
HERMITE_REFERENCE = 401  # uniform classes; 15 graded ones agree to 7e-12 in chi
REFERENCE_VELOCITY = (
    8001  # converged trapezoid; agrees with 6001 nodes to 2.7e-15 in chi
)


def test_default_mesh_near_resonance():
    """The default table near resonance carries a graded mesh smaller than velocity_mesh's.

    Its I = 0 readout is the closed-form Voigt sum chi(0) = i sqrt(pi) / (k u) sum_r a_r
    w((c_r + i gamma_perp) / (k u)), w the Faddeeva function, and its tier-2 chi is the
    converged tier-1 chi at every node up to INTENSITY_MAX, both within MESH_CONTRAST_SHARE of
    the largest |chi(I) - chi(0)|.
    """
    if not native.available():
        pytest.skip(f"{REFERENCE_VELOCITY} classes need the native pole table")
    else:
        grid = {
            "intensity_min": 1e5,
            "intensity_max": INTENSITY_MAX,
            "points_per_decade": 1,
        }
        table = build_pumping_table(
            TEMPERATURE, NEAR_RESONANCE, local_rate=TRANSIT, rates=RATES, **grid
        )
        tolerance = doppler_tolerance(BASIS.wavelength["D2"])
        target = voigt_target(
            BASIS, "D2", RATES, core_detuning(BASIS, NEAR_RESONANCE), tolerance
        )
        assert table.n_velocity == table.velocities.size == LOOSE_VELOCITY
        assert (
            LOOSE_VELOCITY < velocity_mesh([target])[0].size < velocity_points(*target)
        )
        ku = target.doppler_width
        voigt = (
            1j
            * math.sqrt(math.pi)
            / ku
            * np.sum(
                target.amplitudes * wofz((target.centres + 1j * target.gamma_perp) / ku)
            )
        )
        reference = build_chi_table(
            TEMPERATURE,
            WAIST,
            NEAR_RESONANCE,
            rates=RATES,
            n_velocity=REFERENCE_VELOCITY,
            **grid,
        )
        tier1 = np.concatenate([[reference.chi_zero], reference.chi])
        tier2 = [_local_chi(table, node) for node in range(table.intensities.size)]
        allowed = pumping.MESH_CONTRAST_SHARE * np.max(np.abs(tier1 - tier1[0]))
        assert allowed > tolerance
        assert abs(np.sum(table.readout[0] @ table.thermal) - voigt) <= allowed
        assert np.max(np.abs(np.array(tier2) - tier1)) <= allowed


def _hermite_table(**mesh):
    """The table of the +3 GHz case, up to an intensity where chi(I) refuses the Gauss-Hermite rule at the tolerance."""
    return build_pumping_table(
        TEMPERATURE,
        HERMITE_DETUNING,
        local_rate=TRANSIT,
        rates=RATES,
        intensity_max=HERMITE_INTENSITY,
        **mesh,
    )


@needs_native
def test_default_mesh_keeps_the_hermite_rule_within_the_share(monkeypatch):
    """A Gauss-Hermite rule that misses the tolerance on chi(I) is kept while within MESH_CONTRAST_SHARE."""
    table, reference = _hermite_table(), _hermite_table(n_velocity=HERMITE_REFERENCE)
    chi, converged = (
        np.array([_local_chi(t, node) for node in range(t.intensities.size)])
        for t in (table, reference)
    )
    error = np.max(np.abs(chi - converged))
    contrast = np.max(np.abs(converged - converged[0]))
    assert table.n_velocity == HERMITE_VELOCITY
    assert doppler_tolerance(BASIS.wavelength["D2"]) < error
    assert error <= pumping.MESH_CONTRAST_SHARE * contrast
    monkeypatch.setattr(pumping, "MESH_CONTRAST_SHARE", 0.0)
    assert _hermite_table().n_velocity > HERMITE_VELOCITY


def test_generator_conserves_ground_population_without_local_rate():
    # The total of every sublevel is 1^T orbit p: weight each kept row by its multiplicity.
    column_sums = CONSERVING.orbit.sum(axis=0) @ CONSERVING.generator
    assert np.abs(column_sums).max() <= 1e-13 * np.abs(CONSERVING.generator).max()
    np.testing.assert_allclose(
        CONSERVING.generator[0] @ CONSERVING.thermal, 0.0, atol=1e-9
    )
    np.testing.assert_array_equal(CONSERVING.source, 0.0)


def test_table_metadata():
    assert TABLE.intensities[0] == 0.0
    np.testing.assert_allclose(TABLE.intensities[1:], [1e3, 1e4, 1e5])
    assert TABLE.generator.shape == (4, N_VELOCITY, N_KEPT, N_KEPT)
    assert TABLE.orbit.shape == (N_SUBLEVELS, N_KEPT)
    assert (TABLE.orbit @ TABLE.thermal).sum() == pytest.approx(1.0)
    assert TABLE.speed == pytest.approx(
        float(RATES.doppler_width) * BASIS.wavelength["D2"] / (2 * np.pi), rel=1e-12
    )
    assert TABLE.spin_exchange_rate == pytest.approx(float(RATES.ground_relaxation))


def test_interpolation_weights():
    nodes = TABLE.intensities
    index, weight = interpolation_weights(
        nodes, jnp.array([-1.0, 0.0, 500.0, 1e3, 1e4 * np.sqrt(10), 1e7])
    )
    np.testing.assert_array_equal(index, [0, 0, 0, 1, 2, 2])
    np.testing.assert_allclose(weight, [0.0, 0.0, 0.5, 0.0, 0.5, 1.0], atol=1e-14)
    values = interpolate_rows(nodes, index, weight)
    np.testing.assert_allclose(np.asarray(values)[[1, 2, 5]], [0.0, 500.0, 1e5])


def test_interpolation_weight_gradient_is_finite():
    """The slope d weight / d I is 1 / I_1 on the linear first interval, not the NaN of a 0/0 log."""
    nodes = TABLE.intensities
    slope = jax.vmap(jax.grad(lambda i: interpolation_weights(nodes, i)[1]))(
        jnp.array([0.0, 500.0, 2e3])
    )
    # At I = 0 exactly the clip to [0, I_max] halves the slope (JAX tie rule), still finite.
    np.testing.assert_allclose(
        slope, [0.5e-3, 1e-3, 1 / (2e3 * np.log(10.0))], rtol=1e-12
    )


@pytest.mark.parametrize("cell", [(0.0, DETUNING), (TEMPERATURE, np.inf)])
def test_build_rejects_bad_cell(cell):
    with pytest.raises(ValueError, match="finite temperature > 0"):
        build_pumping_table(*cell, n_velocity=3)


def test_build_rejects_bad_nodes():
    with pytest.raises(ValueError, match="intensity_min"):
        build_pumping_table(
            TEMPERATURE, DETUNING, intensity_min=10.0, intensity_max=1.0, n_velocity=3
        )


@pytest.mark.parametrize("trapping", [-TRAPPING_RATE, math.nan])
def test_pumping_table_rejects_bad_trapping_rate(trapping):
    rates = RATES._replace(trapping=trapping)
    with pytest.raises(ValueError, match="negative radiation-trapping rate"):
        build_pumping_table(TEMPERATURE, DETUNING, rates=rates)


def test_slow_fast_rejects_fast_thermal_source():
    thermal = np.asarray(SUP.thermal).copy()
    slow, fast = slow_fast_indices(BASIS, SUP)
    assert slow.size == 8
    assert slow.size + fast.size == thermal.size
    thermal[fast[0]] = 1.0
    with pytest.raises(ValueError, match="ground populations only"):
        slow_fast_indices(BASIS, dataclasses.replace(SUP, thermal=thermal))


def test_production_table_keeps_one_population_per_mirror_pair():
    np.testing.assert_array_equal(CONSERVING.orbit.sum(axis=0), MULTIPLICITY)
    np.testing.assert_array_equal(CONSERVING.orbit.sum(axis=1), np.ones(N_SUBLEVELS))
    np.testing.assert_allclose(
        CONSERVING.orbit @ CONSERVING.thermal, THERMAL_SUBLEVEL, rtol=1e-14
    )
    assert CONSERVING_FULL.generator.shape[-2:] == (N_SUBLEVELS, N_SUBLEVELS)
    np.testing.assert_array_equal(CONSERVING_FULL.orbit, np.eye(N_SUBLEVELS))


def test_reflection_symmetry_holds_and_a_broken_table_keeps_every_population():
    slow, _ = slow_fast_indices(BASIS, SUP)
    p = _ground_reflection(BASIS, slow)
    assert p is not None
    full = CONSERVING_FULL
    arrays = (full.generator, full.readout, full.trace, full.thermal)
    assert _is_table_symmetric(p, *arrays)
    broken = full.generator.copy()
    broken[-1, 0, 0, 1] += ASYMMETRY * np.abs(broken).max()
    assert not _is_table_symmetric(p, broken, *arrays[1:])
    reps, orbit = _reflection_orbit(p, broken, *arrays[1:])
    np.testing.assert_array_equal(reps, np.arange(N_SUBLEVELS))
    np.testing.assert_array_equal(orbit, np.eye(N_SUBLEVELS))


def test_basis_without_sublevels_is_not_reduced():
    hyperfine = build_basis("Rb87", ("D2",), "hyperfine")
    table = build_pumping_table(
        TEMPERATURE,
        DETUNING,
        basis=hyperfine,
        intensity_min=1e3,
        intensity_max=1e4,
        points_per_decade=1,
        n_velocity=N_VELOCITY,
    )
    assert _ground_reflection(hyperfine, np.asarray(hyperfine.ground)) is None
    np.testing.assert_array_equal(table.orbit, np.eye(table.thermal.size))


def _reduction_grid(case):
    """Grid, intensity and chi_map method of a case: the plane window of a method, or "radial"."""
    if case == "radial":
        grid = radial_grid(RADIAL_NODES, RADIAL_EXTENT)
        return grid, gaussian(grid.r, POWER, WAIST), "jax"  # float64: no basis floor
    else:
        x = (np.arange(WINDOW) - WINDOW_CENTRE) * (WINDOW_WIDTH / WINDOW)
        intensity = gaussian(np.hypot(x[:, None], x[None, :]), POWER, WAIST)
        return plane_grid(x, x, CELL_RADIUS), intensity, case


def _slab(grid, table, intensity, method):
    """chi, deviation and chi_zero of one slab solved at TIGHT_TOLERANCE."""
    medium = nonlocal_medium(grid, table, default_transport(table))
    chi, state = chi_map(medium, intensity, tolerance=TIGHT_TOLERANCE, method=method)
    return np.asarray(chi), np.asarray(state.deviation), medium.chi_zero


@pytest.mark.parametrize("case", REDUCTION_CASES)
def test_reduced_table_gives_the_full_chi_and_populations(case):
    grid, intensity, method = _reduction_grid(case)
    chi, deviation, chi_zero = _slab(grid, CONSERVING, intensity, method)
    full_chi, full_deviation, _ = _slab(grid, CONSERVING_FULL, intensity, method)
    chi_error = np.abs(chi - full_chi).max() / np.abs(full_chi - chi_zero).max()
    assert chi_error <= CHI_SLACK * TIGHT_TOLERANCE
    sublevels = np.einsum("sg,vg...->vs...", CONSERVING.orbit, deviation)
    deviation_error = (
        np.abs(sublevels - full_deviation).max() / np.abs(full_deviation).max()
    )
    assert deviation_error <= max(
        DEVIATION_SLACK * TIGHT_TOLERANCE,
        NATIVE_DEVIATION_FLOOR if case == "native" else 0.0,
    )


def test_conserving_trace_is_one_per_population_summed_over_mirror_pairs():
    trace = np.asarray(CONSERVING.trace)
    assert trace.shape[-1] == N_KEPT
    np.testing.assert_allclose(
        trace, np.broadcast_to(MULTIPLICITY, trace.shape), rtol=0, atol=1e-12
    )


def _three_level_lindblad(omega, delta, branch):
    """Row-major vec(rho) generator of g1 -> e driven, e -> g1 at (1 - b) Gamma and e -> g2 (dark) at b Gamma."""
    eye = np.eye(N_LEVELS)
    h = np.zeros((N_LEVELS, N_LEVELS), complex)
    h[LEVEL_E, LEVEL_E] = -delta
    h[LEVEL_E, LEVEL_G1] = h[LEVEL_G1, LEVEL_E] = omega / 2
    ops = [
        np.sqrt((1 - branch) * GAMMA) * np.outer(eye[LEVEL_G1], eye[LEVEL_E]),
        np.sqrt(branch * GAMMA) * np.outer(eye[LEVEL_G2], eye[LEVEL_E]),
    ]
    liouvillian = -1j * (np.kron(h, eye) - np.kron(eye, h.T))
    for op in ops:
        number = op.conj().T @ op
        liouvillian += (
            np.kron(op, op.conj())
            - LINDBLAD_ANTICOMMUTATOR * np.kron(number, eye)
            - LINDBLAD_ANTICOMMUTATOR * np.kron(eye, number.T)
        )
    return liouvillian


@pytest.mark.parametrize("rabi_over_gamma", THREE_LEVEL_RABI)
def test_slaving_of_a_leaky_three_level_atom(rabi_over_gamma):
    omega = rabi_over_gamma * GAMMA
    liouvillian = _three_level_lindblad(omega, 0.0, BRANCH)
    slow = np.array(SINK_SLOW)
    fast = np.setdiff1d(np.arange(N_LEVELS**2), slow)
    generator, (trace,) = _eliminate(
        jnp.asarray(liouvillian), (jnp.asarray(THREE_LEVEL_TRACE),), slow, fast
    )
    generator, trace = np.asarray(generator), np.asarray(trace)
    rho_ee = (omega**2 / 4) / (GAMMA**2 / 4 + omega**2 / 2)
    rates = np.linalg.eigvals(generator)
    leak = rates[np.argmax(np.abs(rates))]
    np.testing.assert_allclose(leak.real, -BRANCH * GAMMA * rho_ee, rtol=BRANCH)
    np.testing.assert_allclose(trace, [1, 1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        trace @ generator, 0, rtol=0, atol=1e-12 * np.abs(generator).max()
    )


@pytest.fixture(scope="module")
def trapped():
    """TrappedTable at 150 C, -2 GHz on a 3-decade grid, with the default 21 rate nodes."""
    return build_trapped_table(
        TEMPERATURE, DETUNING, count=TRAPPED_NODES, **TRAPPED_GRID
    )


def _direct_build(trapped, pair, points_per_decade):
    """build_pumping_table of the trapped table's grid edges at trapping rates pair, on its own default mesh (the trapped table's)."""
    rates = collision_rates(production_basis(), "D2", TEMPERATURE, 1.0)
    grid = dict(TRAPPED_GRID, points_per_decade=points_per_decade)
    return build_pumping_table(
        TEMPERATURE,
        DETUNING,
        rates=rates._replace(trapping=jnp.asarray(pair)),
        **grid,
    )


def test_trapping_rate_nodes_needs_two_nodes():
    with pytest.raises(ValueError, match="at least 2 rate nodes"):
        pumping.trapping_rate_nodes(1.0, 1.0, 1)


def test_trapped_table_sizes_the_mesh_once():
    with mock.patch.object(
        pumping, "_velocity_mesh", wraps=pumping._velocity_mesh
    ) as sized:
        build_trapped_table(
            TEMPERATURE, DETUNING, count=MESH_COUNT_NODES, **TRAPPED_GRID
        )
    assert sized.call_count == 1


def test_trapped_table_fields_are_contiguous():
    """The contraction reads the tables at every closure evaluation: no copy when contiguous."""
    trapped = build_trapped_table(
        TEMPERATURE, DETUNING, count=MESH_COUNT_NODES, **TRAPPED_GRID
    )
    for name in ("intensities", "rates", *TRAPPED_FIELDS):
        assert getattr(trapped, name).flags.c_contiguous, name


def test_trapped_table_does_not_depend_on_the_batches(monkeypatch):
    """One rate pair per batch or several: the same table."""
    kwargs = {"count": MESH_COUNT_NODES, "n_velocity": N_VELOCITY, **TRAPPED_GRID}
    default = build_trapped_table(TEMPERATURE, DETUNING, **kwargs)
    monkeypatch.setattr(pumping, "TRAPPING_BATCH_CLASSES", SMALL_BATCH_CLASSES)
    small = build_trapped_table(TEMPERATURE, DETUNING, **kwargs)
    for name in TRAPPED_FIELDS:
        want = getattr(default, name)
        # the trace is 1 at local_rate 0: its correction is round-off
        scale = 1.0 if name == "trace" else np.abs(want).max()
        np.testing.assert_allclose(
            getattr(small, name), want, rtol=0, atol=BATCH_RTOL * scale
        )


def test_trapped_table_needs_the_optical_split(monkeypatch):
    monkeypatch.setattr(pumping.elimination, "fast_split", lambda *_, **__: None)
    with pytest.raises(ValueError, match="needs the optical split"):
        _trapped_split_of(np.eye(N_KEPT))


def test_trapped_split_must_reduce_like_the_table():
    with pytest.raises(ValueError, match="reduce differently from the R = 0 table"):
        _trapped_split_of(np.eye(N_SUBLEVELS))


def _trapped_split_of(orbit):
    """_trapped_split of the production basis at zero trapping, for a table of this orbit."""
    basis = production_basis()
    rates = collision_rates(basis, "D2", TEMPERATURE, WAIST_FOR_RATES)
    at_zero = rates._replace(trapping=jnp.zeros(2))
    return pumping._trapped_split(basis, "D2", at_zero, orbit, reduce=True)


def _probe_chi(generator, readout, trace, thermal, transit):
    """Chi at the nodes of ground relaxation `transit` to thermal (m1b chi_probe), summed over classes."""
    identity = np.eye(thermal.size)
    sigma = np.linalg.solve(
        generator - transit * identity,
        -transit * np.broadcast_to(thermal, generator.shape[:-1])[..., None],
    )[..., 0]
    return np.sum(np.sum(readout * sigma, -1) / np.sum(trace * sigma, -1), -1)


def _whole_slice(trapped, rates):
    """(generator, readout, trace) of trapped_slice at every node, each (n_nodes, n_r, ...)."""
    shape = (trapped.table.intensities.size, np.shape(rates)[1])
    found = trapped_slice(
        trapped, rates, table_nodes(trapped, np.ones(shape, dtype=bool))
    )
    return (
        found.generator.reshape(*shape, *found.generator.shape[1:]),
        found.readouts[0],
        found.trace,
    )


def test_trapped_slice_at_zero_rate_is_the_table(trapped):
    generator, readout, trace = _whole_slice(trapped, np.zeros((2, 3)))
    table = trapped.table
    assert np.array_equal(
        generator, np.broadcast_to(table.generator[:, None], generator.shape)
    )
    assert np.array_equal(
        readout, np.broadcast_to(table.readout[:, None], readout.shape)
    )
    assert np.array_equal(trace, np.broadcast_to(table.trace[:, None], trace.shape))


def test_trapped_slice_at_some_nodes_is_the_whole_slice(trapped):
    """A random tenth of the nodes: the whole slice's values there, 0 at the others."""
    rates = trapped.rates[np.array([TRAPPED_NODE_PAIR, TRAPPED_NODE_PAIR[::-1]])]
    shape = (trapped.table.intensities.size, rates.shape[1])
    used = np.random.default_rng(0).random(shape) < SOME_NODES_SHARE
    every = table_nodes(trapped, np.ones(shape, dtype=bool))
    whole = trapped_slice(trapped, rates, every)
    some = trapped_slice(trapped, rates, table_nodes(trapped, used))
    np.testing.assert_allclose(
        some.generator,
        whole.generator[used.ravel()],
        rtol=0,
        atol=SOME_NODES_RTOL * np.max(np.abs(whole.generator)),
    )
    for got, want in zip(
        (*some.readouts, some.trace), (*whole.readouts, whole.trace), strict=True
    ):
        np.testing.assert_allclose(
            got[used],
            want[used],
            rtol=0,
            atol=SOME_NODES_RTOL * np.max(np.abs(want)),
        )
    assert np.all(some.readouts[:, ~used] == 0)
    assert np.all(some.trace[~used] == 0)


def _slice_case(trapped):
    """Two sets of rates of the node test and the TableNodes of a random tenth of the slab table."""
    rates = trapped.rates[np.array([TRAPPED_NODE_PAIR, TRAPPED_NODE_PAIR[::-1]])]
    shape = (trapped.table.intensities.size, rates.shape[1])
    used = np.random.default_rng(0).random(shape) < SOME_NODES_SHARE
    return rates, rates[::-1], table_nodes(trapped, used)


@needs_native
def test_trapped_slice_without_the_library_is_the_native_one(trapped, monkeypatch):
    rates, _, nodes = _slice_case(trapped)
    with_library = trapped_slice(trapped, rates, nodes)
    monkeypatch.setattr(native, "available", lambda: False)
    without = trapped_slice(trapped, rates, nodes)
    for got, want in zip(without, with_library, strict=True):
        np.testing.assert_allclose(
            got, want, rtol=0, atol=SOME_NODES_RTOL * np.max(np.abs(want))
        )


def test_trapped_slice_overwrites_its_tables(trapped):
    first, second, nodes = _slice_case(trapped)
    into = trapped_slice(trapped, first, nodes)
    found = trapped_slice(trapped, second, nodes, into)
    assert found is into
    for got, want in zip(found, trapped_slice(trapped, second, nodes), strict=True):
        np.testing.assert_array_equal(got, want)


def test_trapped_slice_pumps_the_uptake(trapped):
    rates, _, nodes = _slice_case(trapped)
    _, _, uptake, pumped = trapped_slice(trapped, rates, nodes).readouts
    at = (nodes.intensity, nodes.radius)
    first, second = rates[:, nodes.radius][:, :, None, None]
    np.testing.assert_allclose(
        pumped[at],
        first * uptake[at].real + 1j * second * uptake[at].imag,
        rtol=SOME_NODES_RTOL,
    )


def _on_coarse(count):
    """Indices of the coarse-grid nodes in a full grid of `count` intensities (zero first)."""
    return np.concatenate([[0], 1 + np.arange(0, count - 1, FULL_PER_COARSE)])


def test_trapped_slice_at_nodes_is_the_direct_build(trapped):
    pair = [trapped.rates[i] for i in TRAPPED_NODE_PAIR]
    direct = _direct_build(trapped, pair, TRAPPING_POINTS_PER_DECADE)
    generator, readout, trace = _whole_slice(trapped, np.array(pair)[:, None])
    on_coarse = _on_coarse(trapped.table.intensities.size)
    generator, readout, trace = (a[on_coarse] for a in (generator, readout, trace))
    for got, want in (
        (generator[:, 0], direct.generator),
        (readout[:, 0], direct.readout),
        (trace[:, 0], direct.trace),
    ):
        scale = np.max(np.abs(want))
        np.testing.assert_allclose(
            got, want, rtol=TRAPPED_NODE_RTOL, atol=TRAPPED_NODE_RTOL * scale
        )


def test_trapped_slice_between_nodes(trapped):
    basis = production_basis()
    transit = float(transit_rate(TEMPERATURE, basis.mass, TRANSIT_WAIST))
    thermal = trapped.table.thermal
    zero = _direct_build(trapped, [0.0, 0.0], TRAPPED_GRID["points_per_decade"])
    chi0 = _probe_chi(zero.generator, zero.readout, zero.trace, thermal, transit)[0]
    direct = {
        pair: _direct_build(trapped, list(pair), TRAPPED_GRID["points_per_decade"])
        for pair in RECORD_SCALE_RATES
    }
    exact = {
        pair: _probe_chi(t.generator, t.readout, t.trace, thermal, transit)
        for pair, t in direct.items()
    }
    scale = max(np.max(np.abs(chi - chi0)) for chi in exact.values())
    for pair, chi in exact.items():
        got = _whole_slice(trapped, np.array(pair)[:, None])
        approx = _probe_chi(*(np.asarray(a)[:, 0] for a in got), thermal, transit)
        assert np.max(np.abs(approx - chi)) <= TRAPPED_CHI_TOLERANCE * scale


def test_trapped_slice_interpolates_the_rates(trapped):
    basis = production_basis()
    transit = float(transit_rate(TEMPERATURE, basis.mass, TRANSIT_WAIST))
    thermal = trapped.table.thermal
    on_coarse = _on_coarse(trapped.table.intensities.size)
    zero = _direct_build(trapped, [0.0, 0.0], TRAPPING_POINTS_PER_DECADE)
    chi0 = _probe_chi(zero.generator, zero.readout, zero.trace, thermal, transit)
    errors, changes = [], []
    for pair in itertools.product(INTERPOLATION_RATES, repeat=TRAPPED_GROUND_COUNT):
        direct = _direct_build(trapped, list(pair), TRAPPING_POINTS_PER_DECADE)
        chi = _probe_chi(
            direct.generator, direct.readout, direct.trace, thermal, transit
        )
        got = _whole_slice(trapped, np.array(pair)[:, None])
        approx = _probe_chi(
            *(np.asarray(a)[on_coarse, 0] for a in got), thermal, transit
        )
        errors.append(np.max(np.abs(approx - chi)))
        changes.append(np.max(np.abs(chi - chi0)))
    error = max(errors) / max(changes)
    assert error <= INTERPOLATION_CHI_TOLERANCE, error


@pytest.fixture(scope="module")
def two_beam_trapped():
    """TwoBeamTrappedTable at the two-beam working point on the default intensity grid."""
    return build_two_beam_trapped_table(
        TEMPERATURE, *TWO_BEAM_DETUNINGS, n_velocity=N_VELOCITY, cache=False
    )


@needs_native
def test_two_beam_table_is_the_same_built_in_class_blocks(monkeypatch):
    """Blocks of 4, 4 and 1 of 9 classes give the bits of one block."""
    settings = {**TWO_BEAM_COARSE, "n_velocity": CHUNKED_CLASSES, "cache": False}
    whole = build_two_beam_table(TEMPERATURE, *TWO_BEAM_DETUNINGS, **settings)
    monkeypatch.setattr(elimination, "PACKED_CLASSES", CHUNKED_BLOCK)
    found = build_two_beam_table(TEMPERATURE, *TWO_BEAM_DETUNINGS, **settings)
    assert np.array_equal(found.generator, whole.generator)
    assert np.array_equal(found.trace, whole.trace)
    for line in TWO_BEAM_LINES:
        assert np.array_equal(found.readout[line], whole.readout[line])


@needs_native
def test_two_beam_change_is_the_same_built_in_class_blocks(monkeypatch):
    """Factor blocks of 4 classes and change buffers of 2 give the same change and plain."""
    settings = {**TWO_BEAM_COARSE, "n_velocity": CHUNKED_CLASSES, "cache": False}
    whole = build_two_beam_trapped_table(TEMPERATURE, *TWO_BEAM_DETUNINGS, **settings)
    monkeypatch.setattr(elimination, "PACKED_CLASSES", CHUNKED_BLOCK)
    monkeypatch.setattr(pumping, "CHANGE_BUFFER_CLASSES", CHUNKED_BUFFER)
    found = build_two_beam_trapped_table(TEMPERATURE, *TWO_BEAM_DETUNINGS, **settings)
    assert np.array_equal(found.change, whole.change)
    assert np.array_equal(found.plain, whole.plain)


@needs_native
def test_two_beam_plain_is_the_same_built_in_class_blocks(monkeypatch):
    """Blocks of 4, 4 and 1 of 9 classes place a mixed plain as one block does."""
    kept = mock.Mock(wraps=pumping._kept_plain)
    monkeypatch.setattr(pumping, "_kept_plain", kept)
    settings = {**TWO_BEAM_COARSE, "n_velocity": CHUNKED_CLASSES, "cache": False}
    build_two_beam_trapped_table(TEMPERATURE, *TWO_BEAM_DETUNINGS, **settings)
    arguments = kept.call_args.args
    monkeypatch.undo()
    monkeypatch.setattr(pumping, "GROWTH_RATE_LIMIT", MIXED_GROWTH_LIMIT)
    whole = pumping._kept_plain(*arguments)
    monkeypatch.setattr(elimination, "PACKED_CLASSES", CHUNKED_BLOCK)
    assert whole.any() and not whole.all()
    assert np.array_equal(pumping._kept_plain(*arguments), whole)


def _recorded_empty(empty, made: list, shape, dtype) -> np.ndarray:
    """empty(shape, dtype), appended to made."""
    made.append(empty(shape, dtype))
    return made[-1]


def _two_beam_arrays(trapped) -> tuple[np.ndarray, ...]:
    """The arrays of a TwoBeamTrappedTable that a build writes."""
    table = trapped.table
    readouts = (table.readout[line] for line in TWO_BEAM_LINES)
    return (
        table.generator,
        table.trace,
        *readouts,
        trapped.change,
        trapped.zero,
        trapped.plain,
    )


@needs_native
def test_cached_two_beam_build_is_file_backed(tmp_path, monkeypatch):
    """A cached build uses scratch files, returns the stored maps and has the in-memory bits."""
    monkeypatch.setenv(disk_cache.CACHE_ENV, "")
    memory = build_two_beam_trapped_table(
        TEMPERATURE, *TWO_BEAM_DETUNINGS, **TWO_BEAM_COARSE, cache=False
    )
    monkeypatch.setenv(disk_cache.CACHE_ENV, str(tmp_path / "tables"))
    monkeypatch.setattr(disk_cache, "SCRATCH_MIN_BYTES", SCRATCH_TEST_BYTES)
    made: list[np.ndarray] = []
    spy = functools.partial(_recorded_empty, disk_cache.empty, made)
    monkeypatch.setattr(disk_cache, "empty", spy)
    pumping._cached_two_beam_table.cache_clear()
    found = build_two_beam_trapped_table(
        TEMPERATURE, *TWO_BEAM_DETUNINGS, **TWO_BEAM_COARSE
    )
    pumping._cached_two_beam_table.cache_clear()
    scratch = [a for a in made if isinstance(a.base, np.memmap)]
    assert any(a.dtype != np.float32 for a in scratch)  # the bare table's
    assert any(a.dtype == np.float32 for a in scratch)  # change
    for array in (found.table.generator, found.change):
        assert not array.flags.writeable
        assert not any(np.shares_memory(array, a) for a in scratch)
        while isinstance(array, np.ndarray) and array.base is not None:
            array = array.base
        assert isinstance(array, (mmap.mmap, memoryview))
    for got, expected in zip(
        _two_beam_arrays(found), _two_beam_arrays(memory), strict=True
    ):
        np.testing.assert_array_equal(got, expected, strict=True)


def _every_node(trapped, n_r):
    """A PixelNodes with every (intensity pair, annulus) as a used node; its pixels are left out."""
    count = trapped.table.fluid_intensities.size * trapped.table.defect_intensities.size
    pair, annulus = (a.ravel() for a in np.indices((count, n_r)))
    rows = pumping._stored_rows(trapped, pair, annulus, n_r)
    return pumping.PixelNodes((), pair, annulus, *rows)


def _by_node(values):
    """Values (n_f, n_d, ...) of a two-beam table over its flat pairs, one for each of TWO_BEAM_RADII."""
    return np.repeat(values.reshape(-1, *values.shape[2:]), TWO_BEAM_RADII.size, axis=0)


def test_two_beam_slice_at_zero_rates_is_the_table(two_beam_trapped):
    """Bit for bit at the nodes, and no light is pumped."""
    nodes = _every_node(two_beam_trapped, TWO_BEAM_RADII.size)
    found = two_beam_slice(two_beam_trapped, np.zeros_like(TWO_BEAM_RATES), nodes)
    table = two_beam_trapped.table
    assert np.array_equal(found.generator, _by_node(table.generator))
    assert np.array_equal(found.trace, _by_node(table.trace))
    for line, readout in zip(TWO_BEAM_LINES, found.readouts[:2], strict=True):
        assert np.array_equal(readout, _by_node(table.readout[line]))
    assert not found.readouts[6:].any()


def _direct_two_beam(trapped, rates):
    """The TwoBeamTable eliminated at the trapping rates (2 lines, 2 ground F) on trapped.table's nodes and classes."""
    table = trapped.table
    basis = pumping._two_beam_basis(None)
    at_rates = {
        line: trapped.collision[line]._replace(trapping=jnp.asarray(pair))
        for line, pair in zip(TWO_BEAM_LINES, rates, strict=True)
    }
    sup = build_superoperators(basis, polarisation=pumping.TWO_BEAM_POLARISATION)
    settings = pumping._TwoBeamSettings(
        table.temperature,
        *table.detuning.values(),
        table.local_rate,
        *(
            (float(axis[1]), float(axis[-1]))
            for axis in (table.fluid_intensities, table.defect_intensities)
        ),
        pumping.TWO_BEAM_POINTS_PER_DECADE,
        table.n_velocity,
        (),  # _two_beam_table_on takes at_rates
    )
    split = pumping._two_beam_split(basis, sup, at_rates)
    mesh = (table.velocities, table.weights)
    return pumping._two_beam_table_on(mesh, basis, settings, at_rates, sup, split)


def _assert_chi_is_the_direct_build(trapped):
    """Chi of both lines at every node of trapped against tables eliminated at TWO_BEAM_RATES themselves."""
    found = two_beam_slice(
        trapped, TWO_BEAM_RATES, _every_node(trapped, TWO_BEAM_RADII.size)
    )
    thermal = trapped.table.thermal
    basis = pumping._two_beam_basis(None)
    transit = float(transit_rate(trapped.table.temperature, basis.mass, TRANSIT_WAIST))
    direct = [
        _direct_two_beam(trapped, TWO_BEAM_RATES[..., k])
        for k in range(TWO_BEAM_RADII.size)
    ]
    for line, readout in zip(TWO_BEAM_LINES, found.readouts[:2], strict=True):
        got = _probe_chi(found.generator, readout, found.trace, thermal, transit)
        want = np.stack(
            [
                _probe_chi(t.generator, t.readout[line], t.trace, thermal, transit)
                for t in direct
            ],
            axis=-1,
        ).reshape(-1)
        change = want.reshape(-1, len(direct)) - want[:: len(direct), None]
        error = np.abs(got - want).max() / np.abs(change).max()
        assert error <= TWO_BEAM_CHI_TOLERANCE, (line, error)


@needs_native
def test_two_beam_slice_is_the_direct_build(two_beam_trapped):
    _assert_chi_is_the_direct_build(two_beam_trapped)


@needs_native
def test_two_beam_slice_is_the_direct_build_near_a_pole():
    """There K passes 1e3 at the top defect intensities, and every 2nd node leaves 1e-1."""
    trapped = build_two_beam_trapped_table(cache=False, **NEAR_POLE_TABLE)
    assert trapped.zero[..., -1, :].min() < 1e-3
    _assert_chi_is_the_direct_build(trapped)


def test_two_beam_slice_does_not_depend_on_the_bounding(two_beam_trapped):
    """The table stores P N and K N: at the stored pairs any other N gives the same readouts, the decay of a dark line included."""
    table = two_beam_trapped.table
    n_d = table.defect_intensities.size
    fluid, defect = two_beam_trapped.nodes
    stored = np.add.outer(fluid * n_d, defect).ravel()
    # powers of 2: the scaled float32 change is exact
    scale = 2.0 ** np.random.default_rng(0).integers(
        -2, 3, (table.fluid_intensities.size * n_d, table.thermal.size)
    )
    scaled = dataclasses.replace(
        two_beam_trapped,
        zero=two_beam_trapped.zero * scale[:, None, None],
        change=two_beam_trapped.change
        * scale[stored][:, None, None, None].astype(np.float32),
    )
    nodes = _every_node(two_beam_trapped, TWO_BEAM_RADII.size)
    kept = np.isin(nodes.pair, stored)
    found, expected = (
        two_beam_slice(trapped, TWO_BEAM_RATES, nodes).readouts[:, kept]
        for trapped in (scaled, two_beam_trapped)
    )
    for k, (got, want) in enumerate(zip(found, expected, strict=True)):
        assert np.abs(got - want).max() <= BOUNDING_RTOL * np.abs(want).max(), k


def test_two_beam_counters_balance_without_light(two_beam_trapped):
    """In the dark each line's atoms emit what they take from its trapped light: sum_F decay_F = sum_F R_F uptake_F / Gamma."""
    nodes = _every_node(two_beam_trapped, TWO_BEAM_RADII.size)
    found = two_beam_slice(two_beam_trapped, TWO_BEAM_RATES, nodes)
    decay, pumped = np.split(found.readouts[[2, 3, 6, 7], 1], 2)  # pair 0, annulus 1
    trace = found.trace[1]
    sigma = _steady(found.generator[1], trace, np.zeros_like(trace))
    gamma = two_beam_trapped.functions.decay_rate[::TRAPPED_GROUND_COUNT]
    emitted, taken = (
        np.einsum("lvg,vg->lv", rows.real + rows.imag, sigma)
        for rows in (decay, pumped)
    )
    np.testing.assert_allclose(
        taken / gamma[:, None],
        emitted,
        rtol=0,
        atol=DARK_BALANCE_RTOL * np.abs(emitted).max(),
    )


@pytest.mark.parametrize("line", range(len(TWO_BEAM_LINES)), ids=TWO_BEAM_LINES)
def test_two_beam_line_without_light_nor_rates_emits_nothing(two_beam_trapped, line):
    """Exactly, at any light and rates of the other: the fit's error there would outshine a weak beam."""
    nodes = _every_node(two_beam_trapped, TWO_BEAM_RADII.size)
    rates = TWO_BEAM_RATES.copy()
    rates[line] = 0
    decay = two_beam_slice(two_beam_trapped, rates, nodes).readouts[2 + line]
    own = np.divmod(nodes.pair, two_beam_trapped.table.defect_intensities.size)[line]
    assert decay[own > 0].any()
    assert not decay[own == 0].any()


@pytest.mark.parametrize("k", range(len(TWO_BEAM_LINES)))
def test_two_beam_rates_above_the_box_name_their_line(two_beam_trapped, k):
    rates = TWO_BEAM_RATES.copy()
    rates[k, 1, 2] = 1.01 * pumping.TWO_BEAM_RATE_MAX[k]
    with pytest.raises(ValueError, match=f"{TWO_BEAM_LINES[k]} trapping rates"):
        two_beam_trapped.functions.at(rates)


@pytest.mark.parametrize("rate_max", [(1e8,), (1e8, 0.0), (math.inf, 1e8)])
def test_two_beam_rate_box_must_be_positive(rate_max):
    with pytest.raises(ValueError, match="one positive rate for each"):
        build_two_beam_trapped_table(
            TEMPERATURE, *TWO_BEAM_DETUNINGS, rate_max=rate_max
        )


def _random_pixels(trapped):
    """Intensities of both beams and radii of 200 pixels, log-uniform over the axes and a little below them."""
    table = trapped.table
    draw = np.random.default_rng(0).random((3, 200))
    axes = (table.fluid_intensities, table.defect_intensities, TWO_BEAM_RADII)
    return [a[-1] * (a[1] / a[-1] / 2) ** u for a, u in zip(axes, draw, strict=True)]


def test_pixel_nodes_reproduce_affine_values(two_beam_trapped):
    """The simplex gives back each axis' own fractional position, whatever the cell; the rest of the listing is used."""
    fluid, defect, radius = _random_pixels(two_beam_trapped)
    nodes = pixel_nodes(two_beam_trapped, TWO_BEAM_RADII, (fluid, defect, radius))
    index, weight = np.split(nodes.listed[0], 2)
    index = index.astype(int)
    table = two_beam_trapped.table
    axes = (table.fluid_intensities, table.defect_intensities, TWO_BEAM_RADII)
    at = (*np.divmod(nodes.pair, axes[1].size), nodes.annulus)
    for axis, position, value in zip(axes, at, (fluid, defect, radius), strict=True):
        lower, share = interpolation_weights(axis, value)
        got = np.sum(weight * position[index], axis=0)
        np.testing.assert_allclose(got, lower + share, rtol=SIMPLEX_RTOL)
    np.testing.assert_allclose(weight.sum(axis=0), 1, rtol=SIMPLEX_RTOL)
    assert weight.min() >= 0
    assert np.array_equal(np.unique(index), np.arange(nodes.pair.size))


def test_pixels_at_zero_rates_read_a_triangle_of_the_bilinear_cell(two_beam_trapped):
    """Off the nodes S differs from the bare two-beam slab's by (min(s, t) - s t) times the cell's twist S11 - S10 - S01 + S00."""
    fluid, defect, radius = _random_pixels(two_beam_trapped)
    nodes = pixel_nodes(two_beam_trapped, TWO_BEAM_RADII, (fluid, defect, radius))
    index, weight = np.split(nodes.listed[0], 2)
    index = index.astype(int)
    zero = two_beam_slice(two_beam_trapped, np.zeros_like(TWO_BEAM_RATES), nodes)
    table = two_beam_trapped.table
    got = np.einsum("cp,cpvij->pvij", weight, zero.generator[index])
    (i, s), (k, t) = (
        [np.asarray(part) for part in interpolation_weights(axis, value)]
        for axis, value in (
            (table.fluid_intensities, fluid),
            (table.defect_intensities, defect),
        )
    )
    values = table.generator
    twist = values[i + 1, k + 1] - values[i + 1, k] - values[i, k + 1] + values[i, k]
    bilinear = np.asarray(interpolate_grid(values, (i, s), (k, t)))
    share = (np.minimum(s, t) - s * t)[:, None, None, None]
    np.testing.assert_allclose(
        got,
        bilinear + share * twist,
        rtol=0,
        atol=SIMPLEX_RTOL * np.abs(values).max(),
    )


def test_cubic_stencil_is_exact_on_cubics_and_at_its_points():
    points = np.array([0.0, 1.0, 2.5, 4.0, 7.0])
    at = np.linspace(0, 7, 29)
    index, weights = pumping._cubic_stencil(points, at)
    np.testing.assert_allclose(np.sum(weights * points[index] ** 3, axis=1), at**3)
    index, weights = pumping._cubic_stencil(points, points)
    assert np.array_equal(np.sum(weights * index, axis=1), np.arange(points.size))
    assert np.array_equal(np.unique(weights), [0, 1])


def test_bounding_is_the_inverse_length_of_each_column():
    """A column of K of length tan a gets cos a, so that K N has columns of length sin a."""
    angle = np.array([0.0, 0.4, 1.2, math.pi / 2 - 1e-6])
    turn = np.linalg.qr(np.random.default_rng(0).random((4, 4)))[0]
    mixing = turn * np.tan(angle)
    bound = pumping._bounding(mixing)
    np.testing.assert_allclose(bound, np.cos(angle)[None], rtol=1e-9)
    lengths = np.linalg.norm(mixing * bound, axis=0)
    np.testing.assert_allclose(lengths, np.sin(angle), atol=1e-12)


def test_stored_nodes_keep_the_ends_and_every_node_above_the_bound():
    axis = np.concatenate([[0], np.geomspace(1, 1e4, 13)])  # 3 per decade
    kept = pumping._stored_nodes(axis, 11.0, 900.0)
    assert kept.tolist() == [0, 1, 4, 6, 8, 10, 11, 12, 13]
    kept = pumping._stored_nodes(axis, 0.0, math.inf)
    assert kept.tolist() == [0, 1, 2, 4, 6, 8, 10, 12, 13]


@needs_native
def test_two_beam_trapped_table_without_the_library_is_the_native_one(monkeypatch):
    def build():
        trapped = build_two_beam_trapped_table(
            TEMPERATURE, *TWO_BEAM_DETUNINGS, cache=False, **TWO_BEAM_COARSE
        )
        nodes = _every_node(trapped, TWO_BEAM_RADII.size)
        return two_beam_slice(trapped, TWO_BEAM_RATES, nodes)

    with_library = build()
    monkeypatch.setattr(native, "available", lambda: False)
    for got, want in zip(build(), with_library, strict=True):
        np.testing.assert_allclose(
            got, want, rtol=0, atol=WITHOUT_LIBRARY_RTOL * np.abs(want).max()
        )


def test_two_beam_trapped_table_is_built_once_on_disk(tmp_path, monkeypatch):
    """An equal call loads the changes and shares the TwoBeamTable; another rate box is another entry."""
    monkeypatch.setenv(disk_cache.CACHE_ENV, str(tmp_path))
    solve = mock.Mock(wraps=pumping._solve_changes)
    monkeypatch.setattr(pumping, "_solve_changes", solve)
    args = (TEMPERATURE, *TWO_BEAM_DETUNINGS)
    first = build_two_beam_trapped_table(*args, **TWO_BEAM_COARSE)
    again = build_two_beam_trapped_table(*args, **TWO_BEAM_COARSE)
    assert solve.call_count == 1
    assert again.table is first.table
    assert np.array_equal(again.change, first.change)
    build_two_beam_trapped_table(*args, rate_max=(1e8, 1e8), **TWO_BEAM_COARSE)
    assert solve.call_count == 2


@pytest.mark.parametrize("trapped", [False, True])
@pytest.mark.parametrize("own_rates", [False, True])
def test_one_beam_tables_are_built_once_on_disk(
    trapped, own_rates, tmp_path, monkeypatch
):
    """An equal call reads the stored table, bit for bit and read-only; another rate or cache=False builds."""
    monkeypatch.setenv(disk_cache.CACHE_ENV, str(tmp_path))
    solve = mock.Mock(wraps=pumping._pumping_table)
    monkeypatch.setattr(pumping, "_pumping_table", solve)
    pumping._production_table.cache_clear()  # a table of an earlier test
    build = functools.partial(
        build_trapped_table if trapped else build_pumping_table,
        TEMPERATURE,
        DETUNING,
        n_velocity=CACHED_VELOCITIES,
        points_per_decade=CACHED_POINTS_PER_DECADE,
    )
    rates = collision_rates(production_basis(), "D2", TEMPERATURE, CACHED_WAIST)
    given = {"rates": rates} if own_rates else {}
    first = build(**given)
    pumping._production_table.cache_clear()  # as in a new process
    again = build(**given)
    assert solve.call_count == 1
    assert again is not first
    pairs = [(first, again)]
    if trapped:
        pairs.append((first.table, again.table))
    for one, other in pairs:
        for name, value in vars(one).items():
            if isinstance(value, np.ndarray):
                assert not getattr(other, name).flags.writeable
                np.testing.assert_array_equal(getattr(other, name), value)
    build(rates=rates._replace(density=1.01 * rates.density))
    assert solve.call_count == 2
    build(cache=False, **given)
    assert solve.call_count == 3
    pumping._production_table.cache_clear()  # its tables are mapped from tmp_path


def _steady(generator, trace, source):
    """Per-class steady populations: G sigma + source = 0 with trace . sigma = 1; generator (n_v, n_g, n_g), trace and source (n_v, n_g)."""
    return np.stack(
        [
            np.linalg.lstsq(np.vstack([g, t]), np.append(-src, 1.0), rcond=None)[0]
            for g, t, src in zip(generator, trace, source, strict=True)
        ]
    )


def _balance(trapped, local_rate, pair=(0, 0)):
    """(laser + uptake . R / Gamma, decay) rows at the node rates pair, I = BALANCE_INTENSITY, per class, on its own steady state."""
    coarse = int(np.argmin(np.abs(trapped.intensities - BALANCE_INTENSITY)))
    full = int(np.argmin(np.abs(trapped.table.intensities - BALANCE_INTENSITY)))
    assert np.isclose(trapped.intensities[coarse], BALANCE_INTENSITY, rtol=1e-9)
    assert np.isclose(trapped.table.intensities[full], BALANCE_INTENSITY, rtol=1e-9)
    rates = trapped.rates[list(pair)]
    generator, _, trace = _whole_slice(trapped, rates[:, None])
    trace = np.asarray(trace)[full, 0]
    source = np.broadcast_to(local_rate * trapped.table.thermal, trace.shape)
    sigma = _steady(np.asarray(generator)[full, 0], trace, source)
    rows = (trapped.decay, trapped.laser, trapped.uptake)
    decay, laser, uptake = (
        np.einsum("vgf,vg->vf", row[(coarse, *pair)], sigma) for row in rows
    )
    return laser.sum(-1) + uptake @ rates / trapped.decay_rate, decay.sum(-1)


def test_trapped_rows_balance_photons(trapped):
    laser, decay = _balance(trapped, 0.0)
    np.testing.assert_allclose(laser, decay, rtol=BALANCE_RTOL)


def test_trapped_rows_balance_photons_with_trapping(trapped):
    """Laser and trapping excitation R_F a_F / Gamma (the uptake rows) feed the decay at R > 0."""
    laser, decay = _balance(trapped, 0.0, TRAPPED_NODE_PAIR)
    np.testing.assert_allclose(laser, decay, rtol=BALANCE_RTOL)


def test_trapped_rows_balance_photons_with_local_rate():
    small = build_trapped_table(
        TEMPERATURE,
        DETUNING,
        count=2,
        local_rate=BALANCE_LOCAL_RATE,
        **TRAPPED_GRID,
    )
    laser, decay = _balance(small, BALANCE_LOCAL_RATE)
    # the local rate removes excited atoms without a photon: laser = decay (1 + Gamma_loc / Gamma)
    np.testing.assert_allclose(
        laser, decay * (1 + BALANCE_LOCAL_RATE / small.decay_rate), rtol=BALANCE_RTOL
    )


def test_trapped_table_keeps_the_rates_of_its_solve():
    """Collision = the caller's rates with trapping zero and transit = local_rate."""
    natural = collision_rates(
        production_basis(),
        "D2",
        TEMPERATURE,
        WAIST_FOR_RATES,
        isotope_fraction=NATURAL_FRACTION,
    )
    small = build_trapped_table(
        TEMPERATURE,
        DETUNING,
        count=2,
        local_rate=BALANCE_LOCAL_RATE,
        rates=natural,
        **TRAPPED_GRID,
    )
    assert float(small.collision.density) == float(natural.density)
    assert float(small.collision.self_broadening) == float(natural.self_broadening)
    assert float(small.collision.transit) == BALANCE_LOCAL_RATE
    assert not np.any(np.asarray(small.collision.trapping))


@pytest.mark.parametrize("transfer", [False, True])
@pytest.mark.parametrize(
    ("trapping", "expectation"),
    [
        (1e5, contextlib.nullcontext()),
        ((1e6, np.nextafter(1e6, 2e6)), contextlib.nullcontext()),
        ((1e6, 1.01e6), pytest.raises(ValueError, match="same on both ground F")),
    ],
)
def test_a_slab_refuses_unequal_fixed_trapping_rates(trapping, expectation, transfer):
    """Unequal rates on F = 1 and 2 pump the dark cell, which the slab solve takes as thermal; equal ones do not."""
    rates = collision_rates(BASIS, "D2", TEMPERATURE, WAIST, transfer=transfer)
    table = build_pumping_table(
        TEMPERATURE,
        DETUNING,
        rates=rates._replace(trapping=jnp.asarray(trapping)),
        points_per_decade=1,
        n_velocity=3,
    )
    x = np.linspace(-CELL_RADIUS, CELL_RADIUS, 16)
    with expectation:
        nonlocal_medium(plane_grid(x, x, CELL_RADIUS), table, default_transport(table))


@pytest.mark.parametrize("name", ["self_broadening", "ground_relaxation", "trapping"])
def test_pumping_table_refuses_rates_that_are_not_finite(name):
    """Such rates would give an all-NaN table."""
    with pytest.raises(ValueError, match=f"finite rates, got {name}"):
        build_pumping_table(
            TEMPERATURE, DETUNING, rates=RATES._replace(**{name: math.inf})
        )


def test_trapped_table_refuses_a_fixed_rate():
    """The closure sets the trapping rates: a fixed one is refused, not replaced by 0."""
    rates = collision_rates(production_basis(), "D2", TEMPERATURE, WAIST_FOR_RATES)
    with pytest.raises(ValueError, match=r"rates\.trapping must be 0"):
        build_trapped_table(TEMPERATURE, DETUNING, rates=rates._replace(trapping=1e6))


def test_trapped_slice_rejects_rates_above_the_cap(trapped):
    with pytest.raises(ValueError, match="largest"):
        _whole_slice(trapped, np.full((2, 1), trapped.rate_max * 1.01))


compiles: list[
    float
] = []  # durations of the XLA backend compiles seen by _count_compiles


def _count_compiles(event, duration, **_):
    """jax.monitoring listener: record each backend compile."""
    if event == COMPILE_EVENT:
        compiles.append(duration)


@needs_native
def test_table_at_a_new_shape_compiles_only_the_ffi_calls():
    """A production table after another of the same class bucket: no new jit compile but the ffi's."""
    compiles.clear()
    jax.monitoring.register_event_duration_secs_listener(_count_compiles)
    try:
        build_pumping_table(
            NEW_SHAPE_TEMPERATURE,
            NEW_SHAPE_DETUNINGS[0],
            n_velocity=NEW_SHAPE_CLASSES[0],
        )
        compiles.clear()
        table = build_pumping_table(
            NEW_SHAPE_TEMPERATURE,
            NEW_SHAPE_DETUNINGS[1],
            n_velocity=NEW_SHAPE_CLASSES[1],
            intensity_max=pumping.INTENSITY_MAX / NEW_SHAPE_INTENSITY_DIVISOR,
        )
        table_compiles = len(compiles)
        compiles.clear()
        nonlocal_chi._chi_zero(table)
        chi_compiles = len(compiles)
    finally:
        jax.monitoring.unregister_event_duration_listener(_count_compiles)
    assert table_compiles <= NEW_SHAPE_TABLE_COMPILES
    assert chi_compiles == 0
