import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import native
from alkalichi.ballistic import plane_grid, radial_grid
from alkalichi.basis import build_basis
from alkalichi.constants import ISOTOPES
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.nonlocal_chi import (
    CELL_RADIUS,
    chi_map,
    default_transport,
    nonlocal_medium,
)
from alkalichi.pumping import (
    _eliminate,
    _ground_reflection,
    _is_table_symmetric,
    _reflection_orbit,
    build_pumping_table,
    interpolate_rows,
    interpolation_weights,
    slow_fast_indices,
)
from alkalichi.susceptibility import (
    collision_rates,
    core_detuning,
    linear_susceptibility,
    susceptibility,
)
from alkalichi.table import production_basis
from conftest import (
    CHI_SLACK,
    OWNER_DETUNING as DETUNING,
    OWNER_POWER as POWER,
    OWNER_TEMPERATURE as TEMPERATURE,
    OWNER_WAIST as WAIST,
    OWNER_WINDOW_WIDTH as WINDOW_WIDTH,
    gaussian,
)

NATURAL_FRACTION = ISOTOPES["Rb87"].abundance  # dimensionless; natural-abundance cell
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
        marks=pytest.mark.skipif(
            not native.available(), reason="native extension not built"
        ),
    ),
    "jax",
    "radial",
]  # chi_map methods on the plane window, then the radial grid (jax)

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
        -np.broadcast_to(table.source, (N_VELOCITY, table.source.size))[..., None],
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
