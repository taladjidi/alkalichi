import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.pumping import (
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

TEMPERATURE = 423.15  # K; owner regime, 150 C
DETUNING = -2e9  # Hz from F=2 -> F'=3
WAIST = 2.23e-3  # m; owner beam
N_VELOCITY = 5  # Doppler nodes; small for speed, the identities hold at any count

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


def _local_chi(table, node):
    """Tier-2 chi with no transport: p_j = -S_j^-1 s per class."""
    populations = np.linalg.solve(
        table.generator[node],
        -np.broadcast_to(table.source, (N_VELOCITY, table.source.size))[..., None],
    )[..., 0]
    readout = np.einsum("vg,vg->v", table.readout[node], populations)
    trace = np.einsum("vg,vg->v", table.trace[node], populations)
    return np.sum(readout / trace)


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
    column_sums = CONSERVING.generator.sum(axis=-2)
    assert np.abs(column_sums).max() <= 1e-13 * np.abs(CONSERVING.generator).max()
    np.testing.assert_allclose(
        CONSERVING.generator[0] @ CONSERVING.thermal, 0.0, atol=1e-9
    )
    np.testing.assert_array_equal(CONSERVING.source, 0.0)


def test_table_metadata():
    assert TABLE.intensities[0] == 0.0
    np.testing.assert_allclose(TABLE.intensities[1:], [1e3, 1e4, 1e5])
    assert TABLE.generator.shape == (4, N_VELOCITY, 8, 8)
    assert TABLE.thermal.sum() == pytest.approx(1.0)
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
