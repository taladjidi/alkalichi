"""chi(I) table on the Zeeman production basis: grid, nodes, interpolation and arguments."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import native, table as table_module
from alkalichi.basis import build_basis
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.precision import get_precision, using_precision
from alkalichi.susceptibility import (
    collision_rates,
    core_detuning,
    default_velocity_points,
    susceptibility,
)
from alkalichi.table import (
    METHODS,
    build_chi_table,
    doppler_tolerance,
    interpolate_chi,
    table_intensities,
)

T_OWNER = 423.15  # K; owner 2026-12-01
WAIST = 2.23e-3  # m; owner 2026-12-01
DETUNING = -2e9  # Hz from F2_F3p; worst owner detuning for the grid error
LENGTH = 0.2  # m
PHASE_TARGET = math.pi / 5000  # rad; 1/100 of the owner's pi/50 lab accuracy
N_VELOCITY = 41  # mesh converged to 3e-12 rad in the regime (test_susceptibility)
ZEEMAN = build_basis("Rb87", ("D2",), "zeeman")
HYPERFINE = build_basis("Rb87", ("D2",), "hyperfine")
K = 2 * np.pi / ZEEMAN.wavelength["D2"]
CHI_ZERO = (
    0.0027957626668106863 + 1.1574563251709454e-05j
)  # measured, Zeeman, n_velocity 41
GRID_POINTS = 3073  # 512 x 6 + 1
_SUP = build_superoperators(ZEEMAN)
_RATES = collision_rates(ZEEMAN, "D2", T_OWNER, WAIST)
_DELTA = core_detuning(ZEEMAN, DETUNING)
_MESH = tuple(jnp.asarray(a) for a in doppler_mesh(N_VELOCITY))
DEFAULT_VELOCITY = {
    -2e9: 23,
    -5e9: 17,
    0.0: 1701,
}  # measured, Zeeman; doppler_tolerance 6.78e-11 (DOPPLER_SAFETY 1.15)
# Every build is pinned to the CPU devices, so the results do not depend on the machine.
CPU = jax.devices("cpu")
CPU_DEVICES = 4  # conftest.py TEST_CPU_DEVICES
SMALL_DENSITY = 8  # points per decade of the quick tables; 49 nodes over 1-1e6 W/m^2
MIXED_BATCH = (
    5  # intensities per lax.map step; 49 is not a multiple, so the tail is padded
)
MIXED_RTOL = 1e-12  # relative; float32 LU + 2 refinements, measured 1.3e-14 on chi
POLES_RTOL = 1e-12  # relative per node (N6 spec); measured 1.01e-14 nodes, 6.2e-16 chi_zero (Zeeman, -2 GHz, 41 classes, 49 nodes)
FLOAT32_BAND = (
    4e-9,
    4e-7,
)  # max |chi_float32 - chi_float64| of the owner table; measured 4.11e-8 (M3 Max), x10 either way; 606x doppler_tolerance


def _exact(intensity):
    """Doppler-averaged chi(I) on the Zeeman basis, computed directly."""
    return complex(
        susceptibility(
            intensity,
            basis=ZEEMAN,
            sup=_SUP,
            line="D2",
            delta=_DELTA,
            rates=_RATES,
            mesh=_MESH,
        )
    )


@pytest.fixture(scope="module")
def table():
    """Production-default table at the owner parameters, n_velocity 41."""
    return build_chi_table(T_OWNER, WAIST, DETUNING, n_velocity=N_VELOCITY, devices=CPU)


@pytest.mark.parametrize(("detuning", "n_velocity"), DEFAULT_VELOCITY.items())
def test_default_velocity_points(detuning, n_velocity):
    """The default Doppler mesh follows the detuning: coarse in the wing, fine on resonance."""
    tolerance = doppler_tolerance(ZEEMAN.wavelength["D2"])
    delta = core_detuning(ZEEMAN, detuning)
    assert default_velocity_points(ZEEMAN, "D2", _RATES, delta, tolerance) == n_velocity


def test_sharded_matches_one_device():
    """Splitting the intensities over four CPU devices (49 -> 52 padded) changes no node."""
    kwargs = {
        "points_per_decade": SMALL_DENSITY,
        "n_velocity": N_VELOCITY,
        "method": "direct",
    }
    one = build_chi_table(T_OWNER, WAIST, DETUNING, devices=CPU[:1], **kwargs)
    four = build_chi_table(T_OWNER, WAIST, DETUNING, devices=CPU, **kwargs)
    assert len(CPU) == CPU_DEVICES
    np.testing.assert_array_equal(four.chi, one.chi)


def test_mixed_solver_matches_float64():
    """The mixed solver, batched, gives the float64 table and the float64 jvp chi_zero."""
    kwargs = {
        "points_per_decade": SMALL_DENSITY,
        "n_velocity": N_VELOCITY,
        "devices": CPU,
        "method": "direct",
    }
    double = build_chi_table(T_OWNER, WAIST, DETUNING, solver="float64", **kwargs)
    mixed = build_chi_table(
        T_OWNER, WAIST, DETUNING, solver="mixed", batch_size=MIXED_BATCH, **kwargs
    )
    assert (double.solver, mixed.solver) == ("float64", "mixed")
    assert (double.batch_size, mixed.batch_size) == (None, MIXED_BATCH)
    np.testing.assert_allclose(mixed.chi, double.chi, rtol=MIXED_RTOL, atol=0)
    assert mixed.chi_zero == pytest.approx(double.chi_zero, rel=MIXED_RTOL)


def test_float32_error_band(table):
    """The global float32 precision gives a plain-float32 table within its measured error band."""
    with using_precision("float32"):
        single = build_chi_table(
            T_OWNER,
            WAIST,
            DETUNING,
            n_velocity=N_VELOCITY,
            devices=CPU,
            method="direct",
        )
    assert (single.solver, single.precision, table.precision) == (
        "float32",
        "float32",
        "float64",
    )
    assert get_precision() == "float64"
    error = np.max(np.abs(single.chi - table.chi))
    assert FLOAT32_BAND[0] < error < FLOAT32_BAND[1]


def test_defaults_to_production_basis(table):
    """The default basis is Rb87 D2 Zeeman, referenced to F2_F3p, and inputs are stored."""
    assert (table.isotope, table.line, table.resolution) == ("Rb87", "D2", "zeeman")
    assert table.detuning_reference == "F2_F3p"
    assert (table.temperature, table.waist, table.detuning) == (
        T_OWNER,
        WAIST,
        DETUNING,
    )
    assert table.wavelength == ZEEMAN.wavelength["D2"]
    assert (table.n_velocity, table.solver, table.method, table.batch_size) == (
        N_VELOCITY,
        "float64",
        "poles" if native.available() else "direct",
        None,
    )


def test_unknown_method_raises():
    """A method outside METHODS raises ValueError and names the known ones."""
    with pytest.raises(ValueError, match="unknown method 'lu'"):
        build_chi_table(T_OWNER, WAIST, DETUNING, n_velocity=N_VELOCITY, method="lu")


def test_poles_need_extension(monkeypatch):
    """Without the native extension the default is "direct" and "poles" raises ValueError."""
    monkeypatch.setattr(native, "available", lambda: False)
    assert table_module._default_method() == "direct"
    with pytest.raises(ValueError, match="needs the native extension"):
        build_chi_table(T_OWNER, WAIST, DETUNING, n_velocity=N_VELOCITY, method="poles")


@pytest.mark.skipif(not native.available(), reason="native extension not built")
def test_poles_matches_direct_table():
    """The native pole table gives the JAX direct table at every node, and the same chi_zero."""
    kwargs = {
        "points_per_decade": SMALL_DENSITY,
        "n_velocity": N_VELOCITY,
        "devices": CPU,
    }
    poles = build_chi_table(T_OWNER, WAIST, DETUNING, method="poles", **kwargs)
    direct = build_chi_table(T_OWNER, WAIST, DETUNING, method="direct", **kwargs)
    assert (poles.method, direct.method, poles.batch_size) == (*METHODS, None)
    error = np.max(np.abs(poles.chi - direct.chi) / np.abs(direct.chi))
    assert error <= POLES_RTOL
    assert poles.chi_zero == pytest.approx(direct.chi_zero, rel=POLES_RTOL)


def test_grid(table):
    """The grid has 512 points per decade over 1 to 1e6 W/m^2 and a complex128 chi."""
    grid = table_intensities(1.0, 1e6, GRID_POINTS)
    assert table.n_points == GRID_POINTS
    assert table.chi.dtype == np.complex128
    assert table.chi.shape == (GRID_POINTS,)
    assert grid[0] == pytest.approx(1.0, rel=1e-14)
    assert grid[-1] == pytest.approx(1e6, rel=1e-14)
    assert np.diff(np.log10(grid)) == pytest.approx(1 / 512, rel=1e-9)


def test_nodes_and_zero(table):
    """chi_zero matches the measured value and nodes match the direct evaluation."""
    grid = table_intensities(1.0, 1e6, GRID_POINTS)
    assert table.chi_zero == pytest.approx(CHI_ZERO, rel=1e-9)
    for k in (0, 1536, 3072):
        assert table.chi[k] == pytest.approx(_exact(grid[k]), rel=1e-12)


def test_interpolation_error_below_target(table):
    """Midpoint phase error of the 512-ppd table is below the phase target."""
    fine = build_chi_table(
        T_OWNER,
        WAIST,
        DETUNING,
        points_per_decade=1024,
        n_velocity=N_VELOCITY,
        devices=CPU,
    )
    grid1024 = table_intensities(1.0, 1e6, fine.n_points)
    error = np.abs(interpolate_chi(table, grid1024[1::2]) - fine.chi[1::2])
    assert K * LENGTH / 2 * np.max(error) < PHASE_TARGET


def test_below_minimum_is_linear(table):
    """Below I_min the interpolation is linear in I, and I = 0 gives chi_zero."""
    for intensity in (0.1, 0.5, 0.9):
        error = interpolate_chi(table, intensity) - _exact(intensity)
        assert K * LENGTH / 2 * abs(error) < 1e-7
    assert interpolate_chi(table, 0.0) == table.chi_zero


def test_clamp_above_maximum(table):
    """Above I_max the interpolation is clamped to the last node."""
    assert interpolate_chi(table, 2e6) == table.chi[-1]


def test_hyperfine_ablation_table():
    """The hyperfine ablation table has 8 points per decade and the same chi_zero."""
    table = build_chi_table(
        T_OWNER,
        WAIST,
        DETUNING,
        basis=HYPERFINE,
        points_per_decade=SMALL_DENSITY,
        n_velocity=N_VELOCITY,
        devices=CPU,
    )
    assert table.resolution == "hyperfine"
    assert table.n_points == 49
    assert table.chi_zero == pytest.approx(CHI_ZERO, rel=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"intensity_min": 0.0},
        {"intensity_min": 1e6, "intensity_max": 1.0},
        {"points_per_decade": 0},
        {"detuning_reference": "F1_F0p"},
        {"devices": []},
    ],
)
def test_invalid_arguments(kwargs):
    """Invalid edges, density, reference or an empty device list raise ValueError."""
    with pytest.raises(ValueError):
        build_chi_table(T_OWNER, WAIST, DETUNING, n_velocity=N_VELOCITY, **kwargs)
