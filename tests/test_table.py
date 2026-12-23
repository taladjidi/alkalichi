"""chi(I) table on the Zeeman production basis: grid, nodes, interpolation and arguments."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import (
    doppler,
    native,
    susceptibility as susceptibility_module,
    table as table_module,
)
from alkalichi.basis import build_basis
from alkalichi.constants import ISOTOPES
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.precision import get_precision, using_precision
from alkalichi.susceptibility import (
    chi_prefactor,
    collision_rates,
    core_detuning,
    default_velocity_points,
    rabi_frequency,
    susceptibility,
    trapping_fixed_point,
)
from alkalichi.table import (
    ChiTable,
    build_chi_table,
    doppler_tolerance,
    interpolate_chi,
    table_intensities,
    table_points,
)
from conftest import (
    ATOM_RESONANCE,
    OWNER_DETUNING as DETUNING,
    OWNER_TEMPERATURE as T_OWNER,
    OWNER_WAIST as WAIST,
    STATUS_POLES,
    TEST_CPU_DEVICES as CPU_DEVICES,
    UNCOUPLED_RANK,
    lab_detuning,
)

LENGTH = 0.2  # m
PHASE_TARGET = math.pi / 5000  # rad; 1/100 of the owner's pi/50 lab accuracy
N_VELOCITY = 41  # mesh converged to 3e-12 rad in the regime (test_susceptibility)
ZEEMAN = build_basis("Rb87", ("D2",), "zeeman")
HYPERFINE = build_basis("Rb87", ("D2",), "hyperfine")
K = 2 * np.pi / ZEEMAN.wavelength["D2"]
CHI_ZERO = (
    0.0027957626710573130 + 1.1574567978693647e-05j
)  # measured, Zeeman, n_velocity 41
GRID_POINTS = 3073  # 512 x 6 + 1
_SUP = build_superoperators(ZEEMAN)
_RATES = collision_rates(ZEEMAN, "D2", T_OWNER, WAIST)
_DELTA = core_detuning(ZEEMAN, DETUNING)
_MESH = tuple(jnp.asarray(a) for a in doppler_mesh(N_VELOCITY))
DEFAULT_VELOCITY = {
    -2e9: 19,
    -5e9: 15,
    0.0: 1419,
}  # measured, Zeeman; doppler_tolerance 6.78e-11 (DOPPLER_SAFETY 1.15)
GRADED_VELOCITY = {
    0.0: 119,
    -0.25e9: 119,
    -1e9: 92,
    6.8e9: 433,
}  # measured, Zeeman; graded default classes, where the trapezoid takes 1419, 1407 and 1097; at +6.8 GHz the chi(I) check doubled the mesh
HERMITE_VELOCITY = {
    -2e9: 10,
    -2.5e9: 6,
    -5e9: 4,
}  # measured, Zeeman; Gauss-Hermite default classes, where the trapezoid takes 19, 15 and 15
REFUSED_DETUNING = -2.5e9  # Hz; off resonance, where the default mesh is Gauss-Hermite
REFUSED_UNIFORM_VELOCITY = 15  # classes; the trapezoid of REFUSED_DETUNING
ACCEPT_ANY_SHARE = 1e9  # of the tolerance; the Gauss-Hermite search then takes 2 nodes
TRANSFER_DETUNINGS = (0.0, -1e9)  # Hz; on resonance and on the flank of the F=2 line
TRANSFER_DENSITY = 3  # nodes per decade of the transfer tables, solved node by node
UNIFORM_VELOCITY = (
    1419  # classes; the trapezoid of 0 GHz, the largest of the default meshes
)
MESH_DETUNING = -0.25e9  # Hz; near resonance, where the default mesh is graded
TRAPPING_DETUNING = 6.8e9  # Hz; the F=1 line, where the chi(I) check doubles the mesh
TRAPPING_PAIR = (1e6, 2e6)  # s^-1 per ground F; any nonzero pair
AGREE_SHARE = 1e-5  # of the contrast; the pumping tables' (pumping.MESH_CONTRAST_SHARE)
REFERENCE_VELOCITY = (
    8001  # converged trapezoid; agrees with 6001 nodes to 2.7e-15 in chi
)
# Every build is pinned to the CPU devices, so the results do not depend on the machine.
CPU = jax.devices("cpu")
SMALL_DENSITY = 8  # points per decade of the quick tables; 49 nodes over 1-1e6 W/m^2
MIXED_BATCH = (
    5  # intensities per lax.map step; 49 is not a multiple, so the tail is padded
)
MIXED_RTOL = 1e-12  # relative; float32 LU + 2 refinements, measured 1.3e-14 on chi
POLES_RTOL = 1e-12  # relative per node (N6 spec); measured 1.01e-14 nodes, 6.2e-16 chi_zero (Zeeman, -2 GHz, 41 classes, 49 nodes)
FLOAT32_BAND = (
    2e-9,
    2e-7,
)  # max |chi_float32 - chi_float64| of the 49-node direct table; measured 2.18e-8 (M3 Max), x10 either way; the lower bound guards against a silent float64 run
POLES_FLOAT32_BAND = (
    5e-11,
    5e-9,
)  # same for the native float32 pole table; measured 5.18e-10 (M3 Max), x10 either way
RESONANCE = 0.0  # Hz from F2_F3p; on resonance some classes take the LU fallback of the pole setup
RESONANCE_VELOCITY = 201  # Doppler nodes of the on-resonance comparison; a 1701-node trapezoid costs 3.9 s in "direct"
RESONANCE_RTOL = 2e-11  # relative per node, poles vs direct at 0 GHz; measured 2.19e-12 at 1701 uniform classes
GPU_VELOCITY = 21  # Doppler nodes of the GPU batch-size default check
GPU_BATCH = 64  # GPU_MATRICES_PER_STEP 1344 / 21
EXACT_NODES = (0, 24, 48)  # first, middle and last node of a 49-node table
TWO_LEVEL_RTOL = 1e-12  # relative per node; measured 6.7e-16 on chi, 4.3e-19 on chi_zero (41 classes, 49 nodes, -2 GHz and 0 Hz); two_pairs 6.7e-16, 2.2e-16; at Delta = 0 3.6e-15, 8.3e-18
LOW_RANK_POLES_RTOL = 1e-13  # relative per node, poles vs direct at r = 1 and 2; measured 5.7e-15 on chi (two_pairs, Delta = 0), 2.2e-16 on chi_zero (two_level and two_pairs, 41 classes, 49 nodes, -2 GHz, 0 Hz and Delta = 0), 17x margin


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


SMALL = {"points_per_decade": SMALL_DENSITY, "n_velocity": N_VELOCITY}
TRAPPING_RATE = (
    1e6  # s^-1; fixed R_trap of the table checks, about the closure at f = 0.9
)
TRAPPING_FACTOR = 0.9  # dimensionless; trapping factor of the closure table
TRAPPING_FACTORS = (0.9, 0.5)  # f_1, f_2 of the per-F closure table
CLOSURE_GRID = {
    "intensity_min": 1e3,
    "intensity_max": 1e5,
    "points_per_decade": 1,
}  # W/m^2; three nodes of the owner range for the closure table
CLOSURE_RTOL = 1e-12  # relative per node, table vs susceptibility at its fixed point
NATURAL_FRACTION = ISOTOPES["Rb87"].abundance  # dimensionless; natural-abundance cell
ISOTOPE_RTOL = 1e-14  # relative per node; measured 2.2e-16 poles, 1.1e-16 direct (41 classes, 3 nodes, -2 GHz)
FALLBACK_VELOCITY = (
    5  # Doppler nodes; the fallback check compares two tables, not physics
)


def _direct_table(*args, **kwargs) -> ChiTable:
    """build_chi_table on its direct (JAX) path, as without the native extension (table._default_method)."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(native, "available", lambda: False)
        return build_chi_table(*args, **kwargs)


@pytest.fixture(scope="module")
def direct():
    """49-node float64 direct table over the four CPU devices, the reference of the comparisons."""
    return _direct_table(
        T_OWNER,
        WAIST,
        DETUNING,
        devices=CPU,
        solver="float64",
        **SMALL,
    )


@pytest.mark.parametrize(("detuning", "n_velocity"), DEFAULT_VELOCITY.items())
def test_default_velocity_points(detuning, n_velocity):
    """The default Doppler mesh follows the detuning: coarse in the wing, fine on resonance."""
    tolerance = doppler_tolerance(ZEEMAN.wavelength["D2"])
    delta = core_detuning(ZEEMAN, detuning)
    assert default_velocity_points(ZEEMAN, "D2", _RATES, delta, tolerance) == n_velocity


def test_sharded_matches_one_device(direct):
    """Splitting the intensities over four CPU devices (49 -> 52 padded) changes no node."""
    one = _direct_table(T_OWNER, WAIST, DETUNING, devices=CPU[:1], **SMALL)
    assert len(CPU) == CPU_DEVICES
    np.testing.assert_array_equal(direct.chi, one.chi)


def test_mixed_solver_matches_float64(direct):
    """The mixed solver, batched, gives the float64 table and the float64 jvp chi_zero."""
    mixed = _direct_table(
        T_OWNER,
        WAIST,
        DETUNING,
        devices=CPU,
        solver="mixed",
        batch_size=MIXED_BATCH,
        **SMALL,
    )
    assert (direct.solver, mixed.solver) == ("float64", "mixed")
    assert (direct.batch_size, mixed.batch_size) == (None, MIXED_BATCH)
    np.testing.assert_allclose(mixed.chi, direct.chi, rtol=MIXED_RTOL, atol=0)
    assert mixed.chi_zero == pytest.approx(direct.chi_zero, rel=MIXED_RTOL)


def test_float32_error_band(direct):
    """The global float32 precision gives a plain-float32 table within its measured error band."""
    with using_precision("float32"):
        single = _direct_table(T_OWNER, WAIST, DETUNING, devices=CPU, **SMALL)
    assert (single.solver, single.precision, direct.precision) == (
        "float32",
        "float32",
        "float64",
    )
    assert get_precision() == "float64"
    error = np.max(np.abs(single.chi - direct.chi))
    assert FLOAT32_BAND[0] < error < FLOAT32_BAND[1]


@pytest.mark.skipif(not native.available(), reason="native extension not built")
def test_poles_float32_error_band(direct):
    """solver="float32" runs the native float32 pole kernels: off float64 by their measured error."""
    single = build_chi_table(
        T_OWNER,
        WAIST,
        DETUNING,
        devices=CPU,
        solver="float32",
        **SMALL,
    )
    assert (single.method, single.precision) == ("poles", "float32")
    error = np.max(np.abs(single.chi - direct.chi))
    assert POLES_FLOAT32_BAND[0] < error < POLES_FLOAT32_BAND[1]


@pytest.mark.parametrize(
    ("precision", "platform", "solver", "batch_size"),
    [
        ("float64", "cpu", "float64", None),
        ("float64", "gpu", "mixed", GPU_BATCH),
        ("float32", "gpu", "float32", GPU_BATCH),
    ],
)
def test_platform_defaults(precision, platform, solver, batch_size):
    """The default solver follows the precision, then the platform; GPUs batch 1344 matrices."""
    with using_precision(precision):
        assert table_module.default_solver(platform) == solver
    assert table_module._default_batch_size(platform, GPU_VELOCITY) == batch_size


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
    assert (table.n_velocity, table.solver, table.batch_size) == (
        N_VELOCITY,
        "float64",
        None,
    )


@pytest.mark.skipif(not native.available(), reason="native extension not built")
def test_default_method_is_poles(table):
    """With the native extension built, the default method is "poles"."""
    assert table.method == "poles"


@pytest.mark.parametrize(
    ("detuning", "n_velocity"), (HERMITE_VELOCITY | GRADED_VELOCITY).items()
)
def test_default_mesh(detuning, n_velocity):
    """Without n_velocity the mesh is Gauss-Hermite off resonance and graded near it, and its chi is converged.

    The count is the mesh of table._velocity_mesh; chi stays within doppler_tolerance of the
    REFERENCE_VELOCITY trapezoid at chi_zero and at every node up to 1e6 W/m^2.
    """
    if not native.available():
        pytest.skip(f"{REFERENCE_VELOCITY} classes need the native pole table")
    else:
        build = {"points_per_decade": SMALL_DENSITY, "devices": CPU[:1]}
        table = build_chi_table(T_OWNER, WAIST, detuning, **build)
        reference = build_chi_table(
            T_OWNER, WAIST, detuning, n_velocity=REFERENCE_VELOCITY, **build
        )
        tolerance = doppler_tolerance(ZEEMAN.wavelength["D2"])
        assert table.n_velocity == n_velocity
        assert abs(table.chi_zero - reference.chi_zero) <= tolerance
        assert np.max(np.abs(table.chi - reference.chi)) <= tolerance


@pytest.mark.parametrize(
    ("change", "agrees"),
    [
        ((0.9, 0.9, 0.9, -0.9), True),  # every one within the tolerance
        (
            (9.0, 90.0, 90.0, 0.0),
            True,
        ),  # the share of the largest contrast up to each I
        ((11.0, 90.0, 90.0, 0.0), False),  # above it at the lowest
        ((9.0, 90.0, 101.0, 0.0), False),  # and at the highest
        ((99.0, 99.0, 99.0, 99.0), True),  # a uniform change, within the largest share
        ((101.0, 101.0, 101.0, 101.0), False),
    ],
)
def test_agree(change, agrees):
    """Two chi agree within the tolerance, or within a share of the contrast up to each intensity; without a share, within the tolerance alone."""
    finer = np.array([1e6, 1e7, 1e6, 0.0]) + 5e7  # contrasts 1e6, 1e7, 1e6, then chi(0)
    chi = finer - np.array(change)
    assert table_module._agree(chi, finer, 1.0, AGREE_SHARE) == agrees
    assert table_module._agree(chi, finer, 1.0, 0.0) == (max(np.abs(change)) <= 1.0)


def _mesh_call(detuning, rates):
    """table._velocity_mesh at the default count, on ZEEMAN D2 with the given rates."""
    return table_module._velocity_mesh(
        None,
        basis=ZEEMAN,
        sup=_SUP,
        line="D2",
        rates=rates,
        delta=core_detuning(ZEEMAN, detuning, table_module.DEFAULT_DETUNING_REFERENCE),
        intensity_range=(table_module.INTENSITY_MIN, table_module.INTENSITY_MAX),
    )


@pytest.mark.skipif(not native.available(), reason="native extension not built")
def test_default_mesh_refuses_hermite(monkeypatch):
    """A Gauss-Hermite rule accepted on chi(0) and wrong on chi(I) is refused by the chi(I) check."""
    monkeypatch.setattr(doppler, "HERMITE_SHARE", ACCEPT_ANY_SHARE)
    delta = core_detuning(
        ZEEMAN, REFUSED_DETUNING, table_module.DEFAULT_DETUNING_REFERENCE
    )
    tolerance = doppler_tolerance(ZEEMAN.wavelength["D2"])
    expected = doppler_mesh(
        default_velocity_points(ZEEMAN, "D2", _RATES, delta, tolerance)
    )
    x, w = _mesh_call(REFUSED_DETUNING, _RATES)
    assert x.size == REFUSED_UNIFORM_VELOCITY
    np.testing.assert_array_equal(x, expected[0])
    np.testing.assert_array_equal(w, expected[1])


def test_default_mesh_without_pole_table(monkeypatch):
    """Without the native pole table the default mesh is the uniform trapezoid of default_velocity_points."""
    monkeypatch.setattr(native, "available", lambda: False)
    delta = core_detuning(
        ZEEMAN, MESH_DETUNING, table_module.DEFAULT_DETUNING_REFERENCE
    )
    tolerance = doppler_tolerance(ZEEMAN.wavelength["D2"])
    expected = doppler_mesh(
        default_velocity_points(ZEEMAN, "D2", _RATES, delta, tolerance)
    )
    x, w = _mesh_call(MESH_DETUNING, _RATES)
    np.testing.assert_array_equal(x, expected[0])
    np.testing.assert_array_equal(w, expected[1])


@pytest.mark.skipif(not native.available(), reason="native extension not built")
def test_default_mesh_ignores_trapping():
    """The chi(I) check runs at trapping 0: a trapped table gets the mesh of its R = 0 table."""
    trapped = _RATES._replace(trapping=jnp.asarray(TRAPPING_PAIR))
    free = _mesh_call(TRAPPING_DETUNING, _RATES)
    held = _mesh_call(TRAPPING_DETUNING, trapped)
    np.testing.assert_array_equal(held[0], free[0])
    np.testing.assert_array_equal(held[1], free[1])


@pytest.mark.skipif(not native.available(), reason="native extension not built")
@pytest.mark.parametrize("detuning", TRANSFER_DETUNINGS)
def test_default_mesh_with_transfer(detuning):
    """With the excitation transfer on the default mesh is the graded one of the transfer off, and chi(I) meets the uniform one's."""
    rates = collision_rates(ZEEMAN, "D2", T_OWNER, WAIST, transfer=True)
    build = {
        "rates": rates,
        "points_per_decade": TRANSFER_DENSITY,
        "devices": CPU[:1],
    }
    table = build_chi_table(T_OWNER, WAIST, detuning, **build)
    uniform = build_chi_table(
        T_OWNER, WAIST, detuning, n_velocity=UNIFORM_VELOCITY, **build
    )
    tolerance = doppler_tolerance(ZEEMAN.wavelength["D2"])
    assert table.n_velocity == GRADED_VELOCITY[detuning]
    assert abs(table.chi_zero - uniform.chi_zero) <= tolerance
    assert np.max(np.abs(table.chi - uniform.chi)) <= tolerance


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(
            build_chi_table,
            id="poles",
            marks=pytest.mark.skipif(
                not native.available(), reason="native extension not built"
            ),
        ),
        pytest.param(_direct_table, id="direct"),
    ],
)
def test_isotope_fraction_scales_the_table(build):
    """With eta N_Rb absorbers and unchanged widths, chi(I) and chi(0) are eta times the pure cell's."""
    rates = collision_rates(
        ZEEMAN, "D2", T_OWNER, WAIST, isotope_fraction=NATURAL_FRACTION
    )
    common = {
        "n_velocity": N_VELOCITY,
        "devices": CPU,
        **CLOSURE_GRID,
    }
    pure = build(T_OWNER, WAIST, DETUNING, **common)
    natural = build(T_OWNER, WAIST, DETUNING, rates=rates, **common)
    np.testing.assert_allclose(
        natural.chi, NATURAL_FRACTION * pure.chi, rtol=ISOTOPE_RTOL, atol=0
    )
    assert natural.chi_zero == pytest.approx(
        NATURAL_FRACTION * pure.chi_zero, rel=ISOTOPE_RTOL
    )


def test_rates_override_switches_transit_off():
    """An explicit Rates replaces the cell's: without transit the nodes follow those rates."""
    rates = _RATES._replace(transit=jnp.zeros(()))
    ablated = build_chi_table(
        T_OWNER, WAIST, DETUNING, rates=rates, devices=CPU[:1], **SMALL
    )
    grid = table_intensities(1.0, 1e6, ablated.n_points)
    for k in EXACT_NODES:
        expected = complex(
            susceptibility(
                grid[k],
                basis=ZEEMAN,
                sup=_SUP,
                line="D2",
                delta=_DELTA,
                rates=rates,
                mesh=_MESH,
            )
        )
        assert ablated.chi[k] == pytest.approx(expected, rel=1e-12)
        assert ablated.chi[k] != pytest.approx(_exact(grid[k]), rel=1e-6)


@pytest.mark.skipif(not native.available(), reason="native extension not built")
def test_poles_matches_direct_table(direct):
    """The native pole table gives the JAX direct table at every node, and the same chi_zero."""
    poles = build_chi_table(T_OWNER, WAIST, DETUNING, devices=CPU, **SMALL)
    assert (poles.method, direct.method, poles.batch_size) == ("poles", "direct", None)
    error = np.max(np.abs(poles.chi - direct.chi) / np.abs(direct.chi))
    assert error <= POLES_RTOL
    assert poles.chi_zero == pytest.approx(direct.chi_zero, rel=POLES_RTOL)


@pytest.mark.skipif(not native.available(), reason="native extension not built")
def test_poles_matches_direct_on_resonance():
    """On resonance, where classes take the LU fallback, poles still give the direct table."""
    kwargs = {
        "points_per_decade": SMALL_DENSITY,
        "n_velocity": RESONANCE_VELOCITY,
        "devices": CPU,
    }
    poles = build_chi_table(T_OWNER, WAIST, RESONANCE, **kwargs)
    direct = _direct_table(T_OWNER, WAIST, RESONANCE, **kwargs)
    assert poles.method == "poles"
    error = np.max(np.abs(poles.chi - direct.chi) / np.abs(direct.chi))
    assert error <= RESONANCE_RTOL
    assert poles.chi_zero == pytest.approx(direct.chi_zero, rel=RESONANCE_RTOL)


def _two_level_chi(basis, rates, delta, intensities):
    """Doppler-averaged two-level chi(I) [N] and chi(0) on the N_VELOCITY mesh, in closed form.

    Per class chi = (N d^2 / eps0 hbar) (-w_0) (i gamma - D) / (gamma^2 + D^2 + gamma Omega^2 / Gamma_1),
    with gamma = (Gamma + Gamma_self) / 2 + Gamma_t + R, Gamma_1 = Gamma + Gamma_t + 2 R,
    w_0 = -(Gamma + Gamma_t) / Gamma_1 and D = delta - k u x, R = rates.trapping
    (docs/derivations/two-level.md, "Susceptibility and saturation intensity"; R as in
    test_steady.test_two_level_trapping).
    """
    x, w = (np.asarray(a) for a in doppler_mesh(N_VELOCITY))
    decay = basis.decay_rate["D2"]
    trapping = float(rates.trapping)
    gamma = (
        0.5 * (decay + float(rates.self_broadening)) + float(rates.transit) + trapping
    )
    gamma_1 = decay + float(rates.transit) + 2 * trapping
    d = float(delta) - float(rates.doppler_width) * x
    rabi2 = np.asarray(rabi_frequency(intensities, basis.reduced_dipole["D2"])) ** 2
    scale = (
        0.5
        * float(chi_prefactor(rates.density, basis.reduced_dipole["D2"]))
        * (decay + float(rates.transit))
        / gamma_1
    )
    numerator = 1j * gamma - d
    chi = scale * np.sum(
        w * numerator / (gamma**2 + d**2 + gamma * rabi2[:, None] / gamma_1), axis=1
    )
    return chi, complex(scale * np.sum(w * numerator / (gamma**2 + d**2)))


@pytest.mark.skipif(not native.available(), reason="native extension not built")
@pytest.mark.filterwarnings("error::UserWarning")  # no fallback to "direct"
@pytest.mark.parametrize("detuning", (DETUNING, RESONANCE, ATOM_RESONANCE))
@pytest.mark.parametrize("name", ("two_level", "two_pairs"))
def test_low_rank_poles_match_direct(name, detuning, request):
    """At r = 1 and 2 the table takes the pole method and gives the direct table and the closed form.

    Each pair of two_pairs (r = 2) holds half the atoms, so its chi is the two-level (r = 1) one.
    """
    basis = request.getfixturevalue(name)
    lab = lab_detuning(basis, detuning)
    poles = build_chi_table(T_OWNER, WAIST, lab, basis=basis, devices=CPU, **SMALL)
    direct = _direct_table(T_OWNER, WAIST, lab, basis=basis, devices=CPU, **SMALL)
    assert (poles.method, poles.batch_size) == ("poles", None)
    assert np.max(np.abs(poles.chi / direct.chi - 1)) <= LOW_RANK_POLES_RTOL
    assert poles.chi_zero == pytest.approx(direct.chi_zero, rel=LOW_RANK_POLES_RTOL)
    rates = collision_rates(basis, "D2", T_OWNER, WAIST)
    delta = core_detuning(basis, lab)
    thetas = native.velocity_theta(delta, rates, doppler_mesh(N_VELOCITY)[0])
    plan_id = native.plan(build_superoperators(basis), "D2", basis)
    status = native.poles(plan_id, thetas)["status"]
    assert np.all(status == STATUS_POLES)  # no class on the LU fallback
    grid = table_intensities(1.0, 1e6, poles.n_points)
    chi, chi_zero = _two_level_chi(basis, rates, delta, grid)
    assert np.max(np.abs(poles.chi / chi - 1)) <= TWO_LEVEL_RTOL
    assert poles.chi_zero == pytest.approx(chi_zero, rel=TWO_LEVEL_RTOL)


@pytest.mark.skipif(not native.available(), reason="native extension not built")
def test_uncoupled_falls_back_to_direct(uncoupled):
    """Below native.min_rank() (r = 0) the pole method warns and gives the direct table: chi = 0 without a dipole."""
    match = rf"rank r = {UNCOUPLED_RANK}, below MIN_RANK = {native.min_rank()}"
    with pytest.warns(UserWarning, match=match) as record:
        fallback = build_chi_table(
            T_OWNER,
            WAIST,
            DETUNING,
            basis=uncoupled,
            devices=CPU,
            **SMALL,
        )
    assert record[0].filename == __file__  # stacklevel points at the caller
    direct = _direct_table(
        T_OWNER, WAIST, DETUNING, basis=uncoupled, devices=CPU, **SMALL
    )
    assert (fallback.method, fallback.batch_size) == ("direct", direct.batch_size)
    np.testing.assert_array_equal(fallback.chi, direct.chi)
    assert fallback.chi_zero == direct.chi_zero
    assert not np.any(fallback.chi) and not fallback.chi_zero


@pytest.mark.skipif(not native.available(), reason="native extension not built")
def test_singular_class_raises():
    """Without transit and spin exchange the pole setup is singular and raises; direct is not finite.

    The direct method is no fallback there: its table fails _check_finite.
    """
    rates = _RATES._replace(transit=jnp.zeros(()), ground_relaxation=jnp.zeros(()))
    with pytest.raises(
        ValueError, match=r"singular velocity class.*no fallback exists"
    ):
        build_chi_table(T_OWNER, WAIST, DETUNING, rates=rates, **SMALL)
    with pytest.raises(RuntimeError, match="not finite"):
        _direct_table(T_OWNER, WAIST, DETUNING, rates=rates, devices=CPU, **SMALL)


def test_non_finite_table_raises():
    """A NaN node or chi_zero raises RuntimeError before the table is returned."""
    with pytest.raises(RuntimeError, match="not finite"):
        table_module._check_finite(np.array([1.0 + 0j, np.nan]), 1.0 + 0j)
    with pytest.raises(RuntimeError, match="not finite"):
        table_module._check_finite(np.array([1.0 + 0j]), complex(np.inf, 0.0))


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


@pytest.mark.parametrize("intensity", [-1.0, [1.0, np.nan]])
def test_negative_intensity_raises(table, intensity):
    """A negative or NaN intensity raises ValueError instead of extrapolating."""
    with pytest.raises(ValueError, match="must be >= 0"):
        interpolate_chi(table, intensity)


def test_hyperfine_ablation_table():
    """The hyperfine ablation table has the Zeeman chi_zero and the hyperfine chi at its nodes."""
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
    grid = table_intensities(1.0, 1e6, table.n_points)
    sup = build_superoperators(HYPERFINE)
    for k in EXACT_NODES:
        expected = complex(
            susceptibility(
                grid[k],
                basis=HYPERFINE,
                sup=sup,
                line="D2",
                delta=_DELTA,
                rates=_RATES,
                mesh=_MESH,
            )
        )
        assert table.chi[k] == pytest.approx(expected, rel=1e-12)
    assert table.chi[-1] != pytest.approx(_exact(grid[-1]), rel=1e-3)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"intensity_min": 0.0}, "0 < intensity_min"),
        ({"intensity_min": 1e6, "intensity_max": 1.0}, "0 < intensity_min"),
        ({"points_per_decade": 0}, "points_per_decade >= 1"),
        ({"intensity_max": 2.0, "points_per_decade": 1}, "1 node"),
        ({"detuning_reference": "F1_F0p"}, "F1_F0p"),
        ({"devices": []}, "at least one device"),
    ],
)
def test_invalid_arguments(kwargs, match):
    """Invalid edges, density, reference or an empty device list raise ValueError."""
    with pytest.raises(ValueError, match=match):
        build_chi_table(T_OWNER, WAIST, DETUNING, n_velocity=N_VELOCITY, **kwargs)


@pytest.mark.parametrize(
    "cell",
    [
        (0.0, WAIST, DETUNING),
        (-5.0, WAIST, DETUNING),
        (math.inf, WAIST, DETUNING),
        (T_OWNER, 0.0, DETUNING),
        (T_OWNER, -1e-3, DETUNING),
        (T_OWNER, WAIST, math.nan),
    ],
)
def test_invalid_cell_raises(cell):
    """A non-positive temperature or waist or a non-finite detuning raises, not a NaN table."""
    with pytest.raises(ValueError, match="finite temperature > 0"):
        build_chi_table(*cell, n_velocity=N_VELOCITY)


def test_table_points():
    """512 points per decade over six decades are 3073 nodes."""
    assert table_points(1.0, 1e6, 512) == GRID_POINTS
    with pytest.raises(ValueError, match="intensity_max < inf"):
        table_points(1.0, math.inf, 512)


@pytest.mark.parametrize("detuning", (DETUNING, RESONANCE))
def test_trapping_two_level_closed_form(two_level, detuning):
    """A fixed R_trap in rates gives the two-level closed form with trapping (direct method)."""
    rates = collision_rates(two_level, "D2", T_OWNER, WAIST)._replace(
        trapping=TRAPPING_RATE
    )
    table = _direct_table(
        T_OWNER,
        WAIST,
        detuning,
        basis=two_level,
        rates=rates,
        devices=CPU,
        **SMALL,
    )
    grid = table_intensities(1.0, 1e6, table.n_points)
    chi, chi_zero = _two_level_chi(
        two_level, rates, core_detuning(two_level, detuning), grid
    )
    assert np.max(np.abs(table.chi / chi - 1)) <= TWO_LEVEL_RTOL
    assert table.chi_zero == pytest.approx(chi_zero, rel=TWO_LEVEL_RTOL)


@pytest.mark.skipif(not native.available(), reason="native extension not built")
@pytest.mark.parametrize(
    "trapping", ({"trapping_factor": TRAPPING_FACTOR}, {"trapping": TRAPPING_RATE})
)
def test_trapping_poles_falls_back_to_direct(trapping):
    """With trapping on, the pole method (no R_trap term) warns and gives the direct table."""
    rates = _RATES._replace(trapping=trapping.get("trapping", 0.0))
    factor = trapping.get("trapping_factor", 0.0)
    kwargs = {
        "rates": rates,
        "trapping_factor": factor,
        "n_velocity": FALLBACK_VELOCITY,
        "devices": CPU,
        **CLOSURE_GRID,
    }
    with pytest.warns(UserWarning, match="no radiation-trapping term") as record:
        fallback = build_chi_table(T_OWNER, WAIST, DETUNING, **kwargs)
    assert record[0].filename == __file__  # stacklevel points at the caller
    direct = _direct_table(T_OWNER, WAIST, DETUNING, **kwargs)
    assert fallback.method == "direct"
    np.testing.assert_array_equal(fallback.chi, direct.chi)
    assert fallback.chi_zero == direct.chi_zero


def test_trapping_factor_table():
    """Per-F factors: each node is chi at the fixed point of trapping_fixed_point for its f_F; chi_zero is the f = 0 one."""
    kwargs = {
        "basis": HYPERFINE,
        "n_velocity": N_VELOCITY,
        "devices": CPU,
        **CLOSURE_GRID,
    }
    trapped = _direct_table(
        T_OWNER, WAIST, DETUNING, trapping_factor=TRAPPING_FACTORS, **kwargs
    )
    bare = _direct_table(T_OWNER, WAIST, DETUNING, **kwargs)
    assert trapped.chi_zero == bare.chi_zero
    point_kwargs = {
        "basis": HYPERFINE,
        "sup": build_superoperators(HYPERFINE),
        "line": "D2",
        "delta": core_detuning(HYPERFINE, DETUNING),
        "rates": collision_rates(HYPERFINE, "D2", T_OWNER, WAIST),
        "mesh": _MESH,
    }
    grid = table_intensities(
        CLOSURE_GRID["intensity_min"], CLOSURE_GRID["intensity_max"], trapped.n_points
    )
    for intensity, chi in zip(grid, trapped.chi, strict=True):
        point = trapping_fixed_point(intensity, factor=TRAPPING_FACTORS, **point_kwargs)
        assert bool(point.converged)
        rates = point_kwargs["rates"]._replace(trapping=point.rate)
        expected = susceptibility(intensity, **{**point_kwargs, "rates": rates})
        assert chi == pytest.approx(complex(expected), rel=CLOSURE_RTOL)
    assert np.all(np.abs(trapped.chi - bare.chi) > 0)


@pytest.mark.parametrize("factor", (1.0, -0.1, math.nan, (0.5, 1.0)))
def test_trapping_factor_outside_unit_interval_raises(factor):
    with pytest.raises(ValueError, match="no steady state"):
        build_chi_table(T_OWNER, WAIST, DETUNING, trapping_factor=factor, **SMALL)


def test_trapping_rate_and_factor_together_raise():
    rates = _RATES._replace(trapping=TRAPPING_RATE)
    with pytest.raises(ValueError, match="not both"):
        build_chi_table(
            T_OWNER,
            WAIST,
            DETUNING,
            rates=rates,
            trapping_factor=TRAPPING_FACTOR,
            **SMALL,
        )


def test_negative_trapping_rate_raises():
    rates = _RATES._replace(trapping=-TRAPPING_RATE)
    with pytest.raises(ValueError, match="negative radiation-trapping rate"):
        build_chi_table(T_OWNER, WAIST, DETUNING, rates=rates, **SMALL)


def test_unconverged_trapping_raises(monkeypatch):
    """A fixed point cut short of TRAPPING_RTOL raises RuntimeError before the table is returned."""
    monkeypatch.setattr(susceptibility_module, "TRAPPING_MAX_STEPS", 1)
    with pytest.raises(RuntimeError, match="did not converge at 3 intensities"):
        _direct_table(
            T_OWNER,
            WAIST,
            DETUNING,
            basis=HYPERFINE,
            trapping_factor=TRAPPING_FACTOR,
            n_velocity=FALLBACK_VELOCITY,
            devices=CPU,
            **CLOSURE_GRID,
        )
