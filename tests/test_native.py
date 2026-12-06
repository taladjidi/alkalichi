"""Tests of the native CPU backend: reduced system arrays, parity split, ordering and plans."""

import concurrent.futures
import ctypes
import ctypes.util
import dataclasses
import functools
import pathlib
import platform

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import native
from alkalichi.basis import build_basis
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import (
    _velocity_cubic,
    chi_prefactor,
    coherence,
    coherence_slope,
    collision_rates,
    core_detuning,
    intensity_slope,
    linear_susceptibility,
    rabi_frequency,
    susceptibility,
)
from alkalichi.table import table_intensities
from conftest import (
    ATOM_RESONANCE,
    OWNER_DETUNING as DELTA_LAB,
    OWNER_TEMPERATURE as TEMPERATURE,
    OWNER_WAIST as WAIST,
    STATUS_FALLBACK,
    STATUS_POLES,
    TWO_LEVEL_RANK,
    UNCOUPLED_RANK,
    build_driver,
    destroy,
    direct,
    lab_detuning,
)

# Rb87 D2 Zeeman live order of the 6-term reduced pattern (53 live states), frozen from the reduction.
ZEEMAN_ORDER = (
    11, 5, 23, 25, 24, 26, 41, 10, 42, 12, 27, 29, 50, 28, 30, 8, 49, 37, 39, 48, 14, 38, 40, 7, 47, 13,
    35, 46, 19, 17, 33, 31, 52, 22, 2, 1, 4, 20, 18, 0, 6, 3, 9, 15, 16, 21, 32, 34, 36, 43, 44, 45, 51,
)  # fmt: skip
OMEGAS = (1e7, 1e9)  # rad/s
AK_PLAN_ERROR = 5  # ak_status AK_E_PLAN in backend.h
AK_SHAPE_ERROR = 1  # ak_status AK_E_SHAPE in backend.h
ZEEMAN_SIZE = 53  # reduced Rb87 D2 Zeeman system, states
ZEEMAN_NNZ = 355  # nonzeros of the reduced Rb87 D2 Zeeman pattern
UNREDUCED_SIZE = 106  # unreduced Rb87 D2 Zeeman system, states
TABLE_INDICES = (
    0,
    1536,
    2661,
    3072,
)  # intensity nodes of table_intensities(1, 1e6, 3073)
DOPPLER_POINTS = 21  # velocity nodes of doppler_mesh(21): 4 x 21 = 84 systems
DIRECT_RTOL = 1e-11  # relative; measured 3.18e-12
FLOAT32_BAND = (5e-7, 5e-5)  # relative; measured 5.19e-6 on these 84 systems
INTENSITY_MIN = (
    1.0  # W/m^2; table_intensities lower edge, as alkalichi/table.py INTENSITY_MIN
)
INTENSITY_MAX = (
    1.0e6  # W/m^2; table_intensities upper edge, as alkalichi/table.py INTENSITY_MAX
)
INTENSITY_NODES = 3073  # nodes of the table intensity grid (N2 spec, test 1)
TANGENT_SCALE = (
    0.0,
    1e6,
    0.0,
    1e5,
    1e4,
    1e3,
)  # per-component scale of the random tangents; Rabi 0
TANGENT_SEED = 0  # numpy default_rng seed of the tangent directions
TANGENT_DIRECTIONS = 3  # random tangent directions per system
TANGENT_SYSTEMS = 83  # tail batch: not a multiple of any SIMD width
POLE_POINTS = 23  # velocity nodes of doppler_mesh(23), pole tests (N3 spec)
POLE_INDICES = (
    0,
    1536,
    3072,
)  # intensity nodes of table_intensities(1, 1e6, 3073), pole test 1
POLE_RTOL = 1e-12  # relative to max |S_ref|; measured 1.12e-14 on the reduced 17-pole form (Note 5)
CONCURRENT_CALLS = 4  # Python threads calling ak_table at once (pool busy path)
TABLE_CLASSES = 41  # velocity nodes of doppler_mesh(41), table tests (N4 spec, test 1)
TABLE_RTOL = {
    "zeeman": 7e-13,
    "hyperfine": 2e-13,
}  # relative to max |chi_ref|, ~10x the larger of two machines (41 classes, nodes [::16] of 3073, -2 GHz): Zeeman 1.54e-15 on arm64 (M3 Max), 6.73e-14 on x86 (Ryzen 3 4100, openblas); hyperfine 1.51e-14 and 1.36e-14
TABLE_STRIDE = (
    16  # every 16th table intensity node in the N2 LU reference (193 of 3073)
)
NONFINITE_CLASS = 3  # velocity class given a NaN or inf theta in the non-finite tests
UNKNOWN_PLAN = -1  # plan id never returned by ak_plan_create
STALE_ABI_VERSION = 2  # reported by tests/native/stale_abi.cpp
STALE_ABI_SOURCE = pathlib.Path(__file__).parent / "native" / "stale_abi.cpp"
FALLBACK_RTOL = 1e-12  # N4 spec test 3 (ORCH: 1e-11 if it fails); measured 1.23e-15 (Zeeman, 4 nodes, -2 GHz)
FLOAT32_CLASSES = (
    23  # velocity nodes of doppler_mesh(23), float32 band (N4 spec, test 4)
)
FLOAT32_PREF_BAND = (
    6e-11,
    6e-9,
)  # N4 spec test 4: absolute max |chi_f32 - chi_f64| * pref; measured 7.05e-10 Zeeman, 6.25e-10 hyperfine (23 classes, 3073 nodes, -2 GHz)
JAX_RTOL = 1e-12  # relative to max |chi_jax| (JAX chi already carries pref); measured 1.74e-14 Zeeman, 3.91e-14 hyperfine (41 classes, 64 log-spaced nodes)
JAX_NODES = 64  # intensity nodes of the JAX reference, log-spaced over [INTENSITY_MIN, INTENSITY_MAX]
SUM_RTOL = 1e-13  # relative to |sum_v w_v pole_v|; measured 6e-19 slope, 7e-19 cubic (Zeeman and hyperfine)
MIXED_COND_MAX = 1e3  # cond_max that splits hyperfine (41 classes) into 30 status 0 and 11 status 1 (N4 spec test 4)
CLOSED_FORM_RTOL = (
    1e-12  # relative per class; measured 3.1e-16 (chi0), 2.48e-15 (slope) (Note 5)
)
TABLE_TANGENT_RTOL = 1e-11  # relative to max |dchi_ref| (N5 spec test 1); measured 1.50e-14 Zeeman (23 classes, nodes 0/1536/3072, d/dT)
TANGENT_FALLBACK_RTOL = 1e-11  # relative to max |dchi| (N5 spec test 2); measured 2.70e-13 Zeeman (23 classes, nodes 0/1536/3072, d/dT)
# relative to max |reference|; pole_susceptibility and the FFI run on the CPU whatever the default
# device, only collision_rates (in the test's triple) runs on the accelerator; measured 1.37e-15
# max over chi, chi_zero, slope, jvp and jacfwd on the box (RTX 3050), margin 1e-12 kept
ACCELERATOR_DEFAULT_RTOL = 1e-12
ACCELERATOR_DEVICES = [d for d in jax.devices() if d.platform != "cpu"]
POLE_JVP_RTOL = 1e-10  # relative to max |reference| (N6 spec); measured on chi, chi_zero, intensity_slope: values 1.30e-14, 9.3e-16, 8.6e-15, d/dT 1.52e-14, 7.8e-16, 8.9e-15 (Zeeman, 23 classes, nodes 0/1536/3072)
LOW_RANK_JVP_RTOL = 1e-13  # same comparison at r = 1 and 2 (two_level, two_pairs, LOW_RANK_DETUNINGS); measured 1.9e-15 (two_level, Delta = 0, d intensity_slope / dT), 50x margin
# Hz from F2_F3p; on a hand-built atom (energies 0) 0 Hz is Delta / 2 pi = -2.369 GHz (measured)
LOW_RANK_DETUNINGS = (DELTA_LAB, 0.0, ATOM_RESONANCE)
# norm-wise max|f32 - f64| / max|f64|; measured 8.95e-6 on arm64 (per-element is
# meaningless here: some tangent entries are ~1e-10 of the largest)
F32_TANGENT_BAND = (1e-6, 1e-4)
TRAPPING_RATE = (
    1e6  # s^-1; any nonzero radiation-trapping rate, about the closure at f = 0.9
)
THETA_JIT_RTOL = (
    1e-15  # relative; jit rounds delta - k u x differently from eager, measured 2.0e-16
)
BASELINE_ENV = "ALKALICHI_CPU_BASELINE"  # BASELINE_ON: baseline kernels on an AVX2 CPU (native/cpu/isa.h)
BASELINE_ON = "1"  # BASELINE_ON in native/cpu/isa.h; any other value keeps AVX2
BASELINE_OFF_VALUES = ("0", "")  # values that must not force the baseline
# (chi, dchi) relative to max |chi|, max |dchi| between the AVX2 and baseline kernels: 10-15x the
# agreement measured on the box (Ryzen 3 4100, Zen 2): float64 4.81e-16, 3.21e-16; float32
# 1.72e-7, 1.72e-7 (Zeeman, 41 classes).
ISA_RTOL = {"float64": (5e-15, 5e-15), "float32": (2e-6, 2e-6)}
CPUINFO = pathlib.Path(
    "/proc/cpuinfo"
)  # Linux: the "flags" line lists the CPU's extensions
AVX2_FLAGS = {"avx2", "fma"}  # what avx2_selected needs (native/cpu/isa.h)
X86_MACHINES = ("x86_64", "AMD64")  # CMakeLists.txt defines AK_HAVE_AVX2 on these

skip_without_library = pytest.mark.skipif(
    not native.available(), reason="native extension not built"
)


def _basis(name, request):
    if name in ("two_level", "two_pairs", "open_lambda"):
        return request.getfixturevalue(name)
    return build_basis("Rb87", ("D2",), name)


@pytest.mark.parametrize(
    ("name", "sizes"),
    [
        ("zeeman", (29, 24, 17, 17)),
        ("hyperfine", (20, 16, 14, 14)),
        ("two_level", (2, 2, 1, 1)),
        ("two_pairs", (4, 4, 2, 2)),
        ("open_lambda", (5, 4, 3, 3)),
    ],
)
def test_parity_split(name, sizes, request):
    basis = _basis(name, request)
    arrays = native.system_arrays(build_superoperators(basis), "D2", basis)
    got = (
        arrays["even"].size,
        arrays["odd"].size,
        arrays["p_e"].shape[1],
        arrays["p_o"].shape[1],
    )
    assert got == sizes


def test_zeeman_order():
    basis = build_basis("Rb87", ("D2",), "zeeman")
    arrays = native.system_arrays(build_superoperators(basis), "D2", basis)
    assert np.array_equal(arrays["order"], np.array(ZEEMAN_ORDER))


@skip_without_library
def test_plan_create_destroy(two_level):
    plan_id = native.plan(build_superoperators(two_level), "D2", two_level)
    assert isinstance(plan_id, int) and plan_id >= 0
    assert destroy(plan_id) == 0
    assert destroy(plan_id) == AK_PLAN_ERROR


@skip_without_library
def test_plan_open_lambda(open_lambda):
    arrays = native.system_arrays(build_superoperators(open_lambda), "D2", open_lambda)
    status, plan_id = native._create_plan(arrays)
    assert status == 0
    sizes = (
        arrays["even"].size,
        arrays["odd"].size,
        arrays["p_e"].shape[1],
        arrays["p_o"].shape[1],
    )
    assert sizes == (5, 4, 3, 3)
    assert destroy(plan_id) == 0


@skip_without_library
def test_plan_zeeman():
    basis = build_basis("Rb87", ("D2",), "zeeman")
    plan_id = native.plan(build_superoperators(basis), "D2", basis)
    assert destroy(plan_id) == 0


def test_reduced_matches_coherence():
    basis = build_basis("Rb87", ("D2",), "zeeman")
    sup = build_superoperators(basis)
    arrays = native.system_arrays(sup, "D2", basis)
    rates = collision_rates(basis, "D2", TEMPERATURE, WAIST)
    points = ((float(core_detuning(basis, DELTA_LAB, "F2_F3p")), 1e7), (0.0, 1e9))
    for delta, omega in points:
        theta = np.array(
            [
                1.0,
                delta,
                omega,
                rates.self_broadening,
                rates.transit,
                rates.ground_relaxation,
            ],
            dtype=float,
        )
        a_red, b_red, ro_red = _dense_from_arrays(arrays, theta)
        reduced = ro_red @ np.linalg.solve(a_red, b_red)
        reference = complex(
            coherence(omega, sup=sup, line="D2", detuning=delta, rates=rates)
        )
        assert abs(reduced - reference) <= 1e-11 * abs(reference)


@skip_without_library
def test_plan_rejects_broken_parity(two_level):
    arrays = native.system_arrays(build_superoperators(two_level), "D2", two_level)
    k = int(np.flatnonzero(arrays["values"][2])[0])
    arrays["values"][0, k] = arrays["values"][
        2, k
    ]  # a Rabi entry in a sector-preserving term
    status, _ = native._create_plan(arrays)
    assert status == AK_SHAPE_ERROR


def _dense_from_arrays(arrays, theta):
    """Dense reduced (A, b, readout) from the ABI arrays at theta."""
    n = arrays["order"].size
    a = np.zeros((n, n))
    a[arrays["row"], arrays["col"]] = theta @ arrays["values"]
    readout = arrays["readout"].view(np.complex128)[:, 0]
    return a, theta @ arrays["rhs"], readout


def test_reflection_reduces_zeeman():
    basis = build_basis("Rb87", ("D2",), "zeeman")
    sup = build_superoperators(basis)
    arrays = native.system_arrays(sup, "D2", basis)
    assert arrays["order"].size == ZEEMAN_SIZE
    assert arrays["values"].shape[1] == ZEEMAN_NNZ
    rates = collision_rates(basis, "D2", TEMPERATURE, WAIST)
    terms = native._term_matrices(sup, "D2")
    rhs = native._term_rhs(np.asarray(sup.thermal, dtype=float))
    readout = np.asarray(sup.readout["D2"])
    deltas = (float(core_detuning(basis, DELTA_LAB, "F2_F3p")), 0.0)
    for delta in deltas:
        for omega in OMEGAS:
            theta = np.array(
                [
                    1.0,
                    delta,
                    omega,
                    rates.self_broadening,
                    rates.transit,
                    rates.ground_relaxation,
                ],
                dtype=float,
            )
            a = np.einsum("p,pij->ij", theta, terms)
            x = np.linalg.solve(a, theta @ rhs)
            reference = readout @ x
            a_red, b_red, ro_red = _dense_from_arrays(arrays, theta)
            reduced = ro_red @ np.linalg.solve(a_red, b_red)
            assert abs(reduced - reference) <= 1e-12 * abs(reference)


def test_reflection_fallback():
    basis = build_basis("Rb87", ("D2",), "zeeman")
    sup = build_superoperators(basis)
    d = np.array(sup.detuning["D2"])
    d[2, 2] += 1.0  # breaks the reflection symmetry
    broken = dataclasses.replace(sup, detuning={**sup.detuning, "D2": d})
    assert native.system_arrays(broken, "D2", basis)["order"].size == UNREDUCED_SIZE


def test_library_path_absent():
    assert native._library_path("_alkalichi_absent") is None


def _table_thetas(basis, rates):
    """84 theta rows: table intensity nodes x Doppler nodes, detuning delta - k u per class."""
    delta = float(core_detuning(basis, DELTA_LAB, "F2_F3p"))
    intensities = table_intensities(INTENSITY_MIN, INTENSITY_MAX, INTENSITY_NODES)[
        list(TABLE_INDICES)
    ]
    velocities, _ = doppler_mesh(DOPPLER_POINTS)
    rows = []
    for intensity in intensities:
        omega = float(rabi_frequency(intensity, basis.reduced_dipole["D2"]))
        for velocity in velocities:
            detuning = delta - rates.doppler_width * velocity
            rows.append(
                (
                    1.0,
                    detuning,
                    omega,
                    rates.self_broadening,
                    rates.transit,
                    rates.ground_relaxation,
                )
            )
    return np.array(rows, dtype=float)


def _zeeman_case():
    """Basis, superoperators, reduced plan id and the 84 table thetas of the Rb87 D2 Zeeman system."""
    basis = build_basis("Rb87", ("D2",), "zeeman")
    sup = build_superoperators(basis)
    rates = collision_rates(basis, "D2", TEMPERATURE, WAIST)
    return basis, sup, native.plan(sup, "D2", basis), _table_thetas(basis, rates)


def _unreduced_readouts(sup, thetas):
    """Dense unreduced readouts: np.linalg.solve of the 106 system at each theta."""
    terms = native._term_matrices(sup, "D2")
    rhs = native._term_rhs(np.asarray(sup.thermal, dtype=float))
    readout = np.asarray(sup.readout["D2"])
    out = []
    for theta in thetas:
        a = np.einsum("p,pij->ij", theta, terms)
        out.append(readout @ np.linalg.solve(a, theta @ rhs))
    return np.array(out)


def _refined_solve(a, rhs):
    """np.linalg.solve plus one step of iterative refinement in float64."""
    x = np.linalg.solve(a, rhs)
    return x + np.linalg.solve(a, rhs - a @ x)


def _reduced_tangents(arrays, thetas, dtheta):
    """Dense reduced tangent readouts [n_dir, B]: dx = solve(A, db - dA x), readout . dx."""
    out = np.empty(dtheta.shape[:2], dtype=np.complex128)
    for k, theta in enumerate(thetas):
        a, b, readout = _dense_from_arrays(arrays, theta)
        x = _refined_solve(a, b)
        for d in range(dtheta.shape[0]):
            direction = dtheta[d, k]
            da = np.zeros_like(a)
            da[arrays["row"], arrays["col"]] = direction @ arrays["values"]
            dx = _refined_solve(a, direction @ arrays["rhs"] - da @ x)
            out[d, k] = readout @ dx
    return out


def _tangent_inputs():
    """Basis, superoperators, plan, 83 table thetas and 3 random tangents (fixed seed)."""
    basis, sup, plan_id, thetas = _zeeman_case()
    rng = np.random.default_rng(TANGENT_SEED)
    shape = (TANGENT_DIRECTIONS, TANGENT_SYSTEMS, native.N_TERMS)
    dtheta = rng.standard_normal(shape) * np.array(TANGENT_SCALE)
    return basis, sup, plan_id, thetas[:TANGENT_SYSTEMS], dtheta


@skip_without_library
def test_direct_matches_dense():
    _, sup, plan_id, thetas = _zeeman_case()
    readout, _ = direct(plan_id, thetas)
    reference = _unreduced_readouts(sup, thetas)
    error = np.max(np.abs(readout - reference) / np.abs(reference))
    assert error <= DIRECT_RTOL


@skip_without_library
def test_direct_float32_band():
    _, sup, plan_id, thetas = _zeeman_case()
    readout, _ = direct(plan_id, thetas, precision="float32")
    reference = _unreduced_readouts(sup, thetas)
    error = np.max(np.abs(readout - reference) / np.abs(reference))
    assert FLOAT32_BAND[0] <= error <= FLOAT32_BAND[1]


@skip_without_library
def test_direct_tangent():
    basis, sup, plan_id, thetas, dtheta = _tangent_inputs()
    arrays = native.system_arrays(sup, "D2", basis)
    _, dreadout = direct(plan_id, thetas, dtheta)
    reference = _reduced_tangents(arrays, thetas, dtheta)
    error = np.max(np.abs(dreadout - reference) / np.abs(reference))
    assert error <= DIRECT_RTOL


@skip_without_library
def test_direct_tangent_float32_band():
    _, _, plan_id, thetas, dtheta = _tangent_inputs()
    _, reference = direct(plan_id, thetas, dtheta)
    _, single = direct(plan_id, thetas, dtheta, precision="float32")
    error = np.max(np.abs(single - reference)) / np.max(np.abs(reference))
    assert F32_TANGENT_BAND[0] <= error <= F32_TANGENT_BAND[1]


@skip_without_library
def test_direct_rejects_rabi_tangent():
    _, _, plan_id, thetas = _zeeman_case()
    dtheta = np.zeros((1, *thetas.shape))
    dtheta[..., 2] = 1.0
    with pytest.raises(RuntimeError):
        direct(plan_id, thetas, dtheta)


def test_direct_rejects_bad_shapes():
    for shape in ((84,), (84, 5), (6,)):
        with pytest.raises(ValueError):
            direct(0, np.zeros(shape))


def _pole_case():
    """Zeeman plan, rates, detuning and Doppler mesh of the pole tests (POLE_POINTS classes)."""
    basis, sup, plan_id, _ = _zeeman_case()
    rates = collision_rates(basis, "D2", TEMPERATURE, WAIST)
    delta = float(core_detuning(basis, DELTA_LAB, "F2_F3p"))
    nodes, weights = doppler_mesh(POLE_POINTS)
    return basis, sup, plan_id, rates, delta, nodes, weights


def _class_thetas(rates, delta, nodes, omega):
    """One theta row per Doppler class x, detuned by delta - k u x."""
    rows = [
        (
            1.0,
            delta - rates.doppler_width * x,
            omega,
            rates.self_broadening,
            rates.transit,
            rates.ground_relaxation,
        )
        for x in nodes
    ]
    return np.array(rows, dtype=float)


@skip_without_library
def test_poles_match_dense():
    basis, sup, plan_id, rates, delta, nodes, weights = _pole_case()
    intensities = table_intensities(INTENSITY_MIN, INTENSITY_MAX, INTENSITY_NODES)[
        list(POLE_INDICES)
    ]
    poles = native.poles(plan_id, _class_thetas(rates, delta, nodes, 0.0))
    assert np.all(poles["status"] == 0)
    native_sums, dense_sums = [], []
    for intensity in intensities:
        omega = float(rabi_frequency(intensity, basis.reduced_dipole["D2"]))
        thetas = _class_thetas(rates, delta, nodes, omega)
        pole_terms = poles["gamma"] / (1.0 - omega**2 * poles["mu"])
        native_sums.append(np.sum(weights[:, None] * pole_terms))
        readout = _unreduced_readouts(sup, thetas)
        dense_sums.append(np.sum(weights * readout / omega))
    native_sums = np.array(native_sums)
    dense_sums = np.array(dense_sums)
    error = np.max(np.abs(native_sums - dense_sums)) / np.max(np.abs(dense_sums))
    assert error <= POLE_RTOL


@skip_without_library
def test_closed_forms():
    _, sup, plan_id, rates, delta, nodes, _ = _pole_case()
    poles = native.poles(plan_id, _class_thetas(rates, delta, nodes, 0.0))
    slope = np.array(
        [
            coherence_slope(sup, "D2", delta - rates.doppler_width * x, rates)
            for x in nodes
        ]
    )
    cubic = np.array(
        [
            _velocity_cubic(x, sup=sup, line="D2", delta=delta, rates=rates)
            for x in nodes
        ]
    )
    assert np.all(np.abs(poles["slope"] - slope) <= CLOSED_FORM_RTOL * np.abs(slope))
    assert np.all(np.abs(poles["cubic"] - cubic) <= CLOSED_FORM_RTOL * np.abs(cubic))


@skip_without_library
def test_poles_fallback_flag():
    _, _, plan_id, rates, delta, nodes, _ = _pole_case()
    thetas = _class_thetas(rates, delta, nodes, 0.0)
    default = native.poles(plan_id, thetas)
    fallback = native.poles(plan_id, thetas, cond_max=1.0)
    assert np.all(fallback["status"] == 1)
    assert np.all(fallback["mu"] == 0.0)
    np.testing.assert_array_equal(fallback["slope"], default["slope"])
    np.testing.assert_array_equal(fallback["cubic"], default["cubic"])


def _table_case(name):
    """Basis, plan id, rates and detuning of a table test (Rb87 D2, DELTA_LAB)."""
    basis = build_basis("Rb87", ("D2",), name)
    sup = build_superoperators(basis)
    rates = collision_rates(basis, "D2", TEMPERATURE, WAIST)
    delta = float(core_detuning(basis, DELTA_LAB, "F2_F3p"))
    return basis, native.plan(sup, "D2", basis), rates, delta


def _table_rabi(basis):
    """Rabi frequency of every node of the table intensity grid."""
    intensities = table_intensities(INTENSITY_MIN, INTENSITY_MAX, INTENSITY_NODES)
    return np.array(
        [float(rabi_frequency(i, basis.reduced_dipole["D2"])) for i in intensities]
    )


def _direct_chi(plan_id, rates, delta, nodes, weights, rabi):
    """Reference chi_k = sum_v w_v readout_kv / Omega_k, one N2 LU batch over (k, v)."""
    thetas = np.concatenate(
        [_class_thetas(rates, delta, nodes, omega) for omega in rabi]
    )
    readout, _ = direct(plan_id, thetas)
    return np.sum(weights * readout.reshape(len(rabi), len(nodes)), axis=1) / rabi


@skip_without_library
@pytest.mark.parametrize("name", ["zeeman", "hyperfine"])
def test_table_matches_direct(name):
    basis, plan_id, rates, delta = _table_case(name)
    nodes, weights = doppler_mesh(TABLE_CLASSES)
    rabi = _table_rabi(basis)[::TABLE_STRIDE]
    thetas = _class_thetas(rates, delta, nodes, 0.0)
    table = native.table(plan_id, thetas, weights, rabi)
    assert np.all(table["status"] == 0)
    reference = _direct_chi(plan_id, rates, delta, nodes, weights, rabi)
    error = np.max(np.abs(table["chi"] - reference)) / np.max(np.abs(reference))
    assert error <= TABLE_RTOL[name]


@skip_without_library
def test_table_weak_field_limit():
    _, plan_id, rates, delta = _table_case("zeeman")
    nodes, weights = doppler_mesh(TABLE_CLASSES)
    thetas = _class_thetas(rates, delta, nodes, 0.0)
    poles = native.poles(plan_id, thetas)
    assert np.all(poles["status"] == 0)
    limit = np.sum(weights * np.sum(poles["gamma"], axis=1))
    table = native.table(plan_id, thetas, weights, np.array([0.0]))
    assert abs(table["chi"][0] - limit) / abs(limit) <= TABLE_RTOL["zeeman"]


@skip_without_library
def test_pole_sums_matches_table():
    basis, plan_id, rates, delta = _table_case("zeeman")
    nodes, weights = doppler_mesh(TABLE_CLASSES)
    rabi = _table_rabi(basis)[list(TABLE_INDICES)]
    thetas = _class_thetas(rates, delta, nodes, 0.0)
    reference = native.table(plan_id, thetas, weights, rabi)
    call = jax.jit(lambda t, w, r: native.pole_sums(t, w, r, plan_id, "float64"))
    chi, slope, cubic, status = call(*native._on_cpu(thetas, weights, rabi))
    np.testing.assert_array_equal(np.asarray(status), reference["status"])
    np.testing.assert_array_equal(
        np.asarray(chi).view(np.complex128)[:, 0], reference["chi"]
    )
    assert complex(*np.asarray(slope)) == reference["slope"]
    assert complex(*np.asarray(cubic)) == reference["cubic"]


@skip_without_library
def test_pole_sums_vmap_over_rabi():
    basis, plan_id, rates, delta = _table_case("zeeman")
    nodes, weights = doppler_mesh(TABLE_CLASSES)
    rabi = _table_rabi(basis)[list(TABLE_INDICES)]
    thetas = _class_thetas(rates, delta, nodes, 0.0)
    batched = jax.vmap(
        lambda r: native.pole_sums(thetas, weights, r[None], plan_id, "float64")[0]
    )(rabi)
    whole = native.pole_sums(thetas, weights, rabi, plan_id, "float64")[0]
    np.testing.assert_array_equal(np.asarray(batched)[:, 0], np.asarray(whole))


@skip_without_library
def test_ffi_rejects_short_slope():
    _, plan_id, rates, delta = _table_case("zeeman")
    nodes, weights = doppler_mesh(TABLE_CLASSES)
    thetas = _class_thetas(rates, delta, nodes, 0.0)
    shapes = (
        jax.ShapeDtypeStruct((1, 2), np.float64),
        jax.ShapeDtypeStruct((1,), np.float64),  # slope must be [2]
        jax.ShapeDtypeStruct((2,), np.float64),
        jax.ShapeDtypeStruct((nodes.shape[0],), np.int32),
    )
    call = jax.ffi.ffi_call(native.FFI_TABLE, shapes)
    with pytest.raises(Exception, match="slope"):
        out = call(
            thetas,
            weights,
            np.ones(1),
            plan=np.int64(plan_id),
            precision=np.int32(0),
        )
        out[0].block_until_ready()


@skip_without_library
def test_table_concurrent_calls():
    """Concurrent calls share the persistent pool or fall back to their own threads."""
    basis, plan_id, rates, delta = _table_case("zeeman")
    nodes, weights = doppler_mesh(TABLE_CLASSES)
    rabi = _table_rabi(basis)
    thetas = _class_thetas(rates, delta, nodes, 0.0)
    serial = native.table(plan_id, thetas, weights, rabi)["chi"]
    with concurrent.futures.ThreadPoolExecutor(CONCURRENT_CALLS) as executor:
        results = list(
            executor.map(
                lambda _: native.table(plan_id, thetas, weights, rabi)["chi"],
                range(CONCURRENT_CALLS * 4),
            )
        )
    for chi in results:
        np.testing.assert_array_equal(chi, serial)


@skip_without_library
def test_pole_sums_destroyed_plan_raises(open_lambda):
    """A plan destroyed after compilation makes the FFI call fail with AK_E_PLAN."""
    plan_id = native.plan(build_superoperators(open_lambda), "D2", open_lambda)
    nodes, weights = doppler_mesh(TABLE_CLASSES)
    args = native._on_cpu(
        np.zeros((nodes.shape[0], native.N_TERMS)), weights, np.ones(1)
    )
    compiled = (
        jax.jit(
            functools.partial(native.pole_sums, plan_id=plan_id, precision="float64")
        )
        .lower(*args)
        .compile()
    )
    assert destroy(plan_id) == 0
    with pytest.raises(Exception, match=f"status {AK_PLAN_ERROR}"):
        compiled(*args)[0].block_until_ready()


@skip_without_library
def test_table_fallback_matches():
    basis, plan_id, rates, delta = _table_case("zeeman")
    nodes, weights = doppler_mesh(TABLE_CLASSES)
    rabi = _table_rabi(basis)[list(TABLE_INDICES)]
    thetas = _class_thetas(rates, delta, nodes, 0.0)
    fallback = native.table(plan_id, thetas, weights, rabi, cond_max=1.0)
    default = native.table(plan_id, thetas, weights, rabi)
    assert np.all(fallback["status"] == 1)
    assert np.all(default["status"] == 0)
    error = np.max(np.abs(fallback["chi"] - default["chi"])) / np.max(
        np.abs(default["chi"])
    )
    assert error <= FALLBACK_RTOL


@skip_without_library
def test_table_float32_band():
    basis, plan_id, rates, delta = _table_case("zeeman")
    nodes, weights = doppler_mesh(FLOAT32_CLASSES)
    rabi = _table_rabi(basis)
    thetas = _class_thetas(rates, delta, nodes, 0.0)
    pref = chi_prefactor(rates.density, basis.reduced_dipole["D2"])
    double = native.table(plan_id, thetas, weights, rabi)
    single = native.table(plan_id, thetas, weights, rabi, precision="float32")
    assert np.all(single["status"] == 0)
    error = pref * np.max(np.abs(single["chi"] - double["chi"]))
    assert FLOAT32_PREF_BAND[0] <= error <= FLOAT32_PREF_BAND[1]


@skip_without_library
@pytest.mark.parametrize("name", ["zeeman", "hyperfine"])
def test_table_matches_jax(name):
    basis, plan_id, rates, delta = _table_case(name)
    sup = build_superoperators(basis)
    nodes, weights = doppler_mesh(TABLE_CLASSES)
    intensities = np.geomspace(INTENSITY_MIN, INTENSITY_MAX, JAX_NODES)
    rabi = np.array(
        [float(rabi_frequency(i, basis.reduced_dipole["D2"])) for i in intensities]
    )
    thetas = _class_thetas(rates, delta, nodes, 0.0)
    table = native.table(plan_id, thetas, weights, rabi)
    assert np.all(table["status"] == 0)
    jax_chi = np.array(
        [
            complex(
                susceptibility(
                    i,
                    basis=basis,
                    sup=sup,
                    line="D2",
                    delta=delta,
                    rates=rates,
                    mesh=(nodes, weights),
                )
            )
            for i in intensities
        ]
    )
    pref = chi_prefactor(rates.density, basis.reduced_dipole["D2"])
    error = np.max(np.abs(pref * table["chi"] - jax_chi)) / np.max(np.abs(jax_chi))
    assert error <= JAX_RTOL


@skip_without_library
def test_table_slope_cubic():
    basis, plan_id, rates, delta = _table_case("zeeman")
    nodes, weights = doppler_mesh(TABLE_CLASSES)
    rabi = _table_rabi(basis)[list(TABLE_INDICES)]
    thetas = _class_thetas(rates, delta, nodes, 0.0)
    table = native.table(plan_id, thetas, weights, rabi)
    poles = native.poles(plan_id, thetas)
    assert np.all(poles["status"] == 0)
    slope = np.sum(weights * poles["slope"])
    cubic = np.sum(weights * poles["cubic"])
    assert abs(table["slope"] - slope) <= SUM_RTOL * abs(slope)
    assert abs(table["cubic"] - cubic) <= SUM_RTOL * abs(cubic)
    fallback = native.table(plan_id, thetas, weights, rabi, cond_max=1.0)
    assert np.all(fallback["status"] == 1)
    assert abs(fallback["slope"] - table["slope"]) <= SUM_RTOL * abs(table["slope"])
    assert abs(fallback["cubic"] - table["cubic"]) <= SUM_RTOL * abs(table["cubic"])


@skip_without_library
def test_table_mixed_status():
    basis, plan_id, rates, delta = _table_case("hyperfine")
    nodes, weights = doppler_mesh(TABLE_CLASSES)
    rabi = _table_rabi(basis)[list(TABLE_INDICES)]
    thetas = _class_thetas(rates, delta, nodes, 0.0)
    mixed = native.table(plan_id, thetas, weights, rabi, cond_max=MIXED_COND_MAX)
    default = native.table(plan_id, thetas, weights, rabi)
    assert np.all(default["status"] == 0)
    is_fallback = mixed["status"] == 1
    assert np.count_nonzero(mixed["status"] == 0) > 0
    assert np.count_nonzero(is_fallback) > 0
    alone = np.where(is_fallback, weights, 0.0)
    pole_alone = native.table(plan_id, thetas, alone, rabi)
    fallback_alone = native.table(plan_id, thetas, alone, rabi, cond_max=MIXED_COND_MAX)
    scale = np.max(np.abs(pole_alone["chi"]))
    error = np.max(np.abs(mixed["chi"] - default["chi"])) / scale
    assert error <= FALLBACK_RTOL
    error_alone = np.max(np.abs(fallback_alone["chi"] - pole_alone["chi"])) / scale
    assert error_alone <= FALLBACK_RTOL


@skip_without_library
def test_table_float32_fallback():
    basis, plan_id, rates, delta = _table_case("zeeman")
    nodes, weights = doppler_mesh(FLOAT32_CLASSES)
    rabi = _table_rabi(basis)
    thetas = _class_thetas(rates, delta, nodes, 0.0)
    pref = chi_prefactor(rates.density, basis.reduced_dipole["D2"])
    double = native.table(plan_id, thetas, weights, rabi)
    single = native.table(
        plan_id, thetas, weights, rabi, precision="float32", cond_max=1.0
    )
    assert np.all(single["status"] == 1)
    error = pref * np.max(np.abs(single["chi"] - double["chi"]))
    assert FLOAT32_PREF_BAND[0] <= error <= FLOAT32_PREF_BAND[1]


@skip_without_library
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_table_baseline_kernels_match(precision, monkeypatch):
    """The AVX2 and baseline Omega evaluations agree; skipped where AVX2 cannot run."""
    monkeypatch.delenv(BASELINE_ENV, raising=False)
    if (
        not native.avx2_selected()
    ):  # a build without AK_HAVE_AVX2 fails test_avx2_runs_where_it_can
        pytest.skip("CPU or build without AVX2 and FMA: one path only")
    basis, plan_id, rates, delta = _table_case("zeeman")
    nodes, weights = doppler_mesh(TABLE_CLASSES)
    rabi = _table_rabi(basis)
    thetas = _class_thetas(rates, delta, nodes, 0.0)
    args = (plan_id, thetas, weights, rabi, thetas[None])
    default = native.table(*args, precision=precision)
    monkeypatch.setenv(BASELINE_ENV, BASELINE_ON)
    assert not native.avx2_selected()
    baseline = native.table(*args, precision=precision)
    assert np.all(default["status"] == 0)
    for key, rtol in zip(("chi", "dchi"), ISA_RTOL[precision], strict=True):
        scale = np.max(np.abs(baseline[key]))
        assert np.max(np.abs(default[key] - baseline[key])) <= rtol * scale


@skip_without_library
@pytest.mark.parametrize("value", BASELINE_OFF_VALUES)
def test_baseline_needs_its_value(value, monkeypatch):
    """Only BASELINE_ON forces the baseline: 0 or an empty value leaves the dispatch alone."""
    monkeypatch.delenv(BASELINE_ENV, raising=False)
    selected = native.avx2_selected()
    monkeypatch.setenv(BASELINE_ENV, value)
    assert native.avx2_selected() == selected


def _cpu_flags() -> set[str]:
    """Extensions of the first CPU in /proc/cpuinfo (empty without the file)."""
    if not CPUINFO.exists():
        return set()
    for line in CPUINFO.read_text().splitlines():
        if line.startswith("flags"):
            return set(line.partition(":")[2].split())
    return set()


@skip_without_library
@pytest.mark.skipif(
    platform.machine() not in X86_MACHINES, reason="AVX2 is x86_64 only"
)
def test_avx2_runs_where_it_can(monkeypatch):
    """On an x86_64 CPU with AVX2 and FMA the AVX2 kernels run: a build without them fails here.

    test_table_baseline_kernels_match skips when avx2_selected is False; this test tells a CPU
    without the extensions (skip) from a build without AK_HAVE_AVX2 (failure).
    """
    monkeypatch.delenv(BASELINE_ENV, raising=False)
    if not AVX2_FLAGS <= _cpu_flags():
        pytest.skip("no AVX2 and FMA in /proc/cpuinfo (CPU without them, or not Linux)")
    assert native.avx2_selected()


def _temperature_thetas(basis, delta, nodes, temperature):
    """Class thetas (Rabi column 0) as a traceable function of the cell temperature."""
    rates = collision_rates(basis, "D2", temperature, WAIST)
    return native.velocity_theta(delta, rates, nodes)


def _temperature_tangent_case():
    """Zeeman plan, pole-test mesh, Rabi nodes, thetas and their d/dT tangent [1, V, 6]."""
    basis, sup, plan_id, _, delta, nodes, weights = _pole_case()
    intensities = table_intensities(INTENSITY_MIN, INTENSITY_MAX, INTENSITY_NODES)[
        list(POLE_INDICES)
    ]
    thetas, dthetas = jax.jvp(
        lambda t: _temperature_thetas(basis, delta, nodes, t),
        (TEMPERATURE,),
        (1.0,),
    )
    case = (basis, sup, plan_id, delta, nodes, weights, intensities)
    return case, np.asarray(thetas), np.asarray(dthetas)[None]


@skip_without_library
def test_table_tangent():
    case, thetas, dthetas = _temperature_tangent_case()
    basis, sup, plan_id, delta, nodes, weights, intensities = case
    dipole = basis.reduced_dipole["D2"]
    rabi = np.array([float(rabi_frequency(i, dipole)) for i in intensities])
    out = native.pole_sums_jvp(thetas, weights, rabi, dthetas, plan_id, "float64")
    chi, _, _, status, dchi = (np.asarray(o) for o in out[:5])
    assert np.all(status == 0)
    pref, dpref = jax.jvp(
        lambda t: chi_prefactor(collision_rates(basis, "D2", t, WAIST).density, dipole),
        (TEMPERATURE,),
        (1.0,),
    )
    sums = chi.view(np.complex128)[:, 0]
    dsums = dchi.view(np.complex128)[0, :, 0]
    native_tangent = float(dpref) * sums + float(pref) * dsums
    reference = np.array(
        [
            complex(
                jax.jvp(
                    lambda t, i=i: susceptibility(
                        i,
                        basis=basis,
                        sup=sup,
                        line="D2",
                        delta=delta,
                        rates=collision_rates(basis, "D2", t, WAIST),
                        mesh=(nodes, weights),
                    ),
                    (TEMPERATURE,),
                    (1.0,),
                )[1]
            )
            for i in intensities
        ]
    )
    error = np.max(np.abs(native_tangent - reference)) / np.max(np.abs(reference))
    assert error <= TABLE_TANGENT_RTOL


@skip_without_library
def test_table_tangent_fallback():
    case, thetas, dthetas = _temperature_tangent_case()
    basis, _, plan_id, _, _, weights, intensities = case
    dipole = basis.reduced_dipole["D2"]
    rabi = np.array([float(rabi_frequency(i, dipole)) for i in intensities])
    fallback = native.table(plan_id, thetas, weights, rabi, dthetas, cond_max=1.0)
    default = native.table(plan_id, thetas, weights, rabi, dthetas)
    assert np.all(fallback["status"] == 1)
    assert np.all(default["status"] == 0)
    error = np.max(np.abs(fallback["dchi"] - default["dchi"])) / np.max(
        np.abs(default["dchi"])
    )
    assert error <= TANGENT_FALLBACK_RTOL
    np.testing.assert_array_equal(fallback["dslope"], default["dslope"])
    np.testing.assert_array_equal(fallback["dcubic"], default["dcubic"])


def _pole_triple(temperature, *, basis, sup, delta, mesh, intensities):
    """pole_susceptibility (chi [N], chi_zero, intensity_slope) at the cell temperature."""
    rates = collision_rates(basis, "D2", temperature, WAIST)
    return native.pole_susceptibility(
        intensities,
        basis=basis,
        sup=sup,
        line="D2",
        delta=delta,
        rates=rates,
        mesh=mesh,
    )


def _direct_triple(temperature, *, basis, sup, delta, mesh, intensities):
    """The same three quantities from the JAX susceptibility functions."""
    rates = collision_rates(basis, "D2", temperature, WAIST)
    common = {
        "basis": basis,
        "sup": sup,
        "line": "D2",
        "delta": delta,
        "rates": rates,
        "mesh": mesh,
    }
    chi = jnp.stack([susceptibility(i, **common) for i in intensities])
    return chi, linear_susceptibility(**common), intensity_slope(**common)


def _max_relative(values, reference):
    """Largest |values - reference| over the largest |reference|."""
    values, reference = np.asarray(values), np.asarray(reference)
    return np.max(np.abs(values - reference)) / np.max(np.abs(reference))


def _triple_jvp_errors(basis, sup, delta, nodes, weights) -> list[float]:
    """_max_relative of the pole triple and its d/dT against the direct ones, per part.

    At the POLE_INDICES intensities: chi, chi_zero, intensity_slope, then their tangents.
    """
    intensities = table_intensities(INTENSITY_MIN, INTENSITY_MAX, INTENSITY_NODES)[
        list(POLE_INDICES)
    ]
    case = {
        "basis": basis,
        "sup": sup,
        "delta": delta,
        "mesh": (jnp.asarray(nodes), jnp.asarray(weights)),
        "intensities": jnp.asarray(intensities),
    }
    pole = jax.jvp(functools.partial(_pole_triple, **case), (TEMPERATURE,), (1.0,))
    direct = jax.jvp(functools.partial(_direct_triple, **case), (TEMPERATURE,), (1.0,))
    return [
        float(_max_relative(value, reference))
        for pole_part, direct_part in zip(pole, direct, strict=True)
        for value, reference in zip(pole_part, direct_part, strict=True)
    ]


@skip_without_library
def test_pole_susceptibility_jvp_temperature():
    basis, sup, _, _, delta, nodes, weights = _pole_case()
    assert max(_triple_jvp_errors(basis, sup, delta, nodes, weights)) <= POLE_JVP_RTOL


@skip_without_library
@pytest.mark.parametrize("detuning", LOW_RANK_DETUNINGS)
@pytest.mark.parametrize("name", ("two_level", "two_pairs"))
def test_low_rank_pole_susceptibility_jvp(name, detuning, request):
    """At r = 1 and 2 the poles and their d/dT (geev path, LAPACK at k = 1 and 2) give the direct ones."""
    basis = request.getfixturevalue(name)
    sup = build_superoperators(basis)
    delta = float(core_detuning(basis, lab_detuning(basis, detuning), "F2_F3p"))
    nodes, weights = doppler_mesh(POLE_POINTS)
    rates = collision_rates(basis, "D2", TEMPERATURE, WAIST)
    thetas = _class_thetas(rates, delta, nodes, 0.0)
    status = native.poles(native.plan(sup, "D2", basis), thetas)["status"]
    assert np.all(status == STATUS_POLES)  # no class on the LU fallback
    errors = _triple_jvp_errors(basis, sup, delta, nodes, weights)
    assert max(errors) <= LOW_RANK_JVP_RTOL


@skip_without_library
def test_pole_susceptibility_jacfwd_matches_jvp():
    """The jacfwd over temperature equals the jvp tangent (the primal stays unbatched)."""
    basis, sup, _, _, delta, nodes, weights = _pole_case()
    triple = functools.partial(
        _pole_triple,
        basis=basis,
        sup=sup,
        delta=delta,
        mesh=(jnp.asarray(nodes), jnp.asarray(weights)),
        intensities=jnp.asarray([INTENSITY_MIN]),
    )
    _, tangent = jax.jvp(triple, (TEMPERATURE,), (1.0,))
    jacobian = jax.jacfwd(triple)(TEMPERATURE)
    for column, reference in zip(jacobian, tangent, strict=True):
        assert np.array_equal(np.asarray(column), np.asarray(reference))


@skip_without_library
@pytest.mark.skipif(
    not ACCELERATOR_DEVICES,
    reason="needs a non-CPU JAX device (e.g. uv sync --extra cuda on the box)",
)
def test_pole_susceptibility_on_accelerator_default_device():
    """The CPU pole table gives the same triple and tangent with a GPU as JAX's default device."""
    basis, sup, plan_id, rates, delta, nodes, weights = _pole_case()
    case = {
        "basis": basis,
        "sup": sup,
        "delta": delta,
        "mesh": (jnp.asarray(nodes), jnp.asarray(weights)),
        "intensities": jnp.asarray([INTENSITY_MIN, INTENSITY_MAX]),
    }
    triple = functools.partial(_pole_triple, **case)
    thetas = jnp.asarray(_class_thetas(rates, delta, nodes, 0.0))
    weights, rabi = jnp.asarray(weights), jnp.asarray(OMEGAS)
    cpu, accelerator = jax.devices("cpu")[0], ACCELERATOR_DEVICES[0]
    results = []
    for device in (cpu, accelerator):
        with jax.default_device(device):
            jvp = jax.jvp(triple, (TEMPERATURE,), (1.0,))
            jacobian = jax.jacfwd(triple)(TEMPERATURE)
        inputs = [jax.device_put(x, device) for x in (thetas, weights, rabi)]
        results.append((jvp, jacobian, native.pole_sums(*inputs, plan_id, "float64")))
    (jvp_ref, jac_ref, sums_ref), (jvp, jac, sums) = results
    for part, expected in zip((*jvp, jac), (*jvp_ref, jac_ref), strict=True):
        for value, ref in zip(part, expected, strict=True):
            assert _max_relative(value, ref) <= ACCELERATOR_DEFAULT_RTOL
    for value, ref in zip(sums[:3], sums_ref[:3], strict=True):
        np.testing.assert_array_equal(np.asarray(value), np.asarray(ref))
    assert np.all(np.asarray(sums[3]) == 0)


@skip_without_library
def test_pole_susceptibility_rejects_intensity_tangent():
    basis, sup, _, rates, delta, nodes, weights = _pole_case()
    chi = functools.partial(
        native.pole_susceptibility,
        basis=basis,
        sup=sup,
        line="D2",
        delta=delta,
        rates=rates,
        mesh=(jnp.asarray(nodes), jnp.asarray(weights)),
    )
    intensity = jnp.asarray([INTENSITY_MIN])
    with pytest.raises(NotImplementedError, match="differentiate theta only"):
        jax.jvp(chi, (intensity,), (intensity,))


def test_velocity_theta_rejects_trapping():
    """The pole terms have no R_trap: a concrete rate raises, a traced one gives NaN rows."""
    basis = build_basis("Rb87", ("D2",), "zeeman")
    rates = collision_rates(basis, "D2", TEMPERATURE, WAIST)
    delta = float(core_detuning(basis, DELTA_LAB, "F2_F3p"))
    nodes, _ = doppler_mesh(POLE_POINTS)
    trapped = rates._replace(trapping=TRAPPING_RATE)
    with pytest.raises(ValueError, match="does not carry the radiation-trapping term"):
        native.velocity_theta(delta, trapped, nodes)
    traced = jax.jit(native.velocity_theta)(delta, trapped, nodes)
    assert np.all(np.isnan(np.asarray(traced)))
    off = jax.jit(native.velocity_theta)(delta, rates._replace(trapping=0.0), nodes)
    eager = native.velocity_theta(delta, rates, nodes)
    np.testing.assert_allclose(off, eager, rtol=THETA_JIT_RTOL)


@skip_without_library
def test_pole_susceptibility_rejects_trapping():
    basis, sup, _, rates, delta, nodes, weights = _pole_case()
    with pytest.raises(ValueError, match="use the direct solver"):
        native.pole_susceptibility(
            INTENSITY_MIN,
            basis=basis,
            sup=sup,
            line="D2",
            delta=delta,
            rates=rates._replace(trapping=TRAPPING_RATE),
            mesh=(jnp.asarray(nodes), jnp.asarray(weights)),
        )


@skip_without_library
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_poles_nonfinite_class(value):
    _, _, plan_id, rates, delta, nodes, _ = _pole_case()
    thetas = _class_thetas(rates, delta, nodes, 0.0)
    bad = thetas.copy()
    bad[NONFINITE_CLASS, 1] = value
    good, flagged = native.poles(plan_id, thetas), native.poles(plan_id, bad)
    assert flagged["status"][NONFINITE_CLASS] == STATUS_FALLBACK
    assert not np.isfinite(flagged["slope"][NONFINITE_CLASS])
    for key, reference in good.items():
        np.testing.assert_array_equal(
            np.delete(flagged[key], NONFINITE_CLASS, axis=0),
            np.delete(reference, NONFINITE_CLASS, axis=0),
        )


@skip_without_library
@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("tangents", [False, True])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_table_nonfinite_class(value, tangents, precision, capfd):
    """A non-finite class falls back to LU before any LAPACK call, on both setup paths."""
    basis, plan_id, rates, delta = _table_case("zeeman")
    nodes, weights = doppler_mesh(POLE_POINTS)
    rabi = _table_rabi(basis)[list(TABLE_INDICES)]
    thetas = _class_thetas(rates, delta, nodes, 0.0)
    thetas[NONFINITE_CLASS, 1] = value
    dtheta = np.zeros((1, *thetas.shape)) if tangents else None
    if dtheta is not None:
        dtheta[..., 1] = 1.0  # d/dDelta
    table = native.table(plan_id, thetas, weights, rabi, dtheta, precision=precision)
    expected = np.full(nodes.shape[0], STATUS_POLES)
    expected[NONFINITE_CLASS] = STATUS_FALLBACK
    np.testing.assert_array_equal(table["status"], expected)
    assert not np.any(np.isfinite(table["chi"]))
    assert dtheta is None or not np.any(np.isfinite(table["dchi"]))
    assert capfd.readouterr().err == ""  # no LAPACK xerbla message


_ROWS = np.zeros((2, native.N_TERMS))  # two velocity classes of any theta
_WEIGHTS = np.ones(2)
_RABI = np.ones(1)


@pytest.mark.parametrize(
    ("call", "match"),
    [
        pytest.param(
            lambda: direct(0, _ROWS, np.zeros((1, 3, native.N_TERMS))),
            "dtheta must have shape",
            id="direct-dtheta",
        ),
        pytest.param(
            lambda: direct(0, _ROWS, precision="float16"),
            "unknown precision",
            id="direct-precision",
        ),
        pytest.param(
            lambda: native.poles(0, _ROWS[:0]),
            "at least one velocity class",
            id="poles-empty",
        ),
        pytest.param(
            lambda: native.poles(0, _ROWS, cond_max=-1.0), "cond_max", id="poles-cond"
        ),
        pytest.param(
            lambda: native.poles(0, _ROWS, cond_max=np.nan),
            "cond_max",
            id="poles-cond-nan",
        ),
        pytest.param(
            lambda: native.table(0, _ROWS[:0], _WEIGHTS[:0], _RABI),
            "at least one velocity class",
            id="table-empty",
        ),
        pytest.param(
            lambda: native.table(0, _ROWS, np.ones(3), _RABI),
            "weight must have shape",
            id="table-weight",
        ),
        pytest.param(
            lambda: native.table(0, _ROWS, _WEIGHTS, _RABI[:0]),
            "rabi must be",
            id="table-rabi-empty",
        ),
        pytest.param(
            lambda: native.table(0, _ROWS, _WEIGHTS, np.ones((1, 1))),
            "rabi must be",
            id="table-rabi-2d",
        ),
        pytest.param(
            lambda: native.table(0, _ROWS, _WEIGHTS, _RABI, cond_max=-1.0),
            "cond_max",
            id="table-cond",
        ),
        pytest.param(
            lambda: native.table(0, _ROWS, _WEIGHTS, _RABI, precision="float16"),
            "unknown precision",
            id="table-precision",
        ),
    ],
)
def test_validators_raise(call, match):
    with pytest.raises(ValueError, match=match):
        call()


@skip_without_library
@pytest.mark.parametrize(
    ("call", "error", "match"),
    [
        pytest.param(
            lambda: native.poles(UNKNOWN_PLAN, _ROWS),
            RuntimeError,
            "unknown plan id",
            id="poles",
        ),
        pytest.param(
            lambda: direct(UNKNOWN_PLAN, _ROWS),
            RuntimeError,
            rf"ak_direct failed with status {AK_PLAN_ERROR} \(AK_E_PLAN\)",
            id="direct",
        ),
        pytest.param(
            lambda: native.table(UNKNOWN_PLAN, _ROWS, _WEIGHTS, _RABI),
            RuntimeError,
            "unknown plan id",
            id="table",
        ),
        pytest.param(
            lambda: native.pole_sums(_ROWS, _WEIGHTS, _RABI, UNKNOWN_PLAN, "float64"),
            RuntimeError,
            "unknown plan id",
            id="pole-sums-plan",
        ),
        pytest.param(
            lambda: native.pole_sums(_ROWS, _WEIGHTS, _RABI, UNKNOWN_PLAN, "float16"),
            ValueError,
            "unknown precision",
            id="pole-sums-precision",
        ),
        pytest.param(
            lambda: native.pole_sums_jvp(
                _ROWS, _WEIGHTS, _RABI, _ROWS[None], UNKNOWN_PLAN, "float16"
            ),
            ValueError,
            "unknown precision",
            id="pole-sums-jvp-precision",
        ),
    ],
)
def test_library_calls_raise(call, error, match):
    with pytest.raises(error, match=match):
        call()


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda: native._create_plan({}), id="plan"),
        pytest.param(lambda: direct(0, _ROWS), id="direct"),
        pytest.param(lambda: native.poles(0, _ROWS), id="poles"),
        pytest.param(lambda: native.table(0, _ROWS, _WEIGHTS, _RABI), id="table"),
        pytest.param(
            lambda: native.pole_sums(_ROWS, _WEIGHTS, _RABI, 0, "float64"),
            id="pole-sums",
        ),
        pytest.param(
            lambda: native.pole_sums_jvp(
                _ROWS, _WEIGHTS, _RABI, _ROWS[None], 0, "float64"
            ),
            id="pole-sums-jvp",
        ),
        pytest.param(lambda: destroy(0), id="destroy"),
        pytest.param(native.min_rank, id="min-rank"),
        pytest.param(lambda: native.plan_rank(0), id="plan-rank"),
        pytest.param(lambda: native.below_min_rank(0), id="below-min-rank"),
        pytest.param(lambda: native.check_pole_rank(0), id="check-pole-rank"),
    ],
)
def test_without_library_raises(call, monkeypatch):
    monkeypatch.setattr(native, "_load", lambda: None)
    with pytest.raises(RuntimeError, match="native extension not built"):
        call()


@skip_without_library
def test_min_rank_between_fixtures(uncoupled, two_level):
    """MIN_RANK rejects the uncoupled basis (r = 0) and accepts the two-level atom (r = 1)."""
    below = native.plan(build_superoperators(uncoupled), "D2", uncoupled)
    boundary = native.plan(build_superoperators(two_level), "D2", two_level)
    assert native.plan_rank(below) == UNCOUPLED_RANK == native.min_rank() - 1
    assert native.below_min_rank(UNCOUPLED_RANK)
    assert not native.below_min_rank(TWO_LEVEL_RANK)
    assert native.min_rank() == native.plan_rank(boundary) == TWO_LEVEL_RANK
    assert native.check_pole_rank(boundary) == TWO_LEVEL_RANK
    rates = collision_rates(two_level, "D2", TEMPERATURE, WAIST)
    nodes, _ = doppler_mesh(POLE_POINTS)
    poles = native.poles(boundary, _class_thetas(rates, 0.0, nodes, 0.0))
    assert poles["mu"].shape == (POLE_POINTS, TWO_LEVEL_RANK)
    assert np.all(poles["status"] == STATUS_POLES)


@skip_without_library
@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda plan_id, basis: native.poles(plan_id, _ROWS), id="poles"),
        pytest.param(
            lambda plan_id, basis: native.table(plan_id, _ROWS, _WEIGHTS, _RABI),
            id="table",
        ),
        pytest.param(
            lambda plan_id, basis: native.pole_sums(
                _ROWS, _WEIGHTS, _RABI, plan_id, "float64"
            ),
            id="pole-sums",
        ),
        pytest.param(
            lambda plan_id, basis: native.pole_sums_jvp(
                _ROWS, _WEIGHTS, _RABI, _ROWS[None], plan_id, "float64"
            ),
            id="pole-sums-jvp",
        ),
        pytest.param(
            lambda plan_id, basis: native.pole_susceptibility(
                _RABI,
                basis=basis,
                sup=build_superoperators(basis),
                line="D2",
                delta=0.0,
                rates=collision_rates(basis, "D2", TEMPERATURE, WAIST),
                mesh=doppler_mesh(POLE_POINTS),
            ),
            id="pole-susceptibility",
        ),
    ],
)
def test_low_rank_pole_calls_raise(uncoupled, call):
    """Below MIN_RANK (r = 0) the pole functions raise ValueError naming r and the limit, not AK_E_SHAPE."""
    plan_id = native.plan(build_superoperators(uncoupled), "D2", uncoupled)
    match = rf"rank r = {UNCOUPLED_RANK}, below MIN_RANK = {native.min_rank()}"
    with pytest.raises(ValueError, match=match):
        call(plan_id, uncoupled)


@skip_without_library
@pytest.mark.parametrize(
    ("function", "call"),
    [
        ("ak_poles", lambda plan_id: native.poles(plan_id, _ROWS)),
        ("ak_table", lambda plan_id: native.table(plan_id, _ROWS, _WEIGHTS, _RABI)),
    ],
)
def test_low_rank_c_calls_return_shape(uncoupled, function, call, monkeypatch):
    """Past the Python rank check, the C ABI rejects r = 0 itself (check_rank, native/cpu/checks.cpp)."""
    plan_id = native.plan(build_superoperators(uncoupled), "D2", uncoupled)
    monkeypatch.setattr(native, "check_pole_rank", native.plan_rank)
    match = rf"{function} failed with status {AK_SHAPE_ERROR} \(AK_E_SHAPE\)"
    with pytest.raises(RuntimeError, match=match):
        call(plan_id)


def test_plan_failure_names_status(two_level, monkeypatch):
    monkeypatch.setattr(native, "_create_plan", lambda arrays: (AK_SHAPE_ERROR, 0))
    with pytest.raises(
        RuntimeError,
        match=rf"ak_plan_create failed with status {AK_SHAPE_ERROR} \(AK_E_SHAPE\)",
    ):
        native.plan(build_superoperators(two_level), "D2", two_level)


@skip_without_library
def test_abi_mismatch_disables_library(monkeypatch):
    """A library of another ABI_VERSION, or one without ak_cpu_abi_version, is not used, with one warning."""
    libc = ctypes.CDLL(ctypes.util.find_library("c"))
    assert native._abi_version(libc) is None
    expected = native.ABI_VERSION + 1
    monkeypatch.setattr(native, "ABI_VERSION", expected)
    native._load.cache_clear()
    try:
        with pytest.warns(UserWarning) as record:
            assert not native.available()
            assert not native.available()  # cached: no second warning
    finally:
        monkeypatch.undo()
        native._load.cache_clear()
    assert len(record) == 1
    message = str(record[0].message)
    assert (
        f"reports ABI version {expected - 1}, alkalichi expects {expected}" in message
    )
    assert native.available()


@pytest.fixture
def stale_library(tmp_path):
    """Path of a library that reports ABI version STALE_ABI_VERSION and lacks ak_cpu_min_rank."""
    return build_driver(
        tmp_path / f"{native.LIBRARY}.so",
        "-std=c++20",
        "-shared",
        "-fPIC",
        str(STALE_ABI_SOURCE),
    )


def test_stale_abi_disables_library(stale_library, monkeypatch):
    """An ABI-2 build, without ak_cpu_min_rank, is not used: available() warns once and is False."""
    monkeypatch.setattr(native, "_library_path", lambda name: stale_library)
    native._load.cache_clear()
    try:
        with pytest.warns(UserWarning) as record:
            assert not native.available()
            assert not native.available()
    finally:
        monkeypatch.undo()
        native._load.cache_clear()
    assert len(record) == 1
    message = str(record[0].message)
    assert str(stale_library) in message
    assert (
        f"reports ABI version {STALE_ABI_VERSION}, alkalichi expects {native.ABI_VERSION}"
        in message
    )
