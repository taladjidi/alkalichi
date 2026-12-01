"""Tests of the native CPU backend: reduced system arrays, parity split, ordering and plans."""

import dataclasses

import numpy as np
import pytest
from alkalichi import native
from alkalichi.basis import build_basis
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import (
    _velocity_cubic,
    coherence,
    coherence_slope,
    collision_rates,
    core_detuning,
    rabi_frequency,
)
from alkalichi.table import table_intensities

# Rb87 D2 Zeeman live order; SCRATCH/ncpu/rev4/lu/perm_red_live.npy, reproduced from the 6-term reduced pattern.
ZEEMAN_ORDER = (
    11, 5, 23, 25, 24, 26, 41, 10, 42, 12, 27, 29, 50, 28, 30, 8, 49, 37, 39, 48, 14, 38, 40, 7, 47, 13,
    35, 46, 19, 17, 33, 31, 52, 22, 2, 1, 4, 20, 18, 0, 6, 3, 9, 15, 16, 21, 32, 34, 36, 43, 44, 45, 51,
)  # fmt: skip
TEMPERATURE = 423.15  # K; owner table (Note 5)
WAIST = 2.23e-3  # m; owner table (Note 5)
DELTA_LAB = -2e9  # Hz, lab detuning from F2_F3p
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
DIRECT_RTOL = 1e-11  # relative; measured 3.18e-12 (R4/lu/out_redlive_double_4_16.c128)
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
CLOSED_FORM_RTOL = (
    1e-12  # relative per class; measured 3.1e-16 (chi0), 2.48e-15 (slope) (Note 5)
)
# norm-wise max|f32 - f64| / max|f64|; measured 8.95e-6 on arm64 (per-element is
# meaningless here: some tangent entries are ~1e-10 of the largest)
F32_TANGENT_BAND = (1e-6, 1e-4)

skip_without_library = pytest.mark.skipif(
    not native.available(), reason="native extension not built"
)


def _basis(name, request):
    if name in ("two_level", "open_lambda"):
        return request.getfixturevalue(name)
    return build_basis("Rb87", ("D2",), name)


@pytest.mark.parametrize(
    ("name", "sizes"),
    [
        ("zeeman", (29, 24, 17, 17)),
        ("hyperfine", (20, 16, 14, 14)),
        ("two_level", (2, 2, 1, 1)),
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
    assert native.destroy(plan_id) == 0
    assert native.destroy(plan_id) == AK_PLAN_ERROR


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
    assert native.destroy(plan_id) == 0


@skip_without_library
def test_plan_zeeman():
    basis = build_basis("Rb87", ("D2",), "zeeman")
    plan_id = native.plan(build_superoperators(basis), "D2", basis)
    assert native.destroy(plan_id) == 0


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
    readout, _ = native.direct(plan_id, thetas)
    reference = _unreduced_readouts(sup, thetas)
    error = np.max(np.abs(readout - reference) / np.abs(reference))
    assert error <= DIRECT_RTOL


@skip_without_library
def test_direct_float32_band():
    _, sup, plan_id, thetas = _zeeman_case()
    readout, _ = native.direct(plan_id, thetas, precision="float32")
    reference = _unreduced_readouts(sup, thetas)
    error = np.max(np.abs(readout - reference) / np.abs(reference))
    assert FLOAT32_BAND[0] <= error <= FLOAT32_BAND[1]


@skip_without_library
def test_direct_tangent():
    basis, sup, plan_id, thetas, dtheta = _tangent_inputs()
    arrays = native.system_arrays(sup, "D2", basis)
    _, dreadout = native.direct(plan_id, thetas, dtheta)
    reference = _reduced_tangents(arrays, thetas, dtheta)
    error = np.max(np.abs(dreadout - reference) / np.abs(reference))
    assert error <= DIRECT_RTOL


@skip_without_library
def test_direct_tangent_float32_band():
    _, _, plan_id, thetas, dtheta = _tangent_inputs()
    _, reference = native.direct(plan_id, thetas, dtheta)
    _, single = native.direct(plan_id, thetas, dtheta, precision="float32")
    error = np.max(np.abs(single - reference)) / np.max(np.abs(reference))
    assert F32_TANGENT_BAND[0] <= error <= F32_TANGENT_BAND[1]


@skip_without_library
def test_direct_rejects_rabi_tangent():
    _, _, plan_id, thetas = _zeeman_case()
    dtheta = np.zeros((1, *thetas.shape))
    dtheta[..., 2] = 1.0
    with pytest.raises(RuntimeError):
        native.direct(plan_id, thetas, dtheta)


def test_direct_rejects_bad_shapes():
    for shape in ((84,), (84, 5), (6,)):
        with pytest.raises(ValueError):
            native.direct(0, np.zeros(shape))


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
