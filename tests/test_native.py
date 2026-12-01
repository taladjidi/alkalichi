"""Tests of the native CPU backend: reduced system arrays, parity split, ordering and plans."""

import dataclasses

import numpy as np
import pytest
from alkalichi import native
from alkalichi.basis import build_basis
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import coherence, collision_rates, core_detuning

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
