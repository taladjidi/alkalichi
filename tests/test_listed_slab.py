"""Slabs of listed nodes (AK_DEFECT_LISTED): a bare two-beam slab written as a list of its bilinear nodes is that slab."""

import dataclasses
import inspect
from typing import NamedTuple
from unittest import mock

import numpy as np
import pytest
from alkalichi import native, slab
from alkalichi.ballistic import crop
from alkalichi.nonlocal_chi import chi_maps
from alkalichi.pumping import interpolation_weights
from alkalichi.slab import SLAB_LIBRARIES
from conftest import (
    SYNTHETIC_TOLERANCE,
    needs_cuda,
    needs_metal,
    needs_native,
    synthetic_problem,
    two_axis_case,
)
from test_slab_metal import _poor_inverse_slab

pytestmark = needs_native

SEED = 20261228  # random packed vectors
METHODS = [
    "native",
    pytest.param("metal", marks=needs_metal),
    pytest.param("cuda", marks=needs_cuda),
]
CHI_BOUNDS = (
    (1e-5, 1e-5),
    (1e-8, 5e-8),
)  # (solve tolerance, max |chi_listed - chi_bilinear| / max |chi_bilinear - chi_dark|): float32 rounding along the iterations; measured native 1.4e-8 and 8.1e-9 (2.0e-8 between two bilinear solves whose intensities differ by one ulp), metal 5.3e-6 and 1.7e-8 (M3 Max 2026-12-28)
MAX_RESTARTS = 60  # of the solves at the tighter one
TAU_RTOL = (
    1e-12  # relative difference of the dwell times, a float64 sum; measured 2.2e-16
)
APPLY_RTOL = 1e-14  # max |A M y| difference over the largest |A M y|, native
READOUT_SCALES = (1.0, -2.0, 0.5, 4.0, -0.25, 2.0)  # powers of 2: exact on a readout
READOUTS = (
    11  # of them, two a scale: a pass of eight over the pixels, then one of three
)
RESTARTS = 20  # of the synthetic solves
FLOAT64_READOUT = {
    "native": {},
    "cuda": {"solver": "float64"},
}  # slab_fine_chi's options for a readout in float64. The float32 readouts round these random tables by about 14 eps/2 x the sum of the terms' moduli, 1.0e-6 of max |chi| (CUDA, 2026-12-29); test_trapped_undersampling.py holds them to their gate on a vapour
READOUT_RTOL = 1e-12  # max |chi_fine - chi| / max |chi| at the solved pixels, on one deviation: rounding (test_slab_fine.CUDA_READOUT_RTOL); 0 measured, native and CUDA


class Listed(NamedTuple):
    """The bilinear nodes of a two-axis slab as a list.

    Attributes:
        used: Flat nodes i n_defect + k the pixels read, ascending, (n_used,).
        field: native.listed_nodes of the pixels, on the used nodes.
    """

    used: np.ndarray
    field: np.ndarray


def _listed(nodes, defect_nodes, intensity, order=(0, 1, 2, 3)) -> Listed:
    """The Listed of the window intensity [2, Wx, Wy], each pixel's corners in the given order."""
    (i, t), (k, u) = (
        map(np.asarray, interpolation_weights(axis, field))
        for axis, field in zip((nodes, defect_nodes), intensity, strict=True)
    )
    n_defect = len(defect_nodes)
    flat = i * n_defect + k
    corners = np.stack([flat, flat + n_defect, flat + 1, flat + n_defect + 1])
    weights = np.stack([(1 - u) * (1 - t), (1 - u) * t, u * (1 - t), u * t])
    used, index = np.unique(corners[list(order)], return_inverse=True)
    index = index.reshape(corners.shape)
    return Listed(used, native.listed_nodes(index, weights[list(order)]))


def _compact(table, used, axis=0) -> np.ndarray:
    """The used nodes of a table whose node axes (n_nodes, n_defect) start at axis."""
    table = np.asarray(table)
    shape = (*table.shape[:axis], -1, *table.shape[axis + 2 :])
    return np.take(table.reshape(shape), used, axis=axis)


def _bound(function, call) -> dict:
    """The arguments of a mock's call by the names of function's parameters."""
    return inspect.signature(function).bind(*call.args, **call.kwargs).arguments


def _two_beam_calls(shape, method) -> tuple[dict, dict]:
    """Arguments of the slab_create and the slab_solve of chi_maps on the poor-inverse slab, on a slab of its own."""
    medium, fluid, defect = _poor_inverse_slab(shape)
    medium = dataclasses.replace(medium)
    library = SLAB_LIBRARIES[method]
    create, solve = library.slab_create, library.slab_solve
    with (
        mock.patch.object(library, "slab_create", wraps=create) as created,
        mock.patch.object(library, "slab_solve", wraps=solve) as solved,
    ):
        chi_maps(medium, fluid, defect, method=method)
    return _bound(create, created.call_args), _bound(solve, solved.call_args)


def _create_listed(library, create: dict, generator) -> int:
    """The slab of create's arguments on listed nodes with the table generator."""
    arguments = create | {"nodes": None, "generator": generator}
    del arguments["defect_nodes"]
    return library.slab_create(**arguments)


def _solve_on(library, slab_id, solve: dict, **replaced):
    return library.slab_solve(**(solve | {"slab_id": slab_id} | replaced))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("shape", ["plane", "radial"])
@pytest.mark.parametrize(("tolerance", "bound"), CHI_BOUNDS)
def test_listed_two_beam_slab_is_the_bilinear_slab(shape, method, tolerance, bound):
    """Chi and dwell time of the bare two-beam slab (poor cells included), eleven readouts a solve; the list replaces a table of another size."""
    library = SLAB_LIBRARIES[method]
    create, solve = _two_beam_calls(shape, method)
    solve |= {"tolerance": tolerance, "max_restarts": MAX_RESTARTS}
    listed = _listed(create["nodes"], create["defect_nodes"], solve["intensity"])
    generator = _compact(create["generator"], listed.used)
    scaled = [s * np.asarray(solve["readout"]) for s in READOUT_SCALES]
    readout = np.concatenate(scaled)[:READOUTS]
    bilinear = library.slab_create(**create)
    slab_id = _create_listed(library, create, generator[:1])
    try:
        expected = _solve_on(library, bilinear, solve)
        library.slab_set_tables(slab_id, generator, None)
        got = _solve_on(
            library,
            slab_id,
            solve,
            intensity=listed.field,
            readout=_compact(readout, listed.used, axis=1),
            trace=_compact(solve["trace"], listed.used),
        )
    finally:
        library.slab_destroy(slab_id)
        library.slab_destroy(bilinear)
    assert got.tau == pytest.approx(expected.tau, rel=TAU_RTOL)
    assert got.residual <= tolerance
    expected_chi = np.asarray(expected.chi)
    contrast = np.abs(expected_chi - expected_chi[:, :1, :1]).max()
    assert got.chi.shape[0] == READOUTS
    for r, chi in enumerate(got.chi):
        scale = READOUT_SCALES[r // len(expected_chi)]
        error = np.abs(chi - scale * expected_chi[r % len(expected_chi)]).max()
        assert error <= bound * abs(scale) * contrast


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (3, 1, 0, 2)])
def test_listed_operator_is_the_bilinear_operator(order):
    """A M y of every class on the synthetic two-axis slab, the corners listed in any order."""
    case = two_axis_case()
    listed = _listed(
        case["intensities"], case["defect_nodes"], case["intensity"], order
    )
    names = ("mask", "multiplier", "rate", "outside", "window_shape", "offset")
    create = {name: case[name] for name in names}
    bilinear = native.slab_create(
        **create,
        nodes=case["intensities"],
        generator=case["nodes"],
        defect_nodes=case["defect_nodes"],
    )
    slab_id = native.slab_create(
        **create, nodes=None, generator=_compact(case["nodes"], listed.used)
    )
    rng = np.random.default_rng(SEED)
    try:
        native.slab_prepare(bilinear, case["tau"], case["intensity"])
        native.slab_prepare(slab_id, case["tau"], listed.field)
        shape = native.slab_shape(slab_id)
        for velocity in range(shape.n_velocity):
            y = rng.standard_normal((shape.n_ground, shape.pixels))
            expected, _ = native.slab_apply(bilinear, velocity, y)
            got, _ = native.slab_apply(slab_id, velocity, y)
            assert np.abs(got - expected).max() <= APPLY_RTOL * np.abs(expected).max()
    finally:
        native.slab_destroy(slab_id)
        native.slab_destroy(bilinear)


def _synthetic_listed(library, generator) -> int:
    """The synthetic two-axis case's medium as a slab of listed nodes with the table generator."""
    case = two_axis_case()
    multiplier = np.ones_like(case["multiplier"])  # even, as the GPU libraries need
    return library.slab_create(
        np.asarray(case["mask"]), multiplier, case["rate"], None, generator,
        np.asarray(case["outside"]), case["window_shape"], case["offset"],
    )  # fmt: skip


@pytest.mark.parametrize("method", METHODS)
def test_tables_of_another_length_solve_as_a_fresh_slab(method):
    """A longer, then a shorter table set on a live slab: chi of a slab created with each, bit for bit."""
    library = SLAB_LIBRARIES[method]
    case = two_axis_case()
    listed = _listed(case["intensities"], case["defect_nodes"], case["intensity"])
    thermal, readout, trace = synthetic_problem(case)
    window = case["window_shape"]
    first = native.listed_nodes(
        np.zeros((native.CORNERS, *window), int),
        np.full((native.CORNERS, *window), 0.25),
    )
    live = _synthetic_listed(library, _compact(case["nodes"], listed.used[:2]))
    try:
        for used, field in ((listed.used, listed.field), (listed.used[1:2], first)):
            generator = _compact(case["nodes"], used)
            library.slab_set_tables(live, generator, None)
            fresh = _synthetic_listed(library, generator)
            problem = (
                field, thermal, _compact(readout, used), _compact(trace, used),
                SYNTHETIC_TOLERANCE, slab.KRYLOV_DIMENSION, RESTARTS,
            )  # fmt: skip
            expected = library.slab_solve(fresh, *problem)
            library.slab_destroy(fresh)
            got = library.slab_solve(live, *problem)
            np.testing.assert_array_equal(np.asarray(got.chi), np.asarray(expected.chi))
    finally:
        library.slab_destroy(live)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("node", [-1, np.nextafter(3.0, 0.0), 3, 2**40])
def test_a_node_outside_the_table_is_refused(method, node):
    library = SLAB_LIBRARIES[method]
    case = two_axis_case()
    used = np.arange(3)
    index = np.zeros((native.CORNERS, *case["window_shape"]), int)
    field = native.listed_nodes(index, np.full(index.shape, 0.25))
    field[2, 0, 1] = node  # listed_nodes takes integers; the slab reads float64
    thermal, readout, trace = synthetic_problem(case)
    slab_id = _synthetic_listed(library, _compact(case["nodes"], used))
    try:
        with pytest.raises(RuntimeError, match="AK_E_SHAPE"):
            library.slab_solve(
                slab_id, field, thermal, _compact(readout, used), _compact(trace, used),
                SYNTHETIC_TOLERANCE, slab.KRYLOV_DIMENSION, RESTARTS,
            )  # fmt: skip
    finally:
        library.slab_destroy(slab_id)


def test_listed_slab_refuses_what_it_has_no_use_for():
    """Node numbers in slab_set_tables, a table of no node and term weights."""
    case = two_axis_case()
    generator = _compact(case["nodes"], np.arange(3))
    slab_id = _synthetic_listed(native, generator)
    try:
        with pytest.raises(ValueError, match="listed nodes"):
            native.slab_set_tables(slab_id, generator, np.arange(3))
        with pytest.raises(RuntimeError, match="AK_E_SHAPE"):
            native.slab_set_tables(slab_id, generator[:0], None)
        assert native.slab_shape(slab_id).n_nodes == 3
    finally:
        native.slab_destroy(slab_id)
    with pytest.raises(ValueError, match="listed nodes"):
        native.slab_create(
            case["mask"], case["multiplier"], case["rate"], None, generator[:, None],
            case["outside"], case["window_shape"], case["offset"], n_base=1,
        )  # fmt: skip


@pytest.mark.parametrize("method", METHODS)
def test_a_fine_readout_of_part_of_the_window_is_that_part_of_the_whole(method):
    """Two readouts of a listed slab and of its bilinear one; a node outside the table is refused."""
    library, factors = SLAB_LIBRARIES[method], (2, 3)
    case = two_axis_case()
    solved = _listed(case["intensities"], case["defect_nodes"], case["intensity"])
    thermal, readout, trace = synthetic_problem(case)
    fine = np.repeat(np.repeat(case["intensity"], factors[0], 1), factors[1], 2)
    listed = _listed(case["intensities"], case["defect_nodes"], fine)
    np.testing.assert_array_equal(listed.used, solved.used)
    wx, wy = case["window_shape"]
    runs = np.tile([0, factors[1] * wy], (factors[0] * wx, 1))
    readouts = np.stack([readout, 2.0 * readout])
    tables = (_compact(readouts, solved.used, 1), _compact(trace, solved.used))
    slab_id = _synthetic_listed(library, _compact(case["nodes"], solved.used))
    try:
        found = library.slab_solve(
            slab_id, solved.field, thermal, tables[0][0], tables[1],
            SYNTHETIC_TOLERANCE, slab.KRYLOV_DIMENSION, RESTARTS,
        )  # fmt: skip
        whole = library.slab_fine_chi(
            slab_id, listed.field, factors, runs, thermal, *tables, found.deviation
        )
        assert whole.shape == (2, factors[0] * wx, factors[1] * wy)
        np.testing.assert_allclose(whole[1], 2.0 * whole[0], rtol=1e-6)
        if method in FLOAT64_READOUT:
            exact = library.slab_fine_chi(
                slab_id, listed.field, factors, runs, thermal, *tables, found.deviation,
                **FLOAT64_READOUT[method],
            )  # fmt: skip
            inside = crop(np.asarray(case["mask"]), (wx, wy), case["offset"]) > 0
            solved_chi = np.asarray(found.chi)
            on_pixels = np.asarray(exact[0])[:: factors[0], :: factors[1]]
            np.testing.assert_allclose(
                on_pixels[inside], solved_chi[inside],
                rtol=0, atol=READOUT_RTOL * np.abs(solved_chi).max(),
            )  # fmt: skip
        x, y = slice(factors[0], None), slice(factors[1], None)
        part = library.slab_fine_chi(
            slab_id, listed.field[:, x, y], factors, runs[x] - [0, factors[1]],
            thermal, *tables, found.deviation, window=(1, 1, wx - 1, wy - 1),
        )  # fmt: skip
        np.testing.assert_array_equal(np.asarray(part), np.asarray(whole)[:, x, y])
        for window in ((1, 0, wx, wy), (0, -1, wx, wy)):
            with pytest.raises(RuntimeError, match="AK_E_SHAPE"):
                library.slab_fine_chi(
                    slab_id, listed.field, factors, runs, thermal, *tables,
                    found.deviation, window=window,
                )  # fmt: skip
        listed.field[2, 0, 1] = solved.used.size
        with pytest.raises(RuntimeError, match="AK_E_SHAPE"):
            library.slab_fine_chi(
                slab_id, listed.field, factors, runs, thermal, *tables, found.deviation
            )
    finally:
        library.slab_destroy(slab_id)


def test_listed_nodes_checks_its_arrays():
    index = np.zeros((native.CORNERS, 3, 2), int)
    field = native.listed_nodes(index, np.full(index.shape, 0.25))
    assert field.shape == (2 * native.CORNERS, 3, 2)
    assert field.dtype == np.float64
    for bad_index, bad_weight in (
        (index.astype(float), index),
        (index[:3], index[:3]),
        (index, index[:3]),
    ):
        with pytest.raises(ValueError, match="integer index"):
            native.listed_nodes(bad_index, bad_weight)
