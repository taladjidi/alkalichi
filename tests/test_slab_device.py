"""Tier-2 slab tests run on each GPU library (CUDA, Metal).

Radial solves, and the synthetic plane solve against the CPU library's.
"""

import functools

import numpy as np
import pytest
from alkalichi import cuda, metal, native, slab
from alkalichi.nonlocal_chi import SOLVE_TOLERANCE, chi_map
from alkalichi.slab import SLAB_LIBRARIES
from conftest import (
    CHI_SLACK,
    DARK_CHI_RTOL,
    LOOKUP_CASE_IDS,
    LOOKUP_CASES,
    OWNER_POWER as POWER,
    OWNER_WAIST as WAIST,
    RADIAL_INTENSITY_ARGUMENT,
    RADIAL_POINTS_CASES,
    RESIDUAL_ATOL,
    SMALL_WINDOW,
    SYNTHETIC_CHI_RTOL,
    SYNTHETIC_TOLERANCE,
    WARM_FACTOR,
    assert_drive_scale_free,
    chi_error,
    gaussian,
    keep_solve,
    lookup_case,
    needs_cuda,
    needs_metal,
    operator_residuals,
    plane_medium,
    radial_medium,
    record_lit_radial_solve,
    replaced,
    synthetic_solve,
    two_beam_march,
)

RADIAL_OFF_LEAF_POINTS = 600  # nodes whose HODLR leaf, 300 rows, is no multiple of 64 (native/cpu/radial_control.h GEMM_ROWS)
FULL_BLOCK_POINTS = (
    64  # nodes of the full-block limit: g P = 8 x 64 within RADIAL_BLOCK (2048)
)
FULL_BLOCK_CALLS = 4  # operator calls per class when Q = (A M)^-1: the first residual, one Arnoldi step and the next residual; float32 E^-1 leaves 7e-6 after that step, so some classes take a second cycle: 81 calls over 23 classes measured (M3 Max), 456 without the block
DEVICES = (
    pytest.param("cuda", marks=needs_cuda),
    pytest.param("metal", marks=needs_metal),
)
RADIAL_LIBRARIES = (  # method, cuda.slab_solve's solver
    pytest.param("cuda", "mixed", marks=needs_cuda, id="cuda-mixed"),
    pytest.param("cuda", "float64", marks=needs_cuda, id="cuda-float64"),
    pytest.param("metal", None, marks=needs_metal, id="metal"),
)
SYNTHETIC_LIBRARIES = (  # library, its slab_solve options
    pytest.param(cuda, {"solver": "float64"}, marks=needs_cuda, id="cuda"),
    pytest.param(metal, {}, marks=needs_metal, id="metal"),
)


def _with_solver(monkeypatch, solver):
    """Make chi_map's cuda.slab_solve calls use `solver`."""
    solve = cuda.slab_solve
    monkeypatch.setattr(
        cuda, "slab_solve", lambda *a, **k: solve(*a, **{**k, "solver": solver})
    )


@pytest.mark.parametrize("method", DEVICES)
def test_radial_dark_slab_is_chi_zero(method):
    medium, radius = radial_medium(RADIAL_POINTS_CASES[0])
    chi, state = chi_map(medium, np.zeros_like(radius), method=method)
    np.testing.assert_allclose(np.asarray(chi), medium.chi_zero, rtol=DARK_CHI_RTOL)
    np.testing.assert_array_equal(np.asarray(state.deviation), 0.0)
    assert state.residual == 0.0


@pytest.mark.parametrize("method", DEVICES)
def test_radial_reports_the_float64_residual(method):
    """A radial solve reports the CPU's float64 residual of the deviation it returns, as stored."""
    medium, radius = radial_medium(RADIAL_POINTS_CASES[1])
    intensity = gaussian(radius, POWER, WAIST)
    _, state = chi_map(medium, intensity, method=method)
    true = operator_residuals(medium, intensity, state.deviation).max()
    assert abs(state.residual - true) <= RESIDUAL_ATOL


@pytest.mark.parametrize("method", DEVICES)
def test_radial_leaf_off_the_tile_raises(method):
    medium, radius = radial_medium(RADIAL_OFF_LEAF_POINTS)
    with pytest.raises(RuntimeError, match="AK_E_SHAPE"):
        chi_map(medium, gaussian(radius, POWER, WAIST), method=method)


@pytest.mark.parametrize("method", DEVICES)
def test_radial_two_beam_march_matches_native(method):
    medium, native_maps = two_beam_march("native")
    _, device_maps = two_beam_march(method)
    for chi, reference in zip(device_maps, native_maps, strict=True):
        for line, zero in medium.chi_zero.items():
            error = chi_error(np.asarray(chi[line]), reference[line], zero)
            assert error <= CHI_SLACK * SOLVE_TOLERANCE


@pytest.mark.parametrize("method", DEVICES)
@pytest.mark.parametrize("grid", ("plane", "radial"))
def test_absolute_drive_scale_changes_nothing(grid, method):
    """A slab driven 1e-15 to 1e-21 as hard costs the same calls and meets the tolerance in float64."""
    medium, radius = (
        plane_medium(SMALL_WINDOW)
        if grid == "plane"
        else radial_medium(RADIAL_POINTS_CASES[0])
    )
    assert_drive_scale_free(medium, gaussian(radius, POWER, WAIST), method)


@pytest.mark.parametrize(("method", "solver"), RADIAL_LIBRARIES)
@pytest.mark.parametrize("points", RADIAL_POINTS_CASES)
def test_radial_matches_native_cold_and_warm(monkeypatch, points, method, solver):
    """The batched radial GMRES meets the tolerance in float64 and gives native's chi."""
    medium, radius = radial_medium(points)
    intensity = gaussian(radius, POWER, WAIST)
    native_cold, native_state = chi_map(medium, intensity, method="native")
    native_warm, _ = chi_map(
        medium, WARM_FACTOR * intensity, native_state, method="native"
    )
    if solver is not None:
        _with_solver(monkeypatch, solver)
    cold, state = chi_map(medium, intensity, method=method)
    warm, warm_state = chi_map(medium, WARM_FACTOR * intensity, state, method=method)
    for chi, reference, solved, beam in (
        (cold, native_cold, state, intensity),
        (warm, native_warm, warm_state, WARM_FACTOR * intensity),
    ):
        assert (
            chi_error(np.asarray(chi), reference, medium.chi_zero)
            <= CHI_SLACK * SOLVE_TOLERANCE
        )
        assert solved.residual <= SOLVE_TOLERANCE
        true = operator_residuals(medium, beam, solved.deviation)
        assert true.max() <= SOLVE_TOLERANCE


@pytest.mark.parametrize("method", DEVICES)
def test_radial_full_block_is_the_direct_solve(monkeypatch, method):
    """With every cell node in the coarse block, Q = (A M)^-1 up to float32: a class ends in a cycle."""
    monkeypatch.setattr(slab, "RADIAL_BLOCK_RADIUS", np.inf)
    medium, radius = radial_medium(FULL_BLOCK_POINTS)
    assert slab._block_pixels(medium) == np.count_nonzero(medium.mask)
    intensity = gaussian(radius, POWER, WAIST)
    solutions = []
    library = SLAB_LIBRARIES[method]
    monkeypatch.setattr(
        library,
        "slab_solve",
        functools.partial(keep_solve, solutions, library.slab_solve),
    )
    _, state = chi_map(medium, intensity, method=method)
    assert solutions[0].operator_calls <= FULL_BLOCK_CALLS * medium.table.n_velocity
    assert (
        operator_residuals(medium, intensity, state.deviation).max() <= SOLVE_TOLERANCE
    )


@pytest.mark.parametrize("method", DEVICES)
def test_radial_warm_dark_class_is_zero(monkeypatch, method):
    """A radial class with a zero reference ends at delta 0 and residual 0 from a nonzero start, as the CPU's."""
    _medium, solve, args, kwargs, state = record_lit_radial_solve(
        monkeypatch, SLAB_LIBRARIES[method]
    )  # the medium owns the slab
    dark = np.zeros_like(np.asarray(args[RADIAL_INTENSITY_ARGUMENT]))
    args = replaced(args, RADIAL_INTENSITY_ARGUMENT, dark)
    # Metal takes a NumPy copy of the warm start, CUDA its device array
    initial = np.array(state.deviation) if method == "metal" else state.deviation
    solution = solve(*args, **{**kwargs, "initial": initial, "overwrite": False})
    assert solution.residual == 0.0
    np.testing.assert_array_equal(np.asarray(solution.deviation), 0.0)


@pytest.mark.parametrize(("library", "options"), SYNTHETIC_LIBRARIES)
@pytest.mark.parametrize("count", LOOKUP_CASES, ids=LOOKUP_CASE_IDS)
def test_synthetic_solve_matches_native(count, library, options):
    """A GPU solve of a synthetic case gives native's chi, through the node lookup and g = 3.

    CUDA: the device lookup of the solve's prepare (one axis; the flat node i n_d + k of two)
    against native's, which tests/test_slab_native.py checks against
    the JAX operator; and the generic ground-count kernels (G = 0 of with_ground,
    native/cpu/slab_pixel.h). Metal's prepare looks the nodes up on the host with native's own
    function, so this checks what Metal adds to it: the float32 weights, the flat node of two
    axes, and the generic ground-count kernels (the library compiled at G = 3).
    """
    case = lookup_case(count)
    reference = synthetic_solve(native, case)
    solved = synthetic_solve(library, case, **options)
    assert max(solved.residual, reference.residual) <= SYNTHETIC_TOLERANCE
    np.testing.assert_allclose(
        solved.chi,
        reference.chi,
        rtol=0,
        atol=SYNTHETIC_CHI_RTOL * np.abs(reference.chi).max(),
    )
