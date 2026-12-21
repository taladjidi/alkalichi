"""Radial tier-2 slab solves that are the same on every device library (CUDA, Metal)."""

import numpy as np
import pytest
from alkalichi.nonlocal_chi import SOLVE_TOLERANCE, chi_map
from conftest import (
    CHI_SLACK,
    DARK_CHI_RTOL,
    OWNER_POWER as POWER,
    OWNER_WAIST as WAIST,
    RADIAL_OFF_LEAF_POINTS,
    RADIAL_POINTS_CASES,
    RESIDUAL_ATOL,
    SMALL_WINDOW,
    assert_drive_scale_free,
    chi_error,
    gaussian,
    needs_cuda,
    needs_metal,
    operator_residuals,
    plane_medium,
    radial_medium,
    two_beam_march,
)

DEVICES = (
    pytest.param("cuda", marks=needs_cuda),
    pytest.param("metal", marks=needs_metal),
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
