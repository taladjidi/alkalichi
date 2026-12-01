"""Checks of the Doppler trapezoid mesh: Gaussian moments, the point-count rule and input validation."""

import numpy as np
import pytest
from alkalichi.doppler import doppler_mesh, doppler_points


@pytest.mark.parametrize("n", [41, 1061])
def test_gaussian_moments(n):
    x, w = doppler_mesh(n)
    assert np.sum(w) == pytest.approx(1.0, abs=1e-13)
    assert np.sum(w * x) == pytest.approx(0.0, abs=1e-15)
    assert np.sum(w * x**2) == pytest.approx(0.5, abs=1e-13)


def test_points_rule():
    assert doppler_points(0.0226508, 1.0) == 1061
    assert doppler_points(1.0, 1.0) == 25


@pytest.mark.parametrize("n", [2, 40, 1])
def test_invalid_mesh(n):
    with pytest.raises(ValueError):
        doppler_mesh(n)
