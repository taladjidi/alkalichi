"""Checks of the Doppler trapezoid mesh: Gaussian moments, the point-count criterion and input validation."""

import math

import numpy as np
import pytest
from alkalichi.doppler import (
    convolution_grid,
    doppler_mesh,
    quadrature_error,
    velocity_points,
)
from scipy.special import wofz

DOPPLER_WIDTH = (
    2.2913815897607503e9  # rad/s; k u of Rb87 D2 at 423.15 K (test_susceptibility)
)
GAMMA_PERP = 0.0226508 * DOPPLER_WIDTH  # rad/s; gamma_perp / (k u) of the owner cell
TOLERANCE = 1e-10  # target |trapezoid - exact| of the unit-amplitude Voigt profile
# actual / quadrature_error: 0.565 (-2 GHz) to 1.0001 at these n; 0.047-1.15 over n >= 9 (quadrature_error docstring)
ESTIMATE_BAND = (0.3, 1.15)
UNREACHABLE = {
    "gamma_perp": 1e-6,
    "doppler_width": 1.0,
    "tolerance": 1e-30,
}  # rad/s, rad/s, -; no mesh up to MAX_POINTS resolves y = 1e-6 to 1e-30
CENTRES_HZ = (0.0, -0.5e9, 1e9, -2e9)  # Lorentzian centres, Hz; resonance to wing
GRID_SPAN = (-3e9, 3e9)  # Hz; laser detunings of the convolution check
GRID_POINTS_PER_WIDTH = 8  # grid nodes per half width; the docs use 2 (7.2e-6 relative)
GRID_TOLERANCE = (
    1e-11  # relative; measured 1.25e-12 (rounding; pole alias exp(-2 pi 8) = 1.5e-22)
)


@pytest.mark.parametrize("n", [41, 1061])
def test_gaussian_moments(n):
    x, w = doppler_mesh(n)
    assert np.sum(w) == pytest.approx(1.0, abs=1e-13)
    assert np.sum(w * x) == pytest.approx(0.0, abs=1e-15)
    assert np.sum(w * x**2) == pytest.approx(0.5, abs=1e-13)


def _voigt_error(n_points, centre):
    """|trapezoid - exact| of k u <1 / (centre - k u x + i gamma_perp)>, exact by Faddeeva w."""
    x, w = doppler_mesh(n_points)
    trapezoid = DOPPLER_WIDTH * np.sum(
        w / (centre - DOPPLER_WIDTH * x + 1j * GAMMA_PERP)
    )
    exact = -1j * math.sqrt(math.pi) * wofz((centre + 1j * GAMMA_PERP) / DOPPLER_WIDTH)
    return abs(trapezoid - exact)


@pytest.mark.parametrize("centre_hz", CENTRES_HZ)
def test_velocity_points_meets_voigt_closed_form(centre_hz):
    """The chosen mesh meets the tolerance on the Voigt profile, and two nodes fewer do not."""
    centre = np.array([2 * math.pi * centre_hz])
    amplitude = np.array([DOPPLER_WIDTH])
    n = velocity_points(centre, amplitude, GAMMA_PERP, DOPPLER_WIDTH, TOLERANCE)
    assert _voigt_error(n, centre[0]) <= TOLERANCE
    assert _voigt_error(n - 2, centre[0]) > TOLERANCE / 2
    estimate = quadrature_error(n, centre, amplitude, GAMMA_PERP, DOPPLER_WIDTH)
    assert ESTIMATE_BAND[0] <= _voigt_error(n, centre[0]) / estimate <= ESTIMATE_BAND[1]


def test_velocity_points_out_of_range():
    """A tolerance no mesh up to MAX_POINTS can meet raises ValueError."""
    with pytest.raises(ValueError):
        velocity_points(np.zeros(1), np.ones(1), **UNREACHABLE)


@pytest.mark.parametrize("n", [2, 40, 1])
def test_invalid_mesh(n):
    with pytest.raises(ValueError):
        doppler_mesh(n)


def test_convolution_grid_matches_voigt():
    """np.convolve on the grid reproduces the Faddeeva Voigt profile of a Lorentzian at rest."""
    doppler_hz = DOPPLER_WIDTH / (2 * math.pi)
    gamma_hz = GAMMA_PERP / (2 * math.pi)
    laser, classes, weights = convolution_grid(
        GRID_SPAN, gamma_hz / GRID_POINTS_PER_WIDTH, doppler_hz
    )
    assert classes.size == laser.size + weights.size - 1
    averaged = np.convolve(1 / (classes + 1j * gamma_hz), weights, mode="valid")
    exact = (
        -1j
        * math.sqrt(math.pi)
        / doppler_hz
        * wofz((laser + 1j * gamma_hz) / doppler_hz)
    )
    assert np.max(np.abs(averaged - exact)) <= GRID_TOLERANCE * np.max(np.abs(exact))


@pytest.mark.parametrize(
    "step, width, span",
    [
        (0.0, 1.0, (0, 1)),
        (1.0, -1.0, (0, 1)),
        (1.0, 1.0, (1, 0)),
        (math.nan, 1.0, (0, 1)),
        (1.0, math.inf, (0, 1)),
        (1.0, 1.0, (0, math.inf)),
    ],
)
def test_convolution_grid_invalid(step, width, span):
    with pytest.raises(ValueError, match="need finite step > 0"):
        convolution_grid(span, step, width)
