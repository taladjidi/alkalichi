"""Checks of the Doppler meshes: Gaussian moments, the point-count criterion, the graded default and input validation."""

import math

import numpy as np
import pytest
from alkalichi import doppler
from alkalichi.doppler import (
    HERMITE_SHARE,
    VELOCITY_CUTOFF,
    VoigtTarget,
    convolution_grid,
    doppler_mesh,
    hermite_mesh,
    hermite_points,
    quadrature_error,
    velocity_mesh,
    velocity_meshes,
    velocity_points,
)
from scipy.special import wofz

DOPPLER_WIDTH = (
    2.2913815897607503e9  # rad/s; k u of Rb87 D2 at 423.15 K (test_susceptibility)
)
GAMMA_PERP = 0.0226508 * DOPPLER_WIDTH  # rad/s; gamma_perp / (k u) of the owner cell
TOLERANCE = 1e-10  # target |trapezoid - exact| of the unit-amplitude Voigt profile
# actual / quadrature_error: 0.651 (-2 GHz) to 1.0005 at these n; 0.036-1.006 over n >= 9 (quadrature_error docstring)
ESTIMATE_BAND = (0.3, 1.15)
UNREACHABLE = {
    "gamma_perp": 1e-6,
    "doppler_width": 1.0,
    "tolerance": 1e-30,
}  # rad/s, rad/s, -; no mesh up to MAX_POINTS resolves y = 1e-6 to 1e-30
CENTRES_HZ = (0.0, -0.5e9, 1e9, -2e9)  # Lorentzian centres, Hz; resonance to wing
GRADED_CENTRES_HZ = (
    0.0,
    -0.5e9,
)  # Lorentzian centres, Hz; near resonance the default is graded
GRADED_RATIO = 10  # trapezoid / graded nodes, at least; measured 1709 / 72 (0 Hz), 1577 / 67 (-0.5 GHz)
# Gaussian moments of the graded mesh: measured 6.2e-11 worst (x^2, -0.5 GHz); the 17-node wing trapezoid has 6.5e-10
GRADED_MOMENT_ATOL = 1e-8
NEST_ATOL = 1e-9  # x; the map inversion is good to GRADED_INVERSE_ATOL = 1e-10
NEST_RTOL = 1e-6  # nodes agree to 1e-10 and the weight varies on the scale y = 0.0227
HERMITE_CENTRES = {
    -2e9: 10,
    -3e9: 6,
    3e9: 6,
}  # Lorentzian centres, Hz: nodes; measured, in the wing, where the uniform mesh takes 17
HERMITE_MOMENT_RTOL = 1e-13  # of Gamma((m+1)/2)/sqrt(pi); measured 2.2e-15 at n = 16
GRID_SPAN = (-3e9, 3e9)  # Hz; laser detunings of the convolution check
GRID_POINTS_PER_WIDTH = 8  # grid nodes per half width; the docs use 2 (7.2e-6 relative)
GRID_TOLERANCE = (
    1e-11  # relative; measured 1.25e-12 (rounding; pole alias exp(-2 pi 8) = 1.5e-22)
)
LOOSE_SHARE = 1e-5  # of |chi(0)|; the share of the pumping tables
UNGRADED_CENTRE_HZ, UNGRADED_TOLERANCE = 1e9, 1e-13  # a tolerance no graded mesh meets
MASS_ATOL = 1e-12  # sum w against erf(5); measured 7.5e-13 (n = 41), 3.7e-14 (n = 1061)
MOMENT_ATOL = 3e-11  # sum w x^2 against its integral over the mesh's span; measured 1.8e-11 (n = 41), 4.6e-14 (n = 1061)


@pytest.mark.parametrize("n", [41, 1061])
def test_gaussian_moments(n):
    x, w = doppler_mesh(n)
    v = VELOCITY_CUTOFF
    assert np.sum(w) == pytest.approx(math.erf(v), abs=MASS_ATOL)
    assert np.sum(w * x) == pytest.approx(0.0, abs=1e-15)
    second = math.erf(v) / 2 - v * math.exp(-(v**2)) / math.sqrt(math.pi)
    assert np.sum(w * x**2) == pytest.approx(second, abs=MOMENT_ATOL)


def _voigt(centre):
    """The average k u <1 / (centre - k u x + i gamma_perp)>, exact by Faddeeva w."""
    return -1j * math.sqrt(math.pi) * wofz((centre + 1j * GAMMA_PERP) / DOPPLER_WIDTH)


def _voigt_error(mesh, centre):
    """|mesh average - exact| of the average of _voigt."""
    x, w = mesh
    average = DOPPLER_WIDTH * np.sum(w / (centre - DOPPLER_WIDTH * x + 1j * GAMMA_PERP))
    return abs(average - _voigt(centre))


@pytest.mark.parametrize("centre_hz", CENTRES_HZ)
def test_velocity_points_meets_voigt_closed_form(centre_hz):
    """The chosen mesh meets the tolerance on the Voigt profile, and two nodes fewer do not."""
    centre = np.array([2 * math.pi * centre_hz])
    amplitude = np.array([DOPPLER_WIDTH])
    n = velocity_points(centre, amplitude, GAMMA_PERP, DOPPLER_WIDTH, TOLERANCE)
    assert _voigt_error(doppler_mesh(n), centre[0]) <= TOLERANCE
    assert _voigt_error(doppler_mesh(n - 2), centre[0]) > TOLERANCE / 2
    estimate = quadrature_error(n, centre, amplitude, GAMMA_PERP, DOPPLER_WIDTH)
    error = _voigt_error(doppler_mesh(n), centre[0])
    assert ESTIMATE_BAND[0] <= error / estimate <= ESTIMATE_BAND[1]


def _unit_target(centre_hz):
    """One unit-amplitude Lorentzian of the owner cell, centred at centre_hz."""
    centre = np.array([2 * math.pi * centre_hz])
    return VoigtTarget(
        centre, np.array([DOPPLER_WIDTH]), GAMMA_PERP, DOPPLER_WIDTH, TOLERANCE
    )


@pytest.mark.parametrize("centre_hz", GRADED_CENTRES_HZ)
def test_velocity_mesh_graded_near_resonance(centre_hz):
    """Near resonance the default mesh is graded, converged and GRADED_RATIO times smaller.

    Its weights are positive, its Gaussian moments are 1, 0, 1/2 within GRADED_MOMENT_ATOL,
    and it meets the Voigt closed form within TOLERANCE.
    """
    target = _unit_target(centre_hz)
    x, w = velocity_mesh([target])
    assert np.all(w > 0)
    assert np.sum(w) == pytest.approx(1.0, abs=GRADED_MOMENT_ATOL)
    assert np.sum(w * x) == pytest.approx(0.0, abs=GRADED_MOMENT_ATOL)
    assert np.sum(w * x**2) == pytest.approx(0.5, abs=GRADED_MOMENT_ATOL)
    error = _voigt_error((x, w), target.centres[0])
    assert error <= TOLERANCE
    assert velocity_points(*target) >= GRADED_RATIO * x.size


@pytest.mark.parametrize("n", [2, 6, 16])
def test_hermite_mesh_moments(n):
    """The rule of n nodes has the Gaussian moments up to degree 2 n - 1, and not degree 2 n."""
    x, w = hermite_mesh(n)
    for m in range(2 * n + 1):
        scale = math.gamma((m + 1) / 2) / math.sqrt(math.pi)
        exact = 0.0 if m % 2 else scale
        error = abs(np.sum(w * x**m) - exact) / scale
        if m < 2 * n:
            assert error <= HERMITE_MOMENT_RTOL
        else:
            assert error > HERMITE_MOMENT_RTOL


@pytest.mark.parametrize(("centre_hz", "n"), HERMITE_CENTRES.items())
def test_velocity_meshes_wing_is_hermite(centre_hz, n):
    """In the wing the default is the smallest Gauss-Hermite rule within its share of the tolerance.

    The uniform mesh of velocity_points is the only other one.
    """
    target = _unit_target(centre_hz)
    hermite, uniform = velocity_meshes([target])
    for mesh, expected in (
        (hermite, hermite_mesh(n)),
        (uniform, doppler_mesh(velocity_points(*target))),
        (velocity_mesh([target]), hermite),
    ):
        np.testing.assert_array_equal(mesh[0], expected[0])
        np.testing.assert_array_equal(mesh[1], expected[1])
    centre = target.centres[0]
    assert _voigt_error(hermite, centre) <= HERMITE_SHARE * TOLERANCE
    assert _voigt_error(hermite_mesh(n - 1), centre) > HERMITE_SHARE * TOLERANCE


def test_hermite_points_none():
    """No size where a pole lies inside the distribution, or from the limit on."""
    for centre_hz in GRADED_CENTRES_HZ:
        target = _unit_target(centre_hz)
        assert hermite_points([target], velocity_points(*target)) is None
    for centre_hz, n in HERMITE_CENTRES.items():
        assert hermite_points([_unit_target(centre_hz)], n) is None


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


@pytest.mark.parametrize("centre_hz", GRADED_CENTRES_HZ)
def test_velocity_mesh_doubling_nests(centre_hz):
    """One doubling gives 2 n - 1 nodes: the nodes of the mesh of n, with half their weight, and the midpoints in t."""
    target = _unit_target(centre_hz)
    meshes = velocity_meshes([target])
    base, finer = next(meshes), next(meshes)
    assert finer[0].size == 2 * base[0].size - 1
    np.testing.assert_allclose(finer[0][::2], base[0], rtol=0, atol=NEST_ATOL)
    np.testing.assert_allclose(finer[1][::2], base[1] / 2, rtol=NEST_RTOL, atol=0)


@pytest.mark.parametrize("centre_hz", GRADED_CENTRES_HZ)
def test_velocity_meshes_with_a_share_start_smaller(centre_hz):
    """A share puts smaller graded meshes first, within it of the Voigt closed form, and changes none of the others."""
    target = _unit_target(centre_hz)
    usual = [x.size for x, _ in velocity_meshes([target])]
    meshes = list(velocity_meshes([target], LOOSE_SHARE))
    sizes = [x.size for x, _ in meshes]
    n_loose = len(sizes) - len(usual)
    assert n_loose == len(doppler.LOOSE_STEPS)
    assert sizes[n_loose:] == usual
    assert sizes == sorted(set(sizes))
    chi_zero = abs(_voigt(target.centres[0]))
    for mesh, step in zip(meshes, doppler.LOOSE_STEPS, strict=False):
        error = _voigt_error(mesh, target.centres[0])
        assert TOLERANCE < error <= step * LOOSE_SHARE * chi_zero


@pytest.mark.parametrize("centre_hz", HERMITE_CENTRES)
def test_velocity_meshes_with_a_share_keep_the_hermite_rule(centre_hz):
    """Where a Gauss-Hermite rule fits, a share adds no mesh."""
    target = _unit_target(centre_hz)
    usual, loose = (list(velocity_meshes([target], s)) for s in (0.0, LOOSE_SHARE))
    assert [x.size for x, _ in loose] == [x.size for x, _ in usual]


def test_velocity_meshes_with_a_share_and_no_graded_mesh():
    """Where only the uniform mesh meets the tolerance, a share puts its graded meshes before it."""
    target = _unit_target(UNGRADED_CENTRE_HZ)._replace(tolerance=UNGRADED_TOLERANCE)
    (usual,) = (x.size for x, _ in velocity_meshes([target]))
    *loose, last = (x.size for x, _ in velocity_meshes([target], LOOSE_SHARE))
    assert last == usual
    assert len(loose) == len(doppler.LOOSE_STEPS)
    assert loose == sorted(set(loose)) and loose[-1] < usual


def test_velocity_meshes_end_at_the_uniform_mesh():
    """The doublings grow and stay below the uniform count; the uniform trapezoid ends them."""
    target = _unit_target(0.0)
    *graded, (x, w) = velocity_meshes([target])
    sizes = [mesh[0].size for mesh in graded]
    assert len(sizes) > 1
    assert sizes == sorted(set(sizes)) and sizes[-1] < x.size
    expected = doppler_mesh(velocity_points(*target))
    np.testing.assert_array_equal(x, expected[0])
    np.testing.assert_array_equal(w, expected[1])
