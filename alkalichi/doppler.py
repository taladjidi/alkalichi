"""Doppler quadrature: trapezoid mesh on a Gaussian velocity weight, in numpy."""

import math

import numpy as np

VELOCITY_CUTOFF = 6.0  # |v|/u; Gaussian weight exp(-36) = 2.3e-16 (derivations/doppler)
MIN_POINTS = 3  # nodes; smallest odd mesh that is a trapezoid rule with a centre node
MAX_POINTS = 40001  # nodes; search cap, 24x the 1689 of the Rb87 D2 resonance at 423 K


def doppler_mesh(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Trapezoid nodes and weights for the Gaussian velocity average exp(-x^2) / sqrt(pi).

    The nodes are x = v / u on [-VELOCITY_CUTOFF, VELOCITY_CUTOFF]. The weights sum to 1 only
    up to the trapezoid error of the mesh: 3.385 at n = 3, 1 + 1e-4 at n = 13, 1 + 2.5e-12 at
    n = 21, 1 to rounding from n = 41 (measured on this function).

    Args:
        n_points: Number of nodes, odd and at least 3. An odd n keeps x = 0 on the mesh.

    Returns:
        Nodes x and weights w, each of shape (n_points,).

    Raises:
        ValueError: If n_points is below 3 or even.
    """
    if n_points < MIN_POINTS or n_points % 2 == 0:
        raise ValueError(
            f"n_points must be odd and at least {MIN_POINTS}, got {n_points}"
        )
    else:
        x = np.linspace(-VELOCITY_CUTOFF, VELOCITY_CUTOFF, n_points)
        w = (x[1] - x[0]) * np.exp(-(x**2)) / math.sqrt(math.pi)
        w[0] /= 2.0
        w[-1] /= 2.0
        return x, w


def quadrature_error(
    n_points: int,
    centres: np.ndarray,
    amplitudes: np.ndarray,
    gamma_perp: float,
    doppler_width: float,
) -> float:
    """Poisson-summation estimate of the trapezoid error of a sum of Doppler-averaged Lorentzians.

    Each term r is amplitudes_r <1 / (centres_r - k u x + i gamma_perp)> over the Gaussian x.
    With h the node spacing, y = gamma_perp / (k u) and x_r = centres_r / (k u), the error of
    term r is asymptotically |amplitudes_r| / (k u sqrt(pi)) times the pole alias
    2 pi exp(-x_r^2 + y^2) / (exp(2 pi y / h) - 1) plus the Gaussian alias
    2 sqrt(pi) exp(-pi^2 / h^2) / max(|x_r|, |pi / h - y|) (derivation in notes/design/performance.md).

    It is an estimate, not a bound: on one Voigt profile with y = 0.0227 (Rb87 D2 at 423 K,
    waist 2.23 mm), x_r from -6 to 6 every 0.01, odd n_points from 9 to 2999 and an estimate
    above 1e-12, actual / estimate spans 0.047 (n_points = 9, |x_r| = 0.75) to 1.15
    (n_points = 2425, |x_r| = 0.28).

    Args:
        n_points: Number of mesh nodes, as in doppler_mesh.
        centres: Detuning of each Lorentzian at rest, rad/s.
        amplitudes: Weight of each Lorentzian, in the units of the result times rad/s.
        gamma_perp: Lorentzian half width, rad/s.
        doppler_width: Doppler width k u, rad/s.

    Returns:
        Estimate of |trapezoid - exact|, summed over the terms; tight from n_points ~ 9.
    """
    h = 2 * VELOCITY_CUTOFF / (n_points - 1)
    y = gamma_perp / doppler_width
    x = np.asarray(centres) / doppler_width
    scale = np.abs(np.asarray(amplitudes)) / (doppler_width * math.sqrt(math.pi))
    decay = 2 * math.pi * y / h
    pole = 2 * math.pi * np.exp(-(x**2) + y**2 - decay) / -math.expm1(-decay)
    gauss = (
        2
        * math.sqrt(math.pi)
        * math.exp(-(math.pi**2) / h**2)
        / np.maximum(np.abs(x), abs(math.pi / h - y))
    )
    return float(np.sum(scale * (pole + gauss)))


def velocity_points(
    centres: np.ndarray,
    amplitudes: np.ndarray,
    gamma_perp: float,
    doppler_width: float,
    tolerance: float,
) -> int:
    """Smallest odd mesh size whose quadrature_error is at most tolerance.

    Args:
        centres: Detuning of each Lorentzian at rest, rad/s.
        amplitudes: Weight of each Lorentzian, in the units of tolerance times rad/s.
        gamma_perp: Lorentzian half width, rad/s.
        doppler_width: Doppler width k u, rad/s.
        tolerance: Largest accepted quadrature error.

    Returns:
        Odd number of nodes, at least MIN_POINTS.

    Raises:
        ValueError: If no odd size up to MAX_POINTS meets the tolerance.
    """
    for n_points in range(MIN_POINTS, MAX_POINTS + 1, 2):
        error = quadrature_error(
            n_points, centres, amplitudes, gamma_perp, doppler_width
        )
        if error <= tolerance:
            return n_points
        else:
            pass
    raise ValueError(
        f"no mesh up to {MAX_POINTS} nodes meets tolerance {tolerance:.3g}"
    )


def convolution_grid(
    span: tuple[float, float], step: float, doppler_width: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Laser detunings, padded class detunings and Maxwell weights for a Doppler convolution.

    On a uniform detuning grid the Doppler average
    chi(Delta) = sum_x w_x chi_class(Delta - k u x) is a discrete convolution:
    np.convolve(chi_class(classes), weights, mode="valid") is chi on laser. The weights
    are the doppler_mesh rule with node spacing step / doppler_width, cut at
    VELOCITY_CUTOFF (end nodes not halved: their weight is below 2.3e-16).

    Args:
        span: First and last laser detuning, any frequency unit.
        step: Grid spacing, same unit, below the homogeneous width to resolve the lines.
        doppler_width: Doppler width k u, same unit.

    Returns:
        laser of shape (n,), classes of shape (n + 2 m,) and weights of shape (2 m + 1,),
        with m = ceil(VELOCITY_CUTOFF * doppler_width / step).

    Raises:
        ValueError: If step or doppler_width is not positive and finite, or span is not
            finite and increasing.
    """
    if not (
        0 < step < math.inf
        and 0 < doppler_width < math.inf
        and -math.inf < span[0] <= span[1] < math.inf
    ):
        raise ValueError(
            f"need finite step > 0, doppler_width > 0, span[0] <= span[1]; got {step}, {doppler_width}, {span}"
        )
    else:
        n_half = math.ceil(VELOCITY_CUTOFF * doppler_width / step)
        laser = np.arange(span[0], span[1] + step / 2, step)
        classes = laser[0] + step * np.arange(-n_half, laser.size + n_half)
        x = step / doppler_width * np.arange(-n_half, n_half + 1)
        return (
            laser,
            classes,
            step / doppler_width * np.exp(-(x**2)) / math.sqrt(math.pi),
        )
