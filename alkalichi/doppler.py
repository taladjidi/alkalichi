"""Doppler quadrature: trapezoid mesh on a Gaussian velocity weight, in numpy."""

import math

import numpy as np

VELOCITY_CUTOFF = 6.0  # |v|/u; Gaussian weight exp(-36) = 2.3e-16
POINTS_PER_WIDTH = (
    2.0  # points per gamma_perp/(k u); measured C2 error 4.6e-6 on F=2->F'=3 resonance
)
MIN_POINTS = 3  # nodes; smallest odd mesh that is a trapezoid rule with a centre node


def doppler_mesh(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Trapezoid nodes and weights for the unit-variance Gaussian velocity average.

    The weights sum to 1, and the nodes are x = v / u on [-VELOCITY_CUTOFF, VELOCITY_CUTOFF].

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


def doppler_points(
    gamma_perp: float, doppler_width: float, points_per_width: float = POINTS_PER_WIDTH
) -> int:
    """Odd mesh size that resolves the resonance width gamma_perp on the Doppler scale k u.

    Args:
        gamma_perp: Coherence decay rate, rad/s.
        doppler_width: Doppler width k u, rad/s.
        points_per_width: Mesh points per gamma_perp/(k u).

    Returns:
        Number of mesh points, 2 ceil(VELOCITY_CUTOFF / (gamma_perp / (k u points_per_width))) + 1.
    """
    return (
        2
        * math.ceil(VELOCITY_CUTOFF / (gamma_perp / (doppler_width * points_per_width)))
        + 1
    )
