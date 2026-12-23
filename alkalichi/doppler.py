"""Doppler quadrature on a Gaussian velocity weight, in numpy: Gauss-Hermite, uniform trapezoid and graded (sinh-map) trapezoid meshes."""

import math
from collections.abc import Iterator, Sequence
from typing import NamedTuple

import numpy as np
from scipy.special import wofz

VELOCITY_CUTOFF = 5.0  # |v|/u; the tails dropped hold erfc(5) = 1.5e-12 of the atoms, at most 0.03 of doppler_tolerance on chi(0) (Rb87 D2, 100-200 C, -10 to +12 GHz); classes of weight below 1e-16 can stall the two-beam slab solve (benchmarks/profiles/2026-12-22-velocity-cutoff.md)
MIN_POINTS = 3  # nodes; smallest odd mesh that is a trapezoid rule with a centre node
MAX_POINTS = 40001  # nodes; search cap, 28x the 1419 of the Rb87 D2 resonance at 423 K
HERMITE_MIN_POINTS = 2  # nodes; first size the Gauss-Hermite search tries
HERMITE_MAX_POINTS = 16  # nodes; last size it tries, about the 13 to 17 nodes of the smallest default trapezoids (Rb87 D2, 60-200 C)
HERMITE_SHARE = 0.25  # of the tolerance on chi(0) that the Gauss-Hermite rule may use; its error on chi(I) reaches 2.7 times the one on chi(0) (Rb87 D2, 100-200 C, -10 to +12 GHz, measured 2026-12-22)
GRADED_MIN_POINTS = 9  # nodes; first size the graded search tries
GRADED_STEP = 2  # nodes between two sizes of the graded search
GRADED_MARGIN = 1.25  # node factor over the smallest size meeting the tolerance on chi(0); without it chi(I) reaches 10x the tolerance (+1 GHz), with it 0.3x (Rb87 D2, 150 C, -1.5 to +1 GHz, measured 2026-12-18)
# of velocity_meshes' share: tolerances of its loose graded meshes on chi(0), over |chi(0)|. The second
# serves where weak beams refuse the first (-1, 0 and +0.5 GHz; Rb87 D2, 80-170 C, measured 2026-12-23)
LOOSE_STEPS = (1.0, 0.1)
GRADED_SAMPLES_PER_WIDTH = 8  # uniform x samples per Lorentzian half width that start the inversion of the graded map
GRADED_NEWTON_STEPS = 6  # Newton steps of the inversion; 4 reach rounding from the sampled start (Rb87 D2, 60-200 C)
VELOCITY_SPAN = 2 * VELOCITY_CUTOFF  # |v|/u; length of the velocity interval
END_WEIGHT = 0.5  # trapezoid weight of an end node, in units of the step
POLE_DECIMALS = 9  # decimals of x = v/u at which two poles count as one; Zeeman sublevels of one F -> F' line differ by rounding only
GRADED_INVERSE_ATOL = 1e-10  # largest accepted |t(x_j) - t_j| after the inversion, in units of x; rounding leaves about 1e-14


def doppler_mesh(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Trapezoid nodes and weights for the Gaussian velocity average exp(-x^2) / sqrt(pi).

    The nodes are x = v / u on [-VELOCITY_CUTOFF, VELOCITY_CUTOFF]. The weights sum to 1 only
    up to the trapezoid error of the mesh: 2.821 at n = 3, 1 + 1.3e-6 at n = 13, 1 + 1.6e-11 at
    n = 17, 1 - 2.3e-12 at n = 41, the share cut with the tails, erfc(5) = 1.5e-12, and the
    halved end weight (measured on this function).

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


def hermite_mesh(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Hermite nodes and weights for the Gaussian velocity average exp(-x^2) / sqrt(pi).

    The rule is exact on polynomials in x up to degree 2 n_points - 1. On a Lorentzian whose
    pole lies outside the thermal distribution it converges in a few nodes, where the
    trapezoid still has to span the whole Gaussian; on a pole inside it does not converge.

    Args:
        n_points: Number of nodes, at least 1.

    Returns:
        Nodes x (increasing) and weights w, each of shape (n_points,); the weights sum to 1.
    """
    x, w = np.polynomial.hermite.hermgauss(n_points)
    return x, w / math.sqrt(math.pi)


class VoigtTarget(NamedTuple):
    """The weak-field chi(0) of one line as a sum of Doppler-averaged Lorentzians, and its tolerance.

    chi(0) = -sum_r amplitudes_r <1 / (centres_r - k u x + i gamma_perp)> over the Gaussian x;
    each average is exactly -i sqrt(pi) / (k u) w((centres_r + i gamma_perp) / (k u)), with w
    the Faddeeva function (the Voigt profile, :doc:`/derivations/doppler`).

    Attributes:
        centres: Detuning of each Lorentzian at rest, rad/s.
        amplitudes: Weight of each Lorentzian, >= 0, in the units of tolerance times rad/s.
        gamma_perp: Lorentzian half width, rad/s.
        doppler_width: Doppler width k u, rad/s.
        tolerance: Largest accepted |delta chi| of the line.
    """

    centres: np.ndarray
    amplitudes: np.ndarray
    gamma_perp: float
    doppler_width: float
    tolerance: float


def _graded_map(x: np.ndarray, poles: np.ndarray, width: float) -> np.ndarray:
    """t(x) = x + sum_r asinh((x - x_r) / width): uniform steps in t crowd x within width of each pole."""
    return x + np.sum(np.arcsinh((x[:, None] - poles) / width), axis=1)


def _graded_density(x: np.ndarray, poles: np.ndarray, width: float) -> np.ndarray:
    """dt/dx of _graded_map: 1 + sum_r 1 / sqrt((x - x_r)^2 + width^2), at least 1."""
    return 1.0 + np.sum(1.0 / np.hypot(x[:, None] - poles, width), axis=1)


def _graded_nodes(t: np.ndarray, poles: np.ndarray, width: float) -> np.ndarray:
    """The x of each t of _graded_map on the cutoff interval: sampled start, then Newton.

    Raises:
        RuntimeError: If the inversion is not within GRADED_INVERSE_ATOL.
    """
    count = math.ceil(VELOCITY_SPAN / width * GRADED_SAMPLES_PER_WIDTH) + 1
    samples = np.linspace(-VELOCITY_CUTOFF, VELOCITY_CUTOFF, count)
    x = np.interp(t, _graded_map(samples, poles, width), samples)
    for _ in range(GRADED_NEWTON_STEPS):
        x = x - (_graded_map(x, poles, width) - t) / _graded_density(x, poles, width)
    residual = float(np.max(np.abs(_graded_map(x, poles, width) - t)))
    if residual > GRADED_INVERSE_ATOL:
        raise RuntimeError(
            f"the graded Doppler map did not invert: residual {residual:.1e} at width {width:.1e}"
        )
    else:
        return x


def graded_mesh(
    n_points: int, poles: np.ndarray, width: float
) -> tuple[np.ndarray, np.ndarray]:
    """Trapezoid nodes and weights, uniform in t(x) = x + sum_r asinh((x - x_r) / width), for the Gaussian velocity average.

    The node density in x is dt/dx = 1 + sum_r 1 / sqrt((x - x_r)^2 + width^2): the spacing
    falls to about width / n-th of the step in t on each pole and grows in proportion to the
    distance from it, so a Lorentzian of half width width centred on a pole is as smooth in t
    as the Gaussian is. The rule is a trapezoid in t, so its error falls exponentially with
    n_points, and the mesh of 2 n_points - 1 nodes holds every node of this one, with half
    its weight.

    Args:
        n_points: Number of nodes, at least 2.
        poles: Pole positions x_r = centre / (k u), any number, any sign.
        width: Lorentzian half width y = gamma_perp / (k u), > 0.

    Returns:
        Nodes x (increasing, the first and last at -+VELOCITY_CUTOFF) and weights w, each of
        shape (n_points,).

    Raises:
        RuntimeError: If the map did not invert (_graded_nodes).
    """
    poles = np.asarray(poles, dtype=float)
    ends = _graded_map(np.array([-VELOCITY_CUTOFF, VELOCITY_CUTOFF]), poles, width)
    t = np.linspace(ends[0], ends[1], n_points)
    x = _graded_nodes(t, poles, width)
    x[0], x[-1] = -VELOCITY_CUTOFF, VELOCITY_CUTOFF
    w = (
        (t[1] - t[0])
        / _graded_density(x, poles, width)
        * np.exp(-(x**2))
        / math.sqrt(math.pi)
    )
    w[[0, -1]] *= END_WEIGHT
    return x, w


def _voigt_averages(target: VoigtTarget) -> np.ndarray:
    """The exact average of each term of a VoigtTarget, the Faddeeva closed form."""
    ku = target.doppler_width
    z = (np.asarray(target.centres) + 1j * target.gamma_perp) / ku
    return -1j * math.sqrt(math.pi) / ku * wofz(z)


def voigt_error(mesh: tuple[np.ndarray, np.ndarray], target: VoigtTarget) -> float:
    """Sum over the terms of |amplitude_r| |mesh average - exact Voigt| of a VoigtTarget.

    The exact average is the closed form of _voigt_averages. Summing the terms' moduli
    bounds |delta chi(0)| without relying on cancellation between the lines.

    Args:
        mesh: Nodes x and weights w.
        target: The line's Lorentzian sum.

    Returns:
        The bound on |delta chi(0)|, in the units of target.tolerance.
    """
    x, w = mesh
    centres = np.asarray(target.centres)[:, None]
    ku = target.doppler_width
    average = np.sum(w / (centres - ku * x + 1j * target.gamma_perp), axis=1)
    error = np.abs(average - _voigt_averages(target))
    return float(np.sum(np.abs(target.amplitudes) * error))


def _mesh_poles(targets: Sequence[VoigtTarget]) -> tuple[np.ndarray, float]:
    """Distinct poles x_r (to POLE_DECIMALS) of nonzero amplitude inside the cutoff of every target, and the narrowest half width y."""
    poles = np.concatenate(
        [
            np.asarray(t.centres)[np.asarray(t.amplitudes) != 0] / t.doppler_width
            for t in targets
        ]
    )
    width = min(t.gamma_perp / t.doppler_width for t in targets)
    inside = poles[np.abs(poles) < VELOCITY_CUTOFF]
    return np.unique(np.round(inside, POLE_DECIMALS)), width


def uniform_mesh(targets: Sequence[VoigtTarget]) -> tuple[np.ndarray, np.ndarray]:
    """doppler_mesh of the largest velocity_points of the targets.

    Raises:
        ValueError: If no uniform mesh up to MAX_POINTS meets a target (velocity_points).
    """
    return doppler_mesh(max(velocity_points(*target) for target in targets))


def graded_points(targets: Sequence[VoigtTarget], limit: int) -> int | None:
    """Node count of the graded mesh of the targets, or None if it is not below limit.

    GRADED_MARGIN times the smallest size (from GRADED_MIN_POINTS, by GRADED_STEP) whose
    voigt_error is at most the tolerance of every target, rounded up.

    Args:
        targets: The weak-field chi(0) of each line the mesh serves, with its tolerance.
        limit: Node count from which the graded mesh is not worth it (the uniform count).

    Returns:
        The count, below limit, or None.
    """
    poles, width = _mesh_poles(targets)
    for n_points in range(GRADED_MIN_POINTS, limit, GRADED_STEP):
        mesh = graded_mesh(n_points, poles, width)
        if all(voigt_error(mesh, target) <= target.tolerance for target in targets):
            padded = math.ceil(GRADED_MARGIN * n_points)
            return padded if padded < limit else None
    return None


def hermite_points(targets: Sequence[VoigtTarget], limit: int) -> int | None:
    """Smallest Gauss-Hermite size whose voigt_error is within HERMITE_SHARE of every tolerance, or None.

    Args:
        targets: The weak-field chi(0) of each line the mesh serves, with its tolerance.
        limit: Node count from which the rule is not worth it (the uniform count).

    Returns:
        The size, from HERMITE_MIN_POINTS to HERMITE_MAX_POINTS and below limit, or None.
    """
    for n_points in range(HERMITE_MIN_POINTS, min(limit, HERMITE_MAX_POINTS + 1)):
        mesh = hermite_mesh(n_points)
        if all(
            voigt_error(mesh, target) <= HERMITE_SHARE * target.tolerance
            for target in targets
        ):
            return n_points
    return None


def _loosened(target: VoigtTarget, share: float) -> VoigtTarget:
    """The target with its tolerance raised to that share of |chi(0)|, where it is below."""
    chi_zero = abs(np.sum(np.asarray(target.amplitudes) * _voigt_averages(target)))
    return target._replace(tolerance=max(target.tolerance, share * float(chi_zero)))


def _loose_sizes(targets: Sequence[VoigtTarget], share: float, limit: int) -> list[int]:
    """Sizes below limit, increasing, of the graded meshes with LOOSE_STEPS of a share of |chi(0)| as tolerance."""
    sizes = (
        graded_points([_loosened(target, step * share) for target in targets], limit)
        for step in LOOSE_STEPS
    )
    return sorted({size for size in sizes if size is not None})


def velocity_meshes(
    targets: Sequence[VoigtTarget], share: float = 0.0
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """The Gauss-Hermite rule of one or more lines off resonance, the graded mesh and its doublings near it, then the uniform mesh.

    The Gauss-Hermite rule is hermite_mesh with hermite_points nodes, when there is such a
    size. The graded mesh is graded_mesh on the targets' poles with graded_points nodes: chi(0) is
    checked against its exact closed form (voigt_error). chi(0) does not bound the error at
    high intensity, where a light-shifted feature can sit away from the poles: a table builder
    compares its own chi(I) on two consecutive meshes. Each doubling takes n to 2 n - 1, the
    same nodes plus the midpoints in t; uniform_mesh ends the sequence in place of the first
    size that reaches its own. Where no Gauss-Hermite rule fits, a share puts smaller graded
    meshes, whose chi(0) misses the tolerance, before the first (LOOSE_STEPS).

    Args:
        targets: The weak-field chi(0) of each line the meshes serve, with its tolerance.
        share: Error of chi(0), over |chi(0)|, that the smallest graded mesh may have; 0 for none.

    Yields:
        Nodes x and weights w.

    Raises:
        ValueError: If no uniform mesh up to MAX_POINTS meets a target (velocity_points).
    """
    uniform = uniform_mesh(targets)
    limit = uniform[0].size
    n_points = hermite_points(targets, limit)
    if n_points is not None:
        yield hermite_mesh(n_points)
        share = 0.0
    n_points = graded_points(targets, limit) or limit
    poles, width = _mesh_poles(targets)
    for n_loose in _loose_sizes(targets, share, n_points) if share else ():
        yield graded_mesh(n_loose, poles, width)
    while n_points < limit:
        yield graded_mesh(n_points, poles, width)
        n_points = 2 * n_points - 1
    yield uniform


def velocity_mesh(targets: Sequence[VoigtTarget]) -> tuple[np.ndarray, np.ndarray]:
    """Default Doppler mesh of one or more lines, the first of velocity_meshes: Gauss-Hermite off resonance, graded near it, uniform when that is smaller."""
    return next(velocity_meshes(targets))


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
    2 sqrt(pi) exp(-pi^2 / h^2) / max(|x_r|, |pi / h - y|) (derivation in :doc:`/derivations/doppler`).

    It is an estimate, not a bound: on one Voigt profile with y = 0.0227 (Rb87 D2 at 423 K,
    waist 2.23 mm), x_r from -6 to 6 every 0.01, odd n_points from 9 to 2999 and an estimate
    above 1e-10, actual / estimate spans 0.036 (n_points = 17, |x_r| = 5.06) to 1.006
    (n_points = 565, |x_r| = 4.03). Below about 1e-11 the tails cut at VELOCITY_CUTOFF, which
    it leaves out, dominate for x_r near the edge.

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
    VELOCITY_CUTOFF (end nodes not halved: their weight is below 1.4e-11).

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
