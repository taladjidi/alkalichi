"""Radiation trapping: the Holstein-Biberman kernel of resonance photons in a cylinder, in numpy.

Under complete frequency redistribution (CFR) an excited atom emits a photon with spectrum
phi(nu) in a random direction. It is absorbed at distance rho with density
K(rho) = -(dT/drho) / (4 pi rho^2), where T(rho) = int phi(nu) exp(-k(nu) rho) dnu is the
probability to fly farther than rho, and the excited fraction obeys n = s + K * n
(Holstein, Phys. Rev. 72, 1212 (1947); stated as Colbert, PhD thesis, Lehigh 1990,
eqs. 2.3.1-2.3.4, https://preserve.lehigh.edu/system/files/derivatives/coverpage/425321.pdf#page=41).
A spectrum enters every function only as its absorption coefficients k_j and emission
weights phi_j dnu_j (summing to 1): T(rho) = sum_j phi_j dnu_j exp(-k_j rho).

In an infinite cylinder with a source uniform along z, the z-integrated kernel is a 2D
kernel whose survival probability beyond a transverse distance s is
T_perp(s) = sum_j phi_j dnu_j Ki_2(k_j s), with the Bickley-Naylor functions
Ki_n(x) = int_0^{pi/2} cos^(n-1) theta exp(-x / cos theta) d theta
(docs/explanation/radiation-trapping.md derives it). cylinder_operator discretises the
2D problem by collision probabilities: annuli centred on the nodes of a radial grid, straight
lines through them, and the exact flight integrals S(s) = int_0^s T_perp along each line,
with walls that absorb every photon reaching them. An optional radial scale b(r) of the
absorption, k(r, nu) = b(r) k(nu) (a bleached vapour), enters the same flight integrals
through the b-weighted lengths of the lines.

The two hyperfine components of a line (the lines F' -> F of one ground F; 6.8 GHz apart on
Rb87 D2, about 11 Doppler widths) trap as separate lines: component_spectra gives each its
k_F(nu), absorbed only by atoms in F (bleached by the scale b_F(r) = a_F / p_th,F, the net
uptake of susceptibility.TrappingBalance relative to thermal), and component_holstein_solve
couples them through the decay branching of the excited levels.
"""

import dataclasses
import functools
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from alkalichi import native
from alkalichi.basis import Basis
from alkalichi.doppler import convolution_grid, doppler_mesh
from alkalichi.liouvillian import (
    SuperOperators,
    component_readouts,
    ground_projectors,
    hermitian_maps,
)
from alkalichi.susceptibility import (
    Rates,
    chi_prefactor,
    coherence_slope,
    core_detuning,
    linear_susceptibility,
)

if TYPE_CHECKING:
    from scipy.interpolate import CubicSpline

CORE_SPAN = (
    -5.0e9,
    12.0e9,
)  # Hz from F = 2 -> F' = 3; >= 4.6 GHz (12 Doppler widths at 150 C) beyond the outer Rb87 D2 lines at -0.42 and +6.57 GHz
POINTS_PER_LINEWIDTH = 4  # core grid nodes per homogeneous FWHM 2 gamma_perp, as in docs/explanation/doppler.md
WING_EDGE = 1.0e12  # Hz; last wing detuning: Lorentzian emission beyond it is 2 gamma / (pi WING_EDGE) ~ 5e-6 of the line at 150 C, and k < 1e-3 /m there
WING_POINTS = 300  # log-spaced wing detunings per side; ratio 1.018 between neighbours on the left wing
WING_NODES = 41  # Doppler nodes of the wing chi(0); their weights sum to 1 - 2.3e-12 (alkalichi.doppler.doppler_mesh)
SPECTRUM_BATCH = 512  # class detunings per vectorised batch of steady-state solves
BICKLEY_NODES = 64  # Gauss-Legendre nodes in theta on [0, pi/2] for Ki_n(x)
DEPTH_RANGE = (
    1e-9,
    1e3,
)  # optical depths x of the flight table F(x) = pi / 4 - Ki_3(x); F = x below, pi / 4 above (Ki_3(1e3) < e^-1000)
DEPTH_POINTS = 2000  # log-spaced x of the flight table
CHORD_FLOOR = 1e-12  # m; shortest flight of the S(s) table, where S(s) / s = 1 - pi <k> s / 4 differs from 1 by < 1e-6 for <k> < 1e6 /m
CHORD_POINTS = (
    4000  # log-spaced s of the S(s) table, from CHORD_FLOOR to the cell diameter
)
CHORD_CHUNK = 200  # s points per flight_integral call while tabulating S (memory: CHORD_CHUNK x spectrum size)
CHORD_NODES = 4  # Gauss-Legendre lines per annulus, in u with y = b_out - (b_out - b_in) u^2, which removes the sqrt(b_out - y) of the chord length
CHORD_REACH_RTOL = 1e-12  # relative; a chord table built to 2 R max(b) serves that scale despite the rounding of exp(log(longest))
UNIT_SCALE = 1.0  # dimensionless; absorption scale b of the unbleached vapour (k itself), the default of cylinder_operator
READOUT_ATOL = 1e-12  # units of <J||er||J'>; component readout rows vs the line's readout (rounding of the same products, entries <= 1)


class Spectrum(NamedTuple):
    """Absorption spectrum of a vapour on a frequency grid.

    Attributes:
        detuning: Lab detuning from the reference transition, Hz, increasing, (m,).
        absorption: Intensity absorption coefficient k = (2 pi / lambda) Im chi(0), 1/m, (m,).
        weight: Trapezoid quadrature weights of the detuning grid, Hz, (m,).
    """

    detuning: np.ndarray
    absorption: np.ndarray
    weight: np.ndarray


class CylinderOperator(NamedTuple):
    """Collision probabilities of photons between the annuli of an infinite cylinder.

    Attributes:
        transfer: P[a, b], probability that a photon emitted uniformly in annulus a is
            absorbed in annulus b, (n, n).
        escape: Probability that a photon emitted in annulus a reaches the wall, (n,);
            transfer.sum(1) + escape = 1 to rounding.
        area: Annulus areas of the line quadrature, m^2, (n,).
    """

    transfer: np.ndarray
    escape: np.ndarray
    area: np.ndarray


def absorption_spectrum(
    basis: Basis, sup: SuperOperators, line: str, rates: Rates
) -> Spectrum:
    """Linear absorption coefficient k(nu) of the vapour, core grid plus Lorentzian wings.

    On the uniform core grid CORE_SPAN, k is the Doppler convolution of the exact class
    slopes (alkalichi.doppler.convolution_grid). The wings, log-spaced out to WING_EDGE, use
    linear_susceptibility on a WING_NODES mesh. Both are chi(0) of the package, with its
    hyperfine structure, self-broadening and both ground levels.

    Args:
        basis: Level basis of the isotope.
        sup: Superoperators of the basis.
        line: "D1" or "D2".
        rates: Collision and Doppler rates.

    Returns:
        The Spectrum, detunings from the default reference of core_detuning.
    """
    gamma_perp = (basis.decay_rate[line] + float(rates.self_broadening)) / 2 + float(
        rates.transit
    )
    step = 2 * gamma_perp / (2 * math.pi) / POINTS_PER_LINEWIDTH
    laser, classes, weights = convolution_grid(
        CORE_SPAN, step, float(rates.doppler_width) / (2 * math.pi)
    )
    slopes = jax.lax.map(
        functools.partial(coherence_slope, sup, line, rates=rates),
        jnp.asarray(core_detuning(basis, classes)),
        batch_size=SPECTRUM_BATCH,
    )
    prefactor = chi_prefactor(float(rates.density), basis.reduced_dipole[line])
    core = prefactor * np.convolve(np.asarray(slopes), weights, mode="valid").imag
    left = -np.geomspace(WING_EDGE, -CORE_SPAN[0], WING_POINTS + 1)[:-1]
    right = np.geomspace(CORE_SPAN[1], WING_EDGE, WING_POINTS + 1)[1:]
    mesh = tuple(jnp.asarray(a) for a in doppler_mesh(WING_NODES))
    wings = jax.lax.map(
        functools.partial(
            _wing_chi, basis=basis, sup=sup, line=line, rates=rates, mesh=mesh
        ),
        jnp.asarray(core_detuning(basis, np.concatenate([left, right]))),
    )
    detuning = np.concatenate([left, laser, right])
    chi_imag = np.concatenate(
        [np.asarray(wings[: left.size]).imag, core, np.asarray(wings[left.size :]).imag]
    )
    return Spectrum(
        detuning,
        2 * math.pi / basis.wavelength[line] * chi_imag,
        _trapezoid_weights(detuning),
    )


def _wing_chi(delta, *, basis, sup, line, rates, mesh):
    """chi(0) at core detuning delta, for jax.lax.map."""
    return linear_susceptibility(
        basis=basis, sup=sup, line=line, delta=delta, rates=rates, mesh=mesh
    )


def _trapezoid_weights(x: np.ndarray) -> np.ndarray:
    """Trapezoid weights of the increasing nodes x: sum(w f) is the trapezoid integral."""
    half = np.diff(x) / 2
    return np.concatenate([half, [0.0]]) + np.concatenate([[0.0], half])


def component_spectra(
    basis: Basis, sup: SuperOperators, line: str, rates: Rates
) -> tuple[Spectrum, ...]:
    """Absorption spectrum k_F(nu) of each hyperfine component of a line, ascending ground F.

    Component F is the lines F' -> F, absorbed only by atoms in F. Each is absorption_spectrum
    with the readout of liouvillian.component_readouts, the linear polarisation of the atoms
    in F, so the components sum to absorption_spectrum on the same grid; their wings overlap,
    which a cut in frequency would not keep.

    Args:
        basis: Level basis of the isotope.
        sup: Superoperators of the basis on all real coordinates (a hyperfine basis, or
            build_full_superoperators), with the line along the quantisation axis.
        line: "D1" or "D2".
        rates: Collision and Doppler rates.

    Returns:
        One Spectrum per ground F, ascending F, on the grid of absorption_spectrum.

    Raises:
        ValueError: If the component readouts do not sum to sup.readout[line] (restricted
            coordinates, or a line not along the quantisation axis).
    """
    rows = component_readouts(basis, line, hermitian_maps(basis.energy.size)[0])
    readout = np.asarray(sup.readout[line])
    if readout.shape != rows.shape[1:] or not np.allclose(
        rows.sum(axis=0), readout, rtol=0, atol=READOUT_ATOL
    ):
        raise ValueError(
            f"the component readouts of {line} do not sum to its readout: need the "
            "superoperators on all real coordinates, with the line along the quantisation axis"
        )
    else:
        return tuple(
            absorption_spectrum(
                basis,
                dataclasses.replace(sup, readout={**sup.readout, line: row}),
                line,
                rates,
            )
            for row in rows
        )


def voigt_emission(spectrum: Spectrum) -> np.ndarray:
    """CFR emission weights phi_j dnu_j proportional to k: the full Voigt profile.

    Kirchhoff's relation phi(nu) = k(nu) / int k holds with statistical excited
    populations. It also redistributes the natural Lorentzian wings, which are coherent
    scattering in the atom frame; see docs/explanation/radiation-trapping.md.

    Args:
        spectrum: Absorption spectrum.

    Returns:
        Emission weights, (m,), summing to 1.
    """
    weights = spectrum.absorption * spectrum.weight
    return weights / weights.sum()


def doppler_emission(
    spectrum: Spectrum,
    basis: Basis,
    line: str,
    rates: Rates,
    component: int | None = None,
) -> np.ndarray:
    """CFR emission weights of the Doppler core only: each hyperfine line a Gaussian of width k u.

    The lines have the strengths rho_g pi_ge^2 of default_velocity_points and no
    homogeneous width (Holstein's Doppler limit; Huennekens & Colbert, JQSRT 41, 439
    (1989), https://www.lehigh.edu/~jph7/website/Publications/OnRadiativeTransport.pdf,
    advise ignoring natural broadening in the trapping integrals).

    Args:
        spectrum: Absorption spectrum; only its grid is used.
        basis: Level basis of the isotope.
        line: "D1" or "D2".
        rates: Collision and Doppler rates.
        component: Index of a ground F in ascending F, to keep only its lines F' -> F (the
            emission of that component, component_spectra), or None for every line.

    Returns:
        Emission weights, (m,), summing to 1.
    """
    energy = np.asarray(basis.energy)
    ground = np.asarray(basis.ground)
    excited = np.asarray(basis.excited[line])
    resonance = energy[excited][None, :] - energy[ground][:, None]  # rad/s
    centres = (resonance - core_detuning(basis, 0.0)) / (2 * math.pi)  # Hz, lab
    populations = np.asarray(basis.rho_thermal)
    kept = (
        populations
        if component is None
        else ground_projectors(basis)[component].diagonal() * populations
    )
    strengths = (
        kept[ground][:, None]
        * np.asarray(basis.pi_dipole[line])[np.ix_(ground, excited)] ** 2
    )
    width = float(rates.doppler_width) / (2 * math.pi)
    offsets = (spectrum.detuning[:, None] - centres.ravel()[None, :]) / width
    weights = np.exp(-(offsets**2)) @ strengths.ravel() * spectrum.weight
    return weights / weights.sum()


def transmission(distance, absorption, emission) -> np.ndarray:
    """Probability T(rho) that an emitted photon flies farther than rho.

    Args:
        distance: Distances rho, m, any shape.
        absorption: Absorption coefficients k_j, 1/m, (m,).
        emission: Emission weights phi_j dnu_j, (m,), summing to 1.

    Returns:
        T(rho), shape of distance.
    """
    return np.exp(-np.multiply.outer(distance, absorption)) @ emission


def bickley(order: int, x) -> np.ndarray:
    """Bickley-Naylor function Ki_n(x) = int_0^{pi/2} cos^(n-1) theta exp(-x / cos theta) d theta.

    Gauss-Legendre in theta with BICKLEY_NODES nodes. Ki_1(0) = pi / 2, Ki_2(0) = 1,
    Ki_3(0) = pi / 4, and dKi_n / dx = -Ki_(n-1).

    Args:
        order: n >= 1.
        x: Arguments x >= 0, any shape.

    Returns:
        Ki_n(x), shape of x.
    """
    cosine, weight = _theta_rule()
    decay = np.exp(-np.multiply.outer(x, 1 / cosine))
    return decay @ (weight * cosine ** (order - 1))


def _theta_rule() -> tuple[np.ndarray, np.ndarray]:
    """cos(theta) at the Gauss-Legendre nodes on [0, pi/2], and the weights."""
    nodes, weights = np.polynomial.legendre.leggauss(BICKLEY_NODES)
    return np.cos(math.pi / 4 * (nodes + 1)), math.pi / 4 * weights


def transverse_transmission(distance, absorption, emission) -> np.ndarray:
    """Probability T_perp(s) that a photon lands beyond transverse distance s (z-integrated).

    Args:
        distance: Transverse distances s, m, (p,).
        absorption: Absorption coefficients k_j, 1/m, (m,).
        emission: Emission weights phi_j dnu_j, (m,), summing to 1.

    Returns:
        T_perp(s) = sum_j phi_j dnu_j Ki_2(k_j s), (p,).
    """
    return np.array([bickley(2, absorption * s) @ emission for s in distance])


def flight_integral(distance, absorption, emission) -> np.ndarray:
    """S(s) = int_0^s T_perp(t) dt = sum_j phi_j dnu_j (pi / 4 - Ki_3(k_j s)) / k_j, m.

    Args:
        distance: Transverse distances s >= 0, m, (p,).
        absorption: Absorption coefficients k_j > 0, 1/m, (m,).
        emission: Emission weights phi_j dnu_j, (m,), summing to 1.

    Returns:
        S(s), (p,).
    """
    table = _depth_table()
    depth = np.multiply.outer(distance, absorption)
    return _log_table(table, depth) @ (emission / absorption)


def _depth_table() -> "CubicSpline":
    """Cubic spline of ln F against ln x, F(x) = pi / 4 - Ki_3(x), on DEPTH_RANGE."""
    # imported here, not at the top: keeps scipy.interpolate off the package import
    from scipy.interpolate import CubicSpline

    depth = np.geomspace(*DEPTH_RANGE, DEPTH_POINTS)
    cosine, weight = _theta_rule()
    flight = -np.expm1(-np.multiply.outer(depth, 1 / cosine)) @ (weight * cosine**2)
    return CubicSpline(np.log(depth), np.log(flight))


def _log_table(table: "CubicSpline", x) -> np.ndarray:
    """f(x) from a ln f(ln x) spline: f proportional to x below its range, constant above, 0 at x <= 0.

    The spline runs on the positive x only: half the reaches of a line are 0 (_line_probabilities).
    """
    x = np.asarray(x, dtype=float)
    positive = x > 0
    log_x = np.log(x[positive])
    low, high = table.x[0], table.x[-1]
    value = np.zeros_like(x)
    value[positive] = np.exp(
        table(np.clip(log_x, low, high)) + np.minimum(log_x - low, 0.0)
    )
    return value


def cylinder_operator(
    radius: np.ndarray,
    cell_radius: float,
    absorption,
    emission,
    scale=None,
    table: "CubicSpline | None" = None,
) -> CylinderOperator:
    """Collision probabilities between the annuli centred on the radial nodes, absorbing wall.

    The annulus of node i spans the midpoints to its neighbours (0 for the first, the wall
    for the last). Lines of impact parameter y in [0, R] cross the annuli in segments; along
    a line, a photon born uniformly on segment [a0, a1] is absorbed on a later segment
    [b0, b1] with probability
    (S(b0 - a0) - S(b0 - a1) - S(b1 - a0) + S(b1 - a1)) / (a1 - a0), on its own segment
    with 1 - S(a1 - a0) / (a1 - a0), and escapes past the last boundary otherwise. Rotation
    symmetry makes the line integral over y with a fixed direction the full 2D average.

    With a scale b_i per annulus (absorption b_i k_j there), the optical depth along a line
    is k_j times the b-weighted length, so the segment ends above become b-weighted
    positions; a photon is still born uniformly in geometric length, which divides the
    probabilities of an emitter segment by its b. Per line the probabilities sum to 1
    exactly, and the line quadrature also defines the areas, so photons are conserved to
    rounding and area[a] b_a P[a, b] = area[b] b_b P[b, a].

    Args:
        radius: Node radii, m, increasing in (0, cell_radius), (n,); e.g. RadialGrid.r.
        cell_radius: Wall radius R, m.
        absorption: Absorption coefficients k_j > 0, 1/m, (m,).
        emission: Emission weights phi_j dnu_j, (m,), summing to 1.
        scale: Absorption scale b_i > 0 of each annulus, (n,), or None for UNIT_SCALE
            everywhere (absorption k itself).
        table: S(s) of the same absorption and emission from chord_table, reused across
            scales; None tabulates it up to 2 cell_radius max(b) (most of the cost: 0.30 s
            on the 4717-frequency D2 grid, s3-chord-time.log; the rest is 0.5 ms at 64 annuli
            with the library, 39 ms without, benchmarks/profiles/2026-12-22-cylinder-operator.md).

    Returns:
        The CylinderOperator.

    Raises:
        ValueError: If the nodes are not increasing inside (0, cell_radius), the scale is
            not finite and positive on every node, a table stops short of
            2 cell_radius max(b), or, with the library, its knots are not uniform in ln s.
    """
    radius = np.asarray(radius, dtype=float)
    if not (radius[0] > 0 and radius[-1] < cell_radius and np.all(np.diff(radius) > 0)):
        raise ValueError(
            f"need increasing node radii inside (0, {cell_radius}); got {radius[0]} ... {radius[-1]}"
        )
    else:
        bounds = np.concatenate([[0.0], (radius[1:] + radius[:-1]) / 2, [cell_radius]])
    scale = _absorption_scale(scale, radius.size)
    longest = 2 * cell_radius * np.max(scale, initial=UNIT_SCALE)
    if table is None:
        table = chord_table(longest, absorption, emission)
    elif longest > np.exp(table.x[-1]) * (1 + CHORD_REACH_RTOL):
        raise ValueError(
            f"the chord table reaches {np.exp(table.x[-1]):.6g} m, the operator needs {longest:.6g} m"
        )
    n = radius.size
    nodes, weights = np.polynomial.legendre.leggauss(CHORD_NODES)
    fluxes = native.cylinder_flux if native.available() else _cylinder_flux
    flux, length = fluxes(table, bounds, scale, (nodes + 1) / 2, weights / 2)
    return CylinderOperator(flux[:, :n] / length[:, None], flux[:, n] / length, length)


def _cylinder_flux(
    table: "CubicSpline",
    bounds: np.ndarray,
    scale: np.ndarray,
    nodes: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Line quadrature of cylinder_operator in NumPy: without the library, and the tests' reference of native.cylinder_flux.

    Args:
        table: S(s) spline from chord_table.
        bounds: Annulus boundaries from the axis to the wall, m, (n + 1,).
        scale: Absorption scale of each annulus, (n,).
        nodes: Gauss-Legendre nodes u of the lines of an annulus on [0, 1], (l,).
        weights: Their weights, (l,).

    Returns:
        Length-weighted probabilities, m^2, (n, n + 1), last column the escape; and the summed
        chord length of each annulus, m^2, (n,).
    """
    n = scale.size
    flux = np.zeros((n, n + 1))  # emitter annulus x (absorber annulus, then the wall)
    length = np.zeros(n)
    for inner in range(n):
        width = bounds[inner + 1] - bounds[inner]
        for node, weight in zip(nodes, weights, strict=True):
            y = bounds[inner + 1] - width * node**2
            dy = 4 * width * node * weight  # |dy/du| du, doubled for the lines at -y
            line_flux, line_length = _line_probabilities(
                table, bounds[inner:], y, scale[inner:]
            )
            flux[inner:, inner:n] += dy * line_flux[:, :-1]
            flux[inner:, n] += dy * line_flux[:, -1]
            length[inner:] += dy * line_length
    return flux, length


def _absorption_scale(scale, count: int) -> np.ndarray:
    """Absorption scale per annulus: UNIT_SCALE for None, else the checked array.

    Args:
        scale: Scale b_i per annulus, (count,), or None.
        count: Number of annuli.

    Returns:
        The scale, float, (count,).

    Raises:
        ValueError: If the scale has another shape or is not finite and positive.
    """
    if scale is None:
        return np.full(count, UNIT_SCALE)
    else:
        scale = np.asarray(scale, dtype=float)
    if scale.shape != (count,) or not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError(
            f"need a finite positive absorption scale of shape ({count},); got shape "
            f"{scale.shape}, range {np.min(scale, initial=np.inf)} ... {np.max(scale, initial=-np.inf)}"
        )
    else:
        return scale


def chord_table(longest: float, absorption, emission) -> "CubicSpline":
    """Cubic spline of ln S against ln s, s from CHORD_FLOOR to longest, from flight_integral.

    cylinder_operator takes it for any scale with 2 R max(b) <= longest: on the 64-annulus
    D2 operators, one table to 2 R W / p_th,F (W the Doppler weights' sum) against one per scale moves no probability by
    more than CHORD_TABLE_ATOL (tests/test_trapping.py).

    Args:
        longest: Longest flight s, m.
        absorption: Absorption coefficients k_j > 0, 1/m, (m,).
        emission: Emission weights phi_j dnu_j, (m,), summing to 1.

    Returns:
        The spline.
    """
    # imported here, not at the top: keeps scipy.interpolate off the package import
    from scipy.interpolate import CubicSpline

    distance = np.geomspace(CHORD_FLOOR, longest, CHORD_POINTS)
    flight = np.concatenate(
        [
            flight_integral(chunk, absorption, emission)
            for chunk in np.array_split(distance, CHORD_POINTS // CHORD_CHUNK)
        ]
    )
    return CubicSpline(np.log(distance), np.log(flight))


def _line_probabilities(
    table: "CubicSpline", bounds: np.ndarray, y: float, scale: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Flux between the annuli crossed by the line of impact parameter y, and their lengths.

    Args:
        table: S(s) spline from chord_table.
        bounds: Annulus boundaries from the innermost annulus the line crosses to the wall,
            (count + 1,), with bounds[0] <= y < bounds[1].
        y: Impact parameter, m.
        scale: Absorption scale of the same annuli, (count,).

    Returns:
        Length-weighted probabilities (count, count + 1): [a, b] for absorption in annulus b, last
        column for escape; and the chord length in each annulus, (count,).
    """
    half = np.sqrt(bounds[1:] ** 2 - y**2)
    depth = _scaled_half_chords(half, scale)
    points = np.concatenate([-half[::-1], half])
    optical = np.concatenate([-depth[::-1], depth])  # b-weighted positions, m
    count = half.size
    annulus = np.abs(
        np.arange(2 * count - 1) - (count - 1)
    )  # segment -> annulus, relative
    reach = np.maximum(optical[None, :] - optical[:, None], 0.0)
    flight = _log_table(table, reach)
    second = flight[:-1, :-1] - flight[1:, :-1] - flight[:-1, 1:] + flight[1:, 1:]
    segment = np.diff(points)
    # a photon is born uniformly in length: the b-weighted flights are divided by its b
    emitter = scale[annulus]
    pair = second / emitter[:, None] + np.diag(segment)
    escape = (flight[:-1, -1] - flight[1:, -1]) / emitter
    onehot = np.equal.outer(annulus, np.arange(count)).astype(float)
    flux = np.concatenate(
        [onehot.T @ pair @ onehot, (onehot.T @ escape)[:, None]], axis=1
    )
    return flux, onehot.T @ segment


def _scaled_half_chords(half: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """b-weighted lengths from the chord middle to each outer crossing, m.

    int_0^{h_k} b = b_k h_k - sum_{j < k} (b_(j+1) - b_j) h_j (summation by parts of
    sum_j b_j (h_j - h_(j-1))), which returns h itself, bit for bit, when b is uniform 1.

    Args:
        half: Half chords h_k to the outer bound of each crossed annulus, m, (count,).
        scale: Absorption scale b_k of the same annuli, (count,).

    Returns:
        Weighted half chords, (count,).
    """
    steps = np.cumsum(np.diff(scale) * half[:-1])
    return scale * half - np.concatenate([[0.0], steps])


def holstein_solve(operator: CylinderOperator, source: np.ndarray) -> np.ndarray:
    """Steady excited fraction n = s + M n of the Holstein equation on the annuli.

    M[b, a] = area[a] P[a, b] / area[b] turns the excited fraction of annulus a into
    excitations per atom of annulus b: emission rate Gamma n_a, absorbed share P[a, b].

    Args:
        operator: Collision probabilities of the cylinder.
        source: Excited fraction s that the direct excitation would give per annulus, (n,).

    Returns:
        Excited fraction n, (n,).
    """
    reabsorption = _reabsorption_matrix(operator)
    return np.linalg.solve(np.eye(source.size) - reabsorption, source)


def mixed_holstein_solve(
    operators: tuple[CylinderOperator, CylinderOperator],
    sources: tuple[np.ndarray, np.ndarray],
    decay_rates: tuple[float, float],
    mixing_rates: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Steady excited fractions of two levels whose excitation collisions move between them.

    Per annulus, level l and the other level l' (fine-structure mixing of 5P3/2 and 5P1/2,
    Rae & Krause, Can. J. Phys. 43, 1574 (1965), eqs. 1-2 p. 1575, with each line's
    reabsorption added):
    (Gamma_l + k_l) n_l = Gamma_l (s_l + M_l n_l) + k_l' n_l'.
    With both mixing rates zero it is holstein_solve on each level. Collisions move the
    excitation without loss, so the photons escaping on both lines equal the two sources.
    On one annulus M_l = 1 - g_l and this is the effective-rate model of Huennekens &
    Gallagher, Phys. Rev. A 27, 1851 (1983), eq. 5 p. 1853,
    https://doi.org/10.1103/PhysRevA.27.1851, with Gamma_l,eff = g_l Gamma_l.

    Args:
        operators: Collision probabilities of each level's line, on the same annuli.
        sources: Excited fraction s_l that the direct excitation would give, (n,) each.
        decay_rates: Radiative decay rates Gamma_l, s^-1.
        mixing_rates: Collisional rates k_l out of each level into the other, s^-1;
            e.g. rates.fine_structure_rates for (5P3/2, 5P1/2).

    Returns:
        Excited fractions (n_0, n_1), (n,) each.

    Raises:
        ValueError: If the two operators are not on the same annuli.
    """
    first, second = operators
    if not np.array_equal(first.area, second.area):
        raise ValueError("need the two operators on the same annuli")
    else:
        size = first.area.size
    identity = np.eye(size)
    blocks = [
        decay * (identity - _reabsorption_matrix(operator)) + mixing * identity
        for operator, decay, mixing in zip(
            operators, decay_rates, mixing_rates, strict=True
        )
    ]
    system = np.block(
        [
            [blocks[0], -mixing_rates[1] * identity],
            [-mixing_rates[0] * identity, blocks[1]],
        ]
    )
    rhs = np.concatenate([decay_rates[0] * sources[0], decay_rates[1] * sources[1]])
    excited = np.linalg.solve(system, rhs)
    return excited[:size], excited[size:]


def component_holstein_solve(
    operators: Sequence[CylinderOperator],
    sources: np.ndarray,
    transfer: np.ndarray,
    survival: np.ndarray | None = None,
) -> np.ndarray:
    """Steady excitation of the hyperfine components of a line, coupled by the decay branching.

    Component G (component_spectra) is absorbed only by atoms in ground G, and the atom it
    excites decays into ground F with the probability C[G, F] (liouvillian.component_transfer),
    re-emitting the photon on component F. With e_F the excited fraction that decays into F
    (Gamma e_F photons of component F per atom) and M_G the reabsorption matrix of component G
    (holstein_solve), per annulus
    e_F = sum_G C[G, F] (s_G + M_G e_G).
    With C the identity it is holstein_solve on each component. The rows of C sum to 1, so the
    photons escaping on all components equal the sources. The map e -> C^T M e has the
    area-weighted l1 norm max over components and annuli of 1 - escape < 1, so the system is
    non-singular and its Neumann series (the scattering orders) converges; it is solved
    directly. On one annulus M_G = 1 - g_G: the effective-rate model, each component decaying
    at g_G Gamma.

    With a survival w per annulus (the probability that an excited atom emits instead of
    losing its excitation), e_F = w sum_G C[G, F] (s_G + M_G e_G): with the rows of C summing to 1,
    (1 / w - 1) Gamma e_F is lost per atom and the sources equal the escape plus this loss.

    Args:
        operators: Collision probabilities of each component on the same annuli, ascending F.
        sources: Excited fraction s_G that the direct excitation gives through the lines of each
            component, (n_F, n).
        transfer: C[G, F], (n_F, n_F), rows summing to 1.
        survival: w on the annuli, (n,); None: no loss (w = 1).

    Returns:
        e_F, (n_F, n); Gamma reabsorbed(operators[G], e[G]) is the net absorption rate of
        component G per atom, s^-1.

    Raises:
        ValueError: If the operators are not on the same annuli, or the sources, the transfer or the
            survival do not match their number and size.
    """
    count, size = len(operators), operators[0].area.size
    if (
        not all(
            np.array_equal(operator.area, operators[0].area) for operator in operators
        )
        or (np.shape(sources), np.shape(transfer)) != ((count, size), (count, count))
        or (survival is not None and np.shape(survival) != (size,))
    ):
        raise ValueError(
            f"need {count} operators on the same annuli, sources ({count}, {size}), "
            f"transfer ({count}, {count}) and survival ({size},) or None; got sources "
            f"{np.shape(sources)}, transfer {np.shape(transfer)}, survival "
            f"{None if survival is None else np.shape(survival)}"
        )
    else:
        reabsorption = [_reabsorption_matrix(operator) for operator in operators]
    coupling = np.block(
        [
            [
                transfer[absorbed, emitted] * reabsorption[absorbed]
                for absorbed in range(count)
            ]
            for emitted in range(count)
        ]
    )
    created = (transfer.T @ sources).ravel()
    if survival is not None:
        weights = np.tile(survival, count)
        coupling, created = weights[:, None] * coupling, weights * created
    excited = np.linalg.solve(np.eye(count * size) - coupling, created)
    return excited.reshape(count, size)


def mixed_component_solve(
    operators: tuple[Sequence[CylinderOperator], Sequence[CylinderOperator]],
    sources: tuple[np.ndarray, np.ndarray],
    transfers: tuple[np.ndarray, np.ndarray],
    shares: tuple[np.ndarray, np.ndarray],
    decay_rates: tuple[float, float],
    mixing_rates: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Steady excitation of the hyperfine components of two lines whose upper levels mix.

    component_holstein_solve on each line, coupled by the collisions of mixed_holstein_solve.
    With n_l,G the excited fraction of level l excited from ground G and
    e_l,F = sum_G C_l[G, F] n_l,G (the fraction decaying into F, Gamma_l e_l,F photons of
    component F per atom), per annulus
    (Gamma_l + k_l) n_l,G = Gamma_l (s_l,G + M_l,G e_l,G) + k_l' beta_l,G sum_G' n_l',G'.
    A collision leaves the excitation it moves statistically spread over the level's
    sublevels, which decays as one excited from ground G with the share beta_l,G: the
    thermal ground shares (2 F + 1) / sum (2 F + 1) for a broadband excitation. With both
    mixing rates zero it is component_holstein_solve on each line; with one component per
    line (C = [[1]], beta = [1]) it is mixed_holstein_solve. Collisions move the excitation
    without loss and the rows of C sum to 1, so the photons escaping on all components of
    both lines equal the sources, sum_l Gamma_l area . sum_G s_l,G.

    Args:
        operators: Collision probabilities of each component of each line, ascending F, all
            on the same annuli.
        sources: Excited fraction s_l,G that the direct excitation gives through the
            component G of line l, (n_F,l, n) each.
        transfers: C_l[G, F] of each line (liouvillian.component_transfer), (n_F,l, n_F,l),
            rows summing to 1.
        shares: beta_l,G of each line, (n_F,l,), summing to 1.
        decay_rates: Radiative decay rates Gamma_l, s^-1.
        mixing_rates: Collisional rates k_l out of each level into the other, s^-1;
            e.g. rates.fine_structure_rates for (5P3/2, 5P1/2).

    Returns:
        (e_0, e_1), e_l,F of each line, (n_F,l, n) each; Gamma_l reabsorbed(operators[l][G],
        e_l[G]) is the net absorption rate of component G of line l per atom, s^-1.

    Raises:
        ValueError: If the operators are not all on the same annuli, or the sources, the
            transfers or the shares do not match the number of components and annuli.
    """
    area = operators[0][0].area
    size = area.size
    counts = [len(line) for line in operators]
    if not all(
        np.array_equal(operator.area, area) for line in operators for operator in line
    ) or [
        (np.shape(source), np.shape(transfer), np.shape(share))
        for source, transfer, share in zip(sources, transfers, shares, strict=True)
    ] != [((count, size), (count, count), (count,)) for count in counts]:
        raise ValueError(
            f"need {counts} operators per line on the same annuli, sources (n_F, {size}), "
            "transfers (n_F, n_F) and shares (n_F,) per line; got sources "
            f"{[np.shape(s) for s in sources]}, transfers {[np.shape(t) for t in transfers]}, "
            f"shares {[np.shape(b) for b in shares]}"
        )
    else:
        identity = np.eye(size)
    diagonal = [
        (decay + mixing) * np.eye(count * size)
        - decay
        * np.block(
            [
                [
                    transfer[origin, absorbed] * _reabsorption_matrix(line[absorbed])
                    for origin in range(count)
                ]
                for absorbed in range(count)
            ]
        )
        for line, transfer, decay, mixing, count in zip(
            operators, transfers, decay_rates, mixing_rates, counts, strict=True
        )
    ]
    # into level l from the other: - k_l' beta_l,G sum_G' n_l',G' in row block G of line l
    arriving = [
        -mixing_rates[1 - level]
        * np.kron(np.outer(shares[level], np.ones(counts[1 - level])), identity)
        for level in range(2)
    ]
    system = np.block([[diagonal[0], arriving[0]], [arriving[1], diagonal[1]]])
    rhs = np.concatenate(
        [
            decay * np.ravel(source)
            for decay, source in zip(decay_rates, sources, strict=True)
        ]
    )
    excited = np.linalg.solve(system, rhs)
    origins = (
        excited[: counts[0] * size].reshape(counts[0], size),
        excited[counts[0] * size :].reshape(counts[1], size),
    )
    return transfers[0].T @ origins[0], transfers[1].T @ origins[1]


def trapped_rates(
    operators: Sequence[CylinderOperator],
    excitation: np.ndarray,
    bleach: np.ndarray,
    thermal: np.ndarray,
    decay_rate: float,
) -> np.ndarray:
    """Gross trapping rates R_F = Gamma (M_F e_F) / (p_th,F b_F) of each component, per annulus.

    Gamma M_F e_F is the net absorption rate of component F per atom (component_holstein_solve);
    the atoms in F take it up at R_F a_F with a_F = p_th,F b_F (the net uptake,
    susceptibility.TrappingBalance, and b_F the absorption scale of the bleached operator), so
    R_F is the rate that rates.trapping takes.

    Args:
        operators: Collision probabilities of each component on the same annuli, ascending F,
            built with the absorption scale bleach[F].
        excitation: e_F from component_holstein_solve, (n_F, n).
        bleach: Absorption scale b_F > 0 of each annulus, (n_F, n).
        thermal: Thermal population p_th,F of each ground F, (n_F,).
        decay_rate: Gamma of the line, s^-1.

    Returns:
        R_F, s^-1, (n_F, n).

    Raises:
        ValueError: If the excitation, bleach and thermal shapes do not match the operators.
    """
    count, size = len(operators), operators[0].area.size
    if (np.shape(excitation), np.shape(bleach), np.shape(thermal)) != (
        (count, size),
        (count, size),
        (count,),
    ):
        raise ValueError(
            f"need excitation and bleach ({count}, {size}) and thermal ({count},); got "
            f"{np.shape(excitation)}, {np.shape(bleach)}, {np.shape(thermal)}"
        )
    else:
        net = np.array(
            [reabsorbed(op, e) for op, e in zip(operators, excitation, strict=True)]
        )
    return decay_rate * net / (np.asarray(thermal)[:, None] * bleach)


def rescattering_gain(
    operators: Sequence[CylinderOperator],
    transfer: np.ndarray,
    pumped: np.ndarray,
    emitting: np.ndarray,
    absorbed: np.ndarray,
) -> np.ndarray:
    """Share of each absorption rate that comes from the trapping uptake of every component and annulus, through one re-emission.

    The atoms that take up R_G a_G on annulus a emit C[G, F] of it on component F, of which
    M_F[b, a] is absorbed on annulus b: G[(F, b), (G, a)] = M_F[b, a] w_F[a] C[G, F] (R_G a_G)[a]
    / A_F[b], the derivative of ln A_F[b] in ln (R_G a_G)[a].

    Args:
        operators: Collision probabilities of each component on the same annuli, ascending F.
        transfer: C[G, F], (n_F, n_F) (component_holstein_solve).
        pumped: Trapping uptake R_G a_G per atom, s^-1, (n_F, n).
        emitting: Share w_F of that uptake which is emitted again, (n_F, n).
        absorbed: Absorption rate A_F = Gamma M_F e_F per atom, s^-1, (n_F, n).

    Returns:
        G, (n_F n, n_F n), flattened as the rates: F first, then the annulus.
    """
    count = len(operators)
    return np.block(
        [
            [
                _reabsorption_matrix(operators[f])
                * (emitting[f] * transfer[g, f] * pumped[g])
                / absorbed[f][:, None]
                for g in range(count)
            ]
            for f in range(count)
        ]
    )


def reabsorbed(operator: CylinderOperator, excitation: np.ndarray) -> np.ndarray:
    """M n: excitations per atom by photons from the excited fraction n, in units of Gamma.

    Gamma reabsorbed(op, n) with the solution n of holstein_solve is the trapping pumping
    rate R_trap per atom, s^-1; with the source s alone, its first-reabsorption part.

    Args:
        operator: Collision probabilities of the cylinder.
        excitation: Excited fraction per annulus, (n,).

    Returns:
        Reabsorbed excitation per annulus, (n,).
    """
    return _reabsorption_matrix(operator) @ excitation


def _reabsorption_matrix(operator: CylinderOperator) -> np.ndarray:
    """M[b, a] = area[a] P[a, b] / area[b]."""
    return (operator.area[:, None] * operator.transfer).T / operator.area[:, None]


def escape_factor(operator: CylinderOperator) -> float:
    """Holstein escape factor g = 1 - lambda_max(P): decay rate of the fundamental mode / Gamma.

    Args:
        operator: Collision probabilities of the cylinder.

    Returns:
        g.
    """
    return 1.0 - float(np.max(np.linalg.eigvals(operator.transfer).real))


def scattering_count(operator: CylinderOperator) -> np.ndarray:
    """Mean number of reabsorptions before escape of a photon emitted in each annulus.

    Args:
        operator: Collision probabilities of the cylinder.

    Returns:
        N = (1 - P)^-1 P 1, (n,).
    """
    transfer = operator.transfer
    return np.linalg.solve(np.eye(transfer.shape[0]) - transfer, transfer.sum(axis=1))
