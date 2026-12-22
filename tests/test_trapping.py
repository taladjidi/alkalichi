"""Radiation trapping: flight probabilities, the Holstein kernel and the cylinder operator.

The closed forms are Holstein's high-optical-depth transmissions and fundamental-mode
escape factors (Holstein, Phys. Rev. 72, 1212 (1947) and Phys. Rev. 83, 1159 (1951)), as
quoted by Colbert, PhD thesis, Lehigh 1990, eqs. 2.3.9a-b,
https://preserve.lehigh.edu/system/files/derivatives/coverpage/425321.pdf#page=43, and by
Huennekens & Gallagher, PRA 28, 238 (1983), eqs. (6a)-(9b),
https://www.lehigh.edu/~jph7/website/Publications/RadiationDiffusion.pdf#page=3; the exact
Lorentzian transmission and the thin-cylinder limit are derived in
docs/explanation/radiation-trapping.md.
"""

import itertools
import math

import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import native, trapping
from alkalichi.ballistic import radial_grid
from alkalichi.basis import build_basis
from alkalichi.constants import CELL_RADIUS, ISOTOPES, RB87
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import (
    build_superoperators,
    component_transfer,
)
from alkalichi.rates import fine_structure_rates, number_density
from alkalichi.susceptibility import (
    collision_rates,
    core_detuning,
    linear_susceptibility,
)
from conftest import OWNER_WAIST as WAIST
from scipy import integrate, interpolate, special

TEMPERATURE = 273.15 + 150.0  # K; the working cell
WORKING_DETUNING = -2.5e9  # Hz from F = 2 -> F' = 3
WING_DETUNING = -20e9  # Hz; a point of the log-spaced wing grid
REFERENCE_NODES = 401  # Doppler nodes of the converged linear_susceptibility reference
ABSORPTION_RTOL = (
    1e-6  # k(nu) vs linear_susceptibility; measured 1.4e-8 (core, -2.5 GHz)
)
LINE_NODES = 401  # x = (nu - nu0) / (1/e half width) on [-8, 8] for the Gaussian line; Doppler asymptote and cylinder g unchanged to 1e-9 from 3201 nodes (measured)
LINE_CUTOFF = 8.0  # |x| of the Gaussian line grid; exp(-64) is below rounding
LORENTZ_NODES = 600  # Gauss-Legendre nodes in theta, x = tan(theta), for the Lorentzian line; T vs the closed form 3.4e-12 up to a = 1e4 (measured)
BICKLEY_ARGUMENTS = (0.0, 1e-3, 0.5, 3.0, 20.0)
BICKLEY_RTOL = 1e-7  # measured 1.5e-8 (Ki_2 at 1e-3), 2.5e-11 (Ki_3 at 1e-3)
QUAD_RTOL = 1e-13  # scipy quad
LORENTZ_DEPTHS = (0.1, 10.0, 1e3, 1e4)  # k0 rho
LORENTZ_RTOL = 1e-9  # T vs exp(-a/2) I0(a/2); measured 3.4e-12
DOPPLER_DEPTHS = (
    1e4,
    1e6,
    1e8,
)  # k0 rho; remainder of the two-term asymptote ~ 0.63 / ln^2(a), measured
CYLINDER_DEPTH = 1e4  # k0 R of the escape-factor checks
CYLINDER_NODES = (
    64,
    128,
)  # radial nodes; g converges as 1/n, so 2 g(128) - g(64) is extrapolated
DOPPLER_ESCAPE_RTOL = 0.03  # vs eq. 8b; measured 0.016 (0.019 from 128/256; 0.040 at k0 R = 1e3, 0.105 at 1e2: Holstein's asymptote)
LORENTZ_ESCAPE_RTOL = 0.015  # vs eq. 9b; measured 0.0065 (0.0068 from 128/256)
THIN_DEPTH = 1e-5  # k0 R of the optically thin checks
THIN_RTOL = 5 * THIN_DEPTH  # the closed form drops attenuation, O(k R); measured 3.8e-5
THICK_DEPTH = 1e3  # k0 R of the conservation checks
CONSERVATION_ATOL = (
    1e-12  # rows + escape, absorbed + escaped vs emitted; measured 1e-15 and 6e-14
)
RECIPROCITY_RTOL = 1e-12  # of max area P; measured 3e-18
ROW_SUM_RTOL = 1e-12  # rows of rescattering_gain against 1: rounding
ESCAPE_RTOL = 1e-5  # uniform-source escape vs the line integral; measured 2.6e-6
RADIAL_NODES = 64
STRENGTH_RTOL = 1e-4  # int k dnu vs the Einstein-A sum rule; measured 1.5e-5 (the grid stops at +-1 THz)
NATURAL_FRACTION = ISOTOPES["Rb87"].abundance  # dimensionless; natural-abundance cell
ISOTOPE_RTOL = (
    1e-12  # relative per grid point, natural k vs eta x pure k; measured 4.4e-16
)
D2_DEGENERACY_RATIO = 4 / 2  # g_e / g_g = (2J' + 1) / (2J + 1) of the D2 line
REFERENCE_SPLITTINGS = {  # Hz; Steck Rb87 rev 2.3.4 Fig. 2, https://steck.us/alkalidata/rubidium87numbers.pdf#page=26
    "ground": 6.834682610904290e9,  # F = 1 <-> F = 2
    "F3_F2": 266.6500e6,  # F' = 3 <-> F' = 2
    "F2_F1": 156.9470e6,  # F' = 2 <-> F' = 1
    "F1_F0": 72.2180e6,  # F' = 1 <-> F' = 0
}
THERMAL_SHARES = {1: 3 / 8, 2: 5 / 8}  # F-level populations (2F + 1) / 8
STRENGTH_FACTORS = {  # S_FF' of D2; Steck Rb87 Table 8, https://steck.us/alkalidata/rubidium87numbers.pdf#page=20
    (2, 3): 7 / 10,
    (2, 2): 1 / 4,
    (2, 1): 1 / 20,
    (1, 2): 5 / 12,
    (1, 1): 5 / 12,
    (1, 0): 1 / 6,
}
EMISSION_GRID = (
    -3.0e9,
    10.0e9,
    13001,
)  # Hz, Hz, points: 1 MHz steps over both hyperfine groups
EMISSION_ATOL = 5e-9  # of the normalised weights (peaks ~1e-4); measured 2.3e-9, from kHz-level differences between the package energies and Steck's splittings; a 1 MHz shift gives ~5e-7
SOURCE_WIDTH = 0.2  # of R; Gaussian source exp(-2 r^2 / w^2) of the solve checks
UNIFORM_SCALES = (
    0.1,
    2.0,
)  # uniform absorption scales b of the k -> b k check: bleached, and above 1 (S table beyond the diameter)
UNIFORM_SCALE_ATOL = 1e-11  # scale b vs absorption b k, P and escape (two S tables); measured 7.2e-13 (b = 0.1), 5.5e-14 (b = 2)
CHORD_TABLE_ATOL = 1e-11  # shared chord table vs one per scale, P and escape; measured 2.3e-12 (Gaussian line, bleached core), 8.6e-13 on the record's 64-annulus D2 operators (s3-chord-error.log)
TRAPPED_RATES_RTOL = (
    1e-13  # relative; one product and quotient of the same M e, measured 7.4e-16
)
SHORT_TABLE = 0.5  # reach of a too-short chord table over the 2 R max(b) it needs
BLEACHED_DEPTH = 0.9  # bleached core of the non-uniform checks, b(r) = 1 - BLEACHED_DEPTH exp(-BLEACHED_EXPONENT r^2 / SOURCE_WIDTH^2)
BLEACHED_EXPONENT = (
    2.0  # dimensionless; SOURCE_WIDTH is a 1/e^2 radius, as for the Gaussian source
)
THIN_SCALE_ATOL = THIN_RTOL  # of max P; scaled thin operator vs b_b P[a, b] of the unit one, O(k R); measured 5.6e-6 (a wrong weighted chord gives 2.9e5)
SHELL_NODES = 40  # nodes inside the wall of the smaller cylinder, of RADIAL_NODES
TRANSPARENT_SCALE = 1e-12  # scale of the outer shell; optical depth across it <= 2 THICK_DEPTH TRANSPARENT_SCALE = 2e-9
SHELL_ATOL = 1e-11  # P and escape vs the smaller cylinder (two S tables); measured 1.5e-13, shell absorption 9e-12 included in the escape
NATIVE_NODES = (1, 2, 32, 64)  # annuli of the native kernel vs NumPy checks
NATIVE_AREA_RTOL = 1e-12  # areas of that check; measured at most 2.9e-15
NATIVE_ATOL = 1e-12  # probabilities of that check, unit and bleached scales, rounding of S; measured at most 1.1e-14 (87Rb D2 lines, benchmarks/profiles/2026-12-22-cylinder-operator.md)
STEP_RADIUS = 0.6  # of R; the stepped scale is 1 inside it, STEPPED_SCALE outside
STEPPED_SCALE = 1e-4  # transparent annuli: their probabilities are the rounding of S and of the positions over it
STEPPED_DEPTH = 1e-3  # k0 R of the stepped check: thin, where S is largest against its second differences
STEPPED_ATOL = 1e-10  # probabilities of the stepped check; measured 9.4e-12 at 64 annuli (both within 1e-11 of a 40-digit evaluation), 5.1e-10 if S is summed over the lines before it is differenced
NATIVE_CASES = {
    "unit": (THICK_DEPTH, NATIVE_ATOL),
    "bleached": (THICK_DEPTH, NATIVE_ATOL),
    "stepped": (STEPPED_DEPTH, STEPPED_ATOL),
}  # scale (_native_scale): k0 R, tolerance
ROW_SCALE = 1e-9  # scale of the transparent annuli of the native row sums
ROW_ATOL = 1e-14  # row sums of ak_cylinder_flux; measured 5.6e-16, 2.0e-8 if a difference is taken across the more absorbing annulus first

MIXING_DEPTHS = (
    THICK_DEPTH,
    THICK_DEPTH / 2,
)  # k0 R of the D2 and D1 Gaussian lines; f(D1) / f(D2) = 0.342 / 0.695 ~ 1/2, Steck Rb87 Table 4
MIXING_SOURCES = (
    1e-3,
    2e-4,
)  # peak s of the D2 and D1 Gaussian sources (D1 nonzero so both columns count)
MIXING_DECAY = (RB87.lines["D2"].decay_rate, RB87.lines["D1"].decay_rate)  # rad/s
MIXING_ZERO_RTOL = 1e-12  # unmixed solve vs holstein_solve per line; measured 5.2e-14
MIXING_CONSERVATION_RTOL = 1e-12  # escaped vs source photons; measured 7.1e-14
STRONG_MIXING = 1e6  # factor on both rates; n_D1 / n_D2 -> down / up up to ~Gamma / k
STRONG_MIXING_RTOL = 1e-5  # n_D1 / n_D2 vs down / up at STRONG_MIXING; measured 3.9e-6
SINGLE_ANNULUS_RTOL = 1e-12  # one annulus vs the 2 x 2 rate equations; measured 1.1e-13
COMPONENT_SUM_RTOL = (
    1e-12  # per grid point, k_1 + k_2 vs absorption_spectrum; measured 1.5e-15
)
COMPONENT_DEPTHS = tuple(
    THICK_DEPTH * THERMAL_SHARES[f] for f in (1, 2)
)  # k0 R of the F = 1 and F = 2 Gaussian lines: thermal shares of one line
COMPONENT_SOURCES = (
    2e-4,
    1e-3,
)  # peak s_G through the F = 1 and F = 2 lines (both nonzero so both columns count)
MIXED_SHARES = tuple(
    THERMAL_SHARES[f] for f in (1, 2)
)  # beta_G: a collisionally moved excitation decays as one excited from thermal ground F
MIXED_D1_SOURCE = 0.2  # D1 sources over the D2 component sources (both lines count)
MIXED_RTOL = 1e-12  # mixed component solve vs component_holstein_solve, mixed_holstein_solve, photon balance; measured 2.2e-14, 1.2e-13, 1.6e-13
STRONG_MIXED_RTOL = 2e-5  # sum_F e_D1 / sum_F e_D2 vs down / up at STRONG_MIXING, O(Gamma / k); measured 8.1e-6
THIN_DEPTH_FACTOR = 1e-9  # on the component depths of the thin-limit check; the dropped reabsorption is O(depth), so the error is O(depth), measured 3.8e-9 (D1 split) and 9.6e-8 (D2 split), linear in the factor from 1e-3 to 1e-9 (1e-12 reaches the 1e-9 noise of P)
MIXED_D1_TEST_SHARES = (
    0.3,
    0.7,
)  # test value of the D1 beta_G, different from thermal (3/8, 5/8) and from uniform so a swap or a uniform beta fails
THIN_SHARES_RTOL = 1e-6  # e / sum e vs C^T beta at THIN_DEPTH_FACTOR; measured 9.6e-8 (a swapped or uniform beta gives ~1e-1)
COMPONENT_RTOL = 1e-12  # component solve vs holstein_solve, photon balance, one line, 2 x 2 closed form; measured 2.3e-15, 1.3e-13, 1.2e-13, 6.0e-15; lossy balance 1.6e-15, 2 x 2 closed form with w = 0.9 1.1e-15
SURVIVAL = 0.9  # uniform survival w of the lossy component checks
SURVIVAL_EDGE = 0.7  # w at the wall of the radial survival w(r) = 1 - (1 - SURVIVAL_EDGE) r / R: different on every annulus, so a misplaced weight fails
TRANSVERSE_ABSORPTION = (50.0, 800.0)  # 1/m; k_j of a two-value spectrum, test choice
TRANSVERSE_EMISSION = (0.3, 0.7)  # emission weights, unitless, sum 1; test choice
TRANSVERSE_DISTANCE = 2e-3  # m; test choice
TRANSVERSE_RTOL = 1e-9  # T_perp(0) vs 1 and int T_perp vs S; measured 1.1e-11


@pytest.fixture(scope="module")
def vapour():
    """Hyperfine Rb87 D2 basis, superoperators, rates and spectrum of the working cell."""
    basis = build_basis("Rb87", ("D2",), "hyperfine")
    sup = build_superoperators(basis)
    rates = collision_rates(basis, "D2", TEMPERATURE, WAIST)
    return basis, sup, rates, trapping.absorption_spectrum(basis, sup, "D2", rates)


def _gaussian_line(depth):
    """Pure Doppler line: k = depth exp(-x^2), CFR emission exp(-x^2) / sqrt(pi) dx."""
    x = np.linspace(-LINE_CUTOFF, LINE_CUTOFF, LINE_NODES)
    weight = np.full(x.size, x[1] - x[0])
    weight[[0, -1]] /= 2
    return depth * np.exp(-(x**2)), np.exp(-(x**2)) / math.sqrt(math.pi) * weight


def _lorentz_line(depth):
    """Pure Lorentzian line: k = depth / (1 + x^2), emission dx / (pi (1 + x^2)), x = tan(theta)."""
    nodes, weights = np.polynomial.legendre.leggauss(LORENTZ_NODES)
    return depth * np.cos(math.pi / 2 * nodes) ** 2, weights / 2


def _line_centres():
    """D2 hyperfine line centres from Steck's splittings, Hz from F = 2 -> F' = 3."""
    upper = {3: 0.0}
    upper[2] = upper[3] - REFERENCE_SPLITTINGS["F3_F2"]
    upper[1] = upper[2] - REFERENCE_SPLITTINGS["F2_F1"]
    upper[0] = upper[1] - REFERENCE_SPLITTINGS["F1_F0"]
    lower = {2: 0.0, 1: -REFERENCE_SPLITTINGS["ground"]}
    return {(f, fp): upper[fp] - lower[f] for f, fp in STRENGTH_FACTORS}


def _reference_emission(detuning, weight, width, grounds=(1, 2)):
    """Sum over the lines from the ground F in grounds of (F share) S_FF' exp(-((nu - nu_FF') / width)^2), normalised."""
    centres = _line_centres()
    profile = sum(
        THERMAL_SHARES[line[0]]
        * factor
        * np.exp(-(((detuning - centres[line]) / width) ** 2))
        for line, factor in STRENGTH_FACTORS.items()
        if line[0] in grounds
    )
    weights = profile * weight
    return weights / weights.sum()


def _bounds(radius, cell_radius):
    """Annulus boundaries of cylinder_operator: 0, midpoints, the wall."""
    return np.concatenate([[0.0], (radius[1:] + radius[:-1]) / 2, [cell_radius]])


def _bickley_integrand(theta, order, x):
    """cos^(n-1) theta exp(-x / cos theta), the integrand of Ki_n(x)."""
    cosine = math.cos(theta)
    return cosine ** (order - 1) * math.exp(-x / cosine) if cosine > 0 else 0.0


def _bickley_quad(order, x):
    """Ki_n(x) by scipy quad of its definition."""
    return integrate.quad(
        _bickley_integrand,
        0.0,
        math.pi / 2,
        args=(order, x),
        epsabs=0.0,
        epsrel=QUAD_RTOL,
        limit=200,
    )[0]


def _ring_average(radius, cell_radius):
    """Annulus averages of R E((r / R)^2), the thin-cylinder first flight per <k>."""
    bounds = _bounds(radius, cell_radius)
    return np.array(
        [
            integrate.quad(
                _ring_integrand, inner, outer, args=(cell_radius,), epsrel=1e-12
            )[0]
            / (math.pi * (outer**2 - inner**2))
            for inner, outer in itertools.pairwise(bounds)
        ]
    )


def _ring_integrand(r, cell_radius):
    """2 pi r R E(m = r^2 / R^2), scipy's ellipe parameter convention."""
    return 2 * math.pi * r * cell_radius * special.ellipe((r / cell_radius) ** 2)


def _chord_flight(y, cell_radius, absorption, emission):
    """S of the full chord at impact parameter y."""
    chord = 2 * math.sqrt(max(cell_radius**2 - y**2, 0.0))
    return float(trapping.flight_integral(np.array([chord]), absorption, emission)[0])


def _extrapolated_escape(absorption, emission):
    """2 g(n2) - g(n1) on the CYLINDER_NODES grids of a unit cylinder: g converges as 1/n."""
    coarse, fine = (
        trapping.escape_factor(
            trapping.cylinder_operator(radial_grid(n, 1.0).r, 1.0, absorption, emission)
        )
        for n in CYLINDER_NODES
    )
    return 2 * fine - coarse


def test_transverse_transmission_integrates_to_the_flight_integral():
    absorption = np.array(TRANSVERSE_ABSORPTION)
    emission = np.array(TRANSVERSE_EMISSION)
    start = trapping.transverse_transmission(np.zeros(1), absorption, emission)
    np.testing.assert_allclose(start, 1, rtol=TRANSVERSE_RTOL, atol=0)
    integral, _ = integrate.quad(
        lambda s: trapping.transverse_transmission([s], absorption, emission)[0],
        0,
        TRANSVERSE_DISTANCE,
        epsrel=QUAD_RTOL,
    )
    want = trapping.flight_integral(
        np.array([TRANSVERSE_DISTANCE]), absorption, emission
    )
    np.testing.assert_allclose(integral, want[0], rtol=TRANSVERSE_RTOL, atol=0)


@pytest.mark.parametrize("order", [2, 3])
def test_bickley_matches_its_definition(order):
    got = trapping.bickley(order, np.array(BICKLEY_ARGUMENTS))
    want = [_bickley_quad(order, x) for x in BICKLEY_ARGUMENTS]
    np.testing.assert_allclose(got, want, rtol=BICKLEY_RTOL, atol=0)


def test_bickley_at_zero():
    got = [float(trapping.bickley(n, 0.0)) for n in (1, 2, 3)]
    np.testing.assert_allclose(got, [math.pi / 2, 1.0, math.pi / 4], rtol=1e-14)


def test_log_table_is_zero_off_the_positive_reaches():
    """_log_table gives exact zeros at x <= 0 and each positive x its own spline value."""
    table = trapping._depth_table()
    x = np.array([[0.0, 1e-9, -1.0], [3.0, 0.0, 1e3]])
    value = trapping._log_table(table, x)
    assert np.all(value[x <= 0] == 0.0)
    positive = [float(trapping._log_table(table, np.array([v]))[0]) for v in x[x > 0]]
    assert value[x > 0].tolist() == positive


def test_absorption_matches_linear_susceptibility(vapour):
    basis, sup, rates, spectrum = vapour
    mesh = tuple(jnp.asarray(a) for a in doppler_mesh(REFERENCE_NODES))
    for detuning in (WORKING_DETUNING, WING_DETUNING):
        index = int(np.argmin(abs(spectrum.detuning - detuning)))
        chi = linear_susceptibility(
            basis=basis,
            sup=sup,
            line="D2",
            delta=core_detuning(basis, spectrum.detuning[index]),
            rates=rates,
            mesh=mesh,
        )
        want = 2 * math.pi / basis.wavelength["D2"] * float(chi.imag)
        assert spectrum.absorption[index] == pytest.approx(want, rel=ABSORPTION_RTOL)


def test_line_strength_matches_einstein_a(vapour):
    """The line strength int k dnu equals N lambda^2 (g_e / g_g) A / (8 pi).

    Hilborn eq. 29, sigma(omega) = (g_e / g_g) lambda^2 g(omega) A / 4, integrated over
    nu = omega / 2 pi (https://arxiv.org/pdf/physics/0202029#page=6).
    """
    basis, _, rates, spectrum = vapour
    wavelength = basis.wavelength["D2"]
    want = (
        float(rates.density)
        * wavelength**2
        * D2_DEGENERACY_RATIO
        * basis.decay_rate["D2"]
        / (8 * math.pi)
    )
    got = spectrum.absorption @ spectrum.weight
    assert got == pytest.approx(want, rel=STRENGTH_RTOL)


def test_isotope_fraction_scales_the_absorption(vapour):
    """A natural cell absorbs eta times the pure cell's k(nu), with the strength of eta N_Rb atoms.

    The widths keep N_Rb, so the profile is unchanged; the strength is Hilborn eq. 29 as in
    test_line_strength_matches_einstein_a, with eta N_Rb from the vapour pressure.
    """
    basis, sup, _, pure = vapour
    rates = collision_rates(
        basis, "D2", TEMPERATURE, WAIST, isotope_fraction=NATURAL_FRACTION
    )
    natural = trapping.absorption_spectrum(basis, sup, "D2", rates)
    np.testing.assert_allclose(
        natural.absorption,
        NATURAL_FRACTION * pure.absorption,
        rtol=ISOTOPE_RTOL,
        atol=0,
    )
    want = (
        NATURAL_FRACTION
        * float(number_density(TEMPERATURE))
        * basis.wavelength["D2"] ** 2
        * D2_DEGENERACY_RATIO
        * basis.decay_rate["D2"]
        / (8 * math.pi)
    )
    assert natural.absorption @ natural.weight == pytest.approx(want, rel=STRENGTH_RTOL)


def test_doppler_emission_lines(vapour):
    """Doppler-core emission: Gaussians of width k u at Steck's line centres, strengths (F share) S_FF'."""
    basis, _, rates, _ = vapour
    detuning = np.linspace(*EMISSION_GRID)
    weight = np.full(detuning.size, detuning[1] - detuning[0])
    weight[[0, -1]] /= 2
    grid = trapping.Spectrum(detuning, np.zeros(detuning.size), weight)
    got = trapping.doppler_emission(grid, basis, "D2", rates)
    want = _reference_emission(
        detuning, weight, float(rates.doppler_width) / (2 * math.pi)
    )
    np.testing.assert_allclose(got, want, rtol=0, atol=EMISSION_ATOL)


def test_lorentz_transmission_closed_form():
    """Pure Lorentzian line: T(a) = exp(-a/2) I0(a/2), a = k0 rho, -> (pi a)^-1/2 (eq. 2.3.9b)."""
    absorption, emission = _lorentz_line(1.0)
    got = trapping.transmission(np.array(LORENTZ_DEPTHS), absorption, emission)
    want = special.ive(0, np.array(LORENTZ_DEPTHS) / 2)
    np.testing.assert_allclose(got, want, rtol=LORENTZ_RTOL, atol=0)
    depth = LORENTZ_DEPTHS[-1]
    # first correction of the asymptote is 1 / (4 a) (DLMF 10.40.1, https://dlmf.nist.gov/10.40.E1)
    assert got[-1] * math.sqrt(math.pi * depth) == pytest.approx(1, abs=1 / (2 * depth))


def test_doppler_transmission_asymptote():
    """Pure Doppler line: T(a) -> (1 - gamma_E / (2 ln a)) / (a sqrt(pi ln a)) (eq. 2.3.9a)."""
    absorption, emission = _gaussian_line(1.0)
    for depth in DOPPLER_DEPTHS:
        got = trapping.transmission(np.array([depth]), absorption, emission)[0]
        log = math.log(depth)
        want = (1 - np.euler_gamma / (2 * log)) / (depth * math.sqrt(math.pi * log))
        assert got == pytest.approx(want, rel=1 / log**2)


@pytest.mark.parametrize(
    ("line", "holstein", "rtol"),
    [
        (
            _gaussian_line,
            1.60 / (CYLINDER_DEPTH * math.sqrt(math.pi * math.log(CYLINDER_DEPTH))),
            DOPPLER_ESCAPE_RTOL,
        ),
        (
            _lorentz_line,
            1.115 / math.sqrt(math.pi * CYLINDER_DEPTH),
            LORENTZ_ESCAPE_RTOL,
        ),
    ],
)
def test_cylinder_escape_factor_matches_holstein(line, holstein, rtol):
    """Fundamental-mode escape factor of an infinite cylinder, eqs. (8b) and (9b)."""
    absorption, emission = line(CYLINDER_DEPTH)
    assert _extrapolated_escape(absorption, emission) == pytest.approx(
        holstein, rel=rtol
    )


def test_thin_cylinder_first_flight():
    """Thin cylinder, k R << 1, uniform source: reabsorbed = <k> R E((r/R)^2), escape -> 1."""
    absorption, emission = _gaussian_line(THIN_DEPTH)
    radius = radial_grid(RADIAL_NODES, 1.0).r
    operator = trapping.cylinder_operator(radius, 1.0, absorption, emission)
    mean_k = emission @ absorption
    got = trapping.reabsorbed(operator, np.ones(radius.size))
    np.testing.assert_allclose(
        got, mean_k * _ring_average(radius, 1.0), rtol=THIN_RTOL, atol=0
    )
    assert operator.escape.min() > 1 - 2 * mean_k
    assert trapping.escape_factor(operator) > 1 - 2 * mean_k
    np.testing.assert_allclose(
        trapping.scattering_count(operator),
        1 - operator.escape,
        rtol=2 * (1 - operator.escape.min()),
    )


def test_photon_conservation():
    """Absorbed + escaped = emitted, per annulus and for the steady state."""
    absorption, emission = _gaussian_line(THICK_DEPTH)
    radius = radial_grid(RADIAL_NODES, 1.0).r
    operator = trapping.cylinder_operator(radius, 1.0, absorption, emission)
    np.testing.assert_allclose(
        operator.transfer.sum(axis=1) + operator.escape,
        1,
        rtol=0,
        atol=CONSERVATION_ATOL,
    )
    source = np.exp(-2 * radius**2 / SOURCE_WIDTH**2)
    excited = trapping.holstein_solve(operator, source)
    np.testing.assert_allclose(
        excited - trapping.reabsorbed(operator, excited),
        source,
        rtol=0,
        atol=CONSERVATION_ATOL,
    )
    escaped = (operator.area * operator.escape) @ excited
    assert escaped == pytest.approx(operator.area @ source, abs=CONSERVATION_ATOL)


def test_reciprocity():
    """area[a] P[a, b] = area[b] P[b, a]."""
    absorption, emission = _gaussian_line(THICK_DEPTH)
    operator = trapping.cylinder_operator(
        radial_grid(RADIAL_NODES, 1.0).r, 1.0, absorption, emission
    )
    flux = operator.area[:, None] * operator.transfer
    np.testing.assert_allclose(flux, flux.T, rtol=0, atol=RECIPROCITY_RTOL * flux.max())


def test_uniform_source_escape():
    """Escape of a uniform source = (1 / (pi R^2)) int_{-R}^{R} S(2 sqrt(R^2 - y^2)) dy."""
    absorption, emission = _gaussian_line(THICK_DEPTH)
    operator = trapping.cylinder_operator(
        radial_grid(RADIAL_NODES, 1.0).r, 1.0, absorption, emission
    )
    got = operator.area @ operator.escape / operator.area.sum()
    want = (
        integrate.quad(
            _chord_flight,
            -1.0,
            1.0,
            args=(1.0, absorption, emission),
            epsabs=0,
            epsrel=1e-10,
            limit=200,
        )[0]
        / math.pi
    )
    assert got == pytest.approx(want, rel=ESCAPE_RTOL)


def test_cylinder_operator_rejects_nodes_outside_the_wall():
    with pytest.raises(ValueError, match="increasing node radii"):
        trapping.cylinder_operator(
            np.array([0.5, 1.5]), 1.0, *_gaussian_line(THICK_DEPTH)
        )


def _bleached_scale(radius):
    """Non-uniform absorption scale b(r) = 1 - BLEACHED_DEPTH exp(-BLEACHED_EXPONENT r^2 / SOURCE_WIDTH^2), R = 1."""
    return 1 - BLEACHED_DEPTH * np.exp(-BLEACHED_EXPONENT * radius**2 / SOURCE_WIDTH**2)


def test_default_scale_is_unit_scale():
    """scale=None means UNIT_SCALE on every annulus, bit for bit.

    The unit scale is also the operator of before the scale argument, bit for bit: the
    summation by parts of the weighted chords returns the chords themselves for b = 1.
    """
    absorption, emission = _gaussian_line(THICK_DEPTH)
    radius = radial_grid(RADIAL_NODES, 1.0).r
    default = trapping.cylinder_operator(radius, 1.0, absorption, emission)
    ones = trapping.cylinder_operator(
        radius, 1.0, absorption, emission, np.ones(radius.size)
    )
    for got, want in zip(ones, default, strict=True):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("scale", UNIFORM_SCALES)
def test_uniform_scale_is_scaled_absorption(scale):
    """A uniform scale b is the vapour of absorption b k: S_bk(s) = S_k(b s) / b."""
    absorption, emission = _gaussian_line(THICK_DEPTH)
    radius = radial_grid(RADIAL_NODES, 1.0).r
    got = trapping.cylinder_operator(
        radius, 1.0, absorption, emission, np.full(radius.size, scale)
    )
    want = trapping.cylinder_operator(radius, 1.0, scale * absorption, emission)
    np.testing.assert_array_equal(got.area, want.area)
    np.testing.assert_allclose(
        got.transfer, want.transfer, rtol=0, atol=UNIFORM_SCALE_ATOL
    )
    np.testing.assert_allclose(got.escape, want.escape, rtol=0, atol=UNIFORM_SCALE_ATOL)


def test_shared_chord_table_is_the_operator_own():
    """A table built to 2 R max(UNIFORM_SCALES) serves the bleached core as its own does."""
    absorption, emission = _gaussian_line(THICK_DEPTH)
    radius = radial_grid(RADIAL_NODES, 1.0).r
    scale = _bleached_scale(radius)
    table = trapping.chord_table(2 * max(UNIFORM_SCALES), absorption, emission)
    got = trapping.cylinder_operator(radius, 1.0, absorption, emission, scale, table)
    want = trapping.cylinder_operator(radius, 1.0, absorption, emission, scale)
    np.testing.assert_allclose(
        got.transfer, want.transfer, rtol=0, atol=CHORD_TABLE_ATOL
    )
    np.testing.assert_allclose(got.escape, want.escape, rtol=0, atol=CHORD_TABLE_ATOL)


def test_short_chord_table_raises():
    absorption, emission = _gaussian_line(THICK_DEPTH)
    radius = radial_grid(RADIAL_NODES, 1.0).r
    table = trapping.chord_table(2 * SHORT_TABLE, absorption, emission)
    with pytest.raises(ValueError, match="chord table reaches"):
        trapping.cylinder_operator(radius, 1.0, absorption, emission, None, table)


def _native_scale(name, radius):
    """Absorption scale of the native kernel checks on a unit cylinder, by name."""
    match name:
        case "unit":
            return np.ones(radius.size)
        case "bleached":
            return _bleached_scale(radius)
        case "stepped":
            return np.where(radius < STEP_RADIUS, 1.0, STEPPED_SCALE)
        case _:
            raise ValueError(f"unknown scale {name}")


@pytest.mark.skipif(not native.available(), reason="native extension not built")
@pytest.mark.parametrize("name", NATIVE_CASES)
@pytest.mark.parametrize("nodes", NATIVE_NODES)
def test_native_cylinder_flux_is_the_numpy_one(nodes, name):
    """ak_cylinder_flux gives the probabilities and areas of the NumPy line quadrature."""
    radius = radial_grid(nodes, 1.0).r
    depth, atol = NATIVE_CASES[name]
    table = trapping.chord_table(2.0, *_gaussian_line(depth))
    gauss, weights = np.polynomial.legendre.leggauss(trapping.CHORD_NODES)
    arguments = (
        table,
        _bounds(radius, 1.0),
        _native_scale(name, radius),
        (gauss + 1) / 2,
        weights / 2,
    )
    flux, length = native.cylinder_flux(*arguments)
    want_flux, want_length = trapping._cylinder_flux(*arguments)
    np.testing.assert_allclose(length, want_length, rtol=NATIVE_AREA_RTOL, atol=0)
    np.testing.assert_allclose(
        flux / length[:, None], want_flux / want_length[:, None], rtol=0, atol=atol
    )


@pytest.mark.skipif(not native.available(), reason="native extension not built")
@pytest.mark.parametrize("inside", [True, False])
def test_native_rows_sum_to_one_beside_transparent_annuli(inside):
    """Absorption and escape sum to 1 whichever side the transparent annuli are on."""
    radius = radial_grid(NATIVE_NODES[-1], 1.0).r
    scale = np.where((radius < STEP_RADIUS) == inside, ROW_SCALE, 1.0)
    table = trapping.chord_table(2.0, *_gaussian_line(STEPPED_DEPTH))
    gauss, weights = np.polynomial.legendre.leggauss(trapping.CHORD_NODES)
    flux, length = native.cylinder_flux(
        table, _bounds(radius, 1.0), scale, (gauss + 1) / 2, weights / 2
    )
    np.testing.assert_allclose(flux.sum(axis=1) / length, 1.0, rtol=0, atol=ROW_ATOL)


@pytest.mark.skipif(not native.available(), reason="native extension not built")
def test_native_cylinder_flux_rejects_bad_tables():
    """Shapes that do not fit and knots that are not uniform raise."""
    table = trapping.chord_table(2.0, *_gaussian_line(THICK_DEPTH))
    bounds, line = np.linspace(0.0, 1.0, 3), np.ones(1)
    with pytest.raises(ValueError, match="arrays of shapes"):
        native.cylinder_flux(table, bounds, np.ones(3), line, line)
    knots = np.array([-3.0, -1.0, 0.0, 1.0])
    uneven = interpolate.CubicSpline(knots, knots)
    with pytest.raises(ValueError, match="uniform knots"):
        native.cylinder_flux(uneven, bounds, np.ones(2), line, line)


def test_trapped_rates_invert_the_uptake():
    """With no transfer between components, R_F p_th,F b_F / Gamma = M_F e_F = e_F - s_F."""
    absorption, emission = _gaussian_line(THICK_DEPTH)
    radius = radial_grid(RADIAL_NODES, 1.0).r
    scale = _bleached_scale(radius)
    operator = trapping.cylinder_operator(radius, 1.0, absorption, emission, scale)
    sources = np.stack([np.exp(-2 * radius**2 / SOURCE_WIDTH**2), np.ones(radius.size)])
    excitation = trapping.component_holstein_solve([operator] * 2, sources, np.eye(2))
    bleach, thermal = np.stack([scale, scale]), np.array([0.375, 0.625])
    rates = trapping.trapped_rates([operator] * 2, excitation, bleach, thermal, 1.0)
    np.testing.assert_allclose(
        thermal[:, None] * bleach * rates,
        excitation - sources,
        rtol=TRAPPED_RATES_RTOL,
    )
    with pytest.raises(ValueError, match="need excitation"):
        trapping.trapped_rates([operator] * 2, excitation, bleach[:1], thermal, 1.0)


def test_scaled_photon_conservation():
    """Non-uniform scale: every photon emitted is absorbed in some annulus or escapes."""
    absorption, emission = _gaussian_line(THICK_DEPTH)
    radius = radial_grid(RADIAL_NODES, 1.0).r
    operator = trapping.cylinder_operator(
        radius, 1.0, absorption, emission, _bleached_scale(radius)
    )
    np.testing.assert_allclose(
        operator.transfer.sum(axis=1) + operator.escape,
        1,
        rtol=0,
        atol=CONSERVATION_ATOL,
    )


def test_scaled_reciprocity():
    """area[a] b_a P[a, b] = area[b] b_b P[b, a]: the optical path between two points is symmetric."""
    absorption, emission = _gaussian_line(THICK_DEPTH)
    radius = radial_grid(RADIAL_NODES, 1.0).r
    scale = _bleached_scale(radius)
    operator = trapping.cylinder_operator(radius, 1.0, absorption, emission, scale)
    flux = (operator.area * scale)[:, None] * operator.transfer
    np.testing.assert_allclose(flux, flux.T, rtol=0, atol=RECIPROCITY_RTOL * flux.max())


def test_thin_scaled_operator_weights_the_absorber():
    """Thin cylinder, non-uniform scale: P[a, b] = b_b P[a, b] of the unscaled vapour, to O(k R).

    Without attenuation a photon is absorbed in annulus b in proportion to its b-weighted
    path there, which checks every weighted chord against the geometric ones.
    """
    absorption, emission = _gaussian_line(THIN_DEPTH)
    radius = radial_grid(RADIAL_NODES, 1.0).r
    scale = _bleached_scale(radius)
    got = trapping.cylinder_operator(radius, 1.0, absorption, emission, scale)
    unit = trapping.cylinder_operator(radius, 1.0, absorption, emission)
    want = unit.transfer * scale[None, :]
    np.testing.assert_allclose(
        got.transfer, want, rtol=0, atol=THIN_SCALE_ATOL * want.max()
    )


def test_transparent_shell_is_a_smaller_cylinder():
    """A transparent outer shell leaves the inner annuli as a cylinder whose wall is the shell's inner bound.

    The inner disc is convex, so a photon that leaves it never comes back through the shell.
    """
    absorption, emission = _gaussian_line(THICK_DEPTH)
    radius = radial_grid(RADIAL_NODES, 1.0).r
    wall = _bounds(radius, 1.0)[SHELL_NODES]
    scale = np.where(radius < wall, 1.0, TRANSPARENT_SCALE)
    shell = trapping.cylinder_operator(radius, 1.0, absorption, emission, scale)
    inner = trapping.cylinder_operator(radius[:SHELL_NODES], wall, absorption, emission)
    inside = slice(None, SHELL_NODES)
    np.testing.assert_array_equal(shell.area[inside], inner.area)
    np.testing.assert_allclose(
        shell.transfer[inside, inside], inner.transfer, rtol=0, atol=SHELL_ATOL
    )
    escaped = shell.escape[inside] + shell.transfer[inside, SHELL_NODES:].sum(axis=1)
    np.testing.assert_allclose(escaped, inner.escape, rtol=0, atol=SHELL_ATOL)


@pytest.mark.parametrize(
    "scale",
    [np.ones(RADIAL_NODES - 1), np.zeros(RADIAL_NODES), -np.ones(RADIAL_NODES)]
    + [np.full(RADIAL_NODES, bad) for bad in (np.nan, np.inf)],
)
def test_cylinder_operator_rejects_bad_scale(scale):
    """Wrong shape, zero, negative, NaN and infinite scales raise."""
    with pytest.raises(ValueError, match="absorption scale"):
        trapping.cylinder_operator(
            radial_grid(RADIAL_NODES, 1.0).r, 1.0, *_gaussian_line(THICK_DEPTH), scale
        )


def _mixing_operators(radius):
    """D2 and D1 Gaussian-line operators of the working cell on the given nodes."""
    return tuple(
        trapping.cylinder_operator(
            radius, CELL_RADIUS, *_gaussian_line(depth / CELL_RADIUS)
        )
        for depth in MIXING_DEPTHS
    )


def _mixing_sources(radius):
    """Gaussian sources of the D2 and D1 levels, width SOURCE_WIDTH of the wall radius."""
    shape = np.exp(-2 * radius**2 / (SOURCE_WIDTH * CELL_RADIUS) ** 2)
    return tuple(peak * shape for peak in MIXING_SOURCES)


def _working_mixing():
    """(down, up) fine-structure rates of the working cell, s^-1."""
    return tuple(
        float(rate)
        for rate in fine_structure_rates(TEMPERATURE, RB87, number_density(TEMPERATURE))
    )


@pytest.fixture(scope="module")
def mixing_cell():
    """Radius, D2 and D1 operators and sources of the mixing checks."""
    radius = radial_grid(RADIAL_NODES, CELL_RADIUS).r
    return radius, _mixing_operators(radius), _mixing_sources(radius)


def test_unmixed_solve_is_holstein(mixing_cell):
    """Mixing rates -> 0: each level is holstein_solve of its own line."""
    _, operators, sources = mixing_cell
    got = trapping.mixed_holstein_solve(operators, sources, MIXING_DECAY, (0.0, 0.0))
    for excited, operator, source in zip(got, operators, sources, strict=True):
        np.testing.assert_allclose(
            excited, trapping.holstein_solve(operator, source), rtol=MIXING_ZERO_RTOL
        )


def test_mixed_solve_conserves_photons(mixing_cell):
    """Collisions move the excitation: escape on both lines = both sources, sum Gamma area."""
    _, operators, sources = mixing_cell
    excited = trapping.mixed_holstein_solve(
        operators, sources, MIXING_DECAY, _working_mixing()
    )
    escaped = sum(
        decay * (op.area * op.escape) @ n
        for decay, op, n in zip(MIXING_DECAY, operators, excited, strict=True)
    )
    emitted = sum(
        decay * op.area @ s
        for decay, op, s in zip(MIXING_DECAY, operators, sources, strict=True)
    )
    assert escaped == pytest.approx(emitted, rel=MIXING_CONSERVATION_RTOL)


def test_strong_mixing_is_detailed_balance(mixing_cell):
    """Mixing rates -> infinity: n_D1 / n_D2 = down / up in every annulus."""
    _, operators, sources = mixing_cell
    down, up = _working_mixing()
    upper, lower = trapping.mixed_holstein_solve(
        operators, sources, MIXING_DECAY, (STRONG_MIXING * down, STRONG_MIXING * up)
    )
    np.testing.assert_allclose(lower / upper, down / up, rtol=STRONG_MIXING_RTOL)


def test_single_annulus_is_the_rate_equations():
    """One annulus: Rae & Krause eqs. 1-2 with imprisoned decay g_l Gamma_l, g_l = escape.

    (g2 G2 + kd) n2 - ku n1 = G2 s2 and (g1 G1 + ku) n1 - kd n2 = G1 s1, solved by hand;
    without return (ku = 0, s1 = 0) the share of the D2 source escaping on D1 is
    kd / (g2 G2 + kd). Pumping D2 only, the escaping D1 / D2 photon ratio is
    Huennekens & Gallagher, Phys. Rev. A 27, 1851 (1983), eq. 5 p. 1853
    (https://doi.org/10.1103/PhysRevA.27.1851): kd G1eff / (G2eff (G1eff + ku)),
    G_l,eff = g_l G_l.
    """
    radius = np.array([CELL_RADIUS / 2])
    operators = _mixing_operators(radius)
    g2, g1 = (float(op.escape[0]) for op in operators)
    decay2, decay1 = MIXING_DECAY
    down, up = _working_mixing()
    source2, source1 = MIXING_SOURCES
    det = (g2 * decay2 + down) * (g1 * decay1 + up) - down * up
    want2 = (decay2 * source2 * (g1 * decay1 + up) + up * decay1 * source1) / det
    want1 = (decay1 * source1 * (g2 * decay2 + down) + down * decay2 * source2) / det
    got2, got1 = trapping.mixed_holstein_solve(
        operators, (np.array([source2]), np.array([source1])), MIXING_DECAY, (down, up)
    )
    assert float(got2[0]) == pytest.approx(want2, rel=SINGLE_ANNULUS_RTOL)
    assert float(got1[0]) == pytest.approx(want1, rel=SINGLE_ANNULUS_RTOL)
    _, lone1 = trapping.mixed_holstein_solve(
        operators, (np.array([source2]), np.array([0.0])), MIXING_DECAY, (down, 0.0)
    )
    share = g1 * decay1 * float(lone1[0]) / (decay2 * source2)
    assert share == pytest.approx(down / (g2 * decay2 + down), rel=SINGLE_ANNULUS_RTOL)
    pumped2, pumped1 = trapping.mixed_holstein_solve(
        operators, (np.array([source2]), np.array([0.0])), MIXING_DECAY, (down, up)
    )
    ratio = g1 * decay1 * float(pumped1[0]) / (g2 * decay2 * float(pumped2[0]))
    assert ratio == pytest.approx(
        down * g1 * decay1 / (g2 * decay2 * (g1 * decay1 + up)), rel=SINGLE_ANNULUS_RTOL
    )


def test_mixed_solve_rejects_different_annuli(mixing_cell):
    radius, operators, sources = mixing_cell
    other = _mixing_operators(radius[: RADIAL_NODES // 2])[1]
    with pytest.raises(ValueError, match="same annuli"):
        trapping.mixed_holstein_solve(
            (operators[0], other), sources, MIXING_DECAY, (0.0, 0.0)
        )


def test_component_spectra_sum_to_the_line(vapour):
    """k_1 + k_2 = k on the same grid; component F has the share p_th,F of Hilborn's strength."""
    basis, sup, rates, spectrum = vapour
    components = trapping.component_spectra(basis, sup, "D2", rates)
    for component in components:
        np.testing.assert_array_equal(component.detuning, spectrum.detuning)
    np.testing.assert_allclose(
        sum(c.absorption for c in components),
        spectrum.absorption,
        rtol=COMPONENT_SUM_RTOL,
    )
    line = (
        float(rates.density)
        * basis.wavelength["D2"] ** 2
        * D2_DEGENERACY_RATIO
        * basis.decay_rate["D2"]
        / (8 * math.pi)
    )
    for f, component in zip((1, 2), components, strict=True):
        assert component.absorption @ component.weight == pytest.approx(
            THERMAL_SHARES[f] * line, rel=STRENGTH_RTOL
        )


def test_component_spectra_reject_restricted_coordinates(vapour):
    """The Delta m = 0 sector of the Zeeman basis has no full readout rows to split."""
    _, _, rates, _ = vapour
    basis = build_basis("Rb87", ("D2",), "zeeman")
    with pytest.raises(ValueError, match="all real coordinates"):
        trapping.component_spectra(basis, build_superoperators(basis), "D2", rates)


@pytest.mark.parametrize(("component", "f"), [(0, 1), (1, 2)])
def test_doppler_emission_of_one_component(vapour, component, f):
    """Component F: the Gaussians of the lines F' -> F only, at Steck's centres and strengths."""
    basis, _, rates, _ = vapour
    detuning = np.linspace(*EMISSION_GRID)
    weight = np.full(detuning.size, detuning[1] - detuning[0])
    weight[[0, -1]] /= 2
    grid = trapping.Spectrum(detuning, np.zeros(detuning.size), weight)
    got = trapping.doppler_emission(grid, basis, "D2", rates, component)
    want = _reference_emission(
        detuning, weight, float(rates.doppler_width) / (2 * math.pi), (f,)
    )
    # one component normalised alone: its weights, and their error, are 1 / p_th,F larger
    np.testing.assert_allclose(
        got, want, rtol=0, atol=EMISSION_ATOL / THERMAL_SHARES[f]
    )


def _component_operators(radius):
    """F = 1 and F = 2 Gaussian-line operators of the working cell on the given nodes."""
    return tuple(
        trapping.cylinder_operator(
            radius, CELL_RADIUS, *_gaussian_line(depth / CELL_RADIUS)
        )
        for depth in COMPONENT_DEPTHS
    )


def _component_sources(radius):
    """Gaussian sources through the F = 1 and F = 2 lines, (2, n)."""
    shape = np.exp(-2 * radius**2 / (SOURCE_WIDTH * CELL_RADIUS) ** 2)
    return np.array([peak * shape for peak in COMPONENT_SOURCES])


@pytest.fixture(scope="module")
def component_cell():
    """Radius, the two operators, the sources and Rb87 D2's transfer C of the component checks."""
    radius = radial_grid(RADIAL_NODES, CELL_RADIUS).r
    transfer = component_transfer(build_basis("Rb87", ("D2",), "hyperfine"), "D2")
    return radius, _component_operators(radius), _component_sources(radius), transfer


def test_uncoupled_component_solve_is_holstein(component_cell):
    """C = identity (no branching to the other F): each component is holstein_solve."""
    _, operators, sources, _ = component_cell
    got = trapping.component_holstein_solve(operators, sources, np.eye(2))
    for excited, operator, source in zip(got, operators, sources, strict=True):
        np.testing.assert_allclose(
            excited, trapping.holstein_solve(operator, source), rtol=COMPONENT_RTOL
        )


def test_component_solve_conserves_photons(component_cell):
    """Escape on both components = both sources: sum_F (area escape_F) . e_F = sum_G area . s_G."""
    _, operators, sources, transfer = component_cell
    excited = trapping.component_holstein_solve(operators, sources, transfer)
    escaped = sum(
        (op.area * op.escape) @ e for op, e in zip(operators, excited, strict=True)
    )
    emitted = operators[0].area @ sources.sum(axis=0)
    assert escaped == pytest.approx(emitted, rel=COMPONENT_RTOL)


def test_lossy_component_solve_balances_photons(component_cell):
    """Sources = escape + loss: sum_G area . s_G = sum_F (area escape_F) . e_F + area . ((1 / w - 1) sum_F e_F)."""
    radius, operators, sources, transfer = component_cell
    survival = 1 - (1 - SURVIVAL_EDGE) * radius / CELL_RADIUS
    excited = trapping.component_holstein_solve(operators, sources, transfer, survival)
    area = operators[0].area
    escaped = sum(
        (op.area * op.escape) @ e for op, e in zip(operators, excited, strict=True)
    )
    lost = area @ ((1 / survival - 1) * excited.sum(axis=0))
    assert escaped + lost == pytest.approx(
        area @ sources.sum(axis=0), rel=COMPONENT_RTOL
    )


def test_identical_components_are_one_line(component_cell):
    """Both components on one operator: e_1 + e_2 is holstein_solve of s_1 + s_2."""
    _, operators, sources, transfer = component_cell
    excited = trapping.component_holstein_solve(
        (operators[1], operators[1]), sources, transfer
    )
    np.testing.assert_allclose(
        excited.sum(axis=0),
        trapping.holstein_solve(operators[1], sources.sum(axis=0)),
        rtol=COMPONENT_RTOL,
    )


def test_rescattering_gain_rows_sum_to_one_when_all_light_is_rescattered(
    component_cell,
):
    """All absorbed light comes from re-emitted trapping uptake: the shares of each absorption rate add to 1."""
    radius, operators, _, transfer = component_cell
    decay_rate = RB87.lines["D2"].decay_rate
    pumped = np.random.default_rng(0).uniform(0.5, 1.5, (2, radius.size))
    survival = 1 - (1 - SURVIVAL_EDGE) * radius / CELL_RADIUS
    emission = survival * (transfer.T @ pumped) / decay_rate
    absorbed = decay_rate * np.array(
        [trapping.reabsorbed(op, e) for op, e in zip(operators, emission, strict=True)]
    )
    gain = trapping.rescattering_gain(
        operators,
        transfer,
        pumped,
        np.broadcast_to(survival, pumped.shape),
        absorbed,
    )
    np.testing.assert_allclose(gain.sum(axis=1), 1.0, rtol=ROW_SUM_RTOL)


@pytest.mark.parametrize("survival", (None, SURVIVAL))
def test_single_annulus_component_solve_is_the_rate_equations(component_cell, survival):
    """One annulus, M_G = 1 - g_G: Gamma e_F = Gamma sum_G C[G, F] (s_G + (1 - g_G) e_G).

    Each component decays at g_G Gamma (effective-rate model, Huennekens & Gallagher,
    Phys. Rev. A 27, 1851 (1983), eq. 5, https://doi.org/10.1103/PhysRevA.27.1851), and the
    excitation it leaves branches by C; the 2 x 2 system solved by hand (Cramer).
    With a survival w, C -> w C.
    """
    *_, transfer = component_cell
    weight = 1.0 if survival is None else survival
    operators = _component_operators(np.array([CELL_RADIUS / 2]))
    q1, q2 = (1 - float(op.escape[0]) for op in operators)
    s1, s2 = COMPONENT_SOURCES
    (c11, c12), (c21, c22) = weight * transfer
    rhs1, rhs2 = c11 * s1 + c21 * s2, c12 * s1 + c22 * s2
    det = (1 - c11 * q1) * (1 - c22 * q2) - c21 * q2 * c12 * q1
    want1 = (rhs1 * (1 - c22 * q2) + c21 * q2 * rhs2) / det
    want2 = ((1 - c11 * q1) * rhs2 + c12 * q1 * rhs1) / det
    got = trapping.component_holstein_solve(
        operators,
        np.array([[s1], [s2]]),
        transfer,
        None if survival is None else np.array([survival]),
    )
    assert float(got[0, 0]) == pytest.approx(want1, rel=COMPONENT_RTOL)
    assert float(got[1, 0]) == pytest.approx(want2, rel=COMPONENT_RTOL)


def test_component_solve_rejects_mismatched_inputs(component_cell):
    """Operators on other annuli, sources of the wrong shape, a transfer of the wrong size, a survival of the wrong size."""
    radius, operators, sources, transfer = component_cell
    other = _component_operators(radius[: RADIAL_NODES // 2])[1]
    for args in (
        ((operators[0], other), sources, transfer),
        (operators, sources[:, :-1], transfer),
        (operators, sources, np.eye(3)),
        (operators, sources, transfer, np.ones(RADIAL_NODES - 1)),
    ):
        with pytest.raises(ValueError, match="same annuli"):
            trapping.component_holstein_solve(*args)


@pytest.fixture(scope="module")
def mixed_component_cell():
    """Radius, the D2 and D1 component operators, sources and transfers of the mixed checks."""
    radius = radial_grid(RADIAL_NODES, CELL_RADIUS).r
    d1 = tuple(
        trapping.cylinder_operator(
            radius,
            CELL_RADIUS,
            *_gaussian_line(MIXING_DEPTHS[1] * THERMAL_SHARES[f] / CELL_RADIUS),
        )
        for f in (1, 2)
    )
    sources = _component_sources(radius)
    transfers = tuple(
        component_transfer(build_basis("Rb87", (line,), "hyperfine"), line)
        for line in ("D2", "D1")
    )
    shares = (np.array(MIXED_SHARES), np.array(MIXED_SHARES))
    return (
        radius,
        (_component_operators(radius), d1),
        (sources, MIXED_D1_SOURCE * sources),
        transfers,
        shares,
    )


def test_unmixed_component_solve_is_component_solve(mixed_component_cell):
    """Mixing rates 0: each line is component_holstein_solve of its own components."""
    _, operators, sources, transfers, shares = mixed_component_cell
    got = trapping.mixed_component_solve(
        operators, sources, transfers, shares, MIXING_DECAY, (0.0, 0.0)
    )
    for excited, line, source, transfer in zip(
        got, operators, sources, transfers, strict=True
    ):
        np.testing.assert_allclose(
            excited,
            trapping.component_holstein_solve(line, source, transfer),
            rtol=MIXED_RTOL,
        )


def test_one_component_lines_are_the_mixed_solve(mixing_cell):
    """One component per line, C = [[1]], beta = [1]: mixed_holstein_solve."""
    _, operators, sources = mixing_cell
    want = trapping.mixed_holstein_solve(
        operators, sources, MIXING_DECAY, _working_mixing()
    )
    got = trapping.mixed_component_solve(
        tuple((operator,) for operator in operators),
        tuple(source[None] for source in sources),
        (np.eye(1), np.eye(1)),
        (np.ones(1), np.ones(1)),
        MIXING_DECAY,
        _working_mixing(),
    )
    for excited, reference in zip(got, want, strict=True):
        np.testing.assert_allclose(excited[0], reference, rtol=MIXED_RTOL)


def test_mixed_component_solve_conserves_photons(mixed_component_cell):
    """Escape on all components of both lines = both lines' sources, sum Gamma area."""
    _, operators, sources, transfers, shares = mixed_component_cell
    excited = trapping.mixed_component_solve(
        operators, sources, transfers, shares, MIXING_DECAY, _working_mixing()
    )
    escaped = sum(
        decay * sum((op.area * op.escape) @ e for op, e in zip(line, ex, strict=True))
        for decay, line, ex in zip(MIXING_DECAY, operators, excited, strict=True)
    )
    emitted = sum(
        decay * line[0].area @ source.sum(axis=0)
        for decay, line, source in zip(MIXING_DECAY, operators, sources, strict=True)
    )
    assert escaped == pytest.approx(emitted, rel=MIXED_RTOL)


def test_strong_mixed_component_solve_is_detailed_balance(mixed_component_cell):
    """Mixing rates -> infinity: sum_F e_D1,F / sum_F e_D2,F = down / up in every annulus."""
    _, operators, sources, transfers, shares = mixed_component_cell
    down, up = _working_mixing()
    upper, lower = trapping.mixed_component_solve(
        operators,
        sources,
        transfers,
        shares,
        MIXING_DECAY,
        (STRONG_MIXING * down, STRONG_MIXING * up),
    )
    np.testing.assert_allclose(
        lower.sum(axis=0) / upper.sum(axis=0), down / up, rtol=STRONG_MIXED_RTOL
    )


def test_thin_mixed_component_solve_splits_as_the_shares(mixed_component_cell):
    """Optically thin, one line sourced: the other line's e_F / sum_F e_F = (C^T beta)_F.

    With the reabsorption M -> 0, (Gamma_l + k_l) n_l,G = k_l' beta_l,G sum_G' n_l',G' for
    the unsourced line l, so n_l is proportional to beta_l and e_l = C_l^T n_l splits as
    C_l^T beta_l in every annulus.
    """
    radius, _, sources, transfers, _ = mixed_component_cell
    thin = THIN_DEPTH_FACTOR
    operators = (
        tuple(
            trapping.cylinder_operator(
                radius, CELL_RADIUS, *_gaussian_line(thin * depth / CELL_RADIUS)
            )
            for depth in COMPONENT_DEPTHS
        ),
        tuple(
            trapping.cylinder_operator(
                radius,
                CELL_RADIUS,
                *_gaussian_line(
                    thin * MIXING_DEPTHS[1] * THERMAL_SHARES[f] / CELL_RADIUS
                ),
            )
            for f in (1, 2)
        ),
    )
    shares = (np.array(MIXED_SHARES), np.array(MIXED_D1_TEST_SHARES))
    # the fixture sources at the axis, uniform in r: the Gaussian ones fall to exp(-50) at the
    # wall, where the 1e-9 quadrature noise of P outweighs the collisional n_l
    flat = tuple(
        np.repeat(source[:, :1], source.shape[1], axis=1) for source in sources
    )
    zeros = np.zeros_like(flat[0])
    for level, driven in ((1, (flat[0], zeros)), (0, (zeros, flat[1]))):
        excited = trapping.mixed_component_solve(
            operators, driven, transfers, shares, MIXING_DECAY, _working_mixing()
        )[level]
        split = excited / excited.sum(axis=0)
        np.testing.assert_allclose(
            split,
            np.broadcast_to(
                (transfers[level].T @ shares[level])[:, None], excited.shape
            ),
            rtol=THIN_SHARES_RTOL,
        )


def test_mixed_component_solve_rejects_mismatched_inputs(mixed_component_cell):
    """Operators on other annuli, sources, transfers or shares of the wrong shape."""
    radius, operators, sources, transfers, shares = mixed_component_cell
    other = _component_operators(radius[: RADIAL_NODES // 2])
    for args in (
        ((operators[0], other), sources, transfers, shares),
        (operators, (sources[0][:, :-1], sources[1]), transfers, shares),
        (operators, sources, (transfers[0], np.eye(3)), shares),
        (operators, sources, transfers, (shares[0], np.ones(3) / 3)),
    ):
        with pytest.raises(ValueError, match="same annuli"):
            trapping.mixed_component_solve(*args, MIXING_DECAY, (0.0, 0.0))
