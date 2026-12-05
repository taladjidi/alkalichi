"""Tier-1 two-beam chi table: one-beam limits, the V-system closed form, poles vs direct."""

from math import pi

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import native
from alkalichi.basis import build_basis
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.pumping import TWO_BEAM_LINES, TWO_BEAM_REFERENCES
from alkalichi.steady import Drive
from alkalichi.susceptibility import (
    Rates,
    chi_prefactor,
    collision_rates,
    core_detuning,
    rabi_frequency,
)
from alkalichi.table import build_chi_table
from alkalichi.two_beam_chi import (
    TwoBeamChiTable,
    bicubic,
    build_two_beam_chi_table,
    cubic_stencil,
    interpolate_two_beam_chi,
    lattice_axis,
)
from conftest import (
    GAMMA_SELF_RATIO,
    OWNER_TEMPERATURE as TEMPERATURE,
    OWNER_WAIST as FLUID_WAIST,
)

FLUID_DETUNING = -8e9  # Hz from F2_F3p; owner 2026-12-04
DEFECT_DETUNING = 2e9  # Hz from D1 F=2 -> F'=2, as tests/test_two_beam.py
N_VELOCITY = 17  # default_velocity_points of both lines at this cell (measured)
POINTS_PER_DECADE = 1  # small grid: 3 x 5 positive nodes
FLUID_RANGE = (1e4, 1e6)  # W/m^2; up to the 6.0e5 W/m^2 fluid peak
DEFECT_RANGE = (1e3, 1e7)  # W/m^2; up to the 2.5e7 W/m^2 defect peak's decade
ONE_LINE_BASES = {"D2": ("D2",), "D1": ("D1",)}
ONE_BEAM_RTOL = 1e-11  # relative; edge (direct, crossed sector) vs one-beam pole table (measured 1.8e-13)
POLES_RTOL = (
    1e-11  # of max|chi - chi(0)|; pole rays vs direct interior (measured 7.5e-13)
)
CLOSED_FORM_RTOL = 1e-10  # relative, as tests/test_two_beam.py (measured max 3.6e-16)
V_PUMP_DETUNING = -2.0  # Delta_D2 / Gamma_D2
V_TWO_PHOTON = 0.3  # (Delta_D1 - Delta_D2) / Gamma_D1
V_N_VELOCITY = 3  # smallest mesh; Doppler width 0 makes every class the same
# W/m^2; unit dipoles at the real reduced dipole: saturation s from ~1e-9 (the weak node) to ~10
V_RANGE = (1e-8, 1e3)
WEAK_BEAM_RTOL = 1e-9  # relative; first V interior node (one beam at V_RANGE[0]) vs the closed forms, error O(s) (measured 9.9e-11)
# of max |chi|; bicubic of a table quadratic in log I (measured 3.0e-16)
QUADRATIC_RTOL = 1e-14
QUADRATIC_GRID = (4, 7)  # positive nodes per axis of the synthetic table
# chi at I = 0, then c0 + c1 u + c2 u^2 above I_min, u = p log10(I / I_min)
QUADRATIC_COEFFICIENTS = {
    "D2": (0.3 + 1j, 1.0, -0.2j, 0.05),
    "D1": (2.0, -1.0 + 0.5j, 0.1, -0.02j),
}
GRADIENT_RTOL = 1e-13  # jax.grad vs the closed-form derivative (measured 7.2e-16)
QUADRATIC_SEED = 20261204  # off-node probe intensities
QUADRATIC_PROBES = 16  # log-uniform probes per axis between I_min and the last node
NODE_RTOL = 1e-14  # interpolate_two_beam_chi at the nodes (log10 rounding of u; measured 5.8e-16)
CATMULL_ROM_POINTS_PER_DECADE = 2  # 7 positive nodes on [1, 1e3], 6 cells
CATMULL_ROM_SEED = 20261205  # off-node probes of the Hermite check
CATMULL_ROM_PROBES = 20  # probes of u in (0, 6), across all cells
CATMULL_ROM_RTOL = 3e-13  # relative; stencil value vs cubic Hermite (measured 2.9e-15)
C1_STEP = 1e-9  # relative offset of the two one-sided gradients at a node
C1_RTOL = 3e-7  # relative; gradient jump across an interior node (measured 3.3e-9)


@pytest.fixture(scope="module")
def poles():
    """Small pole table at the owner's operating point."""
    if not native.available():
        pytest.skip("native extension not built")
    return build_two_beam_chi_table(
        TEMPERATURE,
        FLUID_WAIST,
        FLUID_DETUNING,
        DEFECT_DETUNING,
        fluid_range=FLUID_RANGE,
        defect_range=DEFECT_RANGE,
        points_per_decade=POINTS_PER_DECADE,
        n_velocity=N_VELOCITY,
        method="poles",
    )


@pytest.mark.parametrize("line", TWO_BEAM_LINES)
def test_each_beam_alone_matches_one_beam_table(poles, line):
    """Chi of a beam with the other off equals build_chi_table of its line, chi(0) included."""
    axis = poles.fluid_intensities if line == "D2" else poles.defect_intensities
    alone = poles.chi[line][1:, 0] if line == "D2" else poles.chi[line][0, 1:]
    one = build_chi_table(
        TEMPERATURE,
        FLUID_WAIST,
        poles.detuning[line],
        basis=build_basis("Rb87", ONE_LINE_BASES[line], "zeeman"),
        detuning_reference=TWO_BEAM_REFERENCES[line],
        intensity_min=axis[1],
        intensity_max=axis[-1],
        points_per_decade=POINTS_PER_DECADE,
        n_velocity=N_VELOCITY,
    )
    assert np.max(np.abs(alone - one.chi) / np.abs(one.chi)) <= ONE_BEAM_RTOL
    zero = poles.chi[line][0, 0]
    assert abs(zero - one.chi_zero) <= ONE_BEAM_RTOL * abs(one.chi_zero)


def test_pole_rays_match_direct_solves(poles):
    """Every interior node of the pole rays equals the direct JAX solve of both fields."""
    direct = build_two_beam_chi_table(
        TEMPERATURE,
        FLUID_WAIST,
        FLUID_DETUNING,
        DEFECT_DETUNING,
        fluid_range=FLUID_RANGE,
        defect_range=DEFECT_RANGE,
        points_per_decade=POINTS_PER_DECADE,
        n_velocity=N_VELOCITY,
        method="direct",
    )
    for line in TWO_BEAM_LINES:
        swing = np.max(np.abs(direct.chi[line] - direct.chi[line][0, 0]))
        error = np.max(np.abs(poles.chi[line] - direct.chi[line]))
        assert error <= POLES_RTOL * swing


def _v_probe(rabi_pump, *, gamma, gamma_self, delta, probe, pump):
    """Readout per unit Omega of the probe line in the V system pumped on the other line.

    The pump alone gives the two-level state P = 1 - rho_pp, C = rho_pg; to first order in the
    probe, rho_qg (g_q - i Delta_q + Omega^2 / (4 d)) = (Omega_q / 2) (i P + Omega C* / (2 d)),
    d = (Gamma_q + Gamma_p + Gamma_self,q + Gamma_self,p) / 2 - i (Delta_q - Delta_p)
    (tests/test_two_beam.py, test_weak_d1_probe_of_d2_pumped_v_system).
    """
    half = {line: (gamma[line] + gamma_self[line]) / 2 for line in (probe, pump)}
    saturation = (
        rabi_pump**2 * half[pump] / (gamma[pump] * (half[pump] ** 2 + delta[pump] ** 2))
    )
    coherence = 0.5j * rabi_pump / (1 + saturation) / (half[pump] - 1j * delta[pump])
    d = (gamma[probe] + gamma[pump] + gamma_self[probe] + gamma_self[pump]) / 2 - 1j * (
        delta[probe] - delta[pump]
    )
    population = saturation / (2 * (1 + saturation))
    return (
        0.5
        * (1j * (1 - population) + rabi_pump * np.conj(coherence) / (2 * d))
        / (half[probe] - 1j * delta[probe] + rabi_pump**2 / (4 * d))
    )


def _v_pumped(rabi, *, gamma, gamma_self, delta, line):
    """Two-level readout per unit Omega of the driven line: rho_eg / Omega."""
    half = (gamma[line] + gamma_self[line]) / 2
    saturation = rabi**2 * half / (gamma[line] * (half**2 + delta[line] ** 2))
    return 0.5j / (1 + saturation) / (half - 1j * delta[line])


@pytest.fixture(scope="module")
def v_system(v_basis):
    """V-system table without Doppler (Gamma_t = R_SE = 0, Gamma_self = GAMMA_SELF_RATIO Gamma)."""
    if not native.available():
        pytest.skip("native extension not built")
    basis = v_basis
    gamma = {line: float(basis.decay_rate[line]) for line in TWO_BEAM_LINES}
    gamma_self = {line: GAMMA_SELF_RATIO * gamma[line] for line in TWO_BEAM_LINES}
    delta = {"D2": V_PUMP_DETUNING * gamma["D2"]}
    delta["D1"] = delta["D2"] + V_TWO_PHOTON * gamma["D1"]
    lab = {
        line: (
            delta[line] - float(core_detuning(basis, 0.0, TWO_BEAM_REFERENCES[line]))
        )
        / (2 * pi)
        for line in TWO_BEAM_LINES
    }
    real = {
        line: collision_rates(basis, line, TEMPERATURE, FLUID_WAIST)
        for line in TWO_BEAM_LINES
    }
    rates = {
        line: Rates(real[line].density, gamma_self[line], 0.0, 0.0, 0.0)
        for line in TWO_BEAM_LINES
    }
    table = build_two_beam_chi_table(
        TEMPERATURE,
        FLUID_WAIST,
        lab["D2"],
        lab["D1"],
        basis=basis,
        rates=rates,
        fluid_range=V_RANGE,
        defect_range=V_RANGE,
        points_per_decade=POINTS_PER_DECADE,
        n_velocity=V_N_VELOCITY,
    )
    common = {"gamma": gamma, "gamma_self": gamma_self, "delta": delta}
    return table, basis, rates, common


@pytest.mark.parametrize(("node", "rtol"), [(0, CLOSED_FORM_RTOL), (1, WEAK_BEAM_RTOL)])
def test_v_system_matches_closed_forms(v_system, node, rtol):
    """Each beam with the other off (node 0) or at V_RANGE[0] (node 1) obeys the V closed forms.

    The beam's own line is the two-level pump, the other line the V-system probe. Node 1 is
    the first interior row and column, from the pole rays: its error is the O(s) of the weak
    beam, s ~ 1e-9.
    """
    table, basis, rates, common = v_system
    weight = float(np.sum(doppler_mesh(V_N_VELOCITY)[1]))
    edges = {"D2": table.chi["D2"][:, node], "D1": table.chi["D1"][node, :]}
    probes = {"D2": table.chi["D2"][node, :], "D1": table.chi["D1"][:, node]}
    axes = {"D2": table.fluid_intensities, "D1": table.defect_intensities}
    for line, other in zip(TWO_BEAM_LINES, TWO_BEAM_LINES[::-1], strict=True):
        scale = weight * float(
            chi_prefactor(rates[line].density, basis.reduced_dipole[line])
        )
        pump = np.asarray(rabi_frequency(axes[line], basis.reduced_dipole[line]))
        pumped = _v_pumped(pump, line=line, **common)
        assert np.max(np.abs(edges[line] / scale - pumped) / np.abs(pumped)) <= rtol
        probe = _v_probe(
            np.asarray(rabi_frequency(axes[other], basis.reduced_dipole[other])),
            probe=line,
            pump=other,
            **common,
        )
        assert np.max(np.abs(probes[line] / scale - probe) / np.abs(probe)) <= rtol


def test_lattice_axis_closed_form():
    """Nodes I_min 10^(k / p) up to the first one >= I_max, after an exact 0."""
    nodes = lattice_axis(1e1, 3e7, 2)
    expected = 1e1 * 10.0 ** (np.arange(14) / 2)  # ceil(2 log10(3e6)) = 13 steps
    np.testing.assert_allclose(nodes[1:], expected, rtol=1e-15)
    assert nodes[0] == 0.0
    assert (
        lattice_axis(1e2, 1e6, 4).size == 18
    )  # an exact 4 decades: 16 steps, no extra node
    with pytest.raises(ValueError, match="cubic"):
        lattice_axis(1e2, 1e3, 1)  # two positive nodes


def test_interpolation_at_nodes_zero_and_clamp(poles):
    """Nodes and the clamp above the grid give the node values to rounding, I = 0 chi(0) exactly."""
    fluid, defect = np.meshgrid(
        poles.fluid_intensities, poles.defect_intensities, indexing="ij"
    )
    at_nodes = interpolate_two_beam_chi(poles, fluid, defect)
    clamped = interpolate_two_beam_chi(poles, 10 * fluid[-1, -1], 10 * defect[-1, -1])
    for line in TWO_BEAM_LINES:
        np.testing.assert_allclose(at_nodes[line], poles.chi[line], rtol=NODE_RTOL)
        assert at_nodes[line][0, 0] == poles.chi[line][0, 0]
        np.testing.assert_allclose(
            clamped[line], poles.chi[line][-1, -1], rtol=NODE_RTOL
        )


def _quadratic(intensity, nodes, coefficients):
    """Linear in I from chi(0) to c0 on [0, nodes[1]], c0 + c1 u + c2 u^2 above, clamped."""
    zero, c0, c1, c2 = coefficients
    u = POINTS_PER_DECADE * np.log10(np.clip(intensity, nodes[1], nodes[-1]) / nodes[1])
    below = zero + (c0 - zero) * intensity / nodes[1]
    return np.where(intensity < nodes[1], below, c0 + c1 * u + c2 * u**2)


def _quadratic_table() -> TwoBeamChiTable:
    """TwoBeamChiTable of chi = _quadratic(I_f) _quadratic(I_d), both lines' coefficients swapped."""
    axes = tuple(
        lattice_axis(1.0, 10.0 ** (n - 1), POINTS_PER_DECADE) for n in QUADRATIC_GRID
    )
    first, second = QUADRATIC_COEFFICIENTS.values()
    chi = {
        "D2": np.outer(
            _quadratic(axes[0], axes[0], first), _quadratic(axes[1], axes[1], second)
        ),
        "D1": np.outer(
            _quadratic(axes[0], axes[0], second), _quadratic(axes[1], axes[1], first)
        ),
    }
    return TwoBeamChiTable(
        fluid_intensities=axes[0],
        defect_intensities=axes[1],
        chi=chi,
        wavelength={},
        detuning={},
        isotope="Rb87",
        resolution="zeeman",
        temperature=TEMPERATURE,
        fluid_waist=FLUID_WAIST,
        n_velocity=N_VELOCITY,
        solver="float64",
        method="direct",
        points_per_decade=POINTS_PER_DECADE,
    )


def _real_chi(table, nodes, defect, intensity):
    """Real part of the table's D2 chi, bicubic in log I on the nodes' two axes, at (intensity, defect)."""
    stencils = (
        cubic_stencil(nodes[0], POINTS_PER_DECADE, intensity),
        cubic_stencil(nodes[1], POINTS_PER_DECADE, defect),
    )
    return bicubic(table.chi["D2"], *stencils).real


def test_bicubic_closed_form_between_nodes_below_and_above():
    """A table quadratic in log I on each axis is reproduced off the nodes, in all three branches.

    Catmull-Rom with quadratic end ghosts is exact for quadratics in u: between nodes (end
    cells included), linear in I on [0, I_min], clamped above; the (n, 1) and (m,) inputs
    broadcast; jax.grad matches the closed-form derivative.
    """
    table = _quadratic_table()
    nodes = (table.fluid_intensities, table.defect_intensities)
    rng = np.random.default_rng(QUADRATIC_SEED)
    probes = [
        np.concatenate(
            [
                [0.0, axis[1] / 3],  # the [0, I_min] branch
                np.exp(
                    rng.uniform(np.log(axis[1]), np.log(axis[-1]), QUADRATIC_PROBES)
                ),
                [3 * axis[-1]],  # clamped
            ]
        )
        for axis in nodes
    ]
    got = interpolate_two_beam_chi(table, probes[0][:, None], probes[1])
    first, second = QUADRATIC_COEFFICIENTS.values()
    expected = {
        "D2": np.outer(
            _quadratic(probes[0], nodes[0], first),
            _quadratic(probes[1], nodes[1], second),
        ),
        "D1": np.outer(
            _quadratic(probes[0], nodes[0], second),
            _quadratic(probes[1], nodes[1], first),
        ),
    }
    for line in TWO_BEAM_LINES:
        assert got[line].shape == (probes[0].size, probes[1].size)
        error = np.max(np.abs(got[line] - expected[line]))
        assert error <= QUADRATIC_RTOL * np.max(np.abs(expected[line]))
    fluid, defect = probes[0][2], probes[1][2]

    # d/dI of c0 + c1 u + c2 u^2 with u = p log10(I / I_min)
    _, _, c1, c2 = first
    u = POINTS_PER_DECADE * np.log10(fluid / nodes[0][1])
    slope = (c1 + 2 * c2 * u) * POINTS_PER_DECADE / (fluid * np.log(10.0))
    exact = (slope * _quadratic(defect, nodes[1], second)).real
    assert abs(
        float(jax.grad(lambda x: _real_chi(table, nodes, defect, x))(fluid)) - exact
    ) <= GRADIENT_RTOL * abs(exact)


def _stencil_value(intensity, nodes, p, v):
    """Interpolated value of the padded-row vector v at intensity."""
    row, weights = cubic_stencil(nodes, p, intensity)
    return weights @ v[row + jnp.arange(4)]


def _hermite(t, a, b, c, d):
    """Cubic Hermite on [b, c] with Catmull-Rom tangents (c - a) / 2 and (d - b) / 2."""
    return (
        (2 * t**3 - 3 * t**2 + 1) * b
        + (t**3 - 2 * t**2 + t) * (c - a) / 2
        + (-2 * t**3 + 3 * t**2) * c
        + (t**3 - t**2) * (d - b) / 2
    )


def test_stencil_is_catmull_rom_and_c1_at_nodes():
    """The stencil is the Catmull-Rom Hermite cubic, C1 at the nodes; Lagrange weights are not.

    Both pass the quadratic test; only Catmull-Rom has matching one-sided slopes at a node.
    """
    p = CATMULL_ROM_POINTS_PER_DECADE
    nodes = lattice_axis(1.0, 1e3, p)
    v = np.tanh(np.linspace(-2, 2, nodes.size + 2))
    rng = np.random.default_rng(CATMULL_ROM_SEED)
    u = rng.uniform(0, p * np.log10(nodes[-1] / nodes[1]), CATMULL_ROM_PROBES)
    for intensity, u_i in zip(nodes[1] * 10 ** (u / p), u, strict=True):
        cell = int(u_i)
        expected = _hermite(u_i - cell, *v[cell + 1 : cell + 5])
        got = float(_stencil_value(intensity, nodes, p, v))
        assert abs(got - expected) <= CATMULL_ROM_RTOL * abs(expected)
    slope = jax.grad(lambda i: _stencil_value(i, nodes, p, v))
    for node in nodes[2:-1]:
        below = float(slope(node * (1 - C1_STEP)))
        above = float(slope(node * (1 + C1_STEP)))
        assert abs(above - below) <= C1_RTOL * abs(above)


@pytest.mark.parametrize("bad", [-1.0, np.nan])
def test_interpolation_rejects_negative_and_nan(bad):
    """A negative or NaN intensity on either axis raises ValueError."""
    table = _quadratic_table()
    with pytest.raises(ValueError, match=">= 0"):
        interpolate_two_beam_chi(table, bad, 0.0)
    with pytest.raises(ValueError, match=">= 0"):
        interpolate_two_beam_chi(table, 0.0, bad)


def test_ray_with_a_zero_component_raises():
    """A ray off the interior (one Omega = 0) does not share the pattern: ValueError."""
    if not native.available():
        pytest.skip("native extension not built")
    basis = build_basis("Rb87", ("D1", "D2"), "zeeman")
    sup = build_superoperators(basis, polarisation={"D2": "x", "D1": "y"})
    widths = {"D2": 1.0, "D1": 1.0}
    drives = [Drive("D2", 0.0, 1.0, 0.0), Drive("D1", 0.0, 1.0, 0.0)]
    structure = native.ray_structure(sup, drives, widths)
    drives[1] = Drive("D1", 0.0, 0.0, 0.0)
    theta = np.zeros((1, native.N_TERMS))
    with pytest.raises(ValueError, match="pattern"):
        native.ray_sums(sup, drives, widths, structure, theta, np.ones(1), np.ones(1))


def test_poles_with_trapping_raise():
    """The pole method with radiation trapping raises ValueError (no pole term carries it)."""
    if not native.available():
        pytest.skip("native extension not built")
    basis = build_basis("Rb87", ("D1", "D2"), "zeeman")
    rates = {
        line: collision_rates(basis, line, TEMPERATURE, FLUID_WAIST)._replace(
            trapping=1.0
        )
        for line in TWO_BEAM_LINES
    }
    with pytest.raises(ValueError, match="trapping"):
        build_two_beam_chi_table(
            TEMPERATURE,
            FLUID_WAIST,
            FLUID_DETUNING,
            DEFECT_DETUNING,
            basis=basis,
            rates=rates,
            fluid_range=FLUID_RANGE,
            defect_range=DEFECT_RANGE,
            points_per_decade=POINTS_PER_DECADE,
            n_velocity=N_VELOCITY,
            method="poles",
        )
