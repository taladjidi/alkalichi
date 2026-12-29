"""Two-beam pumping table and transport: one-beam limits, rate equations, bilinear nodes."""

import dataclasses
import functools
import math
import types
import warnings
from unittest.mock import Mock, patch

import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import (
    cuda,
    disk_cache,
    doppler,
    metal,
    native,
    nonlocal_chi,
    pumping,
    slab as slab_module,
)
from alkalichi.ballistic import plane_grid, radial_grid
from alkalichi.basis import build_basis
from alkalichi.constants import CELL_RADIUS, RB87, SPIN_EXCHANGE_CROSS_SECTION
from alkalichi.liouvillian import build_superoperators
from alkalichi.nonlocal_chi import (
    SOLVE_TOLERANCE as CHI_TOLERANCE,
    _default_method,
    chi_map,
    chi_maps,
    default_transport,
    nonlocal_medium,
    two_beam_medium,
)
from alkalichi.pumping import (
    TWO_BEAM_LINES,
    TWO_BEAM_POLARISATION,
    TWO_BEAM_REFERENCES,
    WAIST_FOR_RATES,
    build_pumping_table,
    build_two_beam_table,
    build_two_beam_trapped_table,
    ground_block_indices,
    interpolate_grid,
    interpolate_rows,
    interpolation_weights,
    two_beam_pumping,
)
from alkalichi.slab import (
    SLAB_LIBRARIES,
    TWO_BEAM_HISTORY,
    Transport,
    _intensity_sum,
)
from alkalichi.steady import Drive, assemble_drives, steady_state
from alkalichi.susceptibility import (
    Rates,
    chi_prefactor,
    collision_rates,
    core_detuning,
    rabi_frequency,
    velocity_class_drives,
)
from alkalichi.table import doppler_tolerance
from conftest import (
    CHI_SLACK,
    DEFECT_DETUNING,
    FLUID_DETUNING,
    LOCAL_RATE,
    OFF_RESONANCE,
    OWNER_TEMPERATURE as TEMPERATURE,
    RETRY_RTOL,
    STALL_MESH,
    WARM_CALL_SHARE,
    InterfaceOnly,
    contrast_error,
    gaussian,
    keep_solve,
    needs_cuda,
    needs_metal,
    needs_native,
    no_memory,
)

NODES = (1e3, 1e6)  # W/m^2; both axes, 1 node per decade
CROSS_SECTION_FACTOR = 2  # sigma_SE scaling of the cache-key test
FIXED_TRAPPING = {
    "D2": 5e7,
    "D1": 1.5e7,
}  # s^-1; near the closed rates at 150 C, -3.6 / +2.5 GHz, 5 W, 60 um defect
CHANGED_RATES = {
    "trapping": 2.0,
    "self_broadening": 1.5,
    "doppler_width": 1.1,
    "ground_relaxation": 3.0,
}  # factor on the rate of both lines in the tier-one comparison
SEEN_SHARE = (
    1e-9  # of chi; least effect of a CHANGED_RATES factor, far above TIER_ONE_RTOL
)
TIER_ONE_VELOCITY = 9  # Doppler nodes; the outer two of N_VELOCITY weigh too little to see the Doppler width
TIER_ONE_RTOL = (
    1e-12  # relative; table against full Liouvillian, 2e-15 measured (M3 Max)
)
FRACTION_RTOL = 1e-14  # relative; chi is linear in the density, rounding only
N_VELOCITY = 3  # Doppler nodes; the limits hold at any count
NEAR_RESONANCE = (-2.5e9, 2e9)  # Hz from F2_F3p and D1_F2_F2p
MESH_DEFECT = (1e3, 3e7)  # W/m^2; up to build_two_beam_table's default top
COLD_STRONG_DEFECT = (
    353.15,
    (3e9, 2e9),
    MESH_DEFECT,
)  # K, Hz, W/m^2; at 3e7 the uniform mesh of 13 is itself off by 3e4 accepted errors
NEAR_UNIFORM_COUNT = (
    15  # uniform mesh at NEAR_RESONANCE, TEMPERATURE; measured 2026-12-22
)
COLD_UNIFORM_COUNT = 13  # uniform mesh at COLD_STRONG_DEFECT; measured 2026-12-22
COLD_REFINED_COUNT = (
    385  # its refinement to MESH_REFINE_RATES convergence; measured 2026-12-22
)
COLD_REFERENCE_COUNT = 769  # one halving finer than COLD_REFINED_COUNT
STRONG_DEFECT_SHARE = (
    1e-5  # of the largest contrast, pumping.MESH_CONTRAST_SHARE's bound
)
CLASS_BYTES_SETTINGS = types.SimpleNamespace(
    fluid_range=(pumping.FLUID_INTENSITY_MIN, pumping.INTENSITY_MAX),
    defect_range=MESH_DEFECT,
    points_per_decade=1,
)  # what _class_bytes reads of the COLD_STRONG_DEFECT table's settings
KEPT_COORDINATES = 10  # n_s of TwoBeamTable on the Zeeman basis
NARROW_RANGE = (1e5, 2e5)  # W/m^2; under half a decade
FINE_VELOCITY = (
    73  # Doppler nodes, 4 times finer than the uniform mesh of 19 at OFF_RESONANCE
)
RADIAL = radial_grid(128, 25e-3)  # m; beyond the cell wall (12.7 mm)
FLUID_BEAM = (5.0, 2.3e-3)  # W, m; owner fluid beam
DEFECT_BEAM = (0.09, 1e-3)  # W, m; a defect wide enough for 128 radial nodes
SOLVE_TOLERANCE = 1e-12  # relative GMRES residual of the one-beam comparison
ONE_BEAM_RTOL = (
    1e-11  # relative to max |chi|; measured 1.5e-14 (D2), 2.6e-15 (D1) (M3 Max)
)
RATE_RABI = [(1e6, 0.0), (0.0, 1e6), (1e6, 1e6)]  # rad/s; (Omega_f, Omega_d), s ~ 1e-6
SLAVING_BOUND_FACTOR = 3  # dimensionless; multiplies (R_SE + Gamma_loc)/Gamma_D1. The leading term -S(0)(K-1)
# of the slaving correction is O((R_SE + Gamma_loc)/Gamma); the 3 is not derived: it is the measured worst
# ratio (about 2.1, D2-only case) plus margin
RATE_RTOL = 1e-7  # relative to max |S - S0|, R_SE = Gamma_loc = 0; O(s) corrections, measured max 1.2e-9 (M3 Max)
RELAXATION_RTOL = 1e-12  # relative; S at Omega = 0 is the relaxation, rounding only
MIXED_FLUID = (1e3, 1e6)  # W/m^2; 5 fluid nodes
MIXED_DEFECT = (1e3, 1e5)  # W/m^2; 4 defect nodes, so a swapped axis cannot pass
CORNER_FLUID = (1e4, 1e5)  # W/m^2; fluid nodes 2, 3 of MIXED_FLUID
CORNER_DEFECT = (1e3, 1e4)  # W/m^2; defect nodes 1, 2 of MIXED_DEFECT
CORNERS = (
    ((2, 1), (1, 1)),
    ((3, 2), (2, 2)),
)  # (MIXED node, CORNER node) of the same (I_f, I_d), off the MIXED diagonal
OFF_NODE = (3e4, 2e3)  # W/m^2; (I_f, I_d) inside the MIXED cell [2, 3] x [1, 2]
EDGE_FLUID = (1e-3, 1e-2)  # W/m^2; a fluid node 1e-3 W/m^2 above the I_f = 0 edge
WEAK_DEFECT = 1.0  # W/m^2; 1e-3 of the first defect node of MIXED_DEFECT
PLANE_HALF_WIDTH = 1e-3  # m; half width of the uniform-beam window
PLANE_POINTS = 8  # pixels per side of that window
UNIFORM_RTOL = 1e-10  # of |chi - chi(0)|; measured 4.2e-14 (D2), 2.8e-15 (D1)
EDGE_RTOL = (
    1e-6  # of the defect's shift of chi_D2; O(I_f) slope change, measured 2.6e-8
)
WEAK_RTOL = 1e-4  # relative; O(I_d) second-order term, measured 3.8e-6
DARK_RTOL = 1e-14  # relative; a dark cell's chi against chi_zero: "native" sums its readout in another order than _chi (float64 rounding), as the one-beam twin in tests/test_nonlocal_chi.py
NATIVE_POINTS = 16  # pixels per side of the native-against-JAX window
NATIVE_FLUID = (
    5e5,
    0.8e-3,
)  # W/m^2, m; peak and 1/e^2 radius of the fluid map, inside MIXED_FLUID
NATIVE_DEFECT = (
    5e4,
    0.3e-3,
    0.4e-3,
)  # W/m^2, m, m; peak, 1/e^2 radius and x offset of the defect map, inside MIXED_DEFECT
MARCH_SLABS = 4  # slabs of the two-beam march: the last starts from a full history
MARCH_DRIFT = (
    0.99  # power ratio of consecutive slabs of that march, as after 1 % absorption
)
NATIVE_WARM = 0.98  # power of the warm slab, as after 2 % absorption
RESTART_ARGUMENTS = slice(
    6, 8
)  # restart and max_restarts among the positional arguments of a library's slab_solve
ZEEMAN_SLOW = 18  # 8 populations + Re, Im of 5 Delta m = 2, 4 same-F coherences
ZEEMAN_KEPT = 10  # one per mirror orbit: 5 populations, Re of the 3 self-mirrored coherences, Re, Im of the (-2, 0) ~ (0, 2) pair
HYPERFINE_SLOW = 2  # F = 1 and F = 2 populations

TABLE = build_two_beam_table(
    TEMPERATURE,
    FLUID_DETUNING,
    DEFECT_DETUNING,
    fluid_range=NODES,
    defect_range=NODES,
    points_per_decade=1,
    n_velocity=N_VELOCITY,
)


def _cell_rates(trapping=None, **kwargs):
    """collision_rates of both lines of the cell (kwargs), with trapping[line] on each line of trapping."""
    pair = build_basis("Rb87", ("D1", "D2"), "zeeman")
    rates = {
        line: collision_rates(pair, line, TEMPERATURE, WAIST_FOR_RATES, **kwargs)
        for line in TWO_BEAM_LINES
    }
    fixed = trapping or {}
    return rates | {
        line: rates[line]._replace(trapping=jnp.asarray(fixed[line])) for line in fixed
    }


def _mixed_table(*, n_velocity=N_VELOCITY, **kwargs):
    """The table of the plane and radial slab comparisons, with extra keywords."""
    return build_two_beam_table(
        TEMPERATURE,
        FLUID_DETUNING,
        DEFECT_DETUNING,
        local_rate=LOCAL_RATE,
        fluid_range=MIXED_FLUID,
        defect_range=MIXED_DEFECT,
        points_per_decade=1,
        n_velocity=n_velocity,
        **kwargs,
    )


MIXED = _mixed_table()
MIXED_TRAPPED = _mixed_table(rates=_cell_rates(FIXED_TRAPPING))


def _one_beam_table(line, rates=None):
    """The one-beam table of line on TABLE's nodes and classes."""
    detuning = FLUID_DETUNING if line == "D2" else DEFECT_DETUNING
    return build_pumping_table(
        TEMPERATURE,
        detuning,
        basis=build_basis("Rb87", (line,), "zeeman"),
        detuning_reference=TWO_BEAM_REFERENCES[line],
        rates=rates,
        intensity_min=NODES[0],
        intensity_max=NODES[1],
        points_per_decade=1,
        n_velocity=N_VELOCITY,
    )


ONE_BEAM = {line: _one_beam_table(line) for line in TWO_BEAM_LINES}


def _radius():
    return np.asarray(RADIAL.radius())[: RADIAL.window_shape()[0]]


@pytest.mark.parametrize("trapped", [False, True])
@pytest.mark.parametrize("line", TWO_BEAM_LINES)
def test_each_beam_alone_is_the_one_beam_map(line, trapped):
    """D2 along x drives populations and Delta m = 2, 4 coherences: the rotated one-beam map, also at a fixed trapping rate of the line."""
    if trapped:
        rates = _cell_rates({line: FIXED_TRAPPING[line]})
        table, lone = _small_table(rates=rates), _one_beam_table(line, rates[line])
    else:
        table, lone = TABLE, ONE_BEAM[line]
    radius = _radius()
    beam = gaussian(radius, *(FLUID_BEAM if line == "D2" else DEFECT_BEAM))
    dark = np.zeros_like(beam)
    maps = (beam, dark) if line == "D2" else (dark, beam)
    transport = Transport(TABLE.speed, TABLE.spin_exchange_rate, CELL_RADIUS)
    chi, _ = chi_maps(
        two_beam_medium(RADIAL, table, transport), *maps, tolerance=SOLVE_TOLERANCE
    )
    expected, _ = chi_map(
        nonlocal_medium(RADIAL, lone, transport),
        beam,
        tolerance=SOLVE_TOLERANCE,
    )
    expected = np.asarray(expected)
    np.testing.assert_allclose(
        np.asarray(chi[line]),
        expected,
        rtol=0,
        atol=ONE_BEAM_RTOL * np.abs(expected).max(),
    )


def test_dark_cell_is_chi_zero():
    transport = Transport(TABLE.speed, TABLE.spin_exchange_rate, CELL_RADIUS)
    medium = two_beam_medium(RADIAL, TABLE, transport)
    dark = np.zeros(RADIAL.window_shape())
    chi, state = chi_maps(medium, dark, dark)
    assert state.residual == 0.0
    for line in TWO_BEAM_LINES:
        np.testing.assert_allclose(
            np.asarray(chi[line]),
            np.full(dark.shape, medium.chi_zero[line]),
            rtol=DARK_RTOL,
            atol=0,
        )


def test_chi_maps_rejects_mismatched_maps():
    transport = Transport(TABLE.speed, TABLE.spin_exchange_rate, CELL_RADIUS)
    medium = two_beam_medium(RADIAL, TABLE, transport)
    dark = np.zeros(RADIAL.window_shape())
    with pytest.raises(ValueError, match="window's shape"):
        chi_maps(medium, dark, dark[:-1])


def _rate_setup():
    basis = build_basis("Rb87", ("D1", "D2"), "hyperfine")
    sup = build_superoperators(basis, polarisation=TWO_BEAM_POLARISATION)
    slow, fast, _ = ground_block_indices(basis, sup)
    rates = {
        line: collision_rates(basis, line, TEMPERATURE, FLUID_BEAM[1])
        for line in TWO_BEAM_LINES
    }
    detuning = np.array(
        [
            float(core_detuning(basis, lab, TWO_BEAM_REFERENCES[line]))
            for line, lab in zip(
                TWO_BEAM_LINES, (FLUID_DETUNING, DEFECT_DETUNING), strict=True
            )
        ]
    )
    kwargs = {
        "sup": sup,
        "self_broadening": jnp.array(
            [rates[line].self_broadening for line in TWO_BEAM_LINES]
        ),
        "trapping": jnp.zeros(2),
        "transit": LOCAL_RATE,
        "ground_relaxation": float(rates["D2"].ground_relaxation),
        "slow": slow,
        "fast": fast,
    }
    return basis, rates, detuning, kwargs


def _rate_equations(basis, rates, detuning, rabi, local_rate):
    """Pumping matrix of the F = 1, 2 populations, each line's rates added.

    Each path g -> e absorbs at R = (Omega d_ge)^2 gamma / (2 (Delta_ge^2 + gamma^2)),
    gamma = (Gamma + Gamma_self) / 2 + Gamma_loc, Delta_ge = Delta - (E_e - E_g); e decays at
    Gamma to b with branching sum_J J_be^2 and leaves at Gamma_loc.
    """
    ground = list(basis.ground)
    pumping = np.zeros((len(ground), len(ground)))
    for k, line in enumerate(TWO_BEAM_LINES):
        decay = basis.decay_rate[line]
        gamma = 0.5 * (decay + float(rates[line].self_broadening)) + local_rate
        branching = sum(jump**2 for jump in basis.decay[line])
        for e in basis.excited[line]:
            for i, g in enumerate(ground):
                offset = detuning[k] - (basis.energy[e] - basis.energy[g])
                coupling = rabi[k] * basis.pi_dipole[line][g, e]
                rate = coupling**2 * gamma / (2 * (offset**2 + gamma**2))
                pumping[i, i] -= rate
                for b, final in enumerate(ground):
                    pumping[b, i] += (
                        decay / (decay + local_rate) * branching[final, e] * rate
                    )
    return pumping


def _pumping_gap(rabi, **overrides):
    """Max |S(Omega) - S(0) - rate equations| / max |rate equations| and S(0)."""
    basis, rates, detuning, kwargs = _rate_setup()
    kwargs = {**kwargs, **overrides}
    rabi = np.array(rabi)
    generator = np.asarray(
        two_beam_pumping(jnp.asarray(rabi), jnp.asarray(detuning), **kwargs).generator
    )
    relaxation = np.asarray(
        two_beam_pumping(jnp.zeros(2), jnp.asarray(detuning), **kwargs).generator
    )
    expected = _rate_equations(basis, rates, detuning, rabi, kwargs["transit"])
    gap = np.abs(generator - relaxation - expected).max() / np.abs(expected).max()
    return gap, relaxation, basis, kwargs


@pytest.mark.parametrize("rabi", RATE_RABI)
def test_weak_hyperfine_pumping_is_the_rate_equations_without_relaxation(rabi):
    gap, _, _, _ = _pumping_gap(rabi, ground_relaxation=0.0, transit=0.0)
    assert gap < RATE_RTOL


@pytest.mark.parametrize("rabi", RATE_RABI)
def test_weak_hyperfine_pumping_is_the_rate_equations(rabi):
    gap, relaxation, basis, kwargs = _pumping_gap(rabi)
    spin_exchange = kwargs["ground_relaxation"]
    bound = (
        SLAVING_BOUND_FACTOR
        * (spin_exchange + LOCAL_RATE)
        / RB87.lines["D1"].decay_rate
    )
    assert gap < bound
    thermal = basis.rho_thermal[basis.ground]
    closed = spin_exchange * (
        np.outer(thermal, np.ones(2)) - np.eye(2)
    ) - LOCAL_RATE * np.eye(2)
    np.testing.assert_allclose(relaxation, closed, rtol=RELAXATION_RTOL)


def test_slow_block_holds_the_crossed_coherences():
    assert TABLE.generator.shape[-1] == ZEEMAN_KEPT
    assert (
        TABLE.orbit.shape
        == (len(TABLE.coordinates), ZEEMAN_KEPT)
        == (ZEEMAN_SLOW, ZEEMAN_KEPT)
    )
    assert {part for _, _, part in TABLE.coordinates} == {"population", "re", "im"}
    basis = build_basis("Rb87", ("D1", "D2"), "hyperfine")
    sup = build_superoperators(basis, polarisation=TWO_BEAM_POLARISATION)
    slow, _, _ = ground_block_indices(basis, sup)
    assert slow.size == HYPERFINE_SLOW


def test_zero_defect_weight_is_interpolate_rows():
    values = np.arange(4 * 3 * 2, dtype=float).reshape(4, 3, 2) ** 1.5
    nodes = np.array([0.0, 1e2, 1e3, 1e4])
    intensity = jnp.array([[0.0, 50.0], [3e2, 2e4]])
    index, weight = interpolation_weights(jnp.asarray(nodes), intensity)
    zero = (jnp.zeros_like(index), jnp.zeros_like(weight))
    np.testing.assert_array_equal(
        np.asarray(interpolate_grid(values, (index, weight), zero)),
        np.asarray(interpolate_rows(values[:, 0], index, weight)),
    )


def test_table_records_both_lines():
    assert TABLE.readout.keys() == set(TWO_BEAM_LINES)
    assert TABLE.wavelength.keys() == set(TWO_BEAM_LINES)
    assert TABLE.detuning == {"D2": FLUID_DETUNING, "D1": DEFECT_DETUNING}
    assert TABLE.generator.shape[:3] == (
        TABLE.fluid_intensities.size,
        TABLE.defect_intensities.size,
        N_VELOCITY,
    )
    assert TABLE.fluid_intensities[0] == TABLE.defect_intensities[0] == 0.0
    assert math.isclose(TABLE.spin_exchange_rate, ONE_BEAM["D2"].spin_exchange_rate)


def _cell(nodes, intensity):
    """Lower node and weight of intensity: linear in I on [0, nodes[1]], in log I above."""
    i = int(np.searchsorted(nodes[1:-1], intensity, side="right"))
    if i == 0:
        return i, intensity / nodes[1]
    else:
        return i, math.log(intensity / nodes[i]) / math.log(nodes[i + 1] / nodes[i])


def _bilinear(values, table, fluid, defect):
    """Interpolate values (n_f, n_d, ...) at (I_f, I_d), written out corner by corner."""
    (i, s), (k, t) = (
        _cell(table.fluid_intensities, fluid),
        _cell(table.defect_intensities, defect),
    )
    low = (1 - t) * values[i, k] + t * values[i, k + 1]
    high = (1 - t) * values[i + 1, k] + t * values[i + 1, k + 1]
    return (1 - s) * low + s * high


def _local_state(table, fluid, defect):
    """Steady populations F_j of each class in a uniform beam: S_j F_j = S0_j p_th."""
    generator = _bilinear(table.generator, table, fluid, defect)
    thermal = table.thermal
    drive = np.einsum("vgh,h->vg", generator - table.generator[0, 0], thermal)
    return thermal + np.stack(
        [
            np.linalg.solve(-block, rhs)
            for block, rhs in zip(generator, drive, strict=True)
        ]
    )


def _readout(table, line, fluid, defect, populations):
    """sum_j a_j F_j / t_j F_j with the rows interpolated at (I_f, I_d)."""
    readout = _bilinear(table.readout[line], table, fluid, defect)
    trace = _bilinear(table.trace, table, fluid, defect)
    return complex(
        np.sum(np.sum(readout * populations, 1) / np.sum(trace * populations, 1))
    )


def _uniform(table, fluid, defect):
    """chi_maps of a uniform pair of beams on an infinite plane: (chi per line, chi_zero)."""
    x = np.linspace(-PLANE_HALF_WIDTH, PLANE_HALF_WIDTH, PLANE_POINTS)
    medium = two_beam_medium(
        plane_grid(x, x, math.inf),
        table,
        Transport(table.speed, table.spin_exchange_rate, math.inf),
    )
    shape = (PLANE_POINTS, PLANE_POINTS)
    chi, _ = chi_maps(
        medium,
        np.full(shape, fluid),
        np.full(shape, defect),
        tolerance=SOLVE_TOLERANCE,
    )
    return {line: np.asarray(chi[line]) for line in chi}, medium.chi_zero


def test_both_beams_off_node_are_the_local_solve():
    """A uniform pair of beams is tier 1: S F = S0 p_th per class, bilinear nodes by hand."""
    assert MIXED.fluid_intensities.size != MIXED.defect_intensities.size
    chi, chi_zero = _uniform(MIXED, *OFF_NODE)
    populations = _local_state(MIXED, *OFF_NODE)
    for line in TWO_BEAM_LINES:
        expected = _readout(MIXED, line, *OFF_NODE, populations)
        np.testing.assert_allclose(
            chi[line],
            expected,
            rtol=0,
            atol=UNIFORM_RTOL * abs(expected - chi_zero[line]),
        )


def _tier_one(rates, fluid, defect):
    """Chi of both lines from the steady state of the full Liouvillian of each class, Gamma_t = LOCAL_RATE."""
    pair = build_basis("Rb87", ("D1", "D2"), "zeeman")
    sup = build_superoperators(pair, polarisation=TWO_BEAM_POLARISATION)
    detuning = {"D2": FLUID_DETUNING, "D1": DEFECT_DETUNING}
    rabi = {
        line: float(rabi_frequency(intensity, pair.reduced_dipole[line]))
        for line, intensity in zip(TWO_BEAM_LINES, (fluid, defect), strict=True)
    }
    drives = [
        Drive(
            line,
            core_detuning(pair, detuning[line], TWO_BEAM_REFERENCES[line]),
            rabi[line],
            rates[line].self_broadening,
            rates[line].trapping,
        )
        for line in TWO_BEAM_LINES
    ]
    widths = {line: rates[line].doppler_width for line in TWO_BEAM_LINES}
    total = dict.fromkeys(TWO_BEAM_LINES, 0j)
    for x, weight in zip(*doppler.doppler_mesh(TIER_ONE_VELOCITY), strict=True):
        shifted = velocity_class_drives(drives, widths, x)
        state = steady_state(
            assemble_drives(sup, shifted, LOCAL_RATE, rates["D2"].ground_relaxation),
            LOCAL_RATE * sup.thermal,
            sup.trace_row,
        )
        for line in TWO_BEAM_LINES:
            scale = chi_prefactor(rates[line].density, pair.reduced_dipole[line])
            total[line] += complex(
                weight * scale * (sup.readout[line] @ state) / rabi[line]
            )
    return total


@pytest.mark.parametrize(("name", "factor"), CHANGED_RATES.items())
def test_changed_rates_of_both_lines_are_tier_one(name, factor):
    """Both beams on a node, uniform, no transport: the table with a rate of each line changed has the chi of the full Liouvillian with the same rates, fixed trapping included."""
    beams = MIXED_FLUID[1], MIXED_DEFECT[1]
    before = _cell_rates(FIXED_TRAPPING)
    rates = {
        line: old._replace(**{name: factor * getattr(old, name)})
        for line, old in before.items()
    }
    expected, unchanged = _tier_one(rates, *beams), _tier_one(before, *beams)
    table = _mixed_table(rates=rates, n_velocity=TIER_ONE_VELOCITY)
    populations = _local_state(table, *beams)
    for line in TWO_BEAM_LINES:
        chi = _readout(table, line, *beams, populations)
        assert abs(chi - expected[line]) <= TIER_ONE_RTOL * abs(expected[line])
        assert abs(expected[line] - unchanged[line]) > SEEN_SHARE * abs(expected[line])


def test_isotope_fraction_scales_chi_alone():
    """A cell where eta of the atoms are 87Rb: chi is eta times the pure cell's, the pumping is unchanged."""
    eta = RB87.abundance
    natural = _small_table(rates=_cell_rates(isotope_fraction=eta))
    assert np.array_equal(natural.generator, TABLE.generator)
    for line in TWO_BEAM_LINES:
        np.testing.assert_allclose(
            natural.readout[line], eta * TABLE.readout[line], rtol=FRACTION_RTOL
        )


def test_default_rates_are_collision_rates(table_cache):
    """The default rates passed by hand are the same table, whatever their transit."""
    first = _small_table()
    rates = {
        line: line_rates._replace(transit=0.0)
        for line, line_rates in _cell_rates().items()
    }
    assert _small_table(rates=rates) is first


def test_interior_nodes_sit_at_their_intensities():
    """Off-diagonal nodes of MIXED equal diagonal nodes of a table built at those intensities."""
    corner = build_two_beam_table(
        TEMPERATURE,
        FLUID_DETUNING,
        DEFECT_DETUNING,
        local_rate=LOCAL_RATE,
        fluid_range=CORNER_FLUID,
        defect_range=CORNER_DEFECT,
        points_per_decade=1,
        n_velocity=N_VELOCITY,
    )
    for mixed, own in CORNERS:
        assert MIXED.fluid_intensities[mixed[0]] == corner.fluid_intensities[own[0]]
        assert MIXED.defect_intensities[mixed[1]] == corner.defect_intensities[own[1]]
        np.testing.assert_array_equal(MIXED.generator[mixed], corner.generator[own])
        for line in TWO_BEAM_LINES:
            np.testing.assert_array_equal(
                MIXED.readout[line][mixed], corner.readout[line][own]
            )


def test_fluid_edge_slope_is_the_weak_fluid_limit():
    """At I_f = 0 chi_D2 reads the d readout / d Omega slope; a 1e-3 W/m^2 fluid node agrees."""
    table = build_two_beam_table(
        TEMPERATURE,
        FLUID_DETUNING,
        DEFECT_DETUNING,
        local_rate=LOCAL_RATE,
        fluid_range=EDGE_FLUID,
        defect_range=CORNER_DEFECT,
        points_per_decade=1,
        n_velocity=N_VELOCITY,
    )
    defect = OFF_NODE[1]
    edge, chi_zero = _uniform(table, 0.0, defect)
    weak, _ = _uniform(table, EDGE_FLUID[0], defect)
    shift = abs(edge["D2"][0, 0] - chi_zero["D2"])
    np.testing.assert_allclose(weak["D2"], edge["D2"], rtol=0, atol=EDGE_RTOL * shift)


def test_weak_defect_cross_term_is_linear():
    """Delta chi_D2 from a weak defect doubles with I_d and is the first-order response.

    F = F_f + I_d F1 with F1 = -S_f^-1 (dS/dI_d) F_f per class; the rows move by I_d da, I_d dt.
    """
    fluid = OFF_NODE[0]
    alone, _ = _uniform(MIXED, fluid, 0.0)
    once, _ = _uniform(MIXED, fluid, WEAK_DEFECT)
    twice, _ = _uniform(MIXED, fluid, 2 * WEAK_DEFECT)
    cross = once["D2"][0, 0] - alone["D2"][0, 0]
    np.testing.assert_allclose(
        twice["D2"][0, 0] - alone["D2"][0, 0], 2 * cross, rtol=WEAK_RTOL
    )
    node = MIXED.defect_intensities[1]
    populations = _local_state(MIXED, fluid, 0.0)
    rows = {
        name: _bilinear(values, MIXED, fluid, 0.0)
        for name, values in (
            ("S", MIXED.generator),
            ("a", MIXED.readout["D2"]),
            ("t", MIXED.trace),
        )
    }
    slopes = {
        name: (_bilinear(values, MIXED, fluid, node) - rows[name]) / node
        for name, values in (
            ("S", MIXED.generator),
            ("a", MIXED.readout["D2"]),
            ("t", MIXED.trace),
        )
    }
    first = np.stack(
        [
            np.linalg.solve(-block, slope @ state)
            for block, slope, state in zip(
                rows["S"], slopes["S"], populations, strict=True
            )
        ]
    )
    read = np.sum(rows["a"] * populations, 1)
    norm = np.sum(rows["t"] * populations, 1)
    expected = np.sum(
        (np.sum(slopes["a"] * populations + rows["a"] * first, 1)) / norm
        - read * np.sum(slopes["t"] * populations + rows["t"] * first, 1) / norm**2
    )
    np.testing.assert_allclose(cross / WEAK_DEFECT, expected, rtol=WEAK_RTOL)


def test_trace_is_one_on_populations_and_zero_on_coherences_at_zero_local_rate():
    parts = np.array([c[2] for c in TABLE.coordinates])
    expected = (parts == "population").astype(float) @ TABLE.orbit
    # the 5 items (any fluid node, last defect node, class 2) on plain Schur have another trace
    # (measured 2026-12-05)
    kept = np.ones(np.shape(TABLE.trace)[:3], bool)
    kept[:, -1, 2] = False
    np.testing.assert_allclose(
        np.asarray(TABLE.trace)[kept],
        np.broadcast_to(expected, np.shape(TABLE.trace))[kept],
        rtol=0,
        atol=1e-12,
    )


def _two_beam_plane(table=MIXED):
    """A plane two-beam medium with a cell wall and its fluid and defect maps."""
    x = np.linspace(-PLANE_HALF_WIDTH, PLANE_HALF_WIDTH, NATIVE_POINTS)
    medium = two_beam_medium(
        plane_grid(x, x, CELL_RADIUS),
        table,
        Transport(table.speed, table.spin_exchange_rate, CELL_RADIUS),
    )
    r2 = x[:, None] ** 2 + x[None, :] ** 2
    fluid = NATIVE_FLUID[0] * np.exp(-2 * r2 / NATIVE_FLUID[1] ** 2)
    peak, waist, shift = NATIVE_DEFECT
    defect = peak * np.exp(
        -2 * ((x[:, None] - shift) ** 2 + x[None, :] ** 2) / waist**2
    )
    return medium, fluid, defect


def _two_beam_radial(table=MIXED):
    """A radial two-beam medium (on RADIAL) and its fluid and defect maps, both centred."""
    medium = two_beam_medium(
        RADIAL, table, Transport(table.speed, table.spin_exchange_rate, CELL_RADIUS)
    )
    r2 = RADIAL.r**2
    fluid = NATIVE_FLUID[0] * np.exp(-2 * r2 / NATIVE_FLUID[1] ** 2)
    defect = NATIVE_DEFECT[0] * np.exp(-2 * r2 / NATIVE_DEFECT[1] ** 2)
    return medium, fluid, defect


@needs_native
@pytest.mark.parametrize("table", [MIXED, MIXED_TRAPPED], ids=["bare", "trapped"])
@pytest.mark.parametrize("case", [_two_beam_plane, _two_beam_radial])
@pytest.mark.parametrize(
    ("method", "reference"),
    [
        ("native", "jax"),
        pytest.param("cuda", "native", marks=needs_cuda),
        pytest.param("metal", "native", marks=needs_metal),
    ],
)
def test_library_chi_maps_is_the_reference_solve(method, reference, case, table):
    """A library's two-axis slab solves chi_maps' system, also at fixed trapping rates: cold, and warm from the other's state."""
    medium, fluid, defect = case(table)
    cold = {m: chi_maps(medium, fluid, defect, method=m) for m in (method, reference)}
    for _, state in cold.values():
        assert state.intensity_sums == (_intensity_sum(medium.grid, fluid, defect),)
    assert cold[method][1].deviation.shape[:2] == (N_VELOCITY, ZEEMAN_KEPT)
    errors = contrast_error(cold[method][0], cold[reference][0], medium.chi_zero)
    assert max(errors.values()) <= CHI_SLACK * CHI_TOLERANCE, errors
    warm = {
        m: chi_maps(
            medium,
            NATIVE_WARM * fluid,
            NATIVE_WARM * defect,
            initial=cold[other][1],
            method=m,
        )
        for m, other in ((method, reference), (reference, method))
    }
    errors = contrast_error(warm[method][0], warm[reference][0], medium.chi_zero)
    assert max(errors.values()) <= CHI_SLACK * CHI_TOLERANCE, errors


@needs_native
@pytest.mark.parametrize(
    ("library", "method", "case", "expected"),
    [
        pytest.param(
            metal,
            "metal",
            _two_beam_plane,
            (
                slab_module.TWO_BEAM_METAL_KRYLOV_DIMENSION,
                slab_module.TWO_BEAM_METAL_MAX_RESTARTS,
            ),
            marks=needs_metal,
        ),
        pytest.param(
            metal,
            "metal",
            _two_beam_radial,
            (slab_module.TWO_BEAM_KRYLOV_DIMENSION, slab_module.MAX_RESTARTS),
            marks=needs_metal,
        ),
        (
            native,
            "native",
            _two_beam_plane,
            (slab_module.TWO_BEAM_KRYLOV_DIMENSION, slab_module.MAX_RESTARTS),
        ),
        pytest.param(
            cuda,
            "cuda",
            _two_beam_plane,
            (slab_module.TWO_BEAM_KRYLOV_DIMENSION, slab_module.MAX_RESTARTS),
            marks=needs_cuda,
        ),
    ],
)
def test_only_plane_metal_takes_the_short_restart(
    library, method, case, expected, monkeypatch
):
    """chi_maps runs GMRES at the short restart with "metal" on a plane grid only."""
    medium, fluid, defect = case()
    solve = Mock(wraps=library.slab_solve)
    monkeypatch.setattr(library, "slab_solve", solve)
    chi_maps(medium, fluid, defect, method=method)
    assert solve.call_args.args[RESTART_ARGUMENTS] == expected


@needs_native
@pytest.mark.parametrize("method", ["native", "jax"])
def test_two_beam_march_starts_at_most_linearly(method):
    """A two-beam state keeps TWO_BEAM_HISTORY earlier deviations: at most a linear start."""
    medium, fluid, defect = _two_beam_plane()
    state = None
    for slab in range(MARCH_SLABS):
        previous = state
        power = MARCH_DRIFT**slab
        with patch.object(
            slab_module,
            "_start_coefficients",
            wraps=slab_module._start_coefficients,
        ) as spy:
            _, state = chi_maps(
                medium,
                power * fluid,
                power * defect,
                initial=previous,
                method=method,
            )
    assert len(state.history) == TWO_BEAM_HISTORY
    assert state.history[0] is previous.deviation
    # the start's call; the others judge the next slab's rule
    assert spy.call_args_list[0].args[0].order <= TWO_BEAM_HISTORY + 1


@needs_cuda
@pytest.mark.parametrize("case", [_two_beam_plane, _two_beam_radial])
def test_interface_only_intensities_give_the_host_chi_maps(case):
    """CuPy-like device maps (interface, no __array__) give the host maps' chi on the device, to the bit."""
    medium, fluid, defect = case()
    host, host_state = chi_maps(medium, fluid, defect, method="cuda")
    chi, state = chi_maps(
        medium,
        InterfaceOnly(cuda.DeviceArray.from_host(fluid)),
        InterfaceOnly(cuda.DeviceArray.from_host(defect)),
        method="cuda",
    )
    assert chi.keys() == host.keys()
    for line in host:
        assert isinstance(chi[line], cuda.DeviceArray)
        np.testing.assert_array_equal(np.asarray(chi[line]), np.asarray(host[line]))
    assert state.residual == host_state.residual


@needs_native
def test_chi_maps_default_picks_metal_from_its_box(monkeypatch):
    """method=None: metal from TWO_BEAM_METAL_MIN_BOX_PIXELS box pixels above DEVICE_MARGIN, else native; "cuda" needs its library."""
    medium, fluid, defect = _two_beam_plane()
    box = math.prod(medium.grid.box_shape)
    monkeypatch.setattr(metal, "available", lambda: True)
    monkeypatch.setattr(nonlocal_chi, "METAL_MIN_BOX_PIXELS", 0)  # one beam's: unused
    for threshold, tolerance, expected in (
        (box + 1, CHI_TOLERANCE, "native"),
        (box, CHI_TOLERANCE, "metal"),
        (box, metal.DEVICE_MARGIN, "native"),
    ):
        monkeypatch.setattr(nonlocal_chi, "TWO_BEAM_METAL_MIN_BOX_PIXELS", threshold)
        assert _default_method(medium, fluid, tolerance) == expected
    monkeypatch.setattr(metal, "available", lambda: False)
    assert _default_method(medium, fluid, CHI_TOLERANCE) == "native"
    monkeypatch.setattr(cuda, "available", lambda: False)
    with pytest.raises(ValueError, match="method 'cuda' needs"):
        chi_maps(medium, fluid, defect, method="cuda")


@needs_native
def test_chi_maps_default_metal_without_device_memory_retries_on_native(monkeypatch):
    """A picked "metal" whose create fails for memory gives the "native" result; an explicit one raises."""
    medium, fluid, defect = _two_beam_plane()
    monkeypatch.setattr(metal, "available", lambda: True)
    monkeypatch.setattr(metal, "slab_create", no_memory)
    monkeypatch.setattr(nonlocal_chi, "TWO_BEAM_METAL_MIN_BOX_PIXELS", 0)
    assert _default_method(medium, fluid, CHI_TOLERANCE) == "metal"
    expected, _ = chi_maps(medium, fluid, defect, method="native")
    chi, _ = chi_maps(medium, fluid, defect)
    for line in TWO_BEAM_LINES:
        np.testing.assert_allclose(
            np.asarray(chi[line]),
            np.asarray(expected[line]),
            rtol=0,
            atol=RETRY_RTOL
            * np.abs(np.asarray(expected[line]) - medium.chi_zero[line]).max(),
        )
    with pytest.raises(RuntimeError, match="AK_E_MEMORY"):
        chi_maps(medium, fluid, defect, method="metal")


ZERO_DEFECT_RTOL = 1e-12  # relative to max |chi - chi_0|: the same equations, so rounding and the GMRES tolerance
CLAMP_FACTOR = 10.0  # of the defect peak: above the last defect node (MIXED_DEFECT[1]), where the table clamps


@needs_native
def test_native_zero_defect_is_the_one_beam_native_map():
    """With I_d = 0 the two-axis slab solves the fluid beam alone: chi_D2 is the one-beam native map."""
    x = np.linspace(-PLANE_HALF_WIDTH, PLANE_HALF_WIDTH, NATIVE_POINTS)
    grid = plane_grid(x, x, CELL_RADIUS)
    transport = Transport(TABLE.speed, TABLE.spin_exchange_rate, CELL_RADIUS)
    fluid = NATIVE_FLUID[0] * np.exp(
        -2 * (x[:, None] ** 2 + x[None, :] ** 2) / NATIVE_FLUID[1] ** 2
    )
    chi, _ = chi_maps(
        two_beam_medium(grid, TABLE, transport), fluid, np.zeros_like(fluid),
        tolerance=SOLVE_TOLERANCE, method="native",
    )  # fmt: skip
    one_beam = nonlocal_medium(grid, ONE_BEAM["D2"], transport)
    expected, _ = chi_map(one_beam, fluid, tolerance=SOLVE_TOLERANCE, method="native")
    error = (
        np.abs(np.asarray(chi["D2"]) - np.asarray(expected)).max()
        / np.abs(np.asarray(expected) - one_beam.chi_zero).max()
    )
    print(f"zero-defect native vs one-beam native, relative: {error:.3e}")
    assert error <= ZERO_DEFECT_RTOL, error


@needs_native
def test_native_defect_above_the_last_node_is_the_jax_clamp():
    """An I_d map peaking above the last defect node is clamped there, as chi_maps' JAX solve does."""
    medium, fluid, defect = _two_beam_plane()
    defect = CLAMP_FACTOR * defect
    assert defect.max() > MIXED.defect_intensities[-1]
    chi = {m: chi_maps(medium, fluid, defect, method=m)[0] for m in ("native", "jax")}
    errors = contrast_error(chi["native"], chi["jax"], medium.chi_zero)
    print(f"clamped defect, native vs JAX contrast error: {errors}")
    assert max(errors.values()) <= CHI_SLACK * CHI_TOLERANCE, errors


DEFECT_FLUID_INTENSITY = 1e6  # W/m^2; uniform fluid, table.py INTENSITY_MAX
DEFECT_PEAK_INTENSITY = (
    1e7  # W/m^2; defect peak, inside the table (DEFECT_INTENSITY_MAX 3e7)
)
DEFECT_WAIST = 15e-6  # m; 1/e^2 radius of the defect, minimised from the NLSE run
DEFECT_POINTS = 128  # pixels per side
DEFECT_SPAN = 1.9125e-3 / 512  # m; pixel pitch of the 512^2 / 1.9125 mm NLSE run
DEFECT_RESIDUAL_SLACK = 3.0  # residual over SOLVE_TOLERANCE the strong defect may end on in the ballistic regime (sigma_vc = 1.0e-18 m^2): at restart TWO_BEAM_KRYLOV_DIMENSION = 30 "native" ends at 1.16 after 40 restarts (1.49 at restart 15, 1.00 at 60); "metal" ends at 1.00 at its restart TWO_BEAM_METAL_KRYLOV_DIMENSION = 15; 1.00 at 2.5e-17 m^2 (benchmarks/profiles/2026-12-05-krylov-f32.md, last section; 2026-12-23-kernel-counters.md)


@pytest.fixture(scope="module")
def growth_table():
    return build_two_beam_table(TEMPERATURE, FLUID_DETUNING, DEFECT_DETUNING)


@pytest.mark.parametrize("native_available", [True, False])
def test_table_has_no_growing_mode(native_available, monkeypatch):
    """No item of the table has a generator eigenvalue above GROWTH_RATE_LIMIT."""
    if native_available and not native.available():
        pytest.skip("needs the native extension")
    if not native_available:
        monkeypatch.setattr(native, "available", lambda: False)
    # 547 items grew before the fallback (measured 2026-12-05)
    table = build_two_beam_table(
        TEMPERATURE, FLUID_DETUNING, DEFECT_DETUNING, cache=False
    )
    assert not pumping._growing(table.generator).any()


def test_strong_narrow_defect_converges(growth_table):
    """A strong narrow defect in a strong fluid solves within DEFECT_RESIDUAL_SLACK of the tolerance."""
    # minimised from NLSE 512^2 / 1.9125 mm vortex run; raised at residual 3.9e-4 before the fallback
    x = (np.arange(DEFECT_POINTS) - DEFECT_POINTS // 2) * DEFECT_SPAN
    grid = plane_grid(x, x, np.inf)
    medium = two_beam_medium(
        grid, growth_table, default_transport(growth_table, np.inf)
    )
    fluid = np.full((DEFECT_POINTS, DEFECT_POINTS), DEFECT_FLUID_INTENSITY)
    defect = DEFECT_PEAK_INTENSITY * np.exp(
        -2 * (x[:, None] ** 2 + x[None, :] ** 2) / DEFECT_WAIST**2
    )
    _, state = chi_maps(medium, fluid, defect)
    assert state.residual <= DEFECT_RESIDUAL_SLACK * nonlocal_chi.SOLVE_TOLERANCE


STALL_POINT = (353.15, -2.5e9, 0.5e9)  # K, Hz, Hz from TWO_BEAM_REFERENCES
STALL_CLASS = 85  # the only one of the 129 classes that raised with it
STALL_GRID = (
    128,
    60e-6,
    3.5e-3,
)  # pixels per side, m pitch, m wall radius; a window just past the wall, 2.5 pixels across the ring's half width
STALL_FLUID = (5.0, 2.23e-3)  # W, m; owner fluid beam
STALL_RING = (
    5.6e5,
    1.25e-3,
    0.15e-3,
)  # W/m^2, m, m; peak, radius, half width; a ring like the owner's defect beam, at a peak where the class raised
STALL_CHI_ERROR = 2e-3  # of the largest contrast, against JAX at the same tolerance; measured 6.1e-4 (D1), 9.9e-5 (D2), "native" (Ryzen, 2026-12-24); 5.2e-4 (D1), 2.9e-4 (D2), "metal" (M3 Max, 2026-12-24)


@pytest.fixture(scope="module")
def stalled_slab():
    """Medium, beams and JAX chi of the class that stagnated when M came from the node inverses alone."""
    table = build_two_beam_table(*STALL_POINT, **STALL_MESH)
    kept = slice(STALL_CLASS, STALL_CLASS + 1)
    table = dataclasses.replace(
        table,
        generator=np.ascontiguousarray(table.generator[:, :, kept]),
        readout={
            line: np.ascontiguousarray(rows[:, :, kept])
            for line, rows in table.readout.items()
        },
        trace=np.ascontiguousarray(table.trace[:, :, kept]),
        n_velocity=1,
        velocities=table.velocities[kept],
        weights=table.weights[kept],
    )
    points, pitch, wall = STALL_GRID
    x = (np.arange(points) - points // 2) * pitch
    radius = np.hypot(x[:, None], x[None, :])
    peak, ring, half_width = STALL_RING
    fluid = gaussian(radius, *STALL_FLUID)
    defect = peak * np.exp(-2 * ((radius - ring) / half_width) ** 4)
    medium = two_beam_medium(
        plane_grid(x, x, wall), table, default_transport(table, wall)
    )
    expected, _ = chi_maps(medium, fluid, defect, method="jax")
    return medium, fluid, defect, expected


@pytest.mark.parametrize(
    "method",
    [
        pytest.param("native", marks=needs_native),
        pytest.param("metal", marks=needs_metal),
        pytest.param("cuda", marks=needs_cuda),
    ],
)
def test_class_with_poor_node_inverses_converges(stalled_slab, method, monkeypatch):
    """The slab converges to JAX's chi from zero, and at once from its own state (raised at residual 2.3e-4 at f5388a8)."""
    medium, fluid, defect, expected = stalled_slab
    library, solutions = SLAB_LIBRARIES[method], []
    monkeypatch.setattr(
        library,
        "slab_solve",
        functools.partial(keep_solve, solutions, library.slab_solve),
    )
    chi, state = chi_maps(medium, fluid, defect, method=method)
    again, _ = chi_maps(medium, fluid, defect, initial=state, method=method)
    for solved in (chi, again):
        errors = contrast_error(solved, expected, medium.chi_zero)
        print(f"poor node inverses, {method} vs JAX contrast error: {errors}")
        assert max(errors.values()) <= STALL_CHI_ERROR, errors
    cold, warm = (solution.operator_calls for solution in solutions)
    print(f"poor node inverses, {method} operator calls: cold {cold}, warm {warm}")
    assert warm <= WARM_CALL_SHARE * cold


@needs_native
def test_default_mesh_meets_the_tolerance():
    """Off resonance the default is a Gauss-Hermite rule, near resonance the uniform mesh.

    chi of both lines at a finite transit rate, on the table's own nodes (denser than the ones
    the check of _two_beam_mesh compares), against a mesh FINE_VELOCITY fine: within the tier-1
    doppler_tolerance.
    """
    kwargs = {"fluid_range": NODES, "defect_range": MESH_DEFECT, "points_per_decade": 3}
    table = build_two_beam_table(TEMPERATURE, *OFF_RESONANCE, **kwargs)
    fine = build_two_beam_table(
        TEMPERATURE, *OFF_RESONANCE, n_velocity=FINE_VELOCITY, **kwargs
    )
    hermite = doppler.hermite_mesh(table.n_velocity)
    np.testing.assert_array_equal(table.velocities, hermite[0])
    np.testing.assert_array_equal(table.weights, hermite[1])
    error = np.abs(
        pumping._two_beam_local_chi(table) - pumping._two_beam_local_chi(fine)
    )
    for k, line in enumerate(TWO_BEAM_LINES):
        wavelength = pumping._two_beam_basis(None).wavelength[line]
        assert np.max(error[:, k]) <= doppler_tolerance(wavelength)


def test_accepted_error_follows_the_contrast_below_each_node():
    """Twice the tolerance, or MESH_CONTRAST_SHARE of the largest contrast at or below a node."""
    chi = np.array([[[[1.0, 3.0, 2.0], [1.5, 1.0, 6.0]]]])
    tolerance = np.array([4e-6])[:, None, None]
    expected = np.array([[[[8e-6, 2e-5, 2e-5], [8e-6, 2e-5, 5e-5]]]])
    np.testing.assert_allclose(
        pumping._accepted_error(chi, tolerance), expected, rtol=1e-12
    )


def _build_cold_strong_defect(**kwargs):
    """The uncached COLD_STRONG_DEFECT table at 1 node per decade."""
    temperature, detunings, defect_range = COLD_STRONG_DEFECT
    return build_two_beam_table(
        temperature,
        *detunings,
        defect_range=defect_range,
        points_per_decade=1,
        cache=False,
        **kwargs,
    )


@needs_native
def test_class_bytes_is_the_size_of_a_table():
    """_class_bytes per class times the classes is what generator, trace and readouts hold."""
    table = _build_cold_strong_defect(n_velocity=COLD_UNIFORM_COUNT)
    arrays = [table.generator, table.trace, *table.readout.values()]
    size = pumping._class_bytes(CLASS_BYTES_SETTINGS, table.thermal.size)
    assert size * table.n_velocity == sum(array.nbytes for array in arrays)


def _build_near_resonance():
    """The uncached default-mesh table at NEAR_RESONANCE, 1 node per decade."""
    return build_two_beam_table(
        TEMPERATURE,
        *NEAR_RESONANCE,
        defect_range=MESH_DEFECT,
        points_per_decade=1,
        cache=False,
    )


def test_default_mesh_is_uniform_near_resonance():
    """No rule passes, and the uniform mesh is already converged: kept, without a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = _build_near_resonance()
    np.testing.assert_array_equal(
        table.velocities, doppler.doppler_mesh(NEAR_UNIFORM_COUNT)[0]
    )


@pytest.mark.parametrize("native_available", [True, False])
def test_default_mesh_above_the_table_size_is_kept_with_a_warning(
    native_available, monkeypatch
):
    """A uniform mesh that alone passes MESH_TABLE_BYTES is still used, and its size given."""
    if native_available and not native.available():
        pytest.skip("needs the native extension")
    if not native_available:
        monkeypatch.setattr(native, "available", lambda: False)
    size = pumping._class_bytes(CLASS_BYTES_SETTINGS, KEPT_COORDINATES)
    monkeypatch.setattr(pumping, "MESH_TABLE_BYTES", (NEAR_UNIFORM_COUNT - 1) * size)
    with pytest.warns(
        UserWarning, match=f"{NEAR_UNIFORM_COUNT} velocity classes make a table of"
    ) as record:
        table = _build_near_resonance()
    assert record[0].filename == __file__
    assert table.n_velocity == NEAR_UNIFORM_COUNT


@needs_native
def test_default_mesh_is_refined_under_a_strong_defect():
    """Refined with a warning to within the accepted error of a finer mesh, unlike the uniform one."""
    with pytest.warns(UserWarning, match=f"refined to {COLD_REFINED_COUNT}") as record:
        table = _build_cold_strong_defect()
    assert record[0].filename == __file__
    np.testing.assert_array_equal(
        table.velocities, doppler.doppler_mesh(COLD_REFINED_COUNT)[0]
    )
    fine = _build_cold_strong_defect(n_velocity=COLD_REFERENCE_COUNT)
    coarse = _build_cold_strong_defect(n_velocity=COLD_UNIFORM_COUNT)
    reference, chi, coarse_chi = (
        pumping._two_beam_local_chi(t, pumping.MESH_REFINE_RATES)
        for t in (fine, table, coarse)
    )
    contrast = np.abs(reference - reference[..., :1, :1]).max(axis=(-2, -1))
    accepted = STRONG_DEFECT_SHARE * contrast
    assert np.all(np.abs(chi - reference).max(axis=(-2, -1)) <= accepted)
    assert not np.all(np.abs(coarse_chi - reference).max(axis=(-2, -1)) <= accepted)


@needs_native
@pytest.mark.parametrize(("allowed", "expected"), [(1, 13), (30, 25)])
def test_default_mesh_refinement_stops_at_the_table_size(
    allowed, expected, monkeypatch
):
    """A refinement stops before a mesh MESH_TABLE_BYTES does not allow, and says so."""
    size = pumping._class_bytes(CLASS_BYTES_SETTINGS, KEPT_COORDINATES)
    monkeypatch.setattr(pumping, "MESH_TABLE_BYTES", allowed * size)
    with pytest.warns(
        UserWarning,
        match=f"{expected} velocity classes, a table of .* would make a table above",
    ):
        table = _build_cold_strong_defect()
    assert table.n_velocity == expected


def test_explicit_velocity_count_does_not_warn():
    """n_velocity is taken as given, without a check."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _build_cold_strong_defect(n_velocity=COLD_UNIFORM_COUNT)


@needs_native
def test_default_mesh_of_a_range_under_a_decade():
    """The check puts a node at both ends of a range narrower than its own spacing."""
    table = build_two_beam_table(TEMPERATURE, *OFF_RESONANCE, fluid_range=NARROW_RANGE)
    np.testing.assert_array_equal(
        table.velocities, doppler.hermite_mesh(table.n_velocity)[0]
    )


@needs_native
@pytest.mark.parametrize("fluid_range", [(1e5, 1e5), (0.0, 1e5)])
def test_default_mesh_rejects_an_empty_range(fluid_range):
    """The check divides by the range's decades: a bad range still raises table_points' ValueError."""
    with pytest.raises(ValueError, match="intensity_min < intensity_max"):
        build_two_beam_table(TEMPERATURE, *OFF_RESONANCE, fluid_range=fluid_range)


@pytest.fixture
def table_cache(tmp_path, monkeypatch):
    """An empty disk cache in tmp_path, an empty memory cache, and a spy on the build."""
    monkeypatch.setenv(disk_cache.CACHE_ENV, str(tmp_path))
    pumping._cached_two_beam_table.cache_clear()
    spy = Mock(wraps=pumping._solve_two_beam_table)
    monkeypatch.setattr(pumping, "_solve_two_beam_table", spy)
    yield spy
    pumping._cached_two_beam_table.cache_clear()


def _small_table(**kwargs):
    """TABLE's build, with extra keywords."""
    return build_two_beam_table(
        TEMPERATURE,
        FLUID_DETUNING,
        DEFECT_DETUNING,
        fluid_range=NODES,
        defect_range=NODES,
        points_per_decade=1,
        n_velocity=N_VELOCITY,
        **kwargs,
    )


def _same_fields(a, b):
    """Whether every field of two TwoBeamTables is exactly equal."""
    for field in dataclasses.fields(a):
        x, y = getattr(a, field.name), getattr(b, field.name)
        if isinstance(x, np.ndarray):
            same = np.array_equal(x, y)
        elif field.name == "readout":
            same = x.keys() == y.keys() and all(np.array_equal(x[k], y[k]) for k in x)
        else:
            same = x == y
        if not same:
            return False
    return True


def test_equal_call_is_built_once_in_memory_and_on_disk(table_cache):
    """An equal call hits the memory cache, then the disk cache after the memory one is cleared."""
    first = _small_table()
    assert _small_table() is first
    assert table_cache.call_count == 1
    pumping._cached_two_beam_table.cache_clear()
    again = _small_table()
    assert table_cache.call_count == 1
    assert again is not first
    assert _same_fields(first, again)
    assert not again.generator.flags.writeable


def test_cache_key_follows_the_cross_section(table_cache):
    """The spin_exchange_cross_section keyword changes the key, and the table follows it."""
    first = _small_table()
    second = _small_table(
        spin_exchange_cross_section=CROSS_SECTION_FACTOR * SPIN_EXCHANGE_CROSS_SECTION
    )
    assert table_cache.call_count == 2
    assert second.spin_exchange_rate == pytest.approx(
        CROSS_SECTION_FACTOR * first.spin_exchange_rate, rel=1e-12
    )


@pytest.mark.parametrize("line", TWO_BEAM_LINES)
def test_cache_key_follows_the_trapping_rate_of_each_line(table_cache, line):
    """A trapping rate on either line is another table; the same one, scalar or per ground F, is a hit."""
    first = _small_table()
    trapped = _small_table(rates=_cell_rates({line: 1e6}))
    assert table_cache.call_count == 2
    assert not np.array_equal(first.generator, trapped.generator)
    assert _small_table(rates=_cell_rates({line: [1e6, 1e6]})) is trapped


def _with(line, **fields):
    """_cell_rates with fields of the Rates of line replaced."""
    rates = _cell_rates()
    return rates | {line: rates[line]._replace(**fields)}


@pytest.mark.parametrize(
    ("rates", "error", "match"),
    [
        ({"D2": _cell_rates()["D2"]}, ValueError, "rates of the lines"),
        (_cell_rates()["D2"], ValueError, r"'D2', 'D1'.*got Rates"),
        (_with("D1", self_broadening=math.nan), ValueError, "finite rates"),
        (_with("D2", trapping=math.inf), ValueError, "finite rates, got trapping"),
        (_with("D1", density=1e18), ValueError, "one cell: the density"),
        (_with("D1", ground_relaxation=0.0), ValueError, "the ground_relaxation"),
        (_with("D1", trapping=-1.0), ValueError, "trapping >= 0"),
        (_with("D2", trapping=math.nan), ValueError, "trapping >= 0"),
        (_with("D2", trapping=jnp.zeros(3)), ValueError, "broadcast"),
        (_with("D2", trapping=jnp.array([0.0, 1e6])), ValueError, "both ground F"),
        (_with("D2", transfer_rates=1.0), ValueError, "transfer_field"),
        (_cell_rates(transfer=True), NotImplementedError, "transfer=False"),
        (
            _with("D2", transfer_field=jnp.zeros(8), fine_structure=jnp.ones(2)),
            NotImplementedError,
            "fine_structure=False",
        ),
    ],
)
def test_rates_a_two_beam_table_cannot_hold_raise(rates, error, match):
    """Rates of another cell, unphysical ones and the terms without a two-beam model are refused, never dropped."""
    with pytest.raises(error, match=match):
        _small_table(rates=rates)


def test_rates_equal_but_for_rounding_are_one_cell():
    """One ulp between the lines, or between the ground F, is no other cell."""
    rates = _cell_rates()["D1"]
    ulp = 1 + np.finfo(float).eps
    near = _with(
        "D1",
        density=rates.density * ulp,
        ground_relaxation=rates.ground_relaxation * ulp,
        trapping=jnp.array([1e6, 1e6 * ulp]),
    )
    assert _small_table(rates=near).fluid_intensities.size


def test_every_field_of_rates_is_kept_or_refused():
    """A field added to Rates must reach the table or its refusals: the kept ones, then the transfer's (check_transfer_switch, check_no_transfer)."""
    assert Rates._fields == (
        *pumping._PlainRates._fields,
        "transfer_rates",
        "transfer_field",
        "fine_structure",
    )


def test_rates_exclude_a_cross_section():
    """R_SE has one source: sigma_SE beside rates is refused, not dropped."""
    with pytest.raises(ValueError, match="rates hold R_SE"):
        _small_table(
            rates=_cell_rates(), spin_exchange_cross_section=SPIN_EXCHANGE_CROSS_SECTION
        )


@pytest.mark.parametrize(
    ("rates", "match"),
    [
        (_cell_rates(FIXED_TRAPPING), r"rates\.trapping must be 0"),
        (_cell_rates()["D2"], "rates of the lines"),
    ],
)
def test_a_trapped_two_beam_table_refuses_rates_before_the_build(rates, match):
    """The closure sets the trapping rates, so a fixed one is refused, as is one Rates for both lines."""
    with pytest.raises(ValueError, match=match):
        build_two_beam_trapped_table(
            TEMPERATURE, FLUID_DETUNING, DEFECT_DETUNING, rates=rates
        )


@pytest.mark.parametrize("value", [0.0, -1e-18, math.inf, math.nan])
def test_cross_section_must_be_finite_and_positive(value):
    """A non-positive or non-finite sigma_SE is refused."""
    with pytest.raises(ValueError, match="spin-exchange cross-section"):
        _small_table(spin_exchange_cross_section=value)


def test_cache_key_follows_the_code(table_cache, monkeypatch):
    """Another code digest is another key."""
    _small_table()
    monkeypatch.setattr(disk_cache, "code_digest", Mock(return_value="other code"))
    pumping._cached_two_beam_table.cache_clear()
    _small_table()
    assert table_cache.call_count == 2


def test_cache_false_builds_anew_and_stores_nothing(table_cache, tmp_path):
    """cache=False skips both caches and leaves the table writable."""
    first = _small_table(cache=False)
    second = _small_table(cache=False)
    assert second is not first
    assert table_cache.call_count == 2
    assert first.generator.flags.writeable
    assert not list(tmp_path.iterdir())
