"""Two drives, one per line: one-beam limits, rotation invariance and a V-system closed form."""

import dataclasses
import functools
from math import pi

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi.basis import Basis, Level, build_basis
from alkalichi.constants import ISOTOPES
from alkalichi.liouvillian import (
    _axis_superoperators,
    _default_coherence_factor,
    axis_dipole,
    build_full_superoperators,
    build_superoperators,
    electron_spin_operators,
    hermitian_maps,
    polarisation_sector,
    restrict,
)
from alkalichi.rates import most_probable_speed
from alkalichi.steady import (
    Drive,
    assemble_drives,
    assemble_liouvillian,
    steady_state,
)
from alkalichi.susceptibility import (
    collision_rates,
    core_detuning,
    rabi_frequency,
    velocity_class_drives,
)

ISOTOPE = "Rb87"
TEMPERATURE = 423.15  # K; 150 C, owner (swimmer experiment, arXiv 2512.09028)
FLUID_POWER = 5.0  # W; owner 2026-12-04
FLUID_WAIST = 2.3e-3  # m; owner 2026-12-04
FLUID_DETUNING = -8e9  # Hz from F2_F3p; owner 2026-12-04
DEFECT_POWER = 90e-3  # W; inside the owner's 60-140 mW
DEFECT_WAIST = 80e-6  # m; middle of the owner's 60-100 um
DEFECT_DETUNING = (
    2e9  # Hz from D1_F2_F2p; arXiv 2512.09028 (+2 GHz blue), owner reference
)
VELOCITIES = (-1.5, 0.0, 0.7)  # axial velocity / most probable speed u
CROSSED = {
    "D2": "x",
    "D1": "y",
}  # the experiment: crossed linear polarisations, beams along z
PARALLEL = {"D2": "x", "D1": "x"}
ATOM_CROSSED = {
    "D1": "z",
    "D2": "x",
}  # quantisation_axes(CROSSED): z along the D1 field
ROTATED_AXES = (
    {"D1": "x", "D2": "z"},  # z along the D2 field instead
    {"D1": "y", "D2": "x"},  # z along the propagation, as for sigma light
    {"D1": "z", "D2": "y"},  # quarter-turn about z
    {"D1": "x", "D2": "y"},
)
AXIS_CASES = [
    (("D2",), None, {"D2": "z"}, 106),
    (("D2",), {"D2": "y"}, {"D2": "z"}, 106),
    (("D1", "D2"), None, {"D1": "z", "D2": "z"}, 196),
    (("D1", "D2"), PARALLEL, {"D1": "z", "D2": "z"}, 196),
    (("D1", "D2"), {"D2": "y"}, {"D1": "z", "D2": "z"}, 196),  # D1 follows D2
    (("D1", "D2"), CROSSED, ATOM_CROSSED, 512),
    (("D1", "D2"), {"D1": "x", "D2": "y"}, ATOM_CROSSED, 512),
]  # (lines, lab polarisation, atom axes, sector size); sizes from tests/test_liouvillian.py
ONE_BEAM_RTOL = 1e-12  # relative; one beam in D1+D2 vs its basis (measured 3.5e-14)
ROTATION_RTOL = 1e-11  # relative; rotated axes or the full space (measured 4.2e-13)
PARALLEL_MIN_REL = 5e-3  # relative; parallel beams move chi more (measured min 2.4e-2)
SPIN_ATOL = 1e-13  # absolute; <S>, unit-trace full-space state (measured 9.5e-15)
CLOSED_FORM_RTOL = 1e-10  # relative, as tests/test_steady.py (measured max 1.0e-15)
DOPPLER_RTOL = 1e-12  # relative; signed Doppler shifts against k u from the wavelengths
BATCH_ATOL = 1e-13  # absolute; unit-trace x, batched vs one by one (measured 7.1e-15)
GAMMA_SELF_RATIO = 0.5  # Gamma_self / Gamma of each line in the V system
# Pump saturation s = Omega_2^2 gamma_b / (Gamma_2 (gamma_b^2 + Delta_2^2))
V_SATURATION = (1e-3, 1.0, 30.0)
V_DETUNING = (0.0, -2.0)  # Delta_2 / Gamma_2 of the pump
V_TWO_PHOTON = (0.0, 0.3, -5.0)  # (Delta_1 - Delta_2) / Gamma_1; 0 is resonant
DOPPLER_VELOCITY = 1.3  # velocity / u of the Doppler residual check
FLUID_SCALES = (0.5, 1.0, 2.0)  # I_f / I_f(5 W) of the 2D intensity grid
DEFECT_SCALES = (0.1, 0.5, 1.0, 1.5)  # I_d / I_d(90 mW) of the 2D intensity grid


def _intensity(power, waist):
    """Peak intensity 2P / (pi w^2) of a Gaussian beam, W/m^2."""
    return 2 * power / (pi * waist**2)


@functools.cache
def _operating_point():
    """D1+D2 basis, fluid rates, rest-frame drives and Doppler widths of the reference case."""
    basis = build_basis(ISOTOPE, ("D1", "D2"), "zeeman")
    fluid = collision_rates(basis, "D2", TEMPERATURE, FLUID_WAIST)
    defect = collision_rates(basis, "D1", TEMPERATURE, DEFECT_WAIST)
    drives = (
        Drive(
            "D2",
            core_detuning(basis, FLUID_DETUNING, "F2_F3p"),
            rabi_frequency(
                _intensity(FLUID_POWER, FLUID_WAIST), basis.reduced_dipole["D2"]
            ),
            fluid.self_broadening,
        ),
        Drive(
            "D1",
            core_detuning(basis, DEFECT_DETUNING, "D1_F2_F2p"),
            rabi_frequency(
                _intensity(DEFECT_POWER, DEFECT_WAIST), basis.reduced_dipole["D1"]
            ),
            defect.self_broadening,
        ),
    )
    widths = {"D2": fluid.doppler_width, "D1": defect.doppler_width}
    return basis, fluid, drives, widths


def _atom_superoperators(basis, axes):
    """Sector superoperators with each line along a given atom axis, bypassing the lab choice."""
    factor = _default_coherence_factor(ISOTOPES[basis.isotope].nuclear_spin)
    return restrict(
        _axis_superoperators(basis, factor, axes), polarisation_sector(basis, axes)
    )


def _state(sup, drives, rates):
    """Steady state x of the drives, with the fluid beam's transit and spin exchange."""
    liouvillian = assemble_drives(sup, drives, rates.transit, rates.ground_relaxation)
    return steady_state(
        liouvillian, rates.transit * sup.thermal, sup.trace_row, "float64"
    )


def _readouts(sup, drives, rates, velocity):
    """Readout of every drive's line for one velocity class."""
    _, _, _, widths = _operating_point()
    x = _state(sup, velocity_class_drives(drives, widths, velocity), rates)
    return np.array([complex(x @ sup.readout[drive.line]) for drive in drives])


def _without(drives, line):
    """The drives with the field on one line switched off."""
    return tuple(
        Drive(d.line, d.detuning, 0.0, d.self_broadening) if d.line == line else d
        for d in drives
    )


@pytest.mark.parametrize(("lines", "polarisation", "axes", "size"), AXIS_CASES)
def test_lab_polarisations_pick_the_quantisation_axis(lines, polarisation, axes, size):
    """Z goes along a beam's field: one or parallel beams are pi (Delta m = 0), crossed 512."""
    sup = build_superoperators(
        build_basis(ISOTOPE, lines, "zeeman"), polarisation=polarisation
    )
    assert dict(sup.axes) == axes
    assert sup.constant.shape == (size, size)


def test_hyperfine_basis_stores_z_for_crossed_beams():
    """The hyperfine coupling is isotropic: every line is along z, whatever the lab fields."""
    sup = build_superoperators(
        build_basis(ISOTOPE, ("D1", "D2"), "hyperfine"), polarisation=CROSSED
    )
    assert dict(sup.axes) == {"D1": "z", "D2": "z"}


@pytest.mark.parametrize("velocity", VELOCITIES)
@pytest.mark.parametrize(("alone", "off"), [("D2", "D1"), ("D1", "D2")])
def test_each_beam_alone_is_the_one_beam_result(alone, off, velocity):
    """With one field off, the crossed D1+D2 solve gives the one-line basis result.

    The D2 comparison also rotates the polarisation: the atom's x in one basis, z in the other.
    """
    basis, rates, drives, widths = _operating_point()
    sup = build_superoperators(basis, polarisation=CROSSED)
    two = _readouts(sup, _without(drives, off), rates, velocity)
    (drive,) = [d for d in drives if d.line == alone]
    one_sup = build_superoperators(build_basis(ISOTOPE, (alone,), "zeeman"))
    liouvillian = assemble_liouvillian(
        one_sup,
        alone,
        drive.detuning - widths[alone] * velocity,
        drive.rabi,
        drive.self_broadening,
        rates.transit,
        rates.ground_relaxation,
    )
    x = steady_state(
        liouvillian, rates.transit * one_sup.thermal, one_sup.trace_row, "float64"
    )
    expected = complex(x @ one_sup.readout[alone])
    got = two[[d.line for d in drives].index(alone)]
    assert abs(got - expected) <= ONE_BEAM_RTOL * abs(expected)


@pytest.mark.parametrize("velocity", VELOCITIES)
def test_rotating_both_polarisations_leaves_chi(velocity):
    """Other quantisation axes, or the full space, change no readout; parallel beams do."""
    basis, rates, drives, _ = _operating_point()
    reference = _readouts(
        build_superoperators(basis, polarisation=CROSSED), drives, rates, velocity
    )
    full = build_full_superoperators(basis, polarisation=CROSSED)
    candidates = [_readouts(full, drives, rates, velocity)] + [
        _readouts(_atom_superoperators(basis, axes), drives, rates, velocity)
        for axes in ROTATED_AXES
    ]
    for got in candidates:
        np.testing.assert_allclose(got, reference, rtol=ROTATION_RTOL, atol=0)
    parallel = _readouts(
        build_superoperators(basis, polarisation=PARALLEL), drives, rates, velocity
    )
    assert np.max(np.abs(parallel - reference) / np.abs(reference)) > PARALLEL_MIN_REL


@pytest.mark.parametrize("line", ("D1", "D2"))
def test_one_beam_polarisation_leaves_chi(line):
    """One beam along the atom's x or y (half-turn sector) reads the chi of z (Delta m = 0)."""
    _, rates, drives, _ = _operating_point()
    one = build_basis(ISOTOPE, (line,), "zeeman")
    (drive,) = [d for d in drives if d.line == line]
    expected = _readouts(build_superoperators(one), (drive,), rates, 0.0)
    for axis in ("x", "y"):
        sup = _atom_superoperators(one, {line: axis})
        got = _readouts(sup, (drive,), rates, 0.0)
        np.testing.assert_allclose(got, expected, rtol=ROTATION_RTOL, atol=0)


def test_mean_spin_vanishes_with_crossed_drives():
    """<S> = 0 in the full-space state of crossed drives, so spin exchange may drop <S>.S."""
    basis, rates, drives, _ = _operating_point()
    sup = build_full_superoperators(basis, polarisation=CROSSED)
    n = basis.energy.size
    v, _ = hermitian_maps(n)
    rho = (v @ np.asarray(_state(sup, drives, rates))).reshape(n, n)
    for spin in electron_spin_operators(basis):
        assert abs(np.trace(spin @ rho)) <= SPIN_ATOL


@pytest.mark.parametrize("direction", (1.0, -1.0), ids=["co", "counter"])
def test_signed_doppler_widths_give_the_two_photon_residual(direction):
    """A D1 beam along -z (negative width) shifts Delta_D1 - Delta_D2 by (k_D2 + k_D1) u v.

    Along +z the shift is (k_D2 - k_D1) u v, with k = 2 pi / lambda and u = sqrt(2 k_B T / m).
    """
    basis, _, drives, widths = _operating_point()
    signed = {"D2": widths["D2"], "D1": direction * widths["D1"]}
    moved = {
        d.line: d.detuning
        for d in velocity_class_drives(drives, signed, DOPPLER_VELOCITY)
    }
    rest = {d.line: d.detuning for d in drives}
    k = {line: 2 * pi / basis.wavelength[line] for line in ("D1", "D2")}
    u = float(most_probable_speed(TEMPERATURE, basis.mass))
    expected = (k["D2"] - direction * k["D1"]) * u * DOPPLER_VELOCITY
    got = float((moved["D1"] - moved["D2"]) - (rest["D1"] - rest["D2"]))
    assert abs(got - expected) <= DOPPLER_RTOL * abs(expected)


def _v_basis() -> Basis:
    """Hyperfine V system: ground g (0), a on D1 (1), b on D2 (2), unit dipoles."""
    real = build_basis(ISOTOPE, ("D1", "D2"), "hyperfine")
    labels = (Level("ground", 1, None), Level("D1", 1, None), Level("D2", 1, None))
    dipole = {}
    decay = {}
    for line, e in (("D1", 1), ("D2", 2)):
        d = np.zeros((3, 3))
        d[0, e] = d[e, 0] = 1.0
        dipole[line] = d
        jump = np.zeros((3, 3))
        jump[0, e] = 1.0
        decay[line] = (jump,)
    return Basis(
        isotope=ISOTOPE,
        resolution="hyperfine",
        lines=("D1", "D2"),
        labels=labels,
        ground=np.array([0]),
        excited={"D1": np.array([1]), "D2": np.array([2])},
        energy=np.zeros(3),
        pi_dipole=dipole,
        decay=decay,
        rho_thermal=np.array([1.0, 0.0, 0.0]),
        decay_rate=real.decay_rate,
        reduced_dipole=real.reduced_dipole,
        wavelength=real.wavelength,
        mass=real.mass,
    )


def _v_readout(rabi_1, *, sup, delta_1, delta_2, rabi_2, gamma_self):
    """D1 readout of the closed V system (Gamma_t = R_SE = 0)."""
    drives = (
        Drive("D2", delta_2, rabi_2, gamma_self["D2"]),
        Drive("D1", delta_1, rabi_1, gamma_self["D1"]),
    )
    x = steady_state(
        assemble_drives(sup, drives, 0.0, 0.0), 0.0 * sup.thermal, sup.trace_row
    )
    return x @ sup.readout["D1"]


@pytest.mark.parametrize("two_photon", V_TWO_PHOTON)
@pytest.mark.parametrize("pump_detuning", V_DETUNING)
@pytest.mark.parametrize("saturation", V_SATURATION)
def test_weak_d1_probe_of_d2_pumped_v_system(saturation, pump_detuning, two_photon):
    """The slope d rho_ag / d Omega_1 at Omega_1 = 0 matches the V-system closed form.

    The D2 field alone gives the two-level state P = 1 - rho_bb, C = rho_gb; to first order
    in Omega_1, rho_ag (gamma_a - i Delta_1 + Omega_2^2 / (4 d_ab))
    = (Omega_1 / 2) (i P + Omega_2 C / (2 d_ab)), with gamma_a = (Gamma_1 + Gamma_self,1) / 2
    and d_ab = (Gamma_1 + Gamma_2 + Gamma_self,1 + Gamma_self,2) / 2 - i (Delta_1 - Delta_2),
    the excited coherence dephased by both lines' collisions (unit dipoles, no transit).
    """
    basis = _v_basis()
    sup = build_superoperators(basis)
    gamma_1, gamma_2 = basis.decay_rate["D1"], basis.decay_rate["D2"]
    gamma_self = {"D1": GAMMA_SELF_RATIO * gamma_1, "D2": GAMMA_SELF_RATIO * gamma_2}
    gamma_a = (gamma_1 + gamma_self["D1"]) / 2
    gamma_b = (gamma_2 + gamma_self["D2"]) / 2
    delta_2 = pump_detuning * gamma_2
    delta_1 = delta_2 + two_photon * gamma_1
    rabi_2 = np.sqrt(saturation * gamma_2 * (gamma_b**2 + delta_2**2) / gamma_b)
    population_b = saturation / (2 * (1 + saturation))
    rho_bg = 0.5j * rabi_2 / (1 + saturation) / (gamma_b - 1j * delta_2)
    d_ab = (gamma_1 + gamma_2 + gamma_self["D1"] + gamma_self["D2"]) / 2 - 1j * (
        delta_1 - delta_2
    )
    expected = (
        0.5
        * (1j * (1 - population_b) + rabi_2 * np.conj(rho_bg) / (2 * d_ab))
        / (gamma_a - 1j * delta_1 + rabi_2**2 / (4 * d_ab))
    )
    readout = functools.partial(
        _v_readout,
        sup=sup,
        delta_1=delta_1,
        delta_2=delta_2,
        rabi_2=rabi_2,
        gamma_self=gamma_self,
    )
    slope = complex(jax.jvp(readout, (jnp.zeros(()),), (jnp.ones(()),))[1])
    assert abs(slope - expected) <= CLOSED_FORM_RTOL * abs(expected)


def test_drives_pass_jit_vmap_and_broadcast():
    """Drives are vmap and jit arguments, and an (I_f, I_d) grid broadcasts to (3, 4, N).

    vmap, and jit of vmap, over a batch of velocity classes (every Drive leaf batched), and
    a 3 x 4 grid of the two Rabi frequencies (shapes (3, 1) and (1, 4)), each match the
    one-by-one solves.
    """
    basis, rates, drives, widths = _operating_point()
    sup = build_superoperators(basis, polarisation=CROSSED)
    velocity = jnp.asarray(VELOCITIES)
    batch = tuple(
        dataclasses.replace(
            d,
            rabi=jnp.full(velocity.shape, d.rabi),
            self_broadening=jnp.full(velocity.shape, d.self_broadening),
            trapping=jnp.zeros(velocity.shape),
        )
        for d in velocity_class_drives(drives, widths, velocity)
    )
    mapped = jax.vmap(_state, in_axes=(None, 0, None))(sup, batch, rates)
    jitted = jax.jit(jax.vmap(_state, in_axes=(None, 0, None)))(sup, batch, rates)
    for i, v in enumerate(VELOCITIES):
        single = _state(sup, velocity_class_drives(drives, widths, v), rates)
        np.testing.assert_allclose(mapped[i], single, rtol=0, atol=BATCH_ATOL)
        np.testing.assert_allclose(jitted[i], single, rtol=0, atol=BATCH_ATOL)
    scales = {
        "D2": jnp.sqrt(jnp.asarray(FLUID_SCALES))[:, None],
        "D1": jnp.sqrt(jnp.asarray(DEFECT_SCALES))[None, :],
    }
    grid = tuple(dataclasses.replace(d, rabi=d.rabi * scales[d.line]) for d in drives)
    states = _state(sup, grid, rates)
    n = sup.constant.shape[0]
    assert states.shape == (len(FLUID_SCALES), len(DEFECT_SCALES), n)
    i, j = len(FLUID_SCALES) - 1, 1
    point_scales = {"D2": scales["D2"][i, 0], "D1": scales["D1"][0, j]}
    point = tuple(
        dataclasses.replace(d, rabi=d.rabi * point_scales[d.line]) for d in drives
    )
    np.testing.assert_allclose(
        states[i, j], _state(sup, point, rates), rtol=0, atol=BATCH_ATOL
    )


def test_one_drive_is_the_one_beam_sum():
    """assemble_liouvillian is the term-by-term sum, bit for bit, with batches and trapping."""
    sup = build_superoperators(build_basis(ISOTOPE, ("D1", "D2"), "zeeman"))
    detuning = jnp.linspace(-3e10, 1e10, 4)
    rabi, gamma_self, transit, spin, trap = 2e9, 6.5e7, 1.2e5, 9.4e4, 3e3
    expected = (
        sup.constant
        + detuning[:, None, None] * sup.detuning["D1"]
        + rabi * sup.rabi["D1"]
        + gamma_self * sup.self_broadening["D1"]
        + transit * sup.transit
        + spin * sup.ground_relaxation
        + trap * sup.trapping["D1"]
    )
    got = assemble_liouvillian(
        sup, "D1", detuning, rabi, gamma_self, transit, spin, trap
    )
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize(
    "lines", [(), ("D2", "D2"), ("D1",)], ids=["empty", "same-line", "not-in-basis"]
)
def test_drive_lines_are_checked(lines):
    """No drive, two drives on one line, or a line outside the basis raise ValueError."""
    sup = build_superoperators(build_basis(ISOTOPE, ("D2",), "zeeman"))
    drives = tuple(Drive(line, 0.0, 1.0, 0.0) for line in lines)
    with pytest.raises(ValueError):
        assemble_drives(sup, drives, 1.0, 0.0)


@pytest.mark.parametrize(
    "polarisation", [{"D1": "x"}, {"D2": "z"}], ids=["not-in-basis", "along-k"]
)
def test_polarisation_is_checked(polarisation):
    """A line outside the basis, or a field along the propagation axis z, raise ValueError."""
    with pytest.raises(ValueError):
        build_superoperators(
            build_basis(ISOTOPE, ("D2",), "zeeman"), polarisation=polarisation
        )


def test_missing_transverse_dipole_names_the_line():
    """A Zeeman basis without transverse dipoles refuses an atom axis off z, naming the line."""
    basis = dataclasses.replace(
        build_basis(ISOTOPE, ("D2",), "zeeman"), transverse_dipole={}
    )
    with pytest.raises(ValueError, match="D2"):
        axis_dipole(basis, "D2", "x")
