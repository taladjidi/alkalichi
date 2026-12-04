"""Checks of the physical constants, isotope data and detuning references against Steck and Weller."""

import math

import pytest
from alkalichi.constants import (
    DETUNING_REFERENCES,
    HBAR,
    HZ_PER_MHZ,
    RB85,
    RB87,
    SAGLE_TRANSIT_FACTOR,
    SPEED_OF_LIGHT,
    VACUUM_PERMITTIVITY,
    transition_frequency,
)

NM_PER_M = 1e9  # nm/m
WAVELENGTH_REL = 1e-10  # relative tolerance on Steck vacuum wavelengths
GROUND_SUM_ABS_MHZ = 1e-6  # MHz; sum (2F+1) shift over the ground manifold must vanish
EXCITED_SUM_ABS_MHZ = 0.05  # MHz; sum (2F'+1) shift over an excited manifold
SPLITTING_REL = 1e-12  # relative tolerance on the Rb87 ground splitting
D_DIPOLE_RB87_D2 = 1.73135e-29  # C m; Steck Rb87 Table 7 effective dipole
SATURATION_W_M2_TO_MW_CM2 = (
    10.0  # dimensionless; 1 W/m^2 = 0.1 mW/cm^2, so divide by 10
)
SATURATION_DENOMINATOR_FACTOR = (
    4.0  # dimensionless; I_sat = c eps0 Gamma^2 hbar^2 / (4 d^2)
)
SATURATION_EXPECTED_MW_PER_CM2 = 3.5771  # mW/cm^2; Steck Rb87 Table 7
SATURATION_REL = 1e-4  # relative tolerance on the saturation intensity
SAGLE_EXPECTED = 0.958  # dimensionless
SAGLE_ABS = 5e-4  # dimensionless
DETUNING_TOL_HZ = 1.0  # Hz
ABUNDANCE_ABS = (
    1e-12  # dimensionless; 72.17 % + 27.83 % = 100 % exactly (Steck Table 2)
)
RB87_D1_EXCITED_SPLITTING_MHZ = 814.5  # MHz; Steck Rb87 Fig. 3


@pytest.mark.parametrize(
    ("isotope", "line", "expected_nm"),
    [
        (RB87, "D2", 780.241209686),
        (RB87, "D1", 794.978851156),
        (RB85, "D2", 780.241368271),
        (RB85, "D1", 794.979014933),
    ],
)
def test_wavelength(isotope, line, expected_nm):
    wavelength_nm = SPEED_OF_LIGHT / isotope.lines[line].frequency * NM_PER_M
    assert wavelength_nm == pytest.approx(expected_nm, rel=WAVELENGTH_REL)


@pytest.mark.parametrize("isotope", [RB87, RB85])
def test_hyperfine_shifts_are_centroid_relative(isotope):
    ground_sum = sum((2 * f + 1) * shift for f, shift in isotope.ground_shift.items())
    assert abs(ground_sum) < GROUND_SUM_ABS_MHZ
    for line in isotope.lines.values():
        excited_sum = sum(
            (2 * f + 1) * shift for f, shift in line.excited_shift.items()
        )
        assert abs(excited_sum) < EXCITED_SUM_ABS_MHZ


def test_rb87_ground_splitting():
    splitting = RB87.ground_shift[2] - RB87.ground_shift[1]
    assert splitting == pytest.approx(6834.682610904290, rel=SPLITTING_REL)


def test_natural_abundances_sum_to_one():
    assert abs(RB85.abundance + RB87.abundance - 1.0) < ABUNDANCE_ABS


@pytest.mark.parametrize(("isotope", "expected"), [(RB87, 0.2783), (RB85, 0.7217)])
def test_natural_abundance_values(isotope, expected):
    assert isotope.abundance == expected  # Steck Table 2 of each isotope


@pytest.mark.parametrize(
    ("line", "upper", "lower", "expected_mhz"),
    [
        ("D2", (1, 2), (2, 2), 6834.682610904290),
        ("D1", (2, 2), (2, 1), RB87_D1_EXCITED_SPLITTING_MHZ),
    ],
)
def test_transition_frequency_splittings(line, upper, lower, expected_mhz):
    difference = transition_frequency(RB87, line, *upper) - transition_frequency(
        RB87, line, *lower
    )
    assert difference == pytest.approx(expected_mhz * HZ_PER_MHZ, abs=DETUNING_TOL_HZ)


def test_isotropic_saturation_intensity():
    gamma = RB87.lines["D2"].decay_rate
    intensity = (
        SPEED_OF_LIGHT
        * VACUUM_PERMITTIVITY
        * gamma**2
        * HBAR**2
        / (SATURATION_DENOMINATOR_FACTOR * D_DIPOLE_RB87_D2**2)
        / SATURATION_W_M2_TO_MW_CM2
    )
    assert intensity == pytest.approx(
        SATURATION_EXPECTED_MW_PER_CM2, rel=SATURATION_REL
    )


def test_sagle_factor():
    assert abs(SAGLE_TRANSIT_FACTOR - SAGLE_EXPECTED) < SAGLE_ABS
    assert math.isclose(SAGLE_TRANSIT_FACTOR**2 * math.pi * math.log(2.0), 2.0)


@pytest.mark.parametrize(
    ("name", "offset"),
    [
        ("F2_F3p", (193.7407 - 2563.005979089109) * HZ_PER_MHZ),
        ("D2_centroid", 0.0),
        (
            "Rb85_co",
            384.230406373e12
            - 384.2304844685e12
            + (-52.229 - 1264.8885163) * HZ_PER_MHZ,
        ),
    ],
)
def test_detuning_references(name, offset):
    reference = DETUNING_REFERENCES[name]
    assert reference.line == "D2"
    assert (
        abs(reference.frequency - RB87.lines["D2"].frequency - offset) < DETUNING_TOL_HZ
    )


@pytest.mark.parametrize(
    ("name", "offset"),
    [
        # MHz; F'=2 shift 305.44 minus the F=2 shift 2563.005979, Steck Rb87 Fig. 3
        ("D1_F2_F2p", (305.44 - 2563.005979089109) * HZ_PER_MHZ),
        ("D1_centroid", 0.0),
    ],
)
def test_d1_detuning_references(name, offset):
    reference = DETUNING_REFERENCES[name]
    assert reference.line == "D1"
    assert (
        abs(reference.frequency - RB87.lines["D1"].frequency - offset) < DETUNING_TOL_HZ
    )
