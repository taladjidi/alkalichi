"""Hand-built two-level and open-Lambda bases shared by the superoperator tests."""

from math import pi

import jax
import numpy as np
import pytest
from alkalichi.basis import Basis, Level

TEST_CPU_DEVICES = (
    4  # CPU devices, so build_chi_table splits its intensities in the tests
)
jax.config.update("jax_num_cpu_devices", TEST_CPU_DEVICES)

D2_DECAY_RATE = 2 * pi * 6.0666e6  # rad/s; Steck Rb87 Table 3
D2_REDUCED_DIPOLE = 3.58424e-29  # C m; Steck Rb87 Table 3
D2_WAVELENGTH = 780.241209686e-9  # m; Steck Rb87 Table 3
RB87_MASS = 1.44316089500e-25  # kg; Steck Rb87 Table 1


def _basis(labels, ground, excited, pi_dipole, jumps, thermal) -> Basis:
    """Build a hyperfine D2 Basis with all energies zero and the given level data."""
    return Basis(
        isotope="Rb87",
        resolution="hyperfine",
        lines=("D2",),
        labels=labels,
        ground=np.array(ground),
        excited={"D2": np.array(excited)},
        energy=np.zeros(len(labels)),
        pi_dipole={"D2": np.array(pi_dipole, dtype=float)},
        decay={"D2": tuple(np.array(jump, dtype=float) for jump in jumps)},
        rho_thermal=np.array(thermal, dtype=float),
        decay_rate={"D2": D2_DECAY_RATE},
        reduced_dipole={"D2": D2_REDUCED_DIPOLE},
        wavelength={"D2": D2_WAVELENGTH},
        mass=RB87_MASS,
    )


@pytest.fixture
def two_level() -> Basis:
    """Two-level atom: ground F=1 (index 0) and D2 F=1 (index 1)."""
    labels = (Level("ground", 1, None), Level("D2", 1, None))
    jump = np.zeros((2, 2))
    jump[0, 1] = 1
    return _basis(labels, [0], [1], [[0, 1], [1, 0]], [jump], [1, 0])


@pytest.fixture
def open_lambda() -> Basis:
    """Open Lambda: ground F=1 and F=2 (indices 0, 1) decaying to D2 F=2 (index 2)."""
    labels = (Level("ground", 1, None), Level("ground", 2, None), Level("D2", 2, None))
    pi_dipole = np.zeros((3, 3))
    pi_dipole[1, 2] = pi_dipole[2, 1] = 1
    first = np.zeros((3, 3))
    first[0, 2] = np.sqrt(1 / 2)
    second = np.zeros((3, 3))
    second[1, 2] = np.sqrt(1 / 2)
    return _basis(labels, [0, 1], [2], pi_dipole, [first, second], [3 / 8, 5 / 8, 0])
