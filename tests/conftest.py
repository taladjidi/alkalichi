"""Bases shared by the superoperator tests, and the slab tests' operator residual.

Hand-built two-level, open-Lambda and two-pair bases; operator_residuals, the residual the slab
tests check the libraries' reported residual against.
"""

import dataclasses
import os
import shutil
from math import pi

import jax
import numpy as np
import pytest
from alkalichi import native
from alkalichi.basis import Basis, Level
from alkalichi.nonlocal_chi import _operator, _slab_data

TEST_CPU_DEVICES = (
    4  # CPU devices, so build_chi_table splits its intensities in the tests
)
jax.config.update("jax_num_cpu_devices", TEST_CPU_DEVICES)

COMPILER = os.environ.get("CXX") or shutil.which(
    "c++"
)  # builds the tests/native drivers
D2_DECAY_RATE = 2 * pi * 6.0666e6  # rad/s; Steck Rb87 Table 3
D2_REDUCED_DIPOLE = 3.58424e-29  # C m; Steck Rb87 Table 3
D2_WAVELENGTH = 780.241209686e-9  # m; Steck Rb87 Table 3
RB87_MASS = 1.44316089500e-25  # kg; Steck Rb87 Table 1
SHORT_RESTART = 3  # Krylov dimension of a restart-cycle test: 264 calls cold at 32^2 (189 at KRYLOV_DIMENSION), about 3 cycles a class
RESIDUAL_ATOL = 1e-14  # |reported - max_v |b - A delta| / |b| by method "jax"|: 4.4e-17 measured (M3 Max, formed and operator ends), 230 x margin
# Even-to-odd coupling rank r of each fixture (test_native test_parity_split)
TWO_LEVEL_RANK = 1
TWO_PAIRS_RANK = 2
OPEN_LAMBDA_RANK = 3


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


def operator_residuals(medium, intensity, deviation) -> np.ndarray:
    """|b - A delta| / |b| per velocity class, b and A delta by method "jax" (nonlocal_chi)."""
    grid, table = medium.grid, medium.table
    window_shape, offset = grid.window_shape(), tuple(grid.offset)
    generator, _, _, rhs, _ = _slab_data(
        np.asarray(intensity), table.intensities, table.generator, table.readout, table.trace,
        table.thermal, medium.convolve, medium.mask, medium.weight, window_shape,
        tuple(grid.box_shape), offset,
    )  # fmt: skip
    box = native.unpack(np.asarray(medium.mask), np.asarray(deviation))
    applied = _operator(
        box, medium.convolve, medium.mask, generator, medium.outside,
        medium.transport.rate, window_shape, offset,
    )  # fmt: skip
    classes = rhs.shape[0]
    error = np.asarray(applied - rhs).reshape(classes, -1)
    return np.linalg.norm(error, axis=1) / np.linalg.norm(
        np.asarray(rhs).reshape(classes, -1), axis=1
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


@pytest.fixture
def two_pairs() -> Basis:
    """Zeeman basis of two closed two-level pairs: ground m=-1, +1 (indices 0, 1) to D2 m=-1, +1 (2, 3)."""
    labels = tuple(
        Level(manifold, 1, m) for manifold in ("ground", "D2") for m in (-1, 1)
    )
    pi_dipole = np.zeros((4, 4))
    jumps = []
    for g, e in ((0, 2), (1, 3)):
        pi_dipole[g, e] = pi_dipole[e, g] = 1
        jump = np.zeros((4, 4))
        jump[g, e] = 1
        jumps.append(jump)
    basis = _basis(labels, [0, 1], [2, 3], pi_dipole, jumps, [1 / 2, 1 / 2, 0, 0])
    return dataclasses.replace(basis, resolution="zeeman")
