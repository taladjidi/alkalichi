"""Local optical pumping of the ground populations: exact elimination of the fast OBE variables.

Tier 2 (docs/explanation/nonlocal.md) transports the slow ground variables (the Zeeman populations p;
for two beams also the Zeeman coherences) and treats the rest of the density matrix (excited populations, optical coherences, ground hyperfine coherences) as
fast and local. In steady state the fast block f of L x + Gamma_loc x_th = 0 follows p exactly:
f = Y p with Y = -D^-1 C, for L = [[A, B], [C, D]] (slow rows and columns first). The transported
variable is sigma = s - B D^-1 f = K s with K = 1 + B D^-2 C: it obeys dsigma/dt = S K^-1 sigma
+ Gamma_loc sigma_th with S = A + B Y, and the readout sum_ge mu_ge rho_eg and the trace of the
full state are rows r K^-1 acting on sigma. Where S K^-1 has a growing mode (GROWTH_RATE_LIMIT) the
generator and rows use the plain Schur complement S (K = 1) instead.

When the basis has magnetic sublevels and the tabulated pumping is symmetric under m -> -m (the
production basis), build_pumping_table keeps one population per mirror pair (5 of the 8 of Rb87):
PumpingTable.orbit maps them back to every sublevel.
"""

import contextlib
import functools
import itertools
import math
import mmap
import os
import warnings
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg
from jax import Array

from alkalichi import disk_cache, elimination, native
from alkalichi.basis import Basis, build_basis
from alkalichi.constants import (
    DEFAULT_DETUNING_REFERENCE,
    DETUNING_REFERENCES,
    SPIN_EXCHANGE_CROSS_SECTION,
    TWO_BEAM_REFERENCES,
)
from alkalichi.doppler import doppler_mesh, hermite_mesh, hermite_points, uniform_mesh
from alkalichi.elimination import Counters
from alkalichi.liouvillian import (
    SuperOperators,
    _superoperators,
    build_superoperators,
    component_readouts,
    delta_m_sector,
    emission_rows,
    ground_projectors,
    hermitian_maps,
)
from alkalichi.rates import most_probable_speed
from alkalichi.steady import Drive, assemble_drives, assemble_liouvillian
from alkalichi.susceptibility import (
    Rates,
    _transfer_coefficients,
    check_no_transfer,
    check_transfer_switch,
    chi_prefactor,
    collision_rates,
    core_detuning,
    dark_transfer_field,
    rabi_frequency,
    transfer_fixed_point,
    voigt_target,
)
from alkalichi.table import (
    INTENSITY_MAX,
    INTENSITY_MIN,
    _check_cell,
    _check_converged,
    _check_trapping,
    _velocity_mesh,
    doppler_tolerance,
    production_basis,
    table_intensities,
    table_points,
)
from alkalichi.trapping import READOUT_ATOL

PUMPING_POINTS_PER_DECADE = 64  # log-I nodes per decade; the interpolation error scales as h^2 and was measured at 1e-4 relative chi with 64 per decade (150 C, -2 GHz, w 2.23 mm chi(I) map)
WAIST_FOR_RATES = 1.0  # m; collision_rates needs a waist for Gamma_t, which tier 2 replaces by local_rate
TWO_BEAM_LINES = (
    "D2",
    "D1",
)  # (fluid, defect) lines of the two-beam table; owner 2026-12-04
TWO_BEAM_POLARISATION = {
    "D2": "x",
    "D1": "y",
}  # crossed linear polarisations, beams co-propagating along z; owner 2026-12-04
TWO_BEAM_ISOTOPE = "Rb87"  # pure 87Rb cell; owner 2026-12-04
TWO_BEAM_RESOLUTION = (
    "zeeman"  # crossed beams need the Zeeman half-turn sector (512 coordinates)
)
FLUID_INTENSITY_MIN = 1e2  # W/m^2; lowest positive fluid node, 1.7e-4 of the 6.0e5 W/m^2 peak (5 W, 2.3 mm)
DEFECT_INTENSITY_MIN = 1e1  # W/m^2; lowest positive defect node, 4e-7 of the 2.5e7 W/m^2 peak (140 mW, 60 um)
DEFECT_INTENSITY_MAX = 3e7  # W/m^2; above the 2.5e7 W/m^2 peak of 140 mW at 60 um
TWO_BEAM_BATCH_ITEMS = (
    2**17
)  # (node, class) items per native call, about, at least one fluid node: their buffers take 0.2 GB
TWO_BEAM_POINTS_PER_DECADE = 8  # nodes per decade on both axes; bilinear error at the cell centres 1.7e-3 (D2) and 2.6e-3 (D1) of max |chi - chi(0)|, falling as h^2 (7.5e-4, 1.1e-3 at 12); built in 75 s (150 C, -8 / +2 GHz, tier-1 chi with Gamma_loc = Gamma_t at 2.3 mm, 17 classes)
PUMPING_CACHE_SIZE = 8  # tables build_pumping_table keeps on the production basis; about 2.7 MiB each at the defaults (386 nodes, 23 classes, 5 populations: generator 1.7 MiB, plus readout and trace)
TWO_BEAM_CACHE_SIZE = 2  # tables build_two_beam_table keeps in memory; the radial fit's is 0.8 GB (32 nodes per decade, fluid to 3e6 and defect to 3e8 W/m^2) and it alternates two
MESH_CHECK_NODES_PER_DECADE = 1  # of both axes, for the check of the default two-beam mesh; 2 and 4 give the same meshes (Rb87, 80 to 180 C, seven detuning pairs, defect to 3e7 and 1e8 W/m^2, measured 2026-12-22)
HERMITE_NODE_SHARE = (
    0.5  # of the uniform mesh's nodes; largest Gauss-Hermite rule worth its check
)
MESH_CHECK_REFINEMENT = (
    4  # steps of the check's reference mesh per step of the uniform one
)
MESH_CHECK_RATES = (
    1e3,
    1e5,
    math.inf,
)  # s^-1; relaxation rates of the check, around the transit rate |v|/w (1.3e5 at 2.23 mm and |v| = u) from slow atoms to the unpumped limit
MESH_REFINE_RATES = (
    1e3,
    1e5,
)  # s^-1; relaxation rates that judge the refined mesh. Classes enough there leave at most 1.1e-4 of contrast at 1e6 s^-1; at infinite rate the per-class switch of GROWTH_RATE_LIMIT, not the mesh, sets the error (47 cases, 80 to 170 C, 2026-12-22)
MESH_CONTRAST_SHARE = 1e-5  # of the contrast chi(I) - chi(0), an error of chi that the mesh of one beam and the refined one of two may keep; nonlocal_chi.SOLVE_TOLERANCE
MESH_TOLERANCE_SLACK = 2.0  # of doppler_tolerance, the same in weak field: uniform_mesh takes the smallest count within the tolerance, so its own error already sits near 1
MESH_TABLE_BYTES = 4e9  # largest table a refinement may make, and the size above which the default mesh warns: 1815 classes at 8 nodes per decade and the default ranges
REAL_BYTES = 8  # of a float64 item
COMPLEX_BYTES = 16  # of a complex128 item
GIGABYTE = 1e9  # bytes
PACKAGE_DIRECTORY = os.path.dirname(
    __file__
)  # frames a warning skips to point at the caller
PUMPING_CACHE_PREFIX = (
    "one-beam"  # file stem prefix of a PumpingTable in the disk cache
)
ONE_BEAM_TRAPPED_CACHE_PREFIX = (
    "one-beam-trapped"  # file stem prefix of a TrappedTable in the disk cache
)
TWO_BEAM_CACHE_PREFIX = (
    "two-beam"  # file stem prefix of a TwoBeamTable in the disk cache (disk_cache.key)
)
TRAPPING_RATE_MAX = 3.6e9  # s^-1; largest trapping rate R_trap,F of a TrappedTable: 5 times 7.2e8, which closed rates near resonance exceed (2.6e9 at 150 C, -0.5 GHz, 5 W, 2026-12-22)
TRAPPING_NODES = 21  # Chebyshev-Lobatto nodes per R axis; probe chi error at 21 against direct builds, rates 3e2 to 3.4e9 s^-1, of max |chi - chi(0, 0)|: 7e-8 (150 C, -2.5 GHz), 2e-5 (150 C, -0.25 GHz), 8e-5 (100 C, -0.25 GHz), 4e-9 at zero intensity (2026-12-22)
TRAPPED_GROUND_COUNT = 2  # ground hyperfine levels F of the production basis (Rb87 F = 1, 2); a TrappedTable serves no other count
EQUAL_RATES_RTOL = 1e-6  # relative difference below which two rates count as one: above float32 rounding (6e-8), a tenth of nonlocal_chi.SOLVE_TOLERANCE; unequal trapping rates of the two ground F move the slab's chi by about a quarter of their difference (12 % at 5e5 and 1e6 s^-1, 2026-12-28)
TRAPPED_READOUTS = 4  # readout tables of a TrappedSlice: chi's, the decay, the uptake and the trapping excitation
LASER_FACTOR = 1.0  # excitation rate = LASER_FACTOR * Omega * Im sum mu_ge rho_eg; from H = ... - (Omega / 2) d (liouvillian.py:9-26): d Tr(P_e rho)/dt = -i Tr(P_e [H, rho]) = i (Omega / 2) (conj(S) - S) = Omega Im S, S = sum mu_ge rho_eg
TRAPPING_BATCH_CLASSES = 512  # (rate pair, Doppler class) items eliminated per batch of build_trapped_table: a power of two, the class count all_class_factors compiles for
TRAPPING_POINTS_PER_DECADE = 8  # log-I nodes per decade of the coarse grid on which the R corrections are built; interpolation error 8.6e-4 worst (m1c)
TWO_BEAM_RATE_MAX = (
    2e8,
    5e7,
)  # s^-1; largest trapping rate of TWO_BEAM_LINES in a TwoBeamTrappedTable: closed rates reach 8e7 and 1.8e7 (150 C, -3.6 / +2.5 GHz, 5 W, 60 um defect, 2026-12-28)
RATE_DEGREE = 6  # largest total degree of the four-rate Chebyshev terms; chi error with 64 functions 4e-4 of the largest trapping change at 150 C, 1e-4 at degree 8 with 2.3 times the eliminations
RATE_FUNCTIONS = 64  # functions of the four rates kept: 48 leave 3e-3 of the largest change near resonance (120 C, -1.5 / +1.5 GHz), 64 leave 1e-3
RATE_SAMPLES = 255  # sets of rates eliminated for the 209 terms of degree 6; with zero rates a power of two, the class count all_class_factors compiles for
RATE_CANDIDATES = 6000  # random sets of rates the samples are chosen from
RATE_SMALL_DECADES = (
    2.5  # decades below the box over which candidates reach small rates
)
RATE_WEIGHT_FLOOR = 1e-3  # of the box in ln(1 + R / Gamma), where the fit turns from relative to absolute
RATE_SEED = 0  # of the candidates
RATE_BATCH_NODES = 64  # intensity nodes of a block of the build, of one class at every set of rates: 0.2 GB of buffers; two classes a block take 1.6 GB more, no faster (150 C, 2026-12-28)
NEAR_POLE = 3.0  # largest 1 / N = sqrt(1 + |column of K|^2) (_bounding) at zero rates, of any pair and coarse class, above which NEAR_POLE_NODES hold. The largest |column| is 1.7 at 150 C, -3.6 / +2.5 GHz, above 200 at 120 C, -1.5 / +1.5 GHz (2026-12-28)
STORED_NODES = (
    (3e4, math.inf),
    (1e5, math.inf),
)  # W/m^2, I_f then I_d: intensity nodes that keep the trapping change, of 8 per decade: every 4th below the first bound, every one from the second up, every 2nd between. chi errs by 1.8e-4 of the largest trapping change at 150 C, -3.6 / +2.5 GHz, as with every 2nd throughout
NEAR_POLE_NODES = (
    (0.0, 1e5),
    (1e5, 5e6),
)  # likewise near a pole of K; every 2nd throughout errs by 4.6e-2 at 120 C, -1.5 / +1.5 GHz
COARSE_CLASS_STEP = 24  # velocity classes per class of the trapping change: chi errs by 7.9e-4 of the largest change at 120 C, -1.5 / +1.5 GHz, 1813 classes (2026-12-28)
COARSE_CLASS_COUNT = 60  # classes up to which the trapping change keeps every one
CHANGE_BUFFER_CLASSES = 16  # velocity classes of the trapping change gathered in memory per write to its file: a page holds about 12, so class by class would dirty each page 115 times
CUBIC_POINTS = 4  # of a cubic interpolation
SAMPLE_NODE_STEP = (
    3  # coarse nodes per node of the sample that chooses the rate functions
)
SAMPLE_CLASSES = 24  # classes of that sample, about
TABLE_ROWS = (
    2 * len(TWO_BEAM_LINES) + 1
)  # real rows of a two-beam item after its generator: Re and Im of each readout, the trace
PHOTON_ROWS = (
    2 * len(TWO_BEAM_LINES) * TRAPPED_GROUND_COUNT
)  # its counters: decay and uptake of each line and ground F
TWO_BEAM_READOUTS = TRAPPED_READOUTS * len(
    TWO_BEAM_LINES
)  # readout tables of a TwoBeamSlice
SLICE_BATCH_ITEMS = (
    16384  # (node, class) items formed at a time by two_beam_slice: 0.1 GB of matrices
)
TRAPPED_CACHE_PREFIX = (
    "two-beam-trapped"  # file stem prefix of _TwoBeamChanges in the disk cache
)

GROWTH_RATE_LIMIT = 1.0  # s^-1; an item grows when its generator has an eigenvalue with real part above this; stable items reach 2.2e-7 (float64 roundoff of the trace mode), growing ones 1.76e4 and up (150 C, -8 / +2 GHz two-beam table, measured 2026-12-05)


def _growing(generator) -> np.ndarray:
    """Whether each generator (..., n, n) has an eigenvalue with real part above GROWTH_RATE_LIMIT."""
    return (
        np.linalg.eigvals(np.asarray(generator)).real.max(axis=-1) > GROWTH_RATE_LIMIT
    )


class LocalPumping(NamedTuple):
    """Ground-population dynamics of one velocity class at one intensity, on every ground sublevel.

    Attributes:
        generator: S K^-1, real (n_g, n_g); dsigma/dt = S K^-1 sigma + Gamma_loc sigma_th.
            S K^-1, or plain Schur S where S K^-1 has a growing mode (GROWTH_RATE_LIMIT).
        readout: Complex (n_g,); sum_ge mu_ge rho_eg of the full steady state per sigma component.
        trace: Real (n_g,); trace of the full state per sigma component (ones on the populations
            at Gamma_loc = 0).
        fields: Real (n_levels, n_g); the mean-field rows sup.transfer_rows[line] per sigma
            component (the partner-level populations) when rates.transfer_field is set, else None.
    """

    generator: Array
    readout: Array
    trace: Array
    fields: Array | None = None


class TransferTerms(NamedTuple):
    """Excitation-transfer terms of a PumpingTable, linearised about the tier-1 mean fields per node.

    The table's generator, readout and trace at node i are taken at the tier-1 fixed point
    mu*_i = reference[i] (transfer_fixed_point on the table's Doppler mesh, transit replaced
    by Gamma_loc). At another mean field mu (Rates.transfer_field), each array X becomes
    X_i + sum_j d_j dX_i/dd_j with d_j = (mu - mu*_i)[coordinates[j]]: the derivative j is
    along e_c - e_last, c = coordinates[j] and last the population of the highest ground F,
    which keeps sum mu (the Doppler weight sum; contract_transfer). The coordinates are every
    component of the (n_levels,) field (liouvillian.transfer_levels) but that one.

    Attributes:
        reference: mu*(I) per node, (n_nodes, n_levels); at I = 0 the dark field times the
            sum of the Doppler weights.
        coordinates: Indices of the free components of the field, (n_dir,) = (n_levels - 1,).
        generator: dS/dd_j per node and class, (n_nodes, n_dir, n_velocity, n_g, n_g), s^-1.
        readout: d readout/dd_j, scaled as PumpingTable.readout, (n_nodes, n_dir, n_velocity, n_g).
        trace: d trace/dd_j, (n_nodes, n_dir, n_velocity, n_g).
        rows: Mean-field rows times the Doppler weight, (n_nodes, 1 + n_dir, n_velocity,
            n_levels, n_g): at mu*, then d/dd_j. The mean fields of populations F_v are
            sum_v (rows_v . F_v) / (trace_v . F_v), as chi.
    """

    reference: np.ndarray
    coordinates: np.ndarray
    generator: np.ndarray
    readout: np.ndarray
    trace: np.ndarray
    rows: np.ndarray


class _PumpingSettings(NamedTuple):
    """The build_pumping_table arguments other than the cell and basis; hashable, so the cache key."""

    detuning_reference: str
    local_rate: float
    intensity_min: float
    intensity_max: float
    points_per_decade: int
    n_velocity: int | None
    use_reflection: bool


@dataclass(frozen=True)
class PumpingTable:
    """Local pumping of every Doppler class on intensity nodes [0, I_min, ..., I_max].

    chi of a pixel whose class-j transported populations are sigma_j (the slaved populations plus
    the excited share that relaxes into them, alkalichi.pumping._eliminate) is
    sum_j (readout_j . sigma_j) / (trace_j . sigma_j).

    The n_g kept populations of a class map to its n_sublevels ground sublevels (basis.ground
    order) through orbit: ``orbit @ p`` for one vector such as thermal, and
    ``np.einsum("sg,vg...->vs...", table.orbit, deviation)`` for a SlabState.deviation on the
    box (unpack a packed one first with alkalichi.native.unpack). Row s of the result is the
    sublevel basis.ground[s], labelled basis.labels[basis.ground[s]] (.f, .m); kept column k is
    the row ``orbit[:, k].argmax()``. When the table is reflection-reduced (build_pumping_table),
    each kept component is the population of ONE representative sublevel (the first of its
    m -> -m pair in basis.ground order: m <= 0 in the production basis); its mirror has the same
    value, and the pair's total is twice it. This holds for p, thermal, source, S p and
    SlabState.deviation (alkalichi.slab). The columns of generator, readout and trace
    act on these components with the pair's two columns summed, so readout . p, trace . p and
    chi equal those of the full populations. The solver's relative residual then weights each
    mirror pair once, so SOLVE_TOLERANCE bounds a norm within sqrt(2) of the full one.
    Unreduced, orbit is the identity and n_g = n_sublevels.

    Attributes:
        intensities: Nodes, W/m^2: 0 then logspace(I_min, I_max); (n_nodes,).
        generator: S K^-1 per node and class, real (n_nodes, n_velocity, n_g, n_g), s^-1.
            S K^-1, or plain Schur S where S K^-1 has a growing mode (GROWTH_RATE_LIMIT).
        readout: chi per population, including chi_prefactor, the Doppler weight and 1/Omega;
            at the I = 0 node it is the exact Omega -> 0 limit. Complex (n_nodes, n_velocity, n_g).
        trace: Trace row per node and class, real (n_nodes, n_velocity, n_g).
        thermal: Thermal ground populations p_th, (n_g,).
        source: Gamma_loc p_th, s^-1 (n_g,).
        orbit: Map from the kept populations to every ground sublevel, (n_sublevels, n_g): 1 at
            a representative and at its mirror, 0 elsewhere; the identity when not reduced.
        local_rate: Gamma_loc, s^-1; 0 when transport replaces transit.
        speed: Most probable speed u = sqrt(2 k_B T / m), m/s.
        spin_exchange_rate: R_SE in the generator, s^-1.
        fixed_trapping: rates.trapping of the build, s^-1: one rate per ground F, (n_F,), or
            the one rate of every F, (1,).
        temperature: Cell temperature, K.
        detuning: Lab detuning from detuning_reference, Hz.
        detuning_reference: Name of the absolute reference of the detuning.
        isotope: Isotope name.
        line: D line name.
        wavelength: Vacuum wavelength of the line, m.
        resolution: Level resolution of the basis.
        n_velocity: Number of Doppler nodes.
        velocities: Doppler nodes x = v_z / u, (n_velocity,): the uniform doppler_mesh for an
            explicit n_velocity, else the default mesh of table._velocity_mesh (Gauss-Hermite off resonance,
            graded near it, and checked on chi(I)) at MESH_CONTRAST_SHARE.
        weights: Doppler weights of the nodes, (n_velocity,); readout already carries them.
        transfer: The excitation transfer linearised about mu*(I) (TransferTerms) when the
            rates carry it (rates.transfer_field set); generator, readout and trace are then
            those at mu*(I), so using them alone freezes the local mean fields at tier 1's.
            None without the transfer.
    """

    intensities: np.ndarray
    generator: np.ndarray
    readout: np.ndarray
    trace: np.ndarray
    thermal: np.ndarray
    source: np.ndarray
    orbit: np.ndarray
    local_rate: float
    speed: float
    spin_exchange_rate: float
    fixed_trapping: np.ndarray
    temperature: float
    detuning: float
    detuning_reference: str
    isotope: str
    line: str
    wavelength: float
    resolution: str
    n_velocity: int
    velocities: np.ndarray
    weights: np.ndarray
    transfer: TransferTerms | None = None


def slow_fast_indices(
    basis: Basis, sup: SuperOperators
) -> tuple[np.ndarray, np.ndarray]:
    """Indices in x of the ground populations (slow) and of every other coordinate (fast).

    The populations are x[:n] in level order (liouvillian.py), so the ground populations sit at
    basis.ground.

    Raises:
        ValueError: If the thermal source has a fast component (it must be ground populations only).
    """
    slow = np.asarray(basis.ground)
    fast = np.setdiff1d(np.arange(sup.thermal.size), slow)
    if np.any(sup.thermal[fast] != 0):
        raise ValueError("thermal source must sit on the ground populations only")
    else:
        return slow, fast


def local_pumping(
    rabi,
    *,
    sup: SuperOperators,
    line: str,
    detuning,
    rates: Rates,
    slow: np.ndarray,
    fast: np.ndarray,
) -> LocalPumping:
    """Exact Schur-complement elimination of the fast variables at one Rabi frequency.

    rates.transit is the local relaxation Gamma_loc applied to every coordinate, as in tier 1.

    Args:
        rabi: Rabi frequency Omega, rad/s.
        sup: Superoperators of the basis.
        line: Driven line.
        detuning: Class detuning Delta, rad/s.
        rates: Collision rates; transit = Gamma_loc.
        slow: Indices of the ground populations in x.
        fast: Indices of the other coordinates in x.

    Returns:
        The LocalPumping of the class; with rates.transfer_field set, the excitation transfer
        at that field and its mean-field rows (fields).

    Raises:
        ValueError: If rates.transfer_field is set and sup has no excitation-transfer terms
            on line.
    """
    if rates.transfer_field is None:
        transfer, extra = None, ()
    else:
        transfer = _transfer_coefficients(sup, line, rates)
        extra = tuple(sup.transfer_rows[line])
    liouvillian = assemble_liouvillian(
        sup,
        line,
        detuning,
        rabi,
        rates.self_broadening,
        rates.transit,
        rates.ground_relaxation,
        rates.trapping,
        transfer,
    )
    generator, (readout, trace, *fields) = _eliminate(
        liouvillian, (sup.readout[line], sup.trace_row, *extra), slow, fast
    )
    return LocalPumping(
        generator=generator,
        readout=readout,
        trace=trace,
        fields=jnp.stack(fields) if fields else None,
    )


def _eliminate(
    liouvillian: Array, rows: tuple, slow: np.ndarray, fast: np.ndarray
) -> tuple[Array, tuple]:
    """Generator and rows of the transported variable sigma = s - B D^-1 f.

    With L = [[A, B], [C, D]], Y = -D^-1 C and K = 1 + B D^-2 C = 1 - B D^-1 Y, the slow block
    obeys sigma' = (A + B Y) K^-1 sigma and a row r reads (r_s + r_f Y) K^-1 sigma. sigma counts
    each ground state plus the excited population and coherence that will relax into it; it does
    not jump when an atom enters the beam, so slaving no longer over-pumps.

    Args:
        liouvillian: L, real (n, n).
        rows: Rows r acting on the full state x.
        slow: Indices of the slow coordinates in x.
        fast: Indices of the other coordinates in x.

    Returns:
        The generator (A + B Y) K^-1 and, per row, (r_slow + r_fast Y) K^-1; where that generator
        has an eigenvalue with real part above GROWTH_RATE_LIMIT, the plain Schur A + B Y and
        r_slow + r_fast Y (K = 1) instead. A trace row of the
        full state becomes ones on the slow populations and zeros on the slow coherences, and
        that trace row annihilates the generator, when Gamma_loc = 0.
    """
    a = liouvillian[np.ix_(slow, slow)]
    b = liouvillian[np.ix_(slow, fast)]
    c = liouvillian[np.ix_(fast, slow)]
    d = liouvillian[np.ix_(fast, fast)]
    lu = jax.scipy.linalg.lu_factor(d)
    slaved = -jax.scipy.linalg.lu_solve(lu, c)
    k_t = (jnp.eye(len(slow)) - b @ jax.scipy.linalg.lu_solve(lu, slaved)).T
    plain = a + b @ slaved
    plain_rows = tuple(row[slow] + row[fast] @ slaved for row in rows)
    corrected = jnp.linalg.solve(k_t, plain.T).T
    grows = (
        jnp.max(jnp.linalg.eigvals(jax.lax.stop_gradient(corrected)).real)
        > GROWTH_RATE_LIMIT
    )
    return jnp.where(grows, plain, corrected), tuple(
        jnp.where(grows, p, jnp.linalg.solve(k_t, p)) for p in plain_rows
    )


def _readout_only(rabi, **kwargs) -> Array:
    """Readout row of local_pumping, for its Omega derivative."""
    return local_pumping(rabi, **kwargs).readout


def zero_field_pumping(**kwargs) -> LocalPumping:
    """local_pumping at Omega = 0, with the readout replaced by its exact derivative d/dOmega.

    The readout vanishes at Omega = 0; its slope is chi per population per unit Omega.
    """
    at_zero = local_pumping(jnp.zeros(()), **kwargs)
    slope = jax.jvp(
        functools.partial(_readout_only, **kwargs), (jnp.zeros(()),), (jnp.ones(()),)
    )[1]
    return at_zero._replace(readout=slope)


def _per_rabi(rabi, **kwargs) -> LocalPumping:
    """local_pumping with the readout divided by Omega (Omega > 0)."""
    local = local_pumping(rabi, **kwargs)
    return local._replace(readout=local.readout / rabi)


def _class_detunings(delta, rates: Rates, velocities) -> np.ndarray:
    """Detuning delta - k u x of each Doppler class."""
    return delta - float(rates.doppler_width) * np.asarray(velocities)


def _node_pumping(rabi, *, detunings, **kwargs) -> LocalPumping:
    """local_pumping of every class at one Rabi frequency > 0, readout per unit Omega."""
    return jax.vmap(lambda det: _per_rabi(rabi, detuning=det, **kwargs))(detunings)


def _zero_node_pumping(*, detunings, **kwargs) -> LocalPumping:
    """zero_field_pumping of every class."""
    return jax.vmap(lambda det: zero_field_pumping(detuning=det, **kwargs))(detunings)


@functools.partial(jax.jit, static_argnames=("line", "slow", "fast"))
def _node_map(
    rabi, *, detunings, sup: SuperOperators, rates: Rates, line: str, slow, fast
) -> LocalPumping:
    """_node_pumping at each Rabi frequency, compiled once per shape and indices.

    Args:
        rabi: Rabi frequencies of the nodes, rad/s, (n_nodes,).
        detunings: Class detunings, rad/s, (n_velocity,).
        sup: Superoperators of the basis.
        rates: Collision rates; transit = Gamma_loc.
        line: Driven line.
        slow: Indices of the ground populations in x, a tuple (static).
        fast: Indices of the other coordinates in x, a tuple (static).

    Returns:
        The pumping per node and class.
    """
    kwargs = {"sup": sup, "line": line, "rates": rates, "detunings": detunings}
    node = functools.partial(
        _node_pumping, slow=np.asarray(slow), fast=np.asarray(fast), **kwargs
    )
    return jax.lax.map(node, rabi)


@functools.partial(jax.jit, static_argnames=("line", "slow", "fast"))
def _zero_nodes(
    *, detunings, sup: SuperOperators, rates: Rates, line: str, slow, fast
) -> LocalPumping:
    """_zero_node_pumping compiled (eager, its jvp costs 0.85 s on the first call); see _node_map."""
    kwargs = {"sup": sup, "line": line, "rates": rates, "detunings": detunings}
    return _zero_node_pumping(slow=np.asarray(slow), fast=np.asarray(fast), **kwargs)


def _split_nodes(rabi, split, factors, *, edge: bool) -> tuple[Any, Any]:
    """elimination.native_nodes at each node (rabi (n_nodes, n_lines)); node_map without the library.

    Args:
        rabi: Rabi frequencies per node and line, rad/s.
        split: elimination.fast_split of the table.
        factors: elimination.all_class_factors of the split's blocks and the class detunings.
        edge: Whether a node may have a line at Omega = 0 (node_map). With the library it is not
            used: the native kernel takes the slope wherever an Omega is exactly 0.

    Returns:
        Generator (n_nodes, n_velocity, n_out, n_out) and rows (n_nodes, n_velocity,
        n_lines + 1, n_out), on the split's kept slow coordinates.
    """
    if native.available():
        return _native_split_nodes(rabi, split, factors)
    else:
        generator, rows = elimination.node_map(
            rabi, factors=factors, split=split.blocks, edge=edge
        )
        return _plain_schur_where_growing(generator, rows, rabi, split, factors, edge)


def _native_split_nodes(rabi, split, factors) -> tuple[np.ndarray, np.ndarray]:
    """elimination.native_nodes, with the plain Schur complement (K = 1) on the items whose generator grows.

    On a lone block the kernel itself does it, item by item, from the same factored S_O. The
    blocks of a pair take the same K: their growing items are computed again, with K = 1.

    Raises:
        RuntimeError: If a generator still has an eigenvalue above GROWTH_RATE_LIMIT (a non-finite
            generator counts as growing).
    """
    rabi = np.asarray(rabi, dtype=float)
    alone = len(split.blocks) == 1
    generator, rows, growth = elimination.native_nodes(
        rabi,
        factors,
        split.blocks,
        growth_limit=GROWTH_RATE_LIMIT if alone else np.inf,
    )
    bad = growth > GROWTH_RATE_LIMIT
    if alone:
        _check_growth(int(bad.sum()))
    elif bad.any():
        nodes = np.flatnonzero(bad.any(axis=1))
        plain, plain_rows, growth = elimination.native_nodes(
            rabi[nodes], factors, split.blocks, plain=bad[nodes]
        )
        _check_growth(int((growth > GROWTH_RATE_LIMIT).sum()))
        _put_plain(generator, rows, nodes, bad[nodes], plain, plain_rows)
    return generator, rows


def _check_growth(still: int) -> None:
    """Raise RuntimeError if still > 0 items grow after the plain Schur complement."""
    if still > 0:
        raise RuntimeError(
            f"{still} items still have a generator eigenvalue above GROWTH_RATE_LIMIT = {GROWTH_RATE_LIMIT} s^-1"
        )


def _put_plain(generator, rows, nodes, mask, plain, plain_rows) -> None:
    """Overwrite in place the items mask (n, n_velocity) of the nodes of generator and rows by the plain ones."""
    generator[nodes] = np.where(
        mask[..., None, None], np.asarray(plain), generator[nodes]
    )
    rows[nodes] = np.where(mask[..., None, None], np.asarray(plain_rows), rows[nodes])


def _plain_schur_where_growing(
    generator, rows, rabi, split, factors, edge: bool
) -> tuple[Array, Array]:
    """Generator and rows with the plain Schur complement (K = 1) on the items whose generator grows.

    Raises:
        RuntimeError: If a generator still has an eigenvalue above GROWTH_RATE_LIMIT.
    """
    bad = _growing(generator)
    if bad.any():
        nodes = np.flatnonzero(bad.any(axis=1))
        plain, plain_rows = elimination.node_map(
            rabi[nodes],
            factors=factors,
            split=split.blocks,
            edge=edge,
            slaving_correction=False,
        )
        generator = np.array(generator)
        rows = np.array(rows)
        _put_plain(generator, rows, nodes, bad[nodes], plain, plain_rows)
    _check_growth(int(_growing(generator).sum()))
    return jnp.asarray(generator), jnp.asarray(rows)


def _local_nodes(rabi, split, **kwargs) -> tuple[LocalPumping, LocalPumping]:
    """Pumping at zero intensity and at each Rabi frequency (n_nodes,), per class.

    Through elimination.node_map when split is not None, else through _eliminate.

    Args:
        rabi: Rabi frequencies of the positive nodes, rad/s.
        split: elimination.fast_split of the table, or None.
        **kwargs: The arguments of _node_map but rabi.

    Returns:
        The pumping at zero intensity and at the nodes, readouts per unit Omega.
    """
    if split is None:
        return _zero_nodes(**kwargs), _node_map(rabi, **kwargs)
    else:
        factors = elimination.all_class_factors(
            split.blocks, kwargs["detunings"][:, None]
        )
        zero, nodes = (
            _split_nodes(r, split, factors, edge=edge)
            for r, edge in ((np.zeros((1, 1)), True), (rabi[:, None], False))
        )
        return LocalPumping(zero[0][0], zero[1][0, :, 0], zero[1][0, :, 1].real), (
            LocalPumping(nodes[0], nodes[1][..., 0, :], nodes[1][..., 1, :].real)
        )


def _stack_nodes(
    zero: LocalPumping, nodes: LocalPumping, scale: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generator, readout and trace on [0] + the positive nodes; the readout times scale per class.

    Args:
        zero: Pumping at zero intensity, per class.
        nodes: Pumping at the positive nodes, per node and class.
        scale: chi prefactor times the Doppler weight, per class.

    Returns:
        generator (n_nodes, n_velocity, n_g, n_g), readout and trace (n_nodes, n_velocity, n_g).
    """
    generator = np.concatenate(
        [np.asarray(zero.generator)[None], np.asarray(nodes.generator)]
    )
    readout = scale[:, None] * np.concatenate(
        [np.asarray(zero.readout)[None], np.asarray(nodes.readout)]
    )
    trace = np.concatenate([np.asarray(zero.trace)[None], np.asarray(nodes.trace)])
    return generator, readout, trace


def _field_pumping(
    field, *, rabi, rates: Rates, **kwargs
) -> tuple[LocalPumping, LocalPumping]:
    """_node_pumping (rabi > 0) or _zero_node_pumping (rabi None) of every class at rates.transfer_field = field, twice (jax.jacfwd's value and aux)."""
    moved = rates._replace(transfer_field=field)
    if rabi is None:
        local = _zero_node_pumping(rates=moved, **kwargs)
    else:
        local = _node_pumping(rabi, rates=moved, **kwargs)
    return local, local


def _linearised(field, rabi, **kwargs) -> tuple[LocalPumping, LocalPumping]:
    """The jax.jacfwd of _field_pumping in the field (trailing axis (n_levels,)), and its value."""
    return jax.jacfwd(
        functools.partial(_field_pumping, rabi=rabi, **kwargs), has_aux=True
    )(field)


@functools.partial(jax.jit, static_argnames=("line", "slow", "fast"))
def _transfer_map(
    rabi, fields, *, detunings, sup: SuperOperators, rates: Rates, line: str, slow, fast
) -> tuple[tuple[LocalPumping, LocalPumping], tuple[LocalPumping, LocalPumping]]:
    """_linearised at the I = 0 node and at each Rabi frequency, compiled once per shape and indices.

    Args:
        rabi: Rabi frequencies of the positive nodes, rad/s, (n_nodes - 1,).
        fields: Mean fields of every node, the I = 0 node first, (n_nodes, n_levels).
        detunings: Class detunings, rad/s, (n_velocity,).
        sup: Superoperators of the basis, with transfer terms on line.
        rates: Collision rates; transit = Gamma_loc.
        line: Driven line.
        slow: Indices of the ground populations in x, a tuple (static).
        fast: Indices of the other coordinates in x, a tuple (static).

    Returns:
        (derivatives, values) at I = 0 (readout slopes) and at the positive nodes (readouts per
        unit Omega), as _local_nodes.
    """
    kwargs = {
        "sup": sup,
        "line": line,
        "rates": rates,
        "detunings": detunings,
        "slow": np.asarray(slow),
        "fast": np.asarray(fast),
    }
    zero = _linearised(fields[0], None, **kwargs)
    nodes = jax.lax.map(lambda pair: _linearised(*pair, **kwargs), (fields[1:], rabi))
    return zero, nodes


def _directional(zero, nodes, coordinates: np.ndarray, last: int) -> np.ndarray:
    """Derivatives along e_c - e_last of the I = 0 node and the positive nodes, (n_nodes, n_dir, ...).

    Args:
        zero: jax.jacfwd at I = 0, (..., n_levels).
        nodes: jax.jacfwd at the positive nodes, (n_nodes - 1, ..., n_levels).
        coordinates: Free components c of the field.
        last: Index of the constrained component.
    """
    stacked = np.concatenate([np.asarray(zero)[None], np.asarray(nodes)])
    return np.moveaxis(stacked[..., coordinates] - stacked[..., last, None], -1, 1)


def _transfer_nodes(
    positive: np.ndarray, *, basis: Basis, delta, mesh, **kwargs
) -> tuple[LocalPumping, LocalPumping, TransferTerms]:
    """Pumping at the tier-1 mean fields mu*(I) of each node, and its TransferTerms before scaling.

    Args:
        positive: Positive node intensities, W/m^2.
        basis: Level basis.
        delta: Core detuning, rad/s.
        mesh: The table's Doppler nodes and weights.
        **kwargs: The arguments of _node_map but rabi (rates with transit = Gamma_loc).

    Returns:
        The pumping at I = 0 and at the positive nodes (as _local_nodes, at mu*), and the
        TransferTerms with readouts per unit Omega and rows without the Doppler weight.

    Raises:
        RuntimeError: If a fixed point did not converge (TRANSFER_MAX_STEPS).
    """
    sup, line, rates = kwargs["sup"], kwargs["line"], kwargs["rates"]
    points = jax.lax.map(
        functools.partial(
            transfer_fixed_point,
            basis=basis,
            sup=sup,
            line=line,
            delta=delta,
            rates=rates,
            mesh=tuple(jnp.asarray(a) for a in mesh),
        ),
        jnp.asarray(positive),
    )
    _check_converged(np.asarray(points.converged))
    # the I = 0 fixed point on the mesh's raw weights (sum 1 + 1.3e-6 at 13 classes)
    dark = np.asarray(
        dark_transfer_field(basis, line, rates.fine_structure is not None)
    ) * float(np.sum(mesh[1]))
    reference = np.concatenate([dark[None], np.asarray(points.field)])
    rabi = rabi_frequency(jnp.asarray(positive), basis.reduced_dipole[line])
    (zero_slope, zero), (slope, nodes) = _transfer_map(rabi, reference, **kwargs)
    last = len(ground_projectors(basis)) - 1  # the highest ground F
    coordinates = np.delete(np.arange(reference.shape[1]), last)
    derivatives = [
        _directional(a, b, coordinates, last)
        for a, b in zip(
            (
                zero_slope.generator,
                zero_slope.readout,
                zero_slope.trace,
                zero_slope.fields,
            ),
            (slope.generator, slope.readout, slope.trace, slope.fields),
            strict=True,
        )
    ]
    values = np.concatenate([np.asarray(zero.fields)[None], np.asarray(nodes.fields)])
    return (
        zero,
        nodes,
        TransferTerms(
            reference,
            coordinates,
            *derivatives[:3],
            np.concatenate([values[:, None], derivatives[3]], axis=1),
        ),
    )


def _scaled_transfer(
    terms: TransferTerms, scale: np.ndarray, weights: np.ndarray
) -> TransferTerms:
    """The readout derivatives times scale and the rows times the Doppler weights, per class."""
    return terms._replace(
        readout=scale[:, None] * terms.readout,
        rows=weights[:, None, None] * terms.rows,
    )


def _reduced_transfer(
    terms: TransferTerms, reps: np.ndarray, orbit: np.ndarray
) -> TransferTerms:
    """TransferTerms on the kept populations reps, the columns summed by orbit (as the table's)."""
    return terms._replace(
        generator=terms.generator[..., reps, :] @ orbit,
        readout=terms.readout @ orbit,
        trace=terms.trace @ orbit,
        rows=terms.rows @ orbit,
    )


def _is_transfer_symmetric(
    p: np.ndarray, terms: TransferTerms, generator, readout, trace
) -> bool:
    """True if p commutes with every derivative of S and fixes the derivative and mean-field rows.

    Each derivative's residual is compared with native.REFLECTION_RTOL times the largest entry
    of the table array it adds to (a step |d| <= 1): at Gamma_loc = 0 the trace derivatives
    are rounding alone, so their own scale is no measure.
    """
    within = native.within_reflection_rtol
    return (
        within(p @ terms.generator - terms.generator @ p, generator)
        and within(terms.readout @ p - terms.readout, readout)
        and within(terms.trace @ p - terms.trace, trace)
        and within(terms.rows @ p - terms.rows, terms.rows)
    )


def contract_transfer(table: PumpingTable, fields) -> tuple[Array, ...]:
    """The table's generator, readout, trace and mean-field rows at given mean fields, per field.

    X(I_i, mu_k) = X_i + sum_j (mu_k - mu*_i)[c_j] dX_i/dd_j (TransferTerms), for each
    node i and each field k: the tables of a slab whose second node axis indexes the fields.

    Args:
        table: A PumpingTable with transfer terms.
        fields: Mean fields (n_fields, n_levels).

    Returns:
        generator (n_nodes, n_fields, n_velocity, n_g, n_g), readout and trace (n_nodes,
        n_fields, n_velocity, n_g) and rows (n_nodes, n_fields, n_velocity, n_levels, n_g).

    Raises:
        ValueError: If the table has no transfer terms.
    """
    terms = table.transfer
    if terms is None:
        raise ValueError(
            "contract_transfer needs a table built with the excitation transfer"
        )
    else:
        return _contracted_transfer(
            jnp.asarray(fields),
            jnp.asarray(terms.reference),
            terms.coordinates,
            (table.generator, table.readout, table.trace, terms.rows[:, 0]),
            (terms.generator, terms.readout, terms.trace, terms.rows[:, 1:]),
        )


@jax.jit
def _contracted_transfer(fields, reference, coordinates, values, derivatives):
    """contract_transfer on arrays: each value (n_nodes, ...) plus its derivatives (n_nodes, n_dir, ...) times the steps."""
    n_nodes, n_fields = reference.shape[0], fields.shape[0]
    steps = (
        fields.reshape(n_fields, -1)[None, :, coordinates]
        - reference.reshape(n_nodes, -1)[:, None, coordinates]
    )
    return tuple(
        value[:, None] + jnp.einsum("ikj,ij...->ik...", steps, derivative)
        for value, derivative in zip(values, derivatives, strict=True)
    )


def _ground_reflection(basis: Basis, slow: np.ndarray) -> np.ndarray | None:
    """Permutation m -> -m of the ground populations, (n_g, n_g); None if a level has no m.

    It is the ground-population block of native.reflection: populations map to populations,
    with sign +1.

    Args:
        basis: The basis of the table.
        slow: Indices of the ground populations in the Liouville vector.

    Returns:
        The 0/1 permutation matrix, or None when native.reflection has none for the basis.
    """
    p = native.reflection(basis)
    if p is None:
        return None
    else:
        return p[np.ix_(slow, slow)]


def _is_table_symmetric(
    p: np.ndarray,
    generator: np.ndarray,
    readout: np.ndarray,
    trace: np.ndarray,
    thermal: np.ndarray,
) -> bool:
    """True if p commutes with every tabulated S and fixes the readout and trace rows and p_th.

    Each residual is compared with native.REFLECTION_RTOL times the largest entry of its array,
    over all nodes and classes, as native._is_reflection_symmetric does for the Liouvillian.

    Args:
        p: Ground permutation (n_g, n_g), from _ground_reflection.
        generator: S, (..., n_g, n_g).
        readout: Readout rows, (..., n_g).
        trace: Trace rows, (..., n_g).
        thermal: Thermal populations, (n_g,).
    """
    return (
        native.within_reflection_rtol(p @ generator - generator @ p, generator)
        and native.within_reflection_rtol(readout @ p - readout, readout)
        and native.within_reflection_rtol(trace @ p - trace, trace)
        and native.within_reflection_rtol(p @ thermal - thermal, thermal)
    )


def _reflection_orbit(
    p: np.ndarray | None,
    generator: np.ndarray,
    readout: np.ndarray,
    trace: np.ndarray,
    thermal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Kept populations and orbit basis: native.orbit_basis(p) if the table is symmetric under p.

    Args:
        p: Ground permutation from _ground_reflection, or None for no reduction.
        generator: S, (..., n_g, n_g).
        readout: Readout rows, (..., n_g).
        trace: Trace rows, (..., n_g).
        thermal: Thermal populations, (n_g,).

    Returns:
        Indices of the representatives and the (n_g, n_kept) orbit basis; every population and
        the identity when p is None or the arrays break the symmetry.
    """
    if p is not None and _is_table_symmetric(p, generator, readout, trace, thermal):
        return native.orbit_basis(p)
    else:
        return np.arange(thermal.size), np.eye(thermal.size)


def build_pumping_table(
    temperature: float,
    detuning: float,
    *,
    basis: Basis | None = None,
    detuning_reference: str = DEFAULT_DETUNING_REFERENCE,
    local_rate: float = 0.0,
    rates: Rates | None = None,
    intensity_min: float = INTENSITY_MIN,
    intensity_max: float = INTENSITY_MAX,
    points_per_decade: int = PUMPING_POINTS_PER_DECADE,
    n_velocity: int | None = None,
    use_reflection: bool = True,
    cache: bool = True,
) -> PumpingTable:
    """Tabulate the local ground-population pumping of one line on [0] + a log-I grid.

    With use_reflection, a basis with magnetic sublevels whose tabulated S, readout, trace and
    p_th are symmetric under m -> -m (_is_table_symmetric) keeps one population per mirror
    pair: 5 of the 8 of the production basis. chi is unchanged; PumpingTable.orbit maps the
    kept populations back to every sublevel. Otherwise every population is kept, silently:
    table.orbit.shape (n_sublevels, n_g) tells whether the table was reduced.

    Without basis, the table is cached on disk as build_two_beam_table's, on the arguments, the
    collision rates and alkalichi's code, and its arrays are read-only. Without rates either, the
    PUMPING_CACHE_SIZE latest also stay in memory: an equal call returns the same table.

    Args:
        temperature: Cell temperature, K.
        detuning: Lab detuning from detuning_reference, Hz.
        basis: Level basis; defaults to the production basis (Rb87 D2, Zeeman sector).
        detuning_reference: Name of the absolute reference of the detuning.
        local_rate: Gamma_loc, s^-1: tier-1 style relaxation to thermal of every coordinate.
            0 (default) when transport replaces transit; Gamma_t with transport off is tier 1.
        rates: Rates of the cell; defaults to collision_rates at temperature. Its transit is
            always replaced by local_rate. Pass rates._replace(trapping=R_trap) for a fixed
            radiation-trapping rate (tier 2 has no trapping closure).
            collision_rates(..., isotope_fraction=eta) gives a natural-abundance or
            enriched cell (the table does not record eta).
        intensity_min: Lowest positive node, W/m^2.
        intensity_max: Highest node, W/m^2; intensities above it are clamped.
        points_per_decade: Nodes per decade of intensity.
        n_velocity: Doppler mesh size: a count gives the uniform trapezoid
            doppler_mesh(n_velocity); None (default) gives the default mesh of table._velocity_mesh
            (Gauss-Hermite off resonance, graded near it, and checked on chi(I)), with Gamma_t
            replaced by local_rate: chi is held to the tier-1 doppler_tolerance or to
            MESH_CONTRAST_SHARE of its contrast, the looser one. The table records the nodes and
            weights.
        use_reflection: Keep one population per m -> -m pair when the table is symmetric;
            False keeps every sublevel.
        cache: False builds the table anew and stores nothing (timings, tests that patch a kernel).

    Returns:
        The PumpingTable.

    Raises:
        ValueError: On a non-positive temperature, a non-finite detuning, invalid node
            arguments, a thermal source off the ground populations, a negative
            rates.trapping or a rate that is not finite, if a transfer rate is set with transfer_field None
            (check_transfer_switch), or if rates.transfer_field is set and the basis has no
            transfer terms on the line.
        RuntimeError: If a tier-1 excitation-transfer fixed point did not converge.
    """
    _check_cell(temperature, detuning)
    settings = _PumpingSettings(
        detuning_reference,
        float(local_rate),
        float(intensity_min),
        float(intensity_max),
        points_per_decade,
        n_velocity,
        use_reflection,
    )
    if basis is None and cache:
        cell = float(temperature), float(detuning)
        return (
            _production_table(*cell, settings)
            if rates is None
            else _stored_table(*cell, rates, settings)
        )
    else:
        default = production_basis() if basis is None else basis
        return _pumping_table(temperature, detuning, default, rates, settings)


@functools.lru_cache(maxsize=PUMPING_CACHE_SIZE)
def _production_table(
    temperature: float, detuning: float, settings: _PumpingSettings
) -> PumpingTable:
    """_stored_table with the line's collision_rates, memoised."""
    line = DETUNING_REFERENCES[settings.detuning_reference].line
    rates = collision_rates(production_basis(), line, temperature, WAIST_FOR_RATES)
    return _stored_table(temperature, detuning, rates, settings)


def _stored_table(
    temperature: float, detuning: float, rates: Rates, settings: _PumpingSettings
) -> PumpingTable:
    """_pumping_table on the production basis: from the disk cache, else built and stored; its arrays are read-only."""
    stem = disk_cache.key(
        PUMPING_CACHE_PREFIX, temperature, detuning, settings, _rate_values(rates)
    )
    table = disk_cache.load(stem)
    if not isinstance(table, PumpingTable):
        table = disk_cache.store(
            stem,
            _pumping_table(temperature, detuning, production_basis(), rates, settings),
        )
    _set_read_only(table)
    return table


def _rate_values(rates: Rates) -> tuple:
    """Each rate's value for a cache key: a number or nested lists of them, None for a field that is not set."""
    return tuple(
        None if rate is None else np.asarray(rate, dtype=float).tolist()
        for rate in rates
    )


def _set_read_only(table: "PumpingTable | TrappedTable") -> None:
    """Forbid writing to the table's NumPy arrays, which later equal calls may share."""
    for value in vars(table).values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False


def _pumping_table(
    temperature: float,
    detuning: float,
    basis: Basis,
    rates: Rates | None,
    settings: _PumpingSettings,
) -> PumpingTable:
    """build_pumping_table on a given basis, after _check_cell (see there)."""
    (
        detuning_reference,
        local_rate,
        intensity_min,
        intensity_max,
        points_per_decade,
        n_velocity,
        use_reflection,
    ) = settings
    line = DETUNING_REFERENCES[detuning_reference].line
    delta = core_detuning(basis, detuning, detuning_reference)
    if rates is None:
        rates = collision_rates(basis, line, temperature, WAIST_FOR_RATES)
    check_transfer_switch(rates)
    _check_trapping(rates, 0.0)
    rates = rates._replace(transit=jnp.asarray(local_rate))
    _check_finite(rates)
    sup = _superoperators(basis, rates.fine_structure is not None)
    velocities, weights = _velocity_mesh(
        n_velocity,
        basis=basis,
        sup=sup,
        line=line,
        rates=rates,
        delta=delta,
        intensity_range=(intensity_min, intensity_max),
        contrast_share=MESH_CONTRAST_SHARE,
    )
    slow, fast = slow_fast_indices(basis, sup)
    intensities = _node_axis(intensity_min, intensity_max, points_per_decade)
    positive = intensities[1:]
    kwargs = {
        "sup": sup,
        "line": line,
        "rates": rates,
        "slow": tuple(slow.tolist()),
        "fast": tuple(fast.tolist()),
        "detunings": _class_detunings(delta, rates, velocities),
    }
    scale = float(chi_prefactor(rates.density, basis.reduced_dipole[line])) * weights
    if rates.transfer_field is None:
        rabi = rabi_frequency(positive, basis.reduced_dipole[line])
        drive = Drive(line, 0.0, 0.0, rates.self_broadening, rates.trapping)
        split = elimination.fast_split(
            basis,
            sup,
            slow,
            fast,
            (drive,),
            rates.transit,
            rates.ground_relaxation,
            reduce=use_reflection,
        )
        zero, nodes = _local_nodes(rabi, split, **kwargs)
        transfer = None
    else:  # the JAX elimination: fast_split has no excitation-transfer term
        split = None
        zero, nodes, raw = _transfer_nodes(
            positive, basis=basis, delta=delta, mesh=(velocities, weights), **kwargs
        )
        transfer = _scaled_transfer(raw, scale, weights)
    generator, readout, trace = _stack_nodes(zero, nodes, scale)
    thermal = np.asarray(sup.thermal[slow])
    if split is None:
        p = _ground_reflection(basis, slow) if use_reflection else None
        if p is not None and transfer is not None:
            symmetric = _is_transfer_symmetric(p, transfer, generator, readout, trace)
            p = p if symmetric else None
        reps, orbit = _reflection_orbit(p, generator, readout, trace, thermal)
        generator = generator[..., reps, :] @ orbit
        readout, trace = readout @ orbit, trace @ orbit
        transfer = (
            None if transfer is None else _reduced_transfer(transfer, reps, orbit)
        )
    else:
        reps, orbit = split.reps, split.orbit  # the split's nodes are already reduced
    return PumpingTable(
        intensities=intensities,
        generator=generator,
        readout=readout,
        trace=trace,
        thermal=thermal[reps],
        source=local_rate * thermal[reps],
        orbit=orbit,
        local_rate=local_rate,
        speed=float(most_probable_speed(temperature, basis.mass)),
        spin_exchange_rate=float(rates.ground_relaxation),
        fixed_trapping=np.atleast_1d(np.asarray(rates.trapping, dtype=float)),
        temperature=temperature,
        detuning=detuning,
        detuning_reference=detuning_reference,
        isotope=basis.isotope,
        line=line,
        wavelength=float(basis.wavelength[line]),
        resolution=basis.resolution,
        n_velocity=velocities.size,
        velocities=velocities,
        weights=weights,
        transfer=transfer,
    )


class TwoBeamPumping(NamedTuple):
    """Slow-block dynamics of one velocity class under both drives, at one (Omega_f, Omega_d).

    Attributes:
        generator: S K^-1, real (n_s, n_s); dsigma/dt = S K^-1 sigma + Gamma_loc sigma_th.
            S K^-1, or plain Schur S where S K^-1 has a growing mode (GROWTH_RATE_LIMIT).
        fluid_readout: Complex (n_s,); the fluid line's sum_ge mu_ge rho_eg per slow coordinate.
        defect_readout: Complex (n_s,); the same for the defect line.
        trace: Real (n_s,); trace of the full state per sigma coordinate (ones on the populations,
            zeros on the coherences, at Gamma_loc = 0).
    """

    generator: Array
    fluid_readout: Array
    defect_readout: Array
    trace: Array


@dataclass(frozen=True)
class TwoBeamTable:
    """Local pumping of every Doppler class on the (I_f, I_d) node grid of two beams.

    The fluid beam drives TWO_BEAM_LINES[0] (D2) and the defect beam TWO_BEAM_LINES[1] (D1),
    with crossed linear polarisations (TWO_BEAM_POLARISATION), co-propagating. The slow
    coordinates s are the ground-state density matrix within each hyperfine level F: the
    populations and the Zeeman coherences of the sector (ground_block_indices). At B = 0 these
    coherences (the alignment a beam polarised along the atom's x writes) relax as slowly as the
    populations, so tier 2 transports them too; coherences between F = 1 and F = 2 oscillate
    at 6.8 GHz and are slaved like the optical ones. The rows act on the transported
    coordinates sigma = s - B D^-1 f (_eliminate), not on the slaved s: chi of line l at a pixel
    whose class-j coordinates are sigma_j is sum_j (readout[l]_j . sigma_j) / (trace_j . sigma_j).

    The reflection m -> -m (elimination.fast_split) maps each slow coordinate to a signed
    mirror, and its antisymmetric combinations carry no row and no thermal part: the table keeps
    one representative per mirror pair (the first of the pair in coordinates order) and drops
    the coordinates the reflection maps to minus themselves, n_s = 10 of the 18 of the Zeeman
    basis. As PumpingTable: a kept component is the value of its representative coordinate, its
    mirror holds sign times it, ``orbit @ s`` gives every coordinate, and the columns of
    generator, readout and trace act with the pair's two columns summed (signed). Without a
    reflection, or on the _eliminate fallback, orbit is the identity.

    Attributes:
        fluid_intensities: Fluid nodes, W/m^2: 0 then logspace; (n_f,).
        defect_intensities: Defect nodes, W/m^2: 0 then logspace; (n_d,).
        generator: S K^-1 per node and class, real (n_f, n_d, n_velocity, n_s, n_s), s^-1.
            S K^-1, or plain Schur S where S K^-1 has a growing mode (GROWTH_RATE_LIMIT).
        readout: Line name mapped to its chi per slow coordinate, including chi_prefactor, the
            Doppler weight and 1/Omega of that line; where that line's intensity is 0 it is
            the exact Omega -> 0 limit. Complex (n_f, n_d, n_velocity, n_s).
        trace: Trace row per node and class, real (n_f, n_d, n_velocity, n_s).
        thermal: Thermal slow coordinates s_th, (n_s,): populations, coherences 0.
        source: Gamma_loc s_th, s^-1 (n_s,).
        orbit: Map from the kept coordinates to every slow coordinate, (n_coordinates, n_s):
            1 at a representative, the reflection's sign (+-1) at its mirror, 0 elsewhere.
        coordinates: Per slow coordinate (rows of orbit), (i, j, part): levels i <= j of
            basis.labels and "population", "re" or "im" (Re or Im of rho_ij).
        local_rate: Gamma_loc, s^-1; 0 when transport replaces transit.
        speed: Most probable speed u = sqrt(2 k_B T / m), m/s.
        spin_exchange_rate: R_SE in the generator, s^-1.
        temperature: Cell temperature, K.
        detuning: Line name mapped to its lab detuning from TWO_BEAM_REFERENCES[line], Hz.
        isotope: Isotope name.
        wavelength: Line name mapped to its vacuum wavelength, m.
        resolution: Level resolution of the basis.
        n_velocity: Number of Doppler nodes.
        velocities: Doppler nodes x = v_z / u, (n_velocity,): the uniform doppler_mesh for an
            explicit n_velocity, else the default mesh of _two_beam_mesh (a Gauss-Hermite rule
            where one meets the tolerance, else the uniform mesh of both lines, refined where
            they are too few).
        weights: Doppler weights of the nodes, (n_velocity,); readout already carries them.
    """

    fluid_intensities: np.ndarray
    defect_intensities: np.ndarray
    generator: np.ndarray
    readout: dict[str, np.ndarray]
    trace: np.ndarray
    thermal: np.ndarray
    source: np.ndarray
    orbit: np.ndarray
    coordinates: tuple[tuple[int, int, str], ...]
    local_rate: float
    speed: float
    spin_exchange_rate: float
    temperature: float
    detuning: dict[str, float]
    isotope: str
    wavelength: dict[str, float]
    resolution: str
    n_velocity: int
    velocities: np.ndarray
    weights: np.ndarray


def ground_block_indices(
    basis: Basis, sup: SuperOperators
) -> tuple[np.ndarray, np.ndarray, tuple[tuple[int, int, str], ...]]:
    """Indices in x of the slow ground block (populations, same-F coherences), of the rest, and their labels.

    The slow block is every ground population, then Re and Im of every coherence rho_ij
    (i < j, both ground, same F) that the sector of sup keeps, in x order. In the Delta m = 0
    sector it is the populations alone, so it extends slow_fast_indices.

    Args:
        basis: Level basis.
        sup: Its superoperators: on all n^2 real coordinates, or on polarisation_sector of
            sup.axes.

    Returns:
        slow, fast and the (i, j, part) label of each slow coordinate.

    Raises:
        ValueError: If the thermal source has a fast component.
    """
    n = basis.energy.size
    keep = elimination.sector(basis, sup)
    position = {int(x): k for k, x in enumerate(keep)}
    ground = [int(g) for g in basis.ground]
    slow = list(ground)
    labels = [(g, g, "population") for g in ground]
    k = n
    for i in range(n):
        for j in range(i + 1, n):
            same_f = i in ground and j in ground
            same_f = same_f and basis.labels[i].f == basis.labels[j].f
            # only same-F ground coordinates in the sector are slow; optical, excited, F = 1 / F = 2 and out-of-sector ones are not
            if same_f and k in position:
                slow.extend((position[k], position[k + 1]))
                labels.extend(((i, j, "re"), (i, j, "im")))
            k += 2
    slow_index = np.array(slow, dtype=int)
    fast = np.setdiff1d(np.arange(sup.thermal.size), slow_index)
    if np.any(sup.thermal[fast] != 0):
        raise ValueError("thermal source must sit on the ground block only")
    else:
        return slow_index, fast, tuple(labels)


def _two_beam_drives(rabi, detuning, self_broadening, trapping) -> tuple[Drive, ...]:
    """The fluid and defect Drive from (2,) arrays ordered as TWO_BEAM_LINES."""
    return tuple(
        Drive(line, detuning[k], rabi[k], self_broadening[k], trapping[k])
        for k, line in enumerate(TWO_BEAM_LINES)
    )


def two_beam_pumping(
    rabi,
    detuning,
    *,
    sup: SuperOperators,
    self_broadening,
    trapping,
    transit,
    ground_relaxation,
    slow: np.ndarray,
    fast: np.ndarray,
) -> TwoBeamPumping:
    """Exact Schur-complement elimination of the fast variables under both drives.

    Args:
        rabi: (Omega_f, Omega_d), rad/s, ordered as TWO_BEAM_LINES.
        detuning: Class detunings (Delta_f, Delta_d), rad/s.
        sup: Superoperators of the two-line basis.
        self_broadening: (Gamma_self,f, Gamma_self,d), rad/s.
        trapping: (R_trap,f, R_trap,d), s^-1.
        transit: Gamma_loc on every coordinate, s^-1.
        ground_relaxation: R_SE, s^-1.
        slow: Indices of the slow block in x (ground_block_indices).
        fast: Indices of the other coordinates in x.

    Returns:
        The TwoBeamPumping of the class, readouts not divided by Omega.
    """
    drives = _two_beam_drives(rabi, detuning, self_broadening, trapping)
    liouvillian = assemble_drives(sup, drives, transit, ground_relaxation)
    rows = (*(sup.readout[line] for line in TWO_BEAM_LINES), sup.trace_row)
    generator, (fluid, defect, trace) = _eliminate(liouvillian, rows, slow, fast)
    return TwoBeamPumping(generator, fluid, defect, trace)


def _two_beam_readouts(rabi, detuning, **kwargs) -> tuple[Array, Array]:
    """Both readout rows of two_beam_pumping, for their Omega derivatives."""
    local = two_beam_pumping(rabi, detuning, **kwargs)
    return local.fluid_readout, local.defect_readout


def _two_beam_class(rabi, detuning, *, edge: bool, **kwargs) -> TwoBeamPumping:
    """two_beam_pumping with each readout per unit Omega of its line.

    Interior nodes (edge False) have both Omega > 0. On an edge node a line with Omega = 0
    takes the exact slope d readout / d Omega of its line there.
    """
    local = two_beam_pumping(rabi, detuning, **kwargs)
    readouts = (local.fluid_readout, local.defect_readout)
    positive = rabi > 0
    divisor = jnp.where(positive, rabi, 1.0)
    n_lines = len(TWO_BEAM_LINES)
    if edge:
        rows = functools.partial(_two_beam_readouts, detuning=detuning, **kwargs)
        slopes = tuple(
            jax.jvp(rows, (rabi,), (jnp.eye(n_lines)[k],))[1][k] for k in range(n_lines)
        )
        per_rabi = tuple(
            jnp.where(positive[k], readouts[k] / divisor[k], slopes[k])
            for k in range(n_lines)
        )
    else:
        per_rabi = tuple(readouts[k] / divisor[k] for k in range(n_lines))
    return TwoBeamPumping(local.generator, *per_rabi, local.trace)


def _two_beam_node(rabi, *, detunings, **kwargs) -> TwoBeamPumping:
    """_two_beam_class of every class (detunings (n_velocity, 2)) at one Rabi pair."""
    return jax.vmap(functools.partial(_two_beam_class, rabi, **kwargs))(detunings)


@functools.partial(jax.jit, static_argnames=("slow", "fast", "edge"))
def _two_beam_map(
    rabi,
    *,
    detunings,
    sup: SuperOperators,
    self_broadening,
    trapping,
    transit,
    ground_relaxation,
    slow,
    fast,
    edge: bool,
) -> TwoBeamPumping:
    """_two_beam_node at each Rabi pair, (n_nodes, 2); see _two_beam_class for edge."""
    node = functools.partial(
        _two_beam_node,
        detunings=detunings,
        sup=sup,
        self_broadening=self_broadening,
        trapping=trapping,
        transit=transit,
        ground_relaxation=ground_relaxation,
        slow=np.asarray(slow),
        fast=np.asarray(fast),
        edge=edge,
    )
    return jax.lax.map(node, rabi)


def _two_beam_nodes(rabi, split, factors, *, edge: bool, **kwargs) -> TwoBeamPumping:
    """_two_beam_class of every class at each Rabi pair (n_nodes, 2).

    Through elimination.node_map when split is not None, else through _eliminate.

    Args:
        rabi: Rabi pairs of the nodes, rad/s, ordered as TWO_BEAM_LINES.
        split: elimination.fast_split of the table, or None.
        factors: elimination.all_class_factors of the split's blocks, or None when split is
            None.
        edge: Whether a node may have a line at Omega = 0.
        **kwargs: The arguments of _two_beam_map but rabi and edge.

    Returns:
        The pumping per node and class, readouts per unit Omega of their line.
    """
    if split is None:
        return _two_beam_map(rabi, edge=edge, **kwargs)
    else:
        generator, rows = _split_nodes(rabi, split, factors, edge=edge)
        return TwoBeamPumping(
            generator, rows[..., 0, :], rows[..., 1, :], rows[..., 2, :].real
        )


def _node_axis(intensity_min: float, intensity_max: float, points_per_decade: int):
    """Nodes [0] + logspace(I_min, I_max) of one beam, W/m^2."""
    n_points = table_points(intensity_min, intensity_max, points_per_decade)
    return np.concatenate(
        [[0.0], table_intensities(intensity_min, intensity_max, n_points)]
    )


def _two_beam_grid(
    edge: TwoBeamPumping, interior: TwoBeamPumping, shape: tuple[int, int]
) -> tuple[np.ndarray, ...]:
    """Arrays (n_f, n_d, ...) from the edge nodes (I_f = 0 row, then the I_d = 0 column) and the interior."""
    n_f, n_d = shape
    out = []
    for e, i in zip(edge, interior, strict=True):
        e, i = np.asarray(e), np.asarray(i)
        grid = np.empty((n_f, n_d, *i.shape[1:]), dtype=i.dtype)
        grid[0, :] = e[:n_d]
        grid[1:, 0] = e[n_d:]
        grid[1:, 1:] = i.reshape(n_f - 1, n_d - 1, *i.shape[1:])
        out.append(grid)
    return tuple(out)


def _fluid_batches(pairs: np.ndarray, n_velocity: int) -> Iterator[slice]:
    """Slices of the fluid nodes of pairs (n_f, n_d, 2), of about TWO_BEAM_BATCH_ITEMS items."""
    size = max(1, TWO_BEAM_BATCH_ITEMS // (pairs.shape[1] * n_velocity))
    return (slice(k, k + size) for k in range(0, len(pairs), size))


def _class_blocks(count: int) -> Iterator[slice]:
    """Slices of elimination.PACKED_CLASSES velocity classes covering range(count), in order."""
    for start in range(0, count, elimination.PACKED_CLASSES):
        yield slice(start, min(start + elimination.PACKED_CLASSES, count))


def _two_beam_batches(pairs: np.ndarray, split, detunings) -> tuple[np.ndarray, ...]:
    """_two_beam_pairs on the native kernel, one of _class_blocks and of _fluid_batches at a time.

    Only one block's packed_class_factors are alive at once. Each batch goes straight into the
    grid's arrays (disk_cache.empty): the kernel's buffers are read-only, and those of the whole
    grid would take the table's memory a second time.
    """
    detunings = np.asarray(detunings)
    shape = (*pairs.shape[:2], len(detunings), len(split.reps))
    grid = (
        disk_cache.empty((*shape, shape[-1]), np.float64),
        disk_cache.empty(shape, np.complex128),
        disk_cache.empty(shape, np.complex128),
        disk_cache.empty(shape, np.float64),
    )
    for classes in _class_blocks(len(detunings)):
        factors = elimination.packed_class_factors(split.blocks, detunings[classes])
        for nodes in _fluid_batches(pairs, len(detunings[classes])):
            batch = pairs[nodes]
            local = _two_beam_nodes(batch.reshape(-1, 2), split, factors, edge=True)
            for whole, part in zip(grid, local, strict=True):
                whole[nodes, :, classes] = np.reshape(
                    part, (*batch.shape[:2], -1, *whole.shape[3:])
                )
        del factors  # before the next block's are made
    return grid


def _two_beam_pairs(pairs: np.ndarray, split, **kwargs) -> tuple[np.ndarray, ...]:
    """The TwoBeamPumping of every Rabi pair of the grid (n_f, n_d, 2), writable (n_f, n_d, ...).

    The native kernel takes edge and interior nodes alike; the other paths compile a map for each.
    """
    if split is not None and native.available():
        return _two_beam_batches(pairs, split, kwargs["detunings"])
    else:
        factors = (
            None
            if split is None
            else elimination.all_class_factors(split.blocks, kwargs["detunings"])
        )
        edge_pairs = np.concatenate([pairs[0, :], pairs[1:, 0]])
        interior_pairs = pairs[1:, 1:].reshape(-1, 2)
        edge, interior = (
            _two_beam_nodes(jnp.asarray(p), split, factors, edge=e, **kwargs)
            for p, e in ((edge_pairs, True), (interior_pairs, False))
        )
        return _two_beam_grid(edge, interior, pairs.shape[:2])


def _two_beam_basis(basis: Basis | None) -> Basis:
    """basis, or the Rb87 basis of both lines at TWO_BEAM_RESOLUTION.

    Raises:
        ValueError: If basis lacks one of TWO_BEAM_LINES.
    """
    if basis is None:
        return build_basis(TWO_BEAM_ISOTOPE, ("D1", "D2"), TWO_BEAM_RESOLUTION)
    elif not set(TWO_BEAM_LINES) <= set(basis.lines):
        raise ValueError(f"the basis needs lines {TWO_BEAM_LINES}, has {basis.lines}")
    else:
        return basis


def _two_beam_detunings(
    basis: Basis, fluid_detuning: float, defect_detuning: float
) -> tuple[dict[str, float], dict]:
    """Line mapped to its lab detuning from TWO_BEAM_REFERENCES, and to its core_detuning."""
    detuning = dict(zip(TWO_BEAM_LINES, (fluid_detuning, defect_detuning), strict=True))
    delta = {
        line: core_detuning(basis, detuning[line], TWO_BEAM_REFERENCES[line])
        for line in TWO_BEAM_LINES
    }
    return detuning, delta


class _PlainRates(NamedTuple):
    """The first fields of Rates as floats: hashable, and part of the cache key."""

    density: float
    self_broadening: float
    transit: float
    ground_relaxation: float
    doppler_width: float
    trapping: float


class _TwoBeamSettings(NamedTuple):
    """build_two_beam_table's arguments as plain floats: hashable, and the cache key."""

    temperature: float
    fluid_detuning: float
    defect_detuning: float
    local_rate: float
    fluid_range: tuple[float, float]
    defect_range: tuple[float, float]
    points_per_decade: int
    n_velocity: int | None
    rates: tuple[_PlainRates, ...]


def build_two_beam_table(
    temperature: float,
    fluid_detuning: float,
    defect_detuning: float,
    *,
    basis: Basis | None = None,
    local_rate: float = 0.0,
    rates: Mapping[str, Rates] | None = None,
    spin_exchange_cross_section: float | None = None,
    fluid_range: tuple[float, float] = (FLUID_INTENSITY_MIN, INTENSITY_MAX),
    defect_range: tuple[float, float] = (DEFECT_INTENSITY_MIN, DEFECT_INTENSITY_MAX),
    points_per_decade: int = TWO_BEAM_POINTS_PER_DECADE,
    n_velocity: int | None = None,
    cache: bool = True,
) -> TwoBeamTable:
    """Tabulate the local pumping of a D2 fluid beam and a D1 defect beam on an (I_f, I_d) grid.

    Each axis is [0] + a log grid. Both beams are co-propagating with crossed linear
    polarisations (TWO_BEAM_POLARISATION).

    Without basis, the table is cached on the arguments, the collision rates and
    alkalichi's code (disk_cache.code_digest): the TWO_BEAM_CACHE_SIZE latest in memory,
    and on disk in the directory of disk_cache.CACHE_ENV, so an equal call, in this process
    or a later one, returns the stored table, whose arrays are read-only. A module constant
    patched at run time changes the key only through the collision rates.

    Args:
        temperature: Cell temperature, K.
        fluid_detuning: D2 lab detuning from TWO_BEAM_REFERENCES["D2"] (F=2 -> F'=3), Hz.
        defect_detuning: D1 lab detuning from TWO_BEAM_REFERENCES["D1"] (D1 F=2 -> F'=2), Hz.
        basis: Rb87 D1 + D2 basis; defaults to the Zeeman one. A hyperfine basis keeps the
            populations of F = 1 and F = 2 only.
        local_rate: Gamma_loc, s^-1: relaxation to thermal of every coordinate.
        rates: Rates of the cell on each of TWO_BEAM_LINES, as build_pumping_table's rates;
            defaults to collision_rates at temperature. Their transit is always replaced by
            local_rate. rates[line]._replace(trapping=R_trap) gives a fixed radiation-trapping
            rate of that line, the same on both ground F;
            collision_rates(..., isotope_fraction=eta) gives a natural-abundance or enriched
            cell (the table does not record eta).
        spin_exchange_cross_section: sigma_SE, m^2, of R_SE in the generator, without rates
            (which hold R_SE); None (default) is SPIN_EXCHANGE_CROSS_SECTION.
        fluid_range: Lowest positive and highest fluid node, W/m^2; above it is clamped.
        defect_range: The same for the defect.
        points_per_decade: Nodes per decade on both axes.
        n_velocity: Doppler mesh size: a count gives the uniform trapezoid
            doppler_mesh(n_velocity); None (default) gives the smallest Gauss-Hermite rule within
            the tier-1 doppler_tolerance on a coarse table of the same intensities, else the uniform mesh of
            the two lines (doppler.uniform_mesh) at that tolerance, refined with a UserWarning
            where a strong defect beam needs more classes (_two_beam_mesh), and kept with a
            UserWarning where it makes a table above MESH_TABLE_BYTES, with Gamma_t replaced by
            local_rate. The warning comes when the table is built, not when it is read from the
            cache.
        cache: False builds the table anew and stores nothing (timings, tests that patch a kernel).
            Large arrays are still built in a temporary file of the cache directory
            (disk_cache.empty).

    Returns:
        The TwoBeamTable.

    Raises:
        ValueError: On a non-positive temperature, a non-finite detuning, invalid node
            arguments, a non-positive or non-finite spin_exchange_cross_section, a
            basis without both lines, or rates that _two_beam_rates refuses.
        NotImplementedError: If rates carry the excitation transfer or the fine structure
            (check_no_transfer).
    """
    _check_cell(temperature, fluid_detuning)
    _check_cell(temperature, defect_detuning)
    pair = _two_beam_basis(basis)
    settings = _TwoBeamSettings(
        float(temperature),
        float(fluid_detuning),
        float(defect_detuning),
        float(local_rate),
        (float(fluid_range[0]), float(fluid_range[1])),
        (float(defect_range[0]), float(defect_range[1])),
        points_per_decade,
        n_velocity,
        _two_beam_rates(
            pair, temperature, local_rate, rates, spin_exchange_cross_section
        ),
    )
    if basis is None and cache:
        return _cached_two_beam_table(settings)
    else:
        return _solve_two_beam_table(pair, settings)


def _two_beam_rates(
    basis: Basis,
    temperature: float,
    local_rate: float,
    rates: Mapping[str, Rates] | None,
    spin_exchange_cross_section: float | None,
) -> tuple[_PlainRates, ...]:
    """The Rates of TWO_BEAM_LINES as plain numbers, Gamma_t replaced by local_rate.

    Raises:
        ValueError: If rates come with a spin_exchange_cross_section, are not on
            TWO_BEAM_LINES (_check_lines), differ in the density or R_SE of their one cell, or
            as _plain_rates.
        NotImplementedError: If rates carry the excitation transfer or the fine structure.
    """
    _check_lines(rates)
    if rates is None:
        cross_section = (
            SPIN_EXCHANGE_CROSS_SECTION
            if spin_exchange_cross_section is None
            else spin_exchange_cross_section
        )
        rates = {
            line: collision_rates(
                basis,
                line,
                temperature,
                WAIST_FOR_RATES,
                spin_exchange_cross_section=cross_section,
            )
            for line in TWO_BEAM_LINES
        }
    elif spin_exchange_cross_section is not None:
        raise ValueError(
            "rates hold R_SE already: give spin_exchange_cross_section to collision_rates"
        )
    plain = tuple(_plain_rates(rates[line], local_rate) for line in TWO_BEAM_LINES)
    for name in ("density", "ground_relaxation"):
        values = [getattr(line_rates, name) for line_rates in plain]
        if not np.allclose(values, values[0], rtol=EQUAL_RATES_RTOL, atol=0):
            raise ValueError(
                f"both beams cross one cell: the {name} of {TWO_BEAM_LINES} differ, {values}"
            )
    return plain


def _check_lines(rates: Mapping[str, Rates] | None) -> None:
    """Raise ValueError unless rates is None or a mapping with the Rates of each of TWO_BEAM_LINES."""
    lines = set(rates) if isinstance(rates, Mapping) else None
    if rates is not None and lines != set(TWO_BEAM_LINES):
        raise ValueError(
            f"need the rates of the lines {TWO_BEAM_LINES}, one Rates for each in a mapping, "
            f"got {lines or type(rates).__name__}"
        )


def _check_finite(rates: Rates | _PlainRates) -> None:
    """Raise ValueError if a field of rates is not finite: its table would be all NaN."""
    for name, value in rates._asdict().items():
        if value is not None and not np.all(np.isfinite(value)):
            raise ValueError(f"need finite rates, got {name} = {value}")


def check_equal_trapping(trapping: np.ndarray) -> None:
    """Raise ValueError unless the fixed trapping rates of the ground F, s^-1, are one rate within EQUAL_RATES_RTOL."""
    if not np.allclose(trapping, trapping[0], rtol=EQUAL_RATES_RTOL, atol=0):
        raise ValueError(
            f"a fixed trapping rate must be the same on both ground F, got {trapping} s^-1: "
            "unequal ones pump the dark cell, which the slab solve takes as thermal. "
            "build_trapped_table and build_two_beam_trapped_table close a rate for each F"
        )


def _plain_rates(rates: Rates, local_rate: float) -> _PlainRates:
    """The rates of one line of the two-beam table, transit replaced by local_rate.

    Raises:
        ValueError: On a transfer rate without transfer_field, a rate that is not finite, or
            a trapping rate that is negative, not a scalar or one per ground F, or not the
            same on both (check_equal_trapping).
        NotImplementedError: If the rates carry the excitation transfer or the fine structure.
    """
    check_transfer_switch(rates)
    check_no_transfer(rates, "the two-beam table")
    _check_trapping(rates, 0.0)
    trapping = np.broadcast_to(
        np.asarray(rates.trapping, dtype=float), (TRAPPED_GROUND_COUNT,)
    )
    check_equal_trapping(trapping)
    plain = _PlainRates(
        float(rates.density),
        float(rates.self_broadening),
        float(local_rate),
        float(rates.ground_relaxation),
        float(rates.doppler_width),
        float(trapping[0]),
    )
    _check_finite(plain)
    return plain


def _line_rates(rates: tuple[_PlainRates, ...]) -> dict[str, Rates]:
    """The _two_beam_rates by line, as arrays."""
    return {
        line: Rates(*map(jnp.asarray, plain))
        for line, plain in zip(TWO_BEAM_LINES, rates, strict=True)
    }


@functools.lru_cache(maxsize=TWO_BEAM_CACHE_SIZE)
def _cached_two_beam_table(settings: _TwoBeamSettings) -> TwoBeamTable:
    """_solve_two_beam_table on the default basis: from memory, else the disk cache, else built and stored; its arrays are read-only."""
    stem = disk_cache.key(TWO_BEAM_CACHE_PREFIX, settings)
    table = disk_cache.load(stem)
    if not isinstance(table, TwoBeamTable):
        table = disk_cache.store(
            stem, _solve_two_beam_table(_two_beam_basis(None), settings)
        )
    for value in (*vars(table).values(), *table.readout.values()):
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    return table


def _solve_two_beam_table(basis: Basis, settings: _TwoBeamSettings) -> TwoBeamTable:
    """The TwoBeamTable of settings on basis (build_two_beam_table's computation)."""
    rates = _line_rates(settings.rates)
    sup = build_superoperators(basis, polarisation=TWO_BEAM_POLARISATION)
    split = _two_beam_split(basis, sup, rates)
    mesh = _two_beam_mesh(basis, settings, rates, sup, split)
    return _two_beam_table_on(mesh, basis, settings, rates, sup, split)


def _two_beam_split(basis: Basis, sup: SuperOperators, rates: Mapping, **kwargs):
    """elimination.fast_split of the two-beam operators at zero field, with the reflection reduction; kwargs: its extra and counters."""
    slow, fast, _ = ground_block_indices(basis, sup)
    broadening, trapping = _two_beam_line_rates(rates)
    drives = _two_beam_drives(
        jnp.zeros(len(TWO_BEAM_LINES)),
        jnp.zeros(len(TWO_BEAM_LINES)),
        broadening,
        trapping,
    )
    shared = rates[TWO_BEAM_LINES[0]]
    return elimination.fast_split(
        basis,
        sup,
        slow,
        fast,
        drives,
        shared.transit,
        shared.ground_relaxation,
        reduce=True,
        **kwargs,
    )


def _two_beam_line_rates(rates: Mapping) -> tuple[Array, Array]:
    """Self-broadening and trapping rates of TWO_BEAM_LINES, each (2,), s^-1."""
    broadening = jnp.stack([rates[line].self_broadening for line in TWO_BEAM_LINES])
    trapping = jnp.stack(
        [jnp.asarray(rates[line].trapping, dtype=float) for line in TWO_BEAM_LINES]
    )
    return broadening, trapping


def _two_beam_mesh(
    basis: Basis,
    settings: _TwoBeamSettings,
    rates: Mapping,
    sup: SuperOperators,
    split,
) -> tuple[np.ndarray, np.ndarray]:
    """Doppler mesh of a two-beam table: doppler_mesh(n_velocity) for a count, else the default.

    The default is the smallest Gauss-Hermite rule, from hermite_points up to HERMITE_NODE_SHARE
    of the nodes of doppler.uniform_mesh, whose chi of both lines (_two_beam_local_chi) stays
    within the tier-1 doppler_tolerance of the one on a mesh MESH_CHECK_REFINEMENT times finer
    than the uniform one, at every node of a table of MESH_CHECK_NODES_PER_DECADE. When no rule
    passes it is the uniform mesh, refined (_refined_mesh) until chi converges at
    MESH_REFINE_RATES, with a UserWarning when classes were added, when MESH_TABLE_BYTES
    stopped it, or when the uniform mesh alone makes a larger table; without the native kernel it
    is the plain uniform mesh, with the last of these warnings only. No rule passes near
    resonance, where the uniform mesh is kept, nor under a defect beam strong enough to shift a
    line into the thermal distribution, where it is refined (Rb87, +3 / +2 GHz, defect to
    3e7 W/m^2: 15 to 225 classes at 146 C).
    """
    if settings.n_velocity is not None:
        return doppler_mesh(settings.n_velocity)
    _, delta = _two_beam_detunings(
        basis, settings.fluid_detuning, settings.defect_detuning
    )
    targets = [
        voigt_target(
            basis,
            line,
            rates[line],
            delta[line],
            doppler_tolerance(basis.wavelength[line]),
        )
        for line in TWO_BEAM_LINES
    ]
    uniform = uniform_mesh(targets)
    n_g = ground_block_indices(basis, sup)[0].size if split is None else len(split.reps)
    class_bytes = _class_bytes(settings, n_g)
    if split is None or not native.available():
        _warn_refined(uniform[0].size, uniform[0].size, 0.0, class_bytes)
        return uniform
    tolerance = np.array([target.tolerance for target in targets])[:, None, None]
    problem = (basis, _mesh_check_settings(settings), rates, sup, split)
    rule = _hermite_rule(targets, uniform, tolerance, problem)
    if rule is not None:
        return rule
    mesh, error = _refined_mesh(
        uniform, tolerance, MESH_TABLE_BYTES / class_bytes, problem
    )
    _warn_refined(uniform[0].size, mesh[0].size, error, class_bytes)
    return mesh


def _hermite_rule(
    targets: list,
    uniform: tuple[np.ndarray, np.ndarray],
    tolerance: np.ndarray,
    problem: tuple,
) -> tuple[np.ndarray, np.ndarray] | None:
    """The smallest Gauss-Hermite rule of _two_beam_mesh that passes its check, or None."""
    limit = int(HERMITE_NODE_SHARE * uniform[0].size) + 1
    smallest = hermite_points(targets, limit)
    if smallest is None:
        return None
    fine = doppler_mesh(MESH_CHECK_REFINEMENT * (uniform[0].size - 1) + 1)
    reference = _two_beam_local_chi(_two_beam_table_on(fine, *problem))
    for n_points in range(smallest, limit):
        mesh = hermite_mesh(n_points)
        chi = _two_beam_local_chi(_two_beam_table_on(mesh, *problem))
        if np.all(np.abs(chi - reference) <= tolerance):
            return mesh
    return None


def _refined_mesh(
    uniform: tuple[np.ndarray, np.ndarray],
    tolerance: np.ndarray,
    largest: float,
    problem: tuple,
) -> tuple[tuple[np.ndarray, np.ndarray], float]:
    """uniform, its steps halved until chi at MESH_REFINE_RATES moves by less than _accepted_error or the next mesh passes largest classes; and that last move over the accepted one."""
    mesh = uniform
    chi = _two_beam_local_chi(_two_beam_table_on(mesh, *problem), MESH_REFINE_RATES)
    while True:
        finer = doppler_mesh(2 * mesh[0].size - 1)
        middle = _two_beam_table_on((finer[0][1::2], finer[1][1::2]), *problem)
        finer_chi = chi / 2 + _two_beam_local_chi(
            middle, MESH_REFINE_RATES
        )  # nested trapezoid: the old nodes at half their weight
        error = float(
            np.max(np.abs(finer_chi - chi) / _accepted_error(finer_chi, tolerance))
        )
        if not math.isfinite(error):
            raise FloatingPointError(
                f"two-beam chi is not finite on {finer[0].size} velocity classes"
            )
        if error <= 1 or finer[0].size > largest:
            return mesh, error
        mesh, chi = finer, finer_chi


def _accepted_error(chi: np.ndarray, tolerance: np.ndarray) -> np.ndarray:
    """Largest error of chi, (n_rates, 2, n_f, n_d), at each node: MESH_TOLERANCE_SLACK of the tolerance, or MESH_CONTRAST_SHARE of the largest contrast at or below its intensities."""
    contrast = np.abs(chi - chi[..., :1, :1])
    largest = np.maximum.accumulate(np.maximum.accumulate(contrast, -1), -2)
    return np.maximum(MESH_TOLERANCE_SLACK * tolerance, MESH_CONTRAST_SHARE * largest)


def _class_bytes(settings: _TwoBeamSettings, n_g: int) -> int:
    """Bytes per velocity class of a TwoBeamTable of n_g ground coordinates: real generator and trace, complex readout of both lines."""
    fluid = _node_axis(*settings.fluid_range, settings.points_per_decade).size
    defect = _node_axis(*settings.defect_range, settings.points_per_decade).size
    return (
        fluid
        * defect
        * ((n_g**2 + n_g) * REAL_BYTES + len(TWO_BEAM_LINES) * n_g * COMPLEX_BYTES)
    )


def _warn_refined(start: int, count: int, error: float, class_bytes: int) -> None:
    """Warn that the default two-beam mesh went from start to count classes, that MESH_TABLE_BYTES stopped it with that error, or that start alone makes a larger table; error is 0 for a mesh that was not checked."""
    size = f"{count * class_bytes / GIGABYTE:.2g} GB"
    if error > 1:
        message = f"{count} velocity classes, a table of {size}, leave {error:.2g} times the accepted error of chi, and {2 * count - 1} would make a table above {MESH_TABLE_BYTES / GIGABYTE:.2g} GB"
    elif count > start:
        message = f"{start} velocity classes are too few under these beams, refined to {count}"
    elif count * class_bytes > MESH_TABLE_BYTES:
        message = f"{count} velocity classes make a table of {size}, above {MESH_TABLE_BYTES / GIGABYTE:.2g} GB"
    else:
        return
    warnings.warn(
        f"build_two_beam_table: {message}; n_velocity sets the count",
        UserWarning,
        skip_file_prefixes=(PACKAGE_DIRECTORY,),
    )


def _mesh_check_settings(settings: _TwoBeamSettings) -> _TwoBeamSettings:
    """Settings at MESH_CHECK_NODES_PER_DECADE, or denser where a range under a decade needs it for a node at both ends."""
    ranges = (settings.fluid_range, settings.defect_range)
    for low, high in ranges:
        table_points(low, high, settings.points_per_decade)  # raises on a bad range
    decades = min(math.log10(high / low) for low, high in ranges)
    density = max(MESH_CHECK_NODES_PER_DECADE, math.ceil(1 / decades))
    return settings._replace(points_per_decade=min(settings.points_per_decade, density))


def _two_beam_local_chi(
    table: TwoBeamTable, rates: tuple[float, ...] = MESH_CHECK_RATES
) -> np.ndarray:
    """Local steady-state chi of both lines, (n_rates, 2, n_f, n_d), each class relaxing to thermal at each of the rates, s^-1."""
    rate = np.array(rates)[:, None, None, None, None, None]
    system = np.eye(table.thermal.size) - table.generator / rate
    source = table.thermal[:, None] + table.source[:, None] / rate
    state = np.linalg.solve(system, np.broadcast_to(source, (*system.shape[:-1], 1)))
    rows = np.stack([table.readout[line] for line in TWO_BEAM_LINES])[:, None]
    readout = np.sum(rows * state[..., 0], axis=-1)
    trace = np.sum(table.trace * state[..., 0], axis=-1)
    return np.moveaxis(np.sum(readout / trace, axis=-1), 0, 1)


def _rabi_pairs(basis: Basis, nodes: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Rabi frequencies of TWO_BEAM_LINES at every pair of intensity nodes, rad/s, (n_f, n_d, 2)."""
    rabi = [
        rabi_frequency(axis, basis.reduced_dipole[line])
        for axis, line in zip(nodes, TWO_BEAM_LINES, strict=True)
    ]
    return np.stack(np.meshgrid(*rabi, indexing="ij"), axis=-1)


def _line_detunings(delta: Mapping, rates: Mapping, velocities) -> np.ndarray:
    """_class_detunings of each of TWO_BEAM_LINES, rad/s, (n_velocity, 2)."""
    return np.stack(
        [
            _class_detunings(delta[line], rates[line], velocities)
            for line in TWO_BEAM_LINES
        ],
        axis=-1,
    )


def _readout_scale(basis: Basis, rates: Mapping, weights: np.ndarray) -> np.ndarray:
    """chi_prefactor times the Doppler weights of each of TWO_BEAM_LINES, (2, n_velocity)."""
    return np.stack(
        [
            float(chi_prefactor(rates[line].density, basis.reduced_dipole[line]))
            * weights
            for line in TWO_BEAM_LINES
        ]
    )


def _two_beam_table_on(
    mesh: tuple[np.ndarray, np.ndarray],
    basis: Basis,
    settings: _TwoBeamSettings,
    rates: Mapping,
    sup: SuperOperators,
    split,
) -> TwoBeamTable:
    """The TwoBeamTable of settings on the Doppler mesh, whatever settings.n_velocity."""
    velocities, weights = mesh
    detuning, delta = _two_beam_detunings(
        basis, settings.fluid_detuning, settings.defect_detuning
    )
    slow, fast, coordinates = ground_block_indices(basis, sup)
    nodes = (
        _node_axis(*settings.fluid_range, settings.points_per_decade),
        _node_axis(*settings.defect_range, settings.points_per_decade),
    )
    pairs = _rabi_pairs(basis, nodes)
    broadening, trapping = _two_beam_line_rates(rates)
    kwargs = {
        "sup": sup,
        "detunings": _line_detunings(delta, rates, velocities),
        "self_broadening": broadening,
        "trapping": trapping,
        "transit": rates[TWO_BEAM_LINES[0]].transit,
        "ground_relaxation": rates[TWO_BEAM_LINES[0]].ground_relaxation,
        "slow": tuple(slow.tolist()),
        "fast": tuple(fast.tolist()),
    }
    generator, fluid_readout, defect_readout, trace = _two_beam_pairs(
        pairs, split, **kwargs
    )
    scale = _readout_scale(basis, rates, weights)
    for factor, rows in zip(scale, (fluid_readout, defect_readout), strict=True):
        rows *= factor[:, None]
    thermal = np.asarray(sup.thermal[slow])
    if split is None:
        reps, orbit = (
            np.arange(slow.size),
            np.eye(slow.size),
        )  # _eliminate keeps every one
    else:
        reps, orbit = split.reps, split.orbit
    return TwoBeamTable(
        fluid_intensities=nodes[0],
        defect_intensities=nodes[1],
        generator=generator,
        readout=dict(zip(TWO_BEAM_LINES, (fluid_readout, defect_readout), strict=True)),
        trace=trace,
        thermal=thermal[reps],
        source=settings.local_rate * thermal[reps],
        orbit=orbit,
        coordinates=coordinates,
        local_rate=settings.local_rate,
        speed=float(most_probable_speed(settings.temperature, basis.mass)),
        spin_exchange_rate=float(rates[TWO_BEAM_LINES[0]].ground_relaxation),
        temperature=settings.temperature,
        detuning=detuning,
        isotope=basis.isotope,
        wavelength={line: float(basis.wavelength[line]) for line in TWO_BEAM_LINES},
        resolution=basis.resolution,
        n_velocity=velocities.size,
        velocities=velocities,
        weights=weights,
    )


def interpolation_weights(nodes, intensity) -> tuple[Array, Array]:
    """Lower node index and weight t of each intensity: value = (1 - t) v[i] + t v[i + 1].

    Linear in I on [0, nodes[1]] (exact I = 0 node), linear in log I above, clamped at nodes[-1].

    Args:
        nodes: Table intensities, nodes[0] = 0, then increasing and positive.
        intensity: Intensities, W/m^2, any shape; negative values are treated as 0.

    Returns:
        Index and weight arrays of the intensity's shape.
    """
    nodes = jnp.asarray(nodes)  # numpy or jax nodes (traced inside jit)
    clipped = jnp.clip(jnp.asarray(intensity), 0.0, nodes[-1])
    index = jnp.searchsorted(nodes[1:-1], clipped, side="right")  # interval [i, i + 1]
    first = index == 0
    low = jnp.where(first, nodes[1], nodes[index])
    high = nodes[index + 1]
    linear = clipped / high
    # The log form is 0/0 on the first interval: give it the next one there, so that the
    # untaken branch stays finite and jax.grad of the weight is not NaN.
    span = jnp.log(jnp.where(first, nodes[2], high) / low)
    logarithmic = jnp.log(jnp.maximum(clipped, nodes[1]) / low) / span
    return index, jnp.where(first, linear, logarithmic)


def interpolate_rows(values, index: Array, weight: Array) -> Array:
    """Interpolate per-node values ``(n_nodes, ...)`` at index/weight of shape grid: ``(*grid, ...)``."""
    table = jnp.asarray(values)
    t = weight.reshape(weight.shape + (1,) * (table.ndim - 1))
    return (1 - t) * table[index] + t * table[index + 1]


def interpolate_grid(
    values, fluid: tuple[Array, Array], defect: tuple[Array, Array]
) -> Array:
    """Bilinear interpolation of per-node values ``(n_f, n_d, ...)`` on two node axes.

    Each axis takes its interpolation_weights (linear in I on its first interval, in log I
    above); with a defect weight of 0 this is interpolate_rows along the fluid axis.

    Args:
        values: Per-node values, (n_f, n_d, ...).
        fluid: Index and weight of the fluid axis, each of shape grid.
        defect: Index and weight of the defect axis, of the same shape.

    Returns:
        The values at each grid point, ``(*grid, ...)``.
    """
    table = jnp.asarray(values)
    (i, s), (k, t) = fluid, defect
    shape = s.shape + (1,) * (table.ndim - 2)
    s, t = s.reshape(shape), t.reshape(shape)
    return (1 - s) * ((1 - t) * table[i, k] + t * table[i, k + 1]) + s * (
        (1 - t) * table[i + 1, k] + t * table[i + 1, k + 1]
    )


def trapping_rate_nodes(decay_rate: float, rate_max: float, count: int) -> np.ndarray:
    """Chebyshev-Lobatto nodes of the trapping rate on the variable s = ln(1 + R / Gamma).

    Linear in R below Gamma and logarithmic above, where the steady state varies over decades of
    R. R_k = Gamma (exp(s_k) - 1) with s_k = s_max (1 - cos(pi k / (count - 1))) / 2 and
    s_max = ln(1 + rate_max / Gamma): R_0 = 0 exactly, R_(count-1) = rate_max. Gamma is the best
    scale of 3e6, 1e7, Gamma, 1e8 and 3e8 s^-1; s = R / (R + sqrt(Gamma rate_max)) errs 100
    times more at -2.5 GHz (150 C, rate_max 3.6e9, 21 nodes, 2026-12-22).

    Args:
        decay_rate: Natural decay rate Gamma of the line, s^-1.
        rate_max: Largest rate, s^-1.
        count: Number of nodes (at least 2).

    Returns:
        The node rates, s^-1, ascending, (count,).

    Raises:
        ValueError: count is below 2.
    """
    if count < 2:
        raise ValueError(f"need at least 2 rate nodes, got {count}")
    s_max = np.log1p(rate_max / decay_rate)
    s = s_max * (1 - np.cos(np.pi * np.arange(count) / (count - 1))) / 2
    nodes = decay_rate * np.expm1(s)
    nodes[-1] = rate_max  # expm1 can round above rate_max
    return nodes


def trapping_weights(nodes, rate, decay_rate: float) -> np.ndarray:
    """Barycentric Chebyshev-Lobatto weights of the nodes of trapping_rate_nodes at the rates.

    The polynomial is in s = ln(1 + R / Gamma). Where s equals a node the weights are
    exactly one-hot (no division by zero).

    Args:
        nodes: Node rates from trapping_rate_nodes, s^-1, (count,).
        rate: Rates, s^-1, any shape.
        decay_rate: Gamma, s^-1.

    Returns:
        The weights, shape rate.shape + (count,), summing to 1 over the last axis.
    """
    nodes = np.asarray(nodes)
    s_nodes = np.log1p(nodes / decay_rate)
    rate = np.asarray(rate)
    difference = np.log1p(rate / decay_rate)[..., None] - s_nodes
    hit = difference == 0
    sign = (-1.0) ** np.arange(nodes.size)
    end = np.ones(nodes.size)
    end[[0, -1]] = 0.5
    terms = sign * end / np.where(hit, 1.0, difference)
    return np.where(
        hit.any(axis=-1, keepdims=True),
        hit.astype(terms.dtype),
        terms / terms.sum(axis=-1, keepdims=True),
    )


@dataclass(frozen=True)
class TrappedTable:
    """One-beam pumping table with Chebyshev axes in the trapping rates R_1, R_2 of the two ground F.

    The trapping term is linear in R_F, but the steady state is not: S(I, R_1, R_2) is tabulated on
    Chebyshev nodes of each rate (trapping_rate_nodes) on a coarse intensity grid, as corrections
    to the R = 0 table, and contracted at given rates by trapped_slice. The rows decay and laser
    give the photon balance at each node.

    Attributes:
        table: The PumpingTable at R = 0 on the full grid.
        intensities: Coarse nodes, W/m^2: 0, then TRAPPING_POINTS_PER_DECADE per decade on the same edges as table; (n_c,).
        rates: Node rates of each ground F (the same for both), s^-1, (count,).
        decay_rate: Natural decay rate Gamma of the line, s^-1.
        rate_max: Largest rate, s^-1.
        generator: S(I_c, R_a, R_b) - S(I_c, 0, 0), s^-1, (n_c, count, count, n_v, n_g, n_g).
        readout: The readout likewise, (n_c, count, count, n_v, n_g), complex.
        trace: The trace row likewise, (n_c, count, count, n_v, n_g).
        decay: Decay into each ground F per unit Gamma (liouvillian.emission_rows), full values, eliminated
            like readout and times the Doppler weight; (n_c, count, count, n_v, n_g, n_F), the ground F last,
            so that a pair of rows reads as one complex row (trapped_slice).
        laser: Rate of laser excitation through component F per unit Gamma, full values, eliminated
            like readout, times Omega and the Doppler weight; (n_c, count, count, n_v, n_g, n_F).
            At steady state sum_F decay_F . sigma = sum_F laser_F . sigma.
        uptake: Net uptake a_F of the trapped light of each ground F per unit R_trap,F
            (susceptibility.state_balance), full values, eliminated like readout and times the
            Doppler weight; (n_c, count, count, n_v, n_g, n_F).
        collision: The Rates of the R = 0 table: build_trapped_table's rates argument (or its
            default) with trapping zero and transit replaced by local_rate; the photon side of
            closures takes its spectra from them.
    """

    table: PumpingTable
    intensities: np.ndarray
    rates: np.ndarray
    decay_rate: float
    rate_max: float
    generator: np.ndarray
    readout: np.ndarray
    trace: np.ndarray
    decay: np.ndarray
    laser: np.ndarray
    uptake: np.ndarray
    collision: Rates

    @functools.cached_property
    def below(self) -> tuple[np.ndarray, np.ndarray]:
        """Lower coarse node and weight (interpolation_weights) of each of table.intensities."""
        index, weight = interpolation_weights(self.intensities, self.table.intensities)
        return np.asarray(index), np.asarray(weight)


def _photon_counters(basis: Basis, sup: SuperOperators, line: str) -> Counters:
    """The 3 n_F photon counters of sup: decay into each ground F and laser excitation through it, per unit Gamma, then the net uptake.

    The first two are restricted to the delta-m = 0 sector like sup.readout
    (liouvillian.component_readouts sum to it, which is checked); the uptake
    -sum_(g in F) (T_F x)_g of susceptibility.state_balance is formed on sup's own coordinates.

    Raises:
        ValueError: If the component readouts do not sum to sup.readout[line].
    """
    v = hermitian_maps(basis.energy.size)[0]
    readout = np.asarray(sup.readout[line])
    decay, components = (
        emission_rows(basis, line, v),
        component_readouts(basis, line, v),
    )
    if decay.shape[1] != readout.size:
        keep = delta_m_sector(basis)
        decay, components = decay[:, keep], components[:, keep]
    if not np.allclose(components.sum(axis=0), readout, rtol=0, atol=READOUT_ATOL):
        raise ValueError("component readouts do not sum to sup.readout")
    else:
        uptake = _uptake_rows(basis, sup, line)
        laser = LASER_FACTOR * components.imag / float(basis.decay_rate[line])
        none = np.zeros_like(decay)
        return Counters(
            rate=np.concatenate([decay, none, uptake]),
            rabi=np.concatenate([none, laser, none])[None],
        )


def _uptake_rows(basis: Basis, sup: SuperOperators, line: str) -> np.ndarray:
    """Net uptake of the trapped light of each ground F per unit R_trap,F, -sum_(g in F) (T_F x)_g, (n_F, n_x)."""
    ground = ground_projectors(basis).diagonal(axis1=1, axis2=2)
    change = np.asarray(sup.trapping[line])[:, : ground.shape[1]]
    return -np.einsum("fn,fnx->fx", ground, change)


def _check_trapped_basis(sup: SuperOperators, line: str) -> None:
    """Raise ValueError unless the basis has the TRAPPED_GROUND_COUNT ground F of the production basis."""
    n_f = sup.trapping[line].shape[0]
    if n_f != TRAPPED_GROUND_COUNT:
        raise ValueError(
            f"TrappedTable serves {TRAPPED_GROUND_COUNT} ground F (Rb87 one-beam), the basis has {n_f}"
        )


def _trapped_split(
    basis: Basis, line: str, rates: Rates, orbit: np.ndarray, *, reduce: bool
) -> elimination.Split:
    """fast_split of the driven line with the trapping terms of each ground F as its extra terms and the _photon_counters.

    Raises:
        ValueError: If the Liouvillian has no optical split, or if the split does not keep the
            populations of orbit, those of the R = 0 table.
    """
    sup = _superoperators(basis)
    slow, fast = slow_fast_indices(basis, sup)
    split = elimination.fast_split(
        basis,
        sup,
        slow,
        fast,
        (Drive(line, 0.0, 0.0, rates.self_broadening, rates.trapping),),
        rates.transit,
        rates.ground_relaxation,
        reduce=reduce,
        extra=tuple(np.asarray(sup.trapping[line])),
        counters=_photon_counters(basis, sup, line),
    )
    return _checked_split(split, orbit)


def _checked_split(
    split: elimination.Split | None, orbit: np.ndarray
) -> elimination.Split:
    """split, if it exists and keeps the coordinates of orbit, those of the R = 0 table."""
    if split is None:
        raise ValueError("the Liouvillian of a trapped table needs the optical split")
    elif not np.array_equal(split.orbit[: orbit.shape[0], : orbit.shape[1]], orbit):
        raise ValueError("the trapped tables reduce differently from the R = 0 table")
    else:
        return split


def _trapped_nodes(
    rabi, detunings, pairs, split: elimination.Split, n_g: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """_split_nodes of every rate pair and class, eliminated in batches of TRAPPING_BATCH_CLASSES.

    Args:
        rabi: Rabi frequencies of the nodes, rad/s, (n_c,); 0 takes the readout's slope.
        detunings: Class detunings, rad/s, (n_velocity,).
        pairs: Trapping rates of the two ground F, s^-1, (n_pairs, 2).
        split: _trapped_split.
        n_g: Kept populations; the split's other kept coordinates are the counters.

    Returns:
        Generator (n_c, n_pairs, n_velocity, n_g, n_g), complex readout per unit Omega and trace
        (n_c, n_pairs, n_velocity, n_g), and the decay, laser and uptake counters, each
        C-contiguous (n_c, n_pairs, n_velocity, n_g, n_F).
    """
    n_v = len(detunings)
    shape = (len(rabi), len(pairs), n_v)
    generator = np.empty((*shape, n_g, n_g))
    readout = np.empty((*shape, n_g), dtype=complex)
    trace = np.empty((*shape, n_g))
    counted = [np.empty((*shape, n_g, TRAPPED_GROUND_COUNT)) for _ in range(3)]
    step = max(1, TRAPPING_BATCH_CLASSES // n_v)
    for start in range(0, len(pairs), step):
        batch = pairs[start : start + step]
        classes = np.column_stack(
            [np.tile(detunings, len(batch)), np.repeat(batch, n_v, axis=0)]
        )
        factors = elimination.all_class_factors(split.blocks, classes)
        nodes = _split_nodes(rabi[:, None], split, factors, edge=True)
        slow, rows = (
            np.reshape(part, (len(rabi), len(batch), n_v, *part.shape[2:]))[..., :n_g]
            for part in nodes
        )
        out = slice(start, start + len(batch))
        generator[:, out] = slow[..., :n_g, :]
        for kind, part in zip(counted, np.split(slow[..., n_g:, :], 3, axis=-2)):
            kind[:, out] = np.moveaxis(part, -2, -1)
        readout[:, out], trace[:, out] = rows[..., 0, :], rows[..., 1, :].real
    return generator, readout, trace, counted


def build_trapped_table(
    temperature: float,
    detuning: float,
    *,
    rate_max: float = TRAPPING_RATE_MAX,
    count: int = TRAPPING_NODES,
    trapping_points_per_decade: int = TRAPPING_POINTS_PER_DECADE,
    **kwargs: Any,
) -> TrappedTable:
    """The R = 0 PumpingTable plus its trapping corrections on count x count Chebyshev rate nodes.

    A count below TRAPPING_NODES silently gives a table whose interpolated generator
    can make a trapped slab singular: at 9 nodes the slab fails at -0.25 GHz
    (2026-12-19). Do not use one
    below TRAPPING_NODES without re-checking the slab on the table.

    Each rate pair is the pumping table at rates.trapping = [R_a, R_b] on the Doppler mesh of
    the R = 0 table (the mesh does not depend on the trapping rates), reduced like it. The
    trapping terms are linear in the rates, so one split serves every pair, and the photon rows
    are eliminated with the generator, as elimination.Counters.

    Without basis, the TrappedTable (its R = 0 table included) is cached on disk as
    build_pumping_table's, not in memory, and its arrays are read-only.

    Args:
        temperature: Cell temperature, K.
        detuning: Lab detuning from the reference, Hz.
        rate_max: Largest trapping rate of either ground F, s^-1.
        count: Chebyshev nodes per rate.
        trapping_points_per_decade: Log-I nodes per decade of the coarse grid.
        **kwargs: build_pumping_table's: basis, detuning_reference, local_rate, rates,
            intensity_min, intensity_max, points_per_decade, n_velocity, use_reflection, cache.

    Returns:
        The TrappedTable.

    Raises:
        ValueError: If the basis has other than two ground F, if the split at the trapping rates
            fails or reduces differently from the R = 0 table (_trapped_split), if a transfer
            rate is set with transfer_field None (check_transfer_switch), or if rates.trapping
            is not 0 (the closure sets it).
        NotImplementedError: If rates.transfer_field is set
            (only the untrapped one-beam paths model the excitation transfer).
    """
    basis = kwargs.get("basis") or production_basis()
    reference = kwargs.get("detuning_reference", DEFAULT_DETUNING_REFERENCE)
    line = DETUNING_REFERENCES[reference].line
    _check_trapped_basis(_superoperators(basis), line)
    base = kwargs.get("rates") or collision_rates(
        basis, line, temperature, WAIST_FOR_RATES
    )
    check_transfer_switch(base)
    check_no_transfer(base, "build_trapped_table")
    _check_no_fixed_trapping(base, "build_trapped_table")
    local_rate = kwargs.get(
        "local_rate", 0.0
    )  # build_pumping_table replaces transit by it, so do the rows
    rates = base._replace(
        trapping=jnp.zeros(TRAPPED_GROUND_COUNT), transit=jnp.asarray(local_rate)
    )
    at_zero: dict[str, Any] = kwargs | {"rates": rates, "cache": False}
    build = functools.partial(
        _solve_trapped_table,
        (temperature, detuning),
        (rate_max, count, trapping_points_per_decade),
        basis,
        at_zero,
    )
    if kwargs.get("basis") is not None or not kwargs.get("cache", True):
        return build()
    options = {
        name: value
        for name, value in sorted(kwargs.items())
        if name not in ("basis", "rates", "cache")
    }
    stem = disk_cache.key(
        ONE_BEAM_TRAPPED_CACHE_PREFIX,
        (float(temperature), float(detuning)),
        (float(rate_max), count, trapping_points_per_decade),
        options,
        _rate_values(rates),
    )
    trapped = disk_cache.load(stem)
    if not isinstance(trapped, TrappedTable):
        trapped = disk_cache.store(stem, build())
    _set_read_only(trapped)
    _set_read_only(trapped.table)
    return trapped


def _solve_trapped_table(
    cell: tuple[float, float],
    axes: tuple[float, int, int],
    basis: Basis,
    kwargs: dict[str, Any],
) -> TrappedTable:
    """The TrappedTable of build_trapped_table's checked arguments (its computation).

    Args:
        cell: Temperature, K, and detuning, Hz.
        axes: rate_max, count and trapping_points_per_decade.
        basis: The level basis.
        kwargs: build_pumping_table's keywords of the R = 0 table, rates (trapping 0) among them.

    Returns:
        The TrappedTable.
    """
    temperature, detuning = cell
    rate_max, count, trapping_points_per_decade = axes
    rates = kwargs["rates"]
    reference = kwargs.get("detuning_reference", DEFAULT_DETUNING_REFERENCE)
    line = DETUNING_REFERENCES[reference].line
    table = build_pumping_table(temperature, detuning, **kwargs)
    decay_rate = float(basis.decay_rate[line])
    nodes = trapping_rate_nodes(decay_rate, rate_max, count)
    intensities = _node_axis(
        kwargs.get("intensity_min", INTENSITY_MIN),
        kwargs.get("intensity_max", INTENSITY_MAX),
        trapping_points_per_decade,
    )
    delta = core_detuning(basis, detuning, reference)
    weights = table.weights[:, None]
    scale = float(chi_prefactor(rates.density, basis.reduced_dipole[line])) * weights
    generator, readout, trace, photons = _trapped_nodes(
        np.asarray(rabi_frequency(intensities, basis.reduced_dipole[line])),
        _class_detunings(delta, rates, table.velocities),
        np.array([(a, b) for a in nodes for b in nodes]),
        _trapped_split(
            basis, line, rates, table.orbit, reduce=kwargs.get("use_reflection", True)
        ),
        table.thermal.size,
    )
    readout *= scale
    for kind in photons:
        kind *= weights[..., None]
    decay, laser, uptake = (_by_pair(kind, count) for kind in photons)
    return TrappedTable(
        table,
        intensities,
        nodes,
        decay_rate,
        rate_max,
        _corrections(generator, count),
        _corrections(readout, count),
        _corrections(trace, count),
        decay,
        laser,
        uptake,
        rates,
    )


def _by_pair(values: np.ndarray, count: int) -> np.ndarray:
    """Values (n_c, count^2, ...) over the pairs (a, b), b fastest, as (n_c, count, count, ...)."""
    return values.reshape(values.shape[0], count, count, *values.shape[2:])


def _corrections(values: np.ndarray, count: int) -> np.ndarray:
    """_by_pair of values minus their pair (0, 0), subtracted in place: exactly 0 there."""
    values -= values[:, :1].copy()
    return _by_pair(values, count)


def _check_no_fixed_trapping(rates: Rates, where: str) -> None:
    """Raise ValueError if rates.trapping is not 0: the closure of a trapped table sets the trapping rates."""
    if np.any(np.asarray(rates.trapping) != 0):
        raise ValueError(
            f"{where} tabulates the trapping rates that the closure finds: rates.trapping "
            f"must be 0, got {rates.trapping} s^-1. For a fixed rate, build the table "
            "without trapping (build_pumping_table, build_two_beam_table)"
        )


def _check_trapping_rates(rates: np.ndarray, rate_max: float, line: str = "") -> None:
    """Raise ValueError if any rate is negative, non-finite or above rate_max, naming the largest and the line, if given."""
    ok = np.isfinite(rates) & (rates >= 0) & (rates <= rate_max)
    if not ok.all():
        raise ValueError(
            f"{line and line + ' '}trapping rates must lie in [0, {rate_max:.3g}] s^-1, the largest is {np.nanmax(np.abs(rates)):.3g}"
        )


class TableNodes(NamedTuple):
    """Nodes (i, k) of a trapped slab's tables, i on trapped.table.intensities, k a radius node (table_nodes).

    Attributes:
        shape: (n_nodes, n_r) of the whole tables.
        intensity: i of each node, (count,).
        radius: k of each node, (count,).
        items: The coarse intensities' rows (columns: radius nodes) and the two that each node
            interpolates, below and above it.
    """

    shape: tuple[int, int]
    intensity: np.ndarray
    radius: np.ndarray
    items: native.RateRows


def table_nodes(trapped: TrappedTable, used: np.ndarray) -> TableNodes:
    """The TableNodes where the mask used (n_nodes, n_r) is set, in row-major order."""
    index, weight = trapped.below
    intensity, radius = np.nonzero(used)
    below = index[intensity]
    needed = np.zeros((trapped.intensities.size, used.shape[1]), dtype=bool)
    needed[below, radius] = True
    needed[below + 1, radius] = True
    row = np.cumsum(needed).reshape(needed.shape) - 1
    coarse, columns = np.nonzero(needed)
    starts = np.searchsorted(coarse, np.arange(trapped.intensities.size + 1))
    return TableNodes(
        (used.shape[0], used.shape[1]),
        intensity,
        radius,
        native.RateRows(
            starts,
            columns,
            np.stack([row[below, radius], row[below + 1, radius]], axis=1),
            np.stack([1 - weight[intensity], weight[intensity]], axis=1),
        ),
    )


def _contracted(
    table: np.ndarray,
    functions: np.ndarray,
    items: native.RateRows,
    out: np.ndarray,
    out_row: np.ndarray,
    base: np.ndarray | None = None,
    base_row: np.ndarray | None = None,
) -> None:
    """native.contract_rates in NumPy: without the library, and its tests' reference."""
    flat = table.reshape(*table.shape[:2], -1)
    if flat.dtype == np.complex128:
        flat = flat.view(np.float64)  # (re, im): the functions are real
    rows = np.empty((items.columns.size, flat.shape[-1]))
    for c in np.flatnonzero(np.diff(items.starts)):
        these = slice(items.starts[c], items.starts[c + 1])
        np.matmul(functions[items.columns[these]], flat[c], out=rows[these])
    found = np.zeros((items.rows.shape[0], flat.shape[-1]))
    for term, weight in zip(items.rows.T, items.weights.T, strict=True):
        found += weight[:, None] * rows[term]
    if table.dtype == np.complex128:
        found = found.view(np.complex128)
    found = found.reshape(-1, *table.shape[2:])
    out[out_row] = found if base is None else base[base_row] + found


class TrappedSlice(NamedTuple):
    """The tables of a slab on a radius axis at the nodes its pixels read (trapped_slice).

    Attributes:
        nodes: Flat nodes i n_r + k that generator holds, ascending, (count,).
        generator: S at them, (count, n_v, n_g, n_g).
        readouts: Readout tables, chi's first, (R, n_nodes, n_r, n_v, n_g), complex; 0 at the
            other nodes, which no pixel reads.
        trace: (n_nodes, n_r, n_v, n_g), likewise.
    """

    nodes: np.ndarray
    generator: np.ndarray
    readouts: np.ndarray
    trace: np.ndarray


def _sparse_zeros(shape: tuple[int, ...], dtype: type = float) -> np.ndarray:
    """Zeros of which only the pages written are ever mapped, for tables filled at a few nodes.

    np.zeros asks Linux for huge pages: the first write to each of them zeroes 2 MB.
    """
    pages = mmap.mmap(
        -1,
        math.prod(shape) * np.dtype(dtype).itemsize,
        flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
    )
    if hasattr(mmap, "MADV_NOHUGEPAGE"):  # Linux
        with contextlib.suppress(OSError):  # a kernel without huge pages refuses
            pages.madvise(mmap.MADV_NOHUGEPAGE)
    return np.frombuffer(pages, dtype).reshape(shape)


def _empty_slice(table: PumpingTable, nodes: TableNodes) -> TrappedSlice:
    """A TrappedSlice at the nodes with its generator unset and the rest 0."""
    rows = table.trace.shape[1:]
    return TrappedSlice(
        nodes.intensity * nodes.shape[1] + nodes.radius,
        np.empty((nodes.intensity.size, *table.generator.shape[1:])),
        _sparse_zeros((TRAPPED_READOUTS, *nodes.shape, *rows), complex),
        _sparse_zeros((*nodes.shape, *rows)),
    )


def _paired(rows: np.ndarray) -> np.ndarray:
    """Real rows (..., n_g, 2) of the two ground F as row_F1 + i row_F2, (..., n_g): a view."""
    return rows.view(np.complex128)[..., 0]


def trapped_slice(
    trapped: TrappedTable,
    rates,
    nodes: TableNodes,
    into: TrappedSlice | None = None,
    n_threads: int = native.N_THREADS,
) -> TrappedSlice:
    """The pumping table at the trapping rates of each radial node, at the nodes of the tables.

    The R = 0 table plus the Chebyshev contraction of the corrections on the coarse grid,
    interpolated to the full grid's intensities. At rates 0 the corrections are exactly 0.

    Readouts 1 to 3 are the decay, the uptake and the trapping excitation R_F uptake_F of the two
    ground F (full values, the contraction alone), each paired as row_F1 + i row_F2: the solve reads
    them as chi, over the trace.

    These rows are interpolated as S is: from the coarse intensities to the table's nodes, then to the
    pixels. Where the coarse nodes are nodes of the table (build_trapped_table's default range, or any whole
    number of decades at the default densities) that is one linear interpolation; elsewhere chi differs by
    8.8e-6 of its largest value from the direct one at 64 nodes a decade (1.3e-4 at 12), within the coarse
    grid's own error (TRAPPING_POINTS_PER_DECADE).

    Args:
        trapped: The TrappedTable.
        rates: Trapping rates R_F of each ground F (ascending F) at each radius node, s^-1,
            (n_F, nodes.shape[1]).
        nodes: The TableNodes to build (table_nodes).
        into: The TrappedSlice of an earlier call at the same nodes, overwritten; None allocates one.
        n_threads: Threads of the contraction, at most one per physical core is used.

    Returns:
        The TrappedSlice: into, if given.

    Raises:
        ValueError: If a rate is negative, non-finite or above trapped.rate_max.
    """
    rates = np.asarray(rates, dtype=float)
    _check_trapping_rates(rates, trapped.rate_max)
    first, second = (
        trapping_weights(trapped.rates, r, trapped.decay_rate) for r in rates
    )
    pairs = (first[:, :, None] * second[:, None, :]).reshape(len(first), -1)
    table = trapped.table
    found = _empty_slice(table, nodes) if into is None else into
    contract = (
        functools.partial(native.contract_rates, n_threads=n_threads)
        if native.available()
        else _contracted
    )
    rows = table.trace.shape[1:]
    chi, decay, uptake, pumped = found.readouts.reshape(TRAPPED_READOUTS, -1, *rows)
    for values, out, out_row, base in (
        (
            trapped.generator,
            found.generator,
            np.arange(found.nodes.size),
            table.generator,
        ),
        (trapped.readout, chi, found.nodes, table.readout),
        (_paired(trapped.decay), decay, found.nodes, None),
        (_paired(trapped.uptake), uptake, found.nodes, None),
        (trapped.trace, found.trace.reshape(-1, *rows), found.nodes, table.trace),
    ):
        values = np.asarray(values)
        contract(
            values.reshape(values.shape[0], pairs.shape[1], *values.shape[3:]),
            pairs,
            nodes.items,
            out,
            out_row,
            None if base is None else np.asarray(base),
            nodes.intensity,
        )
    parts = (
        uptake[found.nodes].view(np.float64).reshape(-1, *rows, TRAPPED_GROUND_COUNT)
    )
    pumped[found.nodes] = _paired(parts * rates.T[nodes.radius][:, None, None, :])
    return found


class RateFunctions(NamedTuple):
    """The functions of the four trapping rates that span the trapped answer of two beams, each 0 where every rate is 0.

    phi_k = sum_t coefficients[t, k] (T_t(x) - T_t(-1)), T_t a product of Chebyshev polynomials of x_a = 2 s_a / s_a,max - 1,
    s_a = ln(1 + R_a / Gamma_a) (trapping_rate_nodes' variable).

    Attributes:
        rate_max: Largest rate of each axis, s^-1, (4,): TWO_BEAM_LINES, then ascending ground F.
        decay_rate: Natural decay rate Gamma of each axis' line, s^-1, (4,).
        degrees: Chebyshev degrees of each term, (n_terms, 4).
        coefficients: (n_terms, K).
    """

    rate_max: np.ndarray
    decay_rate: np.ndarray
    degrees: np.ndarray
    coefficients: np.ndarray

    def at(self, rates) -> np.ndarray:
        """The K functions at rates (2 lines, 2 ground F, n), s^-1: (n, K), the pairs of a contraction.

        Raises:
            ValueError: If a rate is negative, non-finite or above rate_max, naming its line.
        """
        rates = np.asarray(rates, dtype=float).reshape(self.rate_max.size, -1)
        for k, (rate, largest) in enumerate(zip(rates, self.rate_max, strict=True)):
            _check_trapping_rates(
                rate, largest, TWO_BEAM_LINES[k // TRAPPED_GROUND_COUNT]
            )
        share = np.log1p(rates.T / self.decay_rate) / np.log1p(
            self.rate_max / self.decay_rate
        )
        return _rate_terms(share, self.degrees) @ self.coefficients


@dataclass(frozen=True)
class TwoBeamTrappedTable:
    """Two-beam pumping table with the trapping rates R_l,F of both lines and ground F.

    The rows M that act on the kept coordinates of an item (intensity pair, class) are, in this
    order, the generator's, Re then Im of the readout of each of TWO_BEAM_LINES, the trace and
    the PHOTON_ROWS counters. M = P K^-1 (_eliminate), P the plain Schur complement. P N and K N are
    tabulated, not M: they vary slowly with the intensities and the velocity near resonance,
    where M does not. N, diagonal (_bounding), of each item at zero rates, bounds the columns that
    grow alike in P and K where the slaved block is nearly singular (|K| = 182 at 3e7 W/m^2 of
    D1, 120 C, -1.5 / +1.5 GHz); it leaves M as it is. two_beam_slice interpolates them, then forms M. M at zero rates is that of
    table, whatever the coarse axes; the items that table keeps at K = 1 (GROWTH_RATE_LIMIT) keep
    it at every rate.

    Attributes:
        table: The TwoBeamTable at zero rates.
        functions: The K functions of the rates.
        nodes: Coarse nodes of each intensity axis of table, indices, (n_cf,) and (n_cd,).
        classes: Coarse velocity classes, indices, (n_cv,).
        change: Coefficients of the change from zero rates of P N, then of K N, on the functions, float32,
            (n_cf n_cd, K, n_cv, n_rows + n_g, n_g); no Doppler weight nor chi_prefactor, readouts per unit Omega.
        zero: P N of the counters, K N, then the row of N, at zero rates on the whole intensity grid,
            (n_f n_d, n_cv, PHOTON_ROWS + n_g + 1, n_g). The counters are the decay of each line into
            each ground F per unit Gamma, (line, F), then the net uptake of its trapped light per
            unit R_line,F.
        plain: Whether table has K = 1, (n_f n_d, n_velocity).
        scale: chi_prefactor times the Doppler weight of each line's readout, (2, n_velocity).
        collision: Line mapped to the Rates of table, for the photon side of the closures.
    """

    table: TwoBeamTable
    functions: RateFunctions
    nodes: tuple[np.ndarray, np.ndarray]
    classes: np.ndarray
    change: np.ndarray
    zero: np.ndarray
    plain: np.ndarray
    scale: np.ndarray
    collision: dict[str, Rates]

    @functools.cached_property
    def dark_decay(self) -> tuple[np.ndarray, ...]:
        """Per line, change's decay rows P N at the pair without that line's light, with the N of each pair, float32, (n_cf n_cd, K, n_cv, n_F, n_g)."""
        axes = tuple(node.size for node in self.nodes)
        change = self.change.reshape(*axes, *self.change.shape[1:])
        whole = (self.table.fluid_intensities.size, self.table.defect_intensities.size)
        bound = self.zero[:, :, -1].reshape(*whole, *self.zero[0, :, -1].shape)
        bound = bound[np.ix_(*self.nodes)][:, :, None, :, None]
        counters = self.table.thermal.size + TABLE_ROWS
        found = []
        for axis in range(len(TWO_BEAM_LINES)):
            start = counters + TRAPPED_GROUND_COUNT * axis
            stored = np.take(change, [0], axis=axis)
            stored = stored[..., start : start + TRAPPED_GROUND_COUNT, :]
            rows = stored * (bound / np.take(bound, [0], axis=axis))
            found.append(rows.astype(np.float32).reshape(-1, *rows.shape[2:]))
        return tuple(found)


class _TwoBeamChanges(NamedTuple):
    """The arrays of a TwoBeamTrappedTable that its build stores in the disk cache, table apart."""

    functions: RateFunctions
    nodes: tuple[np.ndarray, np.ndarray]
    classes: np.ndarray
    change: np.ndarray
    zero: np.ndarray
    plain: np.ndarray


def _rate_terms(share: np.ndarray, degrees: np.ndarray) -> np.ndarray:
    """Chebyshev products of 2 share - 1, (n, 4), minus their value at share 0: exactly 0 there, (n, n_terms)."""
    powers = np.polynomial.chebyshev.chebvander(2 * share - 1, int(degrees.max()))
    products = np.prod(powers[:, np.arange(degrees.shape[1]), degrees], axis=-1)
    return products - (-1.0) ** degrees.sum(axis=1)


def _rate_samples(degrees: np.ndarray) -> np.ndarray:
    """RATE_SAMPLES points of [0, 1]^4 that determine the terms, by pivoted QR over random candidates.

    The candidates are dense at the edges and at zero rates (one rate or several there, or all small), and
    each is weighted by _relative_weight.
    """
    draw = np.random.default_rng(RATE_SEED)
    shape = (RATE_CANDIDATES, degrees.shape[1])
    share = (1 - np.cos(np.pi * draw.random(shape))) / 2
    edge, small = RATE_CANDIDATES // 5, RATE_CANDIDATES // 3
    share[:edge][draw.random((edge, shape[1])) < 1 / 2] = 0
    share[small:] *= 10 ** (
        -RATE_SMALL_DECADES * draw.random((RATE_CANDIDATES - small, 1))
    )
    rows = _rate_terms(share, degrees) * _relative_weight(share)
    chosen = np.empty(0, dtype=int)
    while chosen.size < RATE_SAMPLES:
        left = np.setdiff1d(np.arange(RATE_CANDIDATES), chosen)
        order = scipy.linalg.qr(rows[left].T, pivoting=True, mode="r")[1]
        chosen = np.append(chosen, left[order[: degrees.shape[0]]])
    return share[chosen[:RATE_SAMPLES]]


def _relative_weight(share: np.ndarray) -> np.ndarray:
    """Weight (n, 1) that makes the fit's error relative to the change, which is linear in small rates."""
    return 1 / (share.sum(axis=1, keepdims=True) + RATE_WEIGHT_FLOOR)


def _item_rows(generator: np.ndarray, rows: np.ndarray, n_g: int) -> np.ndarray:
    """Real rows on the kept coordinates: generator, Re then Im of the readouts, trace, then the rows of the split's counters."""
    rows = rows[..., :n_g]
    readouts = rows[..., :-1, :]
    return np.concatenate(
        [
            generator[..., :n_g, :n_g],
            readouts.real,
            readouts.imag,
            rows[..., -1:, :].real,
            generator[..., n_g:, :n_g],
        ],
        axis=-2,
    )


def _plain_and_mixing(rabi, split, factors, n_g: int) -> np.ndarray:
    """P, then K, of every node and class, (n_nodes, n_classes, n_rows + n_g, n_g).

    The last n_g counters of _two_beam_counters read the kept coordinates: their rows are K^-1.

    Args:
        rabi: Rabi pairs of the nodes, rad/s, (n_nodes, 2); 0 takes the readout's slope.
        split: The two-beam split with _two_beam_counters.
        factors: Its class factors, packed when the library is available.
        n_g: Kept ground coordinates; the split's other ones are the counters.
    """
    if native.available():
        found = elimination.native_nodes(rabi, factors, split.blocks)
    else:
        found = elimination.node_map(
            rabi, factors=factors, split=split.blocks, edge=True
        )
    rows = _item_rows(np.asarray(found[0]), np.asarray(found[1]), n_g)
    with ThreadPoolExecutor(native.N_THREADS) as pool:
        parts = np.array_split(rows, native.N_THREADS)
        return np.concatenate(list(pool.map(_mixing, parts)))


def _mixing(rows: np.ndarray) -> np.ndarray:
    """M, then K^-1, turned into P = M K, then K."""
    n_g = rows.shape[-1]
    mixing = np.linalg.inv(rows[..., -n_g:, :])
    return np.concatenate([rows[..., :-n_g, :] @ mixing, mixing], axis=-2)


def _bounding(mixing: np.ndarray) -> np.ndarray:
    """N, one factor a column (..., 1, n), of each K (..., n, n): 1 / sqrt(1 + |column|^2). K N stays below 1, and N is smooth, where K has a pole."""
    return 1 / np.hypot(1, np.linalg.norm(mixing, axis=-2, keepdims=True))


def _node_factors(split, classes: np.ndarray):
    """The class factors in the form the node kernel at hand takes."""
    if native.available():
        return elimination.packed_class_factors(split.blocks, classes)
    else:
        return elimination.all_class_factors(split.blocks, classes)


def _rate_changes(
    rabi, detunings: np.ndarray, sets: np.ndarray, split, n_g: int
) -> Iterator[tuple[slice, int, np.ndarray]]:
    """_plain_and_mixing at each set of rates minus that at zero rates, times N (_bounding), RATE_BATCH_NODES nodes of one class at a time.

    Args:
        rabi: Rabi pairs, rad/s, (n_nodes, 2).
        detunings: Class detunings, rad/s, (n_classes, 2).
        sets: Sets of the four rates, s^-1, (n_sets, 4).
        split: _trapping_split.
        n_g: Kept ground coordinates.

    Yields:
        The block's nodes, its class, and its changes (n_sets, n_block_nodes, n_rows + n_g, n_g).
    """
    every = np.concatenate([np.zeros((1, sets.shape[1])), sets])
    for k, detuning in enumerate(detunings):
        classes = np.column_stack([np.tile(detuning, (len(every), 1)), every])
        factors = _node_factors(split, classes)
        for first in range(0, len(rabi), RATE_BATCH_NODES):
            nodes = slice(first, first + RATE_BATCH_NODES)
            found = _plain_and_mixing(rabi[nodes], split, factors, n_g)
            found = np.swapaxes(found, 0, 1)
            yield nodes, k, (found[1:] - found[:1]) * _bounding(found[0, :, -n_g:])


def _set_products(changes: Iterable, weights: np.ndarray, n_g: int) -> np.ndarray:
    """Inner products of the changes between sets of rates, (n_sets, n_sets), summed over _rate_changes' blocks.

    Each kind of row (_row_kinds) counts over its largest change, and each class by its Doppler weight (n_classes,).
    """
    kinds = _row_kinds(n_g)
    largest = np.zeros(kinds.max() + 1)
    products = 0.0  # one (n_sets, n_sets) for each kind
    for _, k, change in changes:
        parts = [change[..., kinds == kind, :] for kind in range(largest.size)]
        largest = np.maximum(largest, [np.abs(part).max() for part in parts])
        flat = [part.reshape(len(change), -1) for part in parts]
        products += weights[k] * np.stack([rows @ rows.T for rows in flat])
    return np.tensordot(1 / largest**2, products, axes=1)


def _fitted_functions(
    share: np.ndarray, degrees: np.ndarray, products: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The RATE_FUNCTIONS combinations of the terms that best span the changes at the sample rates.

    They are the leading left singular vectors of the changes.

    Args:
        share: Sample rates, (n_sets, 4) (_rate_samples).
        degrees: Of the terms, (n_terms, 4).
        products: _set_products of the changes at some nodes and classes, (n_sets, n_sets).

    Returns:
        RateFunctions.coefficients, (n_terms, K), and the matrix (K, n_sets) from the changes at the sample rates to their coefficients on the functions.
    """
    relative = _relative_weight(share)
    vectors = np.linalg.eigh(relative * products * relative.T)[1]
    vectors = vectors[:, : -RATE_FUNCTIONS - 1 : -1]
    inverse = np.linalg.pinv(_rate_terms(share, degrees) * relative)
    return inverse @ vectors, (vectors * relative).T


def _row_kinds(n_g: int) -> np.ndarray:
    """What each row of _plain_and_mixing is: generator, readout of each line, trace, counters or K, (n_rows + n_g,)."""
    lines = 1 + np.arange(len(TWO_BEAM_LINES))
    trace, counter, mixing = lines[-1] + np.arange(1, 4)
    return np.concatenate(
        [
            np.zeros(n_g, int),
            lines,
            lines,
            [trace],
            np.full(PHOTON_ROWS, counter),
            np.full(n_g, mixing),
        ]
    )


def _coarse_axis(size: int, step: int) -> np.ndarray:
    """Every step-th index of an axis and its last one."""
    return np.unique(np.append(np.arange(0, size, step), size - 1))


def _stored_nodes(axis: np.ndarray, few: float, every: float) -> np.ndarray:
    """Indices of the nodes of an intensity axis that keep the change: the first two and the last, every 4th below few, every one from every up, every 2nd between (STORED_NODES)."""
    index = np.arange(axis.size)
    step = np.where(axis < few, 4, np.where(axis < every, 2, 1))
    return np.union1d(index[index % step == 0], [0, 1, axis.size - 1])


def _cubic_stencil(coarse: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cubic Lagrange interpolation from ascending points to at: indices into coarse and weights, (n, CUBIC_POINTS) each, or as many as there are points.

    At a point of coarse the weights are exactly one-hot.
    """
    width = min(CUBIC_POINTS, coarse.size)
    above = np.searchsorted(coarse, at, side="right")
    first = np.clip(above - width // 2, 0, coarse.size - width)
    index = first[:, None] + np.arange(width)
    points = coarse[index].astype(float)
    weights = np.ones(index.shape)
    for j, k in itertools.permutations(range(width), 2):
        weights[:, j] *= (at - points[:, k]) / (points[:, j] - points[:, k])
    return index, weights


def _two_beam_counters(
    basis: Basis, sup: SuperOperators, orbit: np.ndarray
) -> Counters:
    """Decay into each ground F per unit Gamma, then the net uptake per unit R (_uptake_rows), of every line of TWO_BEAM_LINES; then the coordinates that orbit (Split.orbit) keeps, one row each."""
    keep = elimination.sector(basis, sup)
    v = hermitian_maps(basis.energy.size)[0]
    kept = np.zeros((orbit.shape[1], np.asarray(sup.thermal).size))
    kept[:, ground_block_indices(basis, sup)[0]] = (
        orbit / np.sum(orbit**2, axis=0)
    ).T  # mean over each mirror pair: even, as the reflection reduction needs
    rate = np.concatenate(
        [emission_rows(basis, line, v)[:, keep] for line in TWO_BEAM_LINES]
        + [_uptake_rows(basis, sup, line) for line in TWO_BEAM_LINES]
        + [kept]
    )
    return Counters(rate, np.zeros((len(TWO_BEAM_LINES), *rate.shape)))


def _trapping_split(basis: Basis, table: TwoBeamTable, rates: Mapping):
    """_two_beam_split with the four trapping terms and the _two_beam_counters.

    Raises:
        ValueError: If a line has other than TRAPPED_GROUND_COUNT ground F, if the Liouvillian has
            no optical split, or if it does not keep the coordinates of table.
    """
    sup = build_superoperators(basis, polarisation=TWO_BEAM_POLARISATION)
    for line in TWO_BEAM_LINES:
        _check_trapped_basis(sup, line)
    return _checked_split(
        _two_beam_split(
            basis,
            sup,
            rates,
            extra=tuple(
                term
                for line in TWO_BEAM_LINES
                for term in np.asarray(sup.trapping[line])
            ),
            counters=_two_beam_counters(basis, sup, table.orbit),
        ),
        table.orbit,
    )


def build_two_beam_trapped_table(
    temperature: float,
    fluid_detuning: float,
    defect_detuning: float,
    *,
    rate_max: tuple[float, float] = TWO_BEAM_RATE_MAX,
    **kwargs: Any,
) -> TwoBeamTrappedTable:
    """The TwoBeamTable plus its change with the trapping rates of both lines, as RATE_FUNCTIONS functions of the four rates.

    P and K (TwoBeamTrappedTable) are eliminated at RATE_SAMPLES sets of rates, on some
    intensity nodes of each axis (STORED_NODES) and, above COARSE_CLASS_COUNT classes, on
    every COARSE_CLASS_STEP-th class. The change is cached on disk as build_two_beam_table's table,
    which has its own entry, but not kept in memory.

    Args:
        temperature: Cell temperature, K.
        fluid_detuning: D2 lab detuning, Hz (build_two_beam_table).
        defect_detuning: D1 lab detuning, Hz.
        rate_max: Largest trapping rate of either ground F of each of TWO_BEAM_LINES, s^-1.
            Rates above raise an error when the functions are evaluated.
        **kwargs: build_two_beam_table's.

    Returns:
        The TwoBeamTrappedTable.

    Raises:
        ValueError: As build_two_beam_table, on a rate_max that is not positive and finite, on
            a nonzero rates[line].trapping (the closure sets it), or as _trapping_split.
        NotImplementedError: As build_two_beam_table.
    """
    largest = tuple(float(rate) for rate in rate_max)
    if len(largest) != len(TWO_BEAM_LINES) or not all(
        0 < rate < math.inf for rate in largest
    ):
        raise ValueError(
            f"rate_max needs one positive rate for each of {TWO_BEAM_LINES}, got {rate_max}"
        )
    _check_lines(kwargs.get("rates"))
    for line_rates in (kwargs.get("rates") or {}).values():
        _check_no_fixed_trapping(line_rates, "build_two_beam_trapped_table")
    table = build_two_beam_table(temperature, fluid_detuning, defect_detuning, **kwargs)
    basis = _two_beam_basis(kwargs.get("basis"))
    plain = _two_beam_rates(
        basis,
        table.temperature,
        table.local_rate,
        kwargs.get("rates"),
        kwargs.get("spin_exchange_cross_section"),
    )
    rates = _line_rates(plain)
    cached = kwargs.get("basis") is None and kwargs.get("cache", True)
    stem = _changes_key(table, plain, largest)
    changes = disk_cache.load(stem) if cached else None
    if not isinstance(changes, _TwoBeamChanges):
        changes = _solve_changes(table, basis, rates, largest)
        if cached:
            changes = disk_cache.store(stem, changes)
    scale = _readout_scale(basis, rates, table.weights)
    return TwoBeamTrappedTable(table, *changes, scale=scale, collision=rates)


def _changes_key(
    table: TwoBeamTable, rates: tuple[_PlainRates, ...], rate_max: tuple[float, ...]
) -> str:
    """disk_cache.key of the changes of table with the trapping rates, on its axes and collision rates."""
    axes = (table.fluid_intensities, table.defect_intensities, table.velocities)
    return disk_cache.key(
        TRAPPED_CACHE_PREFIX,
        table.temperature,
        tuple(table.detuning.items()),
        rate_max,
        rates,
        [axis.tobytes() for axis in axes],
    )


def _solve_changes(
    table: TwoBeamTable, basis: Basis, rates: Mapping, rate_max: tuple[float, ...]
) -> _TwoBeamChanges:
    """The _TwoBeamChanges of table (build_two_beam_trapped_table's computation)."""
    split = _trapping_split(basis, table, rates)
    n_g = table.thermal.size
    pairs = _rabi_pairs(basis, (table.fluid_intensities, table.defect_intensities))
    _, delta = _two_beam_detunings(basis, *table.detuning.values())
    detunings = _line_detunings(delta, rates, table.velocities)
    step = COARSE_CLASS_STEP if table.n_velocity > COARSE_CLASS_COUNT else 1
    classes = _coarse_axis(table.n_velocity, step)
    zero = _at_zero_rates(pairs, detunings[classes], split, n_g)
    bounds = STORED_NODES if zero[..., -1, :].min() > 1 / NEAR_POLE else NEAR_POLE_NODES
    nodes = (
        _stored_nodes(table.fluid_intensities, *bounds[0]),
        _stored_nodes(table.defect_intensities, *bounds[1]),
    )
    coarse = pairs[np.ix_(*nodes)]
    degrees = np.array(
        [
            term
            for term in itertools.product(range(RATE_DEGREE + 1), repeat=4)
            if 0 < sum(term) <= RATE_DEGREE
        ]
    )
    share = _rate_samples(degrees)
    largest = np.repeat(rate_max, TRAPPED_GROUND_COUNT)
    decay_rate = np.repeat(
        [float(basis.decay_rate[line]) for line in TWO_BEAM_LINES], TRAPPED_GROUND_COUNT
    )
    sets = decay_rate * np.expm1(share * np.log1p(largest / decay_rate))
    some = classes[:: max(1, classes.size // SAMPLE_CLASSES)]
    ends = (_coarse_axis(axis.size, SAMPLE_NODE_STEP) for axis in nodes)
    sample = _rate_changes(
        coarse[np.ix_(*ends)].reshape(-1, len(TWO_BEAM_LINES)),
        detunings[some],
        sets,
        split,
        n_g,
    )
    coefficients, projection = _fitted_functions(
        share, degrees, _set_products(sample, table.weights[some], n_g)
    )
    coarse = coarse.reshape(-1, len(TWO_BEAM_LINES))
    plain = _kept_plain(
        basis, pairs, detunings, rates
    )  # before change is filled: their buffers go first
    n_rows = _row_kinds(n_g).size
    change = _stored_changes(
        _rate_changes(coarse, detunings[classes], sets, split, n_g),
        projection,
        (len(coarse), RATE_FUNCTIONS, classes.size, n_rows, n_g),
    )
    return _TwoBeamChanges(
        RateFunctions(largest, decay_rate, degrees, coefficients),
        nodes,
        classes,
        change,
        zero,
        plain,
    )


def _stored_changes(
    changes: Iterable, projection: np.ndarray, shape: tuple[int, ...]
) -> np.ndarray:
    """TwoBeamTrappedTable.change from _rate_changes' blocks, written CHANGE_BUFFER_CLASSES classes at a time.

    Args:
        changes: The blocks of _rate_changes, class by class.
        projection: Changes at the sets of rates to coefficients, (K, n_sets).
        shape: (n_coarse, K, n_classes, n_rows, n_g).

    Returns:
        The coefficients, float32, on disk_cache.empty.
    """
    n_nodes, n_functions, n_classes, *rows = shape
    change = disk_cache.empty(shape, np.float32)
    size = min(CHANGE_BUFFER_CLASSES, n_classes)
    buffer = np.empty((n_nodes, n_functions, size, *rows), np.float32)
    for block, k, part in changes:
        slot = k % size
        buffer[block, :, slot] = _on_functions(projection, part)
        if slot == size - 1 and block.stop >= n_nodes:
            change[:, :, k - slot : k + 1] = buffer
    rest = n_classes % size
    change[:, :, n_classes - rest :] = buffer[:, :, :rest]
    return change


def _on_functions(projection: np.ndarray, changes: np.ndarray) -> np.ndarray:
    """Coefficients of changes (n_sets, n_nodes, ...) on the rate functions, float32, (n_nodes, K, ...)."""
    found = projection @ changes.reshape(len(changes), -1)
    return np.moveaxis(found.reshape(-1, *changes.shape[1:]), 0, 1).astype(
        np.float32, order="C"
    )  # the layout native.contract_rates reads without a copy


def _at_zero_rates(
    pairs: np.ndarray, detunings: np.ndarray, split, n_g: int
) -> np.ndarray:
    """TwoBeamTrappedTable.zero at every Rabi pair of the grid (n_f, n_d, 2)."""
    still = np.zeros((len(detunings), len(TWO_BEAM_LINES) * TRAPPED_GROUND_COUNT))
    factors = _node_factors(split, np.column_stack([detunings, still]))
    found = []
    for nodes in _fluid_batches(pairs, len(detunings)):
        batch = pairs[nodes].reshape(-1, pairs.shape[-1])
        rows = _plain_and_mixing(batch, split, factors, n_g)[
            ..., -PHOTON_ROWS - n_g :, :
        ]
        bound = _bounding(rows[..., -n_g:, :])
        found.append(np.concatenate([rows * bound, bound], axis=-2))
    return np.concatenate(found)


def _kept_plain(
    basis: Basis, pairs: np.ndarray, detunings: np.ndarray, rates: Mapping
) -> np.ndarray:
    """TwoBeamTrappedTable.plain: where _split_nodes takes K = 1 in the TwoBeamTable."""
    sup = build_superoperators(basis, polarisation=TWO_BEAM_POLARISATION)
    split = _two_beam_split(basis, sup, rates)
    plain = np.empty((*pairs.shape[:2], len(detunings)), dtype=bool)
    for classes in _class_blocks(len(detunings)):
        factors = _node_factors(split, detunings[classes])
        for nodes in _fluid_batches(pairs, len(detunings[classes])):
            batch = pairs[nodes].reshape(-1, pairs.shape[-1])
            if native.available():
                growth = elimination.native_nodes(batch, factors, split.blocks)[2]
                kept = growth > GROWTH_RATE_LIMIT
            else:
                generator, _ = elimination.node_map(
                    batch, factors=factors, split=split.blocks, edge=True
                )
                kept = _growing(generator)
            plain[nodes, :, classes] = np.reshape(
                kept, (-1, pairs.shape[1], kept.shape[-1])
            )
        del factors  # before the next block's are made
    return plain.reshape(-1, len(detunings))


class PixelNodes(NamedTuple):
    """The table nodes (intensity pair, annulus) that a slab's pixels read, and the stored rows they sum (pixel_nodes).

    Attributes:
        listed: Of each set of pixels, the used node of each corner of each pixel's simplex, then its
            weight (they sum to 1 over the corners), as native.listed_nodes: ``(2 CORNERS, *pixels)``.
        pair: Flat intensity pair i_f n_d + i_d of each used node, (n_used,).
        annulus: Radius node of each used node, (n_used,).
        starts: Stored pair c of TwoBeamTrappedTable.change has the rows starts[c]:starts[c + 1], (n_cf n_cd + 1,).
        columns: Annulus of each row, (n_rows,).
        rows: Rows that each used node sums, (n_used, n_terms).
        weights: Their weights, likewise.
    """

    listed: tuple[np.ndarray, ...]
    pair: np.ndarray
    annulus: np.ndarray
    starts: np.ndarray
    columns: np.ndarray
    rows: np.ndarray
    weights: np.ndarray


def pixel_nodes(
    trapped: TwoBeamTrappedTable, radii, *pixels, n_threads: int = native.N_THREADS
) -> PixelNodes:
    """The PixelNodes of a slab, fixed over it: they depend on the intensities, not on the rates.

    On (I_f, I_d, r), each axis with its interpolation_weights t, a pixel reads the native.CORNERS
    corners of the simplex of its cell that holds it (Kuhn's: from the lower corner, one step along each axis
    in the order of decreasing t), not the 8 corners of the cell. Where the values do not depend on r
    (zero rates) it reads a triangle of the intensity cell instead of its 4 corners.

    Args:
        trapped: The TwoBeamTrappedTable.
        radii: Radius nodes of the rates, m: 0, then ascending, (n_r,).
        *pixels: Sets of pixels (the window's; a fine readout's), each (I_f, I_d, r) of its pixels in
            W/m^2, W/m^2 and m from the axis, of one shape.
        n_threads: Threads of the library.

    Returns:
        The PixelNodes.
    """
    table = trapped.table
    axes = (table.fluid_intensities, table.defect_intensities, np.asarray(radii))
    used, listed = used_nodes(axes, pixels, n_threads)
    pair, annulus = np.divmod(np.flatnonzero(used), axes[2].size)
    return PixelNodes(
        listed, pair, annulus, *_stored_rows(trapped, pair, annulus, axes[2].size)
    )


def used_nodes(
    axes, pixels, n_threads: int = native.N_THREADS
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """native.used_nodes, in NumPy where the library is not built."""
    if native.available():
        return native.used_nodes(axes, pixels, n_threads)
    else:
        return _used_nodes(axes, pixels)


def _used_nodes(axes, pixels) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """native.used_nodes in NumPy: without the library, and its tests' reference."""
    used = np.zeros([axis.size for axis in axes], dtype=bool)
    found = []
    for places in pixels:
        lower, share = (
            np.stack([np.asarray(part) for part in parts])
            for parts in zip(*map(interpolation_weights, axes, places), strict=True)
        )
        if len(axes) == native.SIMPLEX_AXES:
            found.append(_simplex(used.shape, lower, share))
            used.reshape(-1)[found[-1][0]] = True
        else:
            row, column = lower
            for i, k in itertools.product((0, 1), repeat=2):
                used[row + i, column + k] = True
    number = np.cumsum(used) - 1
    return used, tuple(
        np.concatenate([number[corner], weight], dtype=float)
        for corner, weight in found
    )


def _simplex(
    shape: tuple[int, ...], lower: np.ndarray, share: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Flat node and weight (CORNERS, *pixels) of each pixel's simplex (pixel_nodes) from its lower node and weight on each axis of a table of shape."""
    order = np.argsort(-share, axis=0, kind="stable")
    share = np.take_along_axis(share, order, axis=0)
    one = np.ones((1, *share.shape[1:]))
    weight = np.concatenate([one, share]) - np.concatenate([share, 0 * one])
    strides = np.array([shape[1] * shape[2], shape[2], 1])
    corner = np.cumsum(
        np.concatenate([np.tensordot(strides, lower, 1)[None], strides[order]]), axis=0
    )
    return corner, weight


def _stored_rows(
    trapped: TwoBeamTrappedTable, pair: np.ndarray, annulus: np.ndarray, n_r: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """starts, columns, rows and weights of PixelNodes: the cubic stencils of the used nodes in TwoBeamTrappedTable.nodes, on both axes."""
    table = trapped.table
    n_d = table.defect_intensities.size
    (fluid, first), (defect, second) = (
        _cubic_stencil(coarse, at)
        for coarse, at in zip(trapped.nodes, np.divmod(pair, n_d), strict=True)
    )
    stored = (fluid[:, :, None] * trapped.nodes[1].size + defect[:, None, :]).reshape(
        pair.size, -1
    )
    weights = (first[:, :, None] * second[:, None, :]).reshape(pair.size, -1)
    needed = np.zeros((len(trapped.change), n_r), dtype=bool)
    key = stored * n_r + annulus[:, None]
    needed.reshape(-1)[key[weights != 0]] = True
    rows, columns = np.nonzero(needed)
    starts = np.searchsorted(rows, np.arange(len(needed) + 1))
    row = (np.cumsum(needed) - 1)[key]
    return starts, columns, np.where(weights != 0, row, 0), weights


def _summed_rows(
    change: np.ndarray, functions: np.ndarray, nodes: PixelNodes, n_threads: int
) -> np.ndarray:
    """The contraction: for each used node, the weighted sum of its rows functions[column] . change[stored pair], (n_used, ...)."""
    found = np.empty((nodes.pair.size, *change.shape[2:]))
    contract = (
        functools.partial(native.contract_rates, n_threads=n_threads)
        if native.available()
        else _contracted
    )
    items = native.RateRows(nodes.starts, nodes.columns, nodes.rows, nodes.weights)
    contract(change, functions, items, found, np.arange(nodes.pair.size))
    return found


def _dark_decay(
    trapped: TwoBeamTrappedTable, rates: np.ndarray, nodes: PixelNodes, n_threads: int
) -> np.ndarray:
    """What the fit of the rate functions leaves in each line's decay rows without that line's light and rates, (n_used, n_cv, PHOTON_ROWS / 2, n_g).

    A line then emits nothing: at any light and rates of the other, this error would outshine a
    weak beam's own emission, and the closure of its rates has no solution where it is negative.
    """
    left = []
    for line, stored in enumerate(trapped.dark_decay):
        other = rates.copy()
        other[line] = 0
        left.append(_summed_rows(stored, trapped.functions.at(other), nodes, n_threads))
    return np.concatenate(left, axis=2)


class TwoBeamSlice(NamedTuple):
    """The tables of a two-beam slab at the used nodes of its PixelNodes (two_beam_slice), as a listed slab takes them.

    Attributes:
        generator: S K^-1, s^-1, (n_used, n_velocity, n_g, n_g).
        readouts: chi's readout of each of TWO_BEAM_LINES, then of each line the decay, the uptake
            and the trapping excitation R_F uptake_F, each paired over the ground F as
            row_F1 + i row_F2 (trapped_slice), (TWO_BEAM_READOUTS, n_used, n_velocity, n_g).
        trace: (n_used, n_velocity, n_g).
    """

    generator: np.ndarray
    readouts: np.ndarray
    trace: np.ndarray


def two_beam_slice(
    trapped: TwoBeamTrappedTable,
    rates,
    nodes: PixelNodes,
    n_threads: int = native.N_THREADS,
) -> TwoBeamSlice:
    """The two-beam table at the trapping rates of each annulus, at the used nodes.

    At rates 0 the generator, chi's readouts and the trace are exactly those of trapped.table.

    Args:
        trapped: The TwoBeamTrappedTable.
        rates: R_line,F at each radius node, s^-1, (2 lines, 2 ground F, n_r).
        nodes: The pixel_nodes of the slab.
        n_threads: Threads of the contraction.

    Returns:
        The TwoBeamSlice.

    Raises:
        ValueError: If a rate is negative, non-finite or above the table's rate_max of its line.
    """
    rates = np.asarray(rates, dtype=float)
    table = trapped.table
    functions = trapped.functions.at(rates)
    summed = _summed_rows(trapped.change, functions, nodes, n_threads)
    decay_rows = table.thermal.size + TABLE_ROWS + np.arange(PHOTON_ROWS // 2)
    summed[:, :, decay_rows] -= _dark_decay(trapped, rates, nodes, n_threads)
    shape = (nodes.pair.size, table.n_velocity, table.thermal.size)
    found = TwoBeamSlice(
        np.empty((*shape, shape[-1])),
        np.empty((TWO_BEAM_READOUTS, *shape), dtype=complex),
        np.empty(shape),
    )
    onto = _class_weights(trapped)
    step = max(1, SLICE_BATCH_ITEMS // table.n_velocity)
    for start in range(0, nodes.pair.size, step):
        these = slice(start, start + step)
        pair = nodes.pair[these]
        rows, counters = _table_and_counters(trapped, pair, onto, summed[these])
        generator, real, imaginary, trace = np.split(
            rows,
            np.cumsum([shape[-1], len(TWO_BEAM_LINES), len(TWO_BEAM_LINES)]),
            axis=2,
        )
        found.generator[these] = generator
        found.trace[these] = trace[:, :, 0]
        counters *= table.weights[:, None, None]
        decay, uptake = np.split(
            counters.reshape(*counters.shape[:2], -1, TRAPPED_GROUND_COUNT, shape[-1]),
            2,
            axis=2,
        )
        pumped = (
            uptake
            * np.moveaxis(rates[..., nodes.annulus[these]], -1, 0)[:, None, ..., None]
        )
        paired = [
            part[..., 0, :] + 1j * part[..., 1, :] for part in (decay, uptake, pumped)
        ]
        found.readouts[:, these] = np.moveaxis(
            np.concatenate([real + 1j * imaginary, *paired], axis=2), 2, 0
        )
    return found


def _class_weights(trapped: TwoBeamTrappedTable) -> np.ndarray:
    """Cubic interpolation from the coarse velocity classes to every one, (n_velocity, n_cv)."""
    velocities = trapped.table.velocities
    index, weights = _cubic_stencil(velocities[trapped.classes], velocities)
    onto = np.zeros((velocities.size, trapped.classes.size))
    np.put_along_axis(onto, index, weights, axis=1)
    return onto


def _table_and_counters(
    trapped: TwoBeamTrappedTable, pair: np.ndarray, onto: np.ndarray, summed: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The rows M = P K^-1 at intensity pairs from the change summed there: those of the table, then the counters.

    P and K stand for P N and K N. The table's rows are M0 + (dP - M0 dK) K^-1, M0 those of
    trapped.table: exactly M0 at zero rates.

    Args:
        trapped: The TwoBeamTrappedTable.
        pair: Flat intensity pairs, (n,).
        onto: _class_weights.
        summed: Change of P N, then K N, at them, (n, n_cv, n_rows + n_g, n_g).

    Returns:
        (n, n_velocity, n_g + TABLE_ROWS, n_g), readouts with trapped.scale, and the counters
        (n, n_velocity, PHOTON_ROWS, n_g).
    """
    table = trapped.table
    n_g = table.thermal.size
    change, zero = (
        (onto @ part.reshape(*part.shape[:2], -1)).reshape(
            pair.size, len(onto), -1, n_g
        )
        for part in (summed, trapped.zero[pair])
    )
    counted, mixing, bound = np.split(zero, [PHOTON_ROWS, PHOTON_ROWS + n_g], axis=2)
    plain = trapped.plain[pair][..., None, None]
    mixing_change = np.where(plain, 0.0, change[..., -n_g:, :])
    mixing = np.where(plain, bound * np.eye(n_g), mixing + mixing_change)  # K = 1: N
    readouts = np.stack(
        [
            table.readout[line].reshape(-1, len(onto), n_g)[pair]
            for line in TWO_BEAM_LINES
        ],
        axis=2,
    )
    base = np.concatenate(
        [
            table.generator.reshape(-1, len(onto), n_g, n_g)[pair],
            readouts.real,
            readouts.imag,
            table.trace.reshape(-1, len(onto), 1, n_g)[pair],
        ],
        axis=2,
    )
    rows = change[..., : n_g + TABLE_ROWS, :]
    lines = len(TWO_BEAM_LINES)
    for start in (n_g, n_g + lines):
        rows[..., start : start + lines, :] *= trapped.scale.T[..., None]
    rows -= base @ mixing_change
    counters = counted + change[..., -PHOTON_ROWS - n_g : -n_g, :]
    turned = np.linalg.solve(
        np.swapaxes(mixing, -1, -2),
        np.swapaxes(np.concatenate([rows, counters], axis=2), -1, -2),
    )
    found = np.swapaxes(turned, -1, -2)
    return base + found[..., :-PHOTON_ROWS, :], found[..., -PHOTON_ROWS:, :].copy()
