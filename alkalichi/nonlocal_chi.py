"""Tier 2: nonlocal chi(x, y) of a slab from ballistic transport of the ground populations.

Per Doppler class (v_z is kept by collisions; v_perp is independent of v_z), the ground
populations F(r) obey the BGK-closed ballistic balance F = G * [(gamma_c + S(I(r))) F + s] with
G the Skupin kernel at the velocity-randomising rate gamma_c (alkalichi.ballistic) and S, s the
local pumping (alkalichi.pumping). The cell wall re-emits thermal atoms: F = p_th outside the
disk |r| < R, which is exact for a convex cell (docs/explanation/nonlocal.md). With the field
frozen for the slab, the problem is linear in delta = F - p_th:

    delta - m G * [(gamma_c + S) delta] = m G * [m (S p_th + s)],    m = 1 on the disk,

solved by GMRES, right-preconditioned per pixel by (1 - tau S)^-1 with tau the kernel's dwell
time at the beam's scales, with the residual |b - A M y| checked afterwards. chi per pixel is
sum_j (readout_j . F_j) / (trace_j . F_j), as in tier 1.
"""

import functools
import math
import time
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, tree_util
from jax.core import Tracer
from jax.scipy.sparse.linalg import gmres

from alkalichi import cuda, metal, native, trapping
from alkalichi.ballistic import (
    PlaneGrid,
    RadialGrid,
    crop,
    embed,
    plane_grid,
)
from alkalichi.basis import build_basis
from alkalichi.constants import CELL_RADIUS, ISOTOPES, VELOCITY_CHANGING_CROSS_SECTION
from alkalichi.liouvillian import (
    build_superoperators,
    component_transfer,
    ground_projectors,
)
from alkalichi.pumping import (
    TWO_BEAM_LINES,
    PumpingTable,
    TransferTerms,
    TrappedTable,
    TwoBeamTable,
    _contracted,
    interpolate_grid,
    interpolate_rows,
    interpolation_weights,
    trapped_slice,
    trapping_weights,
)
from alkalichi.rates import (
    ExcitationLoss,
    excitation_loss_rate,
    number_density,
    redistributed_share,
    spin_exchange_rate,
)
from alkalichi.window import WindowSlab, window_slab

if TYPE_CHECKING:
    from scipy.interpolate import CubicSpline

RADIAL_ROW = 128  # radial nodes per row of the box a radial grid's "native" slab is laid out on (_on_rows), one pool task of its pixel passes: warm two-beam march slab at 2048 nodes on RADIAL_THREADS 62.6 ms against 63.1 at 192, 76.5 at 256 (M3 Max, 2026-12-11, HODLR convolution: two beams at 150 C, 20 slabs of 1 mm, 145 x 241 table nodes, 19 classes; at 16 threads 256 was fastest, 200 ms against 245 at 64, 214 at 512, 283 at 2048)
RADIAL_THREADS = 10  # pool threads of a radial grid's "native" solve, at most native.N_THREADS: the M3 Max's 4 efficiency cores straggle in its short passes (P = 1858 pixels): warm slab 62.6 ms on 10 against 62.7 on 8, 65.8 on 12, 68.3 on 6, 149.8 on 16 at RADIAL_ROW (same configuration)
RADIAL_LANES = 10  # velocity classes of a radial grid's "native" solve solved at once, one pool thread each (ak_slab_problem lanes), at most RADIAL_THREADS: warm slab_solve 25.0 ms on 10 lanes against 34.8 serial on 10 threads, 24.2 on 12, 23.6 on 14, 23.3 on 16, the longest class the floor (same configuration, 2048 nodes, 2026-12-11); 10 leaves the efficiency cores and two performance cores free
RADIAL_BLOCK_RADIUS = 2e-4  # m; the nodes with r below it are the coarse block of a radial grid's "native" solve (_block_pixels), an exact solve there inside the preconditioner for the slow mode a narrow on-axis beam pumps onto the smallest-r nodes: 0.2 mm = 0.8 u / gamma_c; warm two-beam march slab (radial.py's 80 um defect at 150 C) 217 and 242 operator calls at 2048 and 4096 nodes against 412 and 841 without, 397 and 628 at 0.1 mm, 200 and 221 at 0.4 mm (slower: 68 and 234 ms against 37 and 113, the LU of the larger block); 262 calls at 8192 against 1347 (M3 Max, 2026-12-11)
SOLVE_TOLERANCE = 1e-5  # relative residual; delta chi error 4.1e-6 to 2.0e-5 of max |delta chi| at 5 W, cold (docs/reference/tier2-accuracy.md, benchmarks/profiles/2026-12-04-sigma-vc.md a); warm 200-slab march 1.3e-5 to 2.1e-5 (benchmarks/profiles/2026-12-03-march-growth.md); not lower: below 3e-6 (DEVICE_MARGIN + STOP_FLOOR) the GPU device acceptance is off, and 1e-6 costs 2.7x the warm 256^2 CUDA march slab (same profile, b and c)
KRYLOV_DIMENSION = 30  # GMRES restart length; a class takes 16-28 operator calls to reach SOLVE_TOLERANCE cold on the owner regime, inside one restart cycle (21-32 at 1e-6, 19-31 at 2e-6; 9-20 at sigma_vc = sigma_SE) (benchmarks/profiles/2026-12-04-sigma-vc.md a, docs/reference/tier2-accuracy.md)
TWO_BEAM_KRYLOV_DIMENSION = 30  # GMRES restart length of chi_maps's library solves. 15 until 2026-12-16 (cold -10 % and -8 %, warm -5 % and +4 % at 256^2 and 512^2 at sigma_vc = 2.5e-17 m^2): at 1.0e-18 m^2 a strong 15 um defect stalls there (128^2: "metal" raises at 1.2e-5, "native" ends at 1.49e-5 in 4.9 s); at 30 "metal" meets 1e-5 in 2.3 s with classical steps (above native/metal/solve.cpp PIPELINED_RESTART) and "native" ends at 1.16e-5 in 3.8 s, for +69 % cold and +18 to +24 % warm on the smooth 256^2 "metal" march and 1.75 x the "metal" basis, 0.052 to 0.092 GB at 256^2; "metal" also meets 1e-5 at 30 at 2.05e-18 m^2 (benchmarks/profiles/2026-12-05-krylov-f32.md, last section, M3 Max)
MAX_RESTARTS = 40  # GMRES outer iterations
RESIDUAL_SLACK = 10.0  # chi_map accepts a reported residual up to 10 x tolerance: "jax" reports the true residual of a GMRES stopped on its Arnoldi estimate, which may sit just above it; "native" a bound from its float32 basis (native/cpu/slab_solve.cpp); "cuda" a float32 residual plus its measured margin, or under set_precision("float32") the float32 residual of a float32 solve, with no margin (alkalichi.cuda.slab_solve)
PIXEL_MATRIX_AXES = 3  # leading axes (n_velocity, n_g, n_g) of a per-pixel generator, before its grid axes
METHODS = (
    "native",
    "cuda",
    "metal",
    "jax",
)  # chi_map solvers: ak_slab_solve of the CPU, CUDA or Metal library, or the jitted JAX GMRES
TRAPPING_PIXEL_CHUNK = 65536  # in-cell pixels per pass of a trapped medium's photon sources: their interpolated rows (chunk, V, n_F, g) are 109 MB in float64 at V = 13, n_F = 2, g = 8
TRAPPING_PHOTON_NODES = 64  # photon-grid annuli of a trapped medium (design.md Q2: 64-128; bleached operator 0.3 s at 64 with its own chord table, 0.5 ms with the PhotonSide's, native, benchmarks/profiles/2026-12-22-cylinder-operator.md)
TRAPPING_NODE_STRETCH = 2.5  # dimensionless sinh stretch a of the photon nodes (_photon_radii): spacing a / sinh(a) = 0.41 R / K on the axis, below R / K out to 0.36 R, 2.5 R / K at the wall. The flat annuli of cylinder_operator err to first order in the spacing where the beam varies; record table, -2.5 GHz, 5 W, w 2.23 mm, sigma_vc 1e-18 m^2, 256 radial points: ln R_F2(0) of K 64 sits 0.078 below K 128 on radial_grid's nodes (Bessel zeros, near uniform), 0.025 here; on the photon side alone, a = 0 (uniform) / 1.5 / 2 / 2.5 / 3 shift ln Phi_F2(0) by 0.065 / 0.039 / 0.029 / 0.022 / 0.019 from K 64 to 128, and a = 3 leaves a 256^2 plane annulus without a pixel at K 64
TRAPPING_NODE_MIDPOINT = 0.5  # dimensionless; photon node k = 0..K-1 sits at u_k = (k + 0.5) / K, the middle of its cell in the stretched coordinate u (_photon_radii)
TRAPPING_CLOSURE_ITERATIONS = 80  # quasi-Newton steps of a slab's closure before RuntimeError; the slowest case found takes 48 evaluations (150 C, -0.5 GHz, 0.5 W, radial 128, 32 photon nodes, 2026-12-22)
TRAPPING_SLAB_SHARE = 1e-2  # slab tolerance over chi_map's tolerance, the closure's, at the start of a trapped closure (_Closure.tighten lowers it): at 1e-7 the slab noise in ln Phi on the record march is 1.9e-7 native (its float32 basis, NATIVE_DEVIATION_FLOOR in tests/test_pumping.py), 2.7e-7 jax, under 1/30 of the closure's 1e-5 (s3-record-native.log, s3-record-jax.log)
TRAPPING_SHARE_STEP = 0.1  # factor of the slab share each time no step lowers the residual (_Closure.tighten)
TRAPPING_SLAB_SHARE_MIN = (
    1e-4  # smallest slab share; a closure that still finds no step raises RuntimeError
)
TRAPPING_RESPONSE_SHIFT = 1e-2  # shift of ln R_F, every node of one F at once, that gives the slab's local response (_local_jacobian)
TRAPPING_JACOBIAN_STEP = (
    1e-4  # difference step in ln R of the photon side alone (_local_jacobian)
)
TRAPPING_STEP_MAX = 3.0  # largest |d ln R| of a closure step: a factor 20 in R
TRAPPING_BACKTRACKS = (
    5  # tries of a closure step, each TRAPPING_BACKTRACK of the last (_descended)
)
TRAPPING_BACKTRACK = 0.5  # factor of each shrinking
TRAPPING_SLOW_STEP = (
    0.25  # ratio of the residual's norms above which a step is slow (_closed_unknowns)
)
TRAPPING_CURVED_RESIDUAL = 0.3  # max |residual| above which a slow step rebuilds the Jacobian. Below it Broyden's updates learn the atoms' transport, which a rebuild would lose: rebuilding there too takes 68 evaluations against 20 (150 C, -2.5 GHz, 5 W, radial 128, 32 photon nodes, native, 2026-12-22); also the residual above which the previous slab's rates are no start (_closure_start): there a cold start takes 5-19 evaluations, the warm one 11-125 or fails (150 C, -2.5 GHz, 5 W state reused at 3.75 W to 0.1 mW or 0.4-1.5 x the waist, 8 to 64 photon nodes); at 100 C, -0.25 GHz and 130 C, -0.5 GHz 7-36 against 10-78 or a failure (native, M3 Max, 2026-12-22)
TRAPPING_NOISE_RESIDUAL = 100.0  # residual over the closure's tolerance below which a failed step is put down to the slab solve's error
TRAPPING_STEPS_KEPT = 40  # closure steps, the earlier slabs' included, whose residual changes the Jacobian goes on reproducing (_updated): a warm slab of a 16-slab march takes 5.0 evaluations with them, 6.3 with the steps of its own slab alone, 7.4 with plain Broyden updates, 4.9 with 100 (150 C, -2.5 GHz, 5 W, radial 256, 64 photon nodes, native, M3 Max, 2026-12-22)
TRAPPING_STEP_SHARE = 0.1  # least share of a step's norm that the projection off the kept steps leaves (_updated); 0.03 takes 4.8 evaluations a slab on that march
TRAPPING_STEP_RANK = 1e-3  # share of a kept step's norm outside the newer ones below which it is no direction of its own (_updated)
TRANSFER_ANDERSON_DEPTH = (
    3  # earlier iterates in the closure's Anderson mixing (design_main.md 3)
)
TRANSFER_CLOSURE_ITERATIONS = (
    30  # slab solves of a transfer closure before RuntimeError (design_main.md 3)
)
TRANSFER_SLAB_SHARE = 1e-1  # slab tolerance inside a transfer closure over chi_map's tolerance. With TRANSFER_CLOSURE_SHARE 1, the closed chi's distance to a 10x tighter closure, against a transfer-free slab's at tolerance 1e-5 to one at 1e-7 (of max|chi - chi0|): after an 8-slab march losing 1 % of the power per slab 4.1e-6 against 1.4e-5 (plane 256^2 at 50 um) and 5.9e-6 against 1.4e-5 (radial 1024); cold 1.1e-5 against 4.7e-6 and 1.5e-5 against 1.6e-5; shares 1, 1 give 6.9e-5 after the march on the radial grid. 0.61 s per plane slab against 2.27 s at shares 1e-2, 1e-1 without the drift (native CPU, M3 Max, 150 C, -2.5 GHz, 5 W, 2026-12-17)
TRANSFER_BASE_TERMS = 1  # base terms of a transfer slab's table (native.slab_create n_base): X_i, then its n_levels - 1 slopes dX_i/dd_j (TransferTerms, _transfer_tables)
TRANSFER_CLOSURE_SHARE = 1.0  # closure tolerance over chi_map's tolerance: max |mu(slab at mu) - mu| per atom on the transfer nodes (Doppler weights summing to ~1); measured with TRANSFER_SLAB_SHARE
WINDOW_SHARE = 0.6  # over the tolerance: the most that a reduced slab's own error (WindowSlab.error) may be, and the residual one beam is solved to (_solve_tolerance)
TWO_BEAM_WINDOW_SHARE = 0.5  # the same residual with two beams: at 0.6 a cold "native" slab (128^2, 170 C, 1e-5) is 1.02 tolerances off the converged cell where the whole cell is 0.82, at 0.5 0.89 (benchmarks/profiles/2026-12-22-window-only.md)
WINDOW_SIZES = {
    "native": (1.9e6, 50_000, math.inf),
    "cuda": (3.4e6, 0, math.inf),
}  # library methods that solve a slab on its window alone where they can: the least unknowns (classes x levels x pixels) and pixels of the whole cell, from which 100 marched slabs repay its setup at tolerance 1e-5, and the loosest tolerance. One beam at -2.5 GHz from 144^2 on an M3 Max, from 192^2 on an RTX 3050 (12.8 mm window; 109 slabs at 192^2 and tolerance 3e-5); "native" marches slower on it at 96^2, 28 500 pixels in the cell (benchmarks/profiles/2026-12-22-window-only.md)
TWO_BEAM_WINDOW_SIZES = {
    "native": (0, 50_000, 1e-5),
    "cuda": (7e6, 0, math.inf),
}  # the same with two beams, in the 12.8 mm window: "native" from 128^2, and not above 1e-5, since at 3e-5 it marches 15 % slower at 128^2 and 8 % slower at 192^2, and one slab in 18 at 256^2 is further from the converged chi than the whole cell's, 1.04 tolerances against 1.01; "cuda" from 15 classes at 128^2 (383 slabs there at 150 C and 3e-5) and 9 at 160^2 (same profile)
WINDOW_TOLERANCE = 2e-6  # below it the whole cell is solved: a choice, not a bound, since WindowSlab.error is never under the measured error in the 60 cases of the same profile
SLAB_LIBRARIES = {
    "native": native,
    "cuda": cuda,
    "metal": metal,
}  # the slab_* wrappers and slab_fine_chi of each library method
LIBRARY_NEEDS = {
    "native": "the native extension",
    "cuda": "the CUDA extension and a CUDA device: build it with ALKALICHI_CUDA=1 uv sync (CUDACXX, "
    "CUDAHOSTCXX exported) and keep them exported for every uv run, or use uv run --no-sync",
    "metal": "the Metal extension (built by default on Apple, ALKALICHI_METAL=0 leaves it out), "
    "the native extension and a Metal device",
}  # what a library method needs, for its ValueError
METAL_MIN_BOX_PIXELS = (
    288 * 288
)  # box pixels from which method=None picks "metal" on the Mac: the smallest box measured, 288^2, where Metal is the faster, a march slab 7.4 ms against 17.1 ms "native" (M3 Max, 19 classes, tolerance 1e-5; benchmarks/profiles/2026-12-03-metal-solve.md); not measured below it
TWO_BEAM_METAL_MIN_BOX_PIXELS = (
    80 * 80
)  # box pixels from which method=None picks "metal" for chi_maps on the Mac: the smallest box measured where Metal is the faster cold and in a march, 16.2 against 27.1 ms a march slab at 80^2, a tie at 64^2 (M3 Max, 19 classes, tolerance 1e-5; benchmarks/profiles/2026-12-05-chi-maps.md "Metal")
METAL_RETRY_STATUSES = (
    "AK_E_MEMORY",
    "AK_E_DEVICE",
)  # ak_status names (backend.h) of a Metal create or solve that found no device memory: the defaulted "metal" retries on "native"
FINE_STENCIL = (
    -2,
    -1,
    0,
    1,
    2,
    3,
)  # box points of the Lagrange interpolation of a fine pixel, from coarse pixel floor(u / f), those on the cell mask only: as native/cpu/slab_fine.h (docs/how-to/nonlocal-slab.md "Read chi out on a finer grid" for its error)
RESTRICTIONS = (
    "sampled",
    "averaged",
)  # chi_maps' restriction of the window's intensities to the coarse medium of an undersampled solve: its value at every f-th pixel, or _averaged
AVERAGE_SIDES = 2  # ends of the centred average of _averaged: it reaches f / AVERAGE_SIDES window pixels each way
AVERAGE_END_WEIGHT = 0.5  # weight of the two end pixels of an even f's average: each is shared with the next coarse pixel, so the weights of every window pixel sum to 1
EXTRAPOLATION_HISTORY = 2  # earlier deviations a one-beam SlabState keeps, so the start is quadratic, 3 x_n - 3 x_(n-1) + x_(n-2). Total operator calls, linear -> quadratic, with the intensity-sum scaling, M3 Max, -2.5 GHz, 150 C, tolerance 1e-5, split-step intensities: native 256^2, 3771 -> 3365 (1 mm slabs), 2691 -> 2427 (2 mm, 20 % structure), 1396 -> 1317 (2 mm, 0.2 W); Metal, 1619 -> 1451 (4 mm), 1147 -> 1121 (8 mm) (benchmarks/profiles/2026-12-22-start-order.md)
TWO_BEAM_HISTORY = 1  # the same with two beams, so the start is linear, 2 x_n - x_(n-1). Operator calls of slabs 3 on with two earlier deviations (quadratic) against one (linear), Metal, M3 Max, SOLVE_TOLERANCE: 187,030 against 96,948 on the fit's plane two-beam cell (401 slabs, 768^2); 129,124 against 76,500 on a radial pair march (200 slabs, 2048 nodes) (benchmarks/profiles/2026-12-12-plane-metal-profile.md "Warm start"); 3316 against 2670 on slabs 0-39 of NLSE's vortex march, native (benchmarks/profiles/2026-12-22-start-order.md)
SCALED_START_MISS = 1e-4  # relative miss of the plain polynomial on the intensity sums, on this slab and on the last, above which the start is scaled by them (_start_coefficients): on the 5 W, -2.5 GHz NLSE march at sigma_vc = sigma_SE 2.5e-5 at slabs 4-19, where scaling costs 5 calls a slab, 1.7e-4 at 50-99, where it saves 8 (benchmarks/profiles/2026-12-03-march-growth.md)
SUMS_HELD = 4  # intensity sums (_intensity_sum each) a SlabState keeps: its slab's and the 3 before it, for the quadratic's miss on the sums on this slab and on the last (_scalable); independent of EXTRAPOLATION_HISTORY, so the scaling rule and SCALED_START_MISS keep their 2026-12-03 calibration
START_SCALE_RANGE = 3.0  # a scaled start takes S / S_k in [1/3, 3]: the largest S_k / S of those marches, 1.45 four slabs back at 1 W, times 2; outside it (a jump to another beam, a subnormal sum) the start is unscaled


@dataclass(frozen=True)
class Transport:
    """Ballistic transport of the ground populations.

    Velocity-changing collisions keep the internal state; spin exchange, the other collision
    channel, resets it and sits in the table's generator S at R_SE. Without
    axial_redistribution a collision redraws v_perp and keeps v_z, so each Doppler class is
    transported on its own (the BGK closure of docs/explanation/nonlocal.md); with it, the
    collision redraws the whole velocity from the Maxwellian, and class j gains
    gamma_c sum_k w_k F_k (w the Doppler weights, normalised) instead of gamma_c F_j, which
    couples the classes: they are solved in one GMRES, whose Krylov basis holds every class
    (about 5x the peak memory of the per-class solve at 23 classes, see _solve).

    Attributes:
        speed: Most probable speed u, m/s; 0 means no transport (tier 1 per pixel).
        rate: Velocity-changing collision rate gamma_c > 0, s^-1.
        cell_radius: Inner cell radius R, m; math.inf for no wall (plane grids only).
        axial_redistribution: Whether a collision also redraws v_z; method "jax" only.
    """

    speed: float
    rate: float
    cell_radius: float
    axial_redistribution: bool = False

    def __post_init__(self) -> None:
        """Raise ValueError unless rate > 0 (G~(0) = 1/gamma_c), speed >= 0 and cell_radius > 0."""
        if not (self.rate > 0 and self.speed >= 0 and self.cell_radius > 0):
            raise ValueError(
                "need rate > 0, speed >= 0 and cell_radius > 0, got "
                f"{self.rate}, {self.speed}, {self.cell_radius}"
            )


def default_transport(
    table: PumpingTable | TwoBeamTable,
    cell_radius: float = CELL_RADIUS,
    *,
    velocity_changing_cross_section: float = VELOCITY_CHANGING_CROSS_SECTION,
) -> Transport:
    """Transport at the table's temperature, gamma_c = N_Rb sigma_vc v_rel, v_z kept.

    gamma_c is alkalichi.rates.spin_exchange_rate with sigma_vc at the table's
    temperature, whatever sigma_SE the table was built with;
    velocity_changing_cross_section=SPIN_EXCHANGE_CROSS_SECTION gives the default
    table's R_SE.

    Args:
        table: One-beam or two-beam pumping table, for u and the temperature.
        cell_radius: Inner cell radius, m.
        velocity_changing_cross_section: sigma_vc, m^2; by default
            VELOCITY_CHANGING_CROSS_SECTION, the BGK value that reproduces Rb self-diffusion,
            1.0e-18 (alkalichi.constants).

    Returns:
        The Transport.

    Raises:
        ValueError: Unless sigma_vc > 0 (Transport needs gamma_c > 0).
    """
    rate = spin_exchange_rate(
        table.temperature,
        ISOTOPES[table.isotope].mass,
        number_density(table.temperature),
        velocity_changing_cross_section,
    )
    return Transport(table.speed, float(rate), cell_radius)


@dataclass(frozen=True)
class NonlocalMedium:
    """Everything of a slab solve that does not depend on the intensity map.

    Attributes:
        grid: Plane or radial grid.
        table: Local pumping table.
        transport: Transport parameters.
        convolve: G * field over the grid's trailing axes (a jax Partial).
        mask: 1 inside the cell, 0 outside, on the box.
        outside: S at I = 0 per class, (n_velocity, n_g, n_g), applied off the window.
        weight: Area weight of each box node for inner products: 1 on a plane, r on a radial grid.
        chi_zero: Total chi at I = 0 (thermal populations), uniform over the grid; complex.
        slabs: Internal: the slab ids of the library methods ("native", "cuda", "metal"), {method: slab
            id}, each created on first use and destroyed with the medium, the fine masks of
            chi_map's fine readouts, {("runs", f_x, f_y): runs}, and the readout and trace
            tables of method "cuda" on the GPU, {("tables", "cuda", whether reduced): (readout, trace)}, the reduced slab (_reduced) and its library slabs and
            tables, {"window": WindowSlab or None, ("window", method): slab id, ("tables",
            "window"): tables}, the cell's pixel count, {"pixels": P}, the radius-axis slabs of a trapped medium's closure,
            {("trapped", method): slab id}, and the slabs and tables of the excitation
            transfer, {("transfer", method): slab id} and {("tables", "transfer"): tables}.
            Not carried by
            dataclasses.replace, copy, deepcopy or pickle: each copy creates its own.
        trapping: The photon side of a trapped medium (nonlocal_medium's trapping), or None:
            no trapping, every path as without the field.
    """

    grid: PlaneGrid | RadialGrid
    table: PumpingTable
    transport: Transport
    convolve: tree_util.Partial
    mask: Array
    outside: Array
    weight: Array
    chi_zero: complex
    slabs: dict = field(init=False, default_factory=dict, repr=False, compare=False)
    trapping: "PhotonSide | None" = None

    @property
    def wavelength(self) -> float:
        """Vacuum wavelength of the line the medium was built for, m."""
        return self.table.wavelength

    def __getstate__(self) -> dict:
        """State for copy, deepcopy and pickle, without the slab: the original's finalizer frees it."""
        return {**self.__dict__, "slabs": {}}


class SlabState(NamedTuple):
    """Solution of one slab, reusable as the next slab's initial guess.

    Attributes:
        deviation: delta = F - p_th: on the box, ``(n_velocity, n_g, *box_shape)``, from method
            "jax"; packed on the cell's pixels in row-major box order, ``(n_velocity, n_g, P)``
            (alkalichi.native.pack), from method "native" and, in float32 above a tolerance of
            2e-6, from method "metal"; the same on the GPU (alkalichi.cuda.DeviceArray) from
            method "cuda". Where "native" and "cuda" solve a plane slab on its window alone
            (chi_map), they hold its deviation on the window and window.MARGIN pixels around it,
            in S0's eigenbasis without the conserved sum, ``(n_velocity, n_g - 1, P)``.
            Every method takes every form (from the last one the start of a whole cell is 0 off
            the window); box_deviation gives delta on the box from any. A state serves one grid:
            the window's form has that window's pixels, so another window of the same cell
            refuses it (ValueError), as another box refuses the other forms.
            n_g counts the table's kept slow coordinates (populations; on a TwoBeamTable also
            ground Zeeman coherences): on a reflection-reduced table each is one representative;
            ``np.einsum("sg,vg...->vs...", table.orbit, delta)`` gives every one on the box
            (PumpingTable, TwoBeamTable).
        residual: Residual |b - A M y| / (tau |m (S - S0) p_th|) of the linear solve (relative
            to the deviation the drive builds in one dwell time tau), the largest over the
            velocity classes; "native" and "cuda" may form it from the last Krylov basis, the
            same to rounding.
        history: Deviations of the slabs before, newest first, at most EXTRAPOLATION_HISTORY
            (TWO_BEAM_HISTORY with two beams), each in any form; chi_map starts the next slab from their extrapolation
            (see _start_coefficients).
        intensity_sums: _intensity_sum of this slab and of the slabs before it, newest first, up
            to SUMS_HELD (more than the deviations held, whether or not the history is cut):
            the beams' power up to a constant of the grid (the sum of I over a plane window,
            W/m^2; of r I over the radial nodes, W/m). () in a state built without them, whose
            start is then unscaled (_start_coefficients).
        trapping: The closed trapping rates of a trapped medium's slab (TrappingClosure), the
            next slab's start; None without trapping. restart() keeps its rates and
            Jacobian and zeroes its drift: no extrapolation spans the change of spacing.
        transfer: The closed excitation-transfer mean fields of the slab (TransferClosure), the
            next slab's start; restart() keeps its fields and zeroes its drift; None on a table without the transfer.
    """

    deviation: Array | np.ndarray | cuda.DeviceArray
    residual: float
    history: tuple[Array | np.ndarray | cuda.DeviceArray, ...] = ()
    intensity_sums: tuple[float, ...] = ()
    trapping: "TrappingClosure | None" = None
    transfer: "TransferClosure | None" = None

    def restart(self) -> "SlabState":
        """This state as the first slab of a new evenly spaced sequence.

        Call it on the state of the first slab of the new spacing (in NLSE's march, z = 0 then
        the slab middles s/2, 3s/2, ..., the s/2 slab's state, before the 3s/2 slab takes it), so
        that no extrapolation spans the change. An empty history is a supported
        initial: chi_map starts the next slab from the deviation itself, then extrapolates
        again as the new sequence's deviations accrue; the scaled start returns once SUMS_HELD
        sums of the new sequence are held (_start_coefficients).

        Returns:
            The state with no history and only its own slab's intensity sum (the older sums
            belong to the old spacing); a trapped slab's closure keeps its rates and Jacobian
            and loses its drift (TrappingClosure); a transfer closure keeps its fields and loses its drift (TransferClosure).
        """
        closure = (
            None
            if self.trapping is None
            else self.trapping._replace(drift=np.zeros_like(self.trapping.drift))
        )
        transfer = (
            None
            if self.transfer is None
            else self.transfer._replace(drift=np.zeros_like(self.transfer.drift))
        )
        return self._replace(
            history=(),
            intensity_sums=self.intensity_sums[:1],
            trapping=closure,
            transfer=transfer,
        )


def nonlocal_medium(
    grid: PlaneGrid | RadialGrid,
    table: PumpingTable,
    transport: Transport,
    *,
    trapping: TrappedTable | None = None,
    photon_nodes: int = TRAPPING_PHOTON_NODES,
    excitation_loss: ExcitationLoss | None = None,
) -> NonlocalMedium:
    """Precompute the kernel multiplier, the cell mask and the dark-pixel generator.

    Args:
        grid: Plane grid (built with the same cell radius) or radial grid.
        table: Local pumping table.
        transport: Transport parameters.
        trapping: A TrappedTable whose table is table: chi_map then closes the trapping rates
            R_F(r) of each slab by the photon solve on photon_nodes annuli (_trapped_chi_map),
            on a finite cell: a radial grid, or a plane grid whose window holds the cell.
            None: no trapping.
            A table with the excitation transfer (table.transfer) closes its mean fields
            mu on each slab instead (_transfer_chi_map), on a radial or plane grid.
        photon_nodes: Photon-grid nodes of a trapped medium.
        excitation_loss: Collisional loss of the trapped excitation (rates.excitation_loss) in
            the photon solve of a trapped medium (_survival). None: no loss.

    Returns:
        The NonlocalMedium.

    Raises:
        ValueError: If a radial grid does not reach beyond a finite wall, or if a plane grid's box does not hold the window and the cell; with
            trapping, if table is not trapping.table, the cell is not finite, a plane window
            does not hold the cell, or a photon annulus of a plane grid holds no pixel; if
            excitation_loss is given without trapping.
        NotImplementedError: If table has the excitation transfer and trapping is given.
    """
    if table.transfer is not None and trapping is not None:
        raise NotImplementedError(
            "the excitation transfer is closed without trapping only: build the table from "
            "collision_rates(..., transfer=False) for trapping"
        )
    if trapping is None and excitation_loss is not None:
        raise ValueError(
            "excitation_loss acts in the photon solve of a trapped medium: give trapping"
        )
    if trapping is None:
        photon = None
    else:
        _check_trapped(grid, table, transport, trapping)
        photon = _photon_side(
            trapping, photon_nodes, grid, transport.cell_radius
        )._replace(loss=excitation_loss)
    convolve, mask, weight = _grid_parts(grid, transport)
    return NonlocalMedium(
        grid=grid,
        table=table,
        transport=transport,
        convolve=convolve,
        mask=mask,
        outside=jnp.asarray(table.generator[0]),
        weight=weight,
        chi_zero=_chi_zero(table),
        trapping=photon,
    )


def _grid_parts(
    grid: PlaneGrid | RadialGrid, transport: Transport
) -> tuple[tree_util.Partial, Array, Array]:
    """The convolution with G, the cell mask and the area weight of a grid.

    Raises:
        ValueError: If a radial grid does not reach beyond the wall, or a plane grid's box does
            not hold the window and the cell (the grids' ballistic_convolver).
    """
    radius = grid.radius()
    return (
        grid.ballistic_convolver(
            transport.speed, transport.rate, transport.cell_radius
        ),
        jnp.asarray(radius < transport.cell_radius, dtype=float),
        jnp.asarray(radius if isinstance(grid, RadialGrid) else np.ones_like(radius)),
    )


def _chi_zero(table: PumpingTable) -> complex:
    """Total chi at I = 0: the slab solve has zero right-hand side, so populations stay thermal."""
    thermal = np.asarray(table.thermal)
    return complex(np.sum((table.readout[0] @ thermal) / (table.trace[0] @ thermal)))


def _move_grid_last(values: Array, n_grid: int) -> Array:
    """(*grid, n_v, ...) -> (n_v, ..., *grid)."""
    return jnp.moveaxis(values, tuple(range(n_grid)), tuple(range(-n_grid, 0)))


def _apply_generator(generator: Array, populations: Array) -> Array:
    """Per-pixel S F: generator (n_v, g, h, *grid), populations (n_v, h, *grid) -> (n_v, g, *grid)."""
    return jnp.einsum("vgh...,vh...->vg...", generator, populations)


def _apply_outside(outside: Array, populations: Array) -> Array:
    """Uniform S0 F: outside (n_v, g, h), populations (n_v, h, *box) -> (n_v, g, *box)."""
    return jnp.einsum("vgh,vh...->vg...", outside, populations)


def _apply_pixels(
    window_matrices, outside_matrix, field, window_shape, offset
) -> Array:
    """Per-pixel matrices on the box: window_matrices on the window pixels, outside_matrix elsewhere."""
    window = crop(field, window_shape, offset)
    correction = _apply_generator(window_matrices, window) - _apply_outside(
        outside_matrix, window
    )
    return _apply_outside(outside_matrix, field) + embed(
        correction, field.shape[-len(offset) :], offset
    )


def _operator(
    deviation, convolve, mask, generator, outside, rate, window_shape, offset
) -> Array:
    """A delta = delta - m G * [(gamma_c + S) delta]."""
    pumped = rate * deviation + _apply_pixels(
        generator, outside, deviation, window_shape, offset
    )
    return deviation - mask * convolve(pumped)


def _preconditioned(
    field, preconditioner, preconditioner_outside, window_shape, offset, **operator
) -> Array:
    """A M y, with the per-pixel right preconditioner M = (1 - tau S)^-1."""
    return _operator(
        _apply_pixels(
            preconditioner, preconditioner_outside, field, window_shape, offset
        ),
        window_shape=window_shape,
        offset=offset,
        **operator,
    )


def _redistributed(
    deviation, convolve, mask, generator, outside, rate, mixing, window_shape, offset
) -> Array:
    """A delta = delta - m G * [gamma_c sum_k w_k delta_k + S delta], all classes at once.

    mixing holds the normalised Doppler weights w_k: a collision redraws v_z too
    (Transport.axial_redistribution).
    """
    mean = jnp.tensordot(mixing, deviation, axes=1)
    pumped = rate * mean[None] + _apply_pixels(
        generator, outside, deviation, window_shape, offset
    )
    return deviation - mask * convolve(pumped)


def _preconditioned_mixed(
    field, preconditioner, preconditioner_outside, window_shape, offset, **operator
) -> Array:
    """A M y of _redistributed, with M = (1 - tau S)^-1 per class and pixel."""
    return _redistributed(
        _apply_pixels(
            preconditioner, preconditioner_outside, field, window_shape, offset
        ),
        window_shape=window_shape,
        offset=offset,
        **operator,
    )


def _dwell_time(intensity, convolve, weight) -> Array:
    """Dwell time tau = <I, G * I> / <I, I>, s: G~ at the beam scales; 0 for I = 0.

    It is G~ averaged over |I~(k)|^2 (Parseval): 1/gamma_c for a wide beam, ~ w / u for a narrow.
    """
    norm = jnp.sum(weight * intensity * intensity)
    spread = jnp.sum(weight * intensity * convolve(intensity))
    return jnp.where(norm > 0, spread / jnp.where(norm > 0, norm, 1.0), 0.0)


def _drive_norms(drive, mask, window_shape, offset) -> Array:
    """|m (S - S0) p_th| on the window per class: drive (n_v, g, *grid) of _slab_data."""
    masked = crop(mask, window_shape, offset) * drive
    return jnp.sqrt(jnp.sum(masked * masked, axis=tuple(range(1, masked.ndim))))


def _node_drive(generator, thermal, dark=None) -> Array:
    """D_k = (S_k - S0) p_th per node, (*nodes, n_v, g), S0 = dark, else the first node (I = 0).

    Formed per node and then interpolated, its rounding is relative to D, not to S0 p_th,
    which cancels in ((1 - t) S_i + t S_(i+1) - S0) p_th where S ~ S0 (a weak beam); as the
    libraries' drive_table (native/cpu/slab_tables.h).
    """
    if dark is None:
        dark = generator[(0,) * (generator.ndim - 3)]
    return jnp.einsum("...gh,h->...g", generator - dark, thermal)


def _pixel_inverse(generator, tau) -> Array:
    """(1 - tau S)^-1 per class and pixel; generator (n_v, g, h, *grid) -> same layout."""
    n_grid = generator.ndim - PIXEL_MATRIX_AXES
    matrices = jnp.moveaxis(generator, (1, 2), (-2, -1))
    inverse = jnp.linalg.inv(jnp.eye(generator.shape[1]) - tau * matrices)
    return jnp.moveaxis(inverse, (-2, -1), (1, 2)) if n_grid else inverse


@functools.partial(jax.jit, static_argnames=("window_shape", "box_shape", "offset"))
def _slab_data(
    intensity,
    nodes,
    generator,
    readout,
    trace,
    thermal,
    convolve,
    mask,
    weight,
    window_shape,
    box_shape,
    offset,
):
    """Per-pixel generator, readout and trace on the window; right-hand side; dwell time; drive.

    The drive, (n_velocity, n_g, *grid) on the window, is returned last. The drive S p_th + s equals (S - S0) p_th because the dark cell is stationary
    (S0 p_th + s = 0); it interpolates the node drives (S_k - S0) p_th (_node_drive), exactly
    zero in the dark and rounded relative to itself.
    """
    n_grid = len(offset)
    index, weight_node = interpolation_weights(nodes, intensity)
    pixel_generator = _move_grid_last(
        interpolate_rows(generator, index, weight_node), n_grid
    )
    pixel_readout = _move_grid_last(
        interpolate_rows(readout, index, weight_node), n_grid
    )
    pixel_trace = _move_grid_last(interpolate_rows(trace, index, weight_node), n_grid)
    drive = _move_grid_last(
        interpolate_rows(_node_drive(generator, thermal), index, weight_node), n_grid
    )
    window_mask = crop(mask, window_shape, offset)
    rhs = mask * convolve(embed(window_mask * drive, box_shape, offset))
    tau = _dwell_time(
        embed(window_mask * intensity, box_shape, offset), convolve, weight
    )
    return pixel_generator, pixel_readout, pixel_trace, rhs, tau, drive


def _drop_far_start(system, rhs, start, reference) -> Array:
    """The warm start y0, or 0 where its residual |b - A M y0| exceeds the reference.

    GMRES stagnates from a start that far off (an absorbed slab started from the brighter
    slab before it) and converges from 0, as the native libraries' solve_class. A zero start
    (cold) skips the operator call.
    """
    far = jax.lax.cond(
        jnp.any(start != 0),
        lambda: jnp.linalg.norm(rhs - system(start)) > reference,
        lambda: jnp.asarray(False),
    )
    return jnp.where(far, 0.0, start)


def _solve_class(
    rhs,
    initial,
    generator,
    outside,
    drive,
    *,
    tolerance,
    tau,
    convolve,
    mask,
    rate,
    window_shape,
    offset,
    restart,
    maxiter,
    mixing=None,
):
    """Right-preconditioned GMRES for the delta of the classes in the leading axis.

    With mixing (normalised Doppler weights) the operator is _redistributed and the leading
    axis must hold every class; drive then holds every class's norm.

    GMRES solves A M y = b with M = (1 - tau S)^-1 per pixel, so its residual is the true one;
    delta = M y, and the warm start is y0 = (1 - tau S) delta0. It stops at |b - A M y| <=
    tolerance tau |m (S - S0) p_th| (drive, the class's norm of _drive_norms), the deviation
    the drive builds in one dwell time (the native libraries' reference, which never form |b|). The system is solved for rhs / |rhs|:
    jax GMRES drops Krylov vectors below an absolute threshold, which would leave a class with
    a rounding-level drive unsolved. A zero drive gives delta = 0 and residual 0. A warm
    start whose residual exceeds the reference is dropped (_drop_far_start).
    """
    norm = jnp.linalg.norm(rhs)
    reference = tau * jnp.linalg.norm(drive)
    dark = reference == 0
    scale = jnp.where(norm == 0, 1.0, norm)
    common = {
        "convolve": convolve,
        "mask": mask,
        "generator": generator,
        "outside": outside,
        "rate": rate,
        "window_shape": window_shape,
        "offset": offset,
    }
    if mixing is None:
        operator, preconditioned_operator = _operator, _preconditioned
    else:
        operator, preconditioned_operator = _redistributed, _preconditioned_mixed
        common["mixing"] = mixing
    preconditioner = _pixel_inverse(generator, tau)
    preconditioner_outside = _pixel_inverse(outside, tau)
    system = tree_util.Partial(
        preconditioned_operator,
        preconditioner=preconditioner,
        preconditioner_outside=preconditioner_outside,
        **common,
    )
    warm = initial - tau * _apply_pixels(
        generator, outside, initial, window_shape, offset
    )
    start = _drop_far_start(system, rhs, warm, reference)
    preconditioned, _ = gmres(
        system,
        rhs / scale,
        x0=start / scale,
        tol=0.0,
        atol=tolerance * reference / scale,
        restart=restart,
        maxiter=maxiter,
        solve_method="incremental",
    )
    solution = scale * _apply_pixels(
        preconditioner, preconditioner_outside, preconditioned, window_shape, offset
    )
    error = jnp.linalg.norm(operator(solution, **common) - rhs)
    return jnp.where(dark, 0.0, solution), jnp.where(
        dark, 0.0, error / jnp.where(dark, 1.0, reference)
    )


@functools.partial(
    jax.jit, static_argnames=("window_shape", "offset", "restart", "maxiter")
)
def _solve(
    rhs,
    initial,
    tolerance,
    tau,
    drive,
    convolve,
    mask,
    generator,
    outside,
    rate,
    window_shape,
    offset,
    restart,
    maxiter,
):
    """Solve delta one velocity class at a time; return it and the largest class residual.

    drive is |m (S - S0) p_th| per class (_drive_norms), the reference of the stopping test.

    The operator does not couple the classes, so each gets its own GMRES: the Krylov basis
    holds one class instead of all (5x less peak memory at 23 classes and no slower,
    benchmarks/README.md) and every class meets the tolerance on its own.
    """
    solve = functools.partial(
        _solve_class,
        tolerance=tolerance,
        tau=tau,
        convolve=convolve,
        mask=mask,
        rate=rate,
        window_shape=window_shape,
        offset=offset,
        restart=restart,
        maxiter=maxiter,
    )
    solution, residual = jax.lax.map(
        lambda fields: solve(*fields),
        (
            rhs[:, None],
            initial[:, None],
            generator[:, None],
            outside[:, None],
            drive[:, None],
        ),
    )
    return solution[:, 0], jnp.max(residual)


@functools.partial(
    jax.jit, static_argnames=("window_shape", "offset", "restart", "maxiter")
)
def _solve_mixed(
    rhs,
    initial,
    tolerance,
    tau,
    drive,
    convolve,
    mask,
    generator,
    outside,
    rate,
    mixing,
    window_shape,
    offset,
    restart,
    maxiter,
):
    """Solve delta of all classes in one GMRES: a collision redraws v_z, which couples them.

    Same arguments as _solve, plus mixing, the normalised Doppler weights; the residual is
    that of the whole system, relative to tau |m (S - S0) p_th| over every class.
    """
    return _solve_class(
        rhs,
        initial,
        generator,
        outside,
        drive,
        tolerance=tolerance,
        tau=tau,
        convolve=convolve,
        mask=mask,
        rate=rate,
        window_shape=window_shape,
        offset=offset,
        restart=restart,
        maxiter=maxiter,
        mixing=mixing,
    )


@jax.jit
def _chi(deviation_window, thermal, readout, trace) -> Array:
    """Susceptibility sum_j (readout_j . F_j) / (trace_j . F_j), F = p_th + delta; arrays (n_v, g, *grid)."""
    populations = (
        deviation_window + thermal[None, :, *([None] * (deviation_window.ndim - 2))]
    )
    return jnp.sum(
        jnp.sum(readout * populations, axis=1) / jnp.sum(trace * populations, axis=1),
        axis=0,
    )


def _check_method(method: str) -> None:
    """Raise ValueError unless method is in METHODS and, for a library method, is available."""
    match method:
        case _ if method not in METHODS:
            raise ValueError(f"unknown method {method!r}; known: {METHODS}")
        case "native" | "cuda" | "metal" if not SLAB_LIBRARIES[method].available():
            raise ValueError(
                f"method {method!r} needs {LIBRARY_NEEDS[method]}; use 'jax'"
            )


def _default_method(
    medium: "NonlocalMedium | TwoBeamMedium", intensity, tolerance: float
) -> str:
    """The default solver of a concrete intensity with v_z kept, else "jax".

    On a plane grid "metal" from METAL_MIN_BOX_PIXELS box pixels for one beam
    (TWO_BEAM_METAL_MIN_BOX_PIXELS for two) at a tolerance above metal.DEVICE_MARGIN (where its
    state is float32 and classes are accepted on the GPU, the regime its timings were measured
    in) when the Metal library is available; else "native" with the extension, on either grid.
    """
    concrete = (
        not isinstance(intensity, Tracer) and not medium.transport.axial_redistribution
    )
    plane = concrete and isinstance(medium.grid, PlaneGrid)
    fits = concrete and isinstance(medium.grid, (PlaneGrid, RadialGrid))
    smallest = (
        METAL_MIN_BOX_PIXELS
        if isinstance(medium, NonlocalMedium)
        else TWO_BEAM_METAL_MIN_BOX_PIXELS
    )
    gpu = (
        plane
        and math.prod(medium.grid.box_shape) >= smallest
        and tolerance > metal.DEVICE_MARGIN
        and metal.available()
    )
    match (gpu, fits and native.available()):
        case (True, _):
            return "metal"
        case (False, True):
            return "native"
        case _:
            return "jax"


def _converged(state: SlabState, tolerance: float) -> SlabState:
    """state, or RuntimeError if its residual exceeds RESIDUAL_SLACK x tolerance."""
    if not state.residual <= RESIDUAL_SLACK * tolerance:
        raise RuntimeError(
            f"tier-2 slab solve did not converge: relative residual {state.residual:.3e}"
        )
    else:
        return state


def _reduced(medium: "NonlocalMedium | TwoBeamMedium") -> WindowSlab | None:
    """The medium's slab on its window alone (alkalichi.window), None where only the whole cell is solved.

    Kept in medium.slabs by "window" from the first call, without its wall until _window needs it. A trapped
    medium's S varies off the window with the trapping rates, and the excitation transfer
    couples the classes: both need the whole cell.
    """
    if "window" not in medium.slabs:
        table, grid = medium.table, medium.grid
        trapped = getattr(medium, "trapping", None) is not None
        coupled = getattr(table, "transfer", None) is not None
        medium.slabs["window"] = (
            window_slab(
                grid,
                medium.transport,
                np.asarray(medium.convolve.keywords["multiplier"]),
                table.generator,
                table.thermal,
            )
            if isinstance(grid, PlaneGrid) and not trapped and not coupled
            else None
        )
    return medium.slabs["window"]


def _repays_window(
    medium: "NonlocalMedium | TwoBeamMedium", method: str, tolerance: float
) -> bool:
    """Whether library method gains by solving slabs of this size to tolerance on their window alone.

    By size and tolerance, not by a timing: a slab is always solved the same way.
    """
    if method not in WINDOW_SIZES or tolerance < WINDOW_TOLERANCE:
        return False
    shape = _packed_shape(medium)
    two_beams = isinstance(medium, TwoBeamMedium)
    sizes = TWO_BEAM_WINDOW_SIZES if two_beams else WINDOW_SIZES
    unknowns, pixels, loosest = sizes[method]
    return math.prod(shape) >= unknowns and shape[-1] >= pixels and tolerance <= loosest


def _window(
    medium: "NonlocalMedium | TwoBeamMedium",
    method: str,
    tolerance: float,
    n_threads: int = native.N_THREADS,
) -> WindowSlab | None:
    """The reduced slab that library method solves to tolerance, None if it solves the whole cell.

    The whole cell where the window does not repay its setup (_repays_window), and where the
    reduction's own error (WindowSlab.error) is above WINDOW_SHARE of the tolerance: near the wall,
    or at a tight tolerance. n_threads: host threads of the setup, on the first call.
    """
    reduced = _reduced(medium) if _repays_window(medium, method, tolerance) else None
    if reduced is None:
        return None
    bound = WINDOW_SHARE * tolerance
    medium.slabs["window"] = reduced = reduced.with_wall(bound, n_threads)
    return reduced if reduced.wall is not None and reduced.error <= bound else None


def _solve_tolerance(
    reduced: WindowSlab | None, tolerance: float, share: float
) -> float:
    """The residual to solve to: share of the tolerance for a reduced slab (_window), which has an error of its own."""
    return tolerance if reduced is None else share * tolerance


def _packed_shape(
    medium: "NonlocalMedium | TwoBeamMedium",
) -> tuple[int, int, int]:
    """(n_velocity, n_g, P) of a deviation packed on the cell's P pixels; P is counted once."""
    if "pixels" not in medium.slabs:
        medium.slabs["pixels"] = int(np.count_nonzero(np.asarray(medium.mask)))
    n_velocity, n_ground = medium.outside.shape[:2]
    return (n_velocity, n_ground, medium.slabs["pixels"])


def _window_shape(medium: "NonlocalMedium | TwoBeamMedium") -> tuple[int, ...]:
    """(n_velocity, n_g - 1, P) of a window state's deviation, () without a reduced slab.

    Its pixels are this grid's: a window state of another window in the same cell fits no medium but its own.
    """
    reduced = _reduced(medium)
    return () if reduced is None else reduced.shape(medium.outside.shape[0])


def _state_layout(medium: "NonlocalMedium | TwoBeamMedium", deviation) -> str:
    """The form of a state's deviation: "box", "packed" or "window" (SlabState).

    Raises:
        ValueError: If it fits none.
    """
    box = _box_state_shape(medium)
    match tuple(deviation.shape):
        case shape if shape == box:
            return "box"
        case shape if shape == _packed_shape(medium):
            return "packed"
        case shape if shape[1] == box[1] - 1 and shape == _window_shape(medium):
            return "window"
        case shape:
            raise ValueError(
                f"initial state shape {shape} fits neither the medium's box {box} nor its packed pixels"
            )


def _on_host(array) -> np.ndarray:
    """Array on the host: a device array that is no jax.Array by cuda.host_copy, else np.asarray.

    A jax.Array is read by np.asarray even on a CUDA jaxlib, where it has the interface too:
    JAX's own copy waits for its work.

    shortcut: one device-to-host copy of the array per call (per slab: the intensity sum, and a radial grid's rows), replace both by device work (a reduction with one scalar read back, the padding on the device) when the CUDA library has them.

    Args:
        array: A host or device array.

    Returns:
        The array as a host array.
    """
    return (
        cuda.host_copy(array)
        if cuda.on_device(array) and not isinstance(array, Array)
        else np.asarray(array)
    )


def _on_rows(medium: "NonlocalMedium | TwoBeamMedium", field, fill=0.0):
    """A field (..., n) of a radial medium on its slab's box (..., Bx, By); a plane medium's as is.

    The nodes fill rows of RADIAL_ROW in order, the last row padded with fill (broadcast on
    (..., 1): a dark pixel's entries), so that the
    cell's nodes (r < R, the first ones) are the box's first pixels in row-major order: the
    slab's packed pixels are the nodes of a packed radial deviation, in the same order. On a
    radial grid a device field is copied to the host for the padding (_on_host).
    """
    if isinstance(medium.grid, PlaneGrid):
        return field
    else:
        n = field.shape[-1]
        rows = -(-n // RADIAL_ROW)
        padded = np.empty((*field.shape[:-1], rows * RADIAL_ROW))
        padded[..., :n] = _on_host(field)
        padded[..., n:] = fill
        return padded.reshape(*field.shape[:-1], rows, RADIAL_ROW)


def _off_rows(medium: "NonlocalMedium | TwoBeamMedium", field):
    """Inverse of _on_rows on the window: (..., Bx, By) -> (..., n) for a radial medium."""
    if isinstance(medium.grid, PlaneGrid):
        return field
    else:
        flat = field.reshape(*field.shape[:-2], -1)
        return flat[..., : medium.grid.r.size]


def _slab_schedule(
    medium: "NonlocalMedium | TwoBeamMedium", method: str, n_threads: int
) -> dict:
    """slab_solve's thread and lane keywords: the call's n_threads (capped at RADIAL_THREADS on a radial grid), and RADIAL_LANES for "native" there."""
    match medium.grid:
        case PlaneGrid():
            return {"n_threads": n_threads}
        case _:
            threads = {"n_threads": min(n_threads, RADIAL_THREADS)}
            return (
                (threads | {"lanes": RADIAL_LANES}) if method == "native" else threads
            )


def _slab_geometry(medium: "NonlocalMedium | TwoBeamMedium") -> dict:
    """slab_create's geometry keywords: on a radial grid also its convolution and weight.

    A radial grid is laid out on rows (_on_rows), its window the whole box, box pixel b being
    node b; its convolution is the medium's own HODLR matrix (at CONVOLUTION_RTOL) over the nodes.
    """
    match medium.grid:
        case PlaneGrid():
            return {
                "mask": medium.mask,
                "multiplier": medium.convolve.keywords["multiplier"],
                "window_shape": tuple(medium.grid.window_shape()),
                "offset": tuple(medium.grid.offset),
            }
        case _:
            mask = _on_rows(medium, np.asarray(medium.mask))
            return {
                "mask": mask,
                "multiplier": None,
                "window_shape": mask.shape,
                "offset": (0, 0),
                "convolution": medium.convolve.keywords["matrix"],
                "weight": _on_rows(medium, np.asarray(medium.weight)),
                "block": _block_pixels(medium),
            }


def _block_pixels(medium: "NonlocalMedium | TwoBeamMedium") -> int:
    """The coarse block of a radial medium's slab: its cell nodes with r < RADIAL_BLOCK_RADIUS.

    They are the slab's first pixels (_on_rows); the block stops at the convolution's first
    diagonal block, where its G is stored dense (ak_slab_medium block).
    """
    cell = np.asarray(medium.mask, dtype=bool)
    inside = np.asarray(medium.weight)[cell]  # the weight is r on a radial grid
    leaf = medium.convolve.keywords["matrix"].diagonal.shape[-1]
    return min(int(np.count_nonzero(inside < RADIAL_BLOCK_RADIUS)), leaf)


def _keep_slab(
    medium: "NonlocalMedium | TwoBeamMedium",
    key: str | tuple,
    method: str,
    generator: np.ndarray,
    nodes: np.ndarray,
    reduced: WindowSlab | None = None,
    **extra,
) -> int:
    """Create library method's slab with generator, nodes and extra, keep it in medium.slabs[key], destroy it with the medium.

    The slab is the whole cell's, or the medium's reduced one.
    """
    library = SLAB_LIBRARIES[method]
    if reduced is None:
        slab: dict = {
            "rate": medium.transport.rate,
            "generator": generator,
            "outside": np.asarray(medium.outside),
            **_slab_geometry(medium),
        }
    else:
        slab = reduced.slab(generator)
    slab_id = library.slab_create(nodes=nodes, **slab, **extra)
    medium.slabs[key] = slab_id
    weakref.finalize(medium, library.slab_destroy, slab_id)
    return slab_id


def _slab(
    medium: "NonlocalMedium | TwoBeamMedium",
    method: str = "native",
    reduced: WindowSlab | None = None,
) -> int:
    """The slab of library method of a medium: created on first use, destroyed with the medium.

    A two-beam medium's slab has two intensity axes (I_f, I_d). A radial medium's is laid out
    on rows (_slab_geometry). With reduced (_window) it is the slab of the window alone, kept in
    medium.slabs by ("window", method), whose tables are _slab_tables'.
    """
    key = method if reduced is None else ("window", method)
    if key not in medium.slabs:
        table = medium.table
        two_beams = isinstance(table, TwoBeamTable)
        _keep_slab(
            medium,
            key,
            method,
            table.generator,
            table.fluid_intensities if two_beams else table.intensities,
            reduced,
            **({"defect_nodes": table.defect_intensities} if two_beams else {}),
        )
    return medium.slabs[key]


def _slab_tables(
    medium: "NonlocalMedium | TwoBeamMedium", reduced: WindowSlab | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The thermal, readout and trace tables of a medium's slab (_slab), in the basis of reduced.

    The readout of a two-beam medium stacks both lines, [2, ...] in TWO_BEAM_LINES order. Kept
    in medium.slabs by ("tables", "cell") or ("tables", "window") from the first call: the
    stack copies the whole table (212 MB, 5.2 ms a slab on the fit's 145 x 241 nodes, M3 Max,
    10 % of a fit solve).
    """
    key = ("tables", "cell" if reduced is None else "window")
    if key not in medium.slabs:
        table = medium.table
        rows = np.asarray if reduced is None else reduced.rows
        medium.slabs[key] = (
            table.thermal if reduced is None else reduced.thermal,
            np.stack([rows(table.readout[line]) for line in TWO_BEAM_LINES])
            if isinstance(table, TwoBeamTable)
            else rows(table.readout),
            rows(table.trace),
        )
    return medium.slabs[key]


def _extrapolation_coefficients(count: int) -> tuple[float, ...]:
    """c_k = (-1)^k C(count, k + 1): sum_k c_k s_(n-k) is the polynomial through count points at n + 1.

    Args:
        count: Deviations combined, the newest first: 1 (constant), 2 (linear), 3 (quadratic).

    Returns:
        The coefficients of the newest, second newest, ... deviation.
    """
    return tuple(float((-1) ** k * math.comb(count, k + 1)) for k in range(count))


def _plain_miss(coefficients: tuple[float, ...], sums: tuple[float, ...]) -> float:
    """|S - sum_k c_k S_k| / S: the plain polynomial's relative miss on a slab's intensity sum.

    Args:
        coefficients: Plain c_k (_extrapolation_coefficients).
        sums: S of the slab, then S_k of the slabs before it, newest first, at least one more
            than the coefficients; positive.

    Returns:
        The miss relative to S.
    """
    guess = sum(c * x for c, x in zip(coefficients, sums[1:], strict=False))
    return abs(sums[0] - guess) / sums[0]


def _window_radius(grid: PlaneGrid | RadialGrid) -> np.ndarray:
    """Radius of the grid's window pixels, m, on the window's shape."""
    return np.asarray(crop(grid.radius(), grid.window_shape(), tuple(grid.offset)))


def _intensity_sum(grid: PlaneGrid | RadialGrid, *intensities) -> float:
    """The power of a slab's beams up to a constant of the grid, for _start_coefficients.

    Args:
        grid: The medium's grid.
        *intensities: I of each beam on the grid's window, W/m^2.

    Returns:
        On a plane the sum of I over the window, W/m^2 (the power over the pixel area); on a
        radial grid the sum of r I over the nodes, W/m (the power over 2 pi times the node
        spacing, to the quadrature's error), so that a change of the beam's shape at fixed
        power leaves it unchanged. NumPy's pairwise sum on the host in both cases: a device
        intensity is copied to the host for it (cuda.host_copy), so its sum is the host
        intensity's to the bit.
    """
    if isinstance(grid, RadialGrid):
        return float(sum(np.sum(grid.r * _on_host(x)) for x in intensities))
    else:  # a plane: every pixel has the same area
        return float(sum(np.sum(_on_host(x)) for x in intensities))


def _scalable(count: int, sums: tuple[float, ...]) -> bool:
    """Whether the start of count deviations is scaled by the intensity sums (_start_coefficients).

    Args:
        count: Deviations combined.
        sums: S of the slab to start, then the held S_k, newest first, at most SUMS_HELD of them.

    Returns:
        True with more than one deviation, SUMS_HELD sums held, S finite and positive, each S_k
        within START_SCALE_RANGE of S (which also rejects a non-finite, negative, zero or
        subnormal S_k, and bounds each coefficient by START_SCALE_RANGE times the plain one),
        and the plain quadratic's miss on the sums above SCALED_START_MISS both on this slab
        and on the last.
    """
    intensity_sum = sums[0]
    quadratic = _extrapolation_coefficients(SUMS_HELD - 1)
    return (
        count > 1
        and len(sums) == SUMS_HELD + 1
        and math.isfinite(intensity_sum)
        and intensity_sum > 0
        and all(
            x <= START_SCALE_RANGE * intensity_sum <= START_SCALE_RANGE**2 * x
            for x in sums[1:]
        )
        and min(_plain_miss(quadratic, sums), _plain_miss(quadratic, sums[1:]))
        > SCALED_START_MISS
    )


def _start_coefficients(
    count: int, intensity_sums: tuple[float, ...], intensity_sum: float
) -> tuple[float, ...]:
    """Unscaled c_k, or c_k S / S_k (the same combination of deviations[k] / S_k, times S).

    In the weak-pumping limit the deviation is linear in the intensity: on a beam of fixed shape
    deviations[k] / S_k is one map, so the scaled start is exact for any power drift, where the
    unscaled start of count deviations misses by ((1 - q) / q)^count of a deviation proportional
    to q^n, q the power ratio of consecutive slabs. On a saturated beam the deviation no
    longer follows the power and the scaled start misses by that much on the other side. It is
    taken only where the plain quadratic missed
    the sums themselves by more than SCALED_START_MISS on this slab and on the last one: a
    sustained decay, not a saturated beam losing little power (the 5 W march's slabs 4-19), nor
    one uneven gap (NLSE's first slab middle, s / 2 after z = 0). One held deviation is never
    scaled: the start is then that deviation itself, with no pass over it, and a march holds
    one only on its first slab, where too few sums are held for the rule anyway. The sums are
    _intensity_sum's, weighted by r on a radial grid: the unweighted sum of the nodes follows
    the beam's shape near the axis, which fired the scaling on 179 of the 200 slabs of the
    fit's radial pair march (76,500 operator calls against 48,567 with the weighted sum,
    Metal, 2048 nodes, 2026-12-12).

    Args:
        count: Deviations combined, the newest first (_extrapolation_coefficients).
        intensity_sums: S_k of the slab of the newest deviation and of the slabs before it,
            newest first (SlabState.intensity_sums).
        intensity_sum: S of the slab to start.

    Returns:
        The coefficients of the newest, second newest, ... deviation: scaled where _scalable,
        else plain.
    """
    plain = _extrapolation_coefficients(count)
    sums = (intensity_sum, *intensity_sums[:SUMS_HELD])
    if _scalable(count, sums):
        return tuple(
            c * intensity_sum / x for c, x in zip(plain, sums[1:], strict=False)
        )
    else:  # one deviation, too few sums, a dark, non-finite or far slab, or no sustained decay
        return plain


def _extrapolate(
    deviations: tuple[Array, ...], coefficients: tuple[float, ...]
) -> Array:
    """Next slab's guess on the box for _solve: sum_k c_k deviations[k], newest first.

    The library methods form theirs with their library's combine (_library_start).

    Args:
        deviations: Deviations of the latest slabs on the box, newest first, JAX arrays of one
            shape.
        coefficients: c_k, one per deviation (_start_coefficients).

    Returns:
        The guess: the single deviation itself, or a new array.
    """
    newest, *older = deviations
    if older:
        first, *rest = coefficients
        guess = first * newest
        for coefficient, deviation in zip(rest, older, strict=True):
            guess += coefficient * deviation
        return guess
    else:
        return newest


def _history_held(medium: "NonlocalMedium | TwoBeamMedium") -> int:
    """Earlier deviations a state of the medium keeps, which sets the order of the next start.

    Args:
        medium: One-beam or two-beam medium.

    Returns:
        TWO_BEAM_HISTORY with two beams, else EXTRAPOLATION_HISTORY.
    """
    return (
        TWO_BEAM_HISTORY if isinstance(medium, TwoBeamMedium) else EXTRAPOLATION_HISTORY
    )


def _deviations(
    initial: SlabState, held: int
) -> tuple[Array | np.ndarray | cuda.DeviceArray, ...]:
    """The deviations a state extrapolates from.

    Args:
        initial: A slab's state; a history longer than held is cut.
        held: _history_held of the medium.

    Returns:
        Its deviation and the first held of its history, newest first.
    """
    return (initial.deviation, *initial.history[:held])


def _next_state(
    initial: SlabState | None,
    deviation: Array | np.ndarray | cuda.DeviceArray,
    residual: float,
    intensity_sum: float,
    held: int,
) -> SlabState:
    """The state of a solved slab.

    Args:
        initial: The state the slab was started from, or None.
        deviation: The slab's solution, box or packed.
        residual: Its relative residual.
        intensity_sum: The slab's _intensity_sum.
        held: _history_held of the medium.

    Returns:
        The SlabState, whose history is the initial state's deviations, newest first, up to
        held (references to them, no copy), with the intensity sums of this
        slab and of the slabs before it, newest first, up to SUMS_HELD.
    """
    if initial is None:
        return SlabState(deviation, residual, (), (intensity_sum,))
    else:
        history = _deviations(initial, held)[:held]
        sums = initial.intensity_sums[: SUMS_HELD - 1]
        return SlabState(deviation, residual, history, (intensity_sum, *sums))


def _on_box(
    medium: "NonlocalMedium | TwoBeamMedium", deviation, layout: str
) -> np.ndarray:
    """A state's deviation of the form layout (_state_layout) on the medium's box, on the host.

    A window state is 0 off its domain there: a start for the whole cell, not its solution.
    """
    match layout:
        case "packed":
            return native.unpack(np.asarray(medium.mask), np.asarray(deviation))
        case "window":
            reduced = _reduced(medium)
            assert reduced is not None  # the layout is the reduced slab's
            return reduced.extend(np.asarray(deviation))
        case _:
            return np.asarray(deviation)


def _packed(
    medium: "NonlocalMedium | TwoBeamMedium",
    deviation: Array | np.ndarray | cuda.DeviceArray,
    reduced: WindowSlab | None = None,
) -> np.ndarray:
    """A state's deviation on the host for ak_slab_solve on the medium's slab, whole or reduced.

    Args:
        medium: The medium the state is used on.
        deviation: A deviation of the state, in any form (_state_layout).
        reduced: The reduced slab solved (_window), None for the whole cell.

    Returns:
        It packed on the cell's pixels, or on the reduced slab's: the array itself if
        a NumPy array of that form, else a new array: a host copy of a DeviceArray or JAX array
        (whose host view is read-only), converted through the box from another form. Only the
        array itself may be the caller's.

    Raises:
        ValueError: If it fits no form (_state_layout).
    """
    layout = _state_layout(medium, deviation)
    if layout == ("packed" if reduced is None else "window"):
        return (
            np.asarray(deviation)
            if isinstance(deviation, np.ndarray | cuda.DeviceArray)
            else np.array(deviation)
        )
    box = _on_box(medium, deviation, layout)
    return (
        native.pack(np.asarray(medium.mask), box)
        if reduced is None
        else reduced.restrict(box)
    )


def _library_start(library, deviations: tuple, coefficients: tuple[float, ...]):
    """A library method's start from packed deviations, newest first (native or cuda arrays).

    Args:
        library: alkalichi.native, alkalichi.metal or alkalichi.cuda, whose combine takes the
            deviations.
        deviations: Packed deviations of the latest slabs, newest first, of the library's kind.
        coefficients: c_k, one per deviation (_start_coefficients).

    Returns:
        The single deviation itself; else sum_k c_k deviations[k] by library.combine: a new
        array formed in one pass, or a metal.Start that metal.slab_solve sums class by class.
    """
    if len(deviations) == 1:
        return deviations[0]
    else:
        return library.combine(coefficients, deviations)


def _native_initial(
    medium: "NonlocalMedium | TwoBeamMedium",
    initial: SlabState | None,
    intensity_sum: float,
    library=native,
    reduced: WindowSlab | None = None,
) -> np.ndarray | metal.Start | None:
    """The initial deviation packed on the host, extrapolated there from the state's deviations.

    Args:
        medium: The plane medium the state is used on.
        initial: The previous slab's state, or None.
        intensity_sum: The slab's _intensity_sum (_start_coefficients).
        library: alkalichi.native, or alkalichi.metal (_library_start).
        reduced: The reduced slab solved (_window), None for the whole cell.

    Returns:
        None without a state; the state's deviation packed (itself if it is a host packed
        array) without a history; else sum_k c_k deviations[k]: a new array formed in one pass
        on the CPU library's threads, or a metal.Start (library.combine).
    """
    if initial is None:
        return None
    else:
        deviations = _deviations(initial, _history_held(medium))
        return _library_start(
            library,
            tuple(_packed(medium, d, reduced) for d in deviations),
            _start_coefficients(len(deviations), initial.intensity_sums, intensity_sum),
        )


def _on_device(
    medium: "NonlocalMedium | TwoBeamMedium",
    deviation: Array | np.ndarray | cuda.DeviceArray,
    reduced: WindowSlab | None = None,
) -> cuda.DeviceArray:
    """A state's deviation packed on the GPU.

    Args:
        medium: The plane medium the state is used on.
        deviation: A deviation of the state, in any form (_state_layout).
        reduced: The reduced slab solved (_window), None for the whole cell.

    Returns:
        It in the form of the slab: the array itself if a DeviceArray of that form, else
        converted on the host (`_packed`) and uploaded.

    Raises:
        ValueError: If it fits no form (_state_layout), as with the other methods.
    """
    held = "packed" if reduced is None else "window"
    layout = _state_layout(medium, deviation)
    if layout == held and isinstance(deviation, cuda.DeviceArray):
        return deviation
    else:
        return cuda.DeviceArray.from_host(_packed(medium, deviation, reduced))


def _device_initial(
    medium: "NonlocalMedium | TwoBeamMedium",
    initial: SlabState | None,
    intensity_sum: float,
    reduced: WindowSlab | None = None,
) -> cuda.DeviceArray | None:
    """The initial deviation on the GPU, extrapolated there from the state's deviations.

    Args:
        medium: The plane medium the state is used on.
        initial: The previous slab's state, or None.
        intensity_sum: The slab's _intensity_sum (_start_coefficients).
        reduced: The reduced slab solved (_window), None for the whole cell.

    Returns:
        None without a state; the state's deviation itself without a history (uploaded if on
        the host); else a new DeviceArray, sum_k c_k deviations[k] in one device pass
        (cuda.combine). Host deviations are uploaded for the pass and freed after it.
    """
    if initial is None:
        return None
    else:
        deviations = _deviations(initial, _history_held(medium))
        return _library_start(
            cuda,
            tuple(_on_device(medium, d, reduced) for d in deviations),
            _start_coefficients(len(deviations), initial.intensity_sums, intensity_sum),
        )


def _box_state_shape(medium: "NonlocalMedium | TwoBeamMedium") -> tuple:
    """(n_velocity, n_g, *box_shape) of a box deviation on a plane medium."""
    return (*medium.outside.shape[:2], *medium.grid.box_shape)


class _LibraryProblem(NamedTuple):
    """The arguments of a library's ak_slab_solve, in its order (_library_solve)."""

    intensity: object
    thermal: object
    readout: object
    trace: object
    tolerance: float
    krylov_dimension: int
    max_restarts: int


def _library_solve(
    medium: "NonlocalMedium | TwoBeamMedium",
    problem: _LibraryProblem,
    initial: SlabState | None,
    intensity_sum: float,
    method: str,
    slab: int | None = None,
    fill=0.0,
    n_threads: int = native.N_THREADS,
    reduced: WindowSlab | None = None,
) -> tuple[np.ndarray | cuda.DeviceArray, SlabState]:
    """ak_slab_solve of library method on the medium's slab: the whole solve and the readout in one call.

    The library interpolates the intensity on the table nodes itself (as interpolation_weights).
    The start is extrapolated by the library ("native" and "metal" on the host, "cuda" on the GPU); when it
    is a new array, not the state's own deviation, the solution is written over it. The state's
    deviation and history are never written: the caller may keep them.

    Args:
        medium: The plane medium.
        problem: The library's slab_solve arguments from the intensity to max_restarts.
        initial: The previous slab's state, or None.
        intensity_sum: The slab's _intensity_sum (_start_coefficients).
        method: The library method.
        slab: A slab of the method to solve on with the problem's own readout and trace
            (uploaded by each "cuda" solve), else None for the medium's (_slab) and tables.
        fill: The intensity's entries on a radial box's padding pixels (_on_rows).
        n_threads: Host threads of slab_solve (capped at RADIAL_THREADS on a radial grid).
        reduced: The reduced slab to solve on (_window), whose tables the problem holds, or None.

    Returns:
        The library's chi and the converged state (`_converged`).
    """
    tolerance = problem.tolerance
    match method:
        case "cuda":
            start = _device_initial(medium, initial, intensity_sum, reduced)
            if slab is None:
                problem = _device_tables(medium, problem, reduced)
        case _:
            start = _native_initial(
                medium, initial, intensity_sum, SLAB_LIBRARIES[method], reduced
            )
    fresh = initial is not None and start is not initial.deviation
    solution = SLAB_LIBRARIES[method].slab_solve(
        _slab(medium, method, reduced) if slab is None else slab,
        _on_rows(medium, problem[0], fill),
        *problem[1:],
        initial=start,
        overwrite=fresh,
        **_slab_schedule(medium, method, n_threads),
    )
    state = _next_state(
        initial,
        solution.deviation,
        solution.residual,
        intensity_sum,
        _history_held(medium),
    )
    return _off_rows(medium, solution.chi), _converged(state, tolerance)


def _device_tables(
    medium: "NonlocalMedium | TwoBeamMedium",
    problem: _LibraryProblem,
    reduced: WindowSlab | None,
) -> _LibraryProblem:
    """The solve's problem with the medium's readout and trace tables on the GPU.

    Kept in medium.slabs by ("tables", "cuda", whether reduced) from the first call, so that no
    solve uploads them again (265 MB, 62 ms a slab on the fit's 145 x 241 nodes, RTX 3050).

    Args:
        medium: The medium whose tables problem holds (_native_chi_map, _native_chi_maps).
        problem: cuda.slab_solve's (intensity, thermal, readout, trace, ...) arguments.
        reduced: The reduced slab whose tables (_slab_tables) problem holds, or None.

    Returns:
        problem with readout and trace replaced by their device copies.
    """
    key = ("tables", "cuda", reduced is not None)
    if key not in medium.slabs:
        medium.slabs[key] = (
            cuda.DeviceArray.from_host(problem.readout, np.complex128),
            cuda.DeviceArray.from_host(problem.trace, np.float64),
        )
    readout, trace = medium.slabs[key]
    return problem._replace(readout=readout, trace=trace)


def _native_chi_map(
    medium: NonlocalMedium,
    intensity,
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[Array | cuda.DeviceArray, SlabState]:
    """chi_map by ak_slab_solve of library method (_library_solve).

    A device intensity ("cuda" only) gives chi on the device, complex128.
    n_threads: host threads of the library solves.
    """
    reduced = _window(medium, method, tolerance, n_threads)
    thermal, readout, trace = _slab_tables(medium, reduced)
    problem = _LibraryProblem(
        intensity=intensity,
        thermal=thermal,
        readout=readout,
        trace=trace,
        tolerance=_solve_tolerance(reduced, tolerance, WINDOW_SHARE),
        krylov_dimension=KRYLOV_DIMENSION,
        max_restarts=MAX_RESTARTS,
    )
    chi, state = _library_solve(
        medium,
        problem,
        initial,
        _intensity_sum(medium.grid, intensity),
        method,
        n_threads=n_threads,
        reduced=reduced,
    )
    return chi if isinstance(chi, cuda.DeviceArray) else jnp.asarray(chi), state


def box_deviation(
    medium: "NonlocalMedium | TwoBeamMedium",
    deviation: Array | np.ndarray | cuda.DeviceArray,
) -> Array:
    """Delta of a state on the medium's box, ``(n_velocity, n_g, *box_shape)``, from any method's form.

    Args:
        medium: The medium the state was solved on.
        deviation: SlabState.deviation, or an entry of its history.

    Returns:
        delta = F - p_th. A slab solved on its window alone (SlabState) holds it on the window
        and window.MARGIN pixels around it: it is 0 beyond, not solved there.

    Raises:
        ValueError: If it fits no form of the medium's states.
    """
    layout = _state_layout(medium, deviation)
    if layout == "box":
        return jnp.asarray(deviation)
    else:
        return jnp.asarray(_on_box(medium, deviation, layout))


def _jax_initial(
    medium: "NonlocalMedium | TwoBeamMedium",
    initial: SlabState | None,
    box: tuple,
    intensity_sum: float,
) -> Array:
    """The initial deviation on the box for _solve, extrapolated from the state's deviations."""
    if initial is None:
        return jnp.zeros(box)
    else:
        deviations = _deviations(initial, _history_held(medium))
        return _extrapolate(
            tuple(box_deviation(medium, d) for d in deviations),
            _start_coefficients(len(deviations), initial.intensity_sums, intensity_sum),
        )


def _jax_chi_map(
    medium: NonlocalMedium,
    intensity: Array,
    initial: SlabState | None,
    tolerance: float,
) -> tuple[Array, SlabState]:
    """chi_map by the jitted JAX GMRES of _solve."""
    grid, table = medium.grid, medium.table
    window_shape = grid.window_shape()
    box_shape = tuple(grid.box_shape)
    offset = tuple(grid.offset)
    thermal = jnp.asarray(table.thermal)
    generator, readout, trace, rhs, tau, drive = _slab_data(
        intensity,
        jnp.asarray(table.intensities),
        jnp.asarray(table.generator),
        jnp.asarray(table.readout),
        jnp.asarray(table.trace),
        thermal,
        medium.convolve,
        medium.mask,
        medium.weight,
        window_shape,
        box_shape,
        offset,
    )
    intensity_sum = _intensity_sum(grid, intensity)
    state = _jax_state(
        medium, generator, drive, rhs, tau, initial, intensity_sum, tolerance
    )
    return _chi(
        crop(state.deviation, window_shape, offset), thermal, readout, trace
    ), state


def _jax_state(
    medium: "NonlocalMedium | TwoBeamMedium",
    generator: Array,
    pixel_drive: Array,
    rhs: Array,
    tau: Array,
    initial: SlabState | None,
    intensity_sum: float,
    tolerance: float,
) -> SlabState:
    """Solve a slab by the jitted JAX GMRES, per class (_solve) or coupled (_solve_mixed).

    Args:
        medium: One-beam or two-beam medium.
        generator: Per-pixel S on the window, (n_velocity, n_g, n_g, *window).
        pixel_drive: Per-pixel (S - S0) p_th on the window, (n_velocity, n_g, *window).
        rhs: Right-hand side on the box, (n_velocity, n_g, *box).
        tau: Dwell time of the preconditioner, s.
        initial: Previous slab's state, or None.
        intensity_sum: The slab's _intensity_sum.
        tolerance: Relative residual of the linear solve.

    Returns:
        The converged SlabState.

    Raises:
        RuntimeError: If GMRES does not reach RESIDUAL_SLACK x tolerance.
    """
    guess = _jax_initial(medium, initial, rhs.shape, intensity_sum)
    grid = medium.grid
    window_shape = grid.window_shape()
    offset = tuple(grid.offset)
    if float(jnp.linalg.norm(rhs)) == 0.0:
        state = _next_state(
            initial, jnp.zeros_like(rhs), 0.0, intensity_sum, _history_held(medium)
        )
    else:
        drive = _drive_norms(pixel_drive, medium.mask, window_shape, offset)
        arguments = (
            rhs,
            guess,
            tolerance,
            tau,
            drive,
            medium.convolve,
            medium.mask,
            generator,
            medium.outside,
            medium.transport.rate,
        )
        if medium.transport.axial_redistribution:
            weights = medium.table.weights
            mixing = jnp.asarray(weights / np.sum(weights))
            solution, residual = _solve_mixed(
                *arguments,
                mixing,
                window_shape,
                offset,
                KRYLOV_DIMENSION,
                MAX_RESTARTS,
            )
        else:
            solution, residual = _solve(
                *arguments, window_shape, offset, KRYLOV_DIMENSION, MAX_RESTARTS
            )
        state = _next_state(
            initial, solution, float(residual), intensity_sum, _history_held(medium)
        )
    return _converged(state, tolerance)


def _fine_factors(
    shape: tuple[int, ...], window_shape: tuple[int, ...]
) -> tuple[int, ...]:
    """Fine pixels per window pixel along each axis: shape = (f_x W_x, f_y W_y), whole f >= 1.

    Raises:
        ValueError: Unless each axis of shape is a whole multiple >= 1 of the window's.
    """
    whole = len(shape) == len(window_shape) and all(
        n >= w and n % w == 0 for n, w in zip(shape, window_shape, strict=True)
    )
    if whole:
        return tuple(n // w for n, w in zip(shape, window_shape, strict=True))
    else:
        raise ValueError(
            f"intensity shape {shape} differs from the window {window_shape} and is not a "
            "whole multiple of it: need (f_x W_x, f_y W_y) with integers f_x, f_y >= 1"
        )


def _fine_axis(
    axis: np.ndarray, box_axis: np.ndarray, offset: int, factor: int
) -> np.ndarray:
    """Fine coordinates of a window axis: window pixel u // f plus (u % f) / f of its spacing, m.

    The fine pixels at u = f i are the window's own coordinates (box_axis[offset + i]), so the fine
    mask agrees with the medium's there; the last f - 1 lie past the window's last pixel.
    """
    fine = np.arange(axis.size * factor)
    step = float(axis[1] - axis[0]) / factor
    return box_axis[offset + fine // factor] + (fine % factor) * step


def fine_mask(
    medium: "NonlocalMedium | TwoBeamMedium", factors: tuple[int, ...]
) -> np.ndarray:
    """The cell on the window f_x x f_y times finer, as chi_map reads chi out on it.

    Fine pixel u of an axis lies u // f window pixels plus (u % f) / f of the spacing from the
    window's first, so every f-th is a window pixel and the last f - 1 lie past the window's
    last pixel.

    Args:
        medium: A medium on a plane grid.
        factors: (f_x, f_y), fine pixels per window pixel along x and y.

    Returns:
        bool [f_x W_x, f_y W_y], indexed [ix, iy]: True inside the cell (radius <
        medium.transport.cell_radius at the fine pixel); factors (1, 1) give the window's mask.

    Raises:
        ValueError: On a radial grid.
    """
    grid = medium.grid
    if not isinstance(grid, PlaneGrid):
        raise ValueError(f"the fine mask (factors {factors}) needs a plane grid")
    else:
        fine_x, fine_y = (
            _fine_axis(axis, box, offset, factor)
            for axis, box, offset, factor in zip(
                (grid.x, grid.y), grid.box_axes(), grid.offset, factors, strict=True
            )
        )
        return np.hypot(fine_x[:, None], fine_y[None, :]) < medium.transport.cell_radius


def _fine_runs(
    medium: "NonlocalMedium | TwoBeamMedium", factors: tuple[int, ...]
) -> np.ndarray:
    """The fine mask as runs [f_x W_x, 2] int32, columns [start, end) of each fine row; cached.

    A disk cut by the window holds one run per row. Kept in medium.slabs by ("runs", f_x, f_y).
    """
    key = ("runs", *factors)
    if key not in medium.slabs:
        inside = fine_mask(medium, factors)
        lit = inside.any(axis=1)
        start = np.where(lit, np.argmax(inside, axis=1), 0)
        end = np.where(lit, inside.shape[1] - np.argmax(inside[:, ::-1], axis=1), 0)
        medium.slabs[key] = np.stack([start, end], axis=1).astype(np.int32)
    return medium.slabs[key]


def _fine_stencil(size: int, factor: int) -> tuple[np.ndarray, np.ndarray]:
    """Stencil window pixels [f W, 6] and fractions [f W] of the fine pixels u of an axis.

    The pixels are u // f + FINE_STENCIL, the fraction t = (u % f) / f.
    """
    fine = np.arange(size * factor)
    return fine[:, None] // factor + np.asarray(FINE_STENCIL), (fine % factor) / factor


def _lagrange_weights(t: Array, valid: Array) -> Array:
    """Weights (..., 6) at t (...) of the Lagrange polynomial through the valid stencil points.

    valid (..., 6) marks the points it goes through; the others get weight 0. As lagrange_weights
    in native/cpu/slab_fine.h, product order included.
    """
    columns = []
    for k, node in enumerate(FINE_STENCIL):
        weight = jnp.ones_like(t)
        for r in (r for r in range(len(FINE_STENCIL)) if r != k):
            other = FINE_STENCIL[r]
            weight = weight * jnp.where(
                valid[..., r], (t - other) / (node - other), 1.0
            )
        columns.append(jnp.where(valid[..., k], weight, 0.0))
    return jnp.stack(columns, axis=-1)


def _fine_deviation(
    medium: "NonlocalMedium | TwoBeamMedium", grid: PlaneGrid, box: Array, factors
) -> Array:
    """The deviation on the fine window (n_velocity, n_g, f_x W_x, f_y W_y), as ak_slab_fine_chi.

    Along x for each box column of the window and the stencil's 5 more, through the stencil rows on
    the mask; then along y through the columns that had one; 0 off the fine mask.
    """
    (rows, t_x), (columns, t_y) = (
        _fine_stencil(size, factor)
        for size, factor in zip(grid.window_shape(), factors, strict=True)
    )
    (offset_x, offset_y), (box_x, box_y) = grid.offset, grid.box_shape
    rows = (offset_x + rows) % box_x
    first, last = FINE_STENCIL[0], FINE_STENCIL[-1]
    tile = (offset_y + np.arange(first, grid.window_shape()[1] + last)) % box_y
    on_mask = np.asarray(medium.mask)[rows[:, None, :], tile[None, :, None]] != 0
    along_x = _lagrange_weights(jnp.asarray(t_x)[:, None], jnp.asarray(on_mask))
    tiled = jnp.einsum(
        "uck,vguck->vguc", along_x, box[:, :, rows[:, None, :], tile[None, :, None]]
    )
    columns = columns - first  # tile index of window column j is j - FINE_STENCIL[0]
    had_tap = on_mask.any(axis=-1)[:, columns]
    along_y = _lagrange_weights(jnp.asarray(t_y)[None, :], jnp.asarray(had_tap))
    deviation = jnp.einsum("uwk,vguwk->vguw", along_y, tiled[:, :, :, columns])
    return deviation * fine_mask(medium, factors)


def _fine_tables(table: PumpingTable, intensity: Array) -> tuple[Array, Array]:
    """Readout and trace at each pixel's intensity, (n_velocity, n_g, *grid), as _slab_data."""
    index, weight = interpolation_weights(jnp.asarray(table.intensities), intensity)
    readout, trace = (
        _move_grid_last(
            interpolate_rows(jnp.asarray(rows), index, weight), intensity.ndim
        )
        for rows in (table.readout, table.trace)
    )
    return readout, trace


def _native_fine_chi_map(
    medium: NonlocalMedium,
    intensity,
    factors: tuple[int, ...],
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[Array | cuda.DeviceArray, SlabState]:
    """chi_map of a fine intensity by a library method: the solve on its window pixels, the fine readout.

    The slab is solved by method on the intensity at every f-th fine pixel (point restriction,
    on the device for a device intensity); its packed deviation (float32 with "metal" above a
    tolerance of 2e-6) is then interpolated to each fine pixel and chi read out there by the
    method's library (SLAB_LIBRARIES): in one CPU pass that never stores the fine deviation
    (native.slab_fine_chi), in float32 on the GPU (metal.slab_fine_chi), or on the GPU in bands
    of fine rows, in float32 (cuda.slab_fine_chi, whose float64 readout under solver="float64" this
    call never takes; a device intensity gives chi on the device, complex128).
    n_threads: host threads of the library solves.
    """
    fx, fy = factors
    coarse = (
        cuda.restrict(intensity, (fx, fy))
        if cuda.on_device(intensity)
        else intensity[::fx, ::fy]
    )
    _, state = _native_chi_map(
        medium, coarse, initial, tolerance, method, n_threads=n_threads
    )
    reduced = _window(medium, method, tolerance, n_threads)
    chi = SLAB_LIBRARIES[method].slab_fine_chi(
        _slab(medium, method, reduced),
        intensity,
        (fx, fy),
        _fine_runs(medium, factors),
        *_slab_tables(medium, reduced),
        state.deviation,
        n_threads=n_threads,
    )
    return (chi if isinstance(chi, cuda.DeviceArray) else jnp.asarray(chi)), state


def _jax_fine_chi_map(
    medium: NonlocalMedium,
    grid: PlaneGrid,
    intensity: Array,
    factors: tuple[int, ...],
    initial: SlabState | None,
    tolerance: float,
) -> tuple[Array, SlabState]:
    """chi_map of a fine intensity by "jax": the reference of _native_fine_chi_map.

    Solves as _jax_chi_map on every f-th fine pixel, then forms the fine deviation
    (_fine_deviation) and reads chi out at the fine intensity. It holds the fine deviation, n_velocity
    n_g f_x W_x f_y W_y float64, and gathers of len(FINE_STENCIL) = 6 times that.
    """
    fx, fy = factors
    _, state = _jax_chi_map(medium, intensity[::fx, ::fy], initial, tolerance)
    box = box_deviation(medium, state.deviation)
    deviation = _fine_deviation(medium, grid, box, factors)
    readout, trace = _fine_tables(medium.table, intensity)
    return _chi(deviation, jnp.asarray(medium.table.thermal), readout, trace), state


def _library_intensity(intensity, method: str):
    """The intensity a library method reads: a device array as is for "cuda", else float64 on the host."""
    if method == "cuda" and cuda.on_device(intensity):
        return intensity
    else:
        return np.asarray(intensity, dtype=float)


def _fine_chi_map(
    medium: NonlocalMedium,
    intensity,
    factors: tuple[int, ...],
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[Array | cuda.DeviceArray, SlabState]:
    """chi_map of an intensity f_x x f_y times finer than the window (any method).

    n_threads: host threads of the library solves ("jax" ignores it).

    Raises:
        ValueError: On a radial grid.
    """
    grid = medium.grid
    if not isinstance(grid, PlaneGrid):
        raise ValueError(
            f"an intensity finer than the window (factors {factors}) needs a plane grid"
        )
    else:
        match method:
            case "native" | "metal" | "cuda":
                return _native_fine_chi_map(
                    medium,
                    _library_intensity(intensity, method),
                    factors,
                    initial,
                    tolerance,
                    method,
                    n_threads=n_threads,
                )
            case _:
                traced = jnp.asarray(intensity, dtype=float)
                return _jax_fine_chi_map(
                    medium, grid, traced, factors, initial, tolerance
                )


def chi_map(
    medium: NonlocalMedium,
    intensity,
    initial: SlabState | None = None,
    tolerance: float = SOLVE_TOLERANCE,
    method: str | None = None,
    *,
    n_threads: int = native.N_THREADS,
) -> tuple[Array | cuda.DeviceArray, SlabState]:
    """Nonlocal susceptibility of one slab for a frozen intensity map.

    Method "native" runs the whole solve and the readout in one call of the CPU library
    (alkalichi.native.slab_solve, float64), on the window alone where the dark rest of the cell
    can be eliminated (alkalichi.window: a plane window inside the cell and away from its wall,
    v_z kept, no trapping and no excitation transfer, WindowSlab.error <= WINDOW_SHARE of the
    tolerance, the solve going to that share too), at a tolerance of WINDOW_TOLERANCE or more, and
    where a march repays the setup (WINDOW_SIZES); "cuda" the same in one call of the CUDA library
    (alkalichi.cuda.slab_solve, never picked by default): float32 GMRES, a class accepted on the
    GPU when its float32 residual plus a measured margin (not a rigorous bound) meets the
    tolerance, else certified in float64 and corrected until it meets it
    (alkalichi.cuda.configure(certify=True) certifies every class), or float32 alone under
    set_precision("float32"); "metal" in one call of the
    Metal library (alkalichi.metal.slab_solve, the default on the Mac from METAL_MIN_BOX_PIXELS
    box pixels at a tolerance above metal.DEVICE_MARGIN): float32 GMRES on the
    Mac GPU, a class accepted there when its float32 residual plus a measured margin (not a
    rigorous bound) meets the tolerance, else its residual formed in float64 on the CPU and
    refined until it meets it (alkalichi.metal.configure(host_check=True) checks every class;
    every class of a radial slab is checked, with no margin);
    its state is on the host as "native"'s, float32 at a tolerance above 2e-6
    (metal.state_dtype); "jax" is the jitted JAX
    GMRES. All solve the same system to the same tolerance: their chi agree to within
    10 x tolerance of the light-induced change.

    On a trapped medium (nonlocal_medium(..., trapping=...)) each call closes the slab's
    trapping rates: a quasi-Newton iteration of slab solves and photon solves
    (_trapped_chi_map). A cold call (no initial state with closed rates) starts from Phi(0) and
    a Jacobian of n_F evaluations (_local_jacobian): 17 evaluations in all at 150 C, -2.5 GHz,
    5 W (radial 128, 32 photon nodes). Pass the previous slab's state as initial: its rates and
    Jacobian start the closure in a few evaluations, unless they leave the residual above
    TRAPPING_CURVED_RESIDUAL (a jump of the power by about a quarter), where the slab starts
    cold. Calls on one medium must not run concurrently: a trapped medium rewrites its slab's
    tables at each evaluation.

    Args:
        medium: Precomputed medium.
        intensity: I on the grid window, W/m^2: (n_x, n_y) on a plane grid, (n,) on a radial grid.
            Pixels outside the cell use the thermal populations (no vapour there physically).
            With "cuda" it may also be a float64 C-contiguous device array of the window's shape
            (__cuda_array_interface__, e.g. a CuPy array): the solve runs on the stream the
            interface reports, so work that fills the array on another stream must have finished.
            On a plane grid it may also be finer than the window, (f_x n_x, f_y n_y) with whole
            f_x, f_y >= 1 (not both 1): the medium is then built on the
            coarse axes X[::f_x], Y[::f_y] of the fine axes X, Y, and fine pixel (u, w) lies at
            window coordinates (u / f_x, w / f_y), the last f - 1 fine pixels of each axis past
            the window's last pixel. The populations are solved on the window from the intensity
            at every f-th fine pixel (fine pixel f i is window pixel i); the deviation is
            interpolated to each fine pixel along x, then y, by Lagrange through those of the 6
            nearest box pixels (wrapped on the periodic box) that are inside the cell: quintic
            through 6, down to constant through 1, so pixels next to the wall extrapolate the
            cell's deviation; the last f - 1 fine pixels of each axis take the box beyond the
            window. Without a wall (infinite cell radius) the box is the window, periodic as the
            transport is: the stencils of the first interval and of the last f - 1 fine pixels
            then reach the opposite edge. Near the wall the x-then-y order makes chi of a
            symmetric beam unsymmetric under the exchange of the axes, by no more than the
            interpolation error there. chi is read out there at the fine intensity. Fine pixels
            outside the cell (radius >= R on the fine coordinates) take no deviation: chi of the thermal
            populations at their own intensity, as the same-grid readout does off the cell (so
            f = 1 is bit-identical); it is chi(0) there only where they are dark. "native" does
            the interpolation and the readout in one pass that never stores the fine deviation;
            "metal" does the same on the GPU in float32, as the change of chi from the thermal
            populations at the pixel's table node (3e-7 to 4e-7 of max|chi - chi(0)| from "native"
            at 5 W and 0.01 W, benchmarks/profiles/2026-12-03-metal-solve.md); "cuda" the same on
            the GPU in float32 as "metal", in bands of fine rows (1e-7 to 4e-7 of max|chi - chi(0)|
            from "native"; a device intensity gives chi on the device); "jax" is its plain
            reference (it holds the fine deviation). Error against the solve
            on the fine grid: docs/how-to/nonlocal-slab.md, "Read chi out on a finer grid".
        initial: Previous slab's state; None starts from delta = 0. GMRES starts from the
            extrapolation of the state's deviation and its history (up to EXTRAPOLATION_HISTORY
            earlier slabs): the deviation itself, then linear, then quadratic in the slab index
            (at most linear with two beams, TWO_BEAM_HISTORY),
            each deviation divided by its slab's intensity sum and the start multiplied by this
            slab's where the sums show a sustained decay, as on an absorbed beam
            (_start_coefficients). It saves iterations when successive intensities are a smooth
            sequence of evenly spaced slabs, as in a z march; otherwise it costs iterations
            (SlabState.restart starts a new sequence). From any start the solve stops with its
            residual under tolerance; the chi error that leaves depends on the start: 1.3e-5 to
            2.1e-5 of the contrast along a warm NLSE march at tolerance 1e-5, measured at sigma_vc = sigma_SE
            (benchmarks/profiles/2026-12-03-march-growth.md). A state of any method is accepted,
            its history may mix methods.
        tolerance: Relative residual of the linear solve. On a trapped medium the closure's
            tolerance, max |ln Phi_F - ln R_F|; its slab solves run at TRAPPING_SLAB_SHARE x
            tolerance, less where the closure needs it (_Closure.tighten).
        method: "native", "cuda", "metal" or "jax";
            None picks, with v_z kept, "metal" on a plane grid when its library is built, the
            box has METAL_MIN_BOX_PIXELS pixels or more and tolerance > metal.DEVICE_MARGIN,
            else "native" when the extension is built; "jax" otherwise.
        n_threads: Host threads of the library solves (slab_solve and slab_fine_chi of the
            method's library); on a radial grid capped at RADIAL_THREADS. "jax" ignores it.
            The default is native.N_THREADS, one per CPU this process may run on.

    Returns:
        chi on the window (on the fine window for a finer intensity), complex, the intensity's
        shape: a JAX array, or a complex128 cuda.DeviceArray for a device intensity; and the
        SlabState (on the window, also for a finer intensity), which holds this
        slab's deviation and up to EXTRAPOLATION_HISTORY earlier ones: up to 3 deviations, each
        n_velocity x n_g x P float64 with a library method (P the cell's pixels on the box,
        810 693 at 512^2 x 25 um; float32 with "metal" above 2e-6) and n_velocity x n_g x box
        with "jax". The library methods form the extrapolated guess in a new array (in one pass
        of their library) and write the solution over it, never over the caller's state ("metal"
        forms each class's guess as it solves the class, with no guess array, and writes a new
        one): during a call the caller's state (3) and the guess coexist, 4 deviations at peak
        (3 and the new float32 one with "metal"), beside the Krylov basis of one class at a
        time, (KRYLOV_DIMENSION + 1) n_g P float32 and 2 n_g P float64 with "native", kept
        with the medium (a state of another method is converted for the call). With "native" and
        "cuda" the class starts of a plane grid add 8 + 4 top bytes per n_g P (16 with one beam,
        12 with two): one float64 start and top float32 differences. With "jax" the
        guess and the new deviation are separate: about 5 deviations at peak. Method "metal"
        keeps its states on the host and adds, in shared GPU memory, per lane (classes solved at
        once: by default 4, 3 and 2 at 128^2, 256^2 and 512^2, metal.configure) the Krylov basis
        and the starts of one class, (KRYLOV_DIMENSION + 10 + top) n_g P float32 (the pipelined
        steps' look-ahead vector included; top is 2 with one beam, 1 with two), and a
        float32 transform box, beside its slab; its float64 check
        holds one CPU slab. Method "cuda" keeps its states on the GPU
        (cuda.DeviceArray): its device peak is
        4 deviations, the Krylov basis and the slab. With the float64 solver
        (cuda.slab_solve(solver="float64")) the basis is (KRYLOV_DIMENSION + 3) n_g P float64
        (docs/how-to/nonlocal-slab.md); the default's basis is float32, one vector more.

    Raises:
        ValueError: If the intensity is neither the window's shape nor a whole multiple of
            it, or finer than the window on a radial grid; if a trapped medium gets an
            intensity finer than its window (fine intensities are not trapped); if a device intensity is not
            float64, C-contiguous and of the window's shape (or its multiple); if the
            initial state does not fit the medium, or the method is unknown, or "native",
            "cuda" or "metal" without its library (or device).
        RuntimeError: If GMRES does not reach RESIDUAL_SLACK x tolerance ("metal" and "cuda":
            the tolerance itself, after their float32 corrections; "cuda" under
            set_precision("float32"): RESIDUAL_SLACK x tolerance on its float32 residual), or
            "cuda" runs out of device memory (the message names the remedies), or a trapped
            closure does not converge or finds no step that lowers its residual.

    Notes:
        For a finer intensity the factors are implicit in the shape ratio: nothing records them,
        and the SlabState records neither factor nor fine shape. So the caller must keep:

        - the fine axes X, Y with the medium built on X[::f_x], Y[::f_y]. A medium on X[1::f_x]
          has the same shape and is accepted silently, but shifts chi by one fine pixel; this
          cannot be detected without the axes.
        - len(X) % f_x == 0 and len(Y) % f_y == 0 (else the shape is no whole multiple: ValueError).
        - one medium per state: a state of the same window fits a fine call and a same-shape call
          alike (it lives on the window), but not a medium of another factor, whose window
          differs (ValueError "fits neither").
    """
    match method:
        case None:
            method = _default_method(medium, intensity, tolerance)
            return _defaulted(
                functools.partial(
                    _dispatch_chi_map,
                    medium,
                    intensity,
                    initial,
                    tolerance,
                    n_threads=n_threads,
                ),
                method,
            )
        case _ if medium.transport.axial_redistribution and method != "jax":
            raise ValueError(
                f"method {method!r} keeps v_z through collisions; axial_redistribution needs 'jax'"
            )
        case _:
            _check_method(method)
    return _dispatch_chi_map(
        medium, intensity, initial, tolerance, method, n_threads=n_threads
    )


def _dispatch_chi_map(
    medium: NonlocalMedium,
    intensity,
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[Array | cuda.DeviceArray, SlabState]:
    """chi_map of a checked method: the fine readout, a library solve or the JAX solve.

    n_threads: host threads of the library solves ("jax" ignores it).

    Raises:
        ValueError: If the medium is trapped and the intensity is finer than its window.
        NotImplementedError: If the table has the excitation transfer and the intensity is
            finer than the window.
    """
    factors = _fine_factors(np.shape(intensity), medium.grid.window_shape())
    fine = any(factor != 1 for factor in factors)
    if fine and medium.trapping is not None:
        raise ValueError(
            "a trapped medium needs the intensity on its window (fine intensities are not trapped)"
        )
    elif fine and medium.table.transfer is not None:
        raise NotImplementedError(
            "fine intensities do not close the excitation transfer: build the table from "
            "collision_rates(..., transfer=False)"
        )
    elif fine:
        return _fine_chi_map(
            medium, intensity, factors, initial, tolerance, method, n_threads=n_threads
        )
    elif medium.trapping is not None:
        return _trapped_chi_map(
            medium,
            medium.trapping,
            intensity,
            initial,
            tolerance,
            method,
            n_threads=n_threads,
        )
    elif medium.table.transfer is not None:
        return _transfer_chi_map(
            medium, intensity, initial, tolerance, method, n_threads=n_threads
        )
    elif method in SLAB_LIBRARIES:
        return _native_chi_map(
            medium,
            _library_intensity(intensity, method),
            initial,
            tolerance,
            method,
            n_threads=n_threads,
        )
    else:
        return _jax_chi_map(
            medium, jnp.asarray(intensity, dtype=float), initial, tolerance
        )


def _lacks_device_memory(error: RuntimeError) -> bool:
    """Whether a library call failed with one of METAL_RETRY_STATUSES (native._status_error's message)."""
    return any(f"({status})" in str(error) for status in METAL_RETRY_STATUSES)


def _defaulted[T](solve: Callable[[str], T], method: str) -> T:
    """solve(method) of a method that _default_method picked: "metal" without device memory retries on "native".

    An explicit method="metal" never comes here, so it still raises.
    """
    try:
        return solve(method)
    except RuntimeError as error:
        if method == "metal" and native.available() and _lacks_device_memory(error):
            return solve("native")
        raise


@dataclass(frozen=True)
class TwoBeamMedium:
    """Everything of a two-beam slab solve that does not depend on the intensity maps.

    Attributes:
        grid: Plane or radial grid.
        table: Two-beam pumping table.
        transport: Transport parameters.
        convolve: G * field over the grid's trailing axes (a jax Partial).
        mask: 1 inside the cell, 0 outside, on the box.
        outside: S with both beams off per class, (n_velocity, n_s, n_s), applied off the window.
        weight: Area weight of each box node for inner products: 1 on a plane, r on a radial grid.
        chi_zero: Line name mapped to its total chi with both beams off (thermal state); complex.
        slabs: Internal: method name mapped to its library's slab id, as NonlocalMedium.slabs,
            and the tables of the library methods, {("tables", "cell"): (thermal, readout, trace)}, the
            undersampled media, {("undersampling", f): medium}, the fine masks of the fine
            readouts, {("runs", f, f): runs}, and the readout and trace tables of method "cuda"
            on the GPU, {("tables", "cuda", whether reduced): (readout, trace)}.
    """

    grid: PlaneGrid | RadialGrid
    table: TwoBeamTable
    transport: Transport
    convolve: tree_util.Partial
    mask: Array
    outside: Array
    weight: Array
    chi_zero: dict[str, complex]
    slabs: dict = field(init=False, default_factory=dict, repr=False, compare=False)

    @property
    def wavelength(self) -> dict[str, float]:
        """Line name mapped to its vacuum wavelength, m."""
        return self.table.wavelength

    def __getstate__(self) -> dict:
        """State for copy, deepcopy and pickle, without the slab: the original's finalizer frees it."""
        return {**self.__dict__, "slabs": {}}


def two_beam_medium(
    grid: PlaneGrid | RadialGrid, table: TwoBeamTable, transport: Transport
) -> TwoBeamMedium:
    """Precompute the kernel multiplier, the cell mask and the dark-pixel generator of two beams.

    Args:
        grid: Plane grid (built with the same cell radius) or radial grid.
        table: Two-beam pumping table.
        transport: Transport parameters.

    Returns:
        The TwoBeamMedium.

    Raises:
        ValueError: As nonlocal_medium.
    """
    convolve, mask, weight = _grid_parts(grid, transport)
    thermal = jnp.asarray(table.thermal)
    zero = jnp.zeros((table.n_velocity, thermal.size))
    trace = jnp.asarray(table.trace[0, 0])
    return TwoBeamMedium(
        grid=grid,
        table=table,
        transport=transport,
        convolve=convolve,
        mask=mask,
        outside=jnp.asarray(table.generator[0, 0]),
        weight=weight,
        chi_zero={
            line: complex(_chi(zero, thermal, jnp.asarray(row[0, 0]), trace))
            for line, row in table.readout.items()
        },
    )


@functools.partial(jax.jit, static_argnames=("window_shape", "box_shape", "offset"))
def _two_beam_slab_data(
    intensities,
    nodes,
    generator,
    readouts,
    trace,
    thermal,
    convolve,
    mask,
    weight,
    window_shape,
    box_shape,
    offset,
    outside=None,
):
    """Per-pixel generator, readouts and trace on the window; right-hand side; dwell time; drive.

    As _slab_data, with bilinear interpolation in (I_f, I_d) (interpolate_grid). The dwell
    time is that of the drive map |(S - S0) s_th| per pixel, over classes and coordinates: for
    one weak beam it is proportional to the intensity, as in _slab_data, and with two beams
    it weighs each by the pumping it does. S0 is outside, else the first node of both axes
    (a trapped slab, whose second axis is the radius, passes S(I = 0, R = 0)).
    """
    n_grid = len(offset)
    weights = tuple(
        interpolation_weights(node, intensity)
        for node, intensity in zip(nodes, intensities, strict=True)
    )
    pixel_generator = _move_grid_last(interpolate_grid(generator, *weights), n_grid)
    pixel_readouts = tuple(
        _move_grid_last(interpolate_grid(readout, *weights), n_grid)
        for readout in readouts
    )
    pixel_trace = _move_grid_last(interpolate_grid(trace, *weights), n_grid)
    drive = _move_grid_last(
        interpolate_grid(_node_drive(generator, thermal, outside), *weights), n_grid
    )
    window_mask = crop(mask, window_shape, offset)
    rhs = mask * convolve(embed(window_mask * drive, box_shape, offset))
    strength = jnp.sqrt(jnp.sum(drive * drive, axis=(0, 1)))
    tau = _dwell_time(
        embed(window_mask * strength, box_shape, offset), convolve, weight
    )
    return pixel_generator, pixel_readouts, pixel_trace, rhs, tau, drive


def _native_chi_maps(
    medium: TwoBeamMedium,
    fluid: np.ndarray,
    defect: np.ndarray,
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[dict[str, Array], SlabState]:
    """chi_maps by ak_slab_solve of library method on its two-axis slab (_library_solve).

    Both chi maps come from one allocation [2, Wx, Wy] complex128, in TWO_BEAM_LINES order.
    n_threads: host threads of the library solves.
    """
    reduced = _window(medium, method, tolerance, n_threads)
    thermal, readout, trace = _slab_tables(medium, reduced)
    problem = _LibraryProblem(
        intensity=np.stack((fluid, defect)),
        thermal=thermal,
        readout=readout,
        trace=trace,
        tolerance=_solve_tolerance(reduced, tolerance, TWO_BEAM_WINDOW_SHARE),
        krylov_dimension=TWO_BEAM_KRYLOV_DIMENSION,
        max_restarts=MAX_RESTARTS,
    )
    intensity_sum = _intensity_sum(medium.grid, fluid, defect)
    chi, state = _library_solve(
        medium,
        problem,
        initial,
        intensity_sum,
        method,
        n_threads=n_threads,
        reduced=reduced,
    )
    # chi_maps hands a host intensity, so every library's chi is on the host
    assert isinstance(chi, np.ndarray)
    return {line: jnp.asarray(chi[r]) for r, line in enumerate(TWO_BEAM_LINES)}, state


def _jax_chi_maps(
    medium: TwoBeamMedium,
    fluid: Array,
    defect: Array,
    initial: SlabState | None,
    tolerance: float,
) -> tuple[dict[str, Array], SlabState]:
    """chi_maps by the jitted JAX GMRES of _solve: S and its preconditioner held per pixel."""
    grid, table = medium.grid, medium.table
    window_shape = grid.window_shape()
    offset = tuple(grid.offset)
    thermal = jnp.asarray(table.thermal)
    generator, readouts, trace, rhs, tau, drive = _two_beam_slab_data(
        (fluid, defect),
        (jnp.asarray(table.fluid_intensities), jnp.asarray(table.defect_intensities)),
        jnp.asarray(table.generator),
        tuple(jnp.asarray(table.readout[line]) for line in TWO_BEAM_LINES),
        jnp.asarray(table.trace),
        thermal,
        medium.convolve,
        medium.mask,
        medium.weight,
        window_shape,
        tuple(grid.box_shape),
        offset,
    )
    intensity_sum = _intensity_sum(grid, fluid, defect)
    state = _jax_state(
        medium, generator, drive, rhs, tau, initial, intensity_sum, tolerance
    )
    window = crop(state.deviation, window_shape, offset)
    return {
        line: _chi(window, thermal, readout, trace)
        for line, readout in zip(TWO_BEAM_LINES, readouts, strict=True)
    }, state


def _check_undersampling(medium: TwoBeamMedium, undersampling) -> None:
    """Raise ValueError unless undersampling is a whole f >= 1, 1 or a plane grid's, dividing the window."""
    window_shape = tuple(medium.grid.window_shape())
    whole = isinstance(undersampling, (int, np.integer)) and not isinstance(
        undersampling, bool
    )
    if not whole or undersampling < 1:
        raise ValueError(
            f"undersampling must be a whole number >= 1, got {undersampling!r}"
        )
    elif undersampling > 1 and not isinstance(medium.grid, PlaneGrid):
        raise ValueError(f"undersampling {undersampling} needs a plane grid")
    elif any(size % undersampling for size in window_shape):
        raise ValueError(
            f"undersampling {undersampling} must divide both window sizes {window_shape}"
        )


def _undersampled_medium(medium: TwoBeamMedium, undersampling: int) -> TwoBeamMedium:
    """The medium on every f-th point of its window's axes; kept in medium.slabs by ("undersampling", f)."""
    key = ("undersampling", undersampling)
    if key not in medium.slabs:
        grid = medium.grid
        assert isinstance(grid, PlaneGrid)  # _check_undersampling
        coarse = plane_grid(
            grid.x[::undersampling],
            grid.y[::undersampling],
            medium.transport.cell_radius,
        )
        medium.slabs[key] = two_beam_medium(coarse, medium.table, medium.transport)
    return medium.slabs[key]


def _fine_grid_tables(
    table: TwoBeamTable, fluid: Array, defect: Array
) -> tuple[tuple[Array, ...], Array]:
    """Readouts (TWO_BEAM_LINES) and trace at each pixel's (I_f, I_d), (n_velocity, n_g, *grid).

    Bilinear in (I_f, I_d) (interpolate_grid), as _two_beam_slab_data.
    """
    weights = (
        interpolation_weights(jnp.asarray(table.fluid_intensities), fluid),
        interpolation_weights(jnp.asarray(table.defect_intensities), defect),
    )
    readouts = tuple(
        _move_grid_last(
            interpolate_grid(jnp.asarray(table.readout[line]), *weights), fluid.ndim
        )
        for line in TWO_BEAM_LINES
    )
    trace = _move_grid_last(
        interpolate_grid(jnp.asarray(table.trace), *weights), fluid.ndim
    )
    return readouts, trace


def _check_restriction(restriction) -> None:
    """Raise ValueError unless restriction is one of RESTRICTIONS."""
    if restriction not in RESTRICTIONS:
        raise ValueError(
            f"restriction must be one of {RESTRICTIONS}, got {restriction!r}"
        )


def _averaged_host(intensity: np.ndarray, factor: int, axis: int) -> np.ndarray:
    """_averaged of a host array, summed over strided views.

    Every shift is a slice of the window, the negative ones wrapped by one coarse pixel, where
    jnp.take gathers through an index array. The axis is a whole multiple of factor
    (_check_undersampling).
    """
    window = np.moveaxis(intensity, axis, 0)
    total = np.zeros_like(window[::factor], dtype=np.result_type(intensity, np.float32))
    half = factor // AVERAGE_SIDES
    for shift in range(-half, half + 1):
        weight = AVERAGE_END_WEIGHT if AVERAGE_SIDES * abs(shift) == factor else 1.0
        part = window[shift % factor :: factor]
        if shift < 0:
            total[1:] += weight * part[:-1]
            total[0] += weight * part[-1]
        else:
            total += weight * part
    total /= factor
    return np.moveaxis(total, 0, axis)


def _averaged(intensity, factor: int, axis: int):
    """Mean of intensity about every factor-th pixel of an axis, periodic in the window.

    The pixels within factor / 2 of the coarse one, those at exactly factor / 2 (an even
    factor) at half weight: the weights a window pixel gets from the coarse ones sum to 1,
    so the sum of the averages is the window's sum over factor.
    """
    if isinstance(intensity, np.ndarray):
        return _averaged_host(intensity, factor, axis)
    centres = np.arange(0, intensity.shape[axis], factor)
    half = factor // AVERAGE_SIDES
    total = sum(
        (AVERAGE_END_WEIGHT if AVERAGE_SIDES * abs(shift) == factor else 1.0)
        * jnp.take(intensity, centres + shift, axis=axis, mode="wrap")
        for shift in range(-half, half + 1)
    )
    return total / factor


def _restricted(intensity, undersampling: int, restriction: str):
    """The window's intensity on the coarse medium's pixels, every undersampling-th of both axes."""
    if restriction == "sampled":
        return intensity[::undersampling, ::undersampling]
    return _averaged(_averaged(intensity, undersampling, 0), undersampling, 1)


def _native_fine_chi_maps(
    coarse: TwoBeamMedium,
    undersampling: int,
    restriction: str,
    fluid: np.ndarray,
    defect: np.ndarray,
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[dict[str, Array], SlabState]:
    """chi_maps of fine intensities by a library method: the solve on the coarse medium, the fine readout.

    The slab of the coarse medium (_undersampled_medium) is solved on both intensities restricted to
    its pixels (_restricted, _native_chi_maps); its packed deviation is interpolated to each fine pixel and
    both lines read out there in one pass of the method's library (slab_fine_chi), as
    _native_fine_chi_map, with the rows bilinear in (I_f, I_d) at the fine intensities.
    n_threads: host threads of the library solves.
    """
    f = undersampling
    _, state = _native_chi_maps(
        coarse,
        _restricted(fluid, f, restriction),
        _restricted(defect, f, restriction),
        initial,
        tolerance,
        method,
        n_threads=n_threads,
    )
    reduced = _window(coarse, method, tolerance, n_threads)
    chi = SLAB_LIBRARIES[method].slab_fine_chi(
        _slab(coarse, method, reduced),
        np.stack((fluid, defect)),
        (f, f),
        _fine_runs(coarse, (f, f)),
        *_slab_tables(coarse, reduced),
        state.deviation,
        n_threads=n_threads,
    )
    # chi_maps hands a host intensity, so every library's chi is on the host
    assert isinstance(chi, np.ndarray)
    return {line: jnp.asarray(chi[r]) for r, line in enumerate(TWO_BEAM_LINES)}, state


def _jax_fine_chi_maps(
    coarse: TwoBeamMedium,
    undersampling: int,
    restriction: str,
    fluid: Array,
    defect: Array,
    initial: SlabState | None,
    tolerance: float,
) -> tuple[dict[str, Array], SlabState]:
    """chi_maps of fine intensities by "jax": the reference of _native_fine_chi_maps.

    Solves as _jax_chi_maps on the intensities restricted to the coarse pixels (_restricted), then forms the fine deviation
    (_fine_deviation) and reads both lines out at the fine intensities. It holds the fine
    deviation, n_velocity n_g f^2 W_x W_y float64, both lines' fine readout rows and gathers of
    len(FINE_STENCIL) = 6 times the deviation.
    """
    f = undersampling
    grid = coarse.grid
    assert isinstance(grid, PlaneGrid)  # _check_undersampling
    _, state = _jax_chi_maps(
        coarse,
        _restricted(fluid, f, restriction),
        _restricted(defect, f, restriction),
        initial,
        tolerance,
    )
    box = box_deviation(coarse, state.deviation)
    deviation = _fine_deviation(coarse, grid, box, (f, f))
    readouts, trace = _fine_grid_tables(coarse.table, fluid, defect)
    thermal = jnp.asarray(coarse.table.thermal)
    return {
        line: _chi(deviation, thermal, readout, trace)
        for line, readout in zip(TWO_BEAM_LINES, readouts, strict=True)
    }, state


def chi_maps(
    medium: TwoBeamMedium,
    fluid_intensity,
    defect_intensity,
    initial: SlabState | None = None,
    tolerance: float = SOLVE_TOLERANCE,
    method: str | None = None,
    undersampling: int = 1,
    restriction: str = "sampled",
    *,
    n_threads: int = native.N_THREADS,
) -> tuple[dict[str, Array], SlabState]:
    """Nonlocal susceptibilities of both lines of one slab for two frozen intensity maps.

    The slow ground block (TwoBeamTable) of each class is transported and pumped by both
    beams; chi of each line is read out with its own row. Method "native" runs the whole
    solve and both readouts in one call of the CPU
    library (alkalichi.native.slab_solve on a slab of two intensity axes, float64), which
    interpolates S, its preconditioner and the readout rows bilinearly in (I_f, I_d) per pixel
    as it goes; "metal" runs the same solve on the Mac GPU in float32 (alkalichi.metal.slab_solve,
    chi_map's "metal" scheme: each class accepted on the GPU or checked and corrected in
    float64 on the host); "cuda" on an NVIDIA GPU (alkalichi.cuda.slab_solve, chi_map's "cuda"
    scheme: each class accepted on the GPU or checked and corrected in float64 there); "jax" is the jitted JAX GMRES (chi_map's "jax"). All solve the same
    system to the same tolerance; "native" and "cuda" on the window alone under chi_map's rule, with
    TWO_BEAM_WINDOW_SIZES and to TWO_BEAM_WINDOW_SHARE of the tolerance.

    With undersampling f > 1 the slab is solved on a grid f times coarser and chi read out on
    the window: the same medium on every f-th point of the window's axes (built on the first
    such call and kept on the medium) is solved on the window's intensities restricted to it
    (restriction: their value at every f-th pixel, or their average about it), and its deviation is interpolated back to each window pixel as
    chi_map's fine readout does (the FINE_STENCIL Lagrange interpolation along x then y,
    through the coarse pixels inside the cell; window pixel u lies at coarse pixel u / f, so
    the last f - 1 of each axis lie past the coarse window's last pixel), both lines read out
    there with the readout rows bilinear in (I_f, I_d) at the window's own intensities. The
    library methods do it in one pass that never stores the window's deviation
    (native.slab_fine_chi; "metal" and "cuda" in float32, as chi_map's); "jax" is the reference
    and holds it. The error is that of interpolating the deviation: keep the coarse pixel at or
    below half the narrowest beam waist (docs/how-to/nonlocal-slab.md, "Read chi out on a
    finer grid").

    Memory: "jax" holds S and its preconditioner (1 - tau S)^-1 for every window pixel
    and class, each n_velocity n_s^2 x 8 B per pixel (n_s = 10 on the Zeeman basis): 0.89 GB
    each on a 256 x 256 window with 17 classes, 28 MB each on a 2048-node radial grid.
    "native" holds the preconditioner per table node, n_velocity n_f n_d n_s^2 x 8 B, the
    state as chi_map's (n_velocity x n_s x P float64 per deviation) and the Krylov basis of
    one class, (TWO_BEAM_KRYLOV_DIMENSION + 1) n_s P float32 and 2 n_s P float64. "metal"
    holds the node tables in float32 on the GPU and, per class being solved, chi_map's
    "metal" Krylov basis and transform box; "cuda" the node tables in float64 on the GPU, its
    state there and, per class, chi_map's "cuda" Krylov basis and transform box.

    Args:
        medium: Precomputed two-beam medium.
        fluid_intensity: I_f on the grid window, W/m^2: (n_x, n_y) on a plane grid, (n,) on a
            radial grid.
        defect_intensity: I_d, the same shape.
        initial: Previous slab's state; None starts from delta = 0. It is extrapolated as in
            chi_map, but at most linearly (TWO_BEAM_HISTORY: the state holds up to 2
            deviations), with the intensity sum of both beams; a state of either method is
            accepted. With undersampling f > 1 it must fit the coarse medium: a state of a
            call with the same f.
        tolerance: Relative residual of the linear solve.
        method: One of METHODS; None picks "metal" from
            TWO_BEAM_METAL_MIN_BOX_PIXELS box pixels at a tolerance above metal.DEVICE_MARGIN
            when the Metal library is built, else "native" on either grid when the extension is
            built (and the intensities are not JAX tracers), else "jax"; a picked "metal"
            that finds no device memory (METAL_RETRY_STATUSES) retries on "native". With
            undersampling, the box pixels are the coarse medium's.
        undersampling: f, window pixels per solved pixel along each axis: a whole number >= 1
            that divides both window sizes; f > 1 needs a plane grid. 1 solves on the window.
        restriction: One of RESTRICTIONS, how an undersampled solve takes the window's
            intensities: "sampled" at every f-th pixel; "averaged" over the pixels within
            f / 2 of it along each axis (those at f / 2 at half weight), periodic in the
            window. The readout uses the window's own intensities with either. "averaged"
            keeps a beam about one coarse pixel wide on its place through a propagation
            (docs/how-to/nonlocal-slab.md); on one slab "sampled" has the lower error. No
            effect at undersampling 1.
        n_threads: Host threads of the library solves (as chi_map); "jax" ignores it.

    Returns:
        Line name ("D2", "D1") mapped to chi on the window, complex (with a library method,
        views of one [2, n_x, n_y] complex128 array in TWO_BEAM_LINES order); and the
        SlabState (box deviation ``(n_velocity, n_s, *box_shape)`` with "jax", packed on the
        cell's pixels ``(n_velocity, n_s, P)`` or, where chi_map's rule solves the window alone,
        on its own ``(n_velocity, n_s - 1, P)`` with a library method), of the coarse medium
        with undersampling f > 1.

    Raises:
        ValueError: If the two maps differ in shape or are not the window's shape; if the
            initial state does not fit the medium (the coarse one with undersampling), or the
            method is unknown, or a library method without its library or with axial
            redistribution; if undersampling is not a whole number >= 1 dividing both window
            sizes, or is above 1 on a radial grid; or restriction is not one of RESTRICTIONS.
        RuntimeError: If GMRES does not reach RESIDUAL_SLACK x tolerance ("cuda", "metal":
            the tolerance itself, after their float32 corrections).
    """
    window_shape = tuple(medium.grid.window_shape())
    if not np.shape(fluid_intensity) == np.shape(defect_intensity) == window_shape:
        raise ValueError(
            f"both intensities must have the window's shape {window_shape}, got "
            f"{np.shape(fluid_intensity)} and {np.shape(defect_intensity)}"
        )
    _check_undersampling(medium, undersampling)
    # a NumPy unsigned integer has no negative shifts (_averaged)
    undersampling = int(undersampling)
    _check_restriction(restriction)
    coarse = (
        medium if undersampling == 1 else _undersampled_medium(medium, undersampling)
    )
    defaulted = method is None
    match method:
        case None:
            traced = isinstance(defect_intensity, Tracer)  # either map traced: "jax"
            method = _default_method(
                coarse, defect_intensity if traced else fluid_intensity, tolerance
            )
        case _ if medium.transport.axial_redistribution and method != "jax":
            raise ValueError(
                f"method {method!r} keeps v_z through collisions; axial_redistribution needs 'jax'"
            )
        case _:
            _check_method(method)
    if method in SLAB_LIBRARIES:
        fluid, defect = (
            np.asarray(_on_host(intensity), dtype=float)
            for intensity in (fluid_intensity, defect_intensity)
        )
        solve = (
            functools.partial(
                _native_chi_maps,
                medium,
                fluid,
                defect,
                initial,
                tolerance,
                n_threads=n_threads,
            )
            if undersampling == 1
            else functools.partial(
                _native_fine_chi_maps,
                coarse,
                undersampling,
                restriction,
                fluid,
                defect,
                initial,
                tolerance,
                n_threads=n_threads,
            )
        )
        return _defaulted(solve, method) if defaulted else solve(method)
    else:
        traced_fluid, traced_defect = (
            jnp.asarray(intensity, dtype=float)
            for intensity in (fluid_intensity, defect_intensity)
        )
        return (
            _jax_chi_maps(medium, traced_fluid, traced_defect, initial, tolerance)
            if undersampling == 1
            else _jax_fine_chi_maps(
                coarse,
                undersampling,
                restriction,
                traced_fluid,
                traced_defect,
                initial,
                tolerance,
            )
        )


class PhotonSide(NamedTuple):
    """The photon solve of a trapped medium: everything of it that does not depend on the slab.

    Attributes:
        trapped: The TrappedTable; its table is the medium's.
        cell_radius: Wall radius R, m.
        pixels: Radius of each window pixel of the medium's grid, m: (n,) on a radial grid,
            (Wx, Wy) on a plane grid. The slab tables' second intensity axis.
        radius: Photon-grid nodes r_k, m, _photon_radii(photon_nodes, R), (n_k,).
        nodes: Second node axis of the slab tables: 0, then radius, (n_k + 1,); node 0
            takes the rates of r_1 (interpolation_weights is linear on [0, r_1]).
        absorption: Absorption k_F(nu) of each component (trapping.component_spectra), 1/m.
        emission: Voigt emission weights of each component (trapping.voigt_emission).
        chords: S(s) of each component (trapping.chord_table) up to 2 R W / p_th,F, the
            longest bleached flight: b_F = a_F / p_th,F <= W / p_th,F, a_F <= 1 per atom
            in each class and W the sum of the Doppler weights (table.weights; 1 + 1.3e-6
            from 13 uniform classes, 2.821 at 3).
        transfer: q C[G, F]: component_transfer times q = Gamma / (Gamma + Gamma_loc), the
            share of excited atoms that decay before the table's local rate replaces them.
        thermal: Thermal population p_th,F of each ground F, (n_F,).
        redistributed: p = Gamma_self / (Gamma + Gamma_self): the share of the laser
            excitation's emission that self-broadening collisions redistribute onto the
            line; the rest is Rayleigh light at the laser frequency, not trapped
            (docs/explanation/radiation-trapping.md, The source).
        annuli: Photon annulus (cylinder_operator's, bounds 0, the midpoints of radius and R)
            of each in-cell pixel, pixels[pixels < R] in order, on a plane grid: the photon
            nodes take their annulus' mean. None on a radial grid, whose nodes interpolate
            linearly in r at the photon nodes.
        loss: Collisional loss of the trapped excitation (_survival); None: no loss.
    """

    trapped: TrappedTable
    cell_radius: float
    pixels: np.ndarray
    radius: np.ndarray
    nodes: np.ndarray
    absorption: tuple[np.ndarray, ...]
    emission: tuple[np.ndarray, ...]
    chords: "tuple[CubicSpline, ...]"
    transfer: np.ndarray
    thermal: np.ndarray
    redistributed: float
    annuli: np.ndarray | None = None
    loss: ExcitationLoss | None = None


class TrappingClosure(NamedTuple):
    """The closed trapping rates of one slab and what the closure took.

    Attributes:
        rates: R_F on the photon nodes, s^-1, (n_F, n_k); the next slab's start.
        bleach: Absorption scale b_F = a_F / p_th,F on the photon nodes, (n_F, n_k).
        residual: Largest |ln Phi_F(R) - ln R_F| over F and photon nodes at rates.
        evaluations: Closure evaluations (one slab solve and one photon side each) on the
            medium's grid, the n_F of each _local_jacobian among them.
        slab_seconds: Wall time of the slab tables and solves, s.
        photon_seconds: Wall time of the photon sides, s.
        jacobian: d(ln Phi - ln R) / d ln R at rates, flattened (n_F n_k, n_F n_k):
            `_local_jacobian`, then projected Broyden updates (`_updated`); the next slab's start.
        steps: The steps in ln R whose residual changes jacobian reproduces, oldest first,
            (n_kept, n_F n_k); the next slab's start.
        drift: ln R of this slab minus that of the slab it started from, (n_F, n_k); 0 on a
            slab started cold (_closure_start). The next slab starts from ln R + drift.
    """

    rates: np.ndarray
    bleach: np.ndarray
    residual: float
    evaluations: int
    slab_seconds: float
    photon_seconds: float
    jacobian: np.ndarray
    steps: np.ndarray
    drift: np.ndarray


class _Secant(NamedTuple):
    """The closure's Jacobian d(ln Phi - ln R) / d ln R, (n, n), and the steps in ln R whose residual changes it reproduces, oldest first, (n_kept, n); n = n_F n_k."""

    jacobian: np.ndarray
    steps: np.ndarray


class _Evaluation(NamedTuple):
    """One closure evaluation at unknowns x = ln R: chi, slab state, the photon side's R, d, a and P (_photon_rates), Phi(R) and the bleach."""

    unknowns: np.ndarray
    chi: Array
    state: SlabState
    sources: Sequence[np.ndarray]
    rates: np.ndarray
    bleach: np.ndarray


@dataclass
class _Closure:
    """Mutable record of a slab's closure: its inputs, its latest evaluation and its counters."""

    medium: NonlocalMedium
    photon: PhotonSide
    intensity: np.ndarray
    initial: SlabState | None
    tolerance: float
    method: str
    n_threads: int = native.N_THREADS
    slab_share: float = TRAPPING_SLAB_SHARE
    last: _Evaluation | None = None
    evaluations: int = 0
    slab_seconds: float = 0.0
    photon_seconds: float = 0.0

    def evaluate(self, unknowns: np.ndarray) -> _Evaluation:
        """The _closure_evaluation at the unknowns, kept as the latest."""
        self.last = _closure_evaluation(self, np.asarray(unknowns, dtype=float))
        return self.last

    def residual(self, unknowns: np.ndarray) -> np.ndarray:
        """The _log_gap of the evaluation at the unknowns."""
        return _log_gap(self.evaluate(unknowns))

    def tighten(self, worst: float) -> None:
        """Lower the slab share by TRAPPING_SHARE_STEP, down to TRAPPING_SLAB_SHARE_MIN.

        Raises:
            RuntimeError: If it is there already; worst is the residual the message gives.
        """
        if self.slab_share <= TRAPPING_SLAB_SHARE_MIN:
            raise RuntimeError(
                f"trapping closure: no step lowers the residual {worst:.3e} "
                f"({self.evaluations} evaluations, slab tolerance "
                f"{self.slab_share * self.tolerance:.0e})"
            )
        self.slab_share = max(
            TRAPPING_SLAB_SHARE_MIN, TRAPPING_SHARE_STEP * self.slab_share
        )


def _photon_side(
    trapped: TrappedTable,
    photon_nodes: int,
    grid: PlaneGrid | RadialGrid,
    cell_radius: float,
    spectra=None,
) -> PhotonSide:
    """The PhotonSide of a TrappedTable on photon_nodes annuli of the cell.

    Args:
        trapped: The TrappedTable.
        photon_nodes: Photon-grid nodes.
        grid: The medium's grid (_check_trapped).
        cell_radius: Wall radius R, m, finite.
        spectra: Component spectra (trapping.component_spectra), ascending F; None computes
            them on the hyperfine basis of the table's isotope and line at its temperature,
            at the rates of the table (trapped.collision).

    Returns:
        The PhotonSide.

    Raises:
        ValueError: If a photon annulus of a plane grid holds no pixel (_annuli).
    """
    table = trapped.table
    basis = build_basis(table.isotope, (table.line,), "hyperfine")
    rates = trapped.collision
    if spectra is None:
        sup = build_superoperators(basis)
        spectra = trapping.component_spectra(basis, sup, table.line, rates)
    thermal = ground_projectors(basis).diagonal(axis1=1, axis2=2) @ np.asarray(
        basis.rho_thermal
    )
    emission = tuple(trapping.voigt_emission(spectrum) for spectrum in spectra)
    radius = _photon_radii(photon_nodes, cell_radius)
    pixels, annuli = _photon_pixels(grid, radius, cell_radius)
    decay_rate = trapped.decay_rate
    reach = 2 * cell_radius * float(np.sum(table.weights))
    return PhotonSide(
        trapped=trapped,
        cell_radius=cell_radius,
        pixels=pixels,
        radius=radius,
        nodes=np.concatenate([[0.0], radius]),
        absorption=tuple(spectrum.absorption for spectrum in spectra),
        emission=emission,
        chords=tuple(
            trapping.chord_table(reach / p, spectrum.absorption, weights)
            for spectrum, weights, p in zip(spectra, emission, thermal, strict=True)
        ),
        transfer=decay_rate
        / (decay_rate + table.local_rate)
        * component_transfer(basis, table.line),
        thermal=thermal,
        redistributed=float(
            redistributed_share(decay_rate, float(rates.self_broadening))
        ),
        annuli=annuli,
    )


def _photon_pixels(
    grid: PlaneGrid | RadialGrid, radius: np.ndarray, cell_radius: float
) -> tuple[np.ndarray, np.ndarray | None]:
    """PhotonSide.pixels and .annuli of a grid: its window pixels' radii and, on a plane grid, their photon annuli.

    Raises:
        ValueError: If a photon annulus of a plane grid holds no pixel (_annuli).
    """
    pixels = _window_radius(grid)
    if isinstance(grid, RadialGrid):
        return pixels, None
    else:
        return pixels, _annuli(pixels[pixels < cell_radius], radius, cell_radius)


def _photon_radii(count: int, cell_radius: float) -> np.ndarray:
    """Photon-node radii r_k = R sinh(a u_k) / sinh(a), u_k = (k + 1/2) / K, graded toward the axis.

    a = TRAPPING_NODE_STRETCH. The annuli (bounds 0, the midpoints, R) are narrowest on the
    axis, where the beam makes the excitation vary and the flat annuli of cylinder_operator
    err to first order in their width.

    Args:
        count: Photon nodes K.
        cell_radius: Wall radius R, m.

    Returns:
        r_k, m, strictly increasing in (0, R), (K,).
    """
    u = (np.arange(count) + TRAPPING_NODE_MIDPOINT) / count
    return (
        cell_radius
        * np.sinh(TRAPPING_NODE_STRETCH * u)
        / np.sinh(TRAPPING_NODE_STRETCH)
    )


def _annuli(pixels: np.ndarray, radius: np.ndarray, cell_radius: float) -> np.ndarray:
    """The photon annulus of each in-cell pixel radius: bounds 0, the midpoints of radius, R.

    Raises:
        ValueError: If an annulus holds no pixel (the grid too coarse for the photon nodes).
    """
    annuli = np.searchsorted((radius[1:] + radius[:-1]) / 2, pixels, side="right")
    counts = np.bincount(annuli, minlength=radius.size)
    if not np.all(counts):
        raise ValueError(
            f"photon annuli {np.flatnonzero(counts == 0).tolist()} of the plane grid hold no "
            f"pixel: use fewer photon_nodes than {radius.size} or a finer grid"
        )
    else:
        return annuli


def _check_trapped(
    grid: PlaneGrid | RadialGrid, table: PumpingTable, transport: Transport, trapped
) -> None:
    """Raise ValueError unless a trapped medium is on trapped.table, of a finite cell, which a plane window holds.

    The photon side reads the slab on the window only: a cell pixel off it would emit nothing.
    """
    radius = grid.radius()
    inside = radius < transport.cell_radius
    window = crop(inside, grid.window_shape(), tuple(grid.offset))
    if table is not trapped.table:
        raise ValueError("a trapped medium needs table = trapping.table")
    elif not math.isfinite(transport.cell_radius):
        raise ValueError("a trapped medium needs a finite cell radius")
    elif np.count_nonzero(window) != np.count_nonzero(inside):
        raise ValueError(
            f"a trapped medium's window must hold the cell: {np.count_nonzero(inside)} cell "
            f"pixels, {np.count_nonzero(window)} of them on the window"
        )


def _axis_rates(rates: np.ndarray) -> np.ndarray:
    """Rates on the photon nodes (n_F, n_k) -> on the slab tables' axis 0, r_1, ..., r_k: (n_F, n_k + 1)."""
    return np.concatenate([rates[:, :1], rates], axis=1)


def _trapped_jax_solve(
    medium: NonlocalMedium,
    defect: tuple[np.ndarray, np.ndarray],
    intensity: np.ndarray,
    tables: tuple,
    initial: SlabState | None,
    tolerance: float,
) -> tuple[Array, SlabState]:
    """The chi and state of the slab of tables on a radius axis (trapped_slice, contract_transfer) by the JAX GMRES (_jax_state).

    The pixel radius is the second node axis (_two_beam_slab_data): defect is the radius of
    each window pixel and the tables' radius nodes (PhotonSide.pixels and .nodes). The drive
    is taken against S0 = medium.outside, as the library's drive_table.
    """
    pixels, nodes = defect
    grid, table = medium.grid, medium.table
    window_shape = grid.window_shape()
    offset = tuple(grid.offset)
    thermal = jnp.asarray(table.thermal)
    generator, readout, trace = tables
    pixel_generator, (pixel_readout,), pixel_trace, rhs, tau, drive = (
        _two_beam_slab_data(
            (jnp.asarray(intensity), jnp.asarray(pixels)),
            (jnp.asarray(table.intensities), jnp.asarray(nodes)),
            generator,
            (readout,),
            trace,
            thermal,
            medium.convolve,
            medium.mask,
            medium.weight,
            window_shape,
            tuple(grid.box_shape),
            offset,
            medium.outside,
        )
    )
    intensity_sum = _intensity_sum(grid, intensity)
    state = _jax_state(
        medium,
        pixel_generator,
        drive,
        rhs,
        tau,
        initial,
        intensity_sum,
        tolerance,
    )
    window = crop(state.deviation, window_shape, offset)
    return _chi(window, thermal, pixel_readout, pixel_trace), state


def _trapped_slab(
    medium: NonlocalMedium, nodes: np.ndarray, generator: np.ndarray, method: str
) -> int:
    """The radius-axis slab of library method, its S the generator's (trapped_slice, contract_transfer).

    Created on the medium's first closure evaluation (the pixel radius as its defect axis,
    nodes as its nodes) and kept in medium.slabs by ("trapped", method), a medium closing
    either the trapping or the excitation transfer; each later evaluation replaces its S
    (slab_set_tables), as a slab created with it.
    """
    library = SLAB_LIBRARIES[method]
    key = ("trapped", method)
    if key in medium.slabs:
        library.slab_set_tables(medium.slabs[key], generator)
    else:
        _keep_slab(
            medium, key, method, generator, medium.table.intensities, defect_nodes=nodes
        )
    return medium.slabs[key]


def _trapped_library_solve(
    medium: NonlocalMedium,
    defect: tuple[np.ndarray, np.ndarray],
    intensity: np.ndarray,
    tables: tuple,
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[Array, SlabState]:
    """The chi and state of the slab of the tables by ak_slab_solve of library method (_trapped_slab); defect as _trapped_jax_solve's.

    n_threads: host threads of the slab solve.
    """
    pixels, nodes = defect
    generator, readout, trace = (np.asarray(t) for t in tables)
    problem = _LibraryProblem(
        intensity=np.stack((intensity, pixels)),
        thermal=medium.table.thermal,
        readout=readout,
        trace=trace,
        tolerance=tolerance,
        krylov_dimension=KRYLOV_DIMENSION,
        max_restarts=MAX_RESTARTS,
    )
    chi, state = _library_solve(
        medium,
        problem,
        initial,
        _intensity_sum(medium.grid, intensity),
        method,
        _trapped_slab(medium, nodes, generator, method),
        n_threads=n_threads,
    )
    return jnp.asarray(chi), state


def _photon_values(
    medium: NonlocalMedium,
    photon: PhotonSide,
    contracted: tuple,
    trace: Array,
    populations: np.ndarray,
    intensity: np.ndarray,
    radius: np.ndarray,
) -> list[np.ndarray]:
    """Per-pixel sum_v (rows_v,F . F_v) / (trace_v . F_v) of each contracted row set, each (n_F, n).

    Args:
        medium: The trapped medium.
        photon: Its PhotonSide.
        contracted: Row sets at the slab's rates (_contracted), each (count, n_k + 1, n_v, n_F, n_g).
        trace: Trace rows of the slab tables (trapped_slice), (n_nodes, n_k + 1, n_v, n_g).
        populations: F = p_th + delta on the pixels, (n_v, n_g, n).
        intensity: I on the pixels, W/m^2, (n,).
        radius: Radius of the pixels, m, (n,).

    Returns:
        The values of each row set, (n_F, n).
    """
    values = _pixel_values(
        contracted,
        trace,
        medium.table.intensities,
        photon.trapped.intensities,
        photon.nodes,
        populations,
        intensity,
        radius,
    )
    return list(np.asarray(values))


@jax.jit
def _pixel_values(
    contracted: tuple[Array, ...],
    trace: Array,
    intensities: Array,
    coarse_intensities: Array,
    nodes: Array,
    populations: Array,
    intensity: Array,
    radius: Array,
) -> Array:
    """Compute _photon_values' arrays in one jitted pass (eager, its gathers and einsums ran 6x slower).

    Args:
        contracted: Row sets (count, n_k + 1, n_v, n_F, n_g) each, on coarse_intensities.
        trace: Trace rows on intensities, (n_nodes, n_k + 1, n_v, n_g).
        intensities: Slab-table intensities, W/m^2 (medium.table.intensities).
        coarse_intensities: TrappedTable intensities, W/m^2.
        nodes: Radius nodes of the tables, m (PhotonSide.nodes).
        populations: F on the pixels, (n_v, n_g, n).
        intensity: I on the pixels, W/m^2, (n,).
        radius: Radius of the pixels, m, (n,).

    Returns:
        The values of each row set, (count, n_F, n).
    """
    radius_weights = interpolation_weights(nodes, radius)
    pixel_trace = interpolate_grid(
        trace, interpolation_weights(intensities, intensity), radius_weights
    )
    coarse = (interpolation_weights(coarse_intensities, intensity), radius_weights)
    denominator = jnp.einsum("pvg,vgp->pv", pixel_trace, populations)
    return jnp.stack(
        [
            jnp.sum(
                jnp.einsum(
                    "pvfg,vgp->pvf", interpolate_grid(rows, *coarse), populations
                )
                / denominator[..., None],
                axis=1,
            ).T
            for rows in contracted
        ]
    )


def _on_photon_nodes(
    photon: PhotonSide, radius: np.ndarray, values: np.ndarray
) -> np.ndarray:
    """In-cell pixel values (n_F, n) at the photon nodes: their annulus' mean (plane grid), else linear in r."""
    if photon.annuli is None:
        return np.array([np.interp(photon.radius, radius, v) for v in values])
    else:
        count = photon.radius.size
        pixels = np.bincount(photon.annuli, minlength=count)
        return np.array([np.bincount(photon.annuli, v, count) / pixels for v in values])


def _contracted_rows(
    photon: PhotonSide, rates: np.ndarray, rows: tuple[np.ndarray, ...]
) -> tuple[Array, ...]:
    """TrappedTable row sets at the photon-node rates (_contracted on the slab tables' radius axis), each (n_c, n_k + 1, n_v, n_F, n_g)."""
    trapped = photon.trapped
    first, second = (
        trapping_weights(trapped.rates, r, trapped.decay_rate)
        for r in _axis_rates(rates)
    )
    return tuple(_contracted(row, first, second) for row in rows)


def _node_values(
    medium: NonlocalMedium,
    photon: PhotonSide,
    intensity: np.ndarray,
    evaluation: tuple,
    contracted: tuple[Array, ...],
) -> list[np.ndarray]:
    """Values (n_F, n_k) of contracted row sets (_contracted_rows) on the photon nodes.

    The in-cell pixels are taken TRAPPING_PIXEL_CHUNK at a time (_photon_values), then
    brought to the photon nodes (_on_photon_nodes).

    Args:
        medium: The trapped medium.
        photon: Its PhotonSide.
        intensity: I on the window, W/m^2, of photon.pixels' shape.
        evaluation: The slab's deviation and its tables (trapped_slice).
        contracted: The row sets, each (n_c, n_k + 1, n_v, n_F, n_g).
    """
    grid = medium.grid
    deviation, tables = evaluation
    window = crop(
        box_deviation(medium, deviation),
        grid.window_shape(),
        tuple(grid.offset),
    )
    inside = photon.pixels < photon.cell_radius
    populations = (
        np.asarray(window)[..., inside]
        + np.asarray(medium.table.thermal)[None, :, None]
    )
    intensity, radius = np.asarray(intensity)[inside], photon.pixels[inside]
    chunks = [
        _photon_values(
            medium,
            photon,
            contracted,
            tables[2],
            populations[..., start : start + TRAPPING_PIXEL_CHUNK],
            intensity[start : start + TRAPPING_PIXEL_CHUNK],
            radius[start : start + TRAPPING_PIXEL_CHUNK],
        )
        for start in range(0, radius.size, TRAPPING_PIXEL_CHUNK)
    ]
    return [
        _on_photon_nodes(photon, radius, np.concatenate(values, axis=1))
        for values in zip(*chunks, strict=True)
    ]


def _survival(photon: PhotonSide, decay: np.ndarray) -> np.ndarray | None:
    """Share w of the excited atoms on the photon nodes that emit instead of losing their excitation.

    w = 1 / (1 + lambda(n) / (Gamma + Gamma_loc)), lambda = excitation_loss_rate at the slab's
    excited fraction n = sum_F d_F: an excited atom decays at Gamma, is replaced at the
    table's local rate, or loses its excitation at lambda. n is the slab's, solved without
    the loss: lambda / Gamma is 4e-3 on the axis of the working point, so the loss enters
    through the photon solve, where it acts at every scattering.

    Args:
        photon: The PhotonSide.
        decay: Emission d_F per atom in units of Gamma on the photon nodes, (n_F, n_k).

    Returns:
        w, (n_k,); None if the photon side has no loss.
    """
    if photon.loss is None:
        return None
    rate = excitation_loss_rate(photon.loss, decay.sum(axis=0))
    trapped = photon.trapped
    return 1 / (1 + rate / (trapped.decay_rate + trapped.table.local_rate))


def _photon_rates(
    photon: PhotonSide,
    rates: np.ndarray,
    decay: np.ndarray,
    uptake: np.ndarray,
    pumped: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Phi(R): the rates at which the slab's emission would be absorbed again, and the bleach b_F.

    b_F = a_F / p_th,F bleaches each component's operator. Each F emits
    e = w (p d_L + T^T R a / Gamma) per atom: d_L = d - T^T P / Gamma is the laser's own emission,
    the slab's (d_F, decay rows: its excited atoms, laser and trapping excited, decaying into F)
    less the trapping excitation's, p = photon.redistributed the share of it that
    self-broadening redistributes onto the line (the rest is untrapped Rayleigh light),
    T^T R a / Gamma the light absorbed at the rates R and emitted again, all on the line, T = q C
    the transfer and w the survival (_survival; 1 without photon.loss). The rates are closed
    where this light, absorbed (trapped_rates: g = Gamma M e / a), gives back R.

    g itself is a poor iterate: in a thick vapour nearly all of it is re-emitted trapping light,
    which answers R at once, so that g - R says little on how far R is. ln Phi sums those
    re-emissions: with G the gain of ln g in ln R through one of them (rescattering_gain),
    ln Phi = ln R + (1 - G)^-1 ln(g / R). Phi has the fixed point of g and is positive whatever
    the iterate. The gain takes at most the share d / (T^T R a / Gamma) of the re-emission, which
    an iterate far above the closed rates passes.

    P is the uptake rows weighted by the rate of their table node (pumped), so that it takes the
    interpolation of the decay rows it is subtracted from. It is not R a, R at the photon node
    times a's annulus mean: d - T^T R a / Gamma can be negative where the laser's emission is small.

    At R = 0 there is no logarithm: Phi(0) is the laser's emission alone with every re-emission
    summed (component_holstein_solve of the sources p T^-T d).

    Args:
        photon: The PhotonSide.
        rates: R_F on the photon nodes, s^-1, (n_F, n_k): all positive, or all 0.
        decay: Emission d_F per atom in units of Gamma on the photon nodes, (n_F, n_k).
        uptake: Net uptake a_F per atom on the photon nodes, (n_F, n_k).
        pumped: P_F, the trapping uptake per atom on the photon nodes, s^-1, (n_F, n_k).

    Returns:
        Phi(R) and b_F, each (n_F, n_k). Phi is nan everywhere if a bleach is not positive: the
        atoms there would amplify the trapped light.
    """
    bleach = uptake / photon.thermal[:, None]
    if np.all(rates == 0) and np.all(bleach > 0):
        return _laser_rates(photon, decay, bleach), bleach
    gap, gain = _photon_gap(photon, rates, decay, uptake, pumped)
    growth = np.linalg.solve(np.eye(rates.size) - gain, gap)
    return rates * np.exp(growth.reshape(rates.shape)), bleach


def _laser_rates(
    photon: PhotonSide, decay: np.ndarray, bleach: np.ndarray
) -> np.ndarray:
    """Phi(0) of _photon_rates from the emission d_F and the bleach b_F at R = 0, (n_F, n_k) each."""
    operators = _photon_operators(photon, bleach)
    sources = photon.redistributed * np.linalg.solve(photon.transfer.T, decay)
    excitation = trapping.component_holstein_solve(
        operators, sources, photon.transfer, _survival(photon, decay)
    )
    return trapping.trapped_rates(
        operators, excitation, bleach, photon.thermal, photon.trapped.decay_rate
    )


def _photon_operators(
    photon: PhotonSide, bleach: np.ndarray
) -> list[trapping.CylinderOperator]:
    """The collision probabilities of each component at the bleach b_F > 0, (n_F, n_k)."""
    return [
        trapping.cylinder_operator(
            photon.radius, photon.cell_radius, k, e, b, table=chords
        )
        for k, e, b, chords in zip(
            photon.absorption, photon.emission, bleach, photon.chords, strict=True
        )
    ]


def _photon_gap(
    photon: PhotonSide,
    rates: np.ndarray,
    decay: np.ndarray,
    uptake: np.ndarray,
    pumped: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """ln(g / R), (n_F n_k,), and the gain G of _photon_rates, (n_F n_k, n_F n_k), at its arguments, R > 0.

    Both are nan if a bleach is not positive.
    """
    decay_rate, thermal = photon.trapped.decay_rate, photon.thermal
    bleach = uptake / thermal[:, None]
    if np.any(bleach <= 0):
        return np.full(rates.size, np.nan), np.full((rates.size, rates.size), np.nan)
    operators = _photon_operators(photon, bleach)
    survival = _survival(photon, decay)
    emitting = np.ones(photon.radius.size) if survival is None else survival
    laser = decay - photon.transfer.T @ pumped / decay_rate
    absorbed = rates * uptake
    rescattered = photon.transfer.T @ absorbed / decay_rate
    emission = emitting * (photon.redistributed * laser + rescattered)
    gross = trapping.trapped_rates(operators, emission, bleach, thermal, decay_rate)
    gain = trapping.rescattering_gain(
        operators,
        photon.transfer,
        absorbed,
        emitting * np.minimum(1.0, decay / rescattered),
        gross * uptake,
    )
    return np.log(gross / rates).ravel(), gain


def _closure_evaluation(closure: _Closure, unknowns: np.ndarray) -> _Evaluation:
    """One evaluation: the slab at R = exp(unknowns), warm from the latest, and its photon side."""
    medium, photon = closure.medium, closure.photon
    rates = np.exp(unknowns).reshape(photon.thermal.size, -1)
    start = (
        closure.initial
        if closure.last is None
        else SlabState(closure.last.state.deviation, closure.last.state.residual)
    )
    clock = time.perf_counter()
    generator, readout, trace, _ = trapped_slice(photon.trapped, _axis_rates(rates))
    tables = (generator, readout, trace)
    arguments = (
        medium,
        (photon.pixels, photon.nodes),
        closure.intensity,
        tables,
        start,
        closure.slab_share * closure.tolerance,
    )
    match closure.method:
        case "jax":
            chi, state = _trapped_jax_solve(*arguments)
        case method:
            chi, state = _trapped_library_solve(
                *arguments, method, n_threads=closure.n_threads
            )
    middle = time.perf_counter()
    decay, uptake = _contracted_rows(
        photon, rates, (photon.trapped.decay, photon.trapped.uptake)
    )
    pumped = uptake * _axis_rates(rates).T[None, :, None, :, None]
    sources = (
        rates,
        *_node_values(
            medium,
            photon,
            closure.intensity,
            (state.deviation, tables),
            (decay, uptake, pumped),
        ),
    )
    gross, bleach = _photon_rates(photon, *sources)
    closure.evaluations += 1
    closure.slab_seconds += middle - clock
    closure.photon_seconds += time.perf_counter() - middle
    return _Evaluation(unknowns, chi, state, sources, gross, bleach)


def _closed_start(
    initial: SlabState | None, shape: tuple[int, ...]
) -> TrappingClosure | None:
    """The initial state's TrappingClosure if its rates have shape and are all positive (a lit slab), else None.

    A state on other photon nodes starts cold.
    """
    if (
        initial is None
        or initial.trapping is None
        or initial.trapping.rates.shape != shape
    ):
        return None
    else:
        return initial.trapping if np.all(initial.trapping.rates > 0) else None


def _closure_start(closure: _Closure) -> tuple[_Evaluation, _Secant | None]:
    """The evaluation the closure starts from, its latest, and the Jacobian there if one is known.

    The initial state's closed rates start at ln R + drift (linear in the slab index) with their
    Jacobian and kept steps. Without them, or where they lie above rate_max or leave a residual above
    TRAPPING_CURVED_RESIDUAL or a nan Phi, the start is ln Phi(0). The returned Jacobian None means
    a cold start. Phi(0) is one evaluation at R = 0; where it is 0 everywhere, as without light
    (always then, whatever the initial state), that evaluation, at ln R = -inf, is the start.

    Raises:
        RuntimeError: If Phi(0) is positive on some photon nodes and not on others, or Phi is nan at
            ln Phi(0).
    """
    closed = _closed_start(
        closure.initial,
        (closure.photon.thermal.size, closure.photon.radius.size),
    )
    rate_max = closure.photon.trapped.rate_max
    if closed is not None and np.any(closure.intensity > 0):
        start = (np.log(closed.rates) + closed.drift).ravel()
        if not _above_rate_max(rate_max, start):
            warm = closure.evaluate(start)
            if (
                np.max(np.abs(_log_gap(warm))) <= TRAPPING_CURVED_RESIDUAL
            ):  # False on a nan
                return warm, _Secant(closed.jacobian, closed.steps)
    size = closure.photon.thermal.size * closure.photon.radius.size
    dark = closure.evaluate(np.full(size, -np.inf))
    gross = dark.rates.ravel()
    if np.all(gross == 0):
        return dark, None
    if not np.all(gross > 0):
        raise RuntimeError(
            "trapping closure: Phi(0) is not positive on "
            f"{np.count_nonzero(~(gross > 0))} of {gross.size} photon-node rates"
        )
    cold = closure.evaluate(_below_rate_max(rate_max, np.log(gross)))
    if not np.all(np.isfinite(_log_gap(cold))):
        raise RuntimeError(
            "trapping closure: the atoms amplify the trapped light at the start rates"
        )
    return cold, None


def _below_rate_max(rate_max: float, start: np.ndarray) -> np.ndarray:
    """The start ln R, scaled down where any rate is above rate_max: its largest to TRAPPING_BACKTRACK of it."""
    if _above_rate_max(rate_max, start):
        return start + np.log(TRAPPING_BACKTRACK * rate_max) - np.max(start)
    else:
        return start


def _local_jacobian(closure: _Closure) -> np.ndarray:
    """d(ln Phi - ln R) / d ln R at the latest evaluation, each node's atoms answering the rates of that node alone.

    n_F slab solves, each with ln R_F lowered by TRAPPING_RESPONSE_SHIFT on every node of one F, give the slopes
    of the photon side's sources (R among them) in ln R_F at each node; the photon side alone is then
    differenced, one node at a time. ln Phi = ln R + y with (1 - G) y = ln(g / R) = h (_photon_rates), so
    that a step changes y by (1 - G)^-1 (dh + dG y) to first order: one solve for all the nodes at once.
    The transport of the atoms between nodes is left out: Broyden's updates learn it
    (_closed_unknowns). The latest evaluation stays the one it was.

    Returns:
        The Jacobian, flattened (n_F n_k, n_F n_k).
    """
    at = closure.last
    if at is None:
        raise RuntimeError("trapping closure: no evaluation to differentiate")
    count, size = at.rates.shape
    slopes = []
    for shifted in range(count):
        shift = np.zeros((count, size))
        shift[shifted] = -TRAPPING_RESPONSE_SHIFT
        moved = closure.evaluate(at.unknowns + shift.ravel())
        slopes.append(
            [
                (base - new) / TRAPPING_RESPONSE_SHIFT
                for base, new in zip(at.sources, moved.sources, strict=True)
            ]
        )
    closure.last = at
    clock = time.perf_counter()
    gap, gain = _photon_gap(closure.photon, *at.sources)
    system = np.eye(count * size) - gain
    growth = np.linalg.solve(system, gap)
    logs, changes = [], []
    for slope in slopes:
        for node in range(size):
            moved = _moved_sources(at.sources, slope, node)
            new_gap, new_gain = _photon_gap(closure.photon, *moved)
            logs.append(np.log(moved[0] / at.sources[0]).ravel())
            changes.append(new_gap - gap + ((new_gain - gain) * growth).sum(axis=1))
    columns = np.stack(logs, axis=1) + np.linalg.solve(
        system, np.stack(changes, axis=1)
    )
    closure.photon_seconds += time.perf_counter() - clock
    return columns / TRAPPING_JACOBIAN_STEP - np.eye(count * size)


def _moved_sources(
    sources: Sequence[np.ndarray], slopes: Sequence[np.ndarray], node: int
) -> list[np.ndarray]:
    """The photon sources after a step TRAPPING_JACOBIAN_STEP along their slopes at one node, (n_F, n_k) each."""
    moved = [values.copy() for values in sources]
    for values, slope in zip(moved, slopes, strict=True):
        values[:, node] += TRAPPING_JACOBIAN_STEP * slope[:, node]
    return moved


def _closed_unknowns(
    closure: _Closure,
    unknowns: np.ndarray,
    residual: np.ndarray,
    secant: _Secant | None,
) -> tuple[np.ndarray, _Secant]:
    """Quasi-Newton iteration of the closure from ln R and its residual, the latest evaluation; the last one is at the result.

    The Jacobian is the given one (the previous slab's), else _local_jacobian; each step (_descended)
    updates it (_updated). It is built again after a slow step far from the solution
    (TRAPPING_SLOW_STEP, TRAPPING_CURVED_RESIDUAL), and where no step lowers the residual. There,
    if the Jacobian is new or the residual is of the size of the slab solve's error
    (TRAPPING_NOISE_RESIDUAL), the slab solves are also tightened (_Closure.tighten).

    Returns:
        The closed ln R, and the Jacobian with its kept steps.

    Raises:
        RuntimeError: If the closed rates lie above the table's rate_max, no step lowers the residual at
            the smallest slab share, or max |residual| stays above the closure's tolerance after
            TRAPPING_CLOSURE_ITERATIONS steps.
    """
    fresh = secant is None
    if secant is None:
        secant = _fresh_secant(closure)
    for _ in range(TRAPPING_CLOSURE_ITERATIONS):
        worst = float(np.max(np.abs(residual)))
        if worst <= closure.tolerance:
            return unknowns, secant
        step, new = _descended(
            closure, unknowns, residual, -np.linalg.solve(secant.jacobian, residual)
        )
        if new is None:
            if fresh:
                _check_ceiling(closure.photon.trapped.rate_max, unknowns + step, worst)
            if fresh or worst < TRAPPING_NOISE_RESIDUAL * closure.tolerance:
                closure.tighten(worst)
            residual = closure.residual(unknowns)
            stale = not fresh and np.max(np.abs(residual)) > closure.tolerance
        else:
            slow = np.linalg.norm(new) > TRAPPING_SLOW_STEP * np.linalg.norm(residual)
            stale = slow and np.max(np.abs(new)) > TRAPPING_CURVED_RESIDUAL
            secant = _updated(secant, step, new - residual)
            unknowns, residual, fresh = unknowns + step, new, False
        if stale:
            secant, fresh = _fresh_secant(closure), True
    worst = float(np.max(np.abs(residual)))
    if worst <= closure.tolerance:
        return unknowns, secant
    raise RuntimeError(
        f"trapping closure did not converge in {TRAPPING_CLOSURE_ITERATIONS} steps "
        f"({closure.evaluations} evaluations): residual {worst:.3e}"
    )


def _fresh_secant(closure: _Closure) -> _Secant:
    """The _local_jacobian at the latest evaluation, no step kept."""
    jacobian = _local_jacobian(closure)
    return _Secant(jacobian, np.empty((0, jacobian.shape[1])))


def _updated(secant: _Secant, step: np.ndarray, change: np.ndarray) -> _Secant:
    """The Jacobian after a step that changed the residual by change, and the step kept with the others.

    Broyden's rank-one update along the part of the step orthogonal to the newest kept steps, so that
    the Jacobian goes on reproducing the residual changes of those too: Gay and Schnabel's projected
    update (https://doi.org/10.1016/b978-0-12-468660-1.50014-1). The projection stops at the first
    kept step that would leave less than TRAPPING_STEP_SHARE of the step.
    """
    basis, side = np.empty((0, step.size)), step
    for kept in secant.steps[::-1]:
        unit = kept - (basis @ kept) @ basis
        size = np.linalg.norm(unit)
        if size < TRAPPING_STEP_RANK * np.linalg.norm(kept):
            continue
        unit = unit / size
        trial = side - (unit @ side) * unit
        if np.linalg.norm(trial) < TRAPPING_STEP_SHARE * np.linalg.norm(step):
            break
        basis, side = np.vstack((basis, unit)), trial
    missed = change - secant.jacobian @ step
    return _Secant(
        secant.jacobian + np.outer(missed, side) / (side @ step),
        np.vstack((secant.steps, step))[-TRAPPING_STEPS_KEPT:],
    )


def _check_ceiling(rate_max: float, tried: np.ndarray, worst: float) -> None:
    """Raise RuntimeError if the smallest step tried leaves the table: the closed rates are above rate_max.

    worst is the residual the message gives. A nan step (nan Jacobian) says nothing about rate_max.
    """
    if np.all(np.isfinite(tried)) and _above_rate_max(rate_max, tried):
        raise RuntimeError(
            f"trapping closure: the closed rates seem to lie above the trapped table's rate_max {rate_max:.2e} s^-1 "
            f"(residual {worst:.3e} below it): build_trapped_table takes a larger rate_max"
        )


def _above_rate_max(rate_max: float, unknowns: np.ndarray) -> bool:
    """Whether any rate exp(unknowns) is non-finite or above rate_max."""
    with np.errstate(over="ignore"):  # a huge ln R is above rate_max, not an error
        rates = np.exp(unknowns)
    return bool(np.any(~np.isfinite(rates) | (rates > rate_max)))


def _descended(
    closure: _Closure, unknowns: np.ndarray, residual: np.ndarray, step: np.ndarray
) -> tuple[np.ndarray, np.ndarray | None]:
    """The step, capped at TRAPPING_STEP_MAX and shrunk until it lowers the residual's norm, and the residual there.

    A step to rates above rate_max or to a nan Phi shrinks as one that does not lower the norm.

    Returns:
        The last step tried and its residual, the latest evaluation being there; None for the residual if none of
        TRAPPING_BACKTRACKS tries lowers the norm.
    """
    tried = step = step * min(1.0, TRAPPING_STEP_MAX / np.max(np.abs(step)))
    for shrinkings in range(TRAPPING_BACKTRACKS):
        tried = step * TRAPPING_BACKTRACK**shrinkings
        if not _above_rate_max(closure.photon.trapped.rate_max, unknowns + tried):
            new = closure.residual(unknowns + tried)
            if np.linalg.norm(new) < np.linalg.norm(residual):  # False on a nan
                return tried, new
    return tried, None


def _trapped_chi_map(
    medium: NonlocalMedium,
    photon: PhotonSide,
    intensity,
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[Array, SlabState]:
    """chi_map of a trapped medium: the slab's trapping rates closed by the photon solve.

    The unknowns are ln R_F on the photon nodes; each evaluation solves the slab at R (warm
    from the latest evaluation) and the photon side (_photon_rates), the residual being
    ln Phi(R) - ln R. A quasi-Newton iteration (_closed_unknowns) runs from the initial state's
    rates, Jacobian and kept steps, else from Phi(0) and _local_jacobian. The slab solves run at
    TRAPPING_SLAB_SHARE x tolerance, less where the closure needs it (_Closure.tighten); the
    closure runs to tolerance in ln R, and chi and the deviation are those of the returned rates.

    Raises:
        RuntimeError: If the closure does not converge in TRAPPING_CLOSURE_ITERATIONS
            steps or finds no step that lowers its residual, Phi(0) is positive only on
            some photon nodes, the closed rates lie above the table's rate_max, or a slab
            solve does not converge.
    """
    intensity = np.asarray(_on_host(intensity), dtype=float)
    closure = _Closure(medium, photon, intensity, initial, tolerance, method, n_threads)
    start, secant = _closure_start(closure)
    closed = (
        None if secant is None else _closed_start(initial, start.rates.shape)
    )  # None: started cold
    if np.all(
        np.isneginf(start.unknowns)
    ):  # no light: Phi(0) = 0 is closed, and its slab is the last
        size = start.unknowns.size
        unknowns, secant = (
            start.unknowns,
            _Secant(np.zeros((size, size)), np.empty((0, size))),
        )
    else:
        unknowns, secant = _closed_unknowns(
            closure, start.unknowns, _log_gap(start), secant
        )
    last = closure.last
    if last is None or not np.array_equal(last.unknowns, unknowns):
        raise RuntimeError(
            "trapping closure: the last evaluation is not at the closed rates"
        )
    rates = np.exp(unknowns).reshape(last.rates.shape)
    record = TrappingClosure(
        rates,
        last.bleach,
        _gap(last),
        closure.evaluations,
        closure.slab_seconds,
        closure.photon_seconds,
        secant.jacobian,
        secant.steps,
        np.zeros(rates.shape)
        if closed is None
        else np.log(rates) - np.log(closed.rates),
    )
    state = _next_state(
        initial,
        last.state.deviation,
        last.state.residual,
        _intensity_sum(medium.grid, intensity),
        _history_held(medium),
    )
    return last.chi, state._replace(trapping=record)


def _log_gap(evaluation: _Evaluation) -> np.ndarray:
    """The gap ln Phi(R) - ln R of an evaluation, flattened (n_F n_k,); nan where Phi is."""
    return np.log(evaluation.rates).ravel() - evaluation.unknowns


def _gap(evaluation: _Evaluation) -> float:
    """The largest |ln Phi - ln R| of an evaluation (0 where both are 0, no light)."""
    rates = np.exp(evaluation.unknowns).reshape(evaluation.rates.shape)
    dark = (rates == 0) & (evaluation.rates == 0)
    gap = np.log(np.where(dark, 1.0, evaluation.rates)) - np.log(
        np.where(dark, 1.0, rates)
    )
    return float(np.max(np.abs(gap)))


class TransferClosure(NamedTuple):
    """The closed excitation-transfer mean fields of one slab and what the closure took.

    Attributes:
        field: Mean fields mu (partner-level populations) on the closure's nodes, (n, n_levels), per atom of
            the Doppler weights (Rates.transfer_field); the next slab's start.
        radius: Radius of the nodes, m, (n,): every in-cell window pixel in row-major order
            (_transfer_pixel_step; the tests pass a per-node step on chosen nodes). A next slab on
            other nodes starts cold.
        intensity: I on the nodes, W/m^2, (n,): a next slab on the same nodes starts from
            field + mu*(I_next) - mu*(I) + drift (_transfer_start).
        drift: The nonlocal remainder field - mu*(I) of this slab minus that of the slab it
            started from, (n, n_levels); 0 on a slab started cold. The next slab starts from
            field + mu*(I_next) - mu*(I) + drift (_transfer_start); SlabState.restart() zeroes it.
        change: max |mu(slab at field) - field| of the last slab solve.
        iterations: Slab solves of the closure.
        seconds: Wall time of the closure, s.
    """

    field: np.ndarray
    radius: np.ndarray
    intensity: np.ndarray
    drift: np.ndarray
    change: float
    iterations: int
    seconds: float


class _TransferTables(NamedTuple):
    """A transfer table on its term axis, per node [X_i, dX_i/dd_j] (TransferTerms): K = n_levels terms.

    Attributes:
        generator: S, (n_nodes, K, n_velocity, n_g, n_g).
        readouts: chi's readout, then the mean-field rows paired as mu_l + i mu_(l + n_levels / 2),
            (1 + n_levels / 2, n_nodes, K,
            n_velocity, n_g), complex: one slab solve reads chi and mu (as chi, over the trace).
        trace: (n_nodes, K, n_velocity, n_g).
    """

    generator: np.ndarray
    readouts: np.ndarray
    trace: np.ndarray


def _transfer_terms(table: PumpingTable) -> TransferTerms:
    """The table's TransferTerms; ValueError for a table without the excitation transfer."""
    if table.transfer is None:
        raise ValueError(
            "the table has no excitation transfer: build it from collision_rates(..., transfer=True)"
        )
    else:
        return table.transfer


def _tier1_fields(table: PumpingTable, intensity: np.ndarray) -> np.ndarray:
    """mu*(I) of the table (TransferTerms.reference interpolated on its nodes), (n, n_levels)."""
    index, weight = interpolation_weights(table.intensities, intensity)
    reference = _transfer_terms(table).reference
    return np.asarray(interpolate_rows(reference, index, weight))


def _transfer_prior(
    initial: SlabState | None, radius: np.ndarray
) -> TransferClosure | None:
    """The initial state's closure when it closed the same nodes (radius), else None: a cold start."""
    prior = None if initial is None else initial.transfer
    if prior is None or not np.array_equal(prior.radius, radius):
        return None
    else:
        return prior


def _transfer_start(
    table: PumpingTable, prior: TransferClosure | None, intensity: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The closure's first mean fields on its nodes, and those fields without the drift, each (n, n_levels).

    Cold (prior None): mu*(I) of the table, twice. From a prior closure on the same nodes
    (_transfer_prior): moved = prior.field + mu*(I) - mu*(I_prev), the prior field moved by the
    change of the local fixed point, and the start moved + prior.drift: the nonlocal remainder
    mu - mu*(I) extrapolated linearly in the slab index.
    """
    local = _tier1_fields(table, intensity)
    if prior is None:
        return local, local
    else:
        moved = prior.field + local - _tier1_fields(table, prior.intensity)
        return moved + prior.drift, moved


def _anderson(fields: list[np.ndarray], images: list[np.ndarray]) -> np.ndarray:
    """The next closure iterate by type-II Anderson mixing of the latest TRANSFER_ANDERSON_DEPTH + 1 pairs.

    x_{k+1} = g_k - dG gamma, gamma minimising |f_k - dF gamma|, f = g - x; dF and dG hold
    the differences of consecutive pairs (x_k, g_k = mu(slab at x_k)). One pair: g_k.
    """
    held = slice(-(TRANSFER_ANDERSON_DEPTH + 1), None)
    x = np.array([f.ravel() for f in fields[held]])
    g = np.array([i.ravel() for i in images[held]])
    if len(x) == 1:
        return images[-1]
    else:
        residuals = g - x
        gamma = np.linalg.lstsq(
            np.diff(residuals, axis=0).T, residuals[-1], rcond=None
        )[0]
        return (g[-1] - np.diff(g, axis=0).T @ gamma).reshape(images[-1].shape)


def _transfer_tables(medium: NonlocalMedium) -> _TransferTables:
    """The medium's table on its term axis (_TransferTables), kept in medium.slabs by ("tables", "transfer") from the first call."""
    key = ("tables", "transfer")
    if key not in medium.slabs:
        table = medium.table
        terms = _transfer_terms(table)
        half, odd = divmod(terms.reference.shape[-1], 2)
        if odd:
            raise ValueError(
                f"the mean fields pair into complex readouts: need an even number, got {2 * half + 1}"
            )
        rows = terms.rows[..., :half, :] + 1j * terms.rows[..., half:, :]
        readout = np.concatenate([table.readout[:, None], terms.readout], axis=1)
        medium.slabs[key] = _TransferTables(
            np.concatenate([table.generator[:, None], terms.generator], axis=1),
            np.concatenate([readout[None], np.moveaxis(rows, -2, 0)]),
            np.concatenate([table.trace[:, None], terms.trace], axis=1),
        )
    return medium.slabs[key]


def _transfer_slab(medium: NonlocalMedium, method: str) -> int:
    """The term-axis slab of library method, "native", "metal" or "cuda" (_transfer_tables, AK_DEFECT_WEIGHTS) of a medium: created on first use, kept in medium.slabs by ("transfer", method), destroyed with the medium."""
    key = ("transfer", method)
    if key not in medium.slabs:
        _keep_slab(
            medium,
            key,
            method,
            _transfer_tables(medium).generator,
            medium.table.intensities,
            n_base=TRANSFER_BASE_TERMS,
        )
    return medium.slabs[key]


def _transfer_weights(
    table: PumpingTable, intensity: np.ndarray, field: np.ndarray, pixels: np.ndarray
) -> np.ndarray:
    """The term weights of each window pixel at mean fields field on pixels, (2 K, n): a_0, b_0, a_1, ...

    a = (1 - t) (1, d_i) and b = t (1, d_(i+1)), d_i = (mu - mu*_i)[coordinates] at the
    pixel's lower node i of I and weight t (interpolation_weights, the libraries' node lookup):
    the pixel's table is (1 - t) X(I_i, mu) + t X(I_(i+1), mu) of contract_transfer. The
    pixels off `pixels` (out of the cell) take d = 0, X at mu*.

    Args:
        table: The transfer table.
        intensity: I on the window pixels, W/m^2, (n,).
        field: mu on pixels, (len(pixels), n_levels).
        pixels: Indices of the closure's nodes among the window pixels.
    """
    terms = _transfer_terms(table)
    index, weight = (
        np.asarray(a) for a in interpolation_weights(table.intensities, intensity)
    )
    reference = terms.reference.reshape(len(table.intensities), -1)[
        :, terms.coordinates
    ]
    free = field.reshape(len(pixels), -1)[:, terms.coordinates]
    steps = np.zeros((2, intensity.size, len(terms.coordinates)))
    steps[0, pixels] = free - reference[index[pixels]]
    steps[1, pixels] = free - reference[index[pixels] + 1]
    rows = np.concatenate([np.ones((2, intensity.size, 1)), steps], axis=2)
    ends = rows * np.stack([1 - weight, weight])[..., None]  # (2, n, K): a, b
    return np.moveaxis(ends, 0, -1).reshape(intensity.size, -1).T


def _weighted_rows(values, index, weights) -> Array:
    """sum_k a_k values[i, k] + b_k values[i + 1, k] per pixel, values (n_nodes, K, ...), index (*grid), weights (2 K, *grid) -> (*grid, ...)."""
    shape = index.shape + (1,) * (values.ndim - 2)
    return sum(
        weights[2 * k].reshape(shape) * values[index, k]
        + weights[2 * k + 1].reshape(shape) * values[index + 1, k]
        for k in range(values.shape[1])
    )


@functools.partial(
    jax.jit, static_argnames=("window_shape", "box_shape", "offset", "n_base")
)
def _weighted_slab_data(
    intensity,
    weights,
    nodes,
    tables,
    thermal,
    outside,
    convolve,
    mask,
    weight,
    window_shape,
    box_shape,
    offset,
    n_base,
):
    """Per-pixel generator, readouts and trace of a table on a term axis; right-hand side; dwell time; drive.

    As _slab_data, each pixel's table sum_k a_k X[i, k] + b_k X[i + 1, k] (_weighted_rows; the
    libraries' AK_DEFECT_WEIGHTS), tables (generator, readouts, trace) (n_nodes, K, ...) with
    readouts led by a readout axis, weights (2 K, *window). The first n_base terms are bases,
    whose drive is (X - outside) p_th, the rest slopes, X p_th. The dwell time is _slab_data's.
    """
    generator, readouts, trace = tables
    n_grid = len(offset)
    index, _ = interpolation_weights(nodes, intensity)
    node_drive = jnp.concatenate(
        [
            _node_drive(generator[:, :n_base], thermal, outside),
            _node_drive(generator[:, n_base:], thermal, 0.0),
        ],
        axis=1,
    )
    pixel = functools.partial(_weighted_rows, index=index, weights=weights)
    drive = _move_grid_last(pixel(node_drive), n_grid)
    window_mask = crop(mask, window_shape, offset)
    rhs = mask * convolve(embed(window_mask * drive, box_shape, offset))
    tau = _dwell_time(
        embed(window_mask * intensity, box_shape, offset), convolve, weight
    )
    return (
        _move_grid_last(pixel(generator), n_grid),
        _move_grid_last(pixel(jnp.moveaxis(readouts, 0, 2)), n_grid),
        _move_grid_last(pixel(trace), n_grid),
        rhs,
        tau,
        drive,
    )


def _transfer_jax_solve(
    medium: NonlocalMedium,
    intensity: np.ndarray,
    weights: np.ndarray,
    initial: SlabState | None,
    tolerance: float,
) -> tuple[Array, SlabState]:
    """The chis of the transfer readouts (1 + n_levels / 2, *window) and state of a slab at term weights by the JAX GMRES (_weighted_slab_data, _jax_state)."""
    grid = medium.grid
    window_shape = grid.window_shape()
    offset = tuple(grid.offset)
    thermal = jnp.asarray(medium.table.thermal)
    generator, readouts, trace, rhs, tau, drive = _weighted_slab_data(
        jnp.asarray(intensity),
        jnp.asarray(weights),
        jnp.asarray(medium.table.intensities),
        tuple(jnp.asarray(a) for a in _transfer_tables(medium)),
        thermal,
        medium.outside,
        medium.convolve,
        medium.mask,
        medium.weight,
        window_shape,
        tuple(grid.box_shape),
        offset,
        TRANSFER_BASE_TERMS,
    )
    intensity_sum = _intensity_sum(grid, intensity)
    state = _jax_state(
        medium, generator, drive, rhs, tau, initial, intensity_sum, tolerance
    )
    window = crop(state.deviation, window_shape, offset)
    return jnp.stack([_chi(window, thermal, r, trace) for r in readouts]), state


def _transfer_library_solve(
    medium: NonlocalMedium,
    intensity: np.ndarray,
    weights: np.ndarray,
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[np.ndarray, SlabState]:
    """_transfer_jax_solve by library method's ak_slab_solve on the term-axis slab (_transfer_slab), the weights after I on the intensity axis.

    A radial box's padding pixels take I = 0 and the base weight a_0 = 1, so that their base
    weights sum to 1 as AK_DEFECT_WEIGHTS assumes (their chi is dropped).
    n_threads: host threads of the slab solve.
    """
    tables = _transfer_tables(medium)
    fill = np.zeros((1 + weights.shape[0], 1))
    fill[1] = 1.0  # a_0, after I
    problem = _LibraryProblem(
        intensity=np.concatenate([intensity[None], weights]),
        thermal=medium.table.thermal,
        readout=tables.readouts,
        trace=tables.trace,
        tolerance=tolerance,
        krylov_dimension=KRYLOV_DIMENSION,
        max_restarts=MAX_RESTARTS,
    )
    chi, state = _library_solve(
        medium,
        problem,
        initial,
        _intensity_sum(medium.grid, intensity),
        method,
        _transfer_slab(medium, method),
        fill,
        n_threads=n_threads,
    )
    return np.asarray(chi), state


def _transfer_pixel_step(
    medium: NonlocalMedium,
    intensity: np.ndarray,
    field: np.ndarray,
    pixels: np.ndarray,
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[Array, SlabState, np.ndarray]:
    """One slab of the closure with mu per in-cell pixel: chi, the state and mu(slab) on pixels.

    The tables stay; mu sets the term weights (_transfer_weights) of a "native", "metal",
    "cuda" or "jax" solve.
    n_threads: host threads of the slab solve.
    """
    weights = _transfer_weights(medium.table, intensity.ravel(), field, pixels)
    window = weights.reshape(-1, *intensity.shape)
    match method:
        case "jax":
            chi, state = _transfer_jax_solve(
                medium, intensity, window, initial, tolerance
            )
        case library:
            chi, state = _transfer_library_solve(
                medium,
                intensity,
                window,
                initial,
                tolerance,
                library,
                n_threads=n_threads,
            )
    values = np.asarray(chi[1:]).reshape(len(chi) - 1, -1)[:, pixels]
    return (
        jnp.asarray(chi[0]),
        state,
        np.concatenate([values.real.T, values.imag.T], axis=1),
    )


def _transfer_chi_map(
    medium: NonlocalMedium,
    intensity,
    initial: SlabState | None,
    tolerance: float,
    method: str,
    n_threads: int = native.N_THREADS,
) -> tuple[Array, SlabState]:
    """chi_map of a medium whose table has the excitation transfer: mu closed on the slab.

    Every method closes mu on every in-cell window pixel (_transfer_pixel_step), on a plane or
    radial grid. The closure is _transfer_closure's.
    n_threads: host threads of the closure's slab solves.

    Raises:
        RuntimeError: As _transfer_closure.
    """
    grid = medium.grid
    radius = _window_radius(grid).ravel()
    pixels = np.flatnonzero(radius < medium.transport.cell_radius)
    return _transfer_closure(
        medium,
        np.asarray(_on_host(intensity), dtype=float),
        (initial, tolerance),
        method,
        (_transfer_pixel_step, pixels),
        n_threads=n_threads,
    )


def _transfer_closure(
    medium: NonlocalMedium,
    intensity: np.ndarray,
    start: tuple[SlabState | None, float],
    method: str,
    closure: tuple[Callable, np.ndarray],
    n_threads: int = native.N_THREADS,
) -> tuple[Array, SlabState]:
    """The excitation-transfer closure of one slab: mu on the closure's nodes, Anderson-mixed.

    Each iteration solves the slab at mu (closure's step, at TRANSFER_SLAB_SHARE x tolerance,
    warm from the last solve) and reads mu back on the nodes; Anderson mixing (_anderson) takes
    the next mu, until max |mu(slab) - mu| <= TRANSFER_CLOSURE_SHARE x tolerance. The start is
    _transfer_start's; the closed mu's distance from the start without its drift is the next slab's drift (TransferClosure). chi and the deviation are those of the returned mu.

    Args:
        medium: The medium.
        intensity: I on the window, W/m^2.
        start: The initial state (or None) and chi_map's tolerance.
        method: The solve's method.
        closure: The step (_transfer_pixel_step; the tests pass a per-node step) and its
            nodes' indices among the window pixels.
        n_threads: Host threads of the closure's slab solves.

    Raises:
        RuntimeError: If the closure does not converge in TRANSFER_CLOSURE_ITERATIONS slab
            solves, or a slab solve does not converge.
    """
    initial, tolerance = start
    step, pixels = closure
    clock = time.perf_counter()
    grid = medium.grid
    radius = _window_radius(grid).ravel()[pixels]
    local = intensity.ravel()[pixels]
    prior = _transfer_prior(initial, radius)
    field, moved = _transfer_start(medium.table, prior, local)
    solve_start, fields, images = initial, [], []
    for iteration in range(1, TRANSFER_CLOSURE_ITERATIONS + 1):
        chi, state, image = step(
            medium,
            intensity,
            field,
            pixels,
            solve_start,
            TRANSFER_SLAB_SHARE * tolerance,
            method,
            n_threads=n_threads,
        )
        change = float(np.max(np.abs(image - field), initial=0.0))
        if change <= TRANSFER_CLOSURE_SHARE * tolerance:
            drift = np.zeros_like(field) if prior is None else field - moved
            record = TransferClosure(
                field,
                radius,
                local,
                drift,
                change,
                iteration,
                time.perf_counter() - clock,
            )
            closed = _next_state(
                initial,
                state.deviation,
                state.residual,
                _intensity_sum(grid, intensity),
                _history_held(medium),
            )
            return chi, closed._replace(transfer=record)
        else:
            fields.append(field)
            images.append(image)
            field = _anderson(fields, images)
            solve_start = SlabState(state.deviation, state.residual)
    raise RuntimeError(
        f"excitation-transfer closure: max |mu(slab) - mu| = {change:.3g} after "
        f"{TRANSFER_CLOSURE_ITERATIONS} slab solves, above "
        f"{TRANSFER_CLOSURE_SHARE * tolerance:.3g}"
    )
