"""Tier-1 chi of a D2 fluid beam and a D1 defect beam on an (I_f, I_d) grid, and its bicubic lookup.

Build. Both beams are local here (tier 1): each node is the steady state of the two fields at
(I_f, I_d), Doppler-averaged, read out on each line. The interior nodes come from the
native pole method along rays. On a log lattice of equal step in log I on both axes, a
diagonal i - j = const holds Omega_d / Omega_f = const, so L = A + s (cos R_f + sin R_d)
with s = |(Omega_f, Omega_d)|: the one-parameter problem of native.table, one ray per
diagonal. The edges (I_f = 0 or I_d = 0) hold the probe of the undriven line in the state
the other beam prepares, which no pole table gives: they are direct JAX solves.

Table format (TwoBeamChiTable). fluid_intensities (n_f,) and defect_intensities (n_d,),
W/m^2, are lattice_axis: an exact 0, then I_min 10^(k / p), k = 0 .. n - 2, with
p = points_per_decade the same on both axes, the last node the first >= I_max, and at least
MIN_CUBIC_NODES positive nodes. chi[line] is complex128 (n_f, n_d): the total chi of the
line ("D2" of the fluid, "D1" of the defect) at (fluid_intensities[i],
defect_intensities[j]); chi[line][0, 0] is its linear chi. The other fields are metadata.

Lookup (cubic_stencil per axis, then bicubic; interpolate_two_beam_chi wraps both). A tensor
product of one 4-node rule per axis, on u = p log10(I / I_min), whose nodes are the integers:

- I_min <= I <= last node: Catmull-Rom on the cell [k, k + 1], t = u - k, weights of the
  nodes k - 1 .. k + 2: (-t^3 + 2 t^2 - t, 3 t^3 - 5 t^2 + 2, -3 t^3 + 4 t^2 + t, t^3 - t^2) / 2.
  It passes through the nodes, is C1 in I, exact for chi quadratic in u, its error O(h^3)
  (O(h^4) at the cell centres). The node missing beyond each end is the ghost
  3 v_1 - 3 v_2 + v_3 of the three end nodes v_1, v_2, v_3 (quadratic extrapolation), which
  keeps the quadratic exactness.
- 0 <= I < I_min: linear in I from the exact I = 0 node to I_min, as interpolate_chi (C0 at
  I_min).
- I > last node: clamped to it.

Catmull-Rom rather than a 4-point Lagrange cubic: the same stencil and cost, but C1, so
jax.grad of chi has no jump at the nodes; rather than a global spline: local, with no
coefficients to store, so the table holds the node values only. cubic_stencil and bicubic are
pure JAX (jit- and grad-safe in I and in the values); interpolate_two_beam_chi checks I >= 0.
The default density meets 1e-3 of max |chi - chi(0)| on both lines
(TWO_BEAM_CHI_POINTS_PER_DECADE).
"""

import concurrent.futures
import functools
import math
from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from threadpoolctl import threadpool_limits

from alkalichi import native
from alkalichi.basis import Basis
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import SuperOperators, build_superoperators
from alkalichi.pumping import (
    DEFECT_INTENSITY_MAX,
    DEFECT_INTENSITY_MIN,
    FLUID_INTENSITY_MAX,
    FLUID_INTENSITY_MIN,
    TWO_BEAM_LINES,
    TWO_BEAM_POLARISATION,
    _two_beam_basis,
    _two_beam_detunings,
    _two_beam_velocity_points,
)
from alkalichi.steady import Drive, solver_precision
from alkalichi.susceptibility import (
    Rates,
    chi_prefactor,
    collision_rates,
    drive_coherences,
    rabi_frequency,
    velocity_class_drives,
)
from alkalichi.table import (
    _check_finite,
    _check_method,
    _check_pole_status,
    _default_method,
    _default_solver,
    check_cell,
    table_points,
)

# Nodes per decade on both axes (owner: 6, a 1.8x margin on 1e-3 of max |chi - chi(0)|; 5 is
# the cheapest p within 1e-3). Bicubic lookup error on both lines, over every node of a 60-per-decade reference on the default
# ranges and at I = I_min / 2 (150 C, w 2.23 mm, -8 / +2 GHz, 17 classes). Measured: p = 4
# gives 1.65e-3 (D2) and 5.8e-4 (D1); p = 5 gives 8.1e-4 (D2) and 3.5e-4 (D1), worst in the
# top defect cell; 6 gives 5.6e-4 and 2.3e-4, 10 gives 1.3e-4 and 6.0e-5.
TWO_BEAM_CHI_POINTS_PER_DECADE = 6
MIN_CUBIC_NODES = (
    3  # positive nodes per axis: the end ghosts extrapolate the three end nodes
)
CUBIC_STENCIL = 4  # nodes per axis of one cubic_stencil
DIRECT_CHUNKS = 8  # node chunks of the direct solves on concurrent threads; Mac tier-1 table (150 C, -8e9, 2e9 Hz) "poles" 9.9 s against 13.5 s in one call, "direct" 18.3 s against 79 s (M3 Max, 2026-12-05; benchmarks/profiles/2026-12-05-pumping-native.md)
DIRECT_BLAS_THREADS = 1  # BLAS threads per LAPACK call while the chunks run; OpenBLAS's own pool (Linux scipy) stalls under concurrent dgetrf calls (Ryzen 3 4100, 2026-12-04; was pumping.PUMPING_BLAS_THREADS)
LATTICE_SLACK = 1e-9  # decades; a span of exactly K / points_per_decade decades ends on its node despite log10 rounding


@dataclass(frozen=True)
class TwoBeamChiTable:
    """Total chi of each beam's line on the (I_f, I_d) grid of fluid and defect intensities.

    Attributes:
        fluid_intensities: Fluid (D2) nodes [0] + I_min 10^(k / points_per_decade), W/m^2.
        defect_intensities: Defect (D1) nodes, the same rule, W/m^2.
        chi: Line mapped to its total chi, complex128 (n_f, n_d); chi[line][0, 0] is the
            linear chi of the line with both beams off.
        wavelength: Line mapped to its vacuum wavelength, m.
        detuning: Line mapped to its lab detuning from TWO_BEAM_REFERENCES, Hz.
        isotope: Isotope name.
        resolution: Level resolution of the basis.
        temperature: Cell temperature, K.
        fluid_waist: Fluid beam waist, m: sets Gamma_t of both lines.
        n_velocity: Number of Doppler nodes.
        solver: steady_state solver of the direct nodes; its precision is the pole method's.
        method: Interior algorithm, "poles" or "direct".
        points_per_decade: Nodes per decade on both axes.
    """

    fluid_intensities: np.ndarray
    defect_intensities: np.ndarray
    chi: dict[str, np.ndarray]
    wavelength: dict[str, float]
    detuning: dict[str, float]
    isotope: str
    resolution: str
    temperature: float
    fluid_waist: float
    n_velocity: int
    solver: str
    method: str
    points_per_decade: int


def lattice_axis(
    intensity_min: float, intensity_max: float, points_per_decade: int
) -> np.ndarray:
    """Nodes [0] + I_min 10^(k / points_per_decade), k = 0, 1, ..., up to the first node >= I_max.

    Two axes of one points_per_decade share the log step, so every diagonal of the grid
    is a ray Omega_d / Omega_f = const, whatever their I_min.

    Raises:
        ValueError: As table_points, or with fewer than MIN_CUBIC_NODES positive nodes.
    """
    table_points(intensity_min, intensity_max, points_per_decade)
    decades = math.log10(intensity_max / intensity_min)
    n_points = math.ceil(points_per_decade * decades - LATTICE_SLACK) + 1
    if n_points < MIN_CUBIC_NODES:
        raise ValueError(
            f"{n_points} positive nodes on [{intensity_min}, {intensity_max}]; the cubic "
            f"lookup needs {MIN_CUBIC_NODES}"
        )
    else:
        last = (n_points - 1) / points_per_decade
    return np.concatenate([[0.0], intensity_min * np.logspace(0.0, last, n_points)])


def _rest_drives(delta: Mapping, rates: Mapping[str, Rates], rabi) -> tuple[Drive, ...]:
    """Drives of an atom at rest, ordered as TWO_BEAM_LINES (the fluid leads), Rabi rabi[k]."""
    return tuple(
        Drive(
            line,
            delta[line],
            rabi[k],
            rates[line].self_broadening,
            rates[line].trapping,
        )
        for k, line in enumerate(TWO_BEAM_LINES)
    )


def _doppler_widths(rates: Mapping[str, Rates]) -> dict:
    """Line mapped to its k u: both beams along +z (co-propagating)."""
    return {line: rates[line].doppler_width for line in TWO_BEAM_LINES}


def _class_sums(rabi, velocity, *, sup: SuperOperators, delta, rates, solver):
    """drive_coherences of the class u * velocity at the Rabi pair rabi."""
    drives = velocity_class_drives(
        _rest_drives(delta, rates, rabi), _doppler_widths(rates), velocity
    )
    lead = rates[TWO_BEAM_LINES[0]]
    return drive_coherences(sup, drives, lead.transit, lead.ground_relaxation, solver)


def _node_sums(rabi, *, mesh, **kwargs):
    """sum_v w_v c_l,v / Omega_l of both lines at one Rabi pair, (2,) complex."""
    x, w = mesh
    per_class = jax.vmap(functools.partial(_class_sums, rabi, **kwargs))(x)
    return jnp.sum(w[:, None] * per_class, axis=0)


@functools.partial(jax.jit, static_argnames="solver")
def _direct_nodes(rabi, *, sup: SuperOperators, delta, rates, mesh, solver):
    """_node_sums at each Rabi pair (n, 2), by the JAX steady-state solver."""
    node = functools.partial(
        _node_sums, mesh=mesh, sup=sup, delta=delta, rates=rates, solver=solver
    )
    return jax.lax.map(node, rabi)


def _direct_chunk(rabi, **kwargs):
    """_direct_nodes on one chunk, waited for: XLA runs a device's calls one at a time."""
    return jax.block_until_ready(_direct_nodes(rabi, **kwargs))


def _concurrent_direct(rabi, **kwargs):
    """_direct_nodes in DIRECT_CHUNKS equal chunks on as many threads, the last padded with its edge node.

    The worker threads do not inherit thread-local JAX contexts (jax.default_device,
    jax.default_matmul_precision) of the caller: they run on the process defaults.

    Args:
        rabi: Rabi pairs of the nodes, rad/s, (n_nodes, 2).
        **kwargs: The other arguments of _direct_nodes.

    Returns:
        The sums per node, as _direct_nodes(rabi, **kwargs).
    """
    n_nodes = rabi.shape[0]
    size = -(-n_nodes // DIRECT_CHUNKS)
    padded = jnp.pad(rabi, ((0, size * DIRECT_CHUNKS - n_nodes), (0, 0)), mode="edge")
    with (
        threadpool_limits(DIRECT_BLAS_THREADS, user_api="blas"),
        concurrent.futures.ThreadPoolExecutor(DIRECT_CHUNKS) as pool,
    ):
        chunks = pool.map(
            functools.partial(_direct_chunk, **kwargs),
            padded.reshape(DIRECT_CHUNKS, size, *rabi.shape[1:]),
        )
        return jnp.concatenate(list(chunks))[:n_nodes]


def _pole_interior(
    fluid_rabi: np.ndarray,
    defect_rabi: np.ndarray,
    *,
    sup: SuperOperators,
    delta,
    rates,
    mesh,
    precision: str,
) -> np.ndarray:
    """(n_f, n_d, 2) sums of the nodes with both Omega > 0, one native ray per diagonal.

    The ray direction is that of its first node; the others lie on it to rounding.
    """
    x, w = mesh
    lead = TWO_BEAM_LINES[0]
    theta = np.asarray(native.velocity_theta(delta[lead], rates[lead], x))
    weight = np.asarray(w)
    widths = {line: float(width) for line, width in _doppler_widths(rates).items()}
    structure = native.ray_structure(
        sup, _rest_drives(delta, rates, (1.0, 1.0)), widths
    )
    n_f, n_d = fluid_rabi.size, defect_rabi.size
    sums = np.empty((n_f, n_d, len(TWO_BEAM_LINES)), dtype=np.complex128)
    for offset in range(1 - n_f, n_d):
        i = np.arange(max(0, -offset), min(n_f, n_d - offset))
        j = i + offset
        scale = np.hypot(fluid_rabi[i], defect_rabi[j])
        direction = (fluid_rabi[i[0]] / scale[0], defect_rabi[j[0]] / scale[0])
        rays = native.ray_sums(
            sup,
            _rest_drives(delta, rates, direction),
            widths,
            structure,
            theta,
            weight,
            scale,
            precision=precision,
        )
        for k, line in enumerate(TWO_BEAM_LINES):
            _check_pole_status(np.asarray(rays[line]["status"]))
            sums[i, j, k] = np.asarray(rays[line]["chi"]) / direction[k]
    return sums


def _two_beam_rates(
    basis: Basis,
    temperature: float,
    fluid_waist: float,
    rates: Mapping[str, Rates] | None,
) -> Mapping[str, Rates]:
    """rates, or collision_rates of each line with Gamma_t of the fluid waist.

    Raises:
        ValueError: If rates does not map exactly TWO_BEAM_LINES, or the lines disagree on
            Gamma_t or R_SE (one atom, one transit and one spin-exchange rate).
    """
    if rates is None:
        return {
            line: collision_rates(basis, line, temperature, fluid_waist)
            for line in TWO_BEAM_LINES
        }
    elif set(rates) != set(TWO_BEAM_LINES):
        raise ValueError(f"rates must map {TWO_BEAM_LINES}, got {list(rates)}")
    elif (
        len({(float(r.transit), float(r.ground_relaxation)) for r in rates.values()})
        > 1
    ):
        raise ValueError("the lines' rates must share transit and ground_relaxation")
    else:
        return rates


def build_two_beam_chi_table(
    temperature: float,
    fluid_waist: float,
    fluid_detuning: float,
    defect_detuning: float,
    *,
    basis: Basis | None = None,
    rates: Mapping[str, Rates] | None = None,
    fluid_range: tuple[float, float] = (FLUID_INTENSITY_MIN, FLUID_INTENSITY_MAX),
    defect_range: tuple[float, float] = (DEFECT_INTENSITY_MIN, DEFECT_INTENSITY_MAX),
    points_per_decade: int = TWO_BEAM_CHI_POINTS_PER_DECADE,
    n_velocity: int | None = None,
    method: str | None = None,
    solver: str | None = None,
) -> TwoBeamChiTable:
    """Tabulate the tier-1 chi of a D2 fluid beam and a D1 defect beam on an (I_f, I_d) grid.

    Co-propagating beams with crossed linear polarisations (TWO_BEAM_POLARISATION). Each axis
    is lattice_axis; the edges are direct solves, the interior native pole rays ("poles") or
    direct solves ("direct").

    Args:
        temperature: Cell temperature, K.
        fluid_waist: Fluid beam waist, m: Gamma_t of both lines (steady.assemble_drives).
        fluid_detuning: D2 lab detuning from TWO_BEAM_REFERENCES["D2"] (F=2 -> F'=3), Hz.
        defect_detuning: D1 lab detuning from TWO_BEAM_REFERENCES["D1"] (F=2 -> F'=2), Hz.
        basis: Basis with both lines; defaults to the Rb87 Zeeman one.
        rates: Line mapped to its Rates, sharing transit and ground_relaxation; defaults to
            collision_rates of each line at fluid_waist.
        fluid_range: Lowest positive and highest fluid node, W/m^2; above it is clamped.
        defect_range: The same for the defect.
        points_per_decade: Nodes per decade on both axes.
        n_velocity: Doppler mesh size; defaults to the larger default_velocity_points of the
            two lines at the tier-1 doppler_tolerance.
        method: "poles" (default when the native extension is built) or "direct".
        solver: steady_state solver; defaults to the one build_chi_table picks.

    Returns:
        The TwoBeamChiTable.

    Raises:
        ValueError: On invalid cell, node, method or solver arguments, a basis without both
            lines, or method "poles" with radiation trapping in rates.
        RuntimeError: If a chi is not finite.
    """
    check_cell(temperature, fluid_detuning, fluid_waist)
    check_cell(temperature, defect_detuning)
    method = _default_method() if method is None else method
    _check_method(method)
    solver = _default_solver(jax.devices()[0].platform) if solver is None else solver
    precision = solver_precision(solver)
    basis = _two_beam_basis(basis)
    rates = _two_beam_rates(basis, temperature, fluid_waist, rates)
    detuning, delta = _two_beam_detunings(basis, fluid_detuning, defect_detuning)
    if n_velocity is None:
        n_velocity = _two_beam_velocity_points(basis, rates, delta)
    sup = build_superoperators(basis, polarisation=TWO_BEAM_POLARISATION)
    mesh = tuple(jnp.asarray(a) for a in doppler_mesh(n_velocity))
    axes = (
        lattice_axis(*fluid_range, points_per_decade),
        lattice_axis(*defect_range, points_per_decade),
    )
    rabi = [
        np.asarray(rabi_frequency(axis, basis.reduced_dipole[line]))
        for axis, line in zip(axes, TWO_BEAM_LINES, strict=True)
    ]
    pairs = np.stack(np.meshgrid(*rabi, indexing="ij"), axis=-1)
    direct = functools.partial(
        _concurrent_direct,
        sup=sup,
        delta=delta,
        rates=rates,
        mesh=mesh,
        solver=solver,
    )
    sums = np.empty(pairs.shape, dtype=np.complex128)
    # The interior first: a pole setup error (trapping, rank) raises before the edge solves.
    if method == "poles":
        sums[1:, 1:] = _pole_interior(
            rabi[0][1:],
            rabi[1][1:],
            sup=sup,
            delta=delta,
            rates=rates,
            mesh=mesh,
            precision=precision,
        )
    else:
        interior = direct(jnp.asarray(pairs[1:, 1:].reshape(-1, len(TWO_BEAM_LINES))))
        sums[1:, 1:] = np.asarray(interior).reshape(sums[1:, 1:].shape)
    edges = np.asarray(direct(jnp.asarray(np.concatenate([pairs[0], pairs[1:, 0]]))))
    sums[0] = edges[: rabi[1].size]
    sums[1:, 0] = edges[rabi[1].size :]
    chi = {
        line: float(chi_prefactor(rates[line].density, basis.reduced_dipole[line]))
        * sums[..., k]
        for k, line in enumerate(TWO_BEAM_LINES)
    }
    for values in chi.values():
        _check_finite(values, values[0, 0])
    return TwoBeamChiTable(
        fluid_intensities=axes[0],
        defect_intensities=axes[1],
        chi=chi,
        wavelength={line: float(basis.wavelength[line]) for line in TWO_BEAM_LINES},
        detuning=detuning,
        isotope=basis.isotope,
        resolution=basis.resolution,
        temperature=temperature,
        fluid_waist=fluid_waist,
        n_velocity=n_velocity,
        solver=solver,
        method=method,
        points_per_decade=points_per_decade,
    )


def cubic_stencil(nodes, points_per_decade: int, intensity) -> tuple[Array, Array]:
    """First row in the ghost-padded axis (_ghost_pad) and the 4 weights of each intensity.

    Catmull-Rom in u = points_per_decade log10(I / nodes[1]) on [nodes[1], nodes[-1]],
    linear in I on [0, nodes[1]], clamped above nodes[-1] (module docstring). Pure JAX:
    jit- and grad-safe; a negative intensity counts as 0 and NaN propagates.

    Args:
        nodes: A lattice_axis of points_per_decade.
        points_per_decade: Its nodes per decade.
        intensity: Intensities, W/m^2, any shape.

    Returns:
        Row index (int, the intensity's shape) and weights (shape + (4,)).
    """
    nodes = jnp.asarray(nodes)
    intensity = jnp.maximum(jnp.asarray(intensity, dtype=float), 0.0)
    u = points_per_decade * jnp.log10(
        jnp.clip(intensity, nodes[1], nodes[-1]) / nodes[1]
    )
    cell = jnp.clip(jnp.floor(u), 0, nodes.size - 3)
    t = u - cell
    catmull_rom = (
        jnp.stack(
            [
                t * (t * (2 - t) - 1),
                t * t * (3 * t - 5) + 2,
                t * (t * (4 - 3 * t) + 1),
                t * t * (t - 1),
            ],
            axis=-1,
        )
        / 2
    )
    a = intensity / nodes[1]
    linear = jnp.stack([1 - a, jnp.zeros_like(a), a, jnp.zeros_like(a)], axis=-1)
    below = intensity < nodes[1]
    # padded rows: 0 is I = 0, 1 the ghost below I_min, k + 1 the node nodes[k] for k >= 1
    row = jnp.where(below, 0, cell.astype(int) + 1)
    return row, jnp.where(below[..., None], linear, catmull_rom)


def _ghost_pad(values: Array, axis: int) -> Array:
    """Values with the ghost nodes of an axis: [v_0, g_low, v_1, ..., v_n, g_high].

    g_low = 3 v_1 - 3 v_2 + v_3 and g_high = 3 v_n - 3 v_(n-1) + v_(n-2): the quadratic
    extrapolation in u of the three end nodes.
    """
    v = jnp.moveaxis(values, axis, 0)
    low = 3 * v[1] - 3 * v[2] + v[3]
    high = 3 * v[-1] - 3 * v[-2] + v[-3]
    padded = jnp.concatenate([v[:1], low[None], v[1:], high[None]])
    return jnp.moveaxis(padded, 0, axis)


def bicubic(values, fluid: tuple[Array, Array], defect: tuple[Array, Array]) -> Array:
    """Values (n_f, n_d) at cubic_stencil rows and weights of each axis, of their shape.

    Pure JAX: jit- and grad-safe in the values and both stencils' weights.
    """
    padded = _ghost_pad(_ghost_pad(jnp.asarray(values), 0), 1)
    (i, s), (k, t) = fluid, defect
    offsets = jnp.arange(CUBIC_STENCIL)
    block = padded[
        i[..., None, None] + offsets[:, None], k[..., None, None] + offsets[None, :]
    ]
    return jnp.einsum("...a,...ab,...b->...", s, block, t)


def interpolate_two_beam_chi(
    table: TwoBeamChiTable, fluid_intensity, defect_intensity
) -> dict[str, np.ndarray]:
    """Bicubic chi of each line at (I_f, I_d): bicubic of each axis' cubic_stencil.

    Args:
        table: The two-beam chi table.
        fluid_intensity: I_f, W/m^2, >= 0.
        defect_intensity: I_d, W/m^2, >= 0; broadcast against fluid_intensity.

    Returns:
        Line mapped to its total chi, complex, of the broadcast shape.

    Raises:
        ValueError: If an intensity is negative or NaN.
    """
    fluid, defect = np.broadcast_arrays(
        np.asarray(fluid_intensity, dtype=float),
        np.asarray(defect_intensity, dtype=float),
    )
    if not (np.all(fluid >= 0) and np.all(defect >= 0)):
        raise ValueError("intensities must be >= 0")
    else:
        stencils = (
            cubic_stencil(table.fluid_intensities, table.points_per_decade, fluid),
            cubic_stencil(table.defect_intensities, table.points_per_decade, defect),
        )
    return {
        line: np.asarray(bicubic(values, *stencils))
        for line, values in table.chi.items()
    }
