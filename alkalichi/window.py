"""The plane slab of a beam that stays off the cell's wall, solved on its window alone.

Off the window S = S0, the same matrix at every pixel, so the populations there follow from those
on the window. In the eigenbasis of S0 (S0 v_l = lambda_l v_l) the deviation a = V^-1 delta obeys,
on the window,

    a_l = R_l [(V^-1 (S - S0) V a)_l + (V^-1 (S - S0) p_th)_l],
    R_l = m (1 - c_l G m)^-1 G m,  c_l = gamma_c + lambda_l,  m the cell mask,

and R_l is a convolution, with the kernel of W / (1 - c_l W), W = G up to FREE_REACH and none beyond,
plus a smooth operator C_l: the longer flights and those that meet the wall. C_l is projected on
MODES x MODES Legendre polynomials of the window; its matrix (the wall core) comes from a coarse
grid of the same extent, whose mask is the mean of the fine one. W is taken on a box of the same
period on both grids, so that its periodic images cancel between the convolution and C_l.

S0's null vector is p_th and its left one, the trace, annihilates S - S0 too (both conserve the
number of atoms), so that component of a is zero and leaves the unknowns.

nonlocal_chi solves such a slab with ak_slab_solve (alkalichi.native.Reduction).
"""

import functools
import math
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
from scipy import fft

from alkalichi import native
from alkalichi.ballistic import (
    PlaneGrid,
    _fast_size,
    _kernel_window,
    _mirrored,
    plane_grid,
)

# domain pixels before and after the window: the fine readout's stencil (nonlocal_chi.FINE_STENCIL)
MARGIN = (2, 3)
# the convolution's flights, in cell radii: all up to the first length, none from the second
FREE_REACH = (1.8, 2.0)
MODES = 10  # Legendre polynomials per axis of the wall core
# pixels per cell radius of the two grids the wall core is formed on: the finer one's is used, its
# difference from the other is its error (_core_error): 0.5 to 1.2 times the error against 128 pixels
# (benchmarks/profiles/2026-12-22-window-only.md)
COARSE_PIXELS = (32, 48)
SMALLEST_EXTENT = 1 / 3  # cell radii; a smaller domain gets the pixels of this one
NORM_PIXELS = 32  # pixels per axis, the edges' included, that _largest_sum takes
# highest polynomials per axis: their share of the core is the error of leaving out the next ones
TAIL_MODES = 2
# residual of the wall core's solves over |G_m f|: chi within 2e-7, against 2e-6 at 1e-6 (folded sources)
CORE_RTOL = 2.5e-7
CORE_ITERATIONS = 200  # Lanczos vectors at most
# shares of a pixel in the cell closer than this are equal: rounding of the coarse masks leaves 1e-16
MIRROR_ATOL = 1e-12
LEVEL_RTOL = 1e-9  # eigenvalues of S0 closer than this times the largest are one level
# |S0 V - V Lambda| and |trace (S - S0)| over |S|: 1e-15 measured
CONSERVATION_RTOL = 1e-10


@dataclass(frozen=True)
class Wall:
    """The flights of a reduced slab: what R_l is made of (WindowSlab.with_wall).

    Attributes:
        multiplier: G on the slab's box (rfft2), unnormalised.
        multipliers: W / (1 - c_l W) on that box, per level (_free_multipliers), over its scale.
        core: C_l between the products of WindowSlab.modes, over its scale, (n_levels, MODES^2, MODES^2).
    """

    multiplier: np.ndarray
    multipliers: np.ndarray
    core: np.ndarray


@dataclass(frozen=True)
class WindowSlab:
    """The reduced slab of a plane medium: its domain, the window and MARGIN, in S0's eigenbasis.

    window_slab forms what is cheap; with_wall the flights, which take most of the setup.

    Attributes:
        domain: The domain's slices of the cell's box.
        cell_box: Shape of the cell's box.
        window_shape: (Wx, Wy).
        basis: Columns scale_1 v_1 .. scale_m v_m, then p_th, m = n_g - 1, (n_g, n_g).
        flows: Rows of (v_1 .. v_m, p_th)^-1 but the last, the trace, (m, n_g).
        scale: 1 / (1 - c_l max G) of each component, (m,): the unknowns are a_l / scale_l, whose
            convolutions all peak at max G, so that one time constant preconditions every level
            and a residual weighs them as the whole cell's does.
        outside: S0, (n_g, n_g).
        mask: 1 on the domain, on the slab's own box.
        level: Eigenvalue index of each of the m components.
        shifts: c_l of each level.
        modes: The Legendre polynomials on the box's rows and columns, 0 off the domain.
        cell: The medium's grid, transport and G on the cell's box (rfft2), unnormalised.
        error: Estimated error of chi against the whole cell's, relative to the largest change of
            chi (_core_error); it grows towards the wall. Not a bound. Without a wall it is a
            part of it, 0 before with_wall, infinite where the wall's solves do not converge.
        wall: The flights, None until with_wall forms them.
    """

    domain: tuple[slice, ...]
    cell_box: tuple[int, ...]
    window_shape: tuple[int, int]
    basis: np.ndarray
    flows: np.ndarray
    scale: np.ndarray
    outside: np.ndarray
    mask: np.ndarray
    level: np.ndarray
    shifts: np.ndarray
    modes: tuple[np.ndarray, ...]
    cell: tuple
    error: float = 0.0
    wall: Wall | None = None

    @property
    def thermal(self) -> np.ndarray:
        """p_th in the basis: its last vector."""
        return np.eye(len(self.basis))[-1]

    def shape(self, n_velocity: int) -> tuple[int, int, int]:
        """(n_velocity, m, domain pixels) of a deviation a / scale."""
        pixels = math.prod(s.stop - s.start for s in self.domain)
        return (n_velocity, len(self.basis) - 1, pixels)

    def with_wall(self, bound: float, n_threads: int) -> "WindowSlab":
        """The slab with its flights where its error can be at most bound; itself once that is known.

        The core of the coarser grid comes first: where its highest polynomials alone put the
        error above bound, or its solves do not converge, the finer one is not formed.
        """
        if self.wall is not None or self.error > bound:
            return self
        grid, transport, multiplier = self.cell
        shape = tuple(s.stop - s.start for s in self.domain)
        scale = 1 / (1 - self.shifts * np.max(multiplier))
        multipliers = _free_multipliers(
            multiplier,
            grid,
            shape,
            self.mask.shape,
            transport.cell_radius,
            self.shifts,
            n_threads,
        )
        multipliers /= scale[:, None, None]
        response = _uniform_response(multipliers, self.mask, n_threads)
        inside = (grid.radius() < transport.cell_radius).astype(float)
        core, error = None, math.inf
        for pixels in COARSE_PIXELS:
            rough = core
            core = _wall_core(grid, inside, transport, self.shifts, pixels, n_threads)
            if core is None:
                warnings.warn(
                    f"wall core not converged after {CORE_ITERATIONS} iterations: the whole cell is solved",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return replace(self, error=math.inf)
            core /= scale[:, None, None]
            error = _core_error(core, rough, shape, response)
            if error > bound:
                return replace(self, error=error)
        assert core is not None  # the last of COARSE_PIXELS
        cropped = _cropped(
            multiplier, grid.box_shape, shape, self.mask.shape, n_threads
        )
        return replace(self, error=error, wall=Wall(cropped, multipliers, core))

    def restrict(self, box: np.ndarray) -> np.ndarray:
        """The deviation a / scale, a = V^-1 delta, on the domain, (n_velocity, m, P), of delta on the cell's box."""
        inside = box[(slice(None), slice(None), *self.domain)]
        return np.ascontiguousarray(
            np.einsum(
                "cg,vgxy->vcxy", self.flows / self.scale[:, None], inside, optimize=True
            )
        ).reshape(self.shape(len(box)))

    def extend(self, deviation: np.ndarray) -> np.ndarray:
        """The deviation delta = V a of a / scale on the cell's box, 0 off the domain: a start for the whole cell, not its solution."""
        shape = tuple(s.stop - s.start for s in self.domain)
        box = np.zeros((len(deviation), len(self.basis), *self.cell_box))
        box[(slice(None), slice(None), *self.domain)] = np.einsum(
            "gc,vcxy->vgxy",
            self.basis[:, :-1],
            deviation.reshape(*deviation.shape[:2], *shape),
            optimize=True,
        )
        return box

    def rows(self, table: np.ndarray) -> np.ndarray:
        """Readout or trace rows (..., n_g) in the basis: sum_g row_g F_g = row' . (a, 1)."""
        return table @ self.basis

    def slab(self, generator: np.ndarray) -> dict:
        """slab_create's keywords, but for the nodes, from S at the table nodes (..., n_velocity, n_g, n_g); its wall formed (with_wall)."""
        assert self.wall is not None
        n_ground = len(self.basis)
        rows = (*generator.shape[1:-2], n_ground, n_ground - 1)
        reduced = np.empty((*generator.shape[:-2], n_ground - 1, n_ground - 1))
        drive = np.empty(reduced.shape[:-1])
        for node, table in enumerate(generator):  # by node: no second table in memory
            pumped = (table - self.outside).reshape(-1, n_ground)
            np.matmul(
                self.flows,
                (pumped @ self.basis[:, :-1]).reshape(rows),
                out=reduced[node],
            )
            drive[node] = (pumped @ self.basis[:, -1]).reshape(rows[:-1]) @ self.flows.T
        return {
            "rate": 0.0,
            "generator": reduced,
            "outside": np.zeros((generator.shape[-3], n_ground - 1, n_ground - 1)),
            "mask": self.mask,
            "multiplier": self.wall.multiplier,
            "window_shape": self.window_shape,
            "offset": (MARGIN[0], MARGIN[0]),
            "reduction": native.Reduction(
                self.level,
                self.wall.multipliers,
                *self.modes,
                self.wall.core,
                drive,
            ),
        }


def _span(vectors: np.ndarray) -> np.ndarray:
    """An orthonormal real basis of a real space from as many vectors of it, complex or not, by columns."""
    parts = np.hstack([vectors.real, vectors.imag])
    return np.linalg.svd(parts, full_matrices=False)[0][:, : vectors.shape[1]]


def _eigenbasis(
    outside: np.ndarray, thermal: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """S0's levels lambda_l, the level of each component and the basis (v_1 .. v_m, p_th).

    Returns:
        None if an eigenvalue is not real, or p_th is not the one null vector.
    """
    values, vectors = np.linalg.eig(outside)
    order = np.argsort(-values.real)
    values, vectors = values[order], vectors[:, order]
    scale = np.max(np.abs(values))
    level = np.cumsum(
        np.diff(values.real, prepend=values.real[0]) < -LEVEL_RTOL * scale
    )
    if (
        np.max(np.abs(values.imag)) > LEVEL_RTOL * scale
        or np.count_nonzero(level == 0) != 1
    ):
        return None
    levels = np.array([values.real[level == k].mean() for k in range(1, level[-1] + 1)])
    # orthonormal within a level: eig leaves its vectors in any directions, conjugate pairs at round-off
    columns = [_span(vectors[:, level == k]) for k in range(1, level[-1] + 1)]
    basis = np.column_stack([*columns, thermal])
    level = level[1:] - 1
    images = np.column_stack([basis[:, :-1] * levels[level], np.zeros(len(thermal))])
    close = np.max(np.abs(outside @ basis - images)) <= CONSERVATION_RTOL * scale
    return (levels, level, basis) if close else None


def _conserves(generator: np.ndarray, outside: np.ndarray, trace: np.ndarray) -> bool:
    """Whether every class has S0 with both beams off, and trace . (S - S0) = 0 at every node."""
    bound = CONSERVATION_RTOL * np.max(np.abs(generator))
    dark = generator[(0,) * (generator.ndim - 3)]
    if np.max(np.abs(dark - outside)) > bound:
        return False
    flow = (trace @ (table - outside) for table in generator)
    return max(np.max(np.abs(f)) for f in flow) <= bound * np.max(np.abs(trace))


def _even_transform(
    quadrant: np.ndarray, box: tuple[int, ...], keep, n_threads: int
) -> np.ndarray:
    """The DFT of a real field on a periodic box, even in both axes, from its quadrant to its quadrant.

    Args:
        quadrant: The field on pixels 0 .. box // 2 of each axis: fewer where the others are 0, and
            more, as an rfft2 has, are not read.
        box: Shape of the box.
        keep: Frequencies wanted of each axis, from 0, at most box // 2 + 1.
        n_threads: Threads.

    Returns:
        The spectrum, real and even too, (*keep). The inverse is the same over the box's pixels.
    """
    # hfft reads half of an even line, padded with zeros; what is not kept is not transformed
    kept = fft.hfft(quadrant, n=box[0], axis=0, workers=n_threads)[: keep[0]]
    return fft.hfft(kept, n=box[1], axis=1, workers=n_threads)[:, : keep[1]]


def _half(box: tuple[int, ...]) -> tuple[int, ...]:
    """Pixels of each axis of a box's quadrant."""
    return tuple(n // 2 + 1 for n in box)


def _cropped(
    multiplier: np.ndarray, cell_box, shape, box, n_threads: int
) -> np.ndarray:
    """Multiplier on box (rfft2) of the kernel between pixels of a shape domain.

    multiplier is that kernel's on cell_box: its rfft2, or the quadrant of it.
    """
    kernel = _even_transform(multiplier, cell_box, shape, n_threads)
    kernel = kernel / math.prod(cell_box)
    # even to the bit in kx, as the CUDA slab needs (native._check_even)
    return _mirrored(_even_transform(kernel, box, _half(box), n_threads), box[0])


def _free_multipliers(
    multiplier: np.ndarray,
    grid: PlaneGrid,
    shape,
    box,
    radius: float,
    shifts,
    n_threads: int,
) -> np.ndarray:
    """W / (1 - c_l W) on box between the pixels of a shape domain, (n_levels, *rfft2 of box).

    W is the kernel of multiplier (G on grid's box) cut by FREE_REACH. Its box is the fewest whole
    domains that hold it, so its period is the same length on every grid of one domain.
    """
    steps = tuple(axis[1] - axis[0] for axis in (grid.x, grid.y))
    reach = FREE_REACH[1] * radius
    tiled = tuple(
        n * math.ceil(2 * reach / (n * h)) for n, h in zip(shape, steps, strict=True)
    )
    held = tuple(int(reach / h) + 1 for h in steps)
    distance = np.hypot(
        np.arange(held[0])[:, None] * steps[0], np.arange(held[1]) * steps[1]
    )
    cut = _kernel_window(
        distance, FREE_REACH[0] * radius, reach - FREE_REACH[0] * radius
    )
    kernel = _even_transform(multiplier, grid.box_shape, held, n_threads)
    kernel = cut * kernel / math.prod(grid.box_shape)
    free = _even_transform(kernel, tiled, _half(tiled), n_threads)
    return np.array(
        [_cropped(free / (1 - c * free), tiled, shape, box, n_threads) for c in shifts]
    )


def _legendre(size: int) -> np.ndarray:
    """The first MODES Legendre polynomials on size pixels, orthonormal there, (size, MODES)."""
    x = (np.arange(size) + 0.5) * 2 / size - 1
    modes = np.linalg.qr(np.polynomial.legendre.legvander(x, MODES - 1))[0]
    return modes * np.sign(modes[-1])


def _overlaps(coarse: np.ndarray, fine: np.ndarray) -> np.ndarray:
    """Share of each coarse pixel that each fine one covers, (coarse, fine), of two uniform axes."""
    width, step = coarse[1] - coarse[0], fine[1] - fine[0]
    low = np.maximum(coarse[:, None] - width / 2, fine - step / 2)
    high = np.minimum(coarse[:, None] + width / 2, fine + step / 2)
    return np.maximum(high - low, 0.0) / width


def _coarse_axis(axis: np.ndarray, radius: float, pixels: int) -> np.ndarray:
    """That many pixels per cell radius, or the axis's if fewer, over the same extent."""
    step = axis[1] - axis[0]
    extent = max(axis.size * step / radius, SMALLEST_EXTENT)
    count = min(math.ceil(pixels * extent), axis.size)
    return axis[0] - step / 2 + (np.arange(count) + 0.5) * axis.size * step / count


def _extent(held: np.ndarray) -> slice:
    """The shortest slice of an axis that holds every True entry of held."""
    held = np.flatnonzero(held)
    return slice(int(held[0]), int(held[-1]) + 1)


def _spread(
    multiplier: np.ndarray, box: tuple[int, ...], mask: np.ndarray, fields: np.ndarray
) -> np.ndarray:
    """G_m f = mask G * (mask f) of fields (k, *mask.shape), a corner of the box; 0 on the rest of it."""
    rows, columns = mask.shape
    lines = fft.rfft(mask * fields, n=box[1], axis=2)
    spectrum = fft.fft(lines, n=box[0], axis=1, overwrite_x=True)
    spectrum *= multiplier
    lines = fft.ifft(spectrum, axis=1, overwrite_x=True)[:, :rows]
    return mask * fft.irfft(lines, n=box[1], axis=2)[..., :columns]


def _shifted_images(
    alphas: np.ndarray, betas: np.ndarray, shifts: np.ndarray
) -> tuple[np.ndarray, float]:
    """(1 - c T)^-1 T e_1 of each source's Lanczos matrix T and each shift c, and the solve's residual.

    Args:
        alphas: Diagonals of T, (n_steps, n_sources).
        betas: Norms of the vectors after each step, (n_steps, n_sources): T's other diagonals,
            then the one that the next step would take.
        shifts: c of each level, (n_levels,).

    Returns:
        The solutions, (n_levels, n_sources, n_steps), and the largest residual relative to
        the source's |G_m f|.
    """
    steps = len(alphas)
    matrix = np.zeros((alphas.shape[1], steps, steps))
    k = np.arange(steps)
    matrix[:, k, k] = alphas.T
    matrix[:, k[1:], k[:-1]] = matrix[:, k[:-1], k[1:]] = betas[:-1].T
    system = np.eye(steps) - shifts[:, None, None, None] * matrix
    first = np.broadcast_to(matrix[..., :1], (*system.shape[:-1], 1))
    images = np.linalg.solve(system, first)[..., 0]
    # A Q e_n - Q T e_n = beta_n q_(n+1): the residual, with the source's image A q_1 at one step
    left = shifts[:, None] * images[..., -1] + (steps == 1)
    return images, float(
        np.max(np.abs(left * betas[-1]) / np.hypot(alphas[0], betas[0]))
    )


def _resolvents(
    multiplier: np.ndarray,
    box: tuple[int, ...],
    mask: np.ndarray,
    modes: list[np.ndarray],
    corner: tuple[int, ...],
    shifts: np.ndarray,
    sources: tuple[np.ndarray, np.ndarray],
) -> np.ndarray | None:
    """<f_i, (1 - c G_m)^-1 G_m s_j> of the fields f_(aM + b) = modes_a modes_b, (n_levels, M^2, n_sources).

    G_m = mask G * mask is symmetric, so one Lanczos basis per source s_j serves every level's c.

    Args:
        multiplier: G on the box (rfft2).
        box: Its shape.
        mask: Mask of a corner of the box, 0 on the rest.
        modes: Orthonormal vectors of each axis, (Wx, M) and (Wy, M).
        corner: The fields' first pixel in mask.
        shifts: c of each level, (n_levels,).
        sources: The s_j, products of an x and a y profile, (Wx, n_sources) and (Wy, n_sources).

    Returns:
        None where CORE_ITERATIONS vectors do not reach CORE_RTOL.
    """
    rows, columns = modes
    window = (
        slice(None),
        *(slice(o, o + len(m)) for o, m in zip(corner, modes, strict=True)),
    )
    along_x, along_y = (
        profile / np.linalg.norm(profile, axis=0) for profile in sources
    )
    norms = np.prod([np.linalg.norm(profile, axis=0) for profile in sources], axis=0)
    vector = np.zeros((len(norms), *mask.shape))
    vector[window] = along_x.T[:, :, None] * along_y.T[:, None, :]
    last = np.zeros_like(vector)
    overlaps, alphas, betas = [], [], []
    for _ in range(CORE_ITERATIONS):
        # by axis: products this small stay on their caller's thread
        overlaps.append((rows.T @ (vector[window] @ columns)).reshape(len(norms), -1))
        image = _spread(multiplier, box, mask, vector)
        if betas:
            image -= betas[-1][:, None, None] * last
        alphas.append(np.einsum("kxy,kxy->k", image, vector))
        image -= alphas[-1][:, None, None] * vector
        betas.append(np.sqrt(np.einsum("kxy,kxy->k", image, image)))
        images, residual = _shifted_images(np.array(alphas), np.array(betas), shifts)
        if residual <= CORE_RTOL:
            return norms * np.einsum("ljn,nji->lij", images, np.array(overlaps))
        last, vector = vector, image / betas[-1][:, None, None]
    return None


def _folds(share: np.ndarray, corner, shape) -> tuple[int, ...]:
    """Parities that one Lanczos run serves, per axis: 2 where the cell and the domain in it are their own mirror images, else 1."""
    return tuple(
        2
        if 2 * corner[axis] + shape[axis] == share.shape[axis]
        and np.max(np.abs(share - np.flip(share, axis))) <= MIRROR_ATOL
        else 1
        for axis in range(2)
    )


def _folded(
    modes: list[np.ndarray], folds: tuple[int, ...]
) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray, np.ndarray]:
    """Sources of _resolvents that hold every product f_j of two modes, folds of them per axis in each.

    Args:
        modes: Legendre polynomials of each axis (_legendre): even and odd in turn.
        folds: Parities served per axis (_folds).

    Returns:
        The sources' x and y profiles; the source that holds each f_j, (MODES^2,); and 1 where f_i
        has the parities of f_j that the source tells apart, else 0, (MODES^2, MODES^2): there the
        source's answer at f_i is f_j's.
    """
    along_x, along_y = (
        m.reshape(len(m), -1, f).sum(axis=2) for m, f in zip(modes, folds, strict=True)
    )
    counts = along_x.shape[1], along_y.shape[1]
    of_x, of_y = np.divmod(np.arange(math.prod(counts)), counts[1])
    mode = np.arange(MODES)
    held = (mode // folds[0])[:, None] * counts[1] + mode // folds[1]
    same = ((mode % f)[:, None] == mode % f for f in folds)
    return (along_x[:, of_x], along_y[:, of_y]), held.ravel(), np.kron(*same)


def _on_threads(
    resolvents, sources: tuple[np.ndarray, np.ndarray], n_threads: int
) -> np.ndarray | None:
    """What resolvents (_resolvents but its last argument) makes of the sources, a group of them on each thread.

    NumPy's arithmetic alone would run on one.
    """
    n_sources = sources[0].shape[1]
    groups = np.array_split(np.arange(n_sources), min(n_threads, n_sources))
    with ThreadPoolExecutor(len(groups)) as pool:
        found = list(
            pool.map(resolvents, [tuple(p[:, g] for p in sources) for g in groups])
        )
    images = [image for image in found if image is not None]
    return np.concatenate(images, axis=2) if len(images) == len(groups) else None


def _wall_core(
    cell: PlaneGrid,
    inside: np.ndarray,
    transport,
    shifts: np.ndarray,
    pixels: int,
    n_threads: int,
) -> np.ndarray | None:
    """C_l between the products of Legendre polynomials of the domain, (n_levels, MODES^2, MODES^2).

    C_l = R_l minus the convolution of _free_multipliers, both formed on a grid of that many pixels
    per cell radius (_coarse_axis), whose mask is sqrt(the share of each pixel in the cell's fine
    mask, inside): the wall between two coarse pixels then lies where the fine one does on average.
    G_m keeps the parities of a field about the cell's centre: where the domain is centred on it
    (_folds), one solve serves the sum of an even and an odd polynomial per axis (_folded).
    None where its solves do not converge (_resolvents).
    """
    radius = transport.cell_radius
    grid = plane_grid(
        *(_coarse_axis(_domain_axis(a), radius, pixels) for a in (cell.x, cell.y)),
        radius,
    )
    multiplier = np.asarray(
        grid.ballistic_convolver(transport.speed, transport.rate, radius).keywords[
            "multiplier"
        ]
    )
    over_x, over_y = (
        _overlaps(c, f) for c, f in zip(grid.box_axes(), cell.box_axes(), strict=True)
    )
    share = over_x @ inside @ over_y.T
    lit = tuple(
        _extent(np.any(share > MIRROR_ATOL, axis=1 - axis)) for axis in range(2)
    )
    share = share[lit]
    corner = tuple(o - held.start for o, held in zip(grid.offset, lit, strict=True))
    shape = grid.window_shape()
    modes = [_legendre(n) for n in shape]
    sources, source, same = _folded(modes, _folds(share, corner, shape))
    resolvents = functools.partial(
        _resolvents, multiplier, grid.box_shape, np.sqrt(share), modes, corner, shifts
    )
    answers = _on_threads(resolvents, sources, n_threads)
    if answers is None:
        return None
    products = np.einsum("ia,jb->abij", *modes).reshape(MODES**2, *shape)
    box = tuple(2 * n for n in shape)
    free = _free_multipliers(multiplier, grid, shape, box, radius, shifts, n_threads)
    fields = fft.rfft2(products, s=box, workers=n_threads)
    spread = fft.irfft2(free[:, None] * fields, s=box, workers=n_threads)
    spread = spread[..., : shape[0], : shape[1]].reshape(len(shifts), MODES**2, -1)
    return answers[:, :, source] * same - spread @ products.reshape(MODES**2, -1).T


def _largest_sum(core: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """The most that each level's core makes of a field of at most 1 on the domain, (n_levels,).

    The largest sum of |core| over a row of pixels, on NORM_PIXELS of the domain's per axis.
    """
    modes = []
    for size in shape:
        taken = np.linspace(0, size - 1, min(NORM_PIXELS, size)).round().astype(int)
        modes.append(_legendre(size)[taken] * math.sqrt(size / taken.size))
    products = np.einsum("ia,jb->ijab", *modes).reshape(-1, MODES**2)
    return np.array(
        [np.max(np.sum(np.abs(products @ c @ products.T), axis=1)) for c in core]
    )


def _uniform_response(
    multipliers: np.ndarray, mask: np.ndarray, n_threads: int
) -> np.ndarray:
    """The largest value that each level's convolution makes of a field of 1 on mask, (n_levels,)."""
    field = fft.rfft2(mask, workers=n_threads)
    return np.max(
        fft.irfft2(multipliers * field, s=mask.shape, workers=n_threads), axis=(1, 2)
    )


def _core_error(
    core: np.ndarray,
    rough: np.ndarray | None,
    shape: tuple[int, ...],
    response: np.ndarray,
) -> float:
    """Error of chi, over its largest change, that the core's coarse grid and its missing modes make.

    In the largest-pixel norm (_largest_sum): it peaks on the domain's pixels nearest the wall.

    Args:
        core: _wall_core's matrices on one of COARSE_PIXELS.
        rough: The same on the one before, None on the first: the error is then the missing modes' alone.
        shape: Pixels of the domain.
        response: _uniform_response of the domain, which light all over it changes chi by.

    Returns:
        |core - rough|, plus core's entries that hold one of the TAIL_MODES highest polynomials, over
        response, the largest of the levels. Not a bound, but never under the measured error in 60
        cases, which used at most 0.55 of it (benchmarks/profiles/2026-12-22-window-only.md).
    """
    high = np.arange(MODES) >= MODES - TAIL_MODES
    product = (high[:, None] | high).ravel()
    error = _largest_sum(core * (product[:, None] | product), shape)
    if rough is not None:
        error += _largest_sum(core - rough, shape)
    return float(np.max(error / response))


def _box_modes(size: int, box: int) -> np.ndarray:
    """_legendre(size) on the first size pixels of a box axis, 0 on the others, (box, MODES)."""
    modes = np.zeros((box, MODES))
    modes[:size] = _legendre(size)
    return modes


def _domain_axis(axis: np.ndarray) -> np.ndarray:
    """The window's axis with MARGIN pixels more at its ends."""
    step = axis[1] - axis[0]
    return axis[0] + (np.arange(axis.size + sum(MARGIN)) - MARGIN[0]) * step


def _reducible(grid, transport) -> bool:
    """Whether the window and its margin lie inside the cell, each pixel by its centre, and fill at most half its box."""
    if not (
        isinstance(grid, PlaneGrid)
        and math.isfinite(transport.cell_radius)
        and transport.speed > 0
        and not transport.axial_redistribution
    ):
        return False
    axes = _domain_axis(grid.x), _domain_axis(grid.y)
    corner = math.hypot(*(np.max(np.abs(axis)) for axis in axes))
    fits = all(
        2 * axis.size - 1 <= box for axis, box in zip(axes, grid.box_shape, strict=True)
    )
    return corner < transport.cell_radius and min(map(np.size, axes)) > MODES and fits


def window_slab(
    grid, transport, multiplier: np.ndarray, generator: np.ndarray, thermal: np.ndarray
) -> WindowSlab | None:
    """The reduced slab of a medium, its wall not formed, or None where its cell must be solved whole.

    Args:
        grid: The medium's grid.
        transport: Its Transport.
        multiplier: G on the box of a PlaneGrid (rfft2), unnormalised.
        generator: S at the table nodes, (n_nodes, [n_defect,] n_velocity, n_g, n_g); the first is S0.
        thermal: p_th, (n_g,).

    Returns:
        The WindowSlab; None unless the grid is a plane one with a wall and motion, v_z is kept,
        the window and MARGIN lie inside the cell and fill at most half its box, S0 is common to
        the classes with real eigenvalues, and S - S0 conserves the number of atoms.
    """
    if not _reducible(grid, transport):
        return None
    outside = generator[(0,) * (generator.ndim - 2)]
    found = _eigenbasis(outside, thermal)
    if found is None:
        return None
    levels, level, basis = found
    inverse = np.linalg.inv(basis)
    if not _conserves(generator, outside, inverse[-1]):
        return None
    shape = tuple(axis.size + sum(MARGIN) for axis in (grid.x, grid.y))
    box = tuple(_fast_size(2 * n - 1) for n in shape)
    shifts = transport.rate + levels
    # c_l max G < 1: S0 only relaxes (lambda_l <= 0), and gamma_c max G < 1
    scale = 1 / (1 - shifts * np.max(multiplier))
    mask = np.zeros(box)
    mask[: shape[0], : shape[1]] = 1.0
    return WindowSlab(
        domain=tuple(
            slice(o - MARGIN[0], o - MARGIN[0] + n)
            for o, n in zip(grid.offset, shape, strict=True)
        ),
        cell_box=tuple(grid.box_shape),
        window_shape=tuple(grid.window_shape()),
        basis=basis * np.append(scale[level], 1.0),
        flows=inverse[:-1],
        scale=scale[level],
        outside=outside,
        mask=mask,
        level=level.astype(np.int32),
        shifts=shifts,
        modes=tuple(_box_modes(n, b) for n, b in zip(shape, box, strict=True)),
        cell=(grid, transport, multiplier),
    )
