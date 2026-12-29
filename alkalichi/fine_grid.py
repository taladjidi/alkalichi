"""The window f_x x f_y times finer that chi is read out on: its pixels, mask and interpolated deviation, and a fine intensity's restriction to the solved window."""

import jax.numpy as jnp
import numpy as np
from jax import Array

from alkalichi.ballistic import PlaneGrid
from alkalichi.slab import NonlocalMedium, TwoBeamMedium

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
)  # restriction of a fine intensity to the solved window's pixels: its value at every f-th pixel, or _averaged


AVERAGE_SIDES = 2  # ends of the centred average of _averaged: it reaches f / AVERAGE_SIDES window pixels each way


AVERAGE_END_WEIGHT = 0.5  # weight of the two end pixels of an even f's average: each is shared with the next coarse pixel, so the weights of every window pixel sum to 1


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
    medium: NonlocalMedium | TwoBeamMedium, factors: tuple[int, ...]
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
    if not isinstance(medium.grid, PlaneGrid):
        raise ValueError(f"the fine mask (factors {factors}) needs a plane grid")
    else:
        return _fine_radius(medium.grid, factors) < medium.transport.cell_radius


def _fine_radius(grid: PlaneGrid, factors: tuple[int, ...]) -> np.ndarray:
    """Distance of each fine pixel from the cell axis, m, (f_x W_x, f_y W_y)."""
    fine_x, fine_y = (
        _fine_axis(axis, box, offset, factor)
        for axis, box, offset, factor in zip(
            (grid.x, grid.y), grid.box_axes(), grid.offset, factors, strict=True
        )
    )
    return np.hypot(fine_x[:, None], fine_y[None, :])


def _fine_runs(
    medium: NonlocalMedium | TwoBeamMedium, factors: tuple[int, ...]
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
    medium: NonlocalMedium | TwoBeamMedium, grid: PlaneGrid, box: Array, factors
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


def _restricted(intensity, factors: tuple[int, ...], restriction: str):
    """Fine intensities (..., f_x W_x, f_y W_y) on the solved window's pixels, every f_x-th and f_y-th of their own (RESTRICTIONS)."""
    fx, fy = factors
    if restriction == "sampled":
        return intensity[..., ::fx, ::fy]
    return _averaged(_averaged(intensity, fx, -2), fy, -1)
