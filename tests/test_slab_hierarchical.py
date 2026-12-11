"""The native HODLR convolution of a radial slab against the same matrix as one dense block."""

import numpy as np
import pytest
from alkalichi import native
from alkalichi.hierarchical import HierarchicalMatrix, compress

SEED = 1  # generator tables and fields
COMPRESS_RTOL = 1e-12  # relative Frobenius tolerance of compress
APPLY_RTOL = 1e-10  # relative, max norm; 100x the 1e-12 agreement measured on these sizes (review sweep, 2026-12-11)
KERNEL_RANGE = 40.0  # nodes; decay length of the test kernel
KERNEL_POWER = 1.5  # exponent of the kernel's algebraic tail
KERNEL_PEAK = 0.3  # value of the kernel on the diagonal
RATE_SCALE = 0.1  # scale of the random generator tables
NODES = (0.0, 1.0, 3.0)  # intensity nodes of the table
TAU = 0.3  # tau of the prepared slab
PEAK_INTENSITY = 2.0  # largest pixel intensity, inside NODES
DIAGONAL_RANGE = (
    0.1,
    0.5,
)  # entries of the diagonal matrix whose off-diagonal blocks are zero
DIAGONAL_CASE = (
    1100,
    128,
    3,
)  # rows, mask row length, ground states of the zero-block case
# (rows n, mask row length, ground states g, threads, mask pixels dropped at the end, levels of
# compress): 1 to 3 levels, leaves 257 to 512, n not a power of two, a mask that ends early.
CASES = [
    (513, 64, 1, 7, 0, 1),
    (1100, 128, 3, 7, 0, 2),
    (2048, 128, 8, 1, 0, 2),
    (2048, 128, 8, 16, 700, 2),
    (3000, 256, 3, 7, 0, 3),
]


def _kernel(n):
    """Algebraically decaying symmetric kernel of shape (n, n)."""
    idx = np.arange(n)
    distance = np.abs(idx[:, None] - idx[None, :])
    return KERNEL_PEAK / (1 + distance / KERNEL_RANGE) ** KERNEL_POWER


def _mask(n, row, tail):
    """Mask of ceil(n / row) rows whose first n - tail pixels (row-major) are set."""
    mask = np.zeros((-(-n // row), row))
    mask.ravel()[: n - tail] = 1
    return mask


def _applied(convolution, mask, g, threads):
    """Output of one native slab apply with the given convolution."""
    rng = np.random.default_rng(SEED)
    generator = -np.abs(rng.standard_normal((len(NODES), 1, g, g))) * RATE_SCALE
    outside = -np.abs(rng.standard_normal((1, g, g))) * RATE_SCALE
    slab_id = native.slab_create(
        mask,
        None,
        1.0,
        np.array(NODES),
        generator,
        outside,
        mask.shape,
        (0, 0),
        convolution=convolution,
        weight=np.ones(mask.shape),
    )
    try:
        intensity = np.linspace(0, PEAK_INTENSITY, mask.size).reshape(mask.shape)
        native.slab_prepare(slab_id, TAU, intensity)
        field = np.random.default_rng(SEED + 1).standard_normal((g, int(mask.sum())))
        return native.slab_apply(slab_id, 0, field, n_threads=threads)[0]
    finally:
        native.slab_destroy(slab_id)


def _relative_difference(a, b):
    """Largest absolute difference over the largest magnitude of b."""
    return np.abs(a - b).max() / np.abs(b).max()


@pytest.mark.parametrize(("n", "row", "g", "threads", "tail", "levels"), CASES)
def test_hodlr_apply_matches_dense(n, row, g, threads, tail, levels):
    matrix = compress(_kernel(n), COMPRESS_RTOL)
    assert len(matrix.left) == levels
    dense = HierarchicalMatrix(_kernel(n)[None].copy(), (), (), n)
    mask = _mask(n, row, tail)
    difference = _relative_difference(
        _applied(matrix, mask, g, threads), _applied(dense, mask, g, threads)
    )
    assert difference <= APPLY_RTOL


def test_hodlr_apply_with_zero_blocks():
    n, row, g = DIAGONAL_CASE
    kernel = np.diag(np.linspace(*DIAGONAL_RANGE, n))
    matrix = compress(kernel, COMPRESS_RTOL)
    dense = HierarchicalMatrix(kernel[None].copy(), (), (), n)
    mask = _mask(n, row, 0)
    threads = native.N_THREADS
    difference = _relative_difference(
        _applied(matrix, mask, g, threads), _applied(dense, mask, g, threads)
    )
    assert difference <= APPLY_RTOL
