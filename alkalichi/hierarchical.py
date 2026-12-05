"""Hierarchical off-diagonal low-rank (HODLR) form of a dense square matrix, and its product.

The matrix, padded with zeros to leaf 2^L rows, is halved L times. The two off-diagonal
blocks of each split are stored as thin factors left @ right and the 2^L diagonal blocks of
leaf rows stay dense (Ambikasaran et al., IEEE TPAMI 38, 252 (2016), sec. III,
https://arxiv.org/abs/1403.6015). Each block is factored from a random sample of its range,
then an SVD of its projection on that range (Halko, Martinsson & Tropp, SIAM Rev. 53, 217
(2011), sec. 4 and 5.1, https://arxiv.org/abs/0909.4061), and truncated so that the whole
matrix keeps ||A - A_H||_F <= rtol ||A||_F. For off-diagonal ranks k, the product with b
fields costs about 2 b n (leaf + 2 k L) flops and reads n (leaf + 2 k L) numbers, against
2 b n^2 flops and n^2 numbers for the dense matrix.
"""

import math
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jax import Array, tree_util

LEAF_SIZE = 512  # rows of the largest dense diagonal block; fastest of 128-2048 for the radial convolution of 8 fields at n = 1024, 2048, 4096 (Apple M3 Max CPU, float64, measured 2026-12-02)
FIRST_SAMPLES = 64  # random columns of the first range sample of a block, doubled until it holds the block; off-diagonal ranks of the radial convolution are 28-33 at n = 1024-4096, rtol 1e-12 (measured)
MATRIX_NDIM = 2  # a matrix is a 2D array
SEED = 0  # seed of the range samples, so that the factors are reproducible
RANGE_SHARE = 0.5  # fraction of a block's error allowed to its range sample; the truncated singular values get what the sample leaves


@dataclass(frozen=True)
class HierarchicalMatrix:
    """Square matrix A in HODLR form, padded with zeros to N = leaf 2^L rows.

    A JAX pytree: the blocks are its leaves, the number of rows is static.

    Level l = 0 .. L-1 splits A into 2^l pairs of halves of h = N / 2^(l+1) rows. The block
    of the rows of half c of pair p and the columns of its other half is
    left[l][p, c] @ right[l][p, 1 - c].

    Attributes:
        diagonal: Dense diagonal blocks, (2^L, leaf, leaf).
        left: Left factors of each level, (2^l, 2, h, k_l), for the rows of half c.
        right: Right factors of each level, (2^l, 2, k_l, h), for the columns of half c.
        rows: Rows n of A before padding.
    """

    diagonal: np.ndarray | Array
    left: tuple[np.ndarray | Array, ...]
    right: tuple[np.ndarray | Array, ...]
    rows: int


tree_util.register_dataclass(
    HierarchicalMatrix, data_fields=["diagonal", "left", "right"], meta_fields=["rows"]
)


def compress(matrix: np.ndarray, rtol: float) -> HierarchicalMatrix:
    """HODLR form A_H of a square matrix A with ||A - A_H||_F <= rtol ||A||_F.

    An off-diagonal block of h rows gets the error rtol ||A||_F h / N: the 2^(l+1) blocks of
    level l add up to rtol^2 ||A||_F^2 / 2^(l+1) in squares, all the levels to less than
    rtol^2 ||A||_F^2. A matrix of at most LEAF_SIZE rows stays one dense block, and so does
    one whose factors would store at least n^2 numbers (full-rank off-diagonal blocks).

    Args:
        matrix: Square real matrix A, (n, n).
        rtol: Relative Frobenius error allowed, > 0.

    Returns:
        The HierarchicalMatrix, as numpy arrays.

    Raises:
        ValueError: If the matrix is not square or not finite, or rtol is not positive.
    """
    matrix = np.asarray(matrix, dtype=float)
    square = matrix.ndim == MATRIX_NDIM and matrix.shape[0] == matrix.shape[1]
    if not (square and rtol > 0 and np.all(np.isfinite(matrix))):
        raise ValueError(
            f"need a square finite matrix and rtol > 0, got shape {matrix.shape}, rtol {rtol}"
        )
    else:
        pass
    levels, leaf = _layout(matrix.shape[0])
    size = leaf * 2**levels
    padded = np.pad(matrix, (0, size - matrix.shape[0]))
    scale = rtol * float(np.linalg.norm(matrix)) / size
    rng = np.random.default_rng(SEED)
    diagonal = np.stack(
        [padded[i : i + leaf, i : i + leaf] for i in range(0, size, leaf)]
    )
    factors = [
        _level_factors(padded, size // 2 ** (level + 1), scale, rng)
        for level in range(levels)
    ]
    stored = diagonal.size + sum(left.size + right.size for left, right in factors)
    if stored >= matrix.size:
        return HierarchicalMatrix(matrix[None].copy(), (), (), matrix.shape[0])
    else:
        return HierarchicalMatrix(
            diagonal,
            tuple(left for left, _ in factors),
            tuple(right for _, right in factors),
            matrix.shape[0],
        )


def _layout(n: int) -> tuple[int, int]:
    """Levels L and leaf rows of an n-row matrix: the fewest halvings to leaf <= LEAF_SIZE."""
    levels = (-(-n // LEAF_SIZE) - 1).bit_length()
    return levels, -(-n // 2**levels)


def _level_factors(
    padded: np.ndarray, half: int, scale: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Left (pairs, 2, half, k) and right (pairs, 2, k, half) factors of one level.

    k is the largest rank of the level's blocks; the smaller ones are padded with zeros.
    """
    pairs = padded.shape[0] // (2 * half)
    blocks = [
        [
            _low_rank(_off_diagonal(padded, half, pair, row_half), scale * half, rng)
            for row_half in (0, 1)
        ]
        for pair in range(pairs)
    ]
    rank = max(u.shape[1] for row in blocks for u, _ in row)
    left, right = np.zeros((pairs, 2, half, rank)), np.zeros((pairs, 2, rank, half))
    for pair, row in enumerate(blocks):
        for row_half, (u, v) in enumerate(row):
            left[pair, row_half, :, : u.shape[1]] = u
            right[pair, 1 - row_half, : v.shape[0]] = v
    return left, right


def _off_diagonal(
    padded: np.ndarray, half: int, pair: int, row_half: int
) -> np.ndarray:
    """Block of the rows of half row_half of a pair and the columns of its other half."""
    start = 2 * pair * half
    rows, columns = start + row_half * half, start + (1 - row_half) * half
    return padded[rows : rows + half, columns : columns + half]


def _low_rank(
    block: np.ndarray, tolerance: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Factors u (h, k), v (k, h) of the fewest columns k with ||block - u v||_F <= tolerance.

    With Q, B = Q^T block and the residual of _range, B = U S V^T keeps the leading singular
    triplets whose dropped tail fits in the error left by the residual.
    """
    basis, projected, residual = _range(block, RANGE_SHARE * tolerance, rng)
    vectors, singular, right = np.linalg.svd(projected, full_matrices=False)
    tail = np.sqrt(np.cumsum(singular[::-1] ** 2))[::-1]  # tail[i] = ||singular[i:]||
    budget = math.sqrt(max(tolerance**2 - residual**2, 0.0))
    rank = int(np.count_nonzero(tail > budget))
    return (basis @ vectors[:, :rank]) * singular[:rank], right[:rank]


def _range(
    block: np.ndarray, tolerance: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, float]:
    """Orthonormal basis Q of a random sample of the block's range, Q^T block, ||block - Q Q^T block||_F.

    The sample starts at FIRST_SAMPLES columns and doubles until the residual is within
    tolerance, or until it has as many columns as the block, where Q Q^T block is the block
    to rounding.
    """
    full = min(block.shape[0], block.shape[1])
    samples = min(FIRST_SAMPLES, full)
    basis, projected, residual = _sampled_range(block, samples, rng)
    while residual > tolerance and samples < full:
        samples = min(2 * samples, full)
        basis, projected, residual = _sampled_range(block, samples, rng)
    return basis, projected, residual


def _sampled_range(
    block: np.ndarray, samples: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, float]:
    """Q of block @ (Gaussian samples columns), Q^T block and the Frobenius residual."""
    basis, _ = np.linalg.qr(block @ rng.standard_normal((block.shape[1], samples)))
    projected = basis.T @ block
    return basis, projected, float(np.linalg.norm(block - basis @ projected))


def product(field, matrix: HierarchicalMatrix) -> Array:
    """A applied to every field along the last axis: (..., n) -> (..., n), field @ A^T.

    The fields become the columns of an (N, batch) array, so that each level is two batched
    matrix products over its blocks.

    Args:
        field: Fields, (..., n).
        matrix: A in HODLR form, of n rows before padding.

    Returns:
        A field for each field, (..., n).

    Raises:
        ValueError: If the fields do not have n nodes.
    """
    n = field.shape[-1]
    if n != matrix.rows:
        raise ValueError(f"fields of {n} nodes for a matrix of {matrix.rows} rows")
    pieces, leaf, _ = matrix.diagonal.shape
    size = pieces * leaf
    columns = jnp.pad(jnp.reshape(field, (-1, n)).T, ((0, size - n), (0, 0)))
    batch = columns.shape[1]
    result = jnp.einsum(
        "pst,ptb->psb", matrix.diagonal, columns.reshape(pieces, leaf, batch)
    ).reshape(size, batch)
    for left, right in zip(matrix.left, matrix.right, strict=True):
        result = result + _off_diagonal_product(columns, left, right)
    return result[:n].T.reshape(field.shape)


def _off_diagonal_product(columns: Array, left, right) -> Array:
    """One level's off-diagonal blocks on the columns: each half gets its pair's other half."""
    pairs, _, half, _ = left.shape
    size, batch = columns.shape
    sent = jnp.einsum("pcks,pcsb->pckb", right, columns.reshape(pairs, 2, half, batch))
    return jnp.einsum("pcsk,pckb->pcsb", left, sent[:, ::-1]).reshape(size, batch)
