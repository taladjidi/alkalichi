import numpy as np
import pytest
from alkalichi.hierarchical import LEAF_SIZE, compress, product

PADDED_SIZE = 1301  # rows: 3 leaves of 326 and 3 rows of zero padding at LEAF_SIZE 512
SMALL_SIZE = 100  # rows of a matrix kept as one dense block
CAUCHY_WIDTH = 0.05  # width of the smooth kernel 1 / (1 + (dx / width)^2) on [0, 1]
TRANSPOSE_GAP = 0.01  # floor of max |A^T f - A f| / max |A f|; measured 0.049
PRODUCT_RTOL = 1e-9  # max |A_H f - A f| / max |A f| at rtol 1e-10; measured 1.8e-10
LOOSE_RTOL = 1e-6  # compress rtol of the coarse Frobenius bound and of the shape checks
TIGHT_RTOL = 1e-10  # compress rtol of the product tests (PRODUCT_RTOL)
DIAGONAL_RTOL = (
    1e-12  # compress rtol of the diagonal matrix, whose off-diagonal blocks are 0
)
DENSE_RTOL = (
    1e-14  # a dense block is the matrix itself: product(I) rounds it by <= 1 ulp
)


def _cauchy_matrix(size):
    nodes = np.sort(np.random.default_rng(3).uniform(0.0, 1.0, size))
    return 1 / (1 + ((nodes[:, None] - nodes[None, :]) / CAUCHY_WIDTH) ** 2)


def _skewed_matrix(size):
    """A matrix far from symmetric: a product with its transpose would not pass for it."""
    return _cauchy_matrix(size) * np.linspace(1.0, 2.0, size)[None, :]


def _dense(hierarchical, size):
    """A_H as a dense matrix: product(I) holds the columns of A_H as rows."""
    return np.asarray(product(np.eye(size), hierarchical)).T


@pytest.mark.parametrize("rtol", [LOOSE_RTOL, TIGHT_RTOL])
def test_compress_meets_frobenius_bound(rtol):
    matrix = _cauchy_matrix(PADDED_SIZE)
    hierarchical = compress(matrix, rtol)
    error = np.linalg.norm(_dense(hierarchical, PADDED_SIZE) - matrix)
    assert len(hierarchical.left) == 2  # 1301 > 2 LEAF_SIZE: two levels
    assert all(left.shape[-1] < left.shape[-2] for left in hierarchical.left)
    assert error <= rtol * np.linalg.norm(matrix)


def test_product_keeps_batch_shape():
    matrix = _cauchy_matrix(PADDED_SIZE)
    hierarchical = compress(matrix, TIGHT_RTOL)
    fields = np.random.default_rng(4).standard_normal((2, 3, PADDED_SIZE))
    expected = fields @ matrix.T
    for field, reference in ((fields, expected), (fields[0, 0], expected[0, 0])):
        result = np.asarray(product(field, hierarchical))
        assert result.shape == field.shape
        np.testing.assert_allclose(
            result, reference, rtol=0, atol=PRODUCT_RTOL * np.max(np.abs(reference))
        )


def test_product_of_a_non_symmetric_matrix():
    matrix = _skewed_matrix(PADDED_SIZE)
    field = np.random.default_rng(6).standard_normal(PADDED_SIZE)
    result = np.asarray(product(field, compress(matrix, TIGHT_RTOL)))
    expected = matrix @ field
    scale = np.max(np.abs(expected))
    assert np.max(np.abs(field @ matrix - expected)) > TRANSPOSE_GAP * scale
    np.testing.assert_allclose(result, expected, rtol=0, atol=PRODUCT_RTOL * scale)


@pytest.mark.parametrize("nodes", [1000, PADDED_SIZE + 1, PADDED_SIZE + 3])
def test_product_rejects_fields_of_another_length(nodes):
    hierarchical = compress(_cauchy_matrix(PADDED_SIZE), LOOSE_RTOL)
    with pytest.raises(ValueError, match="nodes"):
        product(np.ones(nodes), hierarchical)


def test_small_matrix_stays_dense():
    matrix = _cauchy_matrix(SMALL_SIZE)
    hierarchical = compress(matrix, TIGHT_RTOL)
    assert hierarchical.left == ()
    assert hierarchical.diagonal.shape == (1, SMALL_SIZE, SMALL_SIZE)
    np.testing.assert_allclose(
        _dense(hierarchical, SMALL_SIZE), matrix, rtol=DENSE_RTOL
    )


def test_full_rank_matrix_stays_dense():
    # White noise has full-rank off-diagonal blocks: factors would hold 1.75 n^2 (measured).
    matrix = np.random.default_rng(7).standard_normal((PADDED_SIZE, PADDED_SIZE))
    hierarchical = compress(matrix, TIGHT_RTOL)
    assert hierarchical.left == ()
    assert hierarchical.diagonal.shape == (1, PADDED_SIZE, PADDED_SIZE)
    np.testing.assert_allclose(
        _dense(hierarchical, PADDED_SIZE), matrix, rtol=0, atol=0
    )


def test_diagonal_matrix_has_rank_zero_blocks():
    diagonal = np.random.default_rng(5).uniform(1.0, 2.0, 2 * LEAF_SIZE + 1)
    hierarchical = compress(np.diag(diagonal), DIAGONAL_RTOL)

    assert all(left.shape[-1] == 0 for left in hierarchical.left)
    np.testing.assert_allclose(
        _dense(hierarchical, diagonal.size), np.diag(diagonal), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    ("matrix", "rtol"),
    [
        (np.ones((3, 4)), 1e-6),
        (np.ones(3), 1e-6),
        (np.eye(3), 0.0),
        (np.diag([1.0, np.nan, 1.0]), 1e-6),
    ],
)
def test_compress_rejects_bad_input(matrix, rtol):
    with pytest.raises(ValueError, match="square finite matrix"):
        compress(matrix, rtol)
