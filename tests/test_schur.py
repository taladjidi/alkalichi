"""Real Schur form of native/cpu/schur.h (the pole setup's eigen step); needs only a C++ compiler.

tests/native/schur_check.cpp is built with native/cpu/schur.cpp alone, so it runs without the
extension. Checked against closed forms and against scipy.linalg.schur (LAPACK dgees: dgehrd,
dorghr, then dlahqr below order 75), the LAPACK path schur.cpp replaces.
"""

import pathlib
import subprocess

import numpy as np
import pytest
import scipy.linalg
from conftest import COMPILER

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCHUR_CHECK = ROOT / "tests" / "native" / "schur_check.cpp"
SCHUR_SOURCE = ROOT / "native" / "cpu" / "schur.cpp"
INCLUDE = ROOT / "native" / "cpu"  # schur.h
COMPILE_FLAGS = ("-std=c++20", "-O1")
CHECK_TIMEOUT = 60.0  # s; the check runs in well under 1 s
SEED = 20261203  # random matrices
ORDER = 17  # rank_oe of the owner cell (benchmarks/bench_stages.py sizes)
ORDERS = (1, 2, 3, 5, ORDER)  # orders of the random matrices
TRIALS = 50  # random matrices per order
SCHUR_RTOL = 2e-14  # |A Z - Z T| / max |A| and |Z^T Z - I|; measured 4.4e-15 (M3 Max)
EIGEN_RTOL = 2e-14  # closed-form eigenvalues / max |A|; measured 2.7e-15 (M3 Max)
LAPACK_RTOL = 5e-14  # eigenvalues against scipy.linalg.schur, relative to max |A|; measured 8.6e-15
REAL_EIGENVALUES = (
    3.5,
    -2.0,
    1.0,
    0.25,
    -0.125,
    7.0,
    -4.5,
    0.0,
    2.0,
)  # closed-form spectrum
COMPLEX_PAIRS = ((0.5, 2.0), (-1.0, 0.75), (3.0, 1e-3), (0.0, 5.0))  # (a, b): a +- i b
CYCLIC_SCALES = (
    1.0,
    1e-200,
    1e200,
)  # entry of the cyclic matrix: unit, and beyond dlanv2's 2^+-485


@pytest.fixture(scope="module")
def schur_binary(tmp_path_factory):
    """The schur_check driver, built once."""
    if COMPILER is None:
        pytest.skip("no C++ compiler")
    else:
        pass  # compiler found
    binary = tmp_path_factory.mktemp("schur") / "schur_check"
    subprocess.run(
        [COMPILER, *COMPILE_FLAGS, f"-I{INCLUDE}", str(SCHUR_CHECK), str(SCHUR_SOURCE),
         "-o", str(binary)],
        check=True,
    )  # fmt: skip
    return binary


def _schur(binary, matrices):
    """(info, T, wr, wi, Z) of schur_check for each square matrix."""
    lines = [str(len(matrices))]
    for a in matrices:
        lines.append(str(a.shape[0]))
        lines.extend(f"{x:.17g}" for x in a.ravel(order="F"))
    result = subprocess.run(
        [str(binary)], input="\n".join(lines), capture_output=True, text=True,
        timeout=CHECK_TIMEOUT, check=True,
    )  # fmt: skip
    values = iter(result.stdout.split())
    forms = []
    for a in matrices:
        n = a.shape[0]
        info = int(next(values))
        entries = np.array([float(next(values)) for _ in range(2 * n * n + 2 * n)])
        t = entries[: n * n].reshape(n, n, order="F")
        wr, wi = entries[n * n : n * n + n], entries[n * n + n : n * n + 2 * n]
        z = entries[n * n + 2 * n :].reshape(n, n, order="F")
        forms.append((info, t, wr, wi, z))
    return forms


def _random_matrices():
    """TRIALS standard normal matrices of each order in ORDERS."""
    rng = np.random.default_rng(SEED)
    return [rng.standard_normal((n, n)) for n in ORDERS for _ in range(TRIALS)]


def _normal_matrix():
    """Q D Q^T with Q orthogonal and D block diagonal of the closed-form spectrum, and the spectrum."""
    blocks = [np.array([[x]]) for x in REAL_EIGENVALUES]
    blocks += [np.array([[a, b], [-b, a]]) for a, b in COMPLEX_PAIRS]
    d = scipy.linalg.block_diag(*blocks)
    q, _ = np.linalg.qr(np.random.default_rng(SEED).standard_normal(d.shape))
    spectrum = list(REAL_EIGENVALUES)
    spectrum += [complex(a, s * b) for a, b in COMPLEX_PAIRS for s in (1, -1)]
    return q @ d @ q.T, np.array(spectrum)


def _distance(found, expected):
    """Largest distance from an eigenvalue of either set to the nearest one of the other."""
    gaps = np.abs(found[:, None] - expected[None, :])
    return max(np.max(np.min(gaps, axis=1)), np.max(np.min(gaps, axis=0)))


def _standard_form(t, wr, wi):
    """True iff t is quasi-triangular in dlanv2's standard form with eigenvalues wr + i wi."""
    n = t.shape[0]
    below = np.tril(t, -2)
    pairs = [j for j in range(n - 1) if t[j + 1, j] != 0.0]
    for j in pairs:
        block_ok = (
            t[j, j] == t[j + 1, j + 1]
            and np.sign(t[j, j + 1]) * np.sign(t[j + 1, j])
            < 0.0  # signs: the product underflows
            and wi[j] > 0.0
            and wi[j + 1] == -wi[j]
        )
        if not block_ok:
            return False
        else:
            pass  # a complex pair in standard form
    real = [j for j in range(n) if wi[j] == 0.0]
    return (
        not np.any(below)
        and all(pairs[i] + 1 < pairs[i + 1] for i in range(len(pairs) - 1))
        and len(real) + 2 * len(pairs) == n
        and np.array_equal(wr, np.diag(t))
    )


def test_schur_relation_on_random_matrices(schur_binary):
    """Z^T A Z = T with Z orthogonal and T in standard form, for random matrices of each order."""
    matrices = _random_matrices()
    for a, (info, t, wr, wi, z) in zip(
        matrices, _schur(schur_binary, matrices), strict=True
    ):
        scale = np.max(np.abs(a))
        assert info == 0
        assert np.max(np.abs(a @ z - z @ t)) <= SCHUR_RTOL * scale
        assert np.max(np.abs(z.T @ z - np.eye(a.shape[0]))) <= SCHUR_RTOL
        assert _standard_form(t, wr, wi)


def test_schur_eigenvalues_closed_form(schur_binary):
    """The eigenvalues of Q D Q^T are those of the block diagonal D."""
    a, spectrum = _normal_matrix()
    ((info, _, wr, wi, _),) = _schur(schur_binary, [a])
    assert info == 0
    assert _distance(wr + 1j * wi, spectrum) <= EIGEN_RTOL * np.max(np.abs(a))


def test_schur_two_by_two_closed_forms(schur_binary):
    """[[1, 2], [3, 4]] has (5 +- sqrt 33) / 2; [[0, 1], [-1, 0]] is already standard (+- i)."""
    real = np.array([[1.0, 2.0], [3.0, 4.0]])
    rotation = np.array([[0.0, 1.0], [-1.0, 0.0]])
    (info_r, t_r, wr_r, wi_r, _), (info_c, t_c, wr_c, wi_c, z_c) = _schur(
        schur_binary, [real, rotation]
    )
    assert info_r == info_c == 0
    roots = np.sort((5.0 + np.array([-1.0, 1.0]) * np.sqrt(33.0)) / 2.0)
    assert np.max(np.abs(np.sort(wr_r) - roots)) <= EIGEN_RTOL * np.max(np.abs(real))
    assert np.array_equal(wi_r, [0.0, 0.0]) and t_r[1, 0] == 0.0
    assert np.array_equal(t_c, rotation) and np.array_equal(z_c, np.eye(2))
    assert np.array_equal(wr_c, [0.0, 0.0]) and np.array_equal(wi_c, [1.0, -1.0])


def test_schur_cyclic_matrix_needs_exceptional_shifts(schur_binary):
    """The cyclic permutation matrix has the roots of unity; its standard shifts are zero.

    The matrix is orthogonal and Hessenberg, so a double-shift sweep with the zero shifts of its
    trailing block leaves it unchanged: it converges only through dlahqr's exceptional shifts.
    """
    cyclic = np.roll(np.eye(ORDER), 1, axis=0)
    roots = np.exp(2j * np.pi * np.arange(ORDER) / ORDER)
    matrices = [scale * cyclic for scale in CYCLIC_SCALES]
    for scale, a, (info, t, wr, wi, z) in zip(
        CYCLIC_SCALES, matrices, _schur(schur_binary, matrices), strict=True
    ):
        assert info == 0
        assert np.max(np.abs(a @ z - z @ t)) <= SCHUR_RTOL * scale
        assert np.max(np.abs(z.T @ z - np.eye(ORDER))) <= SCHUR_RTOL
        assert _standard_form(t, wr, wi)
        assert _distance((wr + 1j * wi) / scale, roots) <= EIGEN_RTOL


def test_schur_triangular_is_unchanged(schur_binary):
    """An upper triangular matrix is its own Schur form: T = A and Z = I exactly."""
    a = np.triu(np.random.default_rng(SEED).standard_normal((ORDER, ORDER)))
    ((info, t, wr, wi, z),) = _schur(schur_binary, [a])
    assert info == 0
    assert np.array_equal(t, a) and np.array_equal(z, np.eye(ORDER))
    assert np.array_equal(wr, np.diag(a)) and not np.any(wi)


def test_schur_matches_lapack(schur_binary):
    """The eigenvalues agree with scipy.linalg.schur (dgehrd, dorghr, dlahqr).

    T itself is not compared: a 2 x 2 block in standard form is unique only up to a rotation by
    90 degrees, and rounding picks one (|T| differs by O(max |A|) in some matrices).
    """
    matrices = _random_matrices()
    for a, (_, _, wr, wi, _) in zip(
        matrices, _schur(schur_binary, matrices), strict=True
    ):
        t_lapack = scipy.linalg.schur(a, output="real")[0]
        eigen = scipy.linalg.eigvals(t_lapack)
        assert _distance(wr + 1j * wi, eigen) <= LAPACK_RTOL * np.max(np.abs(a))
