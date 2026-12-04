"""Real Schur form of native/cpu/schur.h and the pole setup around it; needs only a C++ compiler.

tests/native/schur_check.cpp is built with native/cpu/schur.cpp alone, so it runs without the
extension. Checked against closed forms and against scipy.linalg.schur (LAPACK dgees: dgehrd,
dorghr, then dlahqr below order 75), the LAPACK path schur.cpp replaces. tests/native/pole_check.cpp
runs the Schur path of ak_poles (native/cpu/poles.cpp) on reduced systems it sets directly: the
fallbacks no physical system reaches, the ranks 1 and 2 of the 2 x 2 closed form, and
std::bad_alloc. Both drivers are built with the flags of the library (CMakeLists.txt).
"""

import pathlib
import platform
import subprocess
import sys

import numpy as np
import pytest
import scipy.linalg
from alkalichi.native import AK_OK, AK_STATUS_NAMES
from conftest import COMPILER, STATUS_FALLBACK, STATUS_POLES

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCHUR_CHECK = ROOT / "tests" / "native" / "schur_check.cpp"
POLE_CHECK = ROOT / "tests" / "native" / "pole_check.cpp"
CPU = ROOT / "native" / "cpu"
SCHUR_SOURCE = CPU / "schur.cpp"
NONCONVERGENT_SCHUR = (
    ROOT / "tests" / "native" / "schur_nonconvergent.cpp"
)  # info = n always
POLE_SOURCES = tuple(
    CPU / f"{name}.cpp" for name in ("poles", "checks", "pool", "lapack")
)
INCLUDES = (CPU, ROOT / "native" / "include")  # schur.h, poles.h; alkalichi/backend.h
LIBRARY_FLAGS = (
    "-std=c++20",
    "-O3",
    "-fno-math-errno",
    "-ffp-contract=fast",
)  # CMakeLists.txt
APPLE_ARM_FLAGS = (
    "-mcpu=apple-m1",
)  # CMakeLists.txt: fixed ISA baseline of Apple arm64
ARM_FLAGS = ("-march=armv8.2-a",)  # CMakeLists.txt: of other arm64 systems
CHECK_TIMEOUT = 60.0  # s; the check runs in well under 1 s
SEED = 20261203  # random matrices
ORDER = 17  # rank_oe of the owner cell (benchmarks/bench_stages.py sizes)
ORDERS = (1, 2, 3, 5, ORDER)  # orders of the random matrices
TRIALS = 50  # random matrices per order
SCHUR_RTOL = 2e-14  # |A Z - Z T| / max |A| and |Z^T Z - I|; measured 4.4e-15 (M3 Max)
EIGEN_RTOL = 2e-14  # closed-form eigenvalues / max |A|; measured 2.7e-15 (M3 Max)
LAPACK_RTOL = 5e-14  # eigenvalues against scipy.linalg.schur, relative to max |A|; measured 8.6e-15
SCHUR_ROWS = 3  # rows [q, Re t, Im t] the pole setup carries (poles.cpp SCHUR_ROWS)
ROWS_RTOL = 2e-14  # |r Z - r (Z of the r = I run)| / max |r|; measured 1.9e-15 (M3 Max)
OVERFLOW_SCALE = (
    1e308  # entries near DBL_MAX: the QR sweep overflows and dlahqr does not converge
)
OVERFLOW_PATTERN = (
    (1.0, -1.0, 1.0),
    (1.0, 1.0, -1.0),
    (-1.0, 1.0, 1.0),
)  # x OVERFLOW_SCALE: info 3
POLE_RTOL = 1e-14  # mu, gamma, sum gamma = slope against numpy eigenvectors; measured 9.3e-16 (M3 Max)
AK_E_MEMORY = AK_STATUS_NAMES.index("AK_E_MEMORY")  # ak_status (alkalichi/native.py)
POLE_CODES = 3  # integers per case of pole_check's poles mode: schur info, ak_poles return, status
NONCONVERGENT_DIAGONAL = (
    1.0,
    2.0,
    3.0,
)  # M: Z = I, cond = 1, so only info > 0 can fall back
COND_MAX_DEFAULT = 0.0  # ak_context.cond_max: 0 selects 1e8 (backend.h)
LOW_RANKS = (1, 2)  # ranks of the closed-form poles of _two_by_two_poles
DOUBLE_EIGENVALUE = 1.5  # a of the degenerate k = 2 cases diag(a, a) and the Jordan block [[a, 1], [0, a]]
GETRS_DIFFER = 0  # solutions of the getrs mode that differ in any bit (small.h claim)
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
    _build(binary, SCHUR_CHECK, SCHUR_SOURCE)
    return binary


@pytest.fixture(scope="module")
def pole_binary(tmp_path_factory):
    """The pole_check driver, built once."""
    if COMPILER is None:
        pytest.skip("no C++ compiler")
    else:
        pass  # compiler found
    binary = tmp_path_factory.mktemp("poles") / "pole_check"
    _build(binary, POLE_CHECK, *POLE_SOURCES, SCHUR_SOURCE, "-pthread")
    return binary


@pytest.fixture(scope="module")
def nonconvergent_binary(tmp_path_factory):
    """pole_check linked with tests/native/schur_nonconvergent.cpp instead of schur.cpp."""
    if COMPILER is None:
        pytest.skip("no C++ compiler")
    else:
        pass  # compiler found
    binary = tmp_path_factory.mktemp("nonconvergent") / "pole_check"
    _build(binary, POLE_CHECK, *POLE_SOURCES, NONCONVERGENT_SCHUR, "-pthread")
    return binary


def _isa_flags():
    """The -mcpu or -march flag CMakeLists.txt adds on this platform (none on x86_64)."""
    match (sys.platform, platform.machine()):
        case ("darwin", "arm64"):
            return APPLE_ARM_FLAGS
        case (_, "arm64" | "aarch64"):
            return ARM_FLAGS
        case _:
            return ()


def _build(binary, *sources):
    """Compiles the sources (and extra flags) into binary with the flags of the library."""
    includes = [f"-I{path}" for path in INCLUDES]
    subprocess.run(
        [COMPILER, *LIBRARY_FLAGS, *_isa_flags(), *includes, *map(str, sources), "-o", str(binary)],
        check=True,
    )  # fmt: skip


def _schur(binary, matrices, rows=None):
    """(info, T, wr, wi, r Z) of schur_check for each square matrix and its rows r (default I)."""
    rows = [np.eye(a.shape[0]) for a in matrices] if rows is None else rows
    lines = [str(len(matrices))]
    for a, r in zip(matrices, rows, strict=True):
        lines.append(f"{a.shape[0]} {r.shape[0]}")
        lines.extend(f"{x:.17g}" for x in a.ravel(order="F"))
        lines.extend(f"{x:.17g}" for x in r.ravel(order="F"))
    result = subprocess.run(
        [str(binary)], input="\n".join(lines), capture_output=True, text=True,
        timeout=CHECK_TIMEOUT, check=True,
    )  # fmt: skip
    values = iter(result.stdout.split())
    forms = []
    for a, r in zip(matrices, rows, strict=True):
        n, nz = a.shape[0], r.shape[0]
        info = int(next(values))
        entries = np.array([float(next(values)) for _ in range(n * n + 2 * n + nz * n)])
        t = entries[: n * n].reshape(n, n, order="F")
        wr, wi = entries[n * n : n * n + n], entries[n * n + n : n * n + 2 * n]
        rz = entries[n * n + 2 * n :].reshape(nz, n, order="F")
        forms.append((info, t, wr, wi, rz))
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


def test_schur_carries_three_rows(schur_binary):
    """The 3 x n rows of the pole setup become r Z, and T does not depend on the rows carried."""
    rng = np.random.default_rng(SEED)
    matrices = _random_matrices()
    rows = [rng.standard_normal((SCHUR_ROWS, a.shape[0])) for a in matrices]
    square = _schur(schur_binary, matrices)
    carried = _schur(schur_binary, matrices, rows)
    for r, (info, t, wr, wi, z), (info_r, t_r, wr_r, wi_r, rz) in zip(
        rows, square, carried, strict=True
    ):
        assert info == info_r == 0
        assert (
            np.array_equal(t, t_r)
            and np.array_equal(wr, wr_r)
            and np.array_equal(wi, wi_r)
        )
        assert np.max(np.abs(rz - r @ z)) <= ROWS_RTOL * np.max(np.abs(r))


def test_schur_overflow_does_not_converge(schur_binary):
    """Entries near DBL_MAX overflow the QR sweep: info > 0, the pole setup's fallback signal."""
    a = OVERFLOW_SCALE * np.array(OVERFLOW_PATTERN)
    ((info, _, _, _, _),) = _schur(schur_binary, [a])
    assert 1 <= info <= a.shape[0]


def test_schur_real_eigenvalues_have_positive_zero_wi(schur_binary):
    """Every real eigenvalue has wi = +0, as dlanv2 stores RT1I = RT2I = 0 for a split block.

    LAPACK 3.12.1 SRC/dlanv2.f lines 301-307:
    https://github.com/Reference-LAPACK/lapack/blob/6ec7f2bc4ecf4c4a93496aa2fa519575bc0e39ca/SRC/dlanv2.f#L301-L307
    """
    matrices = _random_matrices()
    for info, _, _, wi, _ in _schur(schur_binary, matrices):
        assert info == 0
        assert not np.any(np.signbit(wi[wi == 0.0]))


def _poles(binary, cases):
    """Outputs of pole_check's poles mode for each case (m, q, t, cond_max).

    Returns per case (schur_info, ak_poles status, class status, slope, cubic, mu, gamma).
    """
    lines = [str(len(cases))]
    for m, q, t, cond_max in cases:
        lines.append(f"{m.shape[0]} {cond_max:.17g}")
        lines.extend(f"{x:.17g}" for x in m.ravel(order="F"))
        lines.extend(f"{x:.17g}" for x in q)
        lines.extend(f"{x:.17g}" for x in np.column_stack([t.real, t.imag]).ravel())
    result = subprocess.run(
        [str(binary), "poles"], input="\n".join(lines), capture_output=True, text=True,
        timeout=CHECK_TIMEOUT, check=True,
    )  # fmt: skip
    values = iter(result.stdout.split())
    outputs = []
    for m, _, _, _ in cases:
        k = m.shape[0]
        codes = [int(next(values)) for _ in range(POLE_CODES)]
        parts = np.array([float(next(values)) for _ in range(2 * (2 + 2 * k))])
        complex_values = parts[0::2] + 1j * parts[1::2]
        outputs.append(
            (*codes, complex_values[0], complex_values[1], complex_values[2 : 2 + k],
             complex_values[2 + k :])
        )  # fmt: skip
    return outputs


def _two_by_two_poles(m, q, t):
    """mu_j and gamma_j of a 1 x 1 or 2 x 2 m in closed form, sorted by mu.

    mu_+- = (tr +- sqrt(tr^2 - 4 det)) / 2 and gamma_j = t adj(mu_j I - m) q / (mu_j - mu_other),
    the residue of t (z I - m)^-1 q at its simple pole mu_j; adj([[a, b], [c, d]]) = [[d, -b], [-c, a]].
    """
    if m.shape[0] == 1:
        return m[0], np.array([t[0] * q[0]])
    else:
        trace, det = np.trace(m), np.linalg.det(m)
        root = np.sqrt(complex(trace**2 - 4.0 * det))
        mu = np.array([(trace - root) / 2.0, (trace + root) / 2.0])
        gamma = []
        for j in range(2):
            (a, b), (c, d) = mu[j] * np.eye(2) - m
            gamma.append(t @ np.array([[d, -b], [-c, a]]) @ q / (mu[j] - mu[1 - j]))
        order = np.argsort(mu)
        return mu[order], np.array(gamma)[order]


def _closed_form_poles(m, q, t):
    """mu_j and gamma_j = (t v_j)(w_j q) / (w_j v_j) from the eigenvectors of m, sorted by mu."""
    mu, left, right = scipy.linalg.eig(m, left=True, right=True)
    w = left.conj()  # rows w_j: w_j m = mu_j w_j
    gamma = (t @ right) * (q @ w) / np.sum(w * right, axis=0)
    order = np.argsort(mu)
    return mu[order], gamma[order]


def test_pole_setup_falls_back_when_qr_does_not_converge(
    pole_binary, nonconvergent_binary
):
    """When dlahqr returns info > 0 the class is AK_CLASS_FALLBACK (mu = gamma = 0), not an error.

    The matrices that make the real dlahqr fail (test_schur_overflow_does_not_converge) also fail
    the cond check, so schur.cpp is replaced by a double (tests/native/schur_nonconvergent.cpp)
    that returns info = k. On a diagonal M the residues are exact and
    cond = 1: the same class gives poles with the real Schur step, so only info decides.
    """
    m = np.diag(NONCONVERGENT_DIAGONAL)
    k = m.shape[0]
    case = (m, np.ones(k), np.ones(k, dtype=complex), COND_MAX_DEFAULT)
    ((info, run, status, slope, cubic, mu, gamma),) = _poles(
        nonconvergent_binary, [case]
    )
    ((info_real, _, status_real, *_),) = _poles(pole_binary, [case])
    assert info == k and info_real == 0 and status_real == STATUS_POLES
    assert run == AK_OK and status == STATUS_FALLBACK
    assert not np.any(mu) and not np.any(gamma)
    assert np.isfinite(slope) and np.isfinite(cubic)


def test_pole_setup_falls_back_on_nan_residue(pole_binary):
    """A NaN cond fails cond <= cond_max even at cond_max = inf; the same class at 1 does not.

    M = [[1, s, 0], [0, 1, 0], [0, 0, 2]] is triangular, so its Schur form is itself (info 0).
    The double eigenvalue 1 clamps the denominators to ULP: at s = 1e308 an eigenvector entry
    overflows to inf and inf x 0 gives a NaN cond; at s = 1 every entry stays finite.
    """
    cases = []
    for s in (OVERFLOW_SCALE, 1.0):
        m = np.array([[1.0, s, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]])
        cases.append((m, np.array([0.0, 0.0, 1.0]), np.ones(3, dtype=complex), np.inf))
    overflow, finite = _poles(pole_binary, cases)
    assert overflow[:POLE_CODES] == (0, AK_OK, STATUS_FALLBACK)
    assert finite[:POLE_CODES] == (0, AK_OK, STATUS_POLES)


@pytest.mark.parametrize(
    "m",
    [
        pytest.param(np.array([[-0.5]]), id="k1"),
        pytest.param(np.array([[0.0]]), id="k1-zero"),
        pytest.param(np.array([[1.0, 2.0], [0.5, 3.0]]), id="k2-real"),
        pytest.param(np.array([[0.5, 2.0], [-1.0, 0.5]]), id="k2-pair"),
        pytest.param(np.random.default_rng(SEED).standard_normal((3, 3)), id="k3"),
    ],
)
def test_pole_kernels_at_low_rank(pole_binary, m):
    """ak_poles gives the closed-form poles at k = 1 and 2 (MIN_RANK = 1, native/cpu/checks.cpp)."""
    k = m.shape[0]
    rng = np.random.default_rng(SEED + k)
    q = rng.standard_normal(k)
    t = rng.standard_normal(k) + 1j * rng.standard_normal(k)
    ((_, run, status, slope, _, mu, gamma),) = _poles(
        pole_binary, [(m, q, t, COND_MAX_DEFAULT)]
    )
    mu_closed, gamma_closed = _closed_form_poles(m, q, t)
    if k in LOW_RANKS:
        mu_analytic, gamma_analytic = _two_by_two_poles(m, q, t)
        assert np.max(np.abs(mu_analytic - mu_closed)) <= POLE_RTOL * np.max(np.abs(m))
        assert np.max(np.abs(gamma_analytic - gamma_closed)) <= POLE_RTOL * np.max(
            np.abs(gamma_closed)
        )
        mu_closed, gamma_closed = mu_analytic, gamma_analytic
    else:
        pass  # k = 3: no closed form, numpy eigenvectors only
    order = np.argsort(mu)
    assert run == AK_OK and status == STATUS_POLES
    assert np.max(np.abs(mu[order] - mu_closed)) <= POLE_RTOL * np.max(np.abs(m))
    assert np.max(np.abs(gamma[order] - gamma_closed)) <= POLE_RTOL * np.max(
        np.abs(gamma_closed)
    )
    assert abs(np.sum(gamma) - slope) <= POLE_RTOL * np.max(np.abs(gamma_closed))


@pytest.mark.parametrize(
    ("m", "expected"),
    [
        pytest.param(np.diag([DOUBLE_EIGENVALUE] * 2), STATUS_POLES, id="double"),
        pytest.param(
            np.array([[DOUBLE_EIGENVALUE, 1.0], [0.0, DOUBLE_EIGENVALUE]]),
            STATUS_FALLBACK,
            id="jordan",
        ),
    ],
)
def test_pole_kernels_at_double_pole(pole_binary, m, expected):
    """A double eigenvalue a at k = 2: one double pole if M is diagonalizable, else the fallback.

    diag(a, a) has the residue t q at a; the Jordan block has no eigenvector basis, so its cond
    fails and mu = gamma = 0. Both keep slope = t q and cubic = t M q, the 1/z and 1/z^2
    coefficients of t (z I - M)^-1 q at large z.
    """
    k = m.shape[0]
    rng = np.random.default_rng(SEED + k)
    q = rng.standard_normal(k)
    t = rng.standard_normal(k) + 1j * rng.standard_normal(k)
    ((info, run, status, slope, cubic, mu, gamma),) = _poles(
        pole_binary, [(m, q, t, COND_MAX_DEFAULT)]
    )
    scale = abs(t) @ abs(m) @ abs(q)
    assert (info, run, status) == (0, AK_OK, expected)
    assert abs(slope - t @ q) <= POLE_RTOL * abs(t) @ abs(q)
    assert abs(cubic - t @ m @ q) <= POLE_RTOL * scale
    if expected == STATUS_POLES:
        assert np.all(mu == DOUBLE_EIGENVALUE)
        assert abs(np.sum(gamma) - t @ q) <= POLE_RTOL * abs(t) @ abs(q)
    else:
        assert not np.any(mu) and not np.any(gamma)


def test_pole_setup_bad_alloc_is_memory_error(pole_binary):
    """std::bad_alloc in the scratch of a class gives AK_E_MEMORY, inline and on the pool.

    Per pass (1 thread, then 2): ak_poles on a warm plan, then on a plan of new sizes while every
    operator new throws, then on the same plan unarmed.
    """
    result = subprocess.run(
        [str(pole_binary), "memory"], capture_output=True, text=True, timeout=CHECK_TIMEOUT,
        check=True,
    )  # fmt: skip
    passes = [tuple(map(int, line.split())) for line in result.stdout.splitlines()]
    assert passes == [(AK_OK, AK_E_MEMORY, AK_OK)] * 2


def test_small_getrs_columns_are_bitwise_independent(pole_binary):
    """small_getrs on several columns equals the columns solved one at a time, bit for bit (small.h)."""
    result = subprocess.run(
        [str(pole_binary), "getrs"], capture_output=True, text=True, timeout=CHECK_TIMEOUT,
        check=True,
    )  # fmt: skip
    assert int(result.stdout) == GETRS_DIFFER
