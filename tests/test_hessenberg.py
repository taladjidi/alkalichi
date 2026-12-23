"""The small problem of the tier-2 GMRES (native/cpu/hessenberg.h); needs only a C++ compiler.

tests/native/hessenberg_check.cpp, pipelined_check.cpp and block_check.cpp include the header
alone, so they run without the extension.
"""

import subprocess

from conftest import REPO_ROOT, build_driver

HESSENBERG_CHECK = REPO_ROOT / "tests" / "native" / "hessenberg_check.cpp"
PIPELINED_CHECK = REPO_ROOT / "tests" / "native" / "pipelined_check.cpp"
BLOCK_CHECK = REPO_ROOT / "tests" / "native" / "block_check.cpp"
INCLUDE = REPO_ROOT / "native" / "cpu"  # hessenberg.h
COMPILE_FLAGS = ("-std=c++20", "-O1")
HESSENBERG_RTOL = 1e-14  # its max |a - (beta_0 e_0 - Hbar z)| / (beta_0 + |Hbar| |z|): 3.3e-16 measured (M3 Max); a sign error in the rotations gives 2.0
PIPELINED_RATIO = 10.0  # its largest error over the bound of the pipelined error recursion: 1.70 measured (M3 Max); a sign error in g or a wrong relation subdiagonal gives 1e14
BLOCK_IDENTITY = 1e-5  # its largest distance of a column's defect from the combination of roundings Relation keeps, in float32 roundings: 5.8e-8 measured (M3 Max); a missing term gives 0.3 or more
BLOCK_RATIO = 1.0  # its largest sum of defects over the bound: 0.57 measured (M3 Max)
HAND_BOUND = 44.0  # defect_bound of the relation filled in by hand in block_check.cpp (hand_bound)
CHECK_TIMEOUT = 60.0  # s; the check runs in well under 1 s


def test_residual_coefficients_match_the_hessenberg(tmp_path):
    """hessenberg.h residual_coefficients is beta_0 e_0 - Hbar z on random cycles of the small problem."""
    binary = build_driver(
        tmp_path / "hessenberg_check",
        *COMPILE_FLAGS,
        f"-I{INCLUDE}",
        str(HESSENBERG_CHECK),
    )
    result = subprocess.run(
        [str(binary)], capture_output=True, text=True, timeout=CHECK_TIMEOUT, check=True
    )
    assert float(result.stdout) <= HESSENBERG_RTOL


def test_pipelined_step_forms_the_next_operator_product(tmp_path):
    """hessenberg.h pipelined_step: A V_(k+1) formed by linearity, and the Hessenberg columns, match A applied to V_(k+1) and classical Gram-Schmidt within the bound of the pipelined error recursion."""
    binary = build_driver(
        tmp_path / "pipelined_check",
        *COMPILE_FLAGS,
        f"-I{INCLUDE}",
        str(PIPELINED_CHECK),
    )
    result = subprocess.run(
        [str(binary)], capture_output=True, text=True, timeout=CHECK_TIMEOUT, check=True
    )
    assert float(result.stdout) <= PIPELINED_RATIO


def test_block_column_is_the_operator_on_its_vector(tmp_path):
    """hessenberg.h block_column: the column a two-step block recovers for V_(k+1) is A applied to the stored float32 V_(k+1) up to the roundings Relation keeps, and defect_bound bounds their sum, and equals a hand-computed value on a small relation."""
    binary = build_driver(
        tmp_path / "block_check",
        *COMPILE_FLAGS,
        f"-I{INCLUDE}",
        str(BLOCK_CHECK),
    )
    result = subprocess.run(
        [str(binary)], capture_output=True, text=True, timeout=CHECK_TIMEOUT, check=True
    )
    identity, ratio, hand = map(float, result.stdout.split())
    assert identity <= BLOCK_IDENTITY
    assert ratio <= BLOCK_RATIO
    assert hand == HAND_BOUND
