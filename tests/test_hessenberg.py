"""The small problem of the tier-2 GMRES (native/cpu/hessenberg.h); needs only a C++ compiler.

tests/native/hessenberg_check.cpp and pipelined_check.cpp include the header alone, so they run
without the extension.
"""

import subprocess

from conftest import REPO_ROOT, build_driver

HESSENBERG_CHECK = REPO_ROOT / "tests" / "native" / "hessenberg_check.cpp"
PIPELINED_CHECK = REPO_ROOT / "tests" / "native" / "pipelined_check.cpp"
INCLUDE = REPO_ROOT / "native" / "cpu"  # hessenberg.h
COMPILE_FLAGS = ("-std=c++20", "-O1")
HESSENBERG_RTOL = 1e-14  # its max |a - (beta_0 e_0 - Hbar z)| / (beta_0 + |Hbar| |z|): 3.3e-16 measured (M3 Max); a sign error in the rotations gives 2.0
PIPELINED_RATIO = 10.0  # its largest error over the bound of the pipelined error recursion: 1.70 measured (M3 Max); a sign error in g or a wrong relation subdiagonal gives 1e14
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
