"""The small problem of the tier-2 GMRES (native/cpu/hessenberg.h); needs only a C++ compiler.

tests/native/hessenberg_check.cpp includes the header alone, so it runs without the extension.
"""

import pathlib
import subprocess

import pytest
from conftest import COMPILER

ROOT = pathlib.Path(__file__).resolve().parents[1]
HESSENBERG_CHECK = ROOT / "tests" / "native" / "hessenberg_check.cpp"
INCLUDE = ROOT / "native" / "cpu"  # hessenberg.h
COMPILE_FLAGS = ("-std=c++20", "-O1")
HESSENBERG_RTOL = 1e-14  # its max |a - (beta_0 e_0 - Hbar z)| / (beta_0 + |Hbar| |z|): 3.3e-16 measured (M3 Max); a sign error in the rotations gives 2.0
CHECK_TIMEOUT = 60.0  # s; the check runs in well under 1 s


def test_residual_coefficients_match_the_hessenberg(tmp_path):
    """hessenberg.h residual_coefficients is beta_0 e_0 - Hbar z on random cycles of the small problem."""
    if COMPILER is None:
        pytest.skip("no C++ compiler")
    else:
        pass  # compiler found
    binary = tmp_path / "hessenberg_check"
    subprocess.run(
        [COMPILER, *COMPILE_FLAGS, f"-I{INCLUDE}", str(HESSENBERG_CHECK), "-o", str(binary)],
        check=True,
    )  # fmt: skip
    result = subprocess.run(
        [str(binary)], capture_output=True, text=True, timeout=CHECK_TIMEOUT, check=True
    )
    assert float(result.stdout) <= HESSENBERG_RTOL
