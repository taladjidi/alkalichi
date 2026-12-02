"""Deadlock and correctness stress of the native thread pool (native/cpu/pool.cpp).

Each case runs tests/native/pool_stress.cpp in a subprocess with a timeout, so a deadlock fails
the test instead of hanging the suite.
"""

import os
import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DRIVER = ROOT / "tests" / "native" / "pool_stress.cpp"
SOURCES = (ROOT / "native" / "cpu" / "pool.cpp",)
COMPILER = os.environ.get("CXX") or shutil.which("c++")
COMPILE_FLAGS = ("-std=c++20", "-O1", "-pthread")
CASE_TIMEOUT = 60.0  # s; every case finishes in under 2 s on the M3 Max and the x86 box
CASES = (
    "serial",
    "nested",
    "concurrent",
    "busy",
    "oversubscribed",
    "exception",
    "fork",
)


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    """The stress driver, compiled once per session."""
    if COMPILER is None:
        pytest.skip("no C++ compiler")
    else:
        pass  # compiler found
    binary = tmp_path_factory.mktemp("pool") / "pool_stress"
    subprocess.run(
        [
            COMPILER,
            *COMPILE_FLAGS,
            f"-I{ROOT / 'native' / 'cpu'}",
            str(DRIVER),
            *map(str, SOURCES),
            "-o",
            str(binary),
        ],
        check=True,
    )
    return binary


@pytest.mark.parametrize("case", CASES)
def test_pool_case(driver, case):
    result = subprocess.run(
        [str(driver), case], capture_output=True, text=True, timeout=CASE_TIMEOUT
    )
    assert result.returncode == 0, result.stdout + result.stderr
