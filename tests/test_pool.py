"""Deadlock and correctness stress of the native thread pool (native/cpu/pool.cpp).

Each case runs tests/native/pool_stress.cpp in a subprocess with a timeout, so a deadlock fails
the test instead of hanging the suite. The fork test does the same through the Python package.
"""

import multiprocessing
import os
import pathlib
import subprocess

import numpy as np
import pytest
from alkalichi import native
from alkalichi.basis import build_basis
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import collision_rates, core_detuning, rabi_frequency
from alkalichi.table import table_intensities
from conftest import COMPILER

ROOT = pathlib.Path(__file__).resolve().parents[1]
DRIVER = ROOT / "tests" / "native" / "pool_stress.cpp"
SOURCES = (ROOT / "native" / "cpu" / "pool.cpp",)
COMPILE_FLAGS = ("-std=c++20", "-O1", "-pthread")
SKIP_EXIT = 77  # exit status of a case that cannot run here (pool_stress.cpp)
CASE_TIMEOUT = 60.0  # s; every case finishes in under 2 s on the M3 Max and the x86 box
FORK_TEMPERATURE = 423.15  # K; owner table (Note 5)
FORK_WAIST = 2.23e-3  # m; owner table (Note 5)
FORK_DETUNING = -2e9  # Hz from F2_F3p
FORK_CLASSES = 41  # velocity nodes: classes split over the pool threads
FORK_NODES = 49  # intensity nodes over 1-1e6 W/m^2
AFFINITY_CPUS = 2  # CPUs of the affinity mask the max_threads case runs under
CASES = (
    "serial",
    "nested",
    "concurrent",
    "busy",
    "oversubscribed",
    "exception",
    "worker_exception",
    "busy_exception",
    "busy_spawn_failure",
    "fork",
    "fork_worker_body",
    "fork_caller_body",
    "fork_during_job",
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
    if result.returncode == SKIP_EXIT:
        pytest.skip(
            f"{case}: threads still start under RLIMIT_NPROC = 0 (Linux, not root)"
        )
    else:
        pass  # the case ran
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(
    not hasattr(os, "sched_setaffinity"), reason="no CPU affinity mask (Linux only)"
)
def test_max_threads_follows_the_affinity_mask(driver):
    """Pool::max_threads counts the CPUs of the affinity mask, as native.N_THREADS does.

    The driver starts under a mask of AFFINITY_CPUS CPUs (inherited from this thread), fewer
    than the hardware threads a count of every CPU would give.
    """
    allowed = os.sched_getaffinity(0)
    mask = set(sorted(allowed)[:AFFINITY_CPUS])
    if len(mask) >= (os.cpu_count() or 1):
        pytest.skip("the mask must leave out a hardware thread")
    else:
        pass  # the mask is a strict subset
    os.sched_setaffinity(0, mask)
    try:
        result = subprocess.run(
            [str(driver), "max_threads"],
            capture_output=True,
            text=True,
            timeout=CASE_TIMEOUT,
            check=True,
        )
    finally:
        os.sched_setaffinity(0, allowed)
    assert int(result.stdout) == len(mask)


def _fork_table() -> dict:
    """Plan id and inputs of a Zeeman D2 chi table, with its chi computed here (the pool runs)."""
    basis = build_basis("Rb87", ("D2",), "zeeman")
    plan_id = native.plan(build_superoperators(basis), "D2", basis)
    rates = collision_rates(basis, "D2", FORK_TEMPERATURE, FORK_WAIST)
    nodes, weights = (np.asarray(a) for a in doppler_mesh(FORK_CLASSES))
    theta = np.asarray(
        native.velocity_theta(core_detuning(basis, FORK_DETUNING), rates, nodes)
    )
    intensities = table_intensities(1.0, 1e6, FORK_NODES)
    rabi = np.asarray(rabi_frequency(intensities, basis.reduced_dipole["D2"]))
    args = (plan_id, theta, weights, rabi)
    return {"args": args, "chi": native.table(*args)["chi"]}


def _child_table(args, chi) -> None:
    """Child process: recompute the table on the pool inherited across fork; exit 1 if it differs."""
    raise SystemExit(0 if np.array_equal(native.table(*args)["chi"], chi) else 1)


@pytest.mark.skipif(not native.available(), reason="native extension not built")
@pytest.mark.filterwarnings(
    "ignore:.*fork"
)  # the fork is the test; the child runs no JAX
def test_fork_after_pool_started():
    # The child gets a fresh pool (the parent's workers do not exist there); the parent keeps its own.
    # A library without the pthread_atfork handler of pool.cpp fails this test: the child waits for
    # the parent's workers until CASE_TIMEOUT (measured, M3 Max).
    table = _fork_table()
    child = multiprocessing.get_context("fork").Process(
        target=_child_table, args=(table["args"], table["chi"])
    )
    child.start()
    child.join(CASE_TIMEOUT)
    exit_code = child.exitcode
    if exit_code is None:  # deadlocked
        child.kill()
        child.join()
    else:
        pass  # finished
    assert exit_code == 0
    np.testing.assert_array_equal(native.table(*table["args"])["chi"], table["chi"])
