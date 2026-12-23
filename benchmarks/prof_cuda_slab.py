"""One cold and one warm CUDA slab solve, for `ncu` per-kernel profiling.

Usage: uv run python benchmarks/prof_cuda_slab.py --window 256 --pixel 50e-6 \
    [--tolerance 1e-7] [--restart 30]

Prints one JSON line per solve (wall s, operator calls, residual, stage ms).
The first solve is cold (start 0), the second warm at WARM_FACTOR of the power
from the cold deviation, as in bench_slab_stages.py. Under `ncu`, the
launch-count limit captures the cold solve's kernels first. The device peaks
are queried from the CUDA driver (SM count, clocks); they are null if the
driver library or a query is unavailable.
"""

import argparse
import ctypes
import json
import platform
import time

import numpy as np
from alkalichi import (
    native,
    slab,
)
from alkalichi.slab import (
    KRYLOV_DIMENSION,
    RESIDUAL_SLACK,
)
from bench_slab_stages import (
    MAX_RESTART,
    WARM_FACTOR,
    _medium,
    _native_solve,
    _significant,
)

# CUDA driver attribute ids (cuda.h CUdevice_attribute): CU_DEV_ATTR_MULTIPROCESSOR_COUNT,
# CU_DEV_ATTR_CLOCK_RATE, CU_DEV_ATTR_MEMORY_CLOCK_RATE (36, not 14: texture alignment),
# CU_DEV_ATTR_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO. Clock rates are kHz.
ATTR_MULTIPROCESSOR_COUNT = 16
ATTR_CLOCK_RATE = 13
ATTR_MEMORY_CLOCK_RATE = 36
ATTR_FP32_FP64_RATIO = 87
LIBCUDA = (
    "/lib64/libcuda.so.1"  # CUDA driver library, fallback path if the loader misses it
)
KHZ_PER_MHZ = 1000  # kHz per MHz
MHZ_TO_HZ = 1e6  # Hz per MHz
TFLOPS = 1e12  # flops per TFLOP
FP32_LANES_PER_SM = 128  # FP32 lanes per SM, Ampere (the box's RTX 3050; 64 on Turing)
FMA_FLOPS = 2  # flops of one multiply-add
WINDOW = 256  # pixels per side of the default plane window
PIXEL = 50e-6  # m; default plane pixel, 22 per waist of the 2.23 mm beam
TOLERANCE = 1e-7  # relative residual; the trapped closure's slab share of 1e-5


def _attribute(lib, device: int, attr: int) -> int:
    """One cuDeviceGetAttribute value of device."""
    value = ctypes.c_int()
    if lib.cuDeviceGetAttribute(ctypes.byref(value), attr, device) != 0:
        raise RuntimeError(f"cuDeviceGetAttribute({attr}) failed")
    else:
        return value.value


def _device_peaks() -> dict | None:
    """SM count and clock peaks of device 0, or None without the driver library."""
    try:
        lib = ctypes.CDLL("libcuda.so.1")
    except OSError:
        try:
            lib = ctypes.CDLL(LIBCUDA)
        except OSError:
            return None
    lib.cuInit.argtypes = (ctypes.c_uint,)
    lib.cuDeviceGet.argtypes = (ctypes.POINTER(ctypes.c_int), ctypes.c_int)
    lib.cuDeviceGetAttribute.argtypes = (
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
    )
    device = ctypes.c_int()
    if lib.cuInit(0) != 0 or lib.cuDeviceGet(ctypes.byref(device), 0) != 0:
        return None
    try:
        multiprocessors = _attribute(lib, device.value, ATTR_MULTIPROCESSOR_COUNT)
        clock_mhz = _attribute(lib, device.value, ATTR_CLOCK_RATE) // KHZ_PER_MHZ
        memory_mhz = (
            _attribute(lib, device.value, ATTR_MEMORY_CLOCK_RATE) // KHZ_PER_MHZ
        )
        fp32_fp64_ratio = _attribute(lib, device.value, ATTR_FP32_FP64_RATIO)
    except RuntimeError:
        return None
    if fp32_fp64_ratio <= 0:
        return None
    fp32 = FMA_FLOPS * multiprocessors * FP32_LANES_PER_SM * clock_mhz * MHZ_TO_HZ
    return {
        "multiprocessors": multiprocessors,
        "sm_clock_peak_mhz": clock_mhz,
        "memory_clock_peak_mhz": memory_mhz,
        "fp32_peak_tflops": fp32 / TFLOPS,
        "fp64_peak_tflops": fp32 / TFLOPS / fp32_fp64_ratio,
    }


def _arguments() -> argparse.Namespace:
    """Command-line arguments of the driver."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=int, default=WINDOW, help="pixels per side")
    parser.add_argument("--pixel", type=float, default=PIXEL, help="plane pixel, m")
    parser.add_argument(
        "--tolerance", type=float, default=TOLERANCE, help="relative residual"
    )
    parser.add_argument(
        "--restart", type=int, default=KRYLOV_DIMENSION, help="GMRES restart length"
    )
    args = parser.parse_args()
    if not 1 <= args.restart <= MAX_RESTART:
        parser.error(f"--restart must be in [1, {MAX_RESTART}]")
    return args


def _solve(
    medium, intensity, initial, args: argparse.Namespace
) -> tuple[dict, native.SlabSolution]:
    """One timed CUDA solve, as a JSON-ready dict and the solution (for a warm start)."""
    start = time.perf_counter()
    solution = _native_solve(
        medium,
        intensity,
        initial,
        "cuda",
        0,
        args.tolerance,
        restart=args.restart,
    )
    assert solution.residual <= RESIDUAL_SLACK * args.tolerance, solution
    summary = {
        "machine": platform.machine(),
        "system": platform.system(),
        "window": args.window,
        "pixel_m": args.pixel,
        "tolerance": args.tolerance,
        "restart": args.restart,
        "s": _significant(time.perf_counter() - start),
        "operator_calls": solution.operator_calls,
        "residual": solution.residual,
        "stage_ms": [_significant(x) for x in solution.stage_ms],
    }
    return summary, solution


def main() -> None:
    """Solve one cold and one warm slab and print one JSON line per solve."""
    args = _arguments()
    medium_args = argparse.Namespace(
        full_table=False,
        dtype="float64",
        radial=0,
        window=args.window,
        pixel=args.pixel,
    )
    medium, intensity = _medium(medium_args)
    intensity = np.asarray(slab._on_rows(medium, np.asarray(intensity)))
    cold, cold_solution = _solve(medium, intensity, None, args)
    cold["label"] = "cold"
    cold["device"] = _device_peaks()
    print(json.dumps(cold))
    warm, _ = _solve(medium, WARM_FACTOR * intensity, cold_solution.deviation, args)
    warm["label"] = "warm"
    warm["device"] = None
    print(json.dumps(warm))


if __name__ == "__main__":
    main()
