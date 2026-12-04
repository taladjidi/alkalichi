"""Cold chi_map wall time (median), library report and delta-chi error per tolerance, one JSON line per case.

Usage (from benchmarks/ of the checkout): python cold.py WINDOW PIXEL_M [--native] [--reference] TOL...
Medium, intensity and working point: bench_slab_stages._medium (-2.5 GHz, 5 W, w 2.23 mm, 150 C,
reduced default table, default transport).
"""

import argparse
import json
import statistics
import sys
import time

import jax
import numpy as np
from alkalichi import cuda, native
from alkalichi.nonlocal_chi import chi_map
from bench_slab_stages import _medium, _native_solve

REPEATS = 7  # timed chi_map calls per point, after one warm-up
TIGHT = 1e-10  # reference tolerance


def chi_error(chi, ref, chi_zero):
    ref = np.asarray(ref)
    return float(np.abs(np.asarray(chi) - ref).max() / np.abs(ref - chi_zero).max())


def timed(medium, intensity, tolerance, method):
    chi, _ = chi_map(medium, intensity, tolerance=tolerance, method=method)  # warm-up
    times = []
    for _ in range(REPEATS):
        begin = time.perf_counter()
        chi, _ = chi_map(medium, intensity, tolerance=tolerance, method=method)
        times.append(time.perf_counter() - begin)
    return chi, times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("window", type=int)
    parser.add_argument("pixel", type=float)
    parser.add_argument("tolerances", type=float, nargs="+")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    print(jax.devices(), file=sys.stderr, flush=True)
    cuda.configure(certify=False)
    medium, intensity = _medium(
        argparse.Namespace(
            radial=0,
            window=args.window,
            pixel=args.pixel,
            dtype="float64",
            full_table=False,
        )
    )
    ref = None
    if args.reference:
        ref, ref_state = chi_map(medium, intensity, tolerance=TIGHT, method="native")
        print(json.dumps({"reference_residual": ref_state.residual}), flush=True)
    methods = ("cuda", "native") if args.native else ("cuda",)
    for tolerance in args.tolerances:
        for method in methods:
            chi, times = timed(medium, intensity, tolerance, method)
            report = _native_solve(
                medium, intensity, None, method, native.N_THREADS, tolerance
            )
            print(
                json.dumps(
                    {
                        "window": args.window,
                        "pixel_m": args.pixel,
                        "method": method,
                        "tolerance": tolerance,
                        "median_s": round(statistics.median(times), 4),
                        "min_s": round(min(times), 4),
                        "max_s": round(max(times), 4),
                        "operator_calls": report.operator_calls,
                        "checked_classes": report.checked_classes,
                        "formed_classes": report.formed_classes,
                        "residual": report.residual,
                        "V": int(report.deviation.shape[0]),
                        "chi_error": None
                        if ref is None
                        else chi_error(chi, ref, medium.chi_zero),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
