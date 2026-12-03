"""Native pole setup and evaluation of one chi(I) table, timed apart, as one JSON line.

Usage: uv run python benchmarks/bench_stages.py --detuning=-2e9 --threads 16 --peak-gflops 700
setup = one ak_poles call (the Schur path build_chi_table takes); table = one ak_table call
(setup, LU fallback, evaluation); eval = table - setup. Each is the best of --repeats warm
calls. Setup GFLOP/s uses setup_flops (closed form); the fraction of peak needs --peak-gflops
(the f64 FMA line of benchmarks/peak.c at the same thread count). ALKALICHI_CPU_BASELINE=1 in the
environment times the baseline kernels on an AVX2 CPU; the JSON line records that variable and
whether the AVX2 kernels ran. --setup-only skips the table, so that a hardware count of the
process (Linux perf) taken at two --repeats values differs by ak_poles calls alone
(benchmarks/README.md "Native stages").
"""

import argparse
import json
import os
import platform
import time

import numpy as np
from alkalichi import native
from alkalichi.constants import DEFAULT_DETUNING_REFERENCE, DETUNING_REFERENCES
from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import (
    collision_rates,
    core_detuning,
    default_velocity_points,
    rabi_frequency,
)
from alkalichi.table import (
    INTENSITY_MAX,
    INTENSITY_MIN,
    doppler_tolerance,
    production_basis,
    table_intensities,
    table_points,
)

T_OWNER = 423.15  # K; owner 2026-12-01
WAIST = 2.23e-3  # m; owner 2026-12-01
DETUNING = -2e9  # Hz from F2_F3p; owner production detuning
GIGA = 1e9  # flop per GFLOP
MS = 1e3  # ms per s
# schur_reduce (native/cpu/schur.cpp, dlahqr port) flop per k^2 (k + 4), about 2 double-shift
# sweeps per eigenvalue; fitted so that setup_flops matches the perf count of 8a60b7d (Zen 2,
# benchmarks/README.md "Native stages"): 242653 flop per class at 0 GHz, 245121 at -2.5 GHz.
QR_FLOP = 12
# Residue pair (poles.cpp eigen_residue): lam - T_ii 2, reciprocal 9, product 6, norm 3 flop.
PAIR_FLOP = 20  # flop per residue pair; counted from the code
BASELINE_ENV = (
    "ALKALICHI_CPU_BASELINE"  # "1" forces the baseline kernels (native/cpu/isa.h)
)


def _arguments() -> argparse.Namespace:
    """Command-line arguments of the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detuning", type=float, default=DETUNING, help="Hz")
    parser.add_argument("--points-per-decade", type=int, default=512)
    parser.add_argument("--threads", type=int, default=native.N_THREADS)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--peak-gflops", type=float, default=None, help="peak.c f64")
    parser.add_argument(
        "--setup-only", action="store_true", help="time ak_poles alone, no ak_table"
    )
    return parser.parse_args()


def _getrf_flops(n: int) -> int:
    """small_getrf (native/cpu/small.h): reciprocals, column scaling and rank-1 updates."""
    return n * (n - 1) // 2 + (n - 1) * n * (2 * n - 1) // 3 + n


def _hessenberg_flops(k: int) -> int:
    """Flop of hessenberg_reduce (dgehd2, reflectors applied to 3 rows) on the k x k matrix."""
    reflectors = sum(4 * k * m + k + 4 * m * m + 4 * m for m in range(2, k))
    return reflectors + 6 * k * (k - 1)


def setup_flops(ne: int, no: int, ke: int, k: int) -> int:
    """Flop of one velocity class of the Schur pole setup (n_dir = 0), closed form.

    ne, no: even and odd sector sizes; ke, k: rank_eo and rank_oe. The direct stages are counted
    from the code; the Hessenberg and Schur steps (native/cpu/schur.cpp hessenberg_reduce and
    schur_reduce, ports of dgehd2 and dlahqr that carry 3 rows) are iterative, and QR_FLOP absorbs
    their error: the total is within 0.3 % (0 GHz) and 0.7 % (-2.5 GHz) of a perf count
    (fp_ret_sse_avx_ops.all, Zen 2, 8a60b7d; benchmarks/README.md "Native stages").
    """
    assemble = 10 * (ne * ne + no * no) + 10 * ne  # poles.cpp assemble, combine_terms
    solves = (  # poles.cpp solve_sectors: small_getrf, small_getrs
        _getrf_flops(ne)
        + _getrf_flops(no)
        + (2 * ne * ne - ne) * (ke + 1)
        + (2 * no * no - no) * k
    )
    reduce = (  # poles.cpp project_even .. write_closed_forms
        2 * k * (no * ke + ke * ne + k * ke)
        + 2 * k * ne
        + 4 * no * k
        + 2 * k * k
        + 8 * k
    )
    qr = QR_FLOP * k * k * (k + 4)  # schur.cpp schur_reduce
    residues = (  # poles.cpp triangular_residues: vectors, then one division per pole pair
        8 * (k - 1) * k * (k + 1) // 3 + 8 * k * (k + 1) + PAIR_FLOP * k * (k - 1)
    )
    return assemble + solves + reduce + _hessenberg_flops(k) + qr + residues


def _inputs(detuning: float, points_per_decade: int) -> tuple:
    """Plan id, class thetas, weights, Rabi nodes and sector sizes of the owner cell."""
    basis = production_basis()
    reference = DEFAULT_DETUNING_REFERENCE
    line = DETUNING_REFERENCES[reference].line
    delta = core_detuning(basis, detuning, reference)
    rates = collision_rates(basis, line, T_OWNER, WAIST)
    tolerance = doppler_tolerance(basis.wavelength[line])
    nodes, weights = doppler_mesh(
        default_velocity_points(basis, line, rates, delta, tolerance)
    )
    sup = build_superoperators(basis)
    arrays = native.system_arrays(sup, line, basis)
    sizes = (
        arrays["even"].size,
        arrays["odd"].size,
        arrays["p_e"].shape[1],
        arrays["p_o"].shape[1],
    )
    n = table_points(INTENSITY_MIN, INTENSITY_MAX, points_per_decade)
    intensities = table_intensities(INTENSITY_MIN, INTENSITY_MAX, n)
    rabi = np.asarray(rabi_frequency(intensities, basis.reduced_dipole[line]))
    theta = np.asarray(native.velocity_theta(delta, rates, nodes))
    plan_id = native.plan(sup, line, basis)
    return plan_id, theta, np.asarray(weights), rabi, sizes


def _best_ms(call, repeats: int) -> float:
    """Best wall time in ms of repeats calls, after one warm-up call."""
    call()
    walls = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        walls.append(time.perf_counter() - start)
    return MS * min(walls)


def main() -> None:
    """Time setup and table at the owner cell and print the configuration and figures."""
    args = _arguments()
    plan_id, theta, weights, rabi, sizes = _inputs(
        args.detuning, args.points_per_decade
    )
    native.N_THREADS = args.threads
    setup = _best_ms(lambda: native.poles(plan_id, theta), args.repeats)
    table = (
        None
        if args.setup_only
        else _best_ms(lambda: native.table(plan_id, theta, weights, rabi), args.repeats)
    )
    flops = setup_flops(*sizes) * theta.shape[0]
    gflops = flops / (setup / MS) / GIGA
    record = {
        "machine": platform.machine(),
        "processor": platform.processor(),
        "module": native.__file__,
        "detuning": args.detuning,
        "n_velocity": theta.shape[0],
        "n_rabi": rabi.size,
        "sizes_ne_no_ke_k": sizes,
        "threads": args.threads,
        "repeats": args.repeats,
        "avx2_selected": native.avx2_selected(),
        BASELINE_ENV: os.environ.get(BASELINE_ENV),
        "setup_ms": setup,
        "table_ms": table,
        "eval_ms": None if table is None else table - setup,
        "setup_flop": flops,
        "setup_gflops": gflops,
        "setup_peak_fraction": None
        if args.peak_gflops is None
        else gflops / args.peak_gflops,
    }
    print(json.dumps(record))


if __name__ == "__main__":
    main()
