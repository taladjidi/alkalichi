# Profile 2026-12-03: the package outside the slab solve, and chi_map inside NLSE

Superseded by 527db96 (bench_slab.py deleted); line numbers are at alkalichi 0ec07e7 and NLSE b23c3c8.

What alkalichi costs around the native slab solve (whose inside is profiled separately): imports and
first calls, the tier-1 table build, the tier-2 setup, the other paths, the test suite, and
`chi_map` as NLSE's `callbacks.NonlocalChi` drives it. It ends with what is worth optimising,
ranked by its share of a realistic run, and an inventory of duplicated or wasteful code. No code
was changed.

## Configuration

Mac (benchmarks/README.md "Machines"): Apple M3 Max, 12 P + 4 E cores, float64,
`native.N_THREADS` = 16, alkalichi 0ec07e7, NLSE b23c3c8 (its own venv, alkalichi installed
editable), jax 0.12.1, numpy 2.4.6, mlx 0.32.0. Physical case of NLSE's
`examples/alkalichi_vapour.py`: 87Rb D2, 150 °C, −2 GHz, waist 2.23 mm, 5 mm cell, 1 mm slabs
(6 `chi_map` calls: the first slab's previous χ and 5 middles), 23 Doppler classes, 5 kept
ground populations, window 12.8 mm, so a 576² box at 256² pixels. Every job ran alone through the
task-spooler queue; other sessions ran between jobs, so the load average was 2.5–6 for the NLSE
runs, 4–10 for the rest, and up to 23 at the end of the cache runs (marked where it matters).
Times are wall times of one fresh process per row unless stated; "warm" means a repeat in the
same process. Probes were throwaway scripts that wrap `chi_map`, `native.slab_solve`,
`native.slab_create` and the setup calls with timers, and read `SlabSolution.operator_calls` and
`stage_ms`.

## chi_map inside NLSE against a stand-alone replay

NLSE's `tier_two()`, with the 6 intensities and the chained `SlabState`s saved, then replayed in a
bare process. Sum of the 6 `chi_map` calls, warm runs of one process:

| N | NLSE backend | in situ, ms | stand-alone, ms | ratio |
|---|---|---|---|---|
| 128 | cpu | 429–471 | 371–385 | 1.13–1.22 |
| 128 | mlx | 374–438 | 371–385 | 1.00–1.14 |
| 256 | cpu | 1673–1702 | 1598–1599 | 1.05–1.06 |
| 256 | mlx | 1694–1710 | 1598–1599 | 1.06–1.07 |
| 512 | cpu | 6989–6993 | 6864–6905 | 1.01–1.02 |
| 512 | mlx | 7136–7209 | 6864–6905 | 1.03–1.04 |

- The operator calls are the same in situ and stand-alone: 167, 124, 126, 123, 67, 67 at every N.
  The in-situ excess is the late calls at 128 (54–60 ms against 40–42 ms) and 1–7 % at 256 and 512.
  The process holds 120 threads on the cpu backend and 107 on mlx, against the library's 16.
- Python around the library call: 0.2–0.8 ms on calls 0–1. From call 2 onwards, the extrapolated
  start (`native.combine` of three deviations) takes 5–11 ms at 256 (3–5 ms stand-alone) and
  19–44 ms at 512.
- NLSE's own step between calls: 2–3 ms (128), 5–7 ms (256), 11–15 ms (512). `chi_map` is
  97–98 % of `out_field`. Peak RSS: 0.6–0.7 GiB (128), 1.24–1.36 GiB (256), 3.7–3.9 GiB (512).
- 200 slabs (0.2 m, 201 calls, first run of the process, cpu backend):

  | N | tier_two | slab solves | Python around the call | build_pumping_table | NLSE's steps | peak RSS |
  |---|---|---|---|---|---|---|
  | 256 | 49.75 s | 45.97 s (92.4 %) | 1.16 s (2.3 %; slab create 0.12 s) | 1.37 s (2.8 %) | 1.20 s (2.4 %) | 1.33 GiB |
  | 512 | 199.07 s | 191.37 s (96.1 %) | 3.91 s (2.0 %) | 1.26 s (0.63 %) | 2.48 s (1.2 %) | 3.98 GiB |

  The mlx backend at 256 gives 48.40 s, 44.78 s of solves. The slab cost is not steady along the march:
  slabs 4–19 take 149–169 ms of solve and 58–67 operator calls, slabs 50–99 take 204–242 ms and
  88–96 calls, and slabs 150–200 take 244–304 ms and 105–130 calls (mean over the 201 solves:
  229 ms). The operator calls per slab double along 0.2 m; the cause was not looked for.
- `NonlocalChi` solves at z = 0 and then at the middles 0.5, 1.5, 2.5 mm, so the history behind the
  quadratic start (`EXTRAPOLATION_HISTORY`, alkalichi/nonlocal_chi.py:62) is unevenly spaced on
  calls 2–3. Forgetting the z = 0 state after call 1 gives 167/124/132/89/64/65 operator calls
  against 167/124/126/123/67/67, which is 1524 ms against 1598 ms at 256 (−4.6 %) and 364–368 ms
  against 371–385 ms at 128. Only the first slabs gain, so a 200-slab run gains nothing.
  The steady 58–67 calls in situ are above the 36–40 that the constant's comment quotes for the
  1 % drift of benchmarks/bench_slab_march.py.

## First-call cost, resolved to the function

Measured at 256², 6 slabs, one fresh process each, warm `.pyc`:

| Item | First call | Warm | Extra | Across processes |
|---|---|---|---|---|
| import numpy, jax, alkalichi (tier_two's names) | 605 ms | — | 605 ms | ~190 ms avoidable by lazy imports: sympy 103 ms (alkalichi/basis.py:8-9, liouvillian.py:20-21); scipy.integrate for one `quad` (ballistic.py:23, 47) |
| library load (ctypes, FFI targets) | 4.4 ms | — | 4 ms | — |
| `build_pumping_table` | 1209–1216 ms | 408–487 ms | 0.73–0.80 s | JAX persistent compilation cache: 542–547 ms |
| `nonlocal_medium` | 37–40 ms | 2.7 ms | 35 ms | the same cache: 12 ms |
| `slab_create` (FFTW_MEASURE, native/cpu/fft.cpp:12) | 120–122 ms | 0.6 ms | 120 ms | only with FFTW wisdom saved and loaded (none today) |
| first solve (first touch: maxrss 392 → 674 MiB) | ~430–450 ms | ~410 ms | 20–40 ms | no |
| first `jnp` in `chi_map` | ~9 ms | — | 9 ms | — |

- The JAX persistent cache needs `JAX_COMPILATION_CACHE_DIR=<dir>`,
  `JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0` and `JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0`
  (or the same `jax.config` options set before the first computation). It holds 94 entries, 436 KB.
  The process total falls from 4190 ms to 3384–3470 ms; the run that fills the cache gains
  nothing. The remaining ~0.1 s of `build_pumping_table`'s first call is tracing.
- `build_pumping_table` costs 0.41–0.48 s on every call, with nothing memoised.
- In all, the first-call cost per process at 256² is about 1.55 s, plus 0.41–0.48 s per medium.
  Of it, these parts can be avoided: 0.67 s with the JAX cache, 0.12 s with FFTW wisdom, ~0.19 s
  with lazy imports, and 0.45 s per medium by memoising or saving the 1.7 MiB `PumpingTable`.
- In the first run, the 6 `chi_map` calls take 1816 ms (cpu) and 1848 ms (mlx), against 1673–1710 ms
  later. The 114–138 ms difference is the slab create plus first touch. No 2 s first-call cost
  sits inside the solves. NLSE's first step adds 565 ms on mlx (the gap before call 1), and its
  cpu backend tuning adds 1013 ms of gaps at 512.

### Short runs against long runs

Fixed cost (imports + first calls + one `build_pumping_table`) against the solves, first run of
a process, cpu backend:

| N | slab | 6 slabs: fixed share | 200 slabs: fixed share |
|---|---|---|---|
| 128 | 40–55 ms | 1.5 / (1.5 + 0.43) s = 78 % | ~14 % (200 slabs at 128 not run; 45 ms a slab assumed) |
| 256 | 150–160 ms (slabs 4–19; 229 ms mean over 200 slabs) | 1.55 / (1.55 + 1.7) s = 48 % | 1.55 / (1.55 + 47) s = 3.2 % |
| 512 | ~950 ms | 1.5 / (1.5 + 7.0) s = 18 % | 1.5 / (1.5 + 195) s = 0.8 % |

For the planned 128²–512² windows on short runs, the fixed cost is the largest item outside the
solve.

## Tier 1: build_chi_table

One process per row, at the default 512 points per decade (3073 points) unless stated:

| Detuning | Method | Classes | First build | Warm build | Native share of the first build |
|---|---|---|---|---|---|
| −2.5 GHz | poles | 19 | 305 ms | 0.9–1.4 ms | plan 16, velocity_theta 46, table 1.3 ms |
| 0 | poles | 1701 | 311 ms | 14.4–17.7 ms | plan 14, velocity_theta 44, table 8.5 ms |
| −2.5 GHz | direct | 19 | 2636 ms | 2305 ms | — |
| −2.5 GHz | direct, 64 per decade (385) | 19 | 813 ms | 468–494 ms | — |
| −2.5 GHz | direct + closure 0.5, 64 per decade | 19 | 2001 ms | 1625–1657 ms | — |
| 0 | direct, 32 per decade (193) | 1701 | 14.8 s | 14.4 s (peak RSS 0.76 GiB) | — |

- First poles build, per function (cProfile, cumulative; 434 ms under the profiler):
  - `collision_rates` takes 185 ms. Of it, 178 ms is `vapour_pressure`, the process's first JAX
    computation, which initialises the backend (61–63 ms when it is not first).
  - `production_basis` takes 79 ms, in sympy Wigner symbols; `_superoperators` 57 ms; `_pole_chi`
    90 ms, of which native 69 ms. Python and JAX take ~80 % of the first build, against
    ~40–60 % of a warm one (1–18 ms).
- Direct builds: almost all of `_direct_chi` goes to XLA. The closure build at 64 per decade
  spends 1.38 s in its XLA run, against 0.24 s without the closure, plus 0.24 s of tracing.
  Direct at 0 GHz at 128 per decade (769 points) takes 56.1 s, 73 ms a point, the same rate as
  32 per decade.

- The FFI evaluation (`native.pole_susceptibility` under `jit` on the 3073 intensities) takes
  21–27 ms on its first call and 0.23–0.27 ms warm (19 classes), or 8.1 ms warm (1701 classes).
  Its `jvp` in the detuning takes 27–64 ms first, then 1.3–2.1 ms (19 classes) or 36–37 ms (1701).
- The trapping closure runs only on the direct method, because the pole method refuses R_trap
  (alkalichi/table.py:260). It costs 3.4 times the direct build. At the default 512 per decade
  that would be about 8–11 s, extrapolated and not run.
- Direct at 0 GHz costs 75 ms per intensity point, so the default grid would take ~230 s (not run).

## Other paths

- `trapping.cylinder_operator`: 618 ms at 128 nodes, 2176 ms at 256. Of the 2.18 s, 1.15 s goes
  to SciPy's spline `_evaluate`, reached through `_log_table` (trapping.py:306) on the full
  (2c)² `reach` matrix of each of the 1024 lines (trapping.py:439-440). Half of those entries
  are 0. The `onehot.T @ pair @ onehot` (trapping.py:449) is below 1 % of the time. The cost
  grows 3.5× per doubling, n^1.8 and heading to n³. `_chord_table` takes 347–350 ms,
  `holstein_solve` 0.1 / 0.4 ms, and tracemalloc peaks at 36 MiB at 256 nodes.
  `absorption_spectrum` takes 1874 ms first and 1471 ms warm. None of these is on NLSE's path.
- Radial path: `radial_grid` 2 / 16 ms (256 / 1024 nodes); `nonlocal_medium` 26–34 ms; the JAX
  `chi_map` 414 / 577 ms first (compilation), 16 / 67 ms warm, 10.5 / 41 ms from a state;
  `hierarchical.product` under `jit` 5 / 60 ms first, 0.2 / 0.6 ms warm on 115 rows.
- `propagation.propagate_slab`: 38–42 ms first (`jit`), then 1.1 ms (256²) and 3.0 ms (512²).

- Tier 3, under cProfile at reduced sizes (benchmarks/bench_*.py, load average 4–8):
  - `bench_reference.py --atoms 1024 --burn-in 10 --samples 5`: `relax_slab` 6.19 s for
    15360 atom-steps (2482 a second). XLA compilation takes 3.79 s (168 compilations) of the
    9.1 s process, which also runs tier 2's `chi_map` for comparison (1.42 s).
    `transport.advance` takes 3.40 s and `_replay` 1.71 s; the peak footprint is 1.34 GB.
  - `bench_trajectory.py --atoms 1000`: 200 ms a step, 5.0e3 atom-steps a second, the same as
    the README row.
  - `bench_transport.py --atoms 100000 --steps 10`: 120 ms a step, with 1.29 s of compilation.
  - In short tier-3 runs compilation dominates, and the same persistent cache applies; in the
    25-minute default run it is ~0.3 %.

## Test suite

`uv run --no-sync pytest tests/ -q --durations=20`: 794 passed and 33 skipped in 129 s, at load
average 3.7–4.5. The slowest tests are below. `test_rejects_bad_methods_states_and_arrays`
(tests/test_slab_solve_native.py:369) takes 5.76 s, most of it in a solve at
`UNREACHABLE_TOLERANCE` that runs to the iteration cap (line 384).
`test_pole_setup_falls_back_when_qr_does_not_converge` (tests/test_schur.py:398) takes 5.33 s
in setup, building C binaries in its fixtures. After them come `test_replay_matches_hand_replay`
(4.73 s), `test_error_scales_as_inverse_sqrt_atoms` (4.41 s) and
`test_native_matches_jax_cold_and_warm[128]` (4.12 s).

## What is worth optimising outside the slab solve

Shares of a realistic run, with the imports included in each denominator:

- Tier 2 uses NLSE's `tier_two` at 256², first run of the process.
  - Setup and 200 slabs: 49.75 + 0.6 s.
  - In brackets, the short run of 6 slabs: 3.25 + 0.6 s.
- Tier 1 is a build plus NLSE's own interpolation of the table, which is not ours.

1. **`build_pumping_table`: 2.7 % (31 %); 0.6 % of a 200-slab run at 512².** Four levers:
   - Turn on the JAX persistent cache (−0.67 s, no code change).
   - Memoise the table, or save it across processes (−0.45 s per medium, or all of it).
   - Thread the 8855 Schur solves of 98×98 (pumping.py:190). One thread does them at
     21 GFLOP/s, 35–40 % of one core's FMA peak and 3 % of 16 cores'. A NumPy batched solve was
     slower (562 ms).
   - `jit` `_zero_node_pumping` (861 ms of eager compilation, first call only).
2. **Python around the call, nearly all `native.combine` for the extrapolated start: 2.1 % (0.9 %);
   1.9 % at 512².** It runs 5 ms a slab at 256 and 19–44 ms at 512, and costs 2–3× more in situ
   than stand-alone.
3. **Imports: 1.2 % (16 %).** Lazy sympy and `scipy.integrate` save ~0.19 s. The first JAX
   computation adds ~0.1 s of backend start, which nothing removes.
4. **Slab create (FFTW_MEASURE): 0.25 % (3.2 %).** FFTW wisdom saved to disk would remove it.
5. **Uneven history in `NonlocalChi`: 0 % (1.9 %, 74 ms).** This is an interface question (z of
   each state), not a speed one.
6. **Tier 1, trapping closure:** 1.6 s at 64 per decade, ~8–11 s at the default. This is the only
   tier-1 item larger than a second. The poles build costs 0.3–0.43 s first (0.9 s with the imports)
   and 1–18 ms warm. That is under 1 % of any NLSE run longer than 90 s, so it is not worth
   optimising.

Not worth it (below 1 % of either run, or not on NLSE's path): `nonlocal_medium` (0.08 %, 1 %),
first touch (≤ 40 ms), the first `jnp`, library load, `propagate_slab`, the radial path, and the
FFI table evaluation and its `jvp`. `cylinder_operator` and `absorption_spectrum` take 1.5–2.2 s,
but only in docs and research checks. If they ever enter a loop, evaluate the spline on the upper
triangle only, which halves the work. Tier-3 compilation (3.8 s in a 9 s short `bench_reference.py`
run) is taken care of by the same JAX cache.

## Debloat inventory (no edits made)

- alkalichi/pumping.py:401 calls `build_superoperators(basis)` on every build (45 ms), while
  alkalichi/table.py:312 `_superoperators` already caches it for tier 1.
- alkalichi/pumping.py:414 runs `jax.lax.map` outside `jit`, which retraces on every call
  (415 ms against 330 ms under `jit`).
- alkalichi/pumping.py:232 `_zero_node_pumping` uses an eager `vmap` + `jvp` that compiles op by op
  (861 ms on the first call, 8 ms after).
- alkalichi/trapping.py:439-440 evaluates the spline on the full `reach` matrix, half of it 0.
- alkalichi/basis.py:8-9 and liouvillian.py:20-21 import sympy at import time (103 ms), and
  alkalichi/ballistic.py:23 imports `scipy.integrate` for the one `quad` at line 47.
- Benchmarks: the best-of timer appears five times (bench_slab_native.py:111,
  bench_slab_march.py:95, bench_slab_stages.py:178, bench_stages.py:138,
  bench_trajectory.py:65). The Gaussian beam appears twice (bench_slab_gmres.py:79,
  bench_slab_march.py:89) beside `propagation.gaussian_field`, which bench_slab.py and
  bench_reference.py use. Five `bench_slab*.py` scripts (1263 lines) overlap.
- tests/test_slab_solve_native.py:383-384 runs a non-converging solve to its cap (5.8 s).
- alkalichi/trapping.py:268 `transverse_transmission` has no test; only docs use it.
- alkalichi/nonlocal_chi.py:62: the 36–40 operator calls in the comment do not hold in NLSE, where
  a slab takes 58–67.

## Not measured

- No box (CUDA) run.
- No FFTW wisdom prototype: the 120 ms it would save is the measured create time.
- No direct tier-1 table at the default grid for 0 GHz or with the closure (extrapolated above from
  32 and 128 per decade).
- No 200-slab run at 128² or on mlx at 512².
- NLSE's own side, which was measured separately.
