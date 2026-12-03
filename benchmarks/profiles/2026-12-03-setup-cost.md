# Setup cost of a tier-2 process: imports, pumping table, medium, 2026-12-03

The fixed cost NLSE pays per process before the first slab, before and after the change that
lands with this record: superoperators cached once per basis (`liouvillian._superoperators`),
the node map and the zero node of `build_pumping_table` compiled (`pumping._node_map`,
`pumping._zero_nodes`) and run as `PUMPING_CHUNKS` chunks on concurrent threads, the table
memoised on its arguments when the basis and the rates are the defaults, and `scipy.integrate`
imported inside `ballistic.kernel`. Every table and medium array is bit-identical to 0ec07e7.

## Configuration

- MacBook Pro M3 Max, 16 cores (12 P + 4 E), Python 3.13.18, JAX/jaxlib 0.12.1, NumPy 2.5.5,
  float64, native library with 16 threads (`native.N_THREADS`).
- Commit 0ec07e7 ("before") and 0ec07e7 + this change ("after"), one fresh process per run,
  one job at a time in the task-spooler queue. Load average 5-7 from other sessions outside the
  queue (17 during the thread runs, whose figures are ratios within one process).
- Operating point: 150 °C (423.15 K), −2 GHz, default table (1 W/m² to 1 MW/m², 64 nodes per
  decade: 385 positive nodes, 23 velocity classes, 8 slow and 98 fast coordinates).
- Process total: one script that imports, builds the table, builds the medium on a 12.8 mm
  window, marches 6 slabs of a Gaussian beam (1 W, power ×0.99 and waist ×1.01 per slab),
  rebuilds the table (the warm repeat), rebuilds the medium and cold-starts a second one.

## Before and after

| Stage (ms, min-max over runs) | before | after | after + JAX cache |
|---|---|---|---|
| imports (`nonlocal_chi`, `pumping`, `native`, `ballistic`), 5 runs | 604-619 | 508-526 | — |
| `build_pumping_table`, first call | 1233 (2 runs) | 576-580 | 264-272 |
| same, equal repeat in the process | 471-477 | 0.0 (memoised) | 0.0 |
| same, −2.2 GHz after −2.1 GHz (both 19 classes: compiled shapes) | 421-422 | 70-77 | 70-72 |
| same, new class count (−2.1 GHz: 19, 430 K: 31; recompiled) | 894-1063 | 350-403 | 134-175 (cache warm) |
| `nonlocal_medium`, first call (128², 256²) | 35-37 | 37-40 | — |
| process total, 128², 3 runs | 2832-2865 | 1600-1636 | 1283-1452 |
| process total, 256², 3 runs | 4175-4277 | 2946-3006 | 2640-2690 |

The process total also loses the warm repeat of the table (476 ms before), now a memo hit.
`nonlocal_medium` is not changed (37 ms). `tests/test_slab_solve_native.py::test_rejects_bad_methods_states_and_arrays`
caps `MAX_RESTARTS` at 1 for its non-converging solve: 0.95 s, was 5.8 s; it still asserts the
"did not converge" RuntimeError.

### Where the time went

- Imports: `scipy.integrate` cost 85-100 ms (`python -X importtime`: `alkalichi.ballistic`
  143 → 43 ms cumulative); it serves only `ballistic.kernel` (tests, docs). SymPy (100 ms) is
  not made lazy: `production_basis()` calls `wigner_3j`/`wigner_6j` in every NLSE run, so a
  lazy import only moves it.
- Zero node: the eager `jax.jvp` of `zero_field_pumping` traced op by op for 849 ms on the first
  call (8 ms later); compiled, 92 ms the first time and 1 ms after.
- Node map (8855 Schur solves, 6.9 GFLOP): eager `lax.map` 416-439 ms, one compiled call
  321-324 ms, i.e. 21 GFLOP/s on one core. XLA runs a device's calls one at a time: dispatching
  the chunks asynchronously from one thread stays at 328-346 ms. Blocking calls from a thread
  pool run them in parallel, bit-identical: 4 chunks 113 ms, 8 chunks 70 ms, 12 64 ms, 16
  57-60 ms. `PUMPING_CHUNKS = 8` takes most of it with half the cores.
- Remaining first call (576 ms): about 300 ms of XLA compilation (what the persistent cache
  removes), then tracing, the basis, `collision_rates`, the superoperators and the 70 ms solve.

### Persistent compilation cache (host side, not set by the library)

It is process-global, so the host application sets it; with it the first call falls from
576-580 ms to 264-272 ms and the 256² process from 2946-3006 ms to 2640-2690 ms (444 KiB):

    export JAX_COMPILATION_CACHE_DIR=~/.cache/jax JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
    export JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0   # before Python starts, or jax.config.update(...)

## JAX/XLA threads during a march (128², stand-alone)

The PJRT CPU client creates four pools of `max(DefaultThreadPoolSize(), device count)`
threads (XLACompile, XLAExecute, XLAPjRtCpuClient, XLAEigen;
[cpu_client.cc](https://github.com/openxla/xla/blob/cb8564dde6a79b07e91075a60b8fdf8333f44e35/xla/pjrt/cpu/cpu_client.cc#L486-L496)),
sized by the environment variable `PJRT_NPROC`, then `NPROC`, else the core count
([utils.cc](https://github.com/openxla/xla/blob/cb8564dde6a79b07e91075a60b8fdf8333f44e35/xla/pjrt/utils.cc#L886-L897)).
(XLA main at that commit; the installed jaxlib 0.12.1 `libjax_common.dylib` holds both variable
names.) It is read when the CPU client is created, so only the host can set it.

| | default | `PJRT_NPROC=4` | `PJRT_NPROC=1` |
|---|---|---|---|
| threads after the CPU client is created | 82 | 34 | 22 |
| threads during the march (with the native pool) | 105-106 | 57-58 | 45 |
| threads with > 5 ms CPU over 8 warm marches | 16 (native pool) | 16 | 16 |
| warm march median, 8 marches × 2 processes | 379, 380 | 375, 388 | 370, 375 |
| `build_pumping_table`, after (2 processes) | 557, 557 | 621, 626 | 884, 898 |
| threads with > 5 ms CPU in the table build | 34 | 22 | 20 |
| `build_pumping_table`, before (2 processes) | 1225, 1226 | — | 1269, 1273 |

The JAX threads are parked during the march: none ran 5 ms of CPU across 8 marches (about 3 s)
and `ps -M` lists them all sleeping. Capping them changes the march within its run-to-run
spread, so they do not explain a slower march in situ. The table build uses them: the
concurrent chunks run on the XLA pools, and `PJRT_NPROC=1` costs it 330 ms (45 ms before this
change). Not recommended.
