# The radial two-beam march, `native` against `jax` (2026-12-11)

`chi_maps` on a radial grid solves in the compiled extension since 8751c54: the nodes laid
out on rows of `RADIAL_ROW`. The first sections time that tree, where the convolution was a
dense matrix over the cell's nodes; the last one times the hierarchical (HODLR) convolution
that replaced it, and is the source of `RADIAL_ROW`, `RADIAL_THREADS`
(`alkalichi/nonlocal_chi.py`) and of the ratios in `docs/how-to/nonlocal-slab.md`.

## Configuration

- Tree: 8751c54.
- A march of the two-beam radial model of the swimmer fit (unpublished, so its script is
  not in this repository): `chi_maps` once per 1 mm slab, 20 slabs (10 at 8192 nodes), the
  state passed from slab to slab. ⁸⁷Rb at 150 °C, fluid at −4 GHz and defect at +2.5 GHz,
  0.1 W in a 1.7 mm fluid waist with an 80 µm defect, grid radius 14 mm; 19 velocity
  classes × 10 populations, a table of 145 × 241 nodes; 1858 of 2048 nodes in the cell
  (3716 of 4096, 7432 of 8192). `SOLVE_TOLERANCE` 1e-5, `RADIAL_ROW` 256 unless stated.
- "Warm slab" is the median `chi_maps` wall time from the third call on; stages are the
  medians of `slab_solve`'s `stage_ms` over the same calls.
- Machine: Apple M3 Max, 16 threads, one run each through the Mac's job queue. Load average
  at the start: 5.9 to 8.1 from other sessions for the 2048 rows, 1.9 for 4096 and 8192.
- Raw output: [2026-12-11-radial-native.log](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-11-radial-native.log).

## Result

| Nodes | Warm slab, `native` | Warm slab, `jax` | March, `native` | March, `jax` | Peak RSS, `native` | Peak RSS, `jax` |
|---|---|---|---|---|---|---|
| 2048 | 200–205 ms | 546 ms | 6.02–6.16 s | 14.27 s | not measured | not measured |
| 4096 | 1.18 s | 1.90 s | 28.5 s | 45.5 s | 6.6 GB | 6.1 GB |
| 8192 (10 slabs) | 3.56 s | 3.51 s | 63.6 s | 64.5 s | 13.0 GB | 11.0 GB |

`native` is 2.7 times faster at 2048 nodes, 1.6 times at 4096 and level with `jax` at 8192:
`method=None` picked it up to 4096 nodes on that tree.

The `native` warm slab by stage (ms), and its operator calls:

| Nodes | Pass 1 (rows) | Dense product | Pass 3 (rows) | GMRES and sweeps | Setup | Operator calls, warm |
|---|---|---|---|---|---|---|
| 2048 | 20–21 | 98–103 | 12 | 14 | 50–51 | 264–453 |
| 4096 | 86 | 941 | 44 | 41 | 54 | 330–965 |
| 8192 | 114 | 3203 | 71 | 82 | 60 | 334–1211 |

The dense product reads the P² matrix (27.6 MB at 2048 nodes) once per operator call: it is
half of the slab at 2048 nodes and 90 % at 8192, where the calls of a slab also grow along
the march.

Warm slab at 2048 nodes against `RADIAL_ROW`:

| `RADIAL_ROW` | 16 | 32 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|---|
| Warm slab (ms) | 253 | 254 | 240 | 200–205 | 214 | 238 | 283 |

## After the hierarchical convolution (07957c4)

The extension now applies the convolution as the JAX solve does, in hierarchical low-rank
form (`native/cpu/hierarchical.cpp`), inverts only the table nodes the window touches,
keeps the drive table between slabs, runs on 10 threads (`RADIAL_THREADS`) with
`RADIAL_ROW` = 128 and sweeps in chunks of 2048. Same march and machine as above, 20 slabs
at every size, one run each through the job queue, load average 3.2 to 9.1 at the starts.
Raw output of the 4096 to 16384 rows: [2026-12-11-radial-hodlr.log](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-11-radial-hodlr.log).
The 2048 row is an earlier run of the same patches: `native` on 272f57f plus the series
(load 5.1), `jax` on 8751c54 (load 4.6 to 5.0; the JAX path is the same code).

| Nodes | Warm slab, `native` | Warm slab, `jax` | Ratio | Operator calls, `native`, warm median | Convolutions, `jax`, warm median |
|---|---|---|---|---|---|
| 2048 | 50.7 ms | 595 ms | 11.7 | 412 | 506 |
| 4096 | 202 ms | 2.34 s | 11.6 | 841 | 1066 |
| 8192 | 1.02 s | 7.93 s | 7.8 | 1347 | 1840 |
| 16384 | 4.29 s | 28.6 s | 6.7 | 2671 | 3380 |

`native` is faster at every size, so `method=None` picks it on a radial grid of any size
(`RADIAL_NATIVE_MAX_NODES` is gone). Peak RSS was not measured in these runs.

The `native` warm slab by stage (ms, medians):

| Nodes | Pass 1 (rows) | HODLR product | Pass 3 (rows) | GMRES and sweeps | Setup |
|---|---|---|---|---|---|
| 4096 | 40 | 121 | 8.5 | 25 | 3.7 |
| 8192 | 129 | 748 | 29 | 97 | 6.3 |
| 16384 | 451 | 3347 | 106 | 364 | 11 |

`RADIAL_THREADS` and `RADIAL_ROW` come from this sweep at 2048 nodes (warm `slab_solve`,
ms, one run each, load average 3.3 to 6.2, with the sweep chunk still at 8192; raw output:
[2026-12-11-radial-hodlr-sweep.log](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-11-radial-hodlr-sweep.log)):

| Threads | `RADIAL_ROW` 128 | 192 | 256 |
|---|---|---|---|
| 6 | 68.3 | 68.8 | 73.9 |
| 8 | 62.7, 66.4 | 67.3 | 64.0, 69.6 |
| 10 | 62.6 | 63.1 | 76.5 |
| 12 | 65.8 | – | 73.0 |
| 16 | 149.8 | – | 107.0 |

Ten threads on rows of 128 are the fastest or level with it; at 16 threads the M3 Max's
four efficiency cores straggle in the short passes. With the chunk of 2048, 10 threads take
46.6 and 47.6 ms and 12 threads 45.8 ms (same log). The header of
[`2026-12-11-radial-hodlr.log`](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-11-radial-hodlr.log) prints `threads 16`, the library's default: on a radial grid
the solve takes `min(RADIAL_THREADS, N_THREADS)` = 10 whatever the script prints.

Two things are left open. The time per operator call triples from 4096 to 8192 nodes, for
twice the nodes (0.23 ms a call, then 0.75 ms; 1.6 ms at 16384). And the calls of a slab
climb along the march to the cold count and past it: at 4096 nodes 1074 calls on the cold
slab, 330 on the first extrapolated one and 965 sixteen slabs in; on the last slab 2260
against 1087 cold at 8192 nodes and 4565 against 1091 at 16384. A plane window's calls
stay level along a march (`2026-12-09-mac-slab.md`).

## The near-axis block (later the same day)

The climb of the calls is closed by a coarse block in the preconditioner: the nodes at
r < `RADIAL_BLOCK_RADIUS` (0.2 mm, 0.8 of the transport length u / γ_c = 0.248 mm) are
solved exactly per class (`ak_slab_medium.block`, ABI 27). Same march, M3 Max, 10 threads,
load average 2.5 to 5.5, median warm slab (raw output:
[2026-12-11-radial-block.log](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-11-radial-block.log), `base*` before, `own*` and
`blk*` after):

| Nodes | Before, ms / calls | After, ms / calls | Block pixels |
|---|---|---|---|
| 2048 | 46.6 / 412 | 37.2 / 217 | 29 |
| 4096 | 209.9 / 841 | 112.6 / 242 | 58 |
| 8192 | 1025.0 / 1347 | 388.3 / 262 | 117 |

At 8192 nodes the last slab takes 267 calls against 2233, and the LU factors cost 108 ms of
the 388. A second, independent build of the same design measured 48.0 → 35.5 ms (−26 %) at
2048 nodes and 197.1 → 112.5 ms (−43 %) at 4096: the figures the how-to quotes. Radius
sweep (calls / ms at 2048, then 4096): 0.1 mm 397 / 50.2, 628 / 176.7; 0.2 mm 217 / 37.2,
242 / 112.6; 0.4 mm 200 / 68.1, 221 / 234.2.

Costs. Against a `native` solve at tolerance 1e-8 the error of χ rises from 4.9e-7 to
5.9e-6 at 2048 nodes (9.1e-7 to 5.2e-6 at 4096), inside `SOLVE_TOLERANCE` 1e-5 and level
with `jax` (5.1e-6, 3.2e-6). Without a narrow on-axis beam the block does not pay: a
one-beam table takes 5 to 12 % more calls (2048 nodes: 447 → 498 cold, 103 → 112 warm),
and a 2.2 mm beam alone about 15 % more. One whole row of the swimmer fit (2048 nodes,
table then two marches, one run each, load 5 to 7): 67 s before, 65 s after; the pair march
28 → 23 s, the one-beam march 19 → 21 s, the table 20 s both times.

## The fit row's table: growth test in the kernel

The table of that row (`build_two_beam_table` at 150 °C, −4 / +2.5 GHz, 32 nodes per decade,
fluid to 3e6 and defect to 3e8 W/m²: 145 × 241 nodes × 19 classes, one block of 96 optical
coherences and 10 populations, then `two_beam_medium` on 2048 radial nodes) took 20.3 s at
d47d738, under cProfile: the kernel 6.9 s, `numpy.linalg.eigvals` 8.7 s (the growth test
of `pumping._growing`, twice over the 656 640 generators) and 2.3 s of JAX for the plain
Schur complement of the 14 894 growing items (2.3 %). The kernel (ABI 28) now returns each
item's growth rate (LAPACK `dgeev`, 10 × 10, on its own threads) and computes the growing
items again with K = 1:

| Tree | Table | Kernel | Growth test | Plain items |
|---|---|---|---|---|
| d47d738 | 20.3 s | 6.9 s | 8.7 s (numpy) | 2.3 s (JAX) |
| growth test in the kernel | 9.5 s | 7.5 s, both included | – | – |

M3 Max, 16 threads, one run each through the job queue, nothing else queued, load average
4.0 at the second. Raw output: [2026-12-11-table-growth.log](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-11-table-growth.log).
Without the library the JAX path keeps the numpy test.

## Classes at once: lanes

The solve took its 19 classes one after another, each pass forked over 10 pool threads: on
1858 pixels a pass is about 59 µs, so the forks and joins (about 8 per operator call, 224
calls a warm slab) and the latency-bound passes took about 22 of the 35 ms; sweeps and setup
did not speed up past 3 threads. The classes are independent, so `slab_solve` (ABI 29,
`ak_slab_problem.lanes`) now solves up to `RADIAL_LANES` = 10 of them at once, each on one
thread with its own Krylov vectors, coarse block and convolution buffers, with no barrier
inside a class. The exit fields of the 20-slab march are bit for bit those of ff53cc1.

| Tree | Threads : lanes | Warm `slab_solve` | Warm `chi_maps` |
|---|---|---|---|
| ff53cc1 | 10 : – | 34.8 ms | 39.3 ms |
| lanes | 10 : 10 (default) | 25.0 to 25.3 ms | 29.3 to 29.7 ms |
| lanes | 12 : 12 | 23.8 to 24.3 ms | 28.2 to 28.6 ms |
| lanes | 16 : 16 | 22.3 to 23.4 ms | 26.6 to 28.1 ms |

M3 Max (12 performance and 4 efficiency cores), two-beam radial march of the fit, 2048 nodes,
20 slabs of 1 mm, medians from the third slab on, each run alone in the job queue (1-minute
load 5.5 to 10.6, mostly the run's own pool). With lanes `stage_ms` is thread ms summed over
the lanes: [50.6 108.9 2.6 21.9 20.5 0.2] at 10 lanes against [35.1 94.6 2.1 15.8 20.8 1.1]
on one thread, so an operator call costs about 25 % more beside nine others (0.76 → 0.95 ms),
and the longest class (18 to 23 calls, 17 to 23 ms) is the floor from 12 lanes on. Sixteen
lanes take the efficiency cores for 1.5 to 2 ms more and are not the default. The plane solve
is unchanged (one lane on an FFT slab; `bench_slab_march.py --window 256 --method native
--tolerance 1e-5` within 2 %). Raw output: [2026-12-11-solve-lanes.log](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-11-solve-lanes.log).

## The radial solve on the Apple GPU (`method="metal"`)

Over the whole cell the calls double (427 a slab at the median of 200 slabs against 224 in the
first 20), and the CPU lanes then spend 45 to 52 ms a slab. The Metal library now takes a radial
slab (`ak_slab_medium.convolution`): every class is solved at once in lockstep on the device, in
float32, one command buffer per GMRES cycle, with the CPU's preconditioner and coarse block
(E⁻¹ formed in float64 on the host by LAPACK); tau, the drive and the warm start stay on the
host in float64. No ABI change.

| Solver | March, 200 slabs | Warm `slab_solve` | Calls a slab |
|---|---|---|---|
| CPU, 10 lanes (dce3607) | 14.16 s | 51.9 ms | 427 |
| Metal | 9.56, 9.74 s | 35.8, 35.7 ms | 705 |

M3 Max, two-beam radial march of the fit, 2048 nodes, 19 classes × 10 ground states, 200 slabs
of 1 mm, tolerance 1e-5, medians from the third slab on, each run alone in the job queue
(1-minute load 8 to 11.5, another session's job beside; an hour earlier at load 4 to 14 the
CPU march took 12.84 and 12.87 s, Metal 9.42 and 9.61 s). The first two Metal slabs cost about
300 to 500 and 170 ms (pipelines and buffers).

float32 error, measured on the same march against the CPU's: χ within 6.7e-6 of its maximum,
exit fields within 5.2e-5 and 7.3e-5 of theirs. A class stops at a float32 residual of
(tolerance − 2.5e-6) × reference and reports it plus 2.5e-6; no class is checked in float64.
Recomputed in float64 on the host, the worst residual was 9.70e-6 and the largest gap to the
float32 one 2.21e-6: the margin is measured on this march, not a bound.

Limit found the same evening on the fit's own rows (150 °C, fluid 4.5 W of waist 1.6 mm,
super-Gaussian order 1.15, defect 100 mW of entrance waist 80 µm, −4 / +2.5 GHz): three rows of
four raise at tolerance 1e-5, a class reporting 1.003e-5 to 1.007e-5 after `MAX_RESTARTS` = 40
cycles, so its float32 residual stalls near 7.55e-6 of the reference, just above the aim of
7.5e-6. The fourth row (100 mW, waist 1.7 mm) passes, 33 s against 38 s a pair. The solve has no
float64 refinement to get below that floor (it has one since the same night, last section).
Raw output:
[2026-12-11-metal-radial.log](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-11-metal-radial.log).

## The float64 check of the radial Metal solve (the same night)

The margin above was not a bound. On the fit's fluid-alone march (the first march of each fit
row; fluid 4.5 W, waist 1.6 mm, order 1.15, −4 / +2.5 GHz, 2048 nodes, 200 slabs) the base
3071c1e raised at slab 178, and 43 of the 178 slabs it had certified kept a float64 residual
above 1e-5 (worst 1.100e-5, reported as 9.989e-6; r64 − r32 up to 3.5e-6).

Now every class is checked in float64 on the host (the CPU library's operator and HODLR
factors) and the solve reports that residual, with no margin. A class above the tolerance gets
up to three float32 correction solves, summed in float64. The device ends a class at 0.75 ×
tolerance, or when a cycle keeps more than 0.995 of its residual (the float32 floor).

| march (200 slabs, r64 of each slab from the CPU library) | base 3071c1e | with the check |
|---|---|---|
| fluid alone | raises at slab 178, 43 slabs over 1e-5 | passes, max r64 9.997e-6 |
| fluid alone, spin exchange × 0.6 | raises at slab 116 | passes, max r64 9.998e-6 |
| fluid alone, spin exchange × 0.8 | raises at slab 122 | passes, max r64 1.000e-5 |
| fit-beam pair | passes, max r64 9.388e-6 | passes, max r64 9.560e-6 |
| default-beam pair (the section above) | passes, max r64 9.698e-6 | passes, max r64 9.670e-6 |

No slab of the five marches is over 1e-5 any more, the reported residual is the CPU's to
2.2e-16, and χ against the CPU's is unchanged (within 8.45e-6 of its maximum at worst).

Cost, default-beam pair, base and fix alternated in one sitting (1-minute load about 13 at the
start, another session's job in the queue): warm median `slab_solve` 35.5 and 35.8 ms at the
base (march 9.46 and 9.51 s, 705 operator calls a slab), 37.3 and 37.5 ms with the check (10.66
and 10.31 s, 689 calls). The check costs 3.4 ms a slab, the stall exit gives back 1.9 ms of GPU
time. Device aim and stall exit, warm median ms (fluid alone, fit-beam pair): aim = tolerance,
no stall exit 42.4, 40.5; with it 40.2, 40.1; aim = 0.75 × tolerance, no stall exit 41.8, 39.7;
with it 37.4, 37.6 (kept). A stall ratio of 0.9 made the fluid-alone march raise by slab 70.
Raw output: [2026-12-11-metal-radial-f64.log](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-11-metal-radial-f64.log).
