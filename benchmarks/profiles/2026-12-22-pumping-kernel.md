# Pumping tables: blocked kernel and a two-beam build in batches (2026-12-22)

The per-item kernel of the pumping tables (`native/cpu/pumping.cpp`) factors the 96 x 96 optical
block S_O of every (class, node) item, then solves for the generator and the readout rows. It now
runs one blocked, bordered LU (`native/cpu/blocked.h`), skips the zero blocks of the sums and redoes
an unstable item with K = 1 from the same factors. The two-beam build writes the table in batches of
8 fluid nodes instead of holding every node's kernel output and complex copies.

The private FFI signature of `alkalichi_cpu_pumping` changed (complex rows, a `growth_limit`
attribute), so the ABI version goes from 32 to 33. The public API and the tables' format are unchanged.

## Configuration

- Before: 76266f8. After: 76266f8 plus this change.
- 87Rb, 150 °C, float64, JAX 0.12.2. Two-beam table: detunings −2.5 and −2 GHz, 829 velocity classes,
  34 x 54 nodes, n_o = 96, n_e = 150, k = 10. Trapped table: `count=21`, −2.5 GHz (19 classes) and
  −0.25 GHz (127 classes). The 19 classes are the uniform mesh used up to ad38258; since 8c3d367 the
  default at −2.5 GHz is a Gauss-Hermite mesh of 6, not timed here.
- Apple M3 Max (12 P cores), before and after in one job of the timing queue, but on a loaded
  machine: load average 20 to 35 during every run below. After the review fixes (pivot rule for NaN,
  base ad38258) the two-beam build took 9.7, 9.5 and 9.5 s at load 12 to 26, with the same values.

```sh
uv run python -c "from alkalichi.pumping import build_two_beam_table as b; b(423.15, -2.5e9, -2e9, cache=False)"
uv run python benchmarks/bench_trapped_table.py
uv run python benchmarks/bench_trapped_table.py --detuning=-0.25e9
```

## Result

| Build, M3 Max | Before | After |
|---|---|---|
| two-beam, three builds of one process | 25.5, 25.2, 24.4 s | 9.5, 10.4, 11.6 s |
| of which kernel calls, first build | 21.2 s | 7.3 s |
| trapped −2.5 GHz, best repeat of two runs | 1.29, 0.88 s | 0.64, 0.40 s |
| trapped −0.25 GHz, best repeat of two runs | 5.86, 6.15 s | 2.67, 3.01 s |

| Peak resident memory | Before | After |
|---|---|---|
| two-beam, first build | 10.4 GiB | 4.2 GiB |
| two-beam, rebuilt while the previous table is held | 15.0 GiB | 7.1 GiB |
| trapped −2.5 GHz | 1000 MiB | 931 MiB |
| trapped −0.25 GHz | 3595 MiB | 3520 MiB |

Box (AMD Ryzen 3 4100, 4 cores, 8 threads, AVX2 kernels built with GCC; load average 3 to 4). The
two-beam table has 401 uniform classes there: the 10.4 GiB of 829 classes before the change are too
close to its 15 GiB of memory, and were not tried:

| Build, box | Before | After |
|---|---|---|
| two-beam, two builds of one process | 51.1, 49.2 s | 21.2, 24.5 s |
| of which `native_nodes` | 42.2, 40.2 s | 14.8, 15.5 s |
| peak memory, first and second build | 3.49, 4.38 GiB | 1.94, 2.82 GiB |
| trapped −2.5 GHz, three calls | 5.32, 3.17, 3.15 s | 4.29, 2.01, 1.86 s |
| trapped −2.5 GHz, peak memory | 1102 MiB | 1015 MiB |
| trapped −0.25 GHz, three calls | 23.9, 21.4, 21.8 s | 15.8, 13.0, 12.8 s |
| trapped −0.25 GHz, peak memory | 3704 MiB | 3615 MiB |

About 1.3 GiB of the two-beam peak is there after `build_superoperators`, before the first kernel call.

## Where the time went

Two-beam build before the change, 21.5 to 22.7 s: kernel on the interior nodes 75 %, its second pass
with K = 1 5 %, kernel on the edge nodes 4.5 %, numpy around the kernel 6.5 %, `build_superoperators`
5 %. Inside an interior item (162 µs, one thread): LU 40 %, solve for w = h S^-1 20 %, K 17 %, solve for
y 9 %, sum of S_O 6 %, eigenvalues 5 %.

What each step changes:

- One right-looking LU with panels of 8 columns (`PANEL`) and one 8 x 6 register tile. Its borders
  carry the right-hand sides, so y needs only the backward and w only the U solve; explicit inverses
  of the 8 x 8 diagonal triangles turn the solves into the same tile.
- The optical coherences are ordered by driven line (`elimination._by_line`): 39 % of the 8 x 8 blocks
  of the terms of S_O are then nonzero, and the sums read only those.
- A lone block is put on the table's coordinates, so its projections are the identity and the kernel
  writes the table's values, complex rows included.
- The K = 1 redo of the items above the growth limit (8.0 % of the interior ones) happens in the item,
  from the S_O factors already there.
- Eigenvalues come from `schur.h` instead of LAPACK's `dgeev`: 3.3 against 6.6 µs at k = 10.

On x86, GCC inlines the kernel into its AVX2 clone; Clang does not (Apple clang 21 emits no 256-bit
register in `pumping.cpp`), so a Clang build runs the baseline instructions there.

One interior item on one thread: 153 to 162 µs before, 56 to 59 µs after.

## Roofline

Closed form at n = 96, k = 10, two lines: bordered LU 0.79 MFLOP, q y 0.18, two triangular solves 0.18,
sums 0.06, K, rows and eigenvalues 0.07: 1.28 MFLOP per item. 1.52 M items in 7.3 s are 268 GFLOP/s,
34 % of the ~780 GFLOP/s of the 12 P cores (12 x 16 FLOP/cycle x 4.05 GHz), measured at load average 33.
Before, the older count of 1.38 MFLOP per item gave 104 GFLOP/s, 13 %. On one core the tile
alone runs at 46 to 52 GFLOP/s and the bordered LU, 31.6 µs, at 25 GFLOP/s.

## Options not taken

Times per 96 x 96 bordered LU or per item, one thread:

- panels of 4, 6, 12 or 16 columns: 32.1, 30.5, 31.0, 34.0 µs, against 29.2 µs for 8;
- left-looking (Crout) LU: 29.5 against 28.3 µs; recursion inside the panel: about 0.4 µs better;
- Accelerate: `dgetrf` 25.4 µs without the borders, and its `getrs` does not scale over the threads;
- eliminating the sparse part of S_O first: about 5 µs by estimate, for a second elimination order;
- sharing work along a row of nodes: the coupling has full rank (64 of 64), so there is nothing to share;
- a Neumann series: its spectral radius is below 0.1 on only 21 % of the nodes;
- one kernel call for the whole grid instead of batches: same time, 5.3 to 5.7 GiB on the first build.

## Accuracy

After against before, on every third fluid and fourth defect node of the two-beam table (139 272
items), max |after − before| over max |before|:

| Field | Max | 99.9 % of the entries |
|---|---|---|
| generator | 7.3e-11 | 5.6e-18 |
| D1 readout | 9.1e-11 | 2.5e-15 |
| D2 readout | 3.4e-11 | 4.2e-15 |
| trace | 2.2e-13 | 6.4e-15 |

One item of the 139 272 is above 1e-11. K is ill-conditioned there (condition 3e2 to 1.5e3 on the worst
items, all at the highest fluid intensities), and neither kernel is right to 1e-11: on 48 hard items against a
40-digit solution from the same inputs, the largest error is 2.6e-10 before and 2.4e-10 after, the
median 3.6e-14 and 3.9e-14.

On the box (401 classes, same nodes) every field agrees within 8.7e-12.

Trapped tables on the M3 Max, `count=21`, every entry:

| Field | −2.5 GHz | −0.25 GHz |
|---|---|---|
| generator correction | 9.1e-16 | 1.9e-15 |
| readout correction | 1.8e-15 | 1.4e-15 |
| decay | 1.8e-15 | 5.4e-15 |
| laser | 1.5e-14 | 1.4e-15 |
| uptake | 1.5e-15 | 4.7e-15 |
| trace correction, absolute | 7.3e-15 | 1.4e-14 |

The trace is 1 when `local_rate` is 0, so its correction is round-off in both builds: its deviation is
as large as the correction itself, and only the absolute value means something.
