# Two-beam pumping table: profile and structure of the fast block, 2026-12-05

Profile of `pumping.build_two_beam_table` at the docs configuration, the structure of the
fast block D that `_eliminate` factors, a prototype that uses that structure, and the
result of step 1 (`alkalichi/elimination.py`, the structured elimination in JAX, both
builders). The base is 652af72.

## Configuration

- Physics: 150 C (423.15 K); fluid D2 at -8e9 Hz (F2->F3'), defect D1 at +2e9 Hz
  (F2->F2'); local_rate 0 (transit 0, trapping 0); Gamma_self = [6.54e7, 4.64e7] rad/s;
  R_SE = 9.39e4 rad/s. Rb87 D1+D2 Zeeman basis, 32 levels, half-turn sector of 512
  coordinates: 18 slow, 494 fast.
- Grid: 4 points/decade, giving 18 fluid x 28 defect = 504 pairs (459 interior, 45 edge),
  times 17 Doppler classes = 8568 items (7803 interior, 765 edge).
- Mac: MacBook Pro M3 Max, 16 cores (12 P + 4 E), Accelerate. CPU JAX. Load average 3-26
  from other sessions outside the queue; each run gives its load.
- Box: Ryzen 3 4100, 4 cores / 8 threads, L3 4 MiB, scipy-openblas. CPU JAX,
  XLA_PYTHON_CLIENT_PREALLOCATE=false. Load average 9-18 from other jobs outside the queue,
  so the box numbers are inflated.
- Every run went through `ts`/`tsp`. Scripts are in the scratch work directory
  (prof.py, prof2.py, proto_table.py, bench_item.c, flops.py, blocks.py, schur.py).

## Whole build, reference (8 chunks on threads, PUMPING_BLAS_THREADS = 1)

| Machine | Run | Total | Edge pairs | Interior pairs | Setup and grid |
|---|---|---|---|---|---|
| Mac (load 12-26) | cold | 22.83 s | 7.22 s | 15.02 s | 0.60 s |
| Mac | warm | 21.80 s | 6.91 s | 14.50 s | 0.39 s |
| Box (load 15) | cold | 133.1 s | 51.1 s | 78.9 s | 3.05 s |
| Box | warm | 127.7 s | 45.4 s | 79.3 s | 2.97 s |

- Compile (in the cold run): interior chunk (58 pairs) 0.03 s trace+lower and 0.13 s compile;
  edge chunk (6 pairs) 0.05 + 0.29 s. On the box: 0.07 + 0.63 s and 0.28 + 1.38 s.
- Host transfers (grid and stacking): 0.00-0.03 s.
- Symmetry checks: the two-beam path has none.
- Throughput: 0.903 TFLOP in 21.5 s is 42 GFLOP/s on the Mac (6 % of its 16-thread f64
  peak). On the box it is 7 GFLOP/s (3 % of 262.8).

## Per-item stages, reference, 1 thread (136 items = 8 pairs x 17 classes)

Each row is cumulative. The share is of an interior item.

| Stage | Mac ms/item | Share | Box ms/item (BLAS 1) | Share |
|---|---|---|---|---|
| assemble L (fused sums of terms) | 0.911 | 20 % | 0.707 | 6 % |
| + gather D, C, B and LU(494) | 3.609 | 58 % | 9.587 | 79 % |
| (LU(494) alone) | 0.934 | 20 % | 2.924 | 26 % |
| + solve D^-1 C | 3.819 | 5 % | 10.932 | 12 % |
| + solve D^-2 C | 4.468 | 14 % | 11.189 | 2 % |
| + generator and readout = interior item | 4.650 | 4 % | 11.237 | 0 % |
| edge item (jvp through all of it) | 13.43 | 2.9 x interior | 81.0 | 7.2 x interior |

- Pre-gathering the term blocks before the sum (prof2) costs 0.017 ms/item on the Mac and
  0.059 on the box for the assembly, against 0.911 + 1.76 fused. The fused
  assemble-then-gather is the largest single cost on both machines. LU(494) is next.
- Single-thread sum: Mac 7803 x 4.65 + 765 x 13.43 = 46.6 s; with 8 chunks it is 21.5 s
  (2.2x on 16 cores). Box: 87.7 + 62.0 = 150 s against 128 s on 4 cores. The edge jvp alone
  is 40 % of the box build.
- LAPACK at the sizes involved, 1 thread: Mac dgetrf n=494 84.3 GFLOP/s, n=96 25.1. Box
  n=494 19.3, n=96 9.9. JAX batched LU at n=96: Mac 39.1, box 9.1 GFLOP/s.

## Structure of D (494 x 494, per item)

- 4356 nonzeros (1.8 %). The Rabi terms couple only the even set E (302: populations,
  excited coherences, gg_F1F2) with the odd set O (192: optical coherences). The constant,
  detuning, self-broadening and ground-relaxation terms have no E-O block.
  - D_OO has 60 components of at most 6 coordinates.
  - D_EE has 38 components, the largest 86 and 61.
  - D_EE, D_OO, and the Rabi blocks R^f, R^d depend only on the class. The pair enters
    only as the two scalars Omega_f, Omega_d. Nothing depends only on the pair.
- Reflection P: u maps m to -m with sign (-1)^F c_manifold, where c = +1 for ground, -1 for
  D1 and +1 for D2. P = to_real(kron(u, u)) restricted to the sector. P commutes with every
  term (2.2e-16), and fixes the thermal vector, the trace row and both readouts.
  - Block sizes: slow 10 (+) / 8 (-). Fast 246 (+: E 150, O 96) and 248 (-: E 152, O 96).
  - The readout rows live in the + block only.
- Optical Schur complement, per P block: S_O = D_OO - sum_ab Omega_a Omega_b R^a_OE D_EE^-1
  R^b_EO. This is 96 x 96 and 54-58 % dense, with cond 8.5. D_EE has cond 1.9e3, is
  factored once per class, and is solved with partial pivoting.
- Exact FLOPs (LAWN 41):

| Algorithm | Per item | Table (8568 items) |
|---|---|---|
| Reference: getrf(494) + 2 getrs + assembly | 98.56 + 6.82 MFLOP | 0.903 TFLOP |
| P split + Schur: per item | 2.597 MFLOP (2 x getrf(96) = 1.171) | 22.25 GFLOP |
| per-class precompute | 88.87 MFLOP per class | 1.511 GFLOP |

  The ratio is 37.9x. A no-pivot sparse LU of the full D (MMD order) is about 2.3 MFLOP/item,
  so it has no FLOP advantage over the Schur form.
  It would also need 2x2 pivots on gg_F1F2, whose diagonal R_SE is far below the 6.8 GHz
  rotation, and its stability is unverified.

## Prototype (JAX: pre-gathered blocks, P split, Schur, thread pool, jvp for edges)

| Machine | Chunks | Total warm | Setup | Class precompute | Edge | Interior |
|---|---|---|---|---|---|---|
| Mac (load 4-8) | 8 | 1.77 s | 0.43 | 0.37 | 0.47 | 0.49 |
| Mac | 1 | 2.43 s | 0.44 | 0.37 | 0.56 | 1.05 |
| Box (load 15-18) | 4 | 8.82 s | 2.07 | 1.06 | 2.75 | 2.93 |
| Box (load 9-12, rerun) | 8 | 8.05 s | 1.75 | 0.91 | 2.58 | 2.79 |
| Box (load 9-12, rerun) | 4 | 8.89 s | 1.76 | 1.61 | 2.70 | 2.81 |
| Box | 1 | 10.21 s | 1.97 | 0.96 | 3.19 | 4.08 |

The cold runs add 0.3-0.7 s (Mac) and 1-3 s (box).

- Accuracy against `build_two_beam_table`, whole table, max per-item normwise relative
  deviation:

| Output | Mac | Box |
|---|---|---|
| generator | 5.8e-13 | 3.5e-13 |
| fluid readout | 1.9e-13 | 1.6e-13 |
| defect readout | 8.0e-14 | 1.3e-13 |
| trace | 1.8e-15 | 2.4e-15 |

  The rounding floor of the reference is the reference against itself with the fast
  coordinates permuted. On 45 items it is 5.1e-13 / 8.3e-14 / 4.1e-14 / 1.0e-15, and the
  prototype on the same items gives 3.6e-13 / 8.0e-14 / 4.1e-14 / 1.1e-15.
  Elementwise, on entries above 1e-6 of their item's max, the deviation reaches 3e-8, all of
  it cancellation in small entries; step 1 below measures the elementwise floor.

## Native roofline probe (bench_item.c: the per-item Schur work, n = 96, naive C)

| Threads | Mac (s/table) | Box (s/table) |
|---|---|---|
| 1 | 2.564 (8.7 GFLOP/s) | 4.106 (5.4) |
| 4 | 0.656 | 0.931 (23.9) |
| 8 | 0.331 | 0.668 (SMT) |
| 16 | 0.223 (100 GFLOP/s) | - |

The kernel is a naive 4-column-tiled LU with no SIMD tuning. A tuned 96 x 96 LU reaches the
dgetrf rate (Mac 25, box 10 GFLOP/s per core) or better.

## Step 1: `alkalichi/elimination.py` in both builders

`elimination.fast_split` finds the optical split and the reflection per basis (a sign search
over c of each excited manifold; one block when the basis has no m) and projects the
pre-gathered term blocks; `all_class_factors` factors D_EE per class; `node_map` factors the
96 x 96 S_O per item and block. The Omega = 0 slope reuses the LU of S_O (dS_O from the
N_ab); no jvp. `build_pumping_table` (single beam, Omega_d absent) and
`build_two_beam_table` use it; without the split they fall back to `_eliminate`.

Warm build, minimum of the repeats, reference (652af72) then patch back to back in one queue
job; load average at the start and end of the job (it includes the job itself).

| Machine | Table | Reference | Patch | Ratio |
|---|---|---|---|---|
| Mac (load 20.5 -> 15.8) | two-beam docs, 8568 items | 19.65 s | 0.78 s | 25x |
| Mac | single-beam default (386 nodes x 23 classes) | 0.10 s | 0.03 s | 3x |
| Box (load 1.2 -> 10.0, BLAS 1 thread) | two-beam docs | 114.13 s | 6.31 s | 18x |
| Box | single-beam default | 0.60 s | 0.19 s | 3x |

Cold (first build in the process, compile included): Mac 21.04 -> 2.15 s two-beam and 0.68 ->
0.98 s single-beam; box 115.42 -> 9.68 s and 3.59 -> 3.09 s.

Accuracy, whole table. Floor: the reference against itself with the fast coordinates
permuted (default_rng(0), (1), (2)), the maximum of the three. Normwise is the max per-item
max |d| / max |ref|; elementwise is |d| / |ref| on entries above 1e-6 of their item's max.

| Output | Floor normwise | Floor max | Floor 99.9 % | Floor median | Patch normwise | Patch max | Patch 99.9 % | Patch median |
|---|---|---|---|---|---|---|---|---|
| two-beam generator | 3.70e-12 | 3.44e-7 | 1.89e-8 | 2.95e-13 | 5.81e-13 | 3.06e-8 | 2.71e-9 | 7.47e-14 |
| two-beam fluid readout | 2.15e-13 | 1.73e-8 | 1.47e-9 | 2.63e-15 | 1.88e-13 | 1.60e-8 | 4.73e-10 | 1.72e-15 |
| two-beam defect readout | 1.22e-13 | 2.53e-8 | 1.80e-9 | 1.26e-15 | 7.75e-14 | 1.48e-8 | 1.16e-9 | 9.54e-16 |
| two-beam trace | 2.25e-15 | 2.11e-15 | 8.88e-16 | 2.22e-16 | 1.83e-15 | 1.78e-15 | 1.05e-15 | 2.22e-16 |
| single-beam generator | 6.16e-13 | 1.02e-10 | 2.39e-11 | 1.40e-15 | 5.19e-13 | 1.10e-10 | 2.56e-11 | 2.39e-15 |
| single-beam readout | 2.21e-14 | 8.06e-14 | 1.69e-14 | 2.09e-16 | 3.04e-14 | 6.37e-14 | 2.31e-14 | 3.35e-16 |
| single-beam trace | 7.77e-16 | 8.88e-16 | 5.55e-16 | 0 | 2.00e-15 | 2.00e-15 | 8.88e-16 | 2.22e-16 |

The patch sits at the floor; the single-beam trace differs by 9 ulp at most.

What remains of the box build (6.3 s for 22 GFLOP) is per-op XLA overhead on 96 x 96 work:
step 2 (a native kernel) targets it.
