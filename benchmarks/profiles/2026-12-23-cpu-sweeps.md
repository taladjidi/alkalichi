# CPU slab solve: longer sweep tasks and two Arnoldi steps per basis read (2026-12-23)

Lever 3 of [kernel-counters](2026-12-23-kernel-counters.md): the Krylov sweeps of a two-beam slab with `"native"`. Two changes in `native/cpu/slab_solve.cpp`:

- **Longer tasks.** Vectors of 131072 entries and more are swept in pool tasks of 16384 doubles instead of 2048 (`LONG_SWEEP_CHUNK`). The task size depends on
  the length only, so the sums do not depend on the number of threads.
- **Two steps per pass.** From the fifth basis vector on, two operator calls are made first and both new vectors are orthogonalised together (`block_step`), so the basis
  is read twice per two steps instead of four times. One step is taken when one more at the last reduction would meet the tolerance, or when the cycle has no room for two.
  A class that closes on the first step of a pair has paid one operator call more: at most 55 calls against 53 over ten classes (32², one beam, the cases of `test_slab_solve_matches_native`).

A warm two-beam slab takes 0.76 to 0.85 of the time on the M3 Max and 0.89 on the Ryzen 3 4100, with the same number of operator calls.

## Configuration

- "Before" is 0d31c37; "after" is the same commit with both changes. `"native"`, default mesh and tolerance (1e-5), 87Rb D2, 150 °C, window 12.8 mm.
- One beam (`one`): 5 W at −2.5 GHz from F2_F3p, waist 2.23 mm. Near resonance (`near`): the same beam at −0.5 GHz and 120 °C. Two beams (`two`): that beam at −3.6423 GHz, 5 W, and a defect of 0.14 W, waist 1 mm,
  at +2.5036 GHz, no wall. The number is the side of the grid. Radial: 1024 nodes.
- A warm slab: the power swings by 10 % over 63 slabs, at most 1 % from one slab to the next. Time is that of the whole `chi_map` or `chi_maps` call, the median from the seventh slab on of 24 (14 for near256, 10 for two512).
  Each table gives the median of three interleaved rounds, with their range in brackets.
- Apple M3 Max, 16 threads; Ryzen 3 4100, 8 threads. One job at a time through each machine's queue.
- "Sweeps" is the time in the sweeps of `AK_SLAB_STAGES`; "basis read" is counted from the steps taken.

## Timings

| M3 Max | Slab, before | after | ratio | Sweeps, ms | Basis read, GB | Operator calls |
|---|---|---|---|---|---|---|
| one128 | 16.3 (15.8–16.9) | 15.5 (13.2–16.5) | 0.95 | 3.3 → 2.8 | 0.181 → 0.181 | 14.5 |
| two128 | 37.5 (37.2–39.1) | 31.9 (24.4–32.0) | **0.85** | 11.8 → 5.8 | 0.794 → 0.632 | 57 |
| one256 | 23.5 (21.9–23.5) | 20.9 (18.0–22.2) | 0.89 | 3.8 → 3.0 | 0.210 → 0.210 | 15.5 |
| two256 | 212 (196–221) | 167 (150–181) | **0.79** | 96 → 51 | 8.89 → 5.99 | 104.5 |
| near256 | 634 (604–660) | 575 (519–669) | 0.91 | 109 → 83 | 9.24 → 9.24 | 188 |
| two512 | 1298 (1251–1314) | 985 (921–1082) | **0.76** | 623 → 331 | 61.9 → 40.1 | 166 |

| Ryzen 3 4100 | Slab, before | after | ratio | Sweeps, ms | Operator calls |
|---|---|---|---|---|---|
| one256 | 83.4 (81.2–85.1) | 81.4 (81.3–81.8) | 0.98 | 11.0 → 10.6 | 16 |
| two256 | 1053 (1036–1061) | 938 (936–943) | **0.89** | 376 → 260 | 104.5 |
| radial1024 | 3.04 (2.86–3.25) | 3.03 (2.96–3.06) | 1.00 | 0.30 → 0.29 | 20 |

The one-beam and near-resonance slabs gain from the task size alone: their classes close in fewer steps than a block needs, and the ranges overlap. The Ryzen timings are of the
patch before its rounding bound was tightened.

Each change alone (M3 Max, other runs of the same day, so compare inside a column):

| Warm slab, ms | two256 | two512 | one256 | near256 |
|---|---|---|---|---|
| tasks of 2048 → 16384, one step at a time | 214 → 179 | 1199 → 1105 | 21.5 → 18.8 | 601 → 586 |
| tasks of 16384, one step → two | 189 → 165 | 864 → 749 | 17.5 → 17.5 | 578 → 596 |

Task sizes, one step at a time (warm slab; its sweeps in brackets), ms:

| Doubles per task | 2048 | 8192 | 16384 | 32768 | 65536 |
|---|---|---|---|---|---|
| two256 | 185 (83) | 176 (71) | 172 (70) | 174 (72) | 170 (67) |
| two512 | 985 (450) | 896 (388) | 881 (381) | 888 (387) | 904 (407) |

Blocks from the third, fifth or ninth vector time alike (two256 161, 165 and 164 ms).

## The defaults, timed again

`2026-12-23-defaults.py` with `"native"`, two rounds of each build, interleaved (0d31c37, then with both changes). A march slab is the median of slabs 5 to 10 of a march of 10, a first slab starts from zero on a new medium; each is the best of three marches.

| Slab | Machine | March slab, before | after | First slab, before | after |
|---|---|---|---|---|---|
| one beam, 128² | M3 Max | 9.2–9.9 ms | 9.9–12.1 ms | 36.0–48.2 ms | 39.9–45.5 ms |
| one beam, 256² | M3 Max | 17.4–18.6 ms | 18.2–18.9 ms | 147–155 ms | 153–156 ms |
| one beam, 512² | M3 Max | 48.1–48.2 ms | 44.4–47.6 ms | 329–337 ms | 299–318 ms |
| two beams, 128² | M3 Max | 26.3–36.6 ms | 23.0–31.4 ms | 56.7–79.4 ms | 47.1–61.2 ms |
| two beams, 256² | M3 Max | 131–143 ms | 110–123 ms | 214–229 ms | 170–191 ms |
| two beams, 512² | M3 Max | 632–703 ms | 518–548 ms | 873–926 ms | 671–705 ms |
| one beam, 128² | Ryzen 3 4100 | 37.1–43.1 ms | 37.2–37.8 ms | 144–166 ms | 140–165 ms |
| one beam, 256² | Ryzen 3 4100 | 54.3–54.7 ms | 54.6–54.8 ms | 520–600 ms | 510–515 ms |
| one beam, 512² | Ryzen 3 4100 | 195–210 ms | 194–197 ms | 1.18–1.27 s | 1.16–1.18 s |
| two beams, 128² | Ryzen 3 4100 | 90.1–111 ms | 87.7–89.9 ms | 212–237 ms | 184 ms |
| two beams, 256² | Ryzen 3 4100 | 613–673 ms | 567–578 ms | 934–1003 ms | 829–836 ms |
| two beams, 512² | Ryzen 3 4100 | 2.91–2.97 s | 2.73–2.89 s | 3.74–3.81 s | 3.43–3.54 s |

The march slab of one beam gains at 512² on the M3 Max only: its other ranges overlap or lie within 5 %.

## Trapped light

One beam, 256², 120 slabs over six marches (M3 Max). The closure solves per slab go from 2 to 13 and rounding moves them, so short runs do not rank the variants:

| Steps, task size | Mean slab ± standard error | Closure solves | Operator calls |
|---|---|---|---|
| one at a time, 2048 (before) | 322 ± 12 ms | 3.58 | 152.2 |
| one at a time, 16384 | 331 ± 11 ms | 3.65 | 153.2 |
| two, 16384 (after) | 303 ± 10 ms | 3.55 | 151.4 |

At equal closure solves (three or four, 107 of 120 slabs) two steps take 0.93 to 0.94 of one step's time with the same tasks. The means are within their errors.

## Rounding

The residual a cycle reports is formed from its basis, so it carries a bound on the float32 rounding of the basis vectors. A block's second column is not A M of a stored vector: its defect mixes the
roundings of several vectors and their images under the operator. `Relation` (`native/cpu/hessenberg.h`) keeps each column's coefficients on both, and `defect_bound` combines them with the solution before taking
norms. A bound summed column by column instead had grown to 37 times the one-step bound at restart 200.

`tests/native/block_check.cpp` checks this on random operators: each column's defect equals the combination kept to 5.8e-8 of a float32 rounding (a missing term gives 0.3 or more), and the defect of the solution
is at most 0.57 of the bound; the bound itself is checked against a value worked out by hand.

The Krylov memory grows from two float64 vectors per lane to three, 140 to 148 bytes per entry.

## Not measured

Grids other than these, and two beams with a wall or trapped light.
