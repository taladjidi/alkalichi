# Superoperators: own coupling coefficients, build on the kept sector (2026-12-22)

`liouvillian.build_superoperators` runs once per process and set of lines. A profile of the first
χ table gave it two costs: sympy's Clebsch-Gordan coefficients (and its import), and dense products
of n² × n² matrices on all real coordinates, of which the polarisation sector then keeps a
fraction. Two changes:

1. `alkalichi/angular.py` computes the coefficients from Racah's integer sums; sympy is now needed by the tests and
   the derivation pages only.
2. The maps between vec(ρ) and the real coordinates are sparse and restricted to the kept sector
   first, so no operator is formed on the full space; the jumps of a line go through one product.

## Configuration

- Before: 0e5b0aa. After: this change on ad38258 (they differ in `ballistic.py` only).
- Apple M3 Max, through the timing queue, load average 10 to 12 (other sessions' editors and agents).
- Two alternated runs per tree; a run is the best of 4 calls in one process.

## Result

| `build_superoperators` | Before | After |
|---|---|---|
| Rb87 D2 | 178, 178 ms | 34, 34 ms |
| Rb87 D1 + D2, crossed polarisations | 1063, 1127 ms | 208, 194 ms |
| Rb85 D2 | 473, 544 ms | 48, 45 ms |
| Rb87 D1 + D2, hyperfine resolution | 3.1, 3.2 ms | 2.4, 2.8 ms |
| Rb87 D1 + D2 with fine-structure transfer | 1114, 1071 ms | 123, 172 ms |

One-time costs in a fresh process, median of 5, two runs each:

| Step | Before | After |
|---|---|---|
| `import` of the table modules | 0.72, 0.66 s | 0.54, 0.63 s |
| Basis | 24, 23 ms | 5, 5 ms |
| Superoperators (Rb87 D2) | 287, 259 ms | 73, 67 ms |
| Rest of the first χ table | 345, 318 ms | 275, 202 ms |

Of the 190 ms left with two lines, the collision-transfer tensors take about half.

## Accuracy

Every array differs from the one built before by at most 2.2e-16 of its largest entry with the new
build, on the five cases above. Entries of a term below 1e-14 of its scale are rounding residues
and are set to 0; the smallest true entry is above 2e-8.
