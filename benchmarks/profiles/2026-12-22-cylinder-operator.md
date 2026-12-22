# Photon collision probabilities in a native kernel (2026-12-22)

`trapping.cylinder_operator` gives the probability that a photon born in one annulus of the cell is
absorbed in another. The trapped closure calls it twice per evaluation (F = 1 and F = 2). Its double
loop over lines ran in NumPy; it now runs in `ak_cylinder_flux` (`native/cpu/cylinder.cpp`) when the
library is available. The NumPy loop stays as `trapping._cylinder_flux`, the fallback and the tests'
reference.

One exported symbol is new, so the ABI version goes from 33 to 34: the CPU, Metal and CUDA libraries
must all be rebuilt. The public API is unchanged.

## Configuration

- Before: 9791863 (timed from 6405153, which adds only a test). After: 9791863 plus this change.
- 87Rb, 150 °C, −2.5 GHz, 5 W, waist 2.23 mm, default transport and tolerance (1e-5), plane
  grid of ±12.7 mm, `chi_map(method="native")`, table of `build_trapped_table(423.15, -2.5e9)`.
- Operator: F = 2 photon component, nodes of `_photon_radii(n, CELL_RADIUS)`, scale
  1 − 0.9 exp(−2 r²/w²), chord table given; median of 40 calls (6 at 256 annuli).
- Marched slabs: each at 0.99 times the intensity of the one before; median of slabs 2 to 8.
- Apple M3 Max, float64, before and after interleaved twice in one job of the timing queue, load
  average 4 to 9. Both rounds are given.

## Result

| M3 Max | Before | After | Gain |
|---|---|---|---|
| operator, 32 annuli | 9.29, 9.38 ms | 0.21, 0.21 ms | 44x, 45x |
| operator, 64 annuli | 39.0, 39.0 ms | 0.56, 0.46 ms | 69x, 85x |
| operator, 256 annuli | 1630, 1637 ms | 19.7, 19.7 ms | 83x |
| first slab, 128², 32 annuli (13 evaluations) | 3.64, 3.67 s | 2.06, 2.09 s | 1.8x |
| first slab, 256², 64 annuli (7 evaluations) | 16.24, 16.31 s | 5.09, 5.08 s | 3.2x |
| marched slab, 128², 32 annuli (2 to 4) | 157, 156 ms | 108, 110 ms | 1.4x |
| marched slab, 256², 64 annuli (2) | 344, 342 ms | 183, 181 ms | 1.9x |

The evaluations are those of the plane closure. They are the same before and after, except that a
marched slab at 128² can take one more or one less.

## Method

On a line, the segments of an annulus at +y and −y mirror each other. With d_k the weighted half
chords and G[i][j] = S(d_i + d_j) − S(|d_i − d_j|), the flux from annulus a to b is a second
difference of G, and the escape a first difference of its last row. G is symmetric, so half the
evaluations of S are needed.

The difference is taken line by line and the fluxes are summed after. Summing G over the lines
first is cheaper, but the flux is divided by the emitter's scale b: the rounding of the sum, no
longer shared by its neighbours, then grows as 1/b (table below). Each difference is taken across
the more transparent annulus first, so that its row still sums to 1.

The lines are split by annulus into 32 fixed blocks of about equal cost. Each block is one pool task
with its own buffer, on one thread per physical core, and the buffers are added in block order. The
result therefore does not depend on the number of threads: builds with 1, 4 and all threads agree
bit for bit in the 38 cases of the accuracy check below.

The kernel is scalar: at 64 annuli it is below 1 ms, and the four calls of a marched 256² slab take
about 1 % of it, so SIMD would not show.

## Accuracy

Largest deviation from the NumPy loop over both F components, the radial and the photon nodes:

| Annuli | Scale 1 | Bleached | Random scale in 0.05–1 | Areas, relative |
|---|---|---|---|---|
| 32 | 6.7e-16 | 6.5e-15 | 2.2e-15 | 1.8e-15 |
| 64 | 1.0e-15 | 1.1e-14 | 2.0e-15 | 2.9e-15 |
| 256 | 6.0e-15 | 4.9e-14 | 2.0e-14 | 2.0e-14 |

These are absolute, for probabilities that sum to 1 per row. Relative to a probability above 1e-6
the largest is 9.4e-9 (256 annuli). The bleached scale goes down to 0.1.

Where b is small, both are compared with a 40-digit evaluation (mpmath) of the same quadrature on
the same spline. Largest error of P, 64 annuli on a unit cylinder, scale 1 for r < 0.6 R and b
outside, k R = 1e-3 (Gaussian line), where the rounding is worst:

| b outside | NumPy | Kernel | G summed over the lines first |
|---|---|---|---|
| 1 | 3.1e-15 | 2.7e-15 | 7.6e-14 |
| 1e-2 | 9.9e-14 | 8.8e-14 | 4.7e-12 |
| 1e-4 | 7.8e-12 | 9.9e-12 | 5.1e-10 |
| 1e-6 | 8.6e-10 | 1.4e-9 | 4.5e-8 |
| 1e-9 | 1.0e-6 | 1.1e-6 | 3.7e-5 |
| 1e-12 | 8.7e-4 | 7.9e-4 | 2.0e-2 |

Over 38 cases (k R = 1e-3, 10 and 1000; transparent annuli outside, inside or every other one) the
kernel's rms error is 0.24 to 1.05 times NumPy's and its largest error 0.1 to 1.6 times. So the
kernel is at NumPy's level, not below it in every case. The error of either grows as 1/b: S and the
chord positions round at about 1e-16 and the flux is divided by b. From b = 1e-6 down (k R = 1e-3)
both can give a negative probability of that size. NumPy is the worse one on the row sums, off by
up to 7.0e-4 at b = 1e-12 against 6.7e-16 for the kernel.

Smallest b that the plane closure passes to the operator, 5 W, 150 °C:

| Detuning | Smallest b, F = 1 | Smallest b, F = 2 | State |
|---|---|---|---|
| −2.5 GHz, 256², 64 annuli | 0.51 | 0.074 | closed, at 0.74 and 0.079 |
| −0.25 GHz, 128², 32 annuli | not recorded | 4.9e-3 | not closed |

At −0.25 GHz and 5 W the closure raises "no step lowers the residual", with the NumPy operator as
with the kernel, so 4.9e-3 is the smallest over the iterates tried. Raising the power in steps from
1 mW, it closes up to 0.15 W, at b = 0.014 (F = 2). At b = 1e-2 the error of either version is
about 1e-13.

| Exact property, worst case up to 256 annuli, b ≥ 0.05 | NumPy | Kernel |
|---|---|---|
| row sum − 1 | 2.7e-15 | 5.6e-16 |
| area b P asymmetry, relative to the largest | 2.2e-16 | 1.5e-17 |

Largest change of χ in units of its contrast (peak to peak of Re χ over the window):

| Slab | Before against after | Before against before |
|---|---|---|
| first, 128² | 1.6e-8 | 2.9e-10 |
| ninth, 128² | 6.0e-7 | 2.3e-7 |
| first, 256² | 1.8e-7 | 1.1e-10 |
| ninth, 256² | 2.7e-7 | 9.8e-11 |

These are the largest of the timing jobs run with the per-line differences. The closure stops on a
tolerance (1e-5), so rounding changes its last iterate.

## What remains

cProfile of the first version of the kernel, which summed G first and took 0.40 to 0.48 ms at 64
annuli, cumulative seconds (the profiler slows the Python parts most):

| Stage | First slab, 256² (144 evaluations) | Six marched slabs, 256² (12) |
|---|---|---|
| all | 5.51 | 1.24 |
| `pumping.trapped_slice`, JAX op by op | 2.26 (41 %) | 0.19 (15 %) |
| library slab solves | 0.98 (18 %) | 0.68 (55 %) |
| table copies, `native.slab_set_table` | 0.83 (15 %) | 0.07 (6 %) |
| `_contracted_rows`, JAX op by op | 0.47 (8 %) | 0.04 (3 %) |
| `_node_values` | 0.42 (8 %) | 0.21 (17 %) |

The radial Jacobian, 128 evaluations, is 4.30 s of the first slab.

## Option not taken

One jitted pass for `trapped_slice`, timed as a prototype on top of the same first version, two
interleaved rounds: first slab at 256² 5.11, 5.15 s to 4.40, 4.33 s (1.18x), marched 188, 190 ms to
171, 174 ms (1.09x). Jitting `_contracted_rows` as well gains nothing more (4.43 s, 175 to 178 ms).
Both are under the 1.3x that would justify the change.
