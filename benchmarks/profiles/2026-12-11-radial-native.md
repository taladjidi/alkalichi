# The radial two-beam march, `native` against `jax` (2026-12-11)

`chi_maps` on a radial grid solves in the compiled extension since 8751c54: the nodes laid
out on rows of `RADIAL_ROW`, the convolution a dense matrix over the cell's nodes. These are
the timings behind `RADIAL_ROW`, `RADIAL_NATIVE_MAX_NODES` (`alkalichi/nonlocal_chi.py`) and
the "twice as fast" of `docs/how-to/nonlocal-slab.md`.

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
- Raw output: [2026-12-11-radial-native.log](2026-12-11-radial-native.log).

## Result

| Nodes | Warm slab, `native` | Warm slab, `jax` | March, `native` | March, `jax` | Peak RSS, `native` | Peak RSS, `jax` |
|---|---|---|---|---|---|---|
| 2048 | 200–205 ms | 546 ms | 6.02–6.16 s | 14.27 s | not measured | not measured |
| 4096 | 1.18 s | 1.90 s | 28.5 s | 45.5 s | 6.6 GB | 6.1 GB |
| 8192 (10 slabs) | 3.56 s | 3.51 s | 63.6 s | 64.5 s | 13.0 GB | 11.0 GB |

`native` is 2.7 times faster at 2048 nodes, 1.6 times at 4096 and level with `jax` at 8192:
`method=None` picks it up to `RADIAL_NATIVE_MAX_NODES` = 4096 nodes.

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
