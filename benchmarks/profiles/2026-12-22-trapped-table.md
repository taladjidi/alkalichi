# build_trapped_table: one split for every rate pair (2026-12-22)

A `TrappedTable` holds the pumping table at 21 × 21 trapping-rate pairs. The builder made one table
per pair, then solved the dense fast block a second time in JAX for the photon rows. The trapping
terms are linear in the two rates, so one split now serves every pair, and the photon rows come out
of the native kernel with the generator (`elimination.Counters`).

## Configuration

- Before: 466f910 (the Python package is the same at 93386d3). After: 93386d3 plus this change.
- 87Rb D2, 150 °C, `count=21` (441 pairs), 50 coarse intensities, 5 populations, float64, JAX 0.12.2;
  19 velocity classes at −2.5 GHz, 127 at −0.25 GHz.
- Apple M3 Max through the timing queue; load average at the end of each run 5 to 8.

```sh
uv run python benchmarks/bench_trapped_table.py
uv run python benchmarks/bench_trapped_table.py --detuning=-0.25e9
```

## Result

| Detuning | Call | Before | After |
|---|---|---|---|
| −2.5 GHz | first | 19.3 s | 1.61 s |
| −2.5 GHz | repeat (best) | 18.7 s | 0.88 s |
| −2.5 GHz | peak memory of the process | 1164 MiB | 987 MiB |
| −0.25 GHz | first | 70.2 s | 6.89 s |
| −0.25 GHz | repeat (best) | 69.6 s | 5.82 s |
| −0.25 GHz | peak memory of the process | 5786 MiB | 3582 MiB |

Stages of a repeat call at −2.5 GHz, in separate runs with timers: before, 14.8 of 17.0 s waits for
the JAX solve of the photon rows and 2.0 s goes to the 442 pumping tables (1.0 s of it in
`fast_split`); after, 0.76 of 0.90 s is `native_nodes`.

## Options not taken

Times for the 441 pairs at −2.5 GHz:

- photon rows as more calls of the native kernel, which returns four real rows per call: three calls
  of 0.40 s, 1.20 s, against 0.75 s for one call with the counters;
- the JAX path of the same elimination (`node_map`): 1.88 s;
- a transposed solve of the photon rows alone in JAX: its LU by itself takes 4.0 s (`vmap` over
  intensities and classes) to 6.9 s (`lax.map` over intensities).

## Accuracy

Every array of the table against the old builder, `count=21`, max |after − before| over max |before|:

| Field | −2.5 GHz | −0.25 GHz |
|---|---|---|
| generator correction | 6.1e-16 | 1.6e-15 |
| readout correction | 1.9e-15 | 7.7e-16 |
| decay | 1.9e-15 | 4.6e-15 |
| laser | 7.6e-15 | 2.4e-15 |
| uptake | 1.9e-15 | 4.0e-15 |
| trace correction, absolute | 9.3e-15 | 1.3e-14 |

The trace is 1 when `local_rate` is 0, so its correction is round-off in both builders and only the
absolute difference means something. The nodes, the R = 0 table and the rates are identical.
`tests/test_elimination.py::test_counters_and_extra_terms_are_the_dense_rows` checks the rows
against the dense elimination.
