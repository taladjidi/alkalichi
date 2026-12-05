# Pass 3 of the slab operator reuses pass 1's M y (2026-12-05)

Lever 2 of [2026-12-05-chi-maps.md](2026-12-05-chi-maps.md) ("Levers"), first half: pass 1
of `OperatorRows` stores x = M y in `out`, pass 3 subtracts the convolution from it in place
instead of recomputing M y from y (native/cpu/slab_operator.cpp). No extra memory.

## Configuration

As 2026-12-05-chi-maps.md ("Configuration"): two-beam table at 150 °C, fluid -2.5 GHz /
5 W / 2.23 mm, defect +2 GHz / 90 mW / 80 µm, 12.8 mm wall-less window, V = 19, g = 10,
tolerance 1e-5, Krylov dimension 30; Mac M3 Max, 16 library threads, every run through `ts`
with the queue otherwise empty. Base df08772, then the change on top; one build each.

    python benchmarks/profiles/2026-12-05-chi-maps.py march --window {256,512} --slabs 4

3 runs per build and grid; cold = solves cold_1, cold_2 (n = 6), warm = march_2..4 (n = 9).

## Results (s, median [min-max])

| | base | reuse | change |
|---|---|---|---|
| 256² cold solve | 1.470 [1.446-1.496] | 1.330 [1.312-1.355] | -9.5 % |
| 256² warm slab | 0.211 [0.172-0.227] | 0.188 [0.154-0.196] | -11.1 % |
| 512² cold solve | 6.492 [6.422-6.507] | 5.859 [5.829-5.912] | -9.8 % |
| 512² warm slab | 0.998 [0.855-1.271] | 0.902 [0.768-1.112] | -9.6 % |

Operator calls identical (538 / 615 cold). Stages, 512² cold (ms): update 1315 → 303
(-77 %), rows 1396 → 1809 (+30 %: pass 1 now also writes the g components of x at a
stride of P doubles). The profile's estimate (-12-14 %) assumed pass 1 got no dearer.

Accuracy: chi of 4 calls at 256² (cold + 3 warm) differs from the base by 1.5e-15 of max|chi|;
two runs of the same build differ by 1.2e-15 (FFTW_MEASURE plans vary per process, so no
run is bit-reproducible). tests/test_slab_native.py and tests/test_two_beam_table.py: 61 passed.

## What padding the component stride would add (measured with the reuse)

Off a power of two the components stop sharing cache sets. Wall ns per pixel and operator
call, cold solves, median of 4 (2 runs x cold_1, cold_2):

| grid | rows | update | columns | solve per pixel-call |
|---|---|---|---|---|
| 250² | 9.60 | 2.44 | 3.17 | 36.4 ns (1.24 s, 545 calls) |
| 256² | 10.92 | 2.17 | 2.89 | 37.7 ns (1.33 s, 538 calls) |
| 500² | 8.71 | 1.85 | 2.89 | 33.6 ns (5.13 s, 611 calls) |
| 512² | 11.26 | 1.88 | 2.82 | 36.4 ns (5.87 s, 615 calls) |

So a padded stride is worth about 3.5 % at 256² and 7.7 % at 512² of a solve.

## Padded component stride (second half of lever 2)

The solve's own vectors (Krylov basis, y) put their g components at a padded stride: P rounded
up to 128 B lines, plus one line if the count is even (65552 at 256², 262160 at 512²). The ABI
layout [V][g][P] is unchanged; warm_start, the residual pass and apply_preconditioner convert as
they run. Same configuration and runs as above, against the reuse build (b1bfd48):

| | reuse | padded | change |
|---|---|---|---|
| 256² cold solve | 1.330 [1.312-1.355] | 1.257 [1.242-1.279] | -5.5 % |
| 256² warm slab | 0.188 [0.154-0.196] | 0.174 [0.143-0.182] | -7.1 % |
| 512² cold solve | 5.859 [5.829-5.912] | 5.385 [5.350-5.425] | -8.1 % |
| 512² warm slab | 0.902 [0.768-1.112] | 0.807 [0.693-0.980] | -10.5 % |

Pass-1 rows stage -17 % (256²) and -25 % (512²) cold; sweeps -0.4 to -0.9 % cold. Operator
calls identical; chi within 2.9e-15 of max|chi| of b1bfd48 (base run to run: 1.5e-15).
Both halves together against df08772: 256² cold 1.470 → 1.257 s (-14.5 %), warm 0.211 → 0.174 s
(-17.5 %); 512² cold 6.492 → 5.385 s (-17.1 %), warm 0.998 → 0.807 s (-19.1 %).
