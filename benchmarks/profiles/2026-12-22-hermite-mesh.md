# Gauss–Hermite velocity mesh off resonance (2026-12-22)

A one-beam table off resonance now takes the smallest Gauss–Hermite rule (2 to 16 nodes) that meets the tolerance, instead
of the uniform mesh of 17 or more ([how it is chosen](../../docs/explanation/doppler.md)). A slab solves one system per
velocity class, so its time falls with the class count. The graded mesh near resonance and the two-beam mesh are unchanged.

## Configuration

- 87Rb D2, 150 °C, waist 2.23 mm, 5 W, detuning from F2_F3p, default tolerances (table 6.8e-11 on χ, slab 1e-5).
- "Uniform": the count the default took before, passed as `n_velocity`. "Default": `n_velocity=None`. Same library for both,
  main at ad38258.
- March of 10 slabs over a 12.8 mm window, 1 % less intensity per slab. "Structure": 3 % random modulation of 100 µm size,
  partly redrawn from slab to slab. Cold: the first slab. Marched: the median of slabs 4 to 10. Best of three marches.
- Apple M3 Max, 16 threads, alone in the job queue.

## Velocity classes

| Detuning (GHz) | −8 | −5 | −3 | −2.5 | −2 | −1.75 | −1 | 0 | +3 | +6.8 | +10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Uniform | 17 | 17 | 19 | 19 | 23 | 361 | 1315 | 1701 | 19 | 1603 | 17 |
| Default | 3 | 4 | 5 | 6 | 10 | 54 (graded) | 99 (graded) | 127 (graded) | 5 | 465 (graded) | 5 |

## Time of a slab, uniform → default (ms)

| Detuning | Window | Beam | native, cold | native, marched | metal, cold | metal, marched |
|---|---|---|---|---|---|---|
| −2.5 GHz | 128² | smooth | 148 → 85 | 42 → 20 | 46 → 24 | 7.1 → 3.4 |
| | 128² | structure | 193 → 86 | 113 → 41 | 59 → 29 | 17 → 7.5 |
| | 256² | smooth | 651 → 263 | 174 → 63 | 141 → 71 | 21 → 8.2 |
| | 256² | structure | 718 → 305 | 390 → 155 | 183 → 82 | 57 → 21 |
| | 512² | smooth | 2945 → 1179 | 779 → 270 | 677 → 277 | 109 → 36 |
| | 512² | structure | 3022 → 1206 | 1701 → 637 | 862 → 364 | 316 → 99 |
| −5 GHz | 128² | smooth | 153 → 50 | 48 → 12 | 38 → 22 | 6.8 → 2.9 |
| | 128² | structure | 153 → 48 | 82 → 29 | 42 → 21 | 14 → 4.3 |
| | 256² | smooth | 466 → 152 | 155 → 40 | 114 → 58 | 19 → 6.4 |
| | 256² | structure | 498 → 172 | 274 → 87 | 128 → 63 | 44 → 13 |
| | 512² | smooth | 2010 → 637 | 661 → 167 | 469 → 194 | 98 → 25 |
| | 512² | structure | 2142 → 717 | 1188 → 371 | 542 → 227 | 232 → 57 |

A repeated trapped table at −2.5 GHz takes 302 ms instead of 899. A χ(I) table takes 2.4 ms instead of 0.6 (−5 GHz: 2.1
instead of 0.7), because the chosen rule is checked on χ(I) against the next mesh.

## Accuracy

- χ(I) against a converged uniform mesh, 1 to 1e6 W/m², over 245 settings (100–200 °C, −10 to +12 GHz): at worst 0.51 of the
  table tolerance.
- χ of the last slab, uniform against default, over the largest contrast: at most 1.5e-5 with "native" and 2.4e-6 with
  "metal", the scale of the slab tolerance.
- At +3.75 GHz with a table up to 1e8 W/m², the uniform mesh itself misses the tolerance by a factor 1.33 at 3.2e6 W/m²:
  that was so before this change.
