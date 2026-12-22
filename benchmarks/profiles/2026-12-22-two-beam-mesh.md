# Two-beam table: Gauss–Hermite velocity mesh off resonance (2026-12-22)

`build_two_beam_table` used the uniform velocity mesh of both lines, 17 to 19 classes off resonance.
Its default is now the smallest Gauss–Hermite rule whose χ(I_f, I_d) of both lines stays within the
tier-1 Doppler tolerance of a mesh four times finer than the uniform one, on a coarse table and at
three transit rates; the uniform mesh stays the default where no rule passes
(`pumping._two_beam_mesh`). A slab solve costs one GMRES per class.

## Configuration

- Before: the uniform default. After: this change. Same tree otherwise (class starts and pruned
  convolution in place).
- 87Rb, 150 °C, fluid on D2, defect on D1; detunings from F2_F3p and D1_F2_F2p, in GHz.
- Slabs: 128² window, box from `default_transport`, solver tolerance 1e-5, one cold slab then one
  started from it. Apple M3 Max through the timing queue; native float64, Metal float32.

## Classes

| Detunings | Defect up to | Uniform | Default |
|---|---|---|---|
| −3.64 / +2.50 | 3e7 W/m² | 19 | 5 |
| −3.64 / +2.50 | 1e8 and 3e8 W/m² | 19 | 19 |
| −8 / +2 | 1e8 W/m² | 17 | 6 |
| −5 / +4 | 1e8 W/m² | 17 | 6 |
| −2.5 / +2 and −2.5 / −3 | 3e7 W/m² | 19 | 19 |

The check costs 0.05 to 0.3 s when a table is built (one table of 65 to 73 classes and 1 to 5 small
ones, one node per decade).

## Slab

Defect up to 3e7 W/m², uniform → default:

| Detunings | Pitch | Native cold | Native warm | Metal cold | Metal warm |
|---|---|---|---|---|---|
| −3.64 / +2.50 | 10 µm | 1023 → 272 ms | 213 → 34 ms | 376 → 129 ms | 42 → 17 ms |
| −3.64 / +2.50 | 100 µm | 478 → 136 ms | 139 → 45 ms | 157 → 52 ms | 51 → 19 ms |
| −8 / +2 | 10 µm | 1291 → 558 ms | 211 → 118 ms | 450 → 216 ms | 100 → 40 ms |
| −8 / +2 | 100 µm | 198 → 63 ms | 101 → 36 ms | 67 → 24 ms | 37 → 14 ms |

## Accuracy

- 42 settings (80, 150 and 180 °C; seven detuning pairs; defect up to 3e7 and 1e8 W/m²), on a table of
  four nodes per decade against a mesh eight times finer than the uniform one: wherever a rule is
  chosen its worst error is 0.29 of the tolerance. Checks at 1, 2 and 4 nodes per decade choose the
  same mesh. A review probe of 8 random settings found one 9-class rule at 1.56 tolerances between the check's
  nodes (−2.60 / −3.39 GHz, defect 1.1e6 W/m²), where the uniform mesh has 0.53.
- Slabs against 73 classes at solver tolerance 1e-5: both meshes give the same error, which is the
  solver's: 5e-7 to 3e-5 of the contrast, except at −3.64 / +2.50 GHz and 10 µm pitch, where it is 2e-4 (D2)
  and 2e-3 to 5e-3 (D1).
- Where a strong defect shifts a line into the thermal distribution, the uniform mesh is itself wrong:
  its worst error over the table is 1.7e-6 in χ at −3.64 / +2.50 GHz with the defect up to 1e8 W/m²
  (150 °C), and 1e-3 at +3 / +2 GHz. This was so before the change, and is not cured by it. Give
  `n_velocity` there.

## Options not taken

- A rule allowed as large an error as the uniform mesh's at the same node: at −3.64 / +2.50 GHz and
  1e8 W/m² it took 7 classes and, between the nodes of the check, erred up to 3.8 times what it was
  allowed.
- The one-beam graded mesh near resonance (fluid −2.5 GHz, defect −2 to +1 GHz, defect up to 3e7 W/m²): refined up to
  half the uniform mesh's classes, it still errs by 4 to 400 tolerances, because it is graded on χ(0) and the strong
  defect moves the resonances.
