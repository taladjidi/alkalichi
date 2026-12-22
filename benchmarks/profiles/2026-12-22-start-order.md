# March start: quadratic with one beam, linear with two (2026-12-22)

`chi_map` starts each marched slab from an extrapolation of the solutions before it. Since 2026-12-12 it was linear
everywhere, because the quadratic start lost on two-beam marches. With one beam the quadratic start needs fewer operator calls on
every march below, so the order now follows the medium: `EXTRAPOLATION_HISTORY = 2` with one beam, `TWO_BEAM_HISTORY = 1` with two.
The scaling by the intensity sums (`_start_coefficients`) is unchanged and on in every row.

## Configuration

- One beam: 87Rb D2, 150 °C, −2.5 GHz from F2_F3p, 5 W unless stated, waist 2.23 mm, 256² over 12.8 mm, tolerance 1e-5,
  6 velocity classes (the Gauss-Hermite mesh). The intensities come from a split-step march over 20 cm with the local χ(I), with 3 % or 20 % of 100 µm structure on the input.
- Two beams: intensities recorded from NLSE's `vortex_shedding` march (400 slabs), averaged to half the pixels per side; 145.8 °C,
  −3.64/+2.50 GHz, 9 velocity classes, tolerance 1e-5.
- Apple M3 Max. Within a slab each velocity class also starts from the classes before it with "native"; "metal" does not have that yet.
- Total operator calls of the whole march. Times are not given: the machine was shared, and the time follows the calls.

## Result

| March | Method | Linear | Quadratic | Change |
|---|---|---|---|---|
| one beam, 200 slabs of 1 mm, 3 % | native | 3771 | 3365 | −11 % |
| one beam, 100 slabs of 2 mm, 20 % | native | 2691 | 2427 | −10 % |
| one beam, 100 slabs of 2 mm, 3 %, 0.2 W | native | 1396 | 1317 | −6 % |
| one beam, 50 slabs of 4 mm, 3 % | metal | 1619 | 1451 | −10 % |
| one beam, 50 slabs of 4 mm, 20 % | metal | 1865 | 1752 | −6 % |
| one beam, 25 slabs of 8 mm, 3 % | metal | 1147 | 1121 | −2 % |
| two beams, slabs 0 to 39 | native | 2670 | 3316 | +24 % |
| two beams, slabs 0 to 59 | metal | 4342 | 5741 | +32 % |
| two beams, slabs 150 to 179 | native | 2945 | 2766 | −6 % |

Radial grids and a trapped medium, same beam and tolerance. The radial rows have 19 uniform velocity classes (measured before the
Gauss-Hermite mesh), the trapped one 6. The trapped march closes each slab in several solves; its count includes them all.

| March | Method | Linear | Quadratic | Change |
|---|---|---|---|---|
| radial, 512 nodes, 1 mm slabs | native | 13589 | 11098 | −18 % |
| radial, 512 nodes, 1 mm slabs | metal | 18028 | 15576 | −14 % |
| radial, 512 nodes, 4 mm slabs | native | 5547 | 4780 | −14 % |
| radial, 512 nodes, 4 mm slabs | metal | 6780 | 5970 | −12 % |
| radial, 512 nodes, 2 mm slabs, 0.5 W | native | 5587 | 4592 | −18 % |
| radial, 512 nodes, 2 mm slabs, 0.5 W | metal | 7792 | 7026 | −10 % |
| trapped, 256², 4 mm slabs | native | 21409 | 21251 | −1 % |
| trapped, 256², 4 mm slabs | metal | 25589 | 25532 | 0 % |
| trapped, 256², 8 mm slabs | native | 18029 | 18039 | 0 % |
| trapped, 256², 8 mm slabs | metal | 18889 | 18892 | 0 % |

At 2048 nodes the radial counts are the same within 2 %. The last slab's χ differs between the two starts by at most 3.0e-5 of the contrast.

Picking the order slab by slab, from each order's miss on the intensity itself, gains nothing over this fixed rule on the same marches.

## Memory

A one-beam `SlabState` holds one more deviation: 3 instead of 2, and 4 arrays instead of 3 at the peak of a call. At 256² (202,700 pixels in the cell,
5 ground populations, float64) a deviation is 49 MB with 6 classes and 154 MB with 19. Two-beam states are unchanged.
