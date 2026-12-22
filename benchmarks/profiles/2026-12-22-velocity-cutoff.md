# Velocity cutoff 5 instead of 6 (2026-12-22)

`doppler.VELOCITY_CUTOFF` bounds the uniform and graded velocity meshes at |v|/u. It went from 6 to 5. The Gauss-Hermite meshes, the default off resonance, do not use it.

## Why

At −2.5/−2.0 GHz (two beams) one velocity class of the 829 never converged in the slab solve. It sits at
v/u = −5.855 and has a Doppler weight of 1.1e-17, so it adds nothing to χ. The GMRES still spent up to 40
restarts on it: 1240 operator calls and a final residual of 1.8e-5, where the other classes take 20 to 33 calls.
The `"native"` solve accepted it (it takes a residual up to 10 times the tolerance), the `"metal"` solve raised. The mesh of
249 classes had a second such class, at v/u = −5.807.

At the cutoff 5 both are gone, and the lightest class weighs 7e-12 of the heaviest (e^-25, halved at the ends).

## Accuracy

The atoms beyond the cutoff are erfc(5) = 1.5e-12 of the vapour. Rb87 D2, −10 to +12 GHz from `F2_F3p`:

| Cutoff | Bound on the dropped tails, share of `doppler_tolerance`, at 100 / 150 / 200 °C |
|---|---|
| 5 | 3e-3 / 2e-2 / 3e-2 |
| 4.75 | 0.036 / 0.24 / 0.36 |
| 4.5 | above 1 |

The default mesh is chosen on the exact χ(0), tails included, so its error stays within the tolerance: the worst
of the scan is 1.00 of it at both cutoffs. χ(I) against a uniform mesh of twice the nodes, 30 cases (100, 150, 200 °C; ten
detunings from −4.1 to +8.2 GHz; 32 nodes per decade): at most 0.89 of the tolerance at 6 and 0.66 at 5. A one-beam slab at −1 GHz
(128² × 100 µm, tolerance 1e-7) moves by 8.3e-9 of the contrast of χ.

Two beams, first slab, change of χ over max |χ| (tolerance 1e-5): 5.5e-9 (D2) and 1.6e-8 (D1) at −2.5/−2.0 GHz, 2.9e-6 and
1.9e-5 at −1.0/−0.5 GHz. The second pair shows the error of the uniform mesh itself, not of the cutoff: near resonance χ at
3e4 W/m² of fluid and 3e3 W/m² of defect differs by 570 to 580 tolerances from a mesh of 1945 classes, at both cutoffs (4e-8 in χ).

With an explicit `n_velocity`, `doppler_mesh` sums to 1 − 4e-12 at 19 to 21 nodes, no longer to 1 at rounding.

## Classes and time

M3 Max, 150 °C, 128² × 100 µm, 5 W of waist 2.23 mm, the defect at a tenth of the fluid, tolerance 1e-5, 16 threads. One run, slabs 1 / 2 / 3 of
a march that loses 1 % per slab, seconds (operator calls):

| Case | Cutoff 6 | Cutoff 5 |
|---|---|---|
| −2.5/−2.0 GHz, classes | 829 | 691 |
| `"native"` | 16.5 (6160) / 5.6 (1969) / 5.7 (1860) | 14.0 (5125) / 4.4 (1645) / 4.3 (1540) |
| `"metal"` | 11.8 (28932) / raises | 8.6 (22226) / 1.8 (7396) / 2.0 (7832) |
| −1.0/−0.5 GHz, classes | 1919 | 1599 |
| Table build | 20.4 | 14.8 |
| `"native"` | 37.4 (12605) / 14.5 (3774) / 24.5 (4197) | 28.1 (11000) / 11.5 (3379) / 17.1 (3724) |
| `"metal"` | 30.2 (56927) / 6.3 (22676) / 6.5 (23103) | 25.0 (46837) / 5.5 (19673) / 5.7 (19921) |

One beam at −1 GHz (graded mesh, 99 → 92 classes), slabs 1 to 4 in ms: `"native"` 855 / 330 / 246 / 280 → 770 / 322 / 237 / 232,
`"metal"` 208 / 61 / 33 / 32 → 196 / 56 / 31 / 31.
