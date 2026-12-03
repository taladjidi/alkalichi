# Tier-2 march: why the calls per slab grow along z, and the power-scaled start, 2026-12-03

On NLSE's tier-2 march (`examples/alkalichi_vapour.py`, 200 slabs of 1.001 mm, 1 W) the native solve
took 63 operator calls at slab 5, 92 at slab 100, 112 at slab 199 and 131 at slab 200, the last,
shorter slab (f143dff, 128², `chi_map` itself: the "before" row of the last table). This record
finds the cause by replaying the march's own intensity planes, prices the candidate starts, checks
them at the owner's 5 W working point, and records the fix: where the intensity sums show a
sustained decay, the extrapolated start is divided by each slab's sum and scaled to the new slab's.

## Configuration

- MacBook Pro M3 Max, 16 threads (`native.N_THREADS`), queue `ts` one job at a time; load average
  (1 min) 4-17 from other sessions: the operator calls are the robust number, seconds are upper
  bounds.
- Planes: NLSE b23c3c8 with alkalichi 0ec07e7 (same solve), CPU backend, N = 128 and 256, L = 0.2 m,
  the 201 intensities `chi_map` received (z = 0, then the slab middles s/2, 3s/2, ...; last cut at L),
  dumped once and replayed stand-alone: 150 °C, waist 2.23 mm, 23 velocity classes of 5 ground
  populations, GMRES restart 30, tolerance 1e-5 (`SOLVE_TOLERANCE`). Two marches: the example's
  own, 1 W at -2 GHz (201 planes, 0.99999 W in the first), and the owner's working point, 5 W at
  -2.5 GHz (the example's `POWER` and `DETUNING` set before `tier_two()`; 196 planes).
- Trees: diagnosis on 2da6fce (old stopping reference |b|) and on a1dfa5b, 2da6fce with the CPU
  levers (reference tau|m(S - S0)p_th|); the 1 W before/after on f143dff; the 5 W marches and the
  shipped rule on f143dff with the coarse read-out patch (its solve is f143dff's).
- chi error: max |chi - chi_ref| / max |chi_ref - chi(0)| per slab, chi_ref the same march at
  tolerance 1e-8 (1 W: 34 113 calls at 128², 34 058 at 256²; 5 W: 26 786 and 23 633).

## Cause: absorption, not conditioning, spacing or the tolerance's reference (1 W)

The beam loses 7-9 % of its power per slab (P_k/P_(k-1) = 0.93 at slab 5, 0.911 from slab 50 on;
P/P_0 = 0.015 at slab 50, 1e-4 at slab 100). Far from saturation the deviation follows the
intensity, so the history is geometric, and the quadratic in the slab index misses by about
(1 - q)^3 of the deviation (q the power ratio): its start residual r0 (relative to the stopping
reference) grows from 1.3e-4 at slabs 4-19 to 9.9e-4 from slab 50 on, while the cold solve gets
cheaper along z (166, 145, 138, 137 calls at slabs 5, 50, 100, 200). The growth is the same under
both stopping references (124 → 113 calls on 2da6fce, 126 → 112 with lever 01): both shrink with
the beam. Uneven spacing (the s/2 first gap) costs only slabs 2-3 and the last one.

| Slabs | r0, last deviation | linear | quadratic (used) | cubic | power-scaled quadratic | calls |
|---|---|---|---|---|---|---|
| 4-19 | 5.8e-2 | 2.1e-3 | 1.3e-4 | 3.4e-5 | 8.6e-5 | 63 |
| 50-99 | 1.0e-1 | 1.0e-2 | 9.7e-4 | 1.1e-4 | 3.6e-5 | 92 |
| 150-200 | 1.0e-1 | 1.0e-2 | 9.9e-4 | 1.1e-4 | 2.4e-5 | 112 |

The floor left once the decay is scaled out is the history's own error: the held deviations are
solved to 1e-5 and the quadratic weights amplify it by |c| = 4.4; re-solving them to 1e-7 (untimed)
takes the last slabs to 1 call per class.

## Starts priced (1 W, 128², a1dfa5b, replay of the planes)

Median calls per slab per band; chi error max over the march.

| Start | 1-3 | 4-19 | 20-49 | 50-99 | 100-149 | 150-200 | Calls | Solve s | chi error |
|---|---|---|---|---|---|---|---|---|---|
| quadratic in the slab index (before) | 126 | 63 | 78 | 92 | 100 | 112 | 19 251 | 7.99 | 2.4e-6 |
| power-scaled quadratic (always) | 141 | 65 | 60 | 53 | 50 | 64 | 11 898 | 5.35 | 1.1e-5 |
| per-class least-squares ratio, quadratic | 126 | 58 | 60 | 53 | 52 | 67 | 12 022 | 5.29 | 1.2e-5 |
| power-scaled, ln P as abscissa | 93 | 62 | 59 | 53 | 51 | 66 | 11 865 | 5.04 | 1.7e-5 |
| power-scaled least-squares quadratic through 4 | 141 | 74 | 60 | 52 | 47 | 43 | 10 723 | 4.67 | 3.7e-6 |

The power-scaled quadratic needs only scalar coefficients (no ABI change) and one number per slab
in the state, and is exact in the weak-pumping limit (`test_scaled_start_is_exact_on_a_weak_absorbed_beam`).
The ln P abscissa saves about 90 calls on slabs 1-3 only; the least-squares fit through 4 needs a
fourth deviation held (0.57 GiB at 512²).

## At the working point: 5 W, -2.5 GHz, and the rule shipped

The scaled start always on loses where the beam saturates and loses little power, and on the
uneven first gap (z = 0, then s/2). Two selections were tried in the march probe and dropped: by
which start predicted the last slab's deviation better (its norm: 11 906 calls at 128²; the full
array, an extra pass over four deviations: 11 130), both worse than the scaled start where it
wins. The shipped rule (`_start_coefficients`) scales only where the plain polynomial missed the
intensity sums themselves by more than `SCALED_START_MISS` = 1e-4 on this slab and on the last,
with every sum held (one more than the deviations), finite, positive and within
`START_SCALE_RANGE` = 3 of the new slab's (the largest S_k / S of these marches is 1.45, four
slabs back at 1 W). It reads only the sums already held: no pass over any array, so nothing to
price at 512². The plain polynomial's miss on the sums, median per band:

| March | 4-9 | 10-19 | 20-34 | 35-49 | 50-99 | 100-149 | 150-200 |
|---|---|---|---|---|---|---|---|
| 1 W, -2 GHz | 2.1e-4 | 3.4e-4 | 6.0e-4 | 8.2e-4 | 9.2e-4 | 9.3e-4 | 9.3e-4 |
| 5 W, -2.5 GHz | 2.5e-5 | 2.8e-5 | 4.0e-5 | 7.2e-5 | 1.7e-4 | 2.2e-4 | 2.2e-4 |

`chi_map` itself (`initial=` the previous state), median calls per slab per band:

| Window | Start | 1-3 | 4-19 | 20-49 | 50-99 | 100-149 | 150-200 | Calls | Solve s | chi error |
|---|---|---|---|---|---|---|---|---|---|---|
| 128², 5 W | plain | 93 | 41 | 52 | 53 | 68 | 80 | 12 478 | 5.56 | 1.6e-5 |
| 128², 5 W | scaled always | 111 | 46 | 52 | 45 | 42 | 56 | 9 726 | 4.28 | 2.0e-5 |
| 128², 5 W | shipped rule | 93 | 41 | 52 | 46 | 44 | 59 | 10 038 | 4.36 | 2.1e-5 |
| 256², 5 W | plain | 93 | 41 | 52 | 54 | 66 | 76 | 12 261 | 22.1 | 9.9e-6 |
| 256², 5 W | scaled always | 111 | 46 | 50 | 45 | 41 | 52 | 9 511 | 17.1 | 1.6e-5 |
| 256², 5 W | shipped rule | 93 | 41 | 52 | 45 | 42 | 56 | 9 770 | 17.9 | 1.4e-5 |
| 128², 1 W | shipped rule | 126 | 65 | 58 | 54 | 51 | 65 | 11 893 | 5.19 | 1.5e-5 |
| 256², 1 W | shipped rule | 126 | 65 | 58 | 53 | 50 | 64 | 11 774 | 21.2 | 1.3e-5 |

The rule is no worse than the plain start in every band at 5 W. At 1 W it is 2 calls a slab
worse at slabs 4-19 (65 against 63), where the sums' miss (1.1e-4 to 4.3e-4) passes the threshold
but the beam still saturates; a threshold above it (3e-4) would give up the 5 W gain from slab
50 on (miss 1.7e-4 to 2.2e-4).

## 1 W before and after the scaled start always on, f143dff, `chi_map` itself

| Window | Start | 1-3 | 4-19 | 20-49 | 50-99 | 100-149 | 150-200 | Calls | Solve s | chi error |
|---|---|---|---|---|---|---|---|---|---|---|
| 128² | before | 126 | 63 | 78 | 92 | 100 | 112 | 19 250 | 8.52 | 2.4e-6 |
| 128² | after | 137 | 65 | 60 | 53 | 51 | 65 | 11 892 | 5.24 | 1.1e-5 |
| 256² | before | 126 | 63 | 82 | 94 | 99 | 112 | 19 392 | 34.8 | 4.4e-6 |
| 256² | after | 137 | 66 | 58 | 53 | 49 | 63 | 11 701 | 21.4 | 1.4e-5 |

The chi errors stay near tolerance (the bound of `chi_map` is 10 × tolerance): a closer start
stops just under it instead of overshooting. `bench_slab_march.py --window 128` and `256` (5 W,
power × 0.99 and waist × 1.01 per slab): the sums' miss is 1e-6, under the threshold, so every
start is the plain polynomial, as before.
