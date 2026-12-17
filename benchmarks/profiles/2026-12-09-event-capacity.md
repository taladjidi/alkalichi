# `EVENT_CAPACITY` 4 against 8 (2026-12-09)

`transport.advance` replays a step in which an atom has more events than the record
holds. With 4 slots every step of 10³ atoms or more was replayed; this compares 4 with 8.

## Configuration

- Tree: 0e23832 on the Mac, where `EVENT_CAPACITY` is 4; both widths are passed as
  `capacity`. The Ryzen ran a copy of that checkout, whose commit its log does not record.
- Script: [2026-12-09-event-capacity.py](2026-12-09-event-capacity.py) `cpu`. Two copies
  of one thermal ensemble take the same keys, one per capacity, in one process, the order
  alternating every step: 50 steps of 1 µs at 150 °C, a slab of 1 mm, the default
  `sigma_vc`, seed 0. Record widths 4, 8, 16 and 32 are compiled before the timing.
- Machines: Apple M3 Max, 16 threads, at a load average of 6.8 at the start (left by the
  job before it); Ryzen 3 4100, 8 threads, at 1.3. JAX 0.12.1 on the CPU, one run each.
  Not measured with JAX on a GPU.
- Raw output: [2026-12-09-event-capacity.log](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-09-event-capacity.log).

## Result

ms per step with 4 / 8 slots, and how many of the 50 steps were replayed:

| Atoms | M3 Max | Ryzen 3 4100 | Replayed, 4 / 8 | Widest record |
|---|---|---|---|---|
| 10³ | 10.79 / 5.37 | 16.53 / 8.32 | 50 / 0 | 8 |
| 10⁵ | 282.3 / 219.7 | 764.1 / 592.2 | 50 / 27 | 16 |
| 10⁶ | 3216 / 3218 | 9211 / 9275 | 50 / 50 | 16 |

The replay counts are the same on both machines, which take the same keys. With 8 slots
the step is 2.0 times faster at 10³ atoms, where no replay is left, 1.28 to 1.29 times at
10⁵, where 27 of 50 steps still have an atom with 9 or more events, and the same within
1 % at 10⁶, where every step is replayed at 16 slots either way. `EVENT_CAPACITY` is 8
from the commit that adds this file.

This covers one regime: 150 °C, 1 µs steps and the default `sigma_vc`. Where 4 slots
never overflow (shorter steps, a colder cell, a smaller cross-section), 8 slots double
the record a step carries, and that cost was not measured. At 10⁶ atoms the first pass
now fills 8 slots per atom before the same replay at 16.
