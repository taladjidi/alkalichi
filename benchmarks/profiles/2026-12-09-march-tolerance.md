# The 256² march per start and tolerance (2026-12-09)

The "Pass the state from slab to slab" and "Loosen or tighten the tolerance" tables of
`docs/how-to/performance.md` quoted seconds at the default `sigma_vc` that no file
recorded. These are the calls and seconds of both, re-measured.

## Configuration

- Tree: 0e23832.
- `benchmarks/bench_slab_march.py --window 256 --tolerance T` with T = 1e-5, then 1e-6:
  `native`, 16 threads, its working point (5 W, 2.23 mm waist, −2.5 GHz, 150 °C, 1 % less
  power and 1 % more waist per slab), 19 velocity classes × 5 populations, the default
  `sigma_vc`. Ranges are its three slab records (slabs 3 to 5).
- Machine: Apple M3 Max, one run each through the Mac's job queue, at a load average of
  7.7 (1e-5) and 10.5 (1e-6) at the start, left by the job before them.
- Raw output: [2026-12-09-march-tolerance.log](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-09-march-tolerance.log).

## Result

| Start | Calls, 1e-5 | Seconds, 1e-5 | Calls, 1e-6 | Seconds, 1e-6 |
|---|---|---|---|---|
| cold | 431–432 | 1.20–1.22 | 542–544 | 1.61–1.65 |
| last solution only | 248 | 0.545–0.555 | 357–359 | 0.884–0.892 |
| linear | 97–106 | 0.188–0.225 | 176–192 | 0.369–0.425 |
| quadratic | 67–84 | 0.123–0.157 | 92–121 | 0.182–0.231 |

The 1e-5 column is 5 to 8 % under the `native` 256² row of
[2026-12-09-mac-slab.md](2026-12-09-mac-slab.md) (131–165 ms, 197–240 ms, 591–602 ms,
1.27–1.3 s, at a load average of 7.8).
