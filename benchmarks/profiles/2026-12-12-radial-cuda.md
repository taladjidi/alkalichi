# The radial two-beam march on CUDA (2026-12-12)

`chi_maps(..., method="cuda")` on a radial grid: every class solved at once on the GPU, each
class's float64 residual formed on the device and corrected while above the tolerance
(`native/cuda/radial.cu`). This record is the source of the `"cuda"` radial clause in
`docs/how-to/performance.md`: the device's float32 solve against its float64 one, and the
device float64 check against the CPU library's (the Metal library's choice).

## Configuration

- Tree: b632926 plus this change.
- The fit's two-beam march (`chi_maps` once per 1 mm slab, 20 slabs, the state passed from slab
  to slab), default beam (1.7 mm fluid waist, order 1), 4.5 W; 2048 nodes, 1858 in the cell,
  leaf 512; 19 velocity classes x 10 populations, a table of 145 x 241 nodes; tolerance 1e-5,
  restart 15 (`TWO_BEAM_KRYLOV_DIMENSION`), 30 restarts.
- "Warm" is the median from the third slab on; stages are `slab_solve`'s `stage_ms`, in order
  [pump (GMRES), -, float64 check, -, setup, readout].
- Machine: RTX 3050 8 GB (20 SMs; 9.1 TFLOPS float32, 0.14 TFLOPS float64 at 1:64, 224 GB/s),
  Ryzen 3 4100 (PCIe 3.0 x8 to the card), one job at a time through the box's queue; a disk
  rsync outside the queue held the load average at 5 to 10 (each run's first line).
- Raw output: [2026-12-12-radial-cuda.log](https://github.com/taladjidi/alkalichi/blob/2694fdbf15e4b3e428573e13a98f3d3ddf69d5c7/benchmarks/profiles/2026-12-12-radial-cuda.log).

## Result

| Solve | Check | Warm slab_solve | Pump | Check | Setup | Operator calls | Max float64 residual |
|---|---|---|---|---|---|---|---|
| float32 (`"mixed"`) | device, float64 | 61.2 ms | 23.9 ms | 5.2 ms | 31.0 ms | 243 | 7.62e-6 |
| float64 (`"float64"`) | device, float64 | 142.2 ms | 105.0 ms | 5.3 ms | 31.1 ms | 240 | 7.50e-6 |
| float32 | CPU library, 4 threads | 69.5 + 243.4 ms | 24.7 ms | 243.4 ms | 40.7 ms | 243 | 7.62e-6 |

Every slab's 19 classes are checked in float64; none needed a correction. The device's
float64 residual matches the CPU library's to 1.5e-17 (last row). Solving in float64 costs 4.4
times the float32 GMRES, not the 64 times of the arithmetic: the pump is bound by memory and
launches, not by float64 throughput. The CPU check is 46 times the device one on this 4-core
host.

Setup was 71.6 ms while the readout and trace tables (212 + 53 MB) were uploaded on every
slab, at 4.3 GB/s pageable; `nonlocal_chi` now uploads them once per medium. Of the 31 ms
left, about 24 ms is the coarse block's inverse (cuBLAS getrf and getri, `nsys` on an
earlier build).

## The fit's 200-slab marches against the CPU march

Same tree and machine, 200 slabs of 1 mm, float32 solve with the device float64 check. Each
slab is also solved by the CPU library from the same start (untimed), which gives chi's error,
max |chi - chi_cpu| over max |chi_cpu - chi_zero|, and the float64 residual of the device's
state. Calls grow along the cell, so a warm slab costs about twice the 20-slab figure above.

| March | Slabs over 1e-5 (float64) | Max float64 residual | Max chi error | Warm slab_solve | Pump | Check | Setup | Calls |
|---|---|---|---|---|---|---|---|---|
| fluid alone (1.6 mm, order 1.15) | 0 of 201 | 9.994e-6 | 5.4e-6 | 112.2 ms | 72.4 ms | 5.6 ms | 32.1 ms | 660 |
| fit-beam pair (1.6 mm, order 1.15) | 0 of 201 | 9.561e-6 | 8.3e-6 | 119.5 ms | 78.1 ms | 5.7 ms | 33.6 ms | 710 |
| default pair (1.7 mm, order 1) | 0 of 201 | 9.658e-6 | 7.9e-6 | 118.1 ms | 77.8 ms | 5.7 ms | 33.3 ms | 691 |

No march raised; the reported residual is the CPU library's to 1.5e-16. The Metal library on
an M3 Max takes 37.4 ms a warm slab on the pair march (689 calls,
[2026-12-11-radial-native.md](2026-12-11-radial-native.md), last section); the CPU library on
this host about 2 s (these marches with their CPU reference: 396 to 445 s for 201 slabs).
