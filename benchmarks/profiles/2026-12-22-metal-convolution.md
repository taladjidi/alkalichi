# The Metal plane slab's convolution: VkFFT against the pruned transform (2026-12-22)

The CUDA solve's pruned convolution (`2026-12-22-cuda-convolution.md`) on Metal: `native/metal/lit_fft.metal`
transforms the box rows that hold a pixel of the cell, then does each column's forward transform, multiplier and
inverse in one kernel, and brings back the same rows. Two populations share one complex field. A box side with a
prime factor above 5, or too long for the threadgroup memory (32 KB), stays on VkFFT.

## Configuration

- Before: 93386d3. After: the same tree plus this change.
- 19 classes × 5 populations, tolerance 1e-5, restart 30, float32 with device acceptance; 87Rb, 150 °C, −2.5 GHz, 5 W, waist 2.23 mm;
  windows 256² × 50 µm (box 1080²) and 512² × 25 µm (box 2160²).
- Machine: M3 Max, 16 threads.

## Result

Same operator calls before and after.

| Window | Start | Before | After |
|---|---|---|---|
| 256² | zero | 0.168 s | 0.097 s |
| 256² | previous slab | 0.092 s | 0.050 s |
| 256² | linear in z | 0.051 s | 0.028 s |
| 512² | zero | 1.123 s | 0.509 s |
| 512² | previous slab | 0.667 s | 0.265 s |
| 512² | linear in z | 0.384 s | 0.141 s |

Device memory grows by 1 to 2 %. The first slab of a new box size compiles its kernels in 0.11 to 0.17 s.

## Accuracy

One convolution against float64 numpy: 1.5e-7 to 2.5e-7 of the largest value. The classes' float64 residuals stay at or below
9.1e-6 (tolerance 1e-5).
