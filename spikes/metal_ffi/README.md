# Spike: Metal kernel from JAX (CPU FFI) vs PyTorch MPS (2026-12-01)

Question: can JAX reach Metal through its FFI, with performance matching PyTorch MPS?
Kernel: `solve8.metal`, batched 8×8 complex64 solve with partial pivoting, one system per
thread, 256 threads per threadgroup. JAX path: `jax_metal_ffi.mm`, an FFI target on the
**cpu** platform that wraps the host buffers as `MTLBuffer`s (no copy when page-aligned,
Apple silicon unified memory), dispatches, waits. Torch path: `torch.mps.compile_shader`.

Run: `clang++ -std=c++17 -O2 -fobjc-arc -shared -fPIC -I"$(uv run python -c 'import jax;print(jax.ffi.include_dir())')" jax_metal_ffi.mm -framework Metal -framework Foundation -o libjax_metal_ffi.dylib && uv run python bench.py [--cache]`

Config: Apple M3 Max (16-core CPU, 40-core GPU, 400 GB/s peak, [Apple spec](https://support.apple.com/en-us/117736)),
macOS Darwin 27.2, Python 3.14, jax 0.12.1, torch 2.15.0, numpy 2.5.5. Median of 20 calls after one
warm-up. Bandwidth counts 640 B per system (A, b, x in complex64).

| nb | JAX FFI, no cache | JAX FFI, cached wrappers | torch MPS | GPU time (JAX handler) |
|---|---|---|---|---|
| 1 | 336 µs | 385 µs | 337 µs | 125 µs |
| 1 024 | 367 µs | 431 µs | 351 µs | 136 µs |
| 16 384 | 582 µs | 509 µs | 442 µs | 232 µs |
| 262 144 | 3141 µs (13 % peak) | 1399 µs (30 %) | 1382 µs (30 %) | 1101 µs |
| 1 048 576 | 10052 µs (17 %) | 4385 µs (38 %) | 4441 µs (38 %) | 4098 µs |

Correctness: max relative error vs `np.linalg.solve` in complex128 is 1.5e-7 to 3.9e-7 on both paths.

Findings
- **Functionally equivalent.** JAX CPU-FFI → Metal works and gives the same results.
- **Zero copy works.** XLA CPU buffers were page-aligned (16 KiB) for every batch ≥ 1024; only
  the tiny nb = 1 case fell back to copying.
- **Per-call wrapping costs ~10 µs/MB.** Creating fresh no-copy `MTLBuffer`s each call made JAX
  2.3× slower at 1M systems (6.5 ms outside the kernel; buffer creation itself takes only 38 µs,
  the cost appears between commit and GPU start, presumably page wiring/mapping). Caching the
  wrappers (`--cache`) removes it: JAX then matches torch within 2 %. The spike's cache is unsafe
  (keyed on pointer, never evicted); a real one needs a safe scheme (e.g. Metal residency sets,
  or allocating JAX outputs from our own pool), still to design.
- **Fixed latency ~330–370 µs per call on both paths**, of which ~125 µs is GPU time even for one
  system: Metal submit/wait, not JAX-specific. Batch work into few large calls.
- **The kernel itself is naive** (38 % of peak bandwidth, likely register spills from the 8×9
  complex array per thread); irrelevant to the framework question.
- Not tested: autodiff rules around the FFI call (HiJAX or `custom_jvp`), async overlap with XLA
  ops, float64 (Metal has none).
