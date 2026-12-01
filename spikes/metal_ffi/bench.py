"""Spike: the same Metal kernel (batched 8x8 complex64 solve) called from
JAX (CPU-platform FFI handler dispatching Metal) and from PyTorch MPS
(torch.mps.compile_shader). Checks correctness and measures per-call
overhead, buffer copies and effective bandwidth."""

import ctypes
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch

HERE = Path(__file__).parent
SOURCE = (HERE / "solve8.metal").read_text()
N = 8  # matrix size, matches solve8.metal
BYTES_PER_SYSTEM = (N * N + 2 * N) * 8  # A, b, x in complex64 (8 B each)
BATCHES = (1, 2**10, 2**14, 2**18, 2**20)
REPEATS = 20  # timed calls per batch size, after one warm-up
SEED = 0
DIAG_SHIFT = 2 * N  # makes A diagonally dominant, so well conditioned
# M3 Max 40-core GPU memory bandwidth, bytes/s: https://support.apple.com/en-us/117736
PEAK_BW = 400e9
IMAG = 1j  # imaginary unit
US_PER_S = 1e6  # microseconds per second
BYTES_PER_GB = 1e9
PERCENT = 100
CACHE = "--cache" in sys.argv  # reuse MTLBuffer wrappers across calls (spike)
TG = 256  # threads per threadgroup, same as the FFI handler


def make_problem(nb, rng):
    A = rng.standard_normal((nb, N, N)) + IMAG * rng.standard_normal((nb, N, N))
    A += DIAG_SHIFT * np.eye(N)
    b = rng.standard_normal((nb, N)) + IMAG * rng.standard_normal((nb, N))
    return A.astype(np.complex64), b.astype(np.complex64)


def max_rel_err(x, A, b):
    ref = np.linalg.solve(A.astype(np.complex128), b.astype(np.complex128)[..., None])[..., 0]
    return float(np.max(np.abs(x - ref)) / np.max(np.abs(ref)))


def load_jax_ffi():
    lib = ctypes.cdll.LoadLibrary(str(HERE / "libjax_metal_ffi.dylib"))
    lib.metal_init(SOURCE.encode())
    for name in ("metal_nocopy_count", "metal_copy_count"):
        getattr(lib, name).restype = ctypes.c_uint64
    for name in ("metal_last_gpu_s", "metal_last_wrap_s", "metal_last_call_s"):
        getattr(lib, name).restype = ctypes.c_double
    lib.metal_set_cache(int(CACHE))
    jax.ffi.register_ffi_target("solve8", jax.ffi.pycapsule(lib.Solve8), platform="cpu")
    return lib


@jax.jit
def jax_solve(A, b):
    return jax.ffi.ffi_call("solve8", jax.ShapeDtypeStruct(b.shape, b.dtype))(A, b)


def time_calls(call, sync):
    call()
    sync()
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        call()
        sync()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def bench_jax(lib, A, b):
    Aj, bj = jnp.asarray(A), jnp.asarray(b)
    out = {}
    out["x"] = np.asarray(jax_solve(Aj, bj))
    n0, c0 = lib.metal_nocopy_count(), lib.metal_copy_count()
    out["t"] = time_calls(lambda: out.__setitem__("y", jax_solve(Aj, bj)), lambda: out["y"].block_until_ready())
    out["gpu"], out["wrap"], out["call"] = lib.metal_last_gpu_s(), lib.metal_last_wrap_s(), lib.metal_last_call_s()
    out["nocopy"], out["copy"] = lib.metal_nocopy_count() - n0, lib.metal_copy_count() - c0
    return out


def bench_torch(lib, A, b):
    nb = b.shape[0]
    At = torch.from_numpy(A.view(np.float32).copy()).to("mps")
    bt = torch.from_numpy(b.view(np.float32).copy()).to("mps")
    xt = torch.empty_like(bt)
    lib.solve8(At, bt, xt, nb, threads=nb, group_size=TG)
    torch.mps.synchronize()
    out = {"x": xt.cpu().numpy().view(np.complex64).reshape(b.shape)}
    out["t"] = time_calls(lambda: lib.solve8(At, bt, xt, nb, threads=nb, group_size=TG), torch.mps.synchronize)
    return out


def report(name, nb, res, A, b):
    err = max_rel_err(res["x"], A, b)
    bw = BYTES_PER_SYSTEM * nb / res["t"]
    line = f"{name:6s} nb={nb:>8d}  t={res['t'] * US_PER_S:9.1f} us  BW={bw / BYTES_PER_GB:7.1f} GB/s ({PERCENT * bw / PEAK_BW:5.1f} %)  err={err:.1e}"
    if "gpu" in res:
        line += f"  handler={res['call'] * US_PER_S:8.1f} wrap={res['wrap'] * US_PER_S:7.1f} gpu={res['gpu'] * US_PER_S:8.1f} us  nocopy={res['nocopy']} copy={res['copy']}"
    print(line)


def main():
    rng = np.random.default_rng(SEED)
    jlib = load_jax_ffi()
    tlib = torch.mps.compile_shader(SOURCE)
    print(f"jax {jax.__version__} ({jax.devices()[0].platform}), torch {torch.__version__}, repeats={REPEATS}, median, cache={CACHE}")
    for nb in BATCHES:
        A, b = make_problem(nb, rng)
        report("jax", nb, bench_jax(jlib, A, b), A, b)
        report("torch", nb, bench_torch(tlib, A, b), A, b)


if __name__ == "__main__":
    main()
