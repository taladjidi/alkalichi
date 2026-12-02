"""Native tier-2 plane slab operator A M y (ak_slab_apply) of one velocity class, as one JSON line.

Usage: uv run python benchmarks/bench_slab_native.py --window 512 --threads 16 [--no-jax]
The window keeps bench_slab_stages.py's 12.8 mm side (pixel = WINDOW * PIXEL / window) and its
working point. Each stage is the best of --repeats warm calls. Bytes are nominal, each array read or
written once per stage: pass 1 reads y (8 g P) and the node indices and weights (12 W) and writes
the row spectra (16 g Bx H); pass 2 reads and writes them (32 g Bx H) and reads the multiplier
(8 Bx H); pass 3 reads them (16 g Bx H) and y, writes out (16 g P) and reads the indices and
weights again (12 W). H = By // 2 + 1, P the mask pixels, W the window pixels. The node tables
(V n_nodes g^2) stay in cache. "jax_matvec" is nonlocal_chi._preconditioned on the full box, same
size and class (V // 2) but on XLA's own threads (--threads does not reach it); --no-jax omits it and
the per-pixel tables it needs, which take V g^2 W doubles (2.5 GB at 512^2). "pack" and "unpack"
are the NumPy conversions between the box and the packed layout, which a solver working on packed
vectors does once per solve, not per matvec.
"""

import argparse
import functools
import json
import os
import platform
import time

import jax
import jax.numpy as jnp
import numpy as np
from alkalichi import native
from alkalichi.ballistic import crop, embed
from alkalichi.nonlocal_chi import _dwell_time, _pixel_inverse, _preconditioned
from alkalichi.pumping import interpolation_weights
from bench_slab_stages import (
    DETUNING,
    GIGA,
    MS,
    PIXEL,
    POWER,
    REPEATS,
    T_OWNER,
    WINDOW,
    _best,
    _medium,
    _significant,
    _slab,
)

CEILING = 187.0  # GB/s; Mac f64 triad, best of two runs (benchmarks/README.md, peak.c)
STAGES = ("rows", "columns", "update")  # ak_slab_apply passes 1-3
REAL, COMPLEX, INDEX = 8, 16, 4  # bytes of a double, an fftw_complex, an int32
SEED = 0  # random y


def _arguments() -> argparse.Namespace:
    """Command-line arguments of the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=int, default=WINDOW, help="pixels per side")
    parser.add_argument("--threads", type=int, default=native.N_THREADS)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument(
        "--no-jax",
        dest="jax",
        action="store_false",
        help="skip the JAX matvec and its tables",
    )
    parser.add_argument(
        "--ceiling", type=float, default=CEILING, help="memory bandwidth, GB/s"
    )
    return parser.parse_args()


def _stage_bytes(
    n_ground: int, box: tuple[int, int], pixels: int, window: int
) -> list[int]:
    """Nominal bytes of the three passes (module docstring)."""
    spectrum = n_ground * box[0] * (box[1] // 2 + 1)
    tables = (INDEX + REAL) * window
    return [
        REAL * n_ground * pixels + COMPLEX * spectrum + tables,
        2 * COMPLEX * spectrum + REAL * box[0] * (box[1] // 2 + 1),
        COMPLEX * spectrum + 2 * REAL * n_ground * pixels + tables,
    ]


def _best_stages(
    slab_id: int, velocity: int, packed, threads: int, repeats: int
) -> np.ndarray:
    """Per-stage minimum over repeats of the native stage ms, after one untimed call."""
    native.slab_apply(slab_id, velocity, packed, threads)
    runs = [
        native.slab_apply(slab_id, velocity, packed, threads)[1] for _ in range(repeats)
    ]
    return np.min(runs, axis=0)


def _dwell(medium, intensity, shapes) -> float:
    """Dwell time tau of the slab, s, as nonlocal_chi._slab_data, without its per-pixel tables."""
    window_shape, box_shape, offset = shapes
    lit = crop(medium.mask, window_shape, offset) * jnp.asarray(intensity)
    return float(
        _dwell_time(embed(lit, box_shape, offset), medium.convolve, medium.weight)
    )


def _jax_matvec_ms(
    medium, intensity, shapes, field, velocity: int, repeats: int
) -> float:
    """Best ms of the jitted JAX A M y on one class, as bench_slab_stages._stage_times."""
    generator, _, _, _, tau = _slab(medium, intensity, shapes)
    window_shape, _, offset = shapes
    classes = slice(velocity, velocity + 1)
    one, outside = generator[classes], jnp.asarray(medium.outside)[classes]
    matvec = jax.jit(
        functools.partial(_preconditioned, window_shape=window_shape, offset=offset)
    )
    operator = {"convolve": medium.convolve, "mask": medium.mask, "generator": one, "outside": outside,
                "rate": medium.transport.rate}  # fmt: skip
    return MS * _best(functools.partial(matvec, **operator), field[None], _pixel_inverse(one, tau),
                      _pixel_inverse(outside, tau), repeats=repeats)  # fmt: skip


def _timed(function, *args, repeats: int) -> float:
    """Best ms of a NumPy call."""
    seconds = []
    for _ in range(repeats):
        start = time.perf_counter()
        function(*args)
        seconds.append(time.perf_counter() - start)
    return MS * min(seconds)


def main() -> None:
    """Time ak_slab_prepare and ak_slab_apply and print them with the configuration."""
    args = _arguments()
    pixel = WINDOW * PIXEL / args.window
    medium, intensity = _medium(
        argparse.Namespace(radial=0, window=args.window, pixel=pixel, dtype="float64")
    )
    grid, table = medium.grid, medium.table
    shapes = (grid.window_shape(), tuple(grid.box_shape), tuple(grid.offset))
    mask = np.asarray(medium.mask)
    index, weight = interpolation_weights(
        jnp.asarray(table.intensities), jnp.asarray(intensity)
    )
    slab_id = native.slab_create(mask, np.asarray(medium.convolve.keywords["multiplier"]), medium.transport.rate,
                                 table.generator, medium.outside, shapes[0], shapes[2])  # fmt: skip
    # the dwell time is a JAX convolution: outside the timed prepare
    tau = _dwell(medium, intensity, shapes)
    start = time.perf_counter()
    native.slab_prepare(slab_id, tau, index, weight)
    prepare_ms = MS * (time.perf_counter() - start)
    n_nodes, n_velocity, n_ground = table.generator.shape[:3]
    field = np.random.default_rng(SEED).standard_normal((n_ground, *shapes[1])) * mask
    packed = native.pack(mask, field)
    velocity = n_velocity // 2
    stage_ms = _best_stages(slab_id, velocity, packed, args.threads, args.repeats)
    native.slab_destroy(slab_id)
    window = shapes[0][0] * shapes[0][1]
    stage_bytes = _stage_bytes(n_ground, shapes[1], packed.shape[1], window)
    rates = [b / GIGA / (ms / MS) for b, ms in zip(stage_bytes, stage_ms, strict=True)]
    total_ms = float(stage_ms.sum())
    total_rate = sum(stage_bytes) / GIGA / (total_ms / MS)
    result = {
        "machine": platform.machine(), "system": platform.system(), "cpu_count": os.cpu_count(), "threads": args.threads,
        "load_average": [_significant(x) for x in os.getloadavg()], "window": list(shapes[0]),
        "box": list(shapes[1]), "pixels": packed.shape[1], "V": n_velocity, "g": n_ground, "n_nodes": n_nodes,
        "detuning_hz": DETUNING, "power_w": POWER, "temperature_k": T_OWNER, "prepare_ms": _significant(prepare_ms),
        "stage_ms": dict(zip(STAGES, (_significant(x) for x in stage_ms), strict=True)),
        "stage_bytes": dict(zip(STAGES, stage_bytes, strict=True)),
        "stage_gb_s": dict(zip(STAGES, (_significant(x) for x in rates), strict=True)),
        "apply_ms": _significant(total_ms), "apply_gb_s": _significant(total_rate),
        "ceiling_share": _significant(total_rate / args.ceiling),
        "pack_ms": _significant(_timed(native.pack, mask, field, repeats=args.repeats)),
        "unpack_ms": _significant(_timed(native.unpack, mask, packed, repeats=args.repeats)),
    }  # fmt: skip
    if args.jax:
        jax_ms = _jax_matvec_ms(
            medium, intensity, shapes, jnp.asarray(field), velocity, args.repeats
        )
        result["jax_matvec_ms"] = _significant(jax_ms)
    else:
        pass  # --no-jax
    print(json.dumps(result))


if __name__ == "__main__":
    main()
