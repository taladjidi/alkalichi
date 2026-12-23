"""Native tier-2 plane slab operator (ak_slab_*) against the JAX operator of slab.

The reference is slab_module._preconditioned (A M y) for one class, with M built as the native
kernel builds it: (1 - tau S_k)^-1 at the table nodes, interpolated per pixel like S.
"""

import ctypes
import functools
import itertools
import math
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import (
    cuda,
    metal,
    native,
    slab as slab_module,
)
from alkalichi.ballistic import plane_grid, radial_grid
from alkalichi.hierarchical import HierarchicalMatrix
from alkalichi.nonlocal_chi import (
    CELL_RADIUS,
    default_transport,
    nonlocal_medium,
)
from alkalichi.pumping import (
    interpolate_grid,
    interpolate_rows,
    interpolation_weights,
)
from alkalichi.slab import (
    _move_grid_last,
    _operator,
    _pixel_inverse,
    _slab_data,
)
from conftest import (
    ALIGN_OFFSET,
    BASELINE_ENV,
    BASELINE_ON,
    DEFECT_NODES,
    LOOKUP_INTENSITIES,
    LOOKUP_NODE_COUNTS,
    OWNER_POWER as POWER,
    OWNER_WAIST as WAIST,
    OWNER_WINDOW_WIDTH as WINDOW_WIDTH,
    SYNTHETIC_BOX,
    SYNTHETIC_CLASSES,
    SYNTHETIC_GROUND,
    SYNTHETIC_NODES,
    class_reference,
    gaussian,
    needs_cuda,
    needs_metal,
    needs_native,
    node_preconditioner,
    probe_classes,
    slab_table,
    synthetic_case,
    two_axis_case,
)

pytestmark = needs_native

ODD_WIDTH = (
    14.5e-3  # m; window 64 in an odd box, 125^2: By // 2 + 1 = 63, last band 7 wide
)
RTOL = 1e-12  # relative L2; measured 1.3e-16 to 2.5e-16 (64^2 and 128^2, three classes)
SEED = 20261202  # random y
OUTSIDE_NODE = (
    200  # table node (1.3 kW/m^2) used as S0: classes 0 and V-1 differ by 83 %, where
)
# the dark node 0 is the same for every class and hides a wrong class offset of S0 and M0
TAU_FACTOR = 3.0  # first, overwritten dwell time over the true one
AK_DEVICE = 3  # ak_memory AK_DEVICE in backend.h
AK_F32 = 1  # ak_precision AK_F32 in backend.h
OVER_POOL_THREADS = 10_000  # threads asked above the pool's: > the 125 rows and 63 bands of the 125^2 box
THREAD_COUNTS = (1, 3, native.N_THREADS, 0, OVER_POOL_THREADS)  # 0 is clamped to 1
RAW_OUT_PIXELS = (
    64  # columns of _raw_apply's out, above the synthetic case's 53 packed pixels
)
CALLERS = 2  # Python threads applying one slab at once (ctypes releases the GIL)
LOCK_ROUNDS = 8  # applies per caller of the lock test
BLOCK_LEAF_POINTS = (
    600  # radial nodes of the block-limit test: 305 in the cell, first HODLR leaf 300
)
BLOCK_LEAF_EXTENT = 25e-3  # m; their grid's radius

PIXEL = 50e-6  # m; pitch of the closed-form convolution's box
KERNEL_CURVATURE = (
    np.array([[1.0, 0.4], [0.4, 0.7]]) / (35e-6) ** 2
)  # m^-2; Q of K(r) = exp(-r Q r / 2), tilted (not even in x alone) and as narrow as a pixel, so
# that every frequency of the box counts
KERNEL_REACH = 9.0  # standard deviations past which K is below a double's rounding
FORM_COLUMNS = 21  # By: two bands of columns, the second partial
FORM_COMPONENTS = 3  # fields convolved at once
FORM_SOURCES = 5  # source pixels at most
FORM_RATE = 1.0  # s^-1; gamma_c, so that A M y = y - G * y with S = 0
# Bx: every side to 130 (the primes included), then sides whose middle stages take the radices left
# (625: four stages)
FORM_SIDES = (
    *range(1, 131),
    162,
    200,
    210,
    315,
    360,
    420,
    450,
    504,
    512,
    540,
    625,
    630,
    840,
)
FORM_ROWS = {
    "most": 0.75,  # the first stage's butterflies have lit inputs past their first half
    "cell": 0.5,  # they have none
    "row": 0.0,  # one row
}  # lit fraction of the box rows
FORM_SKIP = 5  # the first lit row is side // FORM_SKIP
FORM_START, FORM_END, FORM_SKEW = 2, 11, 3  # row x is lit from START + x % SKEW to END
FORM_ATOL = 1e-14  # of the largest output; 5.9e-16 at most on M3 Max and 5.1e-16 on a Ryzen 3 4100, both ISA settings (measured)


def _status(name: str) -> int:
    return native.AK_STATUS_NAMES.index(name)


@functools.cache
def _plane_case(window: int, width: float, outside_node: int | None = None) -> dict:
    """Production table, plane grid and 5 W Gaussian beam.

    outside_node replaces S0 (the dark node) by the table's S at that node.
    """
    table = slab_table()
    transport = default_transport(table)
    x = (np.arange(window) - (window - 1) / 2) * (width / window)
    medium = nonlocal_medium(plane_grid(x, x, CELL_RADIUS), table, transport)
    grid = medium.grid
    shapes = (grid.window_shape(), tuple(grid.box_shape), tuple(grid.offset))
    intensity = jnp.asarray(gaussian(np.hypot(x[:, None], x[None, :]), POWER, WAIST))
    nodes, generator = jnp.asarray(table.intensities), jnp.asarray(table.generator)
    pixel_generator, _, _, rhs, tau, _ = _slab_data(
        intensity, nodes, generator, jnp.asarray(table.readout), jnp.asarray(table.trace),
        jnp.asarray(table.thermal), medium.convolve, medium.mask, medium.weight, *shapes,
    )  # fmt: skip
    preconditioner, index, weight = node_preconditioner(
        nodes, generator, intensity, tau
    )
    outside = (
        medium.outside
        if outside_node is None
        else jnp.asarray(table.generator[outside_node])
    )
    return {
        "window_shape": shapes[0], "offset": shapes[2], "mask": medium.mask, "convolve": medium.convolve,
        "multiplier": medium.convolve.keywords["multiplier"], "rate": transport.rate, "nodes": table.generator,
        "outside": outside, "generator": pixel_generator, "preconditioner": preconditioner, "tau": tau,
        "intensities": table.intensities, "intensity": np.asarray(intensity), "index": index,
        "weight": weight, "rhs": rhs,
    }  # fmt: skip


def _create(case) -> int:
    return native.slab_create(
        np.asarray(case["mask"]), np.asarray(case["multiplier"]), case["rate"],
        np.asarray(case["intensities"]), np.asarray(case["nodes"]), np.asarray(case["outside"]),
        case["window_shape"], case["offset"], defect_nodes=case.get("defect_nodes"),
    )  # fmt: skip


@pytest.fixture
def slab(request):
    """A prepared slab of request.param's case, destroyed after the test."""
    case = request.param()
    slab_id = _create(case)
    native.slab_prepare(slab_id, float(case["tau"]), case["intensity"])
    yield slab_id, case
    native.slab_destroy(slab_id)


def _relative_error(slab_id, case, velocity, y, n_threads=native.N_THREADS) -> float:
    mask = np.asarray(case["mask"])
    out, _ = native.slab_apply(slab_id, velocity, native.pack(mask, y), n_threads)
    reference = class_reference(y, case, velocity)
    return float(
        np.linalg.norm(native.unpack(mask, out) - reference) / np.linalg.norm(reference)
    )


def _with_lookup(case) -> dict:
    """The case with S and (1 - tau S)^-1 on its window interpolated by pumping's lookup of its intensity."""
    n_grid = len(case["window_shape"])
    nodes, values = np.asarray(case["intensities"]), jnp.asarray(case["nodes"])
    intensity, tau = case["intensity"], case["tau"]
    if "defect_nodes" in case:
        fluid = interpolation_weights(nodes, intensity[0])
        defect = interpolation_weights(case["defect_nodes"], intensity[1])
        invert = jax.vmap(
            jax.vmap(_pixel_inverse, in_axes=(0, None)), in_axes=(0, None)
        )
        generator, preconditioner = (
            _move_grid_last(interpolate_grid(table, fluid, defect), n_grid)
            for table in (values, invert(values, tau))
        )
    else:
        preconditioner, index, weight = node_preconditioner(
            nodes, values, intensity, tau
        )
        generator = _move_grid_last(interpolate_rows(values, index, weight), n_grid)
    return {**case, "generator": generator, "preconditioner": preconditioner}


PLANE_CASES = [
    pytest.param(functools.partial(_plane_case, 64, WINDOW_WIDTH), id="64-box150"),
    pytest.param(functools.partial(_plane_case, 128, WINDOW_WIDTH), id="128-box300"),
    pytest.param(functools.partial(_plane_case, 64, ODD_WIDTH), id="64-box125"),
    pytest.param(
        functools.partial(_plane_case, 64, WINDOW_WIDTH, OUTSIDE_NODE),
        id="64-box150-lit-S0",
    ),
    pytest.param(synthetic_case, id="synthetic-9x12"),
]


@pytest.mark.parametrize("slab", PLANE_CASES, indirect=True)
def test_native_operator_matches_jax(slab):
    # Random y on the mask (the convolution is ~3 % of A M y) and the smooth rhs (it dominates).
    slab_id, case = slab
    mask = np.asarray(case["mask"])
    rng = np.random.default_rng(SEED)
    for velocity in probe_classes(case):
        random = rng.standard_normal(np.asarray(case["rhs"]).shape[1:]) * mask
        smooth = np.asarray(case["rhs"][velocity])
        for y in (random, smooth):
            assert _relative_error(slab_id, case, velocity, y) <= RTOL


@pytest.mark.parametrize(
    "slab",
    [
        pytest.param(synthetic_case, id="synthetic"),
        pytest.param(functools.partial(_plane_case, 64, ODD_WIDTH), id="64-box125"),
    ],
    indirect=True,
)
def test_thread_counts_agree(slab):
    # Every pixel and band is computed by one thread in a fixed order: results are bitwise equal,
    # and a count above the pool's is clamped to it (OVER_POOL_THREADS; unclamped, the threads past
    # the pool's would index past the scratch slots).
    slab_id, case = slab
    mask = np.asarray(case["mask"])
    packed = native.pack(mask, np.asarray(case["rhs"][0]))
    outputs = [native.slab_apply(slab_id, 0, packed, n)[0] for n in THREAD_COUNTS]
    for out in outputs[1:]:
        np.testing.assert_array_equal(out, outputs[0])


def test_prepare_replaces_tau_and_map():
    # A second prepare overwrites the first's dwell time, node map and inverses; tau = 0 gives
    # M = 1, the closed form A M y = A y.
    case = synthetic_case()
    slab_id = _create(case)
    mask = np.asarray(case["mask"])
    y = np.asarray(case["rhs"][1])
    try:
        native.slab_prepare(
            slab_id, TAU_FACTOR * case["tau"], TAU_FACTOR * case["intensity"]
        )
        native.slab_apply(slab_id, 1, native.pack(mask, y))
        native.slab_prepare(slab_id, case["tau"], case["intensity"])
        assert _relative_error(slab_id, case, 1, y) <= RTOL
        native.slab_prepare(slab_id, 0.0, case["intensity"])
        out, _ = native.slab_apply(slab_id, 1, native.pack(mask, y))
        reference = np.asarray(
            _operator(jnp.asarray(y)[None], case["convolve"], case["mask"], case["generator"][1:2],
                      case["outside"][1:2], case["rate"], case["window_shape"], case["offset"])[0]
        )  # fmt: skip
        error = np.linalg.norm(native.unpack(mask, out) - reference) / np.linalg.norm(
            reference
        )
        assert error <= RTOL
    finally:
        native.slab_destroy(slab_id)


def _periodic_gaussian(offsets: np.ndarray, box: tuple[int, int]) -> np.ndarray:
    """K of KERNEL_CURVATURE summed over the box's images, at pixel offsets [..., 2]."""
    reach = KERNEL_REACH / np.sqrt(np.linalg.eigvalsh(KERNEL_CURVATURE)[0]) / PIXEL
    images = [np.arange(-(n := math.ceil(reach / side) + 1), n + 1) for side in box]
    total = np.zeros(offsets.shape[:-1])
    for image in itertools.product(*images):
        r = PIXEL * (offsets + np.array(image) * box)
        total += np.exp(-0.5 * np.einsum("...i,ij,...j", r, KERNEL_CURVATURE, r))
    return total


def _gaussian_multiplier(box: tuple[int, int]) -> np.ndarray:
    """The rfft2 of _periodic_gaussian on the box: its Fourier transform summed over the aliases."""
    covariance = np.linalg.inv(KERNEL_CURVATURE)
    reach = KERNEL_REACH / np.sqrt(np.linalg.eigvalsh(covariance)[0])
    aliases = np.arange(-(n := math.ceil(reach * PIXEL / (2 * np.pi)) + 1), n + 1)
    index = np.stack(
        np.meshgrid(np.arange(box[0]), np.arange(box[1] // 2 + 1), indexing="ij"), -1
    )
    total = np.zeros(index.shape[:-1])
    for alias in itertools.product(aliases, aliases):
        k = 2 * np.pi / PIXEL * (index / box + np.array(alias))
        total += np.exp(-0.5 * np.einsum("...i,ij,...j", k, covariance, k))
    return total * 2 * np.pi * np.sqrt(np.linalg.det(covariance)) / PIXEL**2


def _form_mask(kind: str, side: int) -> np.ndarray:
    """The mask [side, FORM_COLUMNS]: all pixels, or FORM_ROWS of the rows but one dark inside."""
    mask = np.zeros((side, FORM_COLUMNS))
    if kind == "all":
        mask[:] = 1.0
    else:
        first, rows = side // FORM_SKIP, max(1, math.ceil(FORM_ROWS[kind] * side))
        for x in range(first, first + rows):
            mask[x, FORM_START + x % FORM_SKEW : FORM_END] = 1.0
        if rows > 2:  # so that the first and the last stay lit
            mask[first + 1] = 0.0
    return mask


def _form_error(side: int, kind: str) -> float:
    """Largest error of slab_apply's convolution of point sources against the closed form."""
    box, rng = (side, FORM_COLUMNS), np.random.default_rng(SEED + side)
    mask, g = _form_mask(kind, side), FORM_COMPONENTS
    pixels = np.argwhere(mask)
    sources = rng.choice(len(pixels), min(FORM_SOURCES, len(pixels)), replace=False)
    y = np.zeros((g, len(pixels)))
    y[:, sources] = rng.standard_normal((g, len(sources)))
    kernel = _periodic_gaussian(pixels[:, None] - pixels[sources], box)
    expected = y[:, sources] @ kernel.T
    slab_id = native.slab_create(
        mask, _gaussian_multiplier(box), FORM_RATE, np.array([0.0, 1.0]),
        np.zeros((2, 1, g, g)), np.zeros((1, g, g)), (1, 1), (0, 0),
    )  # fmt: skip
    try:
        native.slab_prepare(slab_id, 0.0, np.zeros((1, 1)))
        out, _ = native.slab_apply(slab_id, 0, y)
    finally:
        native.slab_destroy(slab_id)
    return np.max(np.abs(y - out - expected)) / np.max(np.abs(expected))


@pytest.mark.parametrize("baseline", [False, True], ids=["dispatched", "baseline"])
@pytest.mark.parametrize("kind", ["all", *FORM_ROWS])
def test_convolution_of_points_is_the_periodic_gaussian(kind, baseline, monkeypatch):
    """G * of point sources is the sum of the kernels at their distance, on a box of any side."""
    if baseline:
        monkeypatch.setenv(BASELINE_ENV, BASELINE_ON)
    else:
        monkeypatch.delenv(BASELINE_ENV, raising=False)
    errors = {side: _form_error(side, kind) for side in FORM_SIDES}
    assert max(errors.values()) <= FORM_ATOL, max(errors, key=errors.get)


def test_two_slabs_alive():
    # Interleaved applies of two live slabs of different boxes each match their own medium.
    cases = (synthetic_case(), _plane_case(64, ODD_WIDTH))
    slab_ids = [_create(case) for case in cases]
    try:
        for slab_id, case in zip(slab_ids, cases, strict=True):
            native.slab_prepare(slab_id, float(case["tau"]), case["intensity"])
        for velocity in (0, 1):
            for slab_id, case in zip(slab_ids, cases, strict=True):
                y = np.asarray(case["rhs"][velocity])
                assert _relative_error(slab_id, case, velocity, y) <= RTOL
    finally:
        for slab_id in slab_ids:
            native.slab_destroy(slab_id)


def test_pack_round_trip():
    case = synthetic_case()
    mask = np.asarray(case["mask"])
    field = np.asarray(case["rhs"])
    packed = native.pack(mask, field)
    assert packed.shape == (SYNTHETIC_CLASSES, SYNTHETIC_GROUND, int(mask.sum()))
    np.testing.assert_array_equal(native.unpack(mask, packed), field)


def _medium_struct(case, **changes):
    """ak_slab_medium of the synthetic case with fields replaced; the arrays it points to."""
    arrays = [
        np.ascontiguousarray(case[k], dtype=np.float64)
        for k in ("mask", "multiplier", "intensities", "nodes", "outside")
    ]
    fields = {
        "box_x": SYNTHETIC_BOX[0], "box_y": SYNTHETIC_BOX[1], "window_x": case["window_shape"][0],
        "window_y": case["window_shape"][1], "offset_x": case["offset"][0], "offset_y": case["offset"][1],
        "n_velocity": SYNTHETIC_CLASSES, "n_ground": SYNTHETIC_GROUND, "n_nodes": SYNTHETIC_NODES, "n_defect_nodes": 1, "rate": case["rate"],
        **{k: a.ctypes.data for k, a in zip(("mask", "multiplier", "nodes", "generator", "outside"), arrays, strict=True)},
    }  # fmt: skip
    return native._SlabMedium(**{**fields, **changes}), arrays


def _raw_create(medium) -> int:
    out = ctypes.c_int64(-1)
    return int(
        native._load().ak_slab_create(ctypes.pointer(medium), ctypes.pointer(out))
    )


def _raw_apply(
    slab_id,
    y_address,
    memory=native.AK_HOST,
    precision=native.PRECISIONS["float64"],
    velocity=0,
) -> int:
    context = native._Context(None, memory, 1, precision, 0.0)
    out = np.empty((SYNTHETIC_GROUND, RAW_OUT_PIXELS))
    return int(
        native._load().ak_slab_apply(
            slab_id, ctypes.pointer(context), velocity, y_address, out.ctypes.data, None
        )
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"offset_x": SYNTHETIC_BOX[0] - 1},  # window past the box
        {"n_nodes": 1},  # no interval to interpolate
        {"n_ground": 33},  # above MAX_GROUND (native/cpu/slab.h)
        {"box_y": 0},
        {"block": -1},
        {"block": 1},  # a coarse block needs a convolution
    ],
)
def test_create_rejects_shapes(changes):
    medium, _arrays = _medium_struct(synthetic_case(), **changes)
    assert _raw_create(medium) == _status("AK_E_SHAPE")


def test_create_rejects_a_block_past_the_first_leaf():
    """The coarse block's G is the convolution's first diagonal block: one pixel more is AK_E_SHAPE."""
    table = slab_table()
    grid = radial_grid(BLOCK_LEAF_POINTS, BLOCK_LEAF_EXTENT)
    medium = nonlocal_medium(grid, table, default_transport(table))
    geometry = slab_module._slab_geometry(medium)
    leaf = geometry["convolution"].diagonal.shape[-1]
    assert leaf < np.count_nonzero(medium.mask)
    arguments = {
        "rate": medium.transport.rate, "nodes": table.intensities, "generator": table.generator,
        "outside": medium.outside, **geometry,
    }  # fmt: skip
    native.slab_destroy(native.slab_create(**{**arguments, "block": leaf}))
    with pytest.raises(RuntimeError, match="AK_E_SHAPE"):
        native.slab_create(**{**arguments, "block": leaf + 1})


def test_create_rejects_split_mask_row():
    case = dict(synthetic_case())
    mask = np.asarray(case["mask"]).copy()
    mask[3, 5] = 0.0  # row 3 is full: now two runs
    with pytest.raises(RuntimeError, match="AK_E_SHAPE"):
        _create({**case, "mask": mask})


def test_create_rejects_null_and_misaligned_pointers():
    medium, _arrays = _medium_struct(synthetic_case(), outside=None)
    assert _raw_create(medium) == _status("AK_E_ARG")
    out = ctypes.c_int64(-1)
    assert native._load().ak_slab_create(None, ctypes.pointer(out)) == _status(
        "AK_E_ARG"
    )
    medium, _arrays = _medium_struct(synthetic_case())
    medium.mask += ALIGN_OFFSET
    assert _raw_create(medium) == _status("AK_E_ALIGN")


# Metal and CUDA take a convolution (a radial slab, tests/test_slab_metal.py and
# tests/test_slab_cuda.py), not a weight without one.
@pytest.mark.parametrize(
    ("library", "field"),
    [
        pytest.param(metal, "weight", marks=needs_metal),
        pytest.param(cuda, "weight", marks=needs_cuda),
    ],
)
def test_gpu_libraries_refuse_a_weight_alone(library, field):
    case = synthetic_case()
    mask = np.ascontiguousarray(
        case["mask"], dtype=np.float64
    )  # its address is never read
    medium, _arrays = _medium_struct(case, **{field: mask.ctypes.data})
    out = ctypes.c_int64(-1)
    status = library._library().ak_slab_create(
        ctypes.pointer(medium), ctypes.pointer(out)
    )
    assert int(status) == _status("AK_E_ARG")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"multiplier": None}, "need multiplier"),
        (
            {"convolution": HierarchicalMatrix(np.zeros((1, 3, 3)), (), (), 3)},
            "need a convolution",
        ),
        ({"weight": np.zeros((3, 3))}, "need weight of mask"),
    ],
)
def test_create_rejects_convolution_and_weight_shapes(changes, message):
    case = synthetic_case()
    multiplier = changes.get("multiplier", np.asarray(case["multiplier"]))
    keywords = {k: v for k, v in changes.items() if k != "multiplier"}
    with pytest.raises(ValueError, match=message):
        native.slab_create(
            np.asarray(case["mask"]), multiplier, case["rate"],
            np.asarray(case["intensities"]), np.asarray(case["nodes"]), np.asarray(case["outside"]),
            case["window_shape"], case["offset"], **keywords,
        )  # fmt: skip


def test_create_rejects_inconsistent_convolution_blocks():
    """One level needs two diagonal blocks; the C++ side sizes its read from levels, leaf and ranks alone."""
    mask = np.ones((1, 3))
    convolution = HierarchicalMatrix(
        np.zeros((1, 3, 3)), (np.zeros((1, 2, 2, 1)),), (np.zeros((1, 2, 1, 2)),), 3
    )
    with pytest.raises(ValueError, match="need a convolution"):
        native.slab_create(
            mask, None, 1.0, np.array([0.0, 1.0]), np.zeros((2, 1, 2, 2)), np.zeros((1, 2, 2)),
            mask.shape, (0, 0), convolution=convolution, weight=np.ones(mask.shape),
        )  # fmt: skip


@pytest.mark.parametrize(
    "slab", [pytest.param(synthetic_case, id="synthetic")], indirect=True
)
def test_apply_rejects_arguments(slab):
    slab_id, case = slab
    y = np.zeros((SYNTHETIC_GROUND, int(np.asarray(case["mask"]).sum()) + 1))
    assert _raw_apply(slab_id, None) == _status("AK_E_ARG")
    assert _raw_apply(slab_id, y.ctypes.data + ALIGN_OFFSET) == _status("AK_E_ALIGN")
    assert _raw_apply(slab_id, y.ctypes.data, memory=AK_DEVICE) == _status(
        "AK_E_DEVICE"
    )
    assert _raw_apply(slab_id, y.ctypes.data, precision=AK_F32) == _status("AK_E_SHAPE")
    assert _raw_apply(slab_id, y.ctypes.data, velocity=SYNTHETIC_CLASSES) == _status(
        "AK_E_SHAPE"
    )
    with pytest.raises(ValueError, match="packed must be"):
        native.slab_apply(slab_id, 0, y)


def _misaligned(a: np.ndarray) -> np.ndarray:
    """A C-contiguous copy of a whose data is ALIGN_OFFSET bytes off the ABI's alignment."""
    buffer = np.empty(a.nbytes + ALIGN_OFFSET, dtype=np.uint8)
    view = np.frombuffer(buffer, dtype=np.float64, count=a.size, offset=ALIGN_OFFSET)
    view = view.reshape(a.shape)
    view[...] = a
    assert not view.flags.aligned
    return view


@pytest.mark.parametrize(
    "slab", [pytest.param(synthetic_case, id="synthetic")], indirect=True
)
def test_wrappers_align_misaligned_views(slab):
    # The wrappers copy an unaligned array (np.require "A") instead of passing it on: AK_E_ALIGN.
    slab_id, case = slab
    packed = native.pack(np.asarray(case["mask"]), np.asarray(case["rhs"][0]))
    expected, _ = native.slab_apply(slab_id, 0, packed)
    native.slab_prepare(slab_id, float(case["tau"]), _misaligned(case["intensity"]))
    out, _ = native.slab_apply(slab_id, 0, _misaligned(packed))
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize(
    "slab", [pytest.param(synthetic_case, id="synthetic")], indirect=True
)
def test_apply_out_may_alias_y(slab):
    # backend.h ak_slab_apply: out may alias y, the passes read y before writing out.
    slab_id, case = slab
    y = native.pack(np.asarray(case["mask"]), np.asarray(case["rhs"][1]))
    expected, _ = native.slab_apply(slab_id, 1, y)
    context = native._Context(
        None, native.AK_HOST, native.N_THREADS, native.PRECISIONS["float64"], 0.0
    )
    native._apply_slab(context, slab_id, 1, y.ctypes.data, y.ctypes.data)
    np.testing.assert_array_equal(y, expected)


def _apply_rounds(slab_id: int, packed: np.ndarray) -> list[np.ndarray]:
    """LOCK_ROUNDS slab_apply of packed on every class in turn."""
    classes = native.slab_shape(slab_id).n_velocity
    return [
        native.slab_apply(slab_id, k % classes, packed)[0] for k in range(LOCK_ROUNDS)
    ]


def test_concurrent_applies_on_one_slab_are_serialised():
    # Two Python threads apply one slab at once; its lock (backend.h) runs one apply at a time on
    # the shared scratch, so every result is bitwise the sequential one.
    case = _plane_case(64, ODD_WIDTH)
    slab_id = _create(case)
    try:
        native.slab_prepare(slab_id, float(case["tau"]), case["intensity"])
        packed = native.pack(np.asarray(case["mask"]), np.asarray(case["rhs"][0]))
        expected = _apply_rounds(slab_id, packed)
        with ThreadPoolExecutor(CALLERS) as pool:
            results = list(
                pool.map(_apply_rounds, [slab_id] * CALLERS, [packed] * CALLERS)
            )
        for result in results:
            for out, reference in zip(result, expected, strict=True):
                np.testing.assert_array_equal(out, reference)
    finally:
        native.slab_destroy(slab_id)


def test_apply_before_prepare_and_after_destroy():
    case = synthetic_case()
    slab_id = _create(case)
    packed = native.pack(np.asarray(case["mask"]), np.asarray(case["rhs"][0]))
    with pytest.raises(RuntimeError, match="AK_E_PLAN"):
        native.slab_apply(slab_id, 0, packed)
    assert native.slab_destroy(slab_id) == native.AK_OK
    assert native.slab_destroy(slab_id) == _status("AK_E_PLAN")
    assert _raw_apply(slab_id, packed.ctypes.data) == _status("AK_E_PLAN")


def test_create_rejects_mismatched_arrays():
    case = synthetic_case()
    with pytest.raises(ValueError, match="multiplier"):
        _create({**case, "multiplier": np.ones(SYNTHETIC_BOX)})
    # g x h blocks with h != g: native would read g^2 doubles of each g x h block
    with pytest.raises(ValueError, match="generator"):
        _create({**case, "nodes": np.ones((3, 2, 4, 2)), "outside": np.ones((2, 4, 2))})


@pytest.mark.parametrize(
    "intensities",
    [
        (1.0, 2.0, 10.0, 100.0),  # first node not 0
        (0.0, 10.0, 10.0, 100.0),  # repeated node
        (0.0, 10.0, 1.0, 100.0),  # decreasing
        (0.0, 1.0, np.nan, 100.0),
        (0.0, 1.0, 10.0, np.inf),
    ],
    ids=["first", "repeated", "decreasing", "nan", "inf"],
)
def test_create_rejects_bad_nodes(intensities):
    case = synthetic_case()
    with pytest.raises(RuntimeError, match="AK_E_SHAPE"):
        _create({**case, "intensities": np.array(intensities)})
    with pytest.raises(ValueError, match="nodes"):
        _create({**case, "intensities": np.array(intensities)[:-1]})


def test_node_lookup_matches_interpolation_weights():
    """The operator of a prepared slab is the one of pumping.interpolation_weights, not the weights.

    Covers I = 0, -0.0, the first (linear) interval, every node, a log interval, the last node,
    above it, negative I and -inf (as 0), +inf (the last node) and NaN (A M y all NaN), on
    tables of 2, 3 and 4 nodes; the small case's random window covers every interval.
    """
    case = synthetic_case()
    window = np.array(LOOKUP_INTENSITIES).reshape(case["window_shape"])
    rng = np.random.default_rng(SEED)
    mask = np.asarray(case["mask"])
    for count in LOOKUP_NODE_COUNTS:
        short = {
            **case,
            "intensities": np.asarray(case["intensities"])[:count],
            "nodes": np.asarray(case["nodes"])[:count],
        }
        slab_id = _create(short)
        try:
            for intensity in (
                np.where(np.isnan(window), 0.0, window),
                case["intensity"],
            ):
                native.slab_prepare(slab_id, float(case["tau"]), intensity)
                reference = _with_lookup({**short, "intensity": intensity})
                for velocity in range(len(case["outside"])):
                    y = rng.standard_normal(case["rhs"].shape[1:]) * mask
                    assert _relative_error(slab_id, reference, velocity, y) <= RTOL
            native.slab_prepare(slab_id, float(case["tau"]), window)
            out, _ = native.slab_apply(slab_id, 0, native.pack(mask, y))
            assert np.isnan(out).all()
        finally:
            native.slab_destroy(slab_id)


@pytest.mark.parametrize(
    ("n_defect", "defect_nodes", "status"),
    [
        (0, None, "AK_E_SHAPE"),  # no axis at all, not "two axes"
        (2, None, "AK_E_ARG"),  # nodes read but null
        (2, (0.0, 0.0), "AK_E_SHAPE"),  # not increasing
        (2, (1.0, 2.0), "AK_E_SHAPE"),  # does not start at 0
        (2, (0.0, math.nan), "AK_E_SHAPE"),
    ],
)
def test_create_rejects_bad_defect_axis(n_defect, defect_nodes, status):
    nodes = None if defect_nodes is None else np.array(defect_nodes)
    medium, _arrays = _medium_struct(
        synthetic_case(),
        n_defect_nodes=n_defect,
        defect_nodes=None if nodes is None else nodes.ctypes.data,
    )
    assert _raw_create(medium) == _status(status)


def test_solve_rejects_no_readout():
    """n_readouts < 1 is a solve argument (ak_slab_problem), not a medium field: AK_E_ARG."""
    case = synthetic_case()
    slab_id = _create(case)
    try:
        dummy = np.zeros(SYNTHETIC_GROUND)
        problem = native._SlabProblem(
            *(dummy.ctypes.data,) * 4, 1e-6, 1, 1, 0  # intensity..trace, tol, restart, max_restarts, n_readouts
        )  # fmt: skip
        context = native._Context(
            None, native.AK_HOST, 1, native.PRECISIONS["float64"], 0.0
        )
        status = native._load().ak_slab_solve(
            slab_id, ctypes.pointer(context), ctypes.pointer(problem),
            None, dummy.ctypes.data, dummy.ctypes.data, ctypes.pointer(native._SlabReport()),
        )  # fmt: skip
        assert status == _status("AK_E_ARG")
    finally:
        native.slab_destroy(slab_id)


def test_two_axis_operator_is_pumping_interpolate_grid():
    """The two-axis slab's operator is that of interpolate_grid of the node generators and inverses."""
    case = two_axis_case()
    mask = np.asarray(case["mask"])
    (wx, wy), (ox, oy) = case["window_shape"], case["offset"]
    lit = mask[ox : ox + wx, oy : oy + wy] > 0
    assert (
        case["intensity"][1][lit] > DEFECT_NODES[-1]
    ).any()  # a clamped pixel in the cell is covered
    reference = _with_lookup(case)
    rng = np.random.default_rng(SEED)
    slab_id = _create(case)
    try:
        native.slab_prepare(slab_id, float(case["tau"]), case["intensity"])
        for velocity in range(len(case["outside"])):
            y = rng.standard_normal(case["rhs"].shape[1:]) * mask
            assert _relative_error(slab_id, reference, velocity, y) <= RTOL
    finally:
        native.slab_destroy(slab_id)
