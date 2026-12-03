"""Native tier-2 plane slab operator (ak_slab_*) against the JAX operator of nonlocal_chi.

The reference is nonlocal_chi._preconditioned (A M y) for one class, with M built as the native
kernel builds it: (1 - tau S_k)^-1 at the table nodes, interpolated per pixel like S.
"""

import ctypes
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import native
from alkalichi.ballistic import _rfft_convolve, plane_grid
from alkalichi.nonlocal_chi import (
    CELL_RADIUS,
    _move_grid_last,
    _operator,
    _pixel_inverse,
    _preconditioned,
    _slab_data,
    default_transport,
    nonlocal_medium,
)
from alkalichi.pumping import (
    build_pumping_table,
    interpolate_rows,
    interpolation_weights,
)
from jax import tree_util

pytestmark = pytest.mark.skipif(
    not native.available(), reason="native extension not built"
)

TEMPERATURE = 423.15  # K; owner regime, 150 C (tests/test_nonlocal_chi.py)
DETUNING = -2e9  # Hz from F=2 -> F'=3 (tests/test_nonlocal_chi.py)
WAIST = 2.23e-3  # m; owner beam
POWER = 5.0  # W; owner working point
WINDOW_WIDTH = 12e-3  # m; plane window of tests/test_nonlocal_chi.py:335, box 150^2 at 64, 300^2 at 128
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
ALIGN_OFFSET = 4  # bytes; a pointer off the ABI's 8-byte alignment
SMALL_BOX = (9, 12)  # synthetic box: non-square, even and odd sides
SMALL_WINDOW = ((4, 5), (2, 6))  # window shape and offset in it, off-centre
LOOKUP_INTENSITIES = (
    0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 31.6, 50.0, 99.999, 100.0, 100.001, 1e3, 1e300,
    -1.0, -1e-300, 1e-300, 0.999999, 1.000001, 9.99999,
)  # fmt: skip
# W/m^2: 20 = the 4 x 5 small window; on its nodes 0, 1, 10, 100: I = 0, the first interval, every
# node, the log intervals, past the last node, and negative I (read as 0)
LOOKUP_ATOL = 1e-15  # weight vs interpolation_weights (libm vs XLA log); measured 2.2e-16, 2 ulp, on 512^2 uniform I (M3 Max)
# g = 3 runs the pixel kernels' generic path (G = 0 of with_ground, native/cpu/slab_pixel.h)
SMALL_CLASSES, SMALL_GROUND, SMALL_NODES = 2, 3, 4  # synthetic table


def _status(name: str) -> int:
    return native.AK_STATUS_NAMES.index(name)


def _gaussian(radius, power, waist):
    return 2 * power / (math.pi * waist**2) * np.exp(-2 * radius**2 / waist**2)


@functools.cache
def _table():
    return build_pumping_table(TEMPERATURE, DETUNING)


def _reference(y, case, velocity):
    """A M y of one class, M interpolated from the node inverses; y (g, *box) -> (g, *box)."""
    v = slice(velocity, velocity + 1)
    outside = case["outside"][v]
    return np.asarray(
        _preconditioned(
            jnp.asarray(y)[None], case["preconditioner"][v], _pixel_inverse(outside, case["tau"]),
            case["window_shape"], case["offset"], convolve=case["convolve"], mask=case["mask"],
            generator=case["generator"][v], outside=outside, rate=case["rate"],
        )[0]
    )  # fmt: skip


def _preconditioner(nodes, generator, intensity, tau):
    """(1 - tau S_k)^-1 at every node, interpolated per window pixel: (V, g, g, *window)."""
    index, weight = interpolation_weights(nodes, intensity)
    node_inverse = jax.vmap(_pixel_inverse, in_axes=(0, None))(generator, tau)
    return (
        _move_grid_last(interpolate_rows(node_inverse, index, weight), 2),
        index,
        weight,
    )


@functools.cache
def _plane_case(window: int, width: float, outside_node: int | None = None) -> dict:
    """Production table, plane grid and 5 W Gaussian beam, as test_nonlocal_chi.py:335.

    outside_node replaces S0 (the dark node) by the table's S at that node.
    """
    table = _table()
    transport = default_transport(table)
    x = (np.arange(window) - (window - 1) / 2) * (width / window)
    medium = nonlocal_medium(plane_grid(x, x, CELL_RADIUS), table, transport)
    grid = medium.grid
    shapes = (grid.window_shape(), tuple(grid.box_shape), tuple(grid.offset))
    intensity = jnp.asarray(_gaussian(np.hypot(x[:, None], x[None, :]), POWER, WAIST))
    nodes, generator = jnp.asarray(table.intensities), jnp.asarray(table.generator)
    pixel_generator, _, _, rhs, tau = _slab_data(
        intensity, nodes, generator, jnp.asarray(table.readout), jnp.asarray(table.trace),
        jnp.asarray(table.thermal), medium.convolve, medium.mask, medium.weight, *shapes,
    )  # fmt: skip
    preconditioner, index, weight = _preconditioner(nodes, generator, intensity, tau)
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


@functools.cache
def _small_case() -> dict:
    """Synthetic medium: non-square box, empty and full rows, window partly off the mask, random S0."""
    rng = np.random.default_rng(SEED)
    box_x, box_y = SMALL_BOX
    (window_shape, offset) = SMALL_WINDOW
    mask = np.zeros(SMALL_BOX)
    for x, (start, end) in enumerate(
        [(0, 0), (3, 8), (1, 11), (0, 12), (0, 12), (2, 10), (4, 9), (5, 6), (0, 0)]
    ):
        mask[x, start:end] = 1.0
    shape = (SMALL_CLASSES, SMALL_GROUND, SMALL_GROUND)
    nodes_s = -rng.uniform(0.0, 2.0, (SMALL_NODES, *shape))
    outside = -rng.uniform(0.0, 2.0, shape)
    multiplier = rng.uniform(0.1, 1.0, (box_x, box_y // 2 + 1))
    nodes = np.array([0.0, 1.0, 10.0, 100.0])  # W/m^2
    intensity = jnp.asarray(rng.uniform(0.0, 120.0, window_shape))
    tau, rate = 0.3, 0.7  # s, s^-1
    index, weight = interpolation_weights(nodes, intensity)
    generator = _move_grid_last(
        interpolate_rows(jnp.asarray(nodes_s), index, weight), 2
    )
    preconditioner, _, _ = _preconditioner(nodes, jnp.asarray(nodes_s), intensity, tau)
    return {
        "window_shape": window_shape, "offset": offset, "mask": jnp.asarray(mask),
        "convolve": tree_util.Partial(_rfft_convolve, multiplier=jnp.asarray(multiplier)),
        "multiplier": multiplier, "rate": rate, "nodes": nodes_s, "outside": jnp.asarray(outside),
        "generator": generator, "preconditioner": preconditioner, "tau": tau, "intensities": nodes,
        "intensity": np.asarray(intensity), "index": index, "weight": weight,
        "rhs": jnp.asarray(rng.standard_normal((SMALL_CLASSES, SMALL_GROUND, *SMALL_BOX)) * mask),
    }  # fmt: skip


def _create(case) -> int:
    return native.slab_create(
        np.asarray(case["mask"]), np.asarray(case["multiplier"]), case["rate"],
        np.asarray(case["intensities"]), np.asarray(case["nodes"]), np.asarray(case["outside"]),
        case["window_shape"], case["offset"],
    )  # fmt: skip


@pytest.fixture
def slab(request):
    """A prepared slab of request.param's case, destroyed after the test."""
    case = request.param()
    slab_id = _create(case)
    native.slab_prepare(slab_id, float(case["tau"]), case["intensity"])
    yield slab_id, case
    native.slab_destroy(slab_id)


def _classes(case) -> list[int]:
    """The first and last class, and those with the largest and least pumping at the top node."""
    pumping = np.linalg.norm(
        np.asarray(case["nodes"])[-1] - np.asarray(case["outside"]), axis=(1, 2)
    )
    return sorted(
        {0, len(pumping) - 1, int(np.argmax(pumping)), int(np.argmin(pumping))}
    )


def _relative_error(slab_id, case, velocity, y, n_threads=native.N_THREADS) -> float:
    mask = np.asarray(case["mask"])
    out, _ = native.slab_apply(slab_id, velocity, native.pack(mask, y), n_threads)
    reference = _reference(y, case, velocity)
    return float(
        np.linalg.norm(native.unpack(mask, out) - reference) / np.linalg.norm(reference)
    )


PLANE_CASES = [
    pytest.param(functools.partial(_plane_case, 64, WINDOW_WIDTH), id="64-box150"),
    pytest.param(functools.partial(_plane_case, 128, WINDOW_WIDTH), id="128-box300"),
    pytest.param(functools.partial(_plane_case, 64, ODD_WIDTH), id="64-box125"),
    pytest.param(
        functools.partial(_plane_case, 64, WINDOW_WIDTH, OUTSIDE_NODE),
        id="64-box150-lit-S0",
    ),
    pytest.param(_small_case, id="synthetic-9x12"),
]


@pytest.mark.parametrize("slab", PLANE_CASES, indirect=True)
def test_native_operator_matches_jax(slab):
    # Random y on the mask (the convolution is ~3 % of A M y) and the smooth rhs (it dominates).
    slab_id, case = slab
    mask = np.asarray(case["mask"])
    rng = np.random.default_rng(SEED)
    for velocity in _classes(case):
        random = rng.standard_normal(np.asarray(case["rhs"]).shape[1:]) * mask
        smooth = np.asarray(case["rhs"][velocity])
        for y in (random, smooth):
            assert _relative_error(slab_id, case, velocity, y) <= RTOL


@pytest.mark.parametrize(
    "slab",
    [
        pytest.param(_small_case, id="synthetic"),
        pytest.param(functools.partial(_plane_case, 64, ODD_WIDTH), id="64-box125"),
    ],
    indirect=True,
)
def test_thread_counts_agree(slab):
    # Every pixel and band is computed by one thread in a fixed order: results are bitwise equal,
    # and a count above the pool's is clamped to it (10_000 > the 125 rows and 63 bands on the
    # 125^2 box: unclamped, the threads past the pool's would index past the scratch slots).
    slab_id, case = slab
    mask = np.asarray(case["mask"])
    packed = native.pack(mask, np.asarray(case["rhs"][0]))
    counts = (1, 3, native.N_THREADS, 0, 10_000)
    outputs = [native.slab_apply(slab_id, 0, packed, n)[0] for n in counts]
    for out in outputs[1:]:
        np.testing.assert_array_equal(out, outputs[0])


def test_prepare_replaces_tau_and_map():
    # A second prepare overwrites the first's dwell time, node map and inverses; tau = 0 gives
    # M = 1, the closed form A M y = A y.
    case = _small_case()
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


def test_two_slabs_alive():
    # Interleaved applies of two live slabs of different boxes each match their own medium.
    cases = (_small_case(), _plane_case(64, ODD_WIDTH))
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
    case = _small_case()
    mask = np.asarray(case["mask"])
    field = np.asarray(case["rhs"])
    packed = native.pack(mask, field)
    assert packed.shape == (SMALL_CLASSES, SMALL_GROUND, int(mask.sum()))
    np.testing.assert_array_equal(native.unpack(mask, packed), field)


def _medium_struct(case, **changes):
    """ak_slab_medium of the synthetic case with fields replaced; the arrays it points to."""
    arrays = [
        np.ascontiguousarray(case[k], dtype=np.float64)
        for k in ("mask", "multiplier", "intensities", "nodes", "outside")
    ]
    fields = {
        "box_x": SMALL_BOX[0], "box_y": SMALL_BOX[1], "window_x": case["window_shape"][0],
        "window_y": case["window_shape"][1], "offset_x": case["offset"][0], "offset_y": case["offset"][1],
        "n_velocity": SMALL_CLASSES, "n_ground": SMALL_GROUND, "n_nodes": SMALL_NODES, "rate": case["rate"],
        **{k: a.ctypes.data for k, a in zip(("mask", "multiplier", "nodes", "generator", "outside"), arrays, strict=True)},
    }  # fmt: skip
    return native._SlabMedium(**{**fields, **changes}), arrays


def _raw_create(medium) -> int:
    out = ctypes.c_int64(-1)
    return int(
        native._load().ak_slab_create(ctypes.pointer(medium), ctypes.pointer(out))
    )


def _raw_apply(
    slab_id, y_address, memory=native.AK_HOST, precision=0, velocity=0
) -> int:
    context = native._Context(None, memory, 1, precision, 0.0)
    out = np.empty((SMALL_GROUND, 64))
    return int(
        native._load().ak_slab_apply(
            slab_id, ctypes.pointer(context), velocity, y_address, out.ctypes.data, None
        )
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"offset_x": SMALL_BOX[0] - 1},  # window past the box
        {"n_nodes": 1},  # no interval to interpolate
        {"n_ground": 33},  # above MAX_GROUND (native/cpu/slab.h)
        {"box_y": 0},
    ],
)
def test_create_rejects_shapes(changes):
    medium, _arrays = _medium_struct(_small_case(), **changes)
    assert _raw_create(medium) == _status("AK_E_SHAPE")


def test_create_rejects_split_mask_row():
    case = dict(_small_case())
    mask = np.asarray(case["mask"]).copy()
    mask[3, 5] = 0.0  # row 3 is full: now two runs
    with pytest.raises(RuntimeError, match="AK_E_SHAPE"):
        _create({**case, "mask": mask})


def test_create_rejects_null_and_misaligned_pointers():
    medium, _arrays = _medium_struct(_small_case(), outside=None)
    assert _raw_create(medium) == _status("AK_E_ARG")
    out = ctypes.c_int64(-1)
    assert native._load().ak_slab_create(None, ctypes.pointer(out)) == _status(
        "AK_E_ARG"
    )
    medium, _arrays = _medium_struct(_small_case())
    medium.mask += ALIGN_OFFSET
    assert _raw_create(medium) == _status("AK_E_ALIGN")


@pytest.mark.parametrize(
    "slab", [pytest.param(_small_case, id="synthetic")], indirect=True
)
def test_apply_rejects_arguments(slab):
    slab_id, case = slab
    y = np.zeros((SMALL_GROUND, int(np.asarray(case["mask"]).sum()) + 1))
    assert _raw_apply(slab_id, None) == _status("AK_E_ARG")
    assert _raw_apply(slab_id, y.ctypes.data + ALIGN_OFFSET) == _status("AK_E_ALIGN")
    assert _raw_apply(slab_id, y.ctypes.data, memory=AK_DEVICE) == _status(
        "AK_E_DEVICE"
    )
    assert _raw_apply(slab_id, y.ctypes.data, precision=AK_F32) == _status("AK_E_SHAPE")
    assert _raw_apply(slab_id, y.ctypes.data, velocity=SMALL_CLASSES) == _status(
        "AK_E_SHAPE"
    )
    with pytest.raises(ValueError, match="packed must be"):
        native.slab_apply(slab_id, 0, y)


def test_apply_before_prepare_and_after_destroy():
    case = _small_case()
    slab_id = _create(case)
    packed = native.pack(np.asarray(case["mask"]), np.asarray(case["rhs"][0]))
    with pytest.raises(RuntimeError, match="AK_E_PLAN"):
        native.slab_apply(slab_id, 0, packed)
    assert native.slab_destroy(slab_id) == native.AK_OK
    assert native.slab_destroy(slab_id) == _status("AK_E_PLAN")
    assert _raw_apply(slab_id, packed.ctypes.data) == _status("AK_E_PLAN")


def test_create_rejects_mismatched_arrays():
    case = _small_case()
    with pytest.raises(ValueError, match="multiplier"):
        _create({**case, "multiplier": np.ones(SMALL_BOX)})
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
    case = _small_case()
    with pytest.raises(RuntimeError, match="AK_E_SHAPE"):
        _create({**case, "intensities": np.array(intensities)})
    with pytest.raises(ValueError, match="nodes"):
        _create({**case, "intensities": np.array(intensities)[:-1]})


def test_node_lookup_matches_interpolation_weights():
    """ak_slab_prepare's lookup is pumping.interpolation_weights: the same index, weight to rounding.

    Covers I = 0, the first (linear) interval, every node, a log interval, the last node, above it
    and negative I (as 0); the small case's random window covers every interval.
    """
    case = _small_case()
    nodes = np.asarray(case["intensities"])
    window = np.array(LOOKUP_INTENSITIES).reshape(case["window_shape"])
    slab_id = _create(case)
    try:
        with pytest.raises(RuntimeError, match="AK_E_PLAN"):
            native.slab_interpolation(slab_id)
        for intensity in (window, case["intensity"]):
            native.slab_prepare(slab_id, float(case["tau"]), intensity)
            index, weight = native.slab_interpolation(slab_id)
            expected_index, expected_weight = interpolation_weights(nodes, intensity)
            np.testing.assert_array_equal(index, expected_index)
            np.testing.assert_allclose(
                weight, expected_weight, rtol=0, atol=LOOKUP_ATOL
            )
    finally:
        native.slab_destroy(slab_id)
