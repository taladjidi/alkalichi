"""chi_maps with undersampling: the two-beam solve on a coarser grid, chi read out on the window."""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import cuda
from alkalichi.ballistic import plane_grid, radial_grid
from alkalichi.constants import CELL_RADIUS
from alkalichi.fine_grid import _fine_runs, _restricted
from alkalichi.nonlocal_chi import (
    SOLVE_TOLERANCE,
    chi_maps,
    two_beam_medium,
)
from alkalichi.pumping import TWO_BEAM_LINES, build_two_beam_table
from alkalichi.slab import (
    SLAB_LIBRARIES,
    Transport,
    _intensity_sum,
    _packed,
    _slab,
    _slab_tables,
)
from conftest import (
    CHI_SLACK,
    DEFECT_DETUNING,
    FLUID_DETUNING,
    LOCAL_RATE,
    OWNER_TEMPERATURE as TEMPERATURE,
    contrast_error,
    needs_cuda,
    needs_metal,
    needs_native,
)

FLUID_NODES = (1e3, 1e6)  # W/m^2; 25 fluid nodes
DEFECT_NODES = (1e3, 1e5)  # W/m^2; 17 defect nodes, so that a swapped axis cannot pass
POINTS_PER_DECADE = 8  # table nodes a decade: the rows' kinks at the nodes stay below the resolved test's error; at 1 a decade they alone make 1.6e-3 (D2, f = 2)
N_VELOCITY = 3  # Doppler nodes; the readout's scheme holds at any count
FACTORS = (2, 4)  # undersampling of the tests
WINDOW = 32  # window pixels per side
FLUID = (5e5, 0.8e-3)  # W/m^2, m; peak and 1/e^2 radius of the fluid beam
DEFECT = (
    5e4,
    0.3e-3,
    0.4e-3,
)  # W/m^2, m, m; peak, 1/e^2 radius and x offset of the defect
INNER_SPACING = 62.5e-6  # m; window inside the cell, centred
WALL_START = (
    6e-3  # m; first x and y of the window across the wall (to 6 + 32 x 0.25 mm = 14 mm)
)
WALL_SPACING = 0.25e-3  # m
WALL_BEAM = 8e-3  # m; x and y of the fluid's centre, 1.4 mm inside the wall (tests/test_slab_fine.py EDGE_BEAM)
UNIFORM = (5e5, 5e4)  # W/m^2; (I_f, I_d) of the uniform-beam test
UNIFORM_SLACK = 10  # chi of uniform beams on a periodic window against the window's solve, in tolerances of the contrast: the Lagrange weights sum to 1, so only rounding differs; 2.0e-10 tolerances measured (f = 4, M3 Max)
RESOLVED_WINDOW = 64  # window pixels per side of the resolved-defect test
RESOLVED_SPACING = 50e-6  # m
RESOLVED_WAIST = 0.8e-3  # m; defect 1/e^2 radius: 8 coarse pixels at RESOLVED_FACTOR
RESOLVED_FACTOR = (
    2  # at 4 (4 coarse pixels a waist) this case's error is 1.5e-3 (D2) / 2.0e-3 (D1)
)
RESOLVED_ERROR = 1e-3  # max |chi - chi_window| / max |chi_window - chi_zero| the brief's gate; 5.7e-4 (D2) / 7.7e-4 (D1) measured (M3 Max)
RESOLVED_TOLERANCE = 1e-8  # both solves, so that the error is the coarse grid's
GPU_TOLERANCE = (
    1e-9  # both solves of the GPU comparison, so that the float32 readout dominates
)
GPU_READOUT_ERROR = 1e-6  # max |chi_gpu - chi_native| / max |chi_native - chi_zero|: the float32 readout's gate (tests/test_slab_fine.py METAL_READOUT_ERROR); 1.8e-7 to 4.2e-7 measured (Metal, M3 Max), 1.4e-7 to 3.8e-7 (CUDA "mixed", RTX 3050)
CUDA_FLOAT64_ERROR = 1e-12  # as GPU_READOUT_ERROR, solver "float64", same deviation: rounding only (tests/test_slab_fine.py CUDA_READOUT_RTOL); 5.2e-15 to 3.0e-14 measured (RTX 3050)
AVERAGE_MODES = (1, 3)  # periods in the window of the test cosine along x and along y
AVERAGE_ROUNDING = 1e-12  # the averaged restriction of an order-1 map against its closed form: round-off only
SHAPE_FACTORS = (
    2,
    4,
)  # (f_x, f_y) of the fine maps on a coarse medium; unequal, so that a swapped axis cannot pass
HOST_FACTORS = (2, 3, 4)  # undersampling of the host averaging test: odd and even ends
HOST_WINDOW = (
    24,
    36,
)  # window pixels, a multiple of HOST_FACTORS; unequal, so that a swapped axis cannot pass
HOST_ROUNDING = 4  # host average against jnp.take, in eps of the dtype: round-off only; 0.0 eps measured, float32 and float64 (M3 Max)
WARM = 0.98  # power of the warm slab, as after 2 % absorption
RADIAL_POINTS, RADIAL_RADIUS = (
    128,
    25e-3,
)  # nodes, m; the grid of test_two_beam_table.py RADIAL

TABLE = build_two_beam_table(
    TEMPERATURE,
    FLUID_DETUNING,
    DEFECT_DETUNING,
    local_rate=LOCAL_RATE,
    fluid_range=FLUID_NODES,
    defect_range=DEFECT_NODES,
    points_per_decade=POINTS_PER_DECADE,
    n_velocity=N_VELOCITY,
)


def _medium(x, cell_radius=CELL_RADIUS):
    """The two-beam medium on the square window of axis x."""
    transport = Transport(TABLE.speed, TABLE.spin_exchange_rate, cell_radius)
    return two_beam_medium(plane_grid(x, x, cell_radius), TABLE, transport)


def _beams(x, centre=0.0, defect_waist=DEFECT[1]):
    """The fluid and defect maps on the square window of axis x, the fluid centred at centre."""
    r2 = (x[:, None] - centre) ** 2 + (x[None, :] - centre) ** 2
    shifted = (x[:, None] - centre - DEFECT[2]) ** 2 + (x[None, :] - centre) ** 2
    return (
        FLUID[0] * np.exp(-2 * r2 / FLUID[1] ** 2),
        DEFECT[0] * np.exp(-2 * shifted / defect_waist**2),
    )


def _inner():
    """A window inside the cell, centred on its axis, and both beams on it."""
    x = (np.arange(WINDOW) - WINDOW / 2) * INNER_SPACING
    return _medium(x), *_beams(x)


def _wall():
    """A window across the cell wall, and both beams inside the cell near it."""
    x = WALL_START + np.arange(WINDOW) * WALL_SPACING
    return _medium(x), *_beams(x, WALL_BEAM)


@pytest.mark.parametrize("method", [pytest.param("native", marks=needs_native), "jax"])
def test_undersampling_one_is_the_window_solve(method):
    medium, fluid, defect = _inner()
    chi, state = chi_maps(medium, fluid, defect, method=method)
    same, same_state = chi_maps(medium, fluid, defect, method=method, undersampling=1)
    for line in TWO_BEAM_LINES:
        np.testing.assert_array_equal(np.asarray(same[line]), np.asarray(chi[line]))
    np.testing.assert_array_equal(
        np.asarray(same_state.deviation), np.asarray(state.deviation)
    )


@needs_native
@pytest.mark.parametrize("factor", FACTORS)
def test_uniform_beams_read_out_the_window_solve(factor):
    """On a periodic window uniform beams pump a uniform deviation: the readout reproduces it."""
    x = np.arange(WINDOW) * INNER_SPACING
    medium = _medium(x, math.inf)
    fluid, defect = (np.full((WINDOW, WINDOW), value) for value in UNIFORM)
    reference, _ = chi_maps(medium, fluid, defect, method="native")
    chi, _ = chi_maps(medium, fluid, defect, method="native", undersampling=factor)
    errors = contrast_error(chi, reference, medium.chi_zero)
    assert max(errors.values()) <= UNIFORM_SLACK * SOLVE_TOLERANCE, errors


@needs_native
def test_resolved_defect_reads_out_the_window_solve():
    factor = RESOLVED_FACTOR
    x = (np.arange(RESOLVED_WINDOW) - RESOLVED_WINDOW / 2) * RESOLVED_SPACING
    medium = _medium(x)
    fluid, defect = _beams(x, defect_waist=RESOLVED_WAIST)
    solve = {"method": "native", "tolerance": RESOLVED_TOLERANCE}
    reference, _ = chi_maps(medium, fluid, defect, **solve)
    chi, _ = chi_maps(medium, fluid, defect, undersampling=factor, **solve)
    errors = contrast_error(chi, reference, medium.chi_zero)
    assert max(errors.values()) <= RESOLVED_ERROR, errors


@pytest.mark.parametrize("asarray", [np.asarray, jnp.asarray])
@pytest.mark.parametrize("factor", FACTORS)
def test_averaged_restriction_of_a_cosine_is_its_closed_form(factor, asarray):
    """The centred average of an even f, its ends at half weight, damps cos(k u) by sin(k f / 2) / (f tan(k / 2))."""
    u = np.arange(WINDOW)
    kx, ky = (2 * math.pi * mode / WINDOW for mode in AVERAGE_MODES)
    wave = np.cos(kx * u)[:, None] * np.cos(ky * u)[None, :]
    damping = math.prod(
        math.sin(k * factor / 2) / (factor * math.tan(k / 2)) for k in (kx, ky)
    )
    averaged = np.asarray(_restricted(asarray(1 + wave), (factor, factor), "averaged"))
    np.testing.assert_allclose(
        averaged, 1 + damping * wave[::factor, ::factor], rtol=0, atol=AVERAGE_ROUNDING
    )
    assert math.isclose(
        averaged.sum() * factor**2, (1 + wave).sum(), rel_tol=AVERAGE_ROUNDING
    )
    sampled = np.asarray(_restricted(asarray(1 + wave), (factor, factor), "sampled"))
    np.testing.assert_array_equal(sampled, (1 + wave)[::factor, ::factor])


@needs_native
@pytest.mark.parametrize("factor", FACTORS)
def test_averaged_native_readout_is_the_jax_reference(factor):
    """Both paths solve on the averaged intensities and keep their sum in the state."""
    medium, fluid, defect = _inner()
    solved = {
        m: chi_maps(
            medium,
            fluid,
            defect,
            method=m,
            undersampling=factor,
            restriction="averaged",
        )
        for m in ("native", "jax")
    }
    errors = contrast_error(solved["native"][0], solved["jax"][0], medium.chi_zero)
    assert max(errors.values()) <= CHI_SLACK * SOLVE_TOLERANCE, errors
    expected = _intensity_sum(
        medium.slabs[("undersampling", factor)].grid,
        _restricted(fluid, (factor, factor), "averaged"),
        _restricted(defect, (factor, factor), "averaged"),
    )
    for _, state in solved.values():
        assert state.intensity_sums == pytest.approx((expected,), rel=AVERAGE_ROUNDING)
    sampled, _ = chi_maps(medium, fluid, defect, method="native", undersampling=factor)
    assert (
        max(contrast_error(solved["native"][0], sampled, medium.chi_zero).values()) > 0
    )


def test_restriction_is_checked():
    medium, fluid, defect = _inner()
    with pytest.raises(ValueError, match="restriction must be one of"):
        chi_maps(
            medium, fluid, defect, method="jax", undersampling=2, restriction="mean"
        )


@needs_native
def test_unsigned_undersampling_is_the_int_one():
    """A NumPy unsigned f averages over the same pixels as the int: its shifts go negative."""
    medium, fluid, defect = _inner()
    unsigned, plain = (
        chi_maps(
            medium,
            fluid,
            defect,
            method="native",
            undersampling=factor,
            restriction="averaged",
        )[0]
        for factor in (np.uint8(2), 2)
    )
    for line in TWO_BEAM_LINES:
        np.testing.assert_array_equal(
            np.asarray(unsigned[line]), np.asarray(plain[line])
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("factor", HOST_FACTORS)
def test_averaged_host_restriction_is_the_jax_one(factor, dtype):
    """The host's strided views against jnp.take, C-ordered and transposed windows."""
    base = np.random.default_rng(0).random(HOST_WINDOW, dtype)
    for window in (base, base.T):
        host = _restricted(window, (factor, factor), "averaged")
        reference = np.asarray(
            _restricted(jnp.asarray(window), (factor, factor), "averaged")
        )
        assert host.dtype == reference.dtype == dtype
        np.testing.assert_allclose(
            host, reference, rtol=HOST_ROUNDING * np.finfo(dtype).eps, atol=0
        )


@needs_native
@pytest.mark.parametrize("case", [_inner, _wall])
@pytest.mark.parametrize("factor", FACTORS)
def test_native_readout_is_the_jax_reference(case, factor):
    """Cold, then a warm slab from the other method's state; across the wall too."""
    medium, fluid, defect = case()
    cold = {
        m: chi_maps(medium, fluid, defect, method=m, undersampling=factor)
        for m in ("native", "jax")
    }
    errors = contrast_error(cold["native"][0], cold["jax"][0], medium.chi_zero)
    assert max(errors.values()) <= CHI_SLACK * SOLVE_TOLERANCE, errors
    coarse = (slice(None, None, factor),) * 2
    for _, state in cold.values():
        assert state.intensity_sums == (
            _intensity_sum(
                medium.slabs[("undersampling", factor)].grid,
                fluid[coarse],
                defect[coarse],
            ),
        )
    warm = {
        m: chi_maps(
            medium,
            WARM * fluid,
            WARM * defect,
            initial=cold[other][1],
            method=m,
            undersampling=factor,
        )
        for m, other in (("native", "jax"), ("jax", "native"))
    }
    errors = contrast_error(warm["native"][0], warm["jax"][0], medium.chi_zero)
    assert max(errors.values()) <= CHI_SLACK * SOLVE_TOLERANCE, errors


@pytest.mark.parametrize(
    "method",
    [pytest.param("metal", marks=needs_metal), pytest.param("cuda", marks=needs_cuda)],
)
@pytest.mark.parametrize("case", [_inner, _wall])
@pytest.mark.parametrize("factor", FACTORS)
def test_gpu_readout_is_the_native_one(method, case, factor):
    medium, fluid, defect = case()
    chi = {
        m: chi_maps(
            medium,
            fluid,
            defect,
            tolerance=GPU_TOLERANCE,
            method=m,
            undersampling=factor,
        )[0]
        for m in (method, "native")
    }
    errors = contrast_error(chi[method], chi["native"], medium.chi_zero)
    assert max(errors.values()) <= GPU_READOUT_ERROR, errors


@needs_cuda
@pytest.mark.parametrize("case", [_inner, _wall])
@pytest.mark.parametrize("factor", FACTORS)
def test_cuda_float64_readout_is_the_native_one(case, factor):
    """The float64 readout of one coarse deviation: both lines in one pass, as the CPU's."""
    medium, fluid, defect = case()
    _, state = chi_maps(medium, fluid, defect, method="native", undersampling=factor)
    coarse = medium.slabs[("undersampling", factor)]
    arguments = (
        np.stack((fluid, defect)),
        (factor, factor),
        _fine_runs(coarse, (factor, factor)),
        *_slab_tables(coarse),
        _packed(coarse, state.deviation),
    )
    native_chi = SLAB_LIBRARIES["native"].slab_fine_chi(_slab(coarse), *arguments)
    cuda_chi = SLAB_LIBRARIES["cuda"].slab_fine_chi(
        _slab(coarse, "cuda"), *arguments, solver="float64"
    )
    assert cuda_chi.shape == native_chi.shape == (len(TWO_BEAM_LINES), *fluid.shape)
    errors = contrast_error(
        dict(zip(TWO_BEAM_LINES, cuda_chi, strict=True)),
        dict(zip(TWO_BEAM_LINES, native_chi, strict=True)),
        medium.chi_zero,
    )
    assert max(errors.values()) <= CUDA_FLOAT64_ERROR, errors


@pytest.mark.parametrize(
    ("undersampling", "message"),
    [
        (0, "whole number >= 1"),
        (2.0, "whole number >= 1"),
        (True, "whole number >= 1"),
        (3, "must divide both window sizes"),
    ],
)
def test_undersampling_is_checked(undersampling, message):
    medium, fluid, defect = _inner()
    with pytest.raises(ValueError, match=message):
        chi_maps(medium, fluid, defect, method="jax", undersampling=undersampling)


def test_a_jitted_undersampled_call_leaves_the_medium_usable():
    """As test_slab_fine's: no tracer stays in the coarse medium of a jitted call."""
    medium, fluid, defect = _inner()
    solve = functools.partial(chi_maps, method="jax", undersampling=4)
    with pytest.raises(jax.errors.TracerArrayConversionError):
        jax.jit(lambda one: solve(medium, one, defect)[0])(jnp.asarray(fluid))
    assert ("undersampling", 4) in medium.slabs
    chi, _ = solve(medium, fluid, defect)
    expected, _ = solve(_inner()[0], fluid, defect)
    for line in TWO_BEAM_LINES:
        np.testing.assert_array_equal(np.asarray(chi[line]), np.asarray(expected[line]))


def test_undersampling_needs_a_plane_grid():
    grid = radial_grid(RADIAL_POINTS, RADIAL_RADIUS)
    medium = two_beam_medium(
        grid, TABLE, Transport(TABLE.speed, TABLE.spin_exchange_rate, CELL_RADIUS)
    )
    dark = np.zeros(grid.r.shape)
    with pytest.raises(ValueError, match="needs a plane grid"):
        chi_maps(medium, dark, dark, method="jax", undersampling=2)


@pytest.mark.parametrize("method", [pytest.param("native", marks=needs_native), "jax"])
def test_initial_state_must_fit_the_coarse_medium(method):
    medium, fluid, defect = _inner()
    _, window_state = chi_maps(medium, fluid, defect, method=method)
    with pytest.raises(ValueError):
        chi_maps(medium, fluid, defect, window_state, method=method, undersampling=2)


@pytest.mark.parametrize(
    "method",
    [
        pytest.param("native", marks=needs_native),
        pytest.param("metal", marks=needs_metal),
        pytest.param("cuda", marks=needs_cuda),
        "jax",
    ],
)
@pytest.mark.parametrize("restriction", ["sampled", "averaged"])
def test_fine_maps_on_the_coarse_medium_are_the_undersampled_call(method, restriction):
    """The shape and the keyword are one solve: same chi and state to the bit; the two together multiply."""
    x = (np.arange(WINDOW) - WINDOW / 2) * INNER_SPACING
    options = {"method": method, "restriction": restriction}
    fluid, defect = _beams(x)
    chi, state = chi_maps(_medium(x), fluid, defect, undersampling=4, **options)
    for step, factor in ((4, 1), (2, 2)):
        same, same_state = chi_maps(
            _medium(x[::step]), fluid, defect, undersampling=factor, **options
        )
        for line in TWO_BEAM_LINES:
            np.testing.assert_array_equal(np.asarray(same[line]), np.asarray(chi[line]))
        np.testing.assert_array_equal(
            np.asarray(same_state.deviation), np.asarray(state.deviation)
        )


@pytest.mark.parametrize("method", [pytest.param("native", marks=needs_native), "jax"])
def test_fine_maps_may_have_unequal_factors(method):
    """Uniform beams on a periodic window, f_x != f_y: the window's chi at every fine pixel."""
    medium = _medium(np.arange(WINDOW) * INNER_SPACING, math.inf)
    shape = tuple(factor * WINDOW for factor in SHAPE_FACTORS)
    window, _ = chi_maps(
        medium, *(np.full((WINDOW, WINDOW), value) for value in UNIFORM), method=method
    )
    chi, _ = chi_maps(
        medium, *(np.full(shape, value) for value in UNIFORM), method=method
    )
    for line in TWO_BEAM_LINES:
        assert chi[line].shape == shape
        change = np.asarray(window[line])[0, 0] - medium.chi_zero[line]
        np.testing.assert_allclose(
            np.asarray(chi[line]) - medium.chi_zero[line],
            change,
            rtol=UNIFORM_SLACK * SOLVE_TOLERANCE,
        )


@needs_cuda
@pytest.mark.parametrize("factor", [1, 2])
@pytest.mark.parametrize("restriction", ["sampled", "averaged"])
def test_device_maps_give_the_host_chi_on_the_device(factor, restriction):
    """Both maps on the device: the host call's chi and state to the bit, as DeviceArrays; one of them only: on the host."""
    medium, fluid, defect = _inner()
    options = {
        "method": "cuda",
        "undersampling": factor,
        "restriction": restriction,
    }
    host, host_state = chi_maps(medium, fluid, defect, **options)
    device = [cuda.DeviceArray.from_host(values) for values in (fluid, defect)]
    chi, state = chi_maps(medium, *device, **options)
    mixed, _ = chi_maps(medium, device[0], defect, **options)
    for line in TWO_BEAM_LINES:
        assert isinstance(chi[line], cuda.DeviceArray)
        assert not isinstance(mixed[line], cuda.DeviceArray)
        assert chi[line].dtype == np.complex128
        np.testing.assert_array_equal(np.asarray(chi[line]), np.asarray(host[line]))
        np.testing.assert_array_equal(np.asarray(mixed[line]), np.asarray(host[line]))
    np.testing.assert_array_equal(
        np.asarray(state.deviation), np.asarray(host_state.deviation)
    )
    assert state.intensity_sums == host_state.intensity_sums


@needs_cuda
def test_rows_of_a_stack_outlive_it():
    """The rows are the arrays in order, and a row keeps the stack's memory when the stack is dropped."""
    values = np.arange(24, dtype=float).reshape(2, 3, 4)
    rows = cuda.stack([cuda.DeviceArray.from_host(row) for row in values]).rows()
    for row, expected in zip(rows, values, strict=True):
        np.testing.assert_array_equal(np.asarray(row), expected)
