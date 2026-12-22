"""Structured elimination (reflection blocks, optical Schur complement) against the dense _eliminate."""

import dataclasses
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from alkalichi import elimination, native, pumping
from alkalichi.basis import build_basis
from alkalichi.liouvillian import build_superoperators
from alkalichi.pumping import (
    TWO_BEAM_LINES,
    TWO_BEAM_POLARISATION,
    WAIST_FOR_RATES,
    build_pumping_table,
    build_two_beam_table,
    ground_block_indices,
    slow_fast_indices,
)
from alkalichi.steady import Drive, assemble_liouvillian
from alkalichi.susceptibility import collision_rates
from alkalichi.table import production_basis
from conftest import BASELINE_ENV, BASELINE_ON, OWNER_TEMPERATURE as TEMPERATURE
from jax import Array

LOCAL_RATE = 1e4  # s^-1; Gamma_loc, nonzero so the transit term enters
CLASS_DETUNINGS = (
    -2e10,
    0.0,
    3e9,
)  # rad/s; one class far below, one on, one above the line centres
RABI = (
    0.0,
    1e6,
    1e8,
    1e10,
)  # rad/s; Omega of each line, from the Omega = 0 edge to saturation
GROWTH_RTOL = 1e-9  # of the item's largest |eigenvalue|; per-block against embedded-generator eigenvalues differ by 8.6e-12 of max(|Re|, 1 s^-1) (measured at d47d738, M3 Max)
SPLIT_RTOL = 1e-11  # of max |dense|; measured worst 1.5e-13 (generator), 1.2e-14 (edge slopes) (M3 Max)
ISA_RTOL = 8e-12  # of max |baseline|, generator and rows, AVX2 + FMA kernel against the baseline one; measured 8.0e-13 (generator), 6.3e-14 (rows) on the box (Ryzen 3 4100, Zen 2)
TABLE_RTOL = (
    1e-11  # of max |dense| per item; the same items as SPLIT_RTOL, through the builders
)
SLOPE_RABI = (
    1e4,
    1e5,
)  # rad/s; small Omega of the line whose readout / Omega approaches its Omega = 0 slope
SLOPE_ORDER = 2  # readout / Omega - slope = O(Omega^2): the coherence is odd in Omega
SLOPE_RATIO_RTOL = 1e-2  # of the ratio 10^SLOPE_ORDER; measured 100.0 (M3 Max)
TRAPPING_PAIRS = (
    (0.0, 0.0),
    (1e7, 7e8),
)  # s^-1; trapping rates of the two ground F: none, and near both ends of the trapped table's axis
COUNTED_RABI = (
    1e6,
    1e8,
    1e10,
)  # rad/s; RABI without 0, where the dense readout per unit Omega is 0 / 0
PADDED_CLASSES = 5  # classes of the padding test: not a power of two
PADDED_RTOL = 1e-13  # padded against unpadded factors; the same arithmetic per class
REDUCED_SLOW = 10  # two-beam slow coordinates kept: one per mirror orbit (test_two_beam_table.ZEEMAN_KEPT)
TABLE_KWARGS = {
    "points_per_decade": 1,
    "n_velocity": 3,
}  # small grids: the fallback compiles the dense path


def _two_beam_setup():
    """Two-beam basis, superoperators, rates, slow and fast indices, and the dense kwargs."""
    basis = build_basis("Rb87", ("D1", "D2"), "zeeman")
    sup = build_superoperators(basis, polarisation=TWO_BEAM_POLARISATION)
    rates = [
        collision_rates(basis, line, TEMPERATURE, WAIST_FOR_RATES)
        for line in TWO_BEAM_LINES
    ]
    slow, fast, _ = ground_block_indices(basis, sup)
    kwargs = {
        "sup": sup,
        "self_broadening": jnp.stack([r.self_broadening for r in rates]),
        "trapping": jnp.stack([jnp.asarray(r.trapping, dtype=float) for r in rates]),
        "transit": jnp.asarray(LOCAL_RATE),
        "ground_relaxation": rates[0].ground_relaxation,
        "slow": slow,
        "fast": fast,
    }
    return basis, kwargs


def _one_beam_setup():
    """Production basis, its superoperators, the D2 rates with Gamma_loc and the slow, fast indices."""
    basis = production_basis()
    sup = build_superoperators(basis)
    rates = collision_rates(basis, "D2", TEMPERATURE, WAIST_FOR_RATES)._replace(
        transit=jnp.asarray(LOCAL_RATE)
    )
    slow, fast = slow_fast_indices(basis, sup)
    return basis, sup, rates, slow, fast


def _two_beam_split(basis, kwargs, *, reduce: bool):
    """fast_split of the two-beam setup."""
    drives = pumping._two_beam_drives(
        jnp.zeros(2), jnp.zeros(2), kwargs["self_broadening"], kwargs["trapping"]
    )
    return elimination.fast_split(
        basis,
        kwargs["sup"],
        kwargs["slow"],
        kwargs["fast"],
        drives,
        kwargs["transit"],
        kwargs["ground_relaxation"],
        reduce=reduce,
    )


def _class_detunings(n_lines: int) -> Array:
    """CLASS_DETUNINGS on every line, (n_classes, n_lines)."""
    return jnp.stack([jnp.asarray(CLASS_DETUNINGS)] * n_lines, axis=-1)


def _rabi_pairs() -> np.ndarray:
    """Every (Omega_f, Omega_d) of RABI, (n_pairs, 2)."""
    return np.array([(f, d) for f in RABI for d in RABI])


def _projected(dense, reps: np.ndarray, orbit: np.ndarray):
    """A dense (generator, *rows) on every slow coordinate, on the kept ones of (reps, orbit)."""
    generator, *rows = (np.asarray(m) for m in dense)
    return ((generator @ orbit)[reps], *(r @ orbit for r in rows))


def _deviation(new, dense) -> float:
    """Relative deviation max |new - dense| / max |dense|."""
    new, dense = np.asarray(new), np.asarray(dense)
    return float(np.abs(new - dense).max() / np.abs(dense).max())


def _class(factors, k):
    """The ClassFactors of class k."""
    return jax.tree.map(lambda a: a[k], factors)


def test_two_beam_split_is_the_dense_elimination():
    """Every (Omega_f, Omega_d) of RABI, edges included (slope against the jvp), every class."""
    basis, kwargs = _two_beam_setup()
    split = _two_beam_split(basis, kwargs, reduce=False)
    assert split is not None and len(split.blocks) == 2
    detunings = _class_detunings(2)
    factors = elimination.all_class_factors(split.blocks, detunings)
    for fluid in RABI:
        for defect in RABI:
            rabi = jnp.asarray([fluid, defect])
            for k, detuning in enumerate(detunings):
                dense = pumping._two_beam_class(rabi, detuning, edge=True, **kwargs)
                generator, rows = elimination.node_pumping(
                    rabi, _class(factors, k), split.blocks, True
                )
                if pumping._growing(
                    generator
                ):  # _eliminate takes the plain Schur there
                    generator, rows = elimination.node_pumping(
                        rabi, _class(factors, k), split.blocks, True, False
                    )
                new = (generator, rows[0], rows[1], rows[2].real)
                for a, b in zip(new, dense, strict=True):
                    assert _deviation(a, b) < SPLIT_RTOL


def test_padded_class_factors_are_the_unpadded_ones():
    """5 classes (not a power of two) are padded to 8 and cut back: leaf by leaf the jitted result."""
    basis, kwargs = _two_beam_setup()
    split = _two_beam_split(basis, kwargs, reduce=False)
    assert split is not None
    detunings = (
        np.asarray(_class_detunings(2))[:1]
        * np.linspace(-1.0, 1.0, PADDED_CLASSES)[:, None]
    )
    padded = elimination.all_class_factors(split.blocks, detunings)
    exact = elimination._all_class_factors(split.blocks, jnp.asarray(detunings))
    for a, b in zip(jax.tree.leaves(padded), jax.tree.leaves(exact), strict=True):
        np.testing.assert_allclose(a, np.asarray(b), rtol=PADDED_RTOL, atol=0)


def test_one_beam_split_is_the_dense_elimination():
    """local_pumping per unit Omega, and zero_field_pumping (jvp) at Omega = 0, every class."""
    basis, sup, rates, slow, fast = _one_beam_setup()
    drive = Drive("D2", 0.0, 0.0, rates.self_broadening, rates.trapping)
    split = elimination.fast_split(
        basis,
        sup,
        slow,
        fast,
        (drive,),
        rates.transit,
        rates.ground_relaxation,
        reduce=False,
    )
    assert split is not None
    detunings = jnp.asarray(CLASS_DETUNINGS)
    factors = elimination.all_class_factors(split.blocks, detunings[:, None])
    kwargs = {"sup": sup, "line": "D2", "rates": rates, "slow": slow, "fast": fast}
    for rabi in RABI:
        for k, detuning in enumerate(detunings):
            if rabi == 0:
                dense = pumping.zero_field_pumping(detuning=detuning, **kwargs)
            else:
                dense = pumping._per_rabi(
                    jnp.asarray(rabi), detuning=detuning, **kwargs
                )
            generator, rows = elimination.node_pumping(
                jnp.asarray([rabi]), _class(factors, k), split.blocks, rabi == 0
            )
            reference = (dense.generator, dense.readout, dense.trace)
            for a, b in zip((generator, rows[0], rows[1].real), reference, strict=True):
                assert _deviation(a, b) < SPLIT_RTOL


@pytest.mark.parametrize(
    "path",
    [
        "jax",
        pytest.param(
            "native",
            marks=pytest.mark.skipif(
                not native.available(), reason="native extension not built"
            ),
        ),
    ],
)
def test_reduced_two_beam_split_is_the_projected_dense_elimination(path):
    """The +1 block alone, by node_map or the native kernel, is the dense elimination on the kept coordinates."""
    basis, kwargs = _two_beam_setup()
    split = _two_beam_split(basis, kwargs, reduce=True)
    assert len(split.blocks) == 1
    assert split.orbit.shape == (kwargs["slow"].size, REDUCED_SLOW)
    detunings = _class_detunings(2)
    factors = elimination.all_class_factors(split.blocks, detunings)
    rabi = _rabi_pairs()
    match path:
        case "jax":
            generator, rows = elimination.node_map(
                jnp.asarray(rabi), factors=factors, split=split.blocks, edge=True
            )
            generator, rows = pumping._plain_schur_where_growing(
                generator, rows, jnp.asarray(rabi), split, factors, True
            )  # as _eliminate
        case "native":
            generator, rows = pumping._native_split_nodes(rabi, split, factors)
        case _:
            raise ValueError(path)
    for n, pair in enumerate(rabi):
        for k, detuning in enumerate(detunings):
            dense = pumping._two_beam_class(
                jnp.asarray(pair), detuning, edge=True, **kwargs
            )
            row = rows[n, k]
            new = (generator[n, k], row[0], row[1], row[2].real)
            for a, b in zip(
                new, _projected(dense, split.reps, split.orbit), strict=True
            ):
                assert _deviation(a, b) < SPLIT_RTOL


def test_readout_per_omega_tends_to_its_omega_zero_slope():
    """Readout / Omega at small Omega approaches the Omega = 0 slope as Omega^2, every line and class."""
    basis, kwargs = _two_beam_setup()
    split = _two_beam_split(basis, kwargs, reduce=True)
    factors = elimination.all_class_factors(split.blocks, _class_detunings(2))
    deviations = []
    for small in SLOPE_RABI:
        worst = 0.0
        for line, other in itertools.product(range(2), RABI):
            at_zero = np.zeros((1, 2))
            at_zero[0, 1 - line] = other
            near = at_zero.copy()
            near[0, line] = small
            _, slope = pumping._split_nodes(at_zero, split, factors, edge=True)
            _, ratio = pumping._split_nodes(near, split, factors, edge=True)
            worst = max(worst, _deviation(ratio[:, :, line], slope[:, :, line]))
        deviations.append(worst)
    expected = (SLOPE_RABI[1] / SLOPE_RABI[0]) ** SLOPE_ORDER
    assert deviations[1] / deviations[0] == pytest.approx(
        expected, rel=SLOPE_RATIO_RTOL
    )


def test_hyperfine_split_is_the_dense_elimination():
    """No reflection: one block, every slow coordinate kept, the Schur path against _per_rabi and the jvp."""
    basis = build_basis("Rb87", ("D2",), "hyperfine")
    sup = build_superoperators(basis)
    rates = collision_rates(basis, "D2", TEMPERATURE, WAIST_FOR_RATES)._replace(
        transit=jnp.asarray(LOCAL_RATE)
    )
    slow, fast = slow_fast_indices(basis, sup)
    drive = Drive("D2", 0.0, 0.0, rates.self_broadening, rates.trapping)
    split = elimination.fast_split(
        basis,
        sup,
        slow,
        fast,
        (drive,),
        rates.transit,
        rates.ground_relaxation,
        reduce=True,
    )
    assert split is not None and len(split.blocks) == 1
    np.testing.assert_array_equal(split.orbit, np.eye(slow.size))
    detunings = jnp.asarray(CLASS_DETUNINGS)
    factors = elimination.all_class_factors(split.blocks, detunings[:, None])
    kwargs = {"sup": sup, "line": "D2", "rates": rates, "slow": slow, "fast": fast}
    for rabi in RABI:
        for k, detuning in enumerate(detunings):
            if rabi == 0:
                dense = pumping.zero_field_pumping(detuning=detuning, **kwargs)
            else:
                dense = pumping._per_rabi(
                    jnp.asarray(rabi), detuning=detuning, **kwargs
                )
            generator, rows = elimination.node_pumping(
                jnp.asarray([rabi]), _class(factors, k), split.blocks, rabi == 0
            )
            reference = (dense.generator, dense.readout, dense.trace)
            for a, b in zip((generator, rows[0], rows[1].real), reference, strict=True):
                assert _deviation(a, b) < SPLIT_RTOL


def test_reflection_is_native_reflection():
    """The sign search finds the production basis's reflection (ground -1, excited +1, up to a global sign)."""
    basis, sup, _, _, _ = _one_beam_setup()
    terms = [np.asarray(t) for t in (sup.constant, sup.detuning["D2"], sup.rabi["D2"])]
    keep = elimination.sector(basis, sup)
    p = elimination._reflection(basis, keep, terms)
    assert p is not None
    np.testing.assert_array_equal(p.toarray(), native.reflection(basis))


def _dense_counted(sup, rates, slow, fast, counters, detuning, omega):
    """_eliminate at one item: the generator, the readout per unit Omega, the trace and the counters' rows."""
    liouvillian = assemble_liouvillian(
        sup,
        "D2",
        detuning,
        omega,
        rates.self_broadening,
        rates.transit,
        rates.ground_relaxation,
        rates.trapping,
    )
    rows = (sup.readout["D2"] / omega, sup.trace_row)
    counted = tuple(jnp.asarray(counters.rate + omega * counters.rabi[0]))
    return pumping._eliminate(liouvillian, (*rows, *counted), slow, fast)


@pytest.mark.parametrize("library", [True, False])
@pytest.mark.parametrize("reduce", [True, False])
def test_counters_and_extra_terms_are_the_dense_rows(reduce, library, monkeypatch):
    """The trapping terms as extra terms and the photon rows as counters give _eliminate's generator and rows."""
    if library and not native.available():
        pytest.skip("native extension not built")
    monkeypatch.setattr(native, "available", lambda: library)
    basis, sup, rates, slow, fast = _one_beam_setup()
    rates = rates._replace(trapping=jnp.zeros(len(TRAPPING_PAIRS[0])))
    counters = pumping._photon_counters(basis, sup, "D2")
    split = elimination.fast_split(
        basis,
        sup,
        slow,
        fast,
        (Drive("D2", 0.0, 0.0, rates.self_broadening, rates.trapping),),
        rates.transit,
        rates.ground_relaxation,
        reduce=reduce,
        extra=tuple(np.asarray(sup.trapping["D2"])),
        counters=counters,
    )
    assert split is not None
    n_counters = counters.rate.shape[0]
    n = split.reps.size - n_counters
    reps, orbit = split.reps[:n], split.orbit[: slow.size, :n]
    items = [(delta, *pair) for pair in TRAPPING_PAIRS for delta in CLASS_DETUNINGS]
    factors = elimination.all_class_factors(split.blocks, np.array(items))
    rabi = np.array(COUNTED_RABI)[:, None]
    generator, rows = pumping._split_nodes(rabi, split, factors, edge=True)
    for (i, omega), (j, (delta, *pair)) in itertools.product(
        enumerate(COUNTED_RABI), enumerate(items)
    ):
        at_pair = rates._replace(trapping=jnp.asarray(pair))
        dense = _dense_counted(sup, at_pair, slow, fast, counters, delta, omega)
        wanted, readout, trace, *counted = _projected(
            (dense[0], *dense[1]), reps, orbit
        )
        assert _deviation(generator[i, j, :n, :n], wanted) < SPLIT_RTOL
        assert _deviation(rows[i, j, 0, :n], readout) < SPLIT_RTOL
        assert _deviation(rows[i, j, 1, :n], trace) < SPLIT_RTOL
        for k in range(n_counters):
            assert _deviation(generator[i, j, n + k, :n], counted[k]) < SPLIT_RTOL
        assert not np.any(generator[i, j, :, n:])


def test_hyperfine_basis_has_no_reflection():
    basis = build_basis("Rb87", ("D2",), "hyperfine")
    sup = build_superoperators(basis)
    keep = elimination.sector(basis, sup)
    assert elimination._reflection(basis, keep, [np.asarray(sup.constant)]) is None


def test_optical_coupling_in_an_omega_free_term_has_no_split():
    """A constant coupling one optical coherence to the excited block breaks the split: None."""
    basis, sup, rates, slow, fast = _one_beam_setup()
    optical = elimination._optical(basis, elimination.sector(basis, sup))
    constant = np.array(sup.constant)
    constant[fast[optical[fast]][0], fast[~optical[fast]][0]] = 1.0
    broken = dataclasses.replace(sup, constant=jnp.asarray(constant))
    drive = Drive("D2", 0.0, 0.0, rates.self_broadening, rates.trapping)
    assert (
        elimination.fast_split(
            basis,
            broken,
            slow,
            fast,
            (drive,),
            rates.transit,
            rates.ground_relaxation,
            reduce=True,
        )
        is None
    )


def test_rabi_term_within_the_optical_block_has_no_split():
    """A Rabi term coupling two optical coherences breaks the split: None."""
    basis, sup, rates, slow, fast = _one_beam_setup()
    optical = elimination._optical(basis, elimination.sector(basis, sup))
    odd = fast[optical[fast]]
    rabi = np.array(sup.rabi["D2"])
    rabi[odd[0], odd[1]] = 1.0
    broken = dataclasses.replace(sup, rabi={**sup.rabi, "D2": jnp.asarray(rabi)})
    drive = Drive("D2", 0.0, 0.0, rates.self_broadening, rates.trapping)
    split = elimination.fast_split(
        basis,
        broken,
        slow,
        fast,
        (drive,),
        rates.transit,
        rates.ground_relaxation,
        reduce=True,
    )
    assert split is None


def test_optical_slow_coordinate_has_no_split():
    """An optical coherence among the slow coordinates: None."""
    basis, sup, rates, slow, fast = _one_beam_setup()
    optical = elimination._optical(basis, elimination.sector(basis, sup))
    moved = fast[optical[fast]][0]
    drive = Drive("D2", 0.0, 0.0, rates.self_broadening, rates.trapping)
    split = elimination.fast_split(
        basis,
        sup,
        np.append(slow, moved),
        fast[fast != moved],
        (drive,),
        rates.transit,
        rates.ground_relaxation,
        reduce=True,
    )
    assert split is None


@pytest.mark.skipif(not native.available(), reason="native extension not built")
def test_native_kernel_reports_a_zero_pivot():
    """All-zero class factors make S_O singular: the call fails, naming the first item."""
    basis, kwargs = _two_beam_setup()
    split = _two_beam_split(basis, kwargs, reduce=True)
    block = split.blocks[0]
    factors = elimination.all_class_factors(split.blocks, _class_detunings(2))[0]
    packed = np.zeros_like(elimination._packed_factors(factors))
    rabi = _rabi_pairs()
    rows_o = np.zeros((block.d_oo.shape[-1], 2 * (len(TWO_BEAM_LINES) + 1)))
    with pytest.raises(ValueError, match="zero pivot in S_O or K at item 0"):
        native.pumping_nodes(
            packed,
            rows_o,
            rabi,
            block.a.shape[-1],
            np.full((rabi.shape[0], packed.shape[0]), native.PumpingMode.CORRECTED),
        )


def _native_setup(reduce: bool):
    """Split, class factors and Rabi pairs of the two-beam test setup."""
    basis, kwargs = _two_beam_setup()
    split = _two_beam_split(basis, kwargs, reduce=reduce)
    factors = elimination.all_class_factors(split.blocks, _class_detunings(2))
    return split, factors, _rabi_pairs()


@pytest.mark.skipif(not native.available(), reason="native extension not built")
@pytest.mark.parametrize("reduce", [True, False])
def test_native_growth_is_the_largest_real_eigenvalue(reduce):
    """The kernel's growth is the largest real part of the generator's eigenvalues; one item of the set grows."""
    split, factors, rabi = _native_setup(reduce)
    generator, _, growth = elimination.native_nodes(rabi, factors, split.blocks)
    reference = np.linalg.eigvals(generator)
    scale = np.abs(reference).max(-1)
    assert (np.abs(growth - reference.real.max(-1)) <= GROWTH_RTOL * scale).all()
    assert (growth > pumping.GROWTH_RATE_LIMIT).sum() == 1


@pytest.mark.skipif(not native.available(), reason="native extension not built")
@pytest.mark.parametrize("reduce", [True, False])
def test_native_plain_items_are_the_plain_schur_complement(reduce):
    """Plain mode is node_map(slaving_correction=False) on the chosen items; the others are zero, growth -inf."""
    split, factors, rabi = _native_setup(reduce)
    plain = np.zeros((rabi.shape[0], len(CLASS_DETUNINGS)), dtype=bool)
    plain[::2] = True
    generator, rows, growth = elimination.native_nodes(
        rabi, factors, split.blocks, plain=plain
    )
    reference, reference_rows = elimination.node_map(
        jnp.asarray(rabi),
        factors=factors,
        split=split.blocks,
        edge=True,
        slaving_correction=False,
    )
    assert _deviation(generator[plain], np.asarray(reference)[plain]) < SPLIT_RTOL
    assert _deviation(rows[plain], np.asarray(reference_rows)[plain]) < SPLIT_RTOL
    assert not generator[~plain].any()
    assert not rows[~plain].any()
    assert (growth[~plain] == -np.inf).all()
    assert np.isfinite(growth[plain]).all()


@pytest.mark.skipif(not native.available(), reason="native extension not built")
@pytest.mark.parametrize("reduce", [True, False])
def test_native_split_nodes_is_the_jax_path(reduce):
    """_native_split_nodes equals node_map followed by _plain_schur_where_growing."""
    split, factors, rabi = _native_setup(reduce)
    generator, rows = pumping._native_split_nodes(rabi, split, factors)
    jax_generator, jax_rows = elimination.node_map(
        jnp.asarray(rabi), factors=factors, split=split.blocks, edge=True
    )
    jax_generator, jax_rows = pumping._plain_schur_where_growing(
        jax_generator, jax_rows, jnp.asarray(rabi), split, factors, True
    )
    assert _deviation(generator, jax_generator) < SPLIT_RTOL
    assert _deviation(rows, jax_rows) < SPLIT_RTOL


def test_lone_block_is_on_the_table_coordinates_with_its_lines_apart():
    """A lone block needs no projection, and its coherences are those of D2, then those of D1."""
    split, _, _ = _native_setup(True)
    (block,) = split.blocks
    for side in (block.embed, block.project):
        np.testing.assert_array_equal(side, np.eye(block.a.shape[-1]))
    coupled = [np.asarray(t).any(axis=1) for t in block.d_oo[1:]]
    line = np.argmax(coupled[: len(TWO_BEAM_LINES)], axis=0)
    assert set(line) == {0, 1}
    assert (np.diff(line) >= 0).all()


@pytest.mark.skipif(not native.available(), reason="native extension not built")
def test_native_growth_of_a_non_finite_generator_is_infinite():
    """NaN factors give a NaN generator: every growth is +inf, and the call does not raise."""
    split, factors, rabi = _native_setup(True)
    block = split.blocks[0]
    packed = np.full_like(elimination._packed_factors(factors[0]), np.nan)
    rows_o = np.zeros((block.d_oo.shape[-1], 2 * (len(TWO_BEAM_LINES) + 1)))
    mode = np.full((rabi.shape[0], packed.shape[0]), native.PumpingMode.CORRECTED)
    growth = native.pumping_nodes(packed, rows_o, rabi, block.a.shape[-1], mode)[2]
    assert (growth == np.inf).all()


@pytest.mark.skipif(not native.available(), reason="native extension not built")
@pytest.mark.parametrize("line", range(len(TWO_BEAM_LINES)))
def test_native_growth_at_a_nan_rabi_frequency_is_infinite(line):
    """A NaN on one line leaves zeros beside NaN in S_O: growth +inf on that node only, no zero pivot."""
    split, factors, rabi = _native_setup(True)
    broken = rabi.copy()
    broken[0, line] = np.nan
    growth = elimination.native_nodes(broken, factors, split.blocks)[2]
    assert (growth[0] == np.inf).all()
    assert np.isfinite(growth[1:]).all()


@pytest.mark.skipif(not native.available(), reason="native extension not built")
@pytest.mark.parametrize("reduce", [True, False])
def test_native_baseline_kernel_matches(reduce, monkeypatch):
    """The AVX2 and baseline pumping kernels agree; skipped where AVX2 cannot run."""
    monkeypatch.delenv(BASELINE_ENV, raising=False)
    if not native.avx2_selected():
        pytest.skip("CPU or build without AVX2 and FMA: one path only")
    split, factors, rabi = _native_setup(reduce)
    default = elimination.native_nodes(rabi, factors, split.blocks)
    monkeypatch.setenv(BASELINE_ENV, BASELINE_ON)
    assert not native.avx2_selected()
    baseline = elimination.native_nodes(rabi, factors, split.blocks)
    for new, old in zip(default[:2], baseline[:2], strict=True):
        assert _deviation(new, old) < ISA_RTOL
    scale = np.abs(np.linalg.eigvals(baseline[0])).max(-1)
    assert (np.abs(default[2] - baseline[2]) <= GROWTH_RTOL * scale).all()


def _no_split(*args, **kwargs):
    """fast_split that finds no split: the builders fall back to _eliminate."""
    return None


def _kept(table, orbit: np.ndarray) -> tuple[np.ndarray, ...]:
    """Generator, readouts and trace of a table on the coordinates kept by orbit (n_s, n_out).

    A table already on them (its own orbit is orbit) is returned as is; one on every slow
    coordinate (the fallback's identity orbit) is projected: rows act on orbit @ kept, the
    generator's rows are those of the representatives (orbit.argmax: each column's first 1).
    """
    readouts = (
        table.readout.values() if isinstance(table.readout, dict) else [table.readout]
    )
    rows = (*readouts, table.trace)
    if table.orbit.shape == orbit.shape:
        return (table.generator, *rows)
    else:
        reps = orbit.argmax(axis=0)
        return (table.generator[..., reps, :] @ orbit, *(r @ orbit for r in rows))


@pytest.mark.parametrize("build", ["one", "two"])
def test_builders_fall_back_to_the_dense_elimination(build, monkeypatch):
    """Without a split the builders take _eliminate and give the same table on the same coordinates."""
    tables = []
    for split in (elimination.fast_split, _no_split):
        monkeypatch.setattr(elimination, "fast_split", split)
        if build == "one":
            tables.append(
                build_pumping_table(
                    TEMPERATURE,
                    -2e9,
                    basis=production_basis(),
                    intensity_min=1e3,
                    intensity_max=1e5,
                    **TABLE_KWARGS,
                )
            )
        else:
            tables.append(
                build_two_beam_table(
                    TEMPERATURE,
                    -8e9,
                    2e9,
                    fluid_range=(1e3, 1e5),
                    defect_range=(1e3, 1e4),
                    cache=False,
                    **TABLE_KWARGS,
                )
            )
    orbit = tables[0].orbit
    leading = 3 if build == "two" else 2
    for new, dense in zip(*(_kept(t, orbit) for t in tables), strict=True):
        axes = tuple(range(leading, new.ndim))
        scale = np.abs(dense).max(axis=axes, keepdims=True)
        assert (np.abs(new - dense) / scale).max() < TABLE_RTOL
