"""Structured elimination (reflection blocks, optical Schur complement) against the dense _eliminate."""

import dataclasses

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
from alkalichi.steady import Drive
from alkalichi.susceptibility import collision_rates
from alkalichi.table import production_basis

TEMPERATURE = 423.15  # K; 150 C, owner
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
SPLIT_RTOL = 1e-11  # of max |dense|; measured worst 1.5e-13 (generator), 1.2e-14 (edge slopes) (M3 Max)
TABLE_RTOL = (
    1e-11  # of max |dense| per item; the same items as SPLIT_RTOL, through the builders
)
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
    drives = pumping._two_beam_drives(
        jnp.zeros(2), jnp.zeros(2), kwargs["self_broadening"], kwargs["trapping"]
    )
    split = elimination.fast_split(
        basis,
        kwargs["sup"],
        kwargs["slow"],
        kwargs["fast"],
        drives,
        kwargs["transit"],
        kwargs["ground_relaxation"],
    )
    assert split is not None and len(split) == 2
    detunings = jnp.stack([jnp.asarray(CLASS_DETUNINGS)] * 2, axis=-1)
    factors = elimination.all_class_factors(split, detunings)
    for fluid in RABI:
        for defect in RABI:
            rabi = jnp.asarray([fluid, defect])
            for k, detuning in enumerate(detunings):
                dense = pumping._two_beam_class(rabi, detuning, edge=True, **kwargs)
                generator, rows = elimination.node_pumping(
                    rabi, _class(factors, k), split, True
                )
                new = (generator, rows[0], rows[1], rows[2].real)
                for a, b in zip(new, dense, strict=True):
                    assert _deviation(a, b) < SPLIT_RTOL


def test_one_beam_split_is_the_dense_elimination():
    """local_pumping per unit Omega, and zero_field_pumping (jvp) at Omega = 0, every class."""
    basis, sup, rates, slow, fast = _one_beam_setup()
    drive = Drive("D2", 0.0, 0.0, rates.self_broadening, rates.trapping)
    split = elimination.fast_split(
        basis, sup, slow, fast, (drive,), rates.transit, rates.ground_relaxation
    )
    assert split is not None
    detunings = jnp.asarray(CLASS_DETUNINGS)
    factors = elimination.all_class_factors(split, detunings[:, None])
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
                jnp.asarray([rabi]), _class(factors, k), split, rabi == 0
            )
            for a, b in zip((generator, rows[0], rows[1].real), dense, strict=True):
                assert _deviation(a, b) < SPLIT_RTOL


def test_reflection_is_native_reflection():
    """The sign search finds the production basis's reflection (ground -1, excited +1, up to a global sign)."""
    basis, sup, _, _, _ = _one_beam_setup()
    terms = [np.asarray(t) for t in (sup.constant, sup.detuning["D2"], sup.rabi["D2"])]
    keep = elimination.sector(basis, sup)
    p = elimination._reflection(basis, keep, terms)
    assert p is not None
    np.testing.assert_array_equal(p.toarray(), native.reflection(basis))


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
            basis, broken, slow, fast, (drive,), rates.transit, rates.ground_relaxation
        )
        is None
    )


def _no_split(*args, **kwargs):
    """fast_split that finds no split: the builders fall back to _eliminate."""
    return None


@pytest.mark.parametrize("build", ["one", "two"])
def test_builders_fall_back_to_the_dense_elimination(build, monkeypatch):
    """Without a split the builders take _eliminate and give the same table."""
    tables = []
    for split in (elimination.fast_split, _no_split):
        monkeypatch.setattr(elimination, "fast_split", split)
        if build == "one":
            table = build_pumping_table(
                TEMPERATURE,
                -2e9,
                basis=production_basis(),
                intensity_min=1e3,
                intensity_max=1e5,
                **TABLE_KWARGS,
            )
            tables.append((table.generator, table.readout, table.trace))
        else:
            table = build_two_beam_table(
                TEMPERATURE,
                -8e9,
                2e9,
                fluid_range=(1e3, 1e5),
                defect_range=(1e3, 1e4),
                **TABLE_KWARGS,
            )
            tables.append((table.generator, *table.readout.values(), table.trace))
    for new, dense in zip(*tables, strict=True):
        leading = 3 if build == "two" else 2
        axes = tuple(range(leading, new.ndim))
        scale = np.abs(dense).max(axis=axes, keepdims=True)
        assert (np.abs(new - dense) / scale).max() < TABLE_RTOL
