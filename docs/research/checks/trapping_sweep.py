"""Radiation trapping, phase 1 (local limit): how much does it move chi at the owner's working point?

Tier 1, Rb87 D2 Zeeman production basis, 150 C (423.15 K), w = 2.23 mm, -2.5 GHz from F2_F3p.

1. Closure R_trap,F <p_F> = f Gamma <e_F>(R_trap), one rate per ground F
   (susceptibility.trapping_fixed_point), f on [0, 1),
   at I = 1e3, 1e4, 1e5, 6.4e5 W/m^2: <n_e>, R_trap,F, Re chi_NL = Re[chi(I) - chi(0)] and Im chi(I)
   relative to f = 0; the f (and R_trap) at which Re chi_NL moves by 1 %, 10 % and 50 %.
   Reference chi(0) = chi(0, R_trap = 0), what build_chi_table stores as chi_zero with a
   trapping factor. The change splits into the linear shift chi(0, R(I)) - chi(0, 0) and the
   saturation part chi(I, R) - chi(0, R), both relative to Re chi_NL at f = 0.
2. A fixed R_trap over 1e3..1e8 s^-1 through Rates.trapping, same readouts. Reference
   chi(0) = chi(0, R_trap), the linear chi at the same R_trap (what build_chi_table stores as
   chi_zero with rates.trapping): only the saturation part, not comparable one-to-one with 1.
3. float32 solver: fixed-point steps and the f = 0.63 table against float64.
4. Table timings at 64 points per decade, default method: f = 0 (poles with the native
   extension) and f = 0.63 (direct: build_chi_table's trapping fallback).

Run: uv run --no-sync python docs/research/checks/trapping_sweep.py
"""

import functools
import os
import platform
import time

import jax
import jax.numpy as jnp
import numpy as np

from alkalichi.doppler import doppler_mesh
from alkalichi.liouvillian import build_superoperators
from alkalichi.susceptibility import (
    collision_rates,
    core_detuning,
    default_velocity_points,
    excited_population,
    linear_susceptibility,
    susceptibility,
    trapping_fixed_point,
)
from alkalichi.table import build_chi_table, doppler_tolerance, production_basis

TEMPERATURE = 423.15  # K; owner cell, 150 C
WAIST = 2.23e-3  # m; owner beam
DETUNING = -2.5e9  # Hz from F2_F3p; owner working point
INTENSITIES = (1e3, 1e4, 1e5, 6.4e5)  # W/m^2; owner range up to the 64 W/cm^2 peak
FACTORS = np.concatenate(
    [np.linspace(0.0, 0.9, 91), 1 - np.logspace(-1.05, -4, 60)]
)  # trapping factors f, dense near 1
INDICATIVE_FACTOR = 0.63  # Gamma_self / (Gamma + Gamma_self) at 150 C: redistributed fraction
RATES_FIXED = np.logspace(3, 8, 51)  # s^-1; fixed R_trap sweep
THRESHOLDS = (0.01, 0.1, 0.5)  # relative moves of Re chi_NL to report
TIMING_DENSITY = 64  # points per decade of the timed tables


def _setup():
    basis = production_basis()
    sup = build_superoperators(basis)
    rates = collision_rates(basis, "D2", TEMPERATURE, WAIST)
    delta = core_detuning(basis, DETUNING)
    n_velocity = default_velocity_points(
        basis, "D2", rates, delta, doppler_tolerance(basis.wavelength["D2"])
    )
    mesh = tuple(jnp.asarray(a) for a in doppler_mesh(n_velocity))
    common = {"basis": basis, "sup": sup, "line": "D2", "delta": delta, "mesh": mesh}
    return basis, rates, n_velocity, common


def _at_rate(intensity, rate, *, rates, common):
    """(<n_e>, chi(I), chi(0)) at a fixed R_trap."""
    trapped = rates._replace(trapping=rate)
    return (
        excited_population(intensity, rates=trapped, **common),
        susceptibility(intensity, rates=trapped, **common),
        linear_susceptibility(rates=trapped, **common),
    )


def _closure(intensity, factor, *, rates, common):
    point = trapping_fixed_point(intensity, factor=factor, rates=rates, **common)
    population, chi, linear = _at_rate(intensity, point.rate, rates=rates, common=common)
    return point.rate, point.steps, point.converged, population, chi, linear


def _crossing(x, y, level):
    """First x where |y| reaches level, linear between samples; nan if never."""
    above = np.nonzero(np.abs(y) >= level)[0]
    if above.size == 0:
        return np.nan
    elif above[0] == 0:
        return x[0]
    else:
        i = above[0]
        a, b = np.abs(y[i - 1]), np.abs(y[i])
        return x[i - 1] + (level - a) / (b - a) * (x[i] - x[i - 1])


def closure_sweep(rates, common, gamma):
    closure = jax.jit(
        jax.vmap(functools.partial(_closure, rates=rates, common=common), (None, 0))
    )
    chi_zero = complex(linear_susceptibility(rates=rates, **common))
    for intensity in INTENSITIES:
        rate, steps, converged, population, chi, linear = (
            np.asarray(a) for a in closure(intensity, jnp.asarray(FACTORS))
        )
        index = (chi - chi_zero).real
        d_index = index / index[0] - 1
        d_abs = chi.imag / chi.imag[0] - 1
        shift = (linear - chi_zero).real / index[0]  # linear shift chi(0, R) - chi(0, 0)
        saturation = (chi - linear).real / index[0] - 1  # chi(I, R) - chi(0, R) vs f = 0
        print(f"\n## Closure, I = {intensity:.1e} W/m^2 (reference chi(0, R = 0))")
        print(
            f"f = 0: <n_e> = {population[0]:.4e}, Re chi_NL = {index[0]:.5e}, "
            f"Im chi = {chi.imag[0]:.5e}; all converged: {bool(converged.all())}, "
            f"max steps {int(steps.max())}"
        )
        print("| f | <n_e> | R_trap,F=1, F=2 (s^-1) | d Re chi_NL | = linear shift | + saturation | d Im chi |")
        print("|---|---|---|---|---|---|---|")
        for f in (0.1, 0.3, 0.5, INDICATIVE_FACTOR, 0.8, 0.9, 0.99, 0.999):
            k = int(np.argmin(np.abs(FACTORS - f)))
            print(
                f"| {FACTORS[k]:.4f} | {population[k]:.4e} | {rate[k, 0]:.4e}, {rate[k, 1]:.4e} | "
                f"{d_index[k]:+.4f} | {shift[k]:+.4f} | {saturation[k]:+.4f} | {d_abs[k]:+.4f} |"
            )
        for level in THRESHOLDS:
            f_level = _crossing(FACTORS, d_index, level)
            r_level = np.array([np.interp(f_level, FACTORS, column) for column in rate.T])
            print(
                f"Re chi_NL moves by {level:.0%} at f = {f_level:.4f}, R_trap,F = "
                f"{np.array2string(r_level, precision=3)} s^-1 = "
                f"{np.array2string(r_level / float(rates.transit), precision=3)} Gamma_t = "
                f"{np.array2string(r_level / float(rates.ground_relaxation), precision=3)} R_SE"
            )
        weak = population[0] * (gamma + float(rates.transit)) / (
            gamma + float(rates.transit) - FACTORS * gamma
        )
        k = int(np.argmin(np.abs(FACTORS - 0.5)))
        print(f"<n_e>(0.5) / photon-balance weak-field form: {population[k] / weak[k]:.4f}")


def fixed_sweep(rates, common):
    at_rate = jax.jit(
        jax.vmap(functools.partial(_at_rate, rates=rates, common=common), (None, 0))
    )
    for intensity in INTENSITIES:
        population, chi, chi_zero = (
            np.asarray(a) for a in at_rate(intensity, jnp.asarray(RATES_FIXED))
        )
        bare = _at_rate(intensity, 0.0, rates=rates, common=common)
        bare_index = complex(bare[1] - bare[2]).real
        index = (chi - chi_zero).real
        d_index = index / bare_index - 1
        d_abs = chi.imag / complex(bare[1]).imag - 1
        d_linear = chi_zero.real / complex(bare[2]).real - 1
        print(f"\n## Fixed R_trap, I = {intensity:.1e} W/m^2 (reference chi(0, R_trap))")
        print("| R_trap (s^-1) | <n_e> | d Re chi_NL | d Im chi | d Re chi(0) |")
        print("|---|---|---|---|---|")
        for r in (1e3, 1e4, 1e5, 1e6, 1e7, 1e8):
            k = int(np.argmin(np.abs(np.log(RATES_FIXED / r))))
            print(
                f"| {RATES_FIXED[k]:.1e} | {population[k]:.4e} | {d_index[k]:+.4f} | "
                f"{d_abs[k]:+.4f} | {d_linear[k]:+.2e} |"
            )
        for level in THRESHOLDS:
            r_level = 10 ** _crossing(np.log10(RATES_FIXED), d_index, level)
            print(
                f"Re chi_NL moves by {level:.0%} at R_trap = {r_level:.3e} s^-1 = "
                f"{r_level / float(rates.transit):.3g} Gamma_t = "
                f"{r_level / float(rates.ground_relaxation):.3g} R_SE"
            )


def float32_check(rates, common):
    print("\n## float32 solver")
    for intensity in INTENSITIES:
        for factor in (INDICATIVE_FACTOR, 0.9):
            single = trapping_fixed_point(
                intensity, factor=factor, rates=rates, solver="float32", **common
            )
            double = trapping_fixed_point(intensity, factor=factor, rates=rates, **common)
            print(
                f"I = {intensity:.1e}, f = {factor}: float32 {int(single.steps)} steps "
                f"(converged {bool(single.converged)}), float64 {int(double.steps)} steps; "
                f"R rel diff {np.max(np.abs(np.asarray(single.rate) / np.asarray(double.rate) - 1)):.2e}"
            )
    kwargs = {"points_per_decade": TIMING_DENSITY, "trapping_factor": INDICATIVE_FACTOR}
    single = build_chi_table(TEMPERATURE, WAIST, DETUNING, solver="float32", **kwargs)
    double = build_chi_table(TEMPERATURE, WAIST, DETUNING, solver="float64", **kwargs)
    print(
        f"f = {INDICATIVE_FACTOR} table, 64 ppd: max |chi32 / chi64 - 1| = "
        f"{np.max(np.abs(single.chi / double.chi - 1)):.2e}"
    )


def timings():
    print(
        f"\n## Table timings (64 points per decade, 385 nodes; second call, compiled); "
        f"{platform.machine()} {platform.system()}, {os.cpu_count()} CPUs, jax {jax.__version__}, "
        f"devices {jax.devices()}"
    )
    for factor in (0.0, INDICATIVE_FACTOR):
        kwargs = {"points_per_decade": TIMING_DENSITY, "trapping_factor": factor}
        build_chi_table(TEMPERATURE, WAIST, DETUNING, **kwargs)
        start = time.perf_counter()
        table = build_chi_table(TEMPERATURE, WAIST, DETUNING, **kwargs)
        print(
            f"f = {factor}: {time.perf_counter() - start:.2f} s ({table.method}, "
            f"n_velocity {table.n_velocity}, solver {table.solver})"
        )


def main():
    basis, rates, n_velocity, common = _setup()
    gamma = basis.decay_rate["D2"]
    print(f"n_velocity = {n_velocity}; Gamma = {gamma:.4e}, Gamma_t = {float(rates.transit):.4e}, "
          f"R_SE = {float(rates.ground_relaxation):.4e}, Gamma_self = {float(rates.self_broadening):.4e} s^-1")
    print(f"Gamma_self / (Gamma + Gamma_self) = {float(rates.self_broadening) / (gamma + float(rates.self_broadening)):.4f}")
    closure_sweep(rates, common, gamma)
    fixed_sweep(rates, common)
    float32_check(rates, common)
    timings()


if __name__ == "__main__":
    main()
