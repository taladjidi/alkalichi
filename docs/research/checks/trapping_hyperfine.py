"""Hyperfine-resolved trapped light against the flat trapped spectrum, tier 1 on axis.

One-off calculation record (not part of alkalichi), 2026-12-11. Question: Rates.trapping
took the trapped D2 light as spectrally flat over the whole line, so every ground sublevel
absorbed at R_trap whatever its F. The 87Rb F = 1 and F = 2 components are
6.8 GHz apart, about 11 Doppler FWHM, so each traps as its own line (Huennekens & Colbert,
JQSRT 41, 439 (1989),
https://www.lehigh.edu/~jph7/website/Publications/OnRadiativeTransport.pdf): the photons of a
component are re-absorbed only by atoms of its own ground F, at the rate its own
emission feeds. How much does that change chi on axis?

Both variants re-absorb the same share c of the spontaneous D2 emission (local closure, as
susceptibility.trapping_fixed_point):
- flat: the model, Rates.trapping = R on D2, R from trapping_mixing.photon_state (mixing
  off), c = R <net absorption> / <spontaneous emission> of that state;
- split: rates (R_1, R_2) on the F = 1 and F = 2 groups of liouvillian.trapping_complex
  (decay jumps P_F J, absorption jumps K P_F), solved so that each component re-absorbs the
  share c of its own spontaneous emission.
"flat split" is the split operators at R_1 = R_2 = R. Since trapping_complex is per F, a
single Rates.trapping = R is this operator, so "flat" and "flat split" agree to rounding;
the first run, on the whole-line operator with its cross-F terms, found them 6e-4 apart at
most and the split chi within 8.3e-4 of today's.
D1 untrapped, defect at trapping_mixing.DEFECT_INTENSITIES.

Usage (scratch copy of the repo, its own venv):
    uv run --no-sync python docs/research/checks/trapping_hyperfine.py
"""

import functools
import math
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from alkalichi.liouvillian import (
    build_full_superoperators,
    hermitian_maps,
    polarisation_sector,
    restrict,
    trapping_complex,
)
from alkalichi.pumping import TWO_BEAM_LINES, TWO_BEAM_POLARISATION
from alkalichi.steady import Drive, assemble_drives, steady_state
from alkalichi.susceptibility import (
    chi_prefactor,
    rabi_frequency,
    velocity_class_drives,
)
from scipy import optimize

sys.path.insert(0, str(Path(__file__).parent))
import trapping_mixing as tm

GROUND_F = (1, 2)  # 87Rb ground hyperfine levels
ROOT_TOLERANCE = 1e-10  # xtol in ln R_F
ROOT_METHODS = ("hybr", "lm")  # scipy root methods, tried in turn
START_SPREADS = (1.0, 10.0)  # starts (R / s, R s) of the split rates
RESIDUAL_LIMIT = 1e-9  # accepted max |relative photon imbalance| of a component


def ground_mask(basis, f):
    """Diagonal projector on the ground levels of hyperfine F."""
    keep = [int(i) for i in basis.ground if basis.labels[int(i)].f == f]
    mask = np.zeros(basis.energy.size)
    mask[keep] = 1.0
    return np.diag(mask)


def split_side(basis):
    """Restricted real per-F trapping operators, the complex ones, and the kept coordinates."""
    full = build_full_superoperators(basis, None, TWO_BEAM_POLARISATION)
    keep = polarisation_sector(basis, dict(full.axes))
    v, _ = hermitian_maps(basis.energy.size)
    complex_ops = dict(zip(GROUND_F, trapping_complex(basis, "D2"), strict=True))
    sup = restrict(full, keep)
    return tuple(jnp.asarray(m) for m in sup.trapping["D2"]), complex_ops, keep, v


def class_state(velocity, r, *, drives, sup, rates, ops):
    """Steady state x of one velocity class with split rates r = (R_1, R_2)."""
    widths = {line: rates[line].doppler_width for line in TWO_BEAM_LINES}
    shifted = velocity_class_drives(drives, widths, velocity)
    first = rates[TWO_BEAM_LINES[0]]
    liouvillian = assemble_drives(sup, shifted, first.transit, first.ground_relaxation)
    liouvillian = liouvillian + r[0] * ops[0] + r[1] * ops[1]
    return steady_state(liouvillian, first.transit * sup.thermal, sup.trace_row)


def mean_state(r, *, velocity, weight, **kw):
    """Doppler-averaged x at split rates r."""
    per_class = jax.vmap(functools.partial(class_state, r=r, **kw))(velocity)
    return weight @ per_class


def density_matrix(x, keep, v, n):
    """Rho (n, n) from the kept real coordinates x."""
    full = np.zeros(n * n)
    full[keep] = np.asarray(x)
    return (v @ full).reshape(n, n)


def balance(rho, basis, complex_ops):
    """(net absorption per unit R_F, spontaneous D2 emission) onto each ground F, s^-1."""
    gamma = basis.decay_rate["D2"]
    absorbed, emitted = [], []
    for f in GROUND_F:
        mask = ground_mask(basis, f)
        change = (complex_ops[f] @ rho.reshape(-1)).reshape(rho.shape)
        absorbed.append(-float(np.trace(mask @ change).real))
        gain = sum(mask @ j @ rho @ j.conj().T @ mask for j in basis.decay["D2"])
        emitted.append(gamma * float(np.trace(gain).real))
    return np.array(absorbed), np.array(emitted)


def drives_for(atom, defect, trapped):
    """Two-beam drives on axis with Rates.trapping = trapped on D2 only, and the Rabi rates."""
    basis, _, rates, delta, _ = atom
    intensities = (tm.GAUSSIAN_EXPONENT * tm.POWER / (math.pi * tm.WAIST**2), defect)
    rabi = {
        line: rabi_frequency(intensity, basis.reduced_dipole[line])
        for line, intensity in zip(TWO_BEAM_LINES, intensities, strict=True)
    }
    drives = tuple(
        Drive(line, delta[line], rabi[line], rates[line].self_broadening, trap)
        for line, trap in zip(TWO_BEAM_LINES, (trapped, 0.0), strict=True)
    )
    return drives, rabi


def chi_of(x, atom, rabi):
    """(chi_D2, chi_D1) from the Doppler-averaged x."""
    basis, sup, rates, _, _ = atom
    return tuple(
        complex(
            chi_prefactor(rates[line].density, basis.reduced_dipole[line])
            * (sup.readout[line] @ x)
            / rabi[line]
        )
        for line in TWO_BEAM_LINES
    )


def summary(x, atom, side):
    """Ground F populations, D2 excited fraction, absorption per unit R_F and emission."""
    basis = atom[0]
    _, complex_ops, keep, v = side
    rho = density_matrix(x, keep, v, basis.energy.size)
    populations = [float(np.trace(ground_mask(basis, f) @ rho).real) for f in GROUND_F]
    excited = float(sum(rho[int(i), int(i)].real for i in basis.excited["D2"]))
    absorbed, emitted = balance(rho, basis, complex_ops)
    return populations, excited, absorbed, emitted


def split_residual(log_r, state, atom, side, share):
    """R_F absorbed_F / (c emitted_F) - 1 for both components."""
    r = np.exp(log_r)
    _, _, absorbed, emitted = summary(state(jnp.asarray(r)), atom, side)
    return r * absorbed / (share * emitted) - 1.0


def solve_split(state, atom, side, share, rate):
    """Root of split_residual over ROOT_METHODS and START_SPREADS, or None."""
    for spread in START_SPREADS:
        for method in ROOT_METHODS:
            root = optimize.root(
                split_residual,
                np.log([rate / spread, rate * spread]),
                args=(state, atom, side, share),
                method=method,
                options={"xtol": ROOT_TOLERANCE},
            )
            if root.success and np.abs(root.fun).max() < RESIDUAL_LIMIT:
                return root
    return None


def report(atom, side, bound, defect):
    """Print flat, flat split and split states and chi at one bound and defect intensity."""
    _, sup, rates, _, (velocity, weight) = atom
    rate = tm.photon_state(bound, (0.0, 0.0))["rates"][0]
    common = {
        "velocity": jnp.asarray(velocity),
        "weight": jnp.asarray(weight),
        "sup": sup,
        "rates": rates,
        "ops": side[0],
    }
    flat_drives, rabi = drives_for(atom, defect, rate)
    split_drives, _ = drives_for(atom, defect, 0.0)
    flat = mean_state(jnp.zeros(2), drives=flat_drives, **common)
    state = jax.jit(functools.partial(mean_state, drives=split_drives, **common))
    populations, excited, absorbed, emitted = summary(flat, atom, side)
    share = rate * absorbed.sum() / emitted.sum()
    root = solve_split(state, atom, side, share, rate)
    if root is None:
        print(f"\n=== {bound}, defect {defect:.1e} W/m^2: split root not found")
        return
    else:
        split_rates = np.exp(root.x)
    states = {
        "flat": flat,
        "flat split": state(jnp.asarray([rate, rate])),
        "split": state(jnp.asarray(split_rates)),
    }
    print(
        f"\n=== {bound}, defect {defect:.1e} W/m^2: R_trap = {rate:.4e} s^-1, c = {share:.5f}, "
        f"split (R_1, R_2) = ({split_rates[0]:.4e}, {split_rates[1]:.4e}), "
        f"residual {np.abs(root.fun).max():.1e}"
    )
    chi = {name: chi_of(x, atom, rabi) for name, x in states.items()}
    for name, x in states.items():
        populations, excited, absorbed, emitted = summary(x, atom, side)
        print(
            f"  {name:10s}: p_F = ({populations[0]:.4f}, {populations[1]:.4f}), "
            f"n_D2 = {excited:.4f}, emitted on F = ({emitted[0]:.4e}, {emitted[1]:.4e}) s^-1"
        )
        for k, line in enumerate(TWO_BEAM_LINES):
            d = chi[name][k] - chi["flat"][k]
            base = chi["flat"][k]
            print(
                f"    chi_{line} = {chi[name][k]:.4e}; - flat over |flat| = "
                f"({d.real / abs(base.real):+.3e}, {d.imag / abs(base.imag):+.3e})"
            )


def main():
    atom = tm.atom_side()
    side = split_side(atom[0])
    for bound in tm.BOUNDS:
        for defect in tm.DEFECT_INTENSITIES:
            report(atom, side, bound, defect)


if __name__ == "__main__":
    main()
