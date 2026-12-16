"""M0 audit: tier-1 chi against the resonance collisions of the excited state, excitation transfer included.

Not in the model. Rates from the Carrington-Stacey-Cooper model recomputed in deep_excited_theory.md
(section 2 table, section 3 maps), nuclear spin a spectator. With f the Doppler-averaged excited
fraction, per atom of a velocity class:

  excited atom, rate (1 - f):
    elastic     d rho_e = - sum_{k=1..3} g_k Pi_k[rho_e]            (same atom, J multipoles relax)
    transfer    d rho_e = - g_0 rho_e ;  d rho_g = + g_0 Down[rho_e]  (the atom falls to the ground state)
  ground atom, rate f:
    swap in     d rho_g = - g_0 rho_g ;  d rho_e = + g_0 Up[rho_g]   (it takes the excitation of a partner)
    depolarise  d rho_g = g_d (1_J/2 x Tr_J rho_g - rho_g)           (collision without swap)

Down and Up act on the electron alone: isotropic J plus MEMORY of the population-normalised
orientation. The partner's own multipoles carried over (r_k = -0.24, 0.014, 0.0085) are left out:
its mean orientation is zero under pi light and its alignment enters at 1.4 %. f is solved
self-consistently per intensity. Velocity: every atom keeps its own class (the excitation moves,
the atoms do not), so the classes couple through f only.

Checks before any number: T^1_0 = J_z / |J_z| for both J; Down and Up conserve the trace and keep a
stretched state positive; each term conserves the trace and stays in the Delta m = 0 sector; the
weak-field chi of the full model equals the base model's (the linear response has no excited state);
the fixed point on f is converged.

Usage (alkalichi checkout): uv run --no-sync python <this file>
"""

import dataclasses
import functools

import numpy as np
from sympy import Rational
from sympy.physics.wigner import clebsch_gordan

from alkalichi import liouvillian
from alkalichi.basis import build_basis
from alkalichi.doppler import doppler_mesh
from alkalichi.susceptibility import (
    collision_rates,
    core_detuning,
    excited_population,
    linear_susceptibility,
    susceptibility,
)
from m0_excited_mixing import CHECK_VELOCITIES, DETUNING, INTENSITY, TEMPERATURE, WAIST
from m0_spectator_mixing import EXCITED_J, GROUND_J, LINE, coupling, projections, relax_block

# Rates over the D2 self-broadening FWHM Gamma_self; deep_excited_theory.md section 2, column "Ratio"
TRANSFER = 0.436  # g_0: excitation transfer to the partner
ELASTIC = (0.123, 0.174, 0.219)  # g_k, k = 1, 2, 3: destruction minus transfer
DESTRUCTION = (0.559, 0.610, 0.655)  # k = 1, 2, 3: total, for the "all on the same atom" reference row
GROUND_DEPOLARISATION = 1.325 / 9.233  # g_d: partner's ground orientation destroyed without swap
MEMORY = 0.576  # population-normalised orientation kept by Down and by Up; same file, section 2
RATE_SCALES = (0.8, 1.2)  # measured k = 1 rate within 20 % of the model (Gallagher & Lewis, PRA 10, 231)
WEAK_INTENSITY = 1e-3  # W/m^2; linear-response check
WEAK_TOLERANCE = 1e-6  # relative, on chi
FRACTION_TOLERANCE = 1e-6  # relative, fixed point on f
MAX_ITERATIONS = 30
IDENTITY_TOLERANCE = 1e-12  # operator identities


def tensors(spin, rank):
    """Orthonormal spherical tensors T^k_q of a spin, q = -k..k, as (2k+1, 2J+1, 2J+1)."""
    values = projections(spin)
    out = np.zeros((2 * rank + 1, len(values), len(values)))
    for q in range(-rank, rank + 1):
        for a, m_a in enumerate(values):
            for b, m_b in enumerate(values):
                sign = (-1) ** int(spin - m_b)
                out[q + rank, a, b] = sign * float(clebsch_gordan(spin, spin, rank, m_a, -m_b, q))
    return out


def check_orientation_sign(spin):
    """T^1_0 is J_z over its norm, so MEMORY > 0 keeps the sign of <J_z>."""
    values = np.array([float(m) for m in projections(spin)])
    error = np.max(np.abs(tensors(spin, 1)[1] - np.diag(values) / np.linalg.norm(values)))
    assert error < IDENTITY_TOLERANCE, error


def electron_map(block, u_source, u_target, t_source, t_target, weight):
    """Replace the electron of a block (coupled basis): isotropic target J plus weight times the orientation."""
    n_source, n_target = t_source.shape[-1], t_target.shape[-1]
    n_i = block.shape[0] // n_source
    uncoupled = (u_source.T @ block @ u_source).reshape(n_i, n_source, n_i, n_source)
    nuclear = np.einsum("iaja->ij", uncoupled)
    out = np.einsum("ij,ab->iajb", nuclear, np.eye(n_target) / n_target)
    orientation = np.einsum("qab,iajb->qij", t_source, uncoupled)
    out = out + weight * np.einsum("qab,qij->iajb", t_target, orientation)
    return u_target @ out.reshape(n_i * n_target, n_i * n_target) @ u_target.T


def block_superoperator(n, source, target, block_map):
    """Complex superoperator (row-major vec): rho[source, source] -> block_map(...) at [target, target]."""
    out = np.zeros((n * n, n * n), dtype=complex)
    rows = (target[:, None] * n + target[None, :]).reshape(-1)
    for a, i in enumerate(source):
        for b, j in enumerate(source):
            unit = np.zeros((source.size, source.size))
            unit[a, b] = 1.0
            out[rows, i * n + j] = block_map(unit).reshape(-1)
    return out


def identity_block(block):
    return block


@dataclasses.dataclass(frozen=True)
class Maps:
    """Electron maps of one basis: couplings, rank-1 tensors and the orientation weights."""

    excited: np.ndarray
    ground: np.ndarray
    u_excited: np.ndarray
    u_ground: np.ndarray
    down: functools.partial
    up: functools.partial
    randomise: functools.partial


def build_maps(basis):
    excited, ground = np.asarray(basis.excited[LINE]), np.asarray(basis.ground)
    u_excited, u_ground = coupling(basis, excited, EXCITED_J), coupling(basis, ground, GROUND_J)
    t_excited, t_ground = tensors(EXCITED_J, 1), tensors(GROUND_J, 1)
    # p_1 = rho^1 / rho^0 and rho^0 = Tr / sqrt(2J+1): rho_g^1 = MEMORY sqrt(2) rho_e^1 and back
    down = functools.partial(
        electron_map,
        u_source=u_excited,
        u_target=u_ground,
        t_source=t_excited,
        t_target=t_ground,
        weight=MEMORY * np.sqrt(2.0),
    )
    up = functools.partial(
        electron_map,
        u_source=u_ground,
        u_target=u_excited,
        t_source=t_ground,
        t_target=t_excited,
        weight=MEMORY / np.sqrt(2.0),
    )
    randomise = functools.partial(
        electron_map,
        u_source=u_ground,
        u_target=u_ground,
        t_source=t_ground,
        t_target=t_ground,
        weight=0.0,
    )
    return Maps(excited, ground, u_excited, u_ground, down, up, randomise)


def check_maps(maps):
    """Down and Up conserve the trace and keep the stretched states positive."""
    for block_map, size in ((maps.down, maps.excited.size), (maps.up, maps.ground.size)):
        rng = np.random.default_rng(0)
        block = rng.normal(size=(size, size))
        block = block + block.T
        assert abs(np.trace(block_map(block)) - np.trace(block)) < IDENTITY_TOLERANCE
    for block_map, u_source in ((maps.down, maps.u_excited), (maps.up, maps.u_ground)):
        stretched = np.outer(u_source[:, 0], u_source[:, 0])  # m_I and m_J both maximal
        lowest = np.linalg.eigvalsh(block_map(stretched)).min()
        assert lowest > -IDENTITY_TOLERANCE, lowest


def elastic_term(basis, maps, rates):
    """Same-atom relaxation of the excited J multipoles at the given rate per rank."""
    relax = functools.partial(relax_block, u_excited=maps.u_excited, rates=rates)
    return block_superoperator(len(basis.labels), maps.excited, maps.excited, relax)


def transfer_out_term(basis, maps):
    """Unit rate: the excited atom hands its excitation over and falls to the ground state."""
    n = len(basis.labels)
    return block_superoperator(n, maps.excited, maps.ground, maps.down) - block_superoperator(
        n, maps.excited, maps.excited, identity_block
    )


def swap_in_term(basis, maps):
    """Unit rate: the ground atom takes the excitation of a partner."""
    n = len(basis.labels)
    return block_superoperator(n, maps.ground, maps.excited, maps.up) - block_superoperator(
        n, maps.ground, maps.ground, identity_block
    )


def ground_depolarisation_term(basis, maps):
    """Unit rate: the electron of a ground atom is randomised, its nucleus kept."""
    n = len(basis.labels)
    return block_superoperator(n, maps.ground, maps.ground, maps.randomise) - block_superoperator(
        n, maps.ground, maps.ground, identity_block
    )


def to_sector(basis, term):
    """A complex superoperator in the real coordinates of the basis' sector; it must conserve the trace and the sector."""
    n = len(basis.labels)
    trace = term.reshape(n, n, n * n)[np.arange(n), np.arange(n)].sum(axis=0)
    assert np.max(np.abs(trace)) < IDENTITY_TOLERANCE, np.max(np.abs(trace))
    full = liouvillian.build_full_superoperators(basis)
    keep = np.arange(n * n)[liouvillian.polarisation_sector(basis, dict(full.axes))]
    v, w = liouvillian.hermitian_maps(n)
    real = liouvillian.to_real(term, v, w)
    outside = np.setdiff1d(np.arange(n * n), keep)
    leak = np.max(np.abs(real[np.ix_(outside, keep)]))
    assert leak < IDENTITY_TOLERANCE, leak
    return real[np.ix_(keep, keep)]


@dataclasses.dataclass(frozen=True)
class Model:
    """One variant: the terms of an excited atom (rate 1 - f) and of a ground atom (rate f), s^-1."""

    name: str
    excited_atom: np.ndarray
    ground_atom: np.ndarray


def with_fraction(sup, model, fraction):
    constant = sup.constant + (1.0 - fraction) * model.excited_atom + fraction * model.ground_atom
    return dataclasses.replace(sup, constant=constant)


def excited_fraction(intensity, sup, solve):
    return float(excited_population(intensity, sup=sup, **solve))


def fixed_point(intensity, sup, model, solve):
    """Self-consistent excited fraction f and the superoperators that carry it."""
    fraction = excited_fraction(intensity, sup, solve)
    for _ in range(MAX_ITERATIONS):
        dressed = with_fraction(sup, model, fraction)
        new = excited_fraction(intensity, dressed, solve)
        settled = abs(new - fraction) <= FRACTION_TOLERANCE * new
        fraction = new
        if settled:
            return fraction, with_fraction(sup, model, fraction)
    raise RuntimeError(f"fixed point on f not converged at {intensity} W/m^2: {fraction}")


def nonlinear_chi(intensity, sup, model, solve):
    """chi(I) - chi(0) and the excited fraction of one variant at one intensity."""
    fraction, dressed = fixed_point(intensity, sup, model, solve)
    dark = linear_susceptibility(sup=with_fraction(sup, model, 0.0), **solve)
    return complex(susceptibility(intensity, sup=dressed, **solve)) - complex(dark), fraction


def check_weak_field(sup, model, solve):
    """The linear response involves no excited state: chi of the variant equals the base chi."""
    base = complex(susceptibility(WEAK_INTENSITY, sup=sup, **solve))
    dressed = with_fraction(sup, model, 0.0)
    error = abs(complex(susceptibility(WEAK_INTENSITY, sup=dressed, **solve)) - base) / abs(base)
    assert error < WEAK_TOLERANCE, error
    return error


def build_models(basis, gamma_self):
    maps = build_maps(basis)
    check_maps(maps)
    zero = np.zeros_like(to_sector(basis, transfer_out_term(basis, maps)))
    elastic = gamma_self * to_sector(basis, elastic_term(basis, maps, ELASTIC))
    same_atom = gamma_self * to_sector(basis, elastic_term(basis, maps, DESTRUCTION))
    out = gamma_self * TRANSFER * to_sector(basis, transfer_out_term(basis, maps))
    swap = gamma_self * TRANSFER * to_sector(basis, swap_in_term(basis, maps))
    depolarise = gamma_self * GROUND_DEPOLARISATION * to_sector(basis, ground_depolarisation_term(basis, maps))
    models = [
        Model("all destruction on the same atom", same_atom, zero),
        Model("elastic only", elastic, zero),
        Model("transfer only", out, swap),
        Model("elastic + transfer", elastic + out, swap),
        Model("full (+ ground depolarisation)", elastic + out, swap + depolarise),
    ]
    full = models[-1]
    models += [
        Model(f"full, rates x{scale}", scale * full.excited_atom, scale * full.ground_atom)
        for scale in RATE_SCALES
    ]
    return models


def main():
    check_orientation_sign(EXCITED_J)
    check_orientation_sign(GROUND_J)
    basis = build_basis("Rb87", (LINE,), "zeeman")
    sup = liouvillian.build_superoperators(basis)
    rates = collision_rates(basis, LINE, TEMPERATURE, WAIST)
    solve = {
        "basis": basis,
        "line": LINE,
        "delta": core_detuning(basis, DETUNING),
        "rates": rates,
        "mesh": doppler_mesh(CHECK_VELOCITIES),
    }
    models = build_models(basis, float(rates.self_broadening))
    none = Model("base", np.zeros_like(sup.constant), np.zeros_like(sup.constant))
    base = [nonlinear_chi(i, sup, none, solve) for i in INTENSITY]
    print("I (W/m^2):", INTENSITY)
    print("base Re chi_NL:", [f"{c.real:.4e}" for c, _ in base], "f:", [f"{f:.3e}" for _, f in base])
    print("variant | Re chi_NL ratio | Im chi_NL ratio | f ratio", flush=True)
    for model in models:
        weak = check_weak_field(sup, model, solve)
        rows = [nonlinear_chi(i, sup, model, solve) for i in INTENSITY]
        print(
            f"{model.name:33s} | "
            + " ".join(f"{c.real / b.real:6.3f}" for (c, _), (b, _) in zip(rows, base, strict=True))
            + " | "
            + " ".join(f"{c.imag / b.imag:6.3f}" for (c, _), (b, _) in zip(rows, base, strict=True))
            + " | "
            + " ".join(f"{f / g:6.3f}" for (_, f), (_, g) in zip(rows, base, strict=True))
            + f" | weak-field error {weak:.1e}",
            flush=True,
        )


if __name__ == "__main__":
    main()
