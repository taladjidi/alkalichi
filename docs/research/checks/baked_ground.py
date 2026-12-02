"""Spike "baked": ground populations as the only state of a tier-3 test atom.

One-off calculation record (not part of alkalichi). Question: if the fast optical degrees of
freedom are eliminated from the OBE and each test atom carries only its ground-state
populations s (spec14 adds the 6 real F=1 / F=2 coherences of the dm = 0 sector), how wrong is the result against the full OBE (alkalichi.trajectory) along real
atom paths, and how fast is a step?

Reduced generators at fixed (Omega, delta), with x = (s, f), s the ground populations, f the
other real coordinates, tier-3 rates (transit = 0: dx/dt = L x, no affine part):
    G0 = L_ss - L_sf L_ff^-1 L_fs,                 lift f = H0 s, H0 = -L_ff^-1 L_fs
    G1 = (1 + M)^-1 G0, M = L_sf L_ff^-2 L_fs,      lift H1 = H0 - L_ff^-2 L_fs G1
    spectral: the n_s eigenvalues of L of smallest modulus, eigenvectors V, C = V[slow],
              G = C diag(lambda) C^-1, lift H = V[fast] C^-1.
G0 conserves sum(s); G1 conserves the physical trace sum(s) + trace(H0 s) = 1.(1 + M) s.
Readout (alkalichi.trajectory.readout) of the reduced atom: q s with q = r[fast] H.

Carry across a field change (Omega, delta of the step differ from the previous step's):
    none: s unchanged;  exact: s <- Lt(new) R(old) s, R = [I; H] the lift, Lt the projector
    ((1 + M)^-1 [I, -L_sf L_ff^-1] for G1, rows C U of inv(V) for spectral);
    first: s <- s - Lt(mid) (R(new) - R(old)) s, tabulable as a connection A = Lt dR/dOmega.
Collisions (Doppler jump) use exact; a wall reset in the field projects rho_th with Lt.
The step and its readout integral are exact for the constant generator (augmented exp).

Usage (scratch copy of the repo, its own venv; JSON lines on stdout):
    uv run --no-sync python docs/research/checks/baked_ground.py crossing --power 1 --detuning -2e9
    uv run --no-sync python docs/research/checks/baked_ground.py events --detuning 0
    uv run --no-sync python docs/research/checks/baked_ground.py counts
    uv run --no-sync python docs/research/checks/baked_ground.py table --power 1
    uv run --no-sync python docs/research/checks/baked_ground.py spread --power 1 --detuning -2e9
    uv run --no-sync python docs/research/checks/baked_ground.py speed --atoms 100000 --n 8
    uv run --no-sync python docs/research/checks/baked_ground.py float32 --detuning -2e9
"""

import argparse
import functools
import json
import math
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from alkalichi.basis import build_basis
from alkalichi.liouvillian import build_superoperators, delta_m_sector
from alkalichi.rates import most_probable_speed
from alkalichi.steady import assemble_liouvillian
from alkalichi.susceptibility import collision_rates, core_detuning, rabi_frequency
from alkalichi.table import production_basis
from alkalichi.trajectory import (
    PADE13_COEFFICIENTS,
    PADE13_THETA,
    matrix_exponential,
    thermal_states,
)

jax.config.update("jax_enable_x64", True)

LINE = "D2"  # driven line; owner reference F2_F3p (reference_model.md section 1)
TEMPERATURE = 423.15  # K; 150 C, owner cell (reference_model.md section 1)
WAIST = 2.23e-3  # m; 1/e^2 intensity radius, owner beam (reference_model.md section 1)
POWERS = (0.01, 0.1, 1.0)  # W; total beam power, brief
LAB_DETUNINGS = (-2e9, 0.0)  # Hz from F=2 -> F'=3 (F2_F3p), brief
STEPS = (1e-7, 3e-7, 1e-6)  # s; reduced and full step h, brief
REFERENCE_STEP = 2.5e-8  # s; full-OBE reference step (vs 1e-8: 1.1e-6 relative readout, NOTES.md)
MARK = 3e-6  # s; populations are compared at multiples of MARK, common to every h
PATH_HALF = 3.0  # waists; straight paths run from -PATH_HALF to +PATH_HALF waists
IMPACTS = (0.0, 0.7)  # waists; impact parameters of the straight paths
TRANSVERSE_SPEEDS = (150.0, 450.0)  # m/s; speeds across the beam
AXIAL_NODES = 7  # Gauss-Hermite nodes in v_z / u (odd: v_z = 0 is a node)
GAUSSIAN_POWER = 2.0  # I0 = 2 P / (pi w^2) for a Gaussian beam of 1/e^2 radius w
IMAG_ATOL = 1e-6  # relative; the spectral generator must be real (conjugate pairs kept whole)
# Models: (name, slow set, reduction); carries: how the slow state crosses a field change.
MODELS = ("G0", "G1", "spec8", "spec14")
CARRIES = ("none", "first", "exact")
# Transport runs (alkalichi.transport): default kinetics, and a stress run with walls in the
# beam wings and 10x collisions so that resets and Doppler jumps happen in strong field.
SEED = 0  # PRNG seed


def cell(isotope: str = "Rb87"):
    """Basis, superoperators (delta-m = 0 sector) and tier-3 rates (transit = 0)."""
    if isotope == "Rb87":
        basis = production_basis()
    else:
        basis = build_basis(isotope, (LINE,), "zeeman")
    sup = build_superoperators(basis)
    rates = collision_rates(basis, LINE, TEMPERATURE, WAIST)._replace(transit=0.0)
    return basis, sup, rates


def liouvillians(sup, rates, rabi, detuning) -> np.ndarray:
    """Tier-3 Liouvillians L(Omega, delta), shape (..., m, m), float64 numpy."""
    return np.asarray(
        assemble_liouvillian(
            sup, LINE, detuning, rabi, rates.self_broadening, 0.0, rates.ground_relaxation
        )
    )


def peak_rabi(basis, power: float, waist: float) -> float:
    """Peak Rabi frequency of a Gaussian beam of total power P and 1/e^2 radius w, rad/s."""
    intensity = GAUSSIAN_POWER * power / (math.pi * waist**2)
    return float(rabi_frequency(intensity, basis.reduced_dipole[LINE]))


def ground_pairs(basis) -> np.ndarray:
    """Positions in the sector x of the Re, Im coordinates of ground-ground pairs (equal m)."""
    keep = delta_m_sector(basis)
    n = basis.energy.size
    ground = set(basis.ground.tolist())
    positions, k = [], n
    for i in range(n):
        for j in range(i + 1, n):
            if i in ground and j in ground and basis.labels[i].m == basis.labels[j].m:
                positions.extend((k, k + 1))
            else:
                pass
            k += 2
    return np.searchsorted(keep, positions)


def slow_set(basis, model: str) -> np.ndarray:
    """Slow coordinates of x for a model: ground populations, plus ground pairs for spec14."""
    populations = np.asarray(basis.ground)
    if model == "spec14":
        return np.concatenate([populations, ground_pairs(basis)])
    else:
        return populations


def permutation(size: int, slow: np.ndarray) -> np.ndarray:
    """Order of x with the slow coordinates first."""
    rest = np.setdiff1d(np.arange(size), slow)
    return np.concatenate([slow, rest])


def blocks(matrix: np.ndarray, slow: int):
    """(L_ss, L_sf, L_fs, L_ff) of a batch of permuted generators (slow first)."""
    return (
        matrix[..., :slow, :slow],
        matrix[..., :slow, slow:],
        matrix[..., slow:, :slow],
        matrix[..., slow:, slow:],
    )


class Reduced(NamedTuple):
    """Reduced model at a batch of fields, slow coordinates first.

    Attributes:
        generator: G, (..., n_s, n_s).
        lift: Full state per slow state, R = [I; H], (..., m, n_s).
        project: Left projector Lt with Lt R = 1, (..., n_s, m).
        readout: Complex readout row of the slow state, (..., n_s).
    """

    generator: np.ndarray
    lift: np.ndarray
    project: np.ndarray
    readout: np.ndarray


def schur_zeroth(matrix: np.ndarray, slow: int):
    """G0 = L_ss - L_sf L_ff^-1 L_fs, H0 = -L_ff^-1 L_fs, K0 = -L_sf L_ff^-1 and M."""
    l_ss, l_sf, l_fs, l_ff = blocks(matrix, slow)
    lift = -np.linalg.solve(l_ff, l_fs)
    left = -np.swapaxes(
        np.linalg.solve(np.swapaxes(l_ff, -1, -2), np.swapaxes(l_sf, -1, -2)), -1, -2
    )
    correction = left @ lift  # M = (L_sf L_ff^-1)(L_ff^-1 L_fs) = L_sf L_ff^-2 L_fs
    return l_ss + l_sf @ lift, lift, left, correction


def graph(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    """Stack [top; bottom] along the row axis of a batch."""
    return np.concatenate([top, bottom], axis=-2)


def reduce_schur(matrix: np.ndarray, slow: int, order: int) -> tuple:
    """G0 (order 0) or G1 = (1 + M)^-1 G0 (order 1); lift [I; H], projector (1 + M)^-1 [I, K0].

    The readout lift of G1 is H0 - L_ff^-2 L_fs G1 (first-order slaving); of G0 it is H0.
    """
    zeroth, lift, left, correction = schur_zeroth(matrix, slow)
    eye = np.broadcast_to(np.eye(slow), zeroth.shape)
    normal = eye + correction
    project = np.linalg.solve(normal, np.concatenate([eye, left], axis=-1))
    if order == 0:
        return zeroth, graph(eye, lift), project, graph(eye, lift)
    else:
        first = np.linalg.solve(normal, zeroth)
        twice = np.linalg.solve(blocks(matrix, slow)[3], -lift)
        return first, graph(eye, lift), project, graph(eye, lift - twice @ first)


def reduce_spectral(matrix: np.ndarray, slow: int, by_damping: bool) -> tuple:
    """Exact invariant subspace of the slow eigenvalues, in graph form on the slow coordinates.

    Slow = smallest |lambda| (by_damping False) or smallest |Re lambda| (True: keeps the
    undamped ground hyperfine coherences). R = V C^-1, Lt = C U, G = C diag(lambda) C^-1,
    with V, U the right and left eigenvectors and C = V[slow].

    Raises:
        ValueError: If the subspace is not real (a conjugate pair split at the cut).
    """
    values, vectors = np.linalg.eig(matrix)
    key = np.abs(values.real) if by_damping else np.abs(values)
    order = np.argsort(key, axis=-1)[..., :slow]
    kept = np.take_along_axis(values, order, axis=-1)
    right = np.take_along_axis(vectors, order[..., None, :], axis=-1)
    left = np.take_along_axis(np.linalg.inv(vectors), order[..., :, None], axis=-2)
    coords = right[..., :slow, :]
    generator = coords @ (kept[..., :, None] * np.linalg.inv(coords))
    scale = np.abs(generator).max()
    if np.abs(generator.imag).max() > IMAG_ATOL * scale:
        raise ValueError("slow spectral subspace is not real: a conjugate pair is split")
    else:
        lift = (right @ np.linalg.inv(coords)).real
        return generator.real, lift, (coords @ left).real, lift


def reduce(model: str, matrix: np.ndarray, slow: int):
    """(G, R, Lt, readout lift) of one model on permuted generators."""
    match model:
        case "G0":
            return reduce_schur(matrix, slow, 0)
        case "G1":
            return reduce_schur(matrix, slow, 1)
        case "spec8":
            return reduce_spectral(matrix, slow, by_damping=False)
        case "spec14":
            return reduce_spectral(matrix, slow, by_damping=True)
        case _:
            raise ValueError(f"unknown model {model!r}; known: {MODELS}")


class Cell(NamedTuple):
    """Everything a run needs about the atom, in the permuted order of one model.

    Attributes:
        sup: Superoperators (sector).
        rates: Tier-3 rates.
        order: Permutation of x, slow coordinates first.
        slow: Number of slow coordinates n_s.
        readout: Complex readout row, permuted.
        thermal: Thermal state, permuted.
    """

    sup: object
    rates: object
    order: np.ndarray
    slow: int
    readout: np.ndarray
    thermal: np.ndarray


def model_cell(basis, sup, rates, model: str) -> Cell:
    """Cell in the order of a model's slow set."""
    slow = slow_set(basis, model)
    order = permutation(sup.thermal.size, slow)
    return Cell(sup, rates, order, slow.size, sup.readout[LINE][order], sup.thermal[order])


def reduced_at(model: str, cell_: Cell, rabi, detuning) -> Reduced:
    """Reduced model of a batch of fields."""
    matrix = liouvillians(cell_.sup, cell_.rates, rabi, detuning)
    matrix = matrix[..., cell_.order, :][..., :, cell_.order]
    generator, lift, project, readout_lift = reduce(model, matrix, cell_.slow)
    readout = np.einsum("m,...ms->...s", cell_.readout, readout_lift)
    return Reduced(generator, lift, project, readout)


def readout_rows(row: np.ndarray) -> np.ndarray:
    """Real (..., 2, n) rows giving Re and Im of complex readout rows (..., n)."""
    return np.stack([row.real, row.imag], axis=-2)


def augmented(generator, rows, duration):
    """exp of [[A, 0], [R, 0]] h: maps x to (x(h), integral_0^h R x(t) dt); one atom."""
    size = generator.shape[-1]
    top = jnp.concatenate([generator, jnp.zeros((size, 2))], axis=1)
    bottom = jnp.concatenate([rows, jnp.zeros((2, 2))], axis=1)
    return matrix_exponential(duration * jnp.concatenate([top, bottom], axis=0))


def propagate_one(state, generator, rows, duration):
    """State after a constant-generator step and the step integral of its readout (Re, Im)."""
    size = generator.shape[-1]
    moved = augmented(generator, rows, duration) @ jnp.concatenate([state, jnp.zeros(2)])
    return moved[:size], moved[size:]


@jax.jit
def propagate(states, generators, rows, durations):
    """propagate_one over a batch of atoms; rows shared (2, m) or per atom (atoms, 2, n)."""
    row_axis = None if rows.ndim == 2 else 0
    return jax.vmap(propagate_one, in_axes=(0, 0, row_axis, 0))(
        states, generators, rows, durations
    )


class Schedule(NamedTuple):
    """Piecewise-constant field seen by each atom: steps of length h, cut at events.

    Attributes:
        duration: Piece durations, s, (atoms, steps, pieces); zero pads a step.
        rabi: Rabi frequency over each piece (at its midpoint), rad/s.
        detuning: delta = Delta - k v_z over each piece, rad/s.
        reset: True if the atom is put back to rho_th at the start of the piece (wall).
        per_mark: Steps per MARK.
        weight: Weight of each atom in its group sum, (atoms,).
        group: Group (path) index of each atom, (atoms,).
    """

    duration: np.ndarray
    rabi: np.ndarray
    detuning: np.ndarray
    reset: np.ndarray
    per_mark: int
    weight: np.ndarray
    group: np.ndarray


def step_count(duration: float, step: float) -> int:
    """Number of steps of length step in duration; they must divide exactly."""
    count = round(duration / step)
    if abs(count * step - duration) > 1e-9 * duration:
        raise ValueError(f"step {step} does not divide {duration}")
    else:
        return count


def straight_schedule(basis, power, lab_detuning, waist, speed, step) -> Schedule:
    """Atoms crossing the beam on straight lines at one transverse speed.

    Atoms: IMPACTS x AXIAL_NODES Gauss-Hermite v_z = u y (weights of exp(-y^2) / sqrt(pi)).
    """
    nodes, weights = np.polynomial.hermite.hermgauss(AXIAL_NODES)
    u = float(most_probable_speed(TEMPERATURE, basis.mass))
    wavenumber = 2 * math.pi / basis.wavelength[LINE]
    impact = np.repeat(np.array(IMPACTS) * waist, AXIAL_NODES)
    detuning = core_detuning(basis, lab_detuning) - wavenumber * u * np.tile(nodes, len(IMPACTS))
    duration = math.ceil(2 * PATH_HALF * waist / speed / MARK) * MARK
    count = step_count(duration, step)
    mid = (np.arange(count) + 0.5) * step - duration / 2
    rabi = peak_rabi(basis, power, waist) * np.exp(
        -(impact[:, None] ** 2 + (speed * mid[None, :]) ** 2) / waist**2
    )
    shape = (impact.size, count, 1)
    return Schedule(
        np.full(shape, step),
        rabi[..., None],
        np.broadcast_to(detuning[:, None, None], shape),
        np.zeros(shape, dtype=bool),
        step_count(MARK, step),
        np.tile(weights / math.sqrt(math.pi), len(IMPACTS)),
        np.repeat(np.arange(len(IMPACTS)), AXIAL_NODES),
    )


def run_full(schedule: Schedule, sup, rates):
    """Full OBE: integrated readout (atoms,), ground populations at marks (atoms, marks, n_g)."""
    atoms, count, pieces = schedule.duration.shape
    ground = int(np.count_nonzero(sup.thermal))
    rows = jnp.asarray(readout_rows(sup.readout[LINE]))
    thermal = jnp.asarray(sup.thermal)
    x = thermal_states(sup, atoms)
    total = np.zeros((atoms, 2))
    marks = []
    for k in range(count):
        for j in range(pieces):
            x = jnp.where(schedule.reset[:, k, j, None], thermal, x)
            generators = jnp.asarray(
                liouvillians(sup, rates, schedule.rabi[:, k, j], schedule.detuning[:, k, j])
            )
            x, integral = propagate(x, generators, rows, schedule.duration[:, k, j])
            total += np.asarray(integral)
        if (k + 1) % schedule.per_mark == 0:
            marks.append(np.asarray(x[:, :ground]))
        else:
            pass
    return total[:, 0] + 1j * total[:, 1], np.stack(marks, axis=1)


def carry_state(carry: str, state, now: Reduced, before, middle) -> np.ndarray:
    """Slow state after a field change: unchanged, first-order connection, or Lt(new) R(old)."""
    match carry:
        case "none":
            return state
        case "exact":
            return np.einsum("aij,ajk,ak->ai", now.project, before.lift, state)
        case "first":
            change = np.einsum("aij,ajk,ak->ai", middle.project, now.lift - before.lift, state)
            return state - change
        case _:
            raise ValueError(f"unknown carry {carry!r}; known: {CARRIES}")


def midpoint_model(model, cell_, schedule, k, j, previous_field):
    """Reduced model at the mean of the previous and current fields (first-order carry)."""
    rabi = 0.5 * (schedule.rabi[:, k, j] + previous_field[0])
    detuning = 0.5 * (schedule.detuning[:, k, j] + previous_field[1])
    return reduced_at(model, cell_, rabi, detuning)


def enter_piece(model, carry, cell_, schedule, k, j, state, before, previous_field):
    """Reduced model of piece (k, j) and the slow state carried into it (events included).

    A wall reset projects rho_th with Lt (carry != none) or takes its slow coordinates
    (none); a Doppler jump (collision) uses Lt(new) R(old) for the carries first and exact.
    """
    now = reduced_at(model, cell_, schedule.rabi[:, k, j], schedule.detuning[:, k, j])
    if before is None:
        carried = state
    else:
        jump = schedule.detuning[:, k, j] != previous_field[1]
        middle = None
        if carry == "first":
            middle = midpoint_model(model, cell_, schedule, k, j, previous_field)
        else:
            pass
        smooth = carry_state(carry, state, now, before, middle)
        exact = carry_state("exact", state, now, before, None) if carry != "none" else smooth
        carried = np.where(jump[:, None], exact, smooth)
    thermal = cell_.thermal[: cell_.slow]
    if carry != "none":
        thermal = np.einsum("aim,m->ai", now.project, cell_.thermal)
    else:
        pass
    return now, np.where(schedule.reset[:, k, j, None], thermal, carried)


propagators = jax.jit(jax.vmap(augmented))


def step_rounded(state, now: Reduced, durations, thermal, rounding: str):
    """Reduced step with the propagator built in float64 and applied in float32.

    rounding "f32": P [s; 0] in float32. "f32dev": the atom carries d = s - s_th in float32
    and the table stores the float64 offset P [s_th; 0] - [s_th; 0] rounded to float32.
    """
    size = state.shape[-1]
    table = np.asarray(propagators(now.generator, readout_rows(now.readout), durations))
    table = table[:, :, :size]
    match rounding:
        case "f32":
            moved = np.einsum("aij,aj->ai", table.astype(np.float32), state.astype(np.float32))
            return moved[:, :size].astype(np.float64), moved[:, size:].astype(np.float64)
        case "f32dev":
            base = np.concatenate([thermal, np.zeros(2)])
            offset = (np.einsum("aij,j->ai", table, thermal) - base).astype(np.float32)
            deviation = (state - thermal).astype(np.float32)
            moved = np.einsum("aij,aj->ai", table.astype(np.float32), deviation) + offset
            # shortcut: d is re-rounded each step from float64 s; an f32-only code keeps d
            # the offset rows already hold the step integral of the readout of s_th
            return moved[:, :size].astype(np.float64) + thermal, moved[:, size:].astype(np.float64)
        case _:
            raise ValueError(f"unknown rounding {rounding!r}")


def run_reduced(model: str, carry: str, schedule: Schedule, cell_: Cell, rounding: str = "f64"):
    """Reduced model: integrated readout, ground populations and physical trace at marks."""
    atoms, count, pieces = schedule.duration.shape
    state = np.broadcast_to(cell_.thermal[: cell_.slow], (atoms, cell_.slow)).copy()
    trace_row = cell_.sup.trace_row[cell_.order]
    ground = int(np.count_nonzero(cell_.sup.thermal))
    total = np.zeros((atoms, 2))
    marks, traces = [], []
    before, field = None, None
    for k in range(count):
        for j in range(pieces):
            now, state = enter_piece(model, carry, cell_, schedule, k, j, state, before, field)
            if rounding == "f64":
                state, integral = propagate(
                    jnp.asarray(state),
                    jnp.asarray(now.generator),
                    jnp.asarray(readout_rows(now.readout)),
                    jnp.asarray(schedule.duration[:, k, j]),
                )
                state = np.asarray(state)
            else:
                thermal = cell_.thermal[: cell_.slow]
                state, integral = step_rounded(
                    state, now, schedule.duration[:, k, j], thermal, rounding
                )
            total += np.asarray(integral)
            before, field = now, (schedule.rabi[:, k, j], schedule.detuning[:, k, j])
        if (k + 1) % schedule.per_mark == 0:
            marks.append(state[:, :ground])
            traces.append(np.einsum("m,ams,as->a", trace_row, now.lift, state))
        else:
            pass
    return total[:, 0] + 1j * total[:, 1], np.stack(marks, axis=1), np.stack(traces, 1)


def errors(schedule: Schedule, got, pops, reference, ref_pops) -> dict:
    """Relative error of the weighted group sums (Re, Im; max over groups), per atom, populations."""
    out = {"re": 0.0, "im": 0.0}
    for index in np.unique(schedule.group):
        mine = schedule.group == index
        a = np.sum(schedule.weight[mine] * got[mine])
        b = np.sum(schedule.weight[mine] * reference[mine])
        out["re"] = max(out["re"], abs((a - b).real) / abs(b.real))
        out["im"] = max(out["im"], abs((a - b).imag) / abs(b.imag))
    scale = np.sqrt(np.mean(np.abs(reference) ** 2))
    out["atom"] = float(np.max(np.abs(got - reference)) / scale)
    out["pop"] = float(np.max(np.abs(pops - ref_pops)))
    return out


SWEEP = (("G1", "none"), ("G1", "first"))  # every h; the tabulable candidates
SWEEP_SPECTRAL = (("spec8", "first"), ("G0", "none"))  # at STEPS[0] only (eig per step)


def record(rows: list, label: dict, values: dict) -> None:
    """Append one result row and print it as a JSON line."""
    row = {**label, **{k: float(f"{v:.3e}") for k, v in values.items()}}
    rows.append(row)
    print(json.dumps(row), flush=True)


def safe_reduced(model, carry, schedule, cell_):
    """run_reduced, or None if the spectral cut splits a conjugate pair (no gap)."""
    try:
        return run_reduced(model, carry, schedule, cell_)
    except ValueError as error:
        print(json.dumps({"model": model, "failed": str(error)}), flush=True)
        return None


def crossing(power: float, lab_detuning: float, waist_factor: float = 1.0) -> list:
    """Error rows of the straight-path crossing at one power and detuning (both speeds merged)."""
    basis, sup, rates = cell()
    waist = waist_factor * WAIST
    # same peak intensity whatever the waist: scale the power with w^2
    power_w = power * waist_factor**2
    rows: list = []
    for speed in TRANSVERSE_SPEEDS:
        label = {"P": power, "D": lab_detuning, "w": waist, "v": speed}
        reference = run_full(
            straight_schedule(basis, power_w, lab_detuning, waist, speed, REFERENCE_STEP), sup, rates
        )
        g1 = model_cell(basis, sup, rates, "G1")
        own = run_reduced(
            "G1", "first",
            straight_schedule(basis, power_w, lab_detuning, waist, speed, REFERENCE_STEP), g1,
        )
        for step in STEPS:
            schedule = straight_schedule(basis, power_w, lab_detuning, waist, speed, step)
            got = run_full(schedule, sup, rates)
            record(rows, {**label, "model": "full", "h": step}, errors(schedule, *got, *reference))
            jobs = SWEEP + (SWEEP_SPECTRAL if step == STEPS[0] else ())
            for model, carry in jobs:
                run = safe_reduced(model, carry, schedule, model_cell(basis, sup, rates, model))
                if run is None:
                    continue
                else:
                    values = errors(schedule, run[0], run[1], *reference)
                    values["trace"] = float(np.max(np.abs(run[2] - 1)))
                    if (model, carry) == ("G1", "first"):
                        mine = errors(schedule, run[0], run[1], own[0], own[1])
                        values["self"] = max(mine["re"], mine["im"])
                    else:
                        pass
                    record(rows, {**label, "model": model, "carry": carry, "h": step}, values)
    return rows


# Speed benchmark: one reduced step per atom from tables on a uniform (Omega^2, delta) grid.
BENCH_GRID = (64, 1024)  # (n_Omega^2, n_delta) nodes of the benchmark tables
BENCH_STEP = 1e-7  # s; step h of the benchmark
BENCH_STEPS = 20  # timed steps
BENCH_REPEATS = 3  # best of
BENCH_DRIFT = 1e-3  # relative change of Omega per step (keeps the first-order carry active)


class Tables(NamedTuple):
    """Per-node arrays on the (Omega^2, delta) grid, axes (i, j, ...).

    Attributes:
        generator: G, (nO, nD, n, n).
        readout: Re, Im readout rows, (nO, nD, 2, n).
        propagator: [exp(G h); integral of the readout over h], (nO, nD, n + 2, n).
        connection: A = Lt dR/dOmega, (nO, nD, n, n).
        low: (Omega^2, delta) of node (0, 0).
        spacing: (Omega^2, delta) node spacings.
    """

    generator: jax.Array
    readout: jax.Array
    propagator: jax.Array
    connection: jax.Array
    low: jax.Array
    spacing: jax.Array


def random_tables(key, grid, size: int, dtype) -> Tables:
    """Tables of the right shapes filled with random numbers (speed only: values do not matter)."""
    keys = jax.random.split(key, 4)
    shape = (*grid, size, size)
    return Tables(
        jax.random.normal(keys[0], shape, dtype) * 1e5,
        jax.random.normal(keys[1], (*grid, 2, size), dtype),
        jax.random.normal(keys[2], (*grid, size + 2, size), dtype) * 0.1,
        jax.random.normal(keys[3], shape, dtype) * 1e-10,
        jnp.zeros(2, dtype),
        jnp.ones(2, dtype),
    )


def bilinear(table, index, weight):
    """Bilinear blend of table[i:i+2, j:j+2] for one atom."""
    i, j = index
    a, b = weight
    return (
        (1 - a) * (1 - b) * table[i, j]
        + a * (1 - b) * table[i + 1, j]
        + (1 - a) * b * table[i, j + 1]
        + a * b * table[i + 1, j + 1]
    )


def cell_of(tables: Tables, rabi, detuning, grid):
    """Node index and fractional position of one atom on the (Omega^2, delta) grid."""
    point = (jnp.stack([rabi**2, detuning]) - tables.low) / tables.spacing
    upper = jnp.array(grid) - 2
    index = jnp.clip(jnp.floor(point).astype(jnp.int32), 0, upper)
    return index, point - index


def step_table_one(state, rabi, previous, detuning, tables: Tables, grid):
    """Table step: first-order carry, then propagator and step readout, one atom."""
    index, weight = cell_of(tables, rabi, detuning, grid)
    carried = state - (rabi - previous) * (bilinear(tables.connection, index, weight) @ state)
    moved = bilinear(tables.propagator, index, weight) @ carried
    size = state.shape[0]
    return moved[:size], moved[size:]


def step_expm_one(state, rabi, previous, detuning, tables: Tables, grid, step):
    """Generator step: first-order carry, then exp of the interpolated [[G, 0], [q, 0]] h."""
    index, weight = cell_of(tables, rabi, detuning, grid)
    carried = state - (rabi - previous) * (bilinear(tables.connection, index, weight) @ state)
    generator = bilinear(tables.generator, index, weight)
    rows = bilinear(tables.readout, index, weight)
    size = state.shape[0]
    top = jnp.concatenate([generator, jnp.zeros((size, 2), state.dtype)], axis=1)
    bottom = jnp.concatenate([rows, jnp.zeros((2, 2), state.dtype)], axis=1)
    moved = typed_exponential(step * jnp.concatenate([top, bottom], axis=0)) @ jnp.concatenate(
        [carried, jnp.zeros(2, state.dtype)]
    )
    return moved[:size], moved[size:]


def typed_exponential(matrix):
    """alkalichi.trajectory.matrix_exponential in the dtype of matrix (its eye is float64).

    Same [13/13] Pade with scaling and squaring (Higham 2005, Algorithm 2.3), so that a
    float32 benchmark stays float32.
    """
    b = PADE13_COEFFICIENTS
    eye = jnp.eye(matrix.shape[-1], dtype=matrix.dtype)
    norm = jnp.max(jnp.sum(jnp.abs(matrix), axis=0))
    squarings = jnp.maximum(0.0, jnp.ceil(jnp.log2(norm / PADE13_THETA)))
    scaled = matrix / jnp.asarray(2.0, matrix.dtype) ** squarings.astype(matrix.dtype)
    m2 = scaled @ scaled
    m4 = m2 @ m2
    m6 = m4 @ m2
    odd = scaled @ (m6 @ (b[13] * m6 + b[11] * m4 + b[9] * m2) + b[7] * m6 + b[5] * m4 + b[3] * m2 + b[1] * eye)
    even = m6 @ (b[12] * m6 + b[10] * m4 + b[8] * m2) + b[6] * m6 + b[4] * m4 + b[2] * m2 + b[0] * eye
    approximant = jnp.linalg.solve(even - odd, even + odd)
    return jax.lax.fori_loop(0, squarings.astype(jnp.int32), square, approximant)


def square(_, matrix):
    """One squaring of the scaling and squaring method; the loop index is unused."""
    return matrix @ matrix


@functools.partial(jax.jit, static_argnames=("variant", "grid"))
def bench_step(states, rabi, previous, detuning, tables, variant: str, grid):
    """One reduced step of every atom: "table" (propagator table) or "expm" (generator table)."""
    match variant:
        case "table":
            one = functools.partial(step_table_one, tables=tables, grid=grid)
        case "expm":
            one = functools.partial(step_expm_one, tables=tables, grid=grid, step=BENCH_STEP)
        case _:
            raise ValueError(f"unknown variant {variant!r}")
    return jax.vmap(one)(states, rabi, previous, detuning)


def bench(atoms: int, size: int, variant: str, dtype) -> dict:
    """Best-of time per step and atom-steps/s of one variant; inputs drawn at random on the grid."""
    key = jax.random.PRNGKey(SEED)
    grid = BENCH_GRID
    tables = random_tables(key, grid, size, dtype)
    keys = jax.random.split(key, 3)
    rabi = jnp.sqrt(jax.random.uniform(keys[0], (atoms,), dtype) * (grid[0] - 1))
    detuning = jax.random.uniform(keys[1], (atoms,), dtype) * (grid[1] - 1)
    states = jax.random.uniform(keys[2], (atoms, size), dtype)
    best = math.inf
    for _ in range(BENCH_REPEATS + 1):  # the first round compiles
        start = time.perf_counter()
        previous = rabi
        for _ in range(BENCH_STEPS):
            now = previous * (1 + BENCH_DRIFT)
            states, integral = bench_step(states, now, previous, detuning, tables, variant, grid)
            previous = now
        jax.block_until_ready((states, integral))
        best = min(best, (time.perf_counter() - start) / BENCH_STEPS)
    return {"variant": variant, "dtype": jnp.dtype(dtype).name, "atoms": atoms, "n": size,
            "step_s": best, "atom_steps_per_s": atoms / best}


EVENT_KINDS = ("smooth", "collision", "wall")
EVENT_SHIFT = 3  # a collision moves the atom from Gauss-Hermite node i to node i + 3 (mod 7)


def with_event(schedule: Schedule, kind: str) -> Schedule:
    """The schedule with one event at the beam centre (mid path, a step boundary).

    collision: v_z jumps to another node (strong velocity-changing collision, rho kept);
    wall: rho reset to rho_th in the field (worst case: real walls sit where Omega ~ 0).
    """
    half = schedule.duration.shape[1] // 2
    match kind:
        case "smooth":
            return schedule
        case "collision":
            detuning = np.array(schedule.detuning)
            groups = detuning.reshape(-1, AXIAL_NODES, *detuning.shape[1:])
            moved = np.roll(groups, -EVENT_SHIFT, axis=1).reshape(detuning.shape)
            detuning[:, half:] = moved[:, half:]
            return schedule._replace(detuning=detuning)
        case "wall":
            reset = np.array(schedule.reset)
            reset[:, half, 0] = True
            return schedule._replace(reset=reset)
        case _:
            raise ValueError(f"unknown event {kind!r}; known: {EVENT_KINDS}")


def events(lab_detuning: float, power: float = 1.0, speed: float = 450.0, step: float = 1e-7) -> list:
    """Error of G1 (first-order carry, Lt projection at events) with and without one event."""
    basis, sup, rates = cell()
    g1 = model_cell(basis, sup, rates, "G1")
    rows: list = []
    for kind in EVENT_KINDS:
        fine = with_event(straight_schedule(basis, power, lab_detuning, WAIST, speed, REFERENCE_STEP), kind)
        coarse = with_event(straight_schedule(basis, power, lab_detuning, WAIST, speed, step), kind)
        reference = run_full(fine, sup, rates)
        label = {"P": power, "D": lab_detuning, "v": speed, "h": step, "event": kind}
        for model, carry in (("G1", "first"), ("G1", "exact")):
            run = run_reduced(model, carry, coarse, g1)
            record(rows, {**label, "model": model, "carry": carry}, errors(coarse, run[0], run[1], *reference))
    return rows


TABLE_TOLERANCE = 1e-3  # relative; brief target on chi
DOPPLER_SPAN = 4.0  # ku; delta range of the table is Delta +- DOPPLER_SPAN k u
RABI_FLOOR = 1e-3  # lowest tabulated Omega / Omega_0 (readout / Omega is finite at 0)


def line_objects(cell_: Cell, rabi, detuning) -> np.ndarray:
    """G and the readout row of G1, flattened per point, (points, n n + 2 n)."""
    reduced = reduced_at("G1", cell_, rabi, detuning)
    flat = reduced.generator.reshape(len(rabi), -1)
    # the readout row is odd in Omega; chi takes readout / Omega, which is smooth in Omega^2
    rows = readout_rows(reduced.readout / np.asarray(rabi)[:, None]).reshape(len(rabi), -1)
    return np.concatenate([flat / np.max(np.abs(flat)), rows / np.max(np.abs(rows))], axis=1)


def linear_error(cell_: Cell, axis: str, low: float, high: float, other: float, nodes: int) -> float:
    """Max error of linear interpolation between nodes (at midpoints), relative to each block max.

    axis "delta": nodes uniform in delta at Rabi other; "rabi2": uniform in Omega^2 at delta other.
    """
    grid = np.linspace(low, high, nodes)
    middle = 0.5 * (grid[1:] + grid[:-1])
    points = np.concatenate([grid, middle])
    match axis:
        case "delta":
            values = line_objects(cell_, np.full(points.size, other), points)
        case "rabi2":
            values = line_objects(cell_, np.sqrt(points), np.full(points.size, other))
        case _:
            raise ValueError(f"unknown axis {axis!r}")
    interpolated = 0.5 * (values[:nodes - 1] + values[1:nodes])
    return float(np.max(np.abs(interpolated - values[nodes:])))


def nodes_needed(cell_: Cell, axis, low, high, other) -> int:
    """Smallest node count (doubling from 16) whose linear interpolation meets TABLE_TOLERANCE."""
    nodes = 16
    while linear_error(cell_, axis, low, high, other, nodes) > TABLE_TOLERANCE:
        nodes = 2 * nodes - 1
    return nodes


def table_cost(power: float = 1.0) -> list:
    """Nodes per axis for TABLE_TOLERANCE, at -2 GHz and 0 GHz, and the build time per node."""
    basis, sup, rates = cell()
    g1 = model_cell(basis, sup, rates, "G1")
    peak = peak_rabi(basis, power, WAIST)
    u = float(most_probable_speed(TEMPERATURE, basis.mass))
    span = DOPPLER_SPAN * 2 * math.pi / basis.wavelength[LINE] * u
    rows: list = []
    for lab in LAB_DETUNINGS:
        centre = float(core_detuning(basis, lab))
        for rabi in (peak, 0.1 * peak):
            count = nodes_needed(g1, "delta", centre - span, centre + span, rabi)
            record(rows, {"P": power, "D": lab, "axis": "delta", "rabi": rabi}, {"nodes": count})
        for delta in (centre, centre + span / DOPPLER_SPAN):
            count = nodes_needed(g1, "rabi2", (RABI_FLOOR * peak) ** 2, peak**2, delta)
            record(rows, {"P": power, "D": lab, "axis": "rabi2", "delta": delta}, {"nodes": count})
    start = time.perf_counter()
    reduced_at("G1", g1, np.full(4096, peak), np.linspace(-span, span, 4096))
    record(rows, {"build": "G1 per node"}, {"s": (time.perf_counter() - start) / 4096})
    return rows


SPREAD_SPEEDS = 6  # equal-weight quantiles of the 2D Maxwell (Rayleigh) density of v_perp


def centre_states(basis, cell_, power, lab_detuning, speed, step):
    """G1 slow states of the b = 0 atoms on reaching the beam centre, and their Rabi, detuning."""
    full = straight_schedule(basis, power, lab_detuning, WAIST, speed, step)
    half = full.duration.shape[1] // 2
    mine = full.group == 0
    schedule = Schedule(
        *(array[mine][:, :half] for array in full[:4]), half, full.weight[mine], full.group[mine]
    )
    _, marks, _ = run_reduced("G1", "first", schedule, cell_)
    return marks[:, -1], schedule.rabi[:, -1, 0], schedule.detuning[:, -1, 0], schedule.weight


def within_variance(values, weight) -> float:
    """E over v_z nodes of the variance over v_perp at that node (law of total variance)."""
    node = np.arange(values.size) % AXIAL_NODES
    total = 0.0
    for index in range(AXIAL_NODES):
        mine = node == index
        share = weight[mine] / np.sum(weight[mine])
        total += np.sum(weight[mine]) * (share @ (values[mine] - share @ values[mine]) ** 2)
    return float(total)


def variance_split(power: float = 1.0, lab_detuning: float = -2e9, step: float = 1e-7) -> dict:
    """Share of the per-atom variance of Re readout at the beam centre due to v_z at fixed s.

    Atoms: b = 0, v_perp at SPREAD_SPEEDS Rayleigh quantiles, v_z at the Gauss-Hermite
    nodes. Deterministic part: q(Omega, delta_a) . s_mean with s_mean the weighted mean state.
    """
    basis, sup, rates = cell()
    g1 = model_cell(basis, sup, rates, "G1")
    u = float(most_probable_speed(TEMPERATURE, basis.mass))
    quantiles = (np.arange(SPREAD_SPEEDS) + 0.5) / SPREAD_SPEEDS
    parts = [
        centre_states(basis, g1, power, lab_detuning, u * math.sqrt(-math.log(1 - q)), step)
        for q in quantiles
    ]
    states, rabi, detuning, weight = (np.concatenate(p) for p in zip(*parts, strict=True))
    weight = weight / np.sum(weight)
    rows = reduced_at("G1", g1, rabi, detuning).readout
    actual = np.einsum("as,as->a", rows, states).real
    mean_state = weight @ states
    fixed = (rows @ mean_state).real
    fixed_variance = weight @ (fixed - weight @ fixed) ** 2
    variance = weight @ (actual - weight @ actual) ** 2
    out = {"mean": float(weight @ actual), "std": float(math.sqrt(variance)),
           "fixed_share": float(fixed_variance / variance),
           "within_share": float(within_variance(actual, weight) / variance)}
    print(json.dumps(out), flush=True)
    return out


def counts() -> list:
    """Ground populations per isotope, with m <-> -m symmetry, and hyperfine coherences.

    The symmetric count holds if G1, its readout row and rho_th commute with the reflection.
    """
    rows: list = []
    for isotope in ("Rb87", "Rb85"):
        basis, sup, rates = cell(isotope)
        ground = np.asarray(basis.ground)
        labels = [(basis.labels[i].f, basis.labels[i].m) for i in ground]
        reflection = np.zeros((ground.size, ground.size))
        for a, (f, m) in enumerate(labels):
            reflection[a, labels.index((f, -m))] = 1.0
        g1 = model_cell(basis, sup, rates, "G1")
        reduced = reduced_at("G1", g1, np.array([2e8]), np.array([-1e9]))
        generator, row = reduced.generator[0], reduced.readout[0]
        defect = max(
            np.max(np.abs(reflection @ generator @ reflection - generator)) / np.max(np.abs(generator)),
            np.max(np.abs(row @ reflection - row)) / np.max(np.abs(row)),
            np.max(np.abs(reflection @ g1.thermal[: ground.size] - g1.thermal[: ground.size])),
        )
        symmetric = len({(f, abs(m)) for f, m in labels})
        values = {"populations": ground.size, "symmetric": symmetric,
                  "coherences": ground_pairs(basis).size, "symmetry_defect": defect}
        record(rows, {"isotope": isotope}, values)
    return rows


def rounding(power: float, lab_detuning: float, speed: float = 450.0, step: float = 1e-7) -> list:
    """Error of the float32 G1 step (s, or d = s - s_th) against the same run in float64."""
    basis, sup, rates = cell()
    g1 = model_cell(basis, sup, rates, "G1")
    schedule = straight_schedule(basis, power, lab_detuning, WAIST, speed, step)
    exact = run_reduced("G1", "first", schedule, g1)
    rows: list = []
    for mode in ("f32", "f32dev"):
        run = run_reduced("G1", "first", schedule, g1, mode)
        label = {"P": power, "D": lab_detuning, "rounding": mode}
        record(rows, label, errors(schedule, run[0], run[1], exact[0], exact[1]))
    return rows


def main() -> None:
    """Command-line entry point; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("task", choices=("crossing", "events", "counts", "table", "spread", "speed", "float32"))
    parser.add_argument("--power", type=float, default=1.0, help="W")
    parser.add_argument("--detuning", type=float, default=-2e9, help="Hz from F2_F3p")
    parser.add_argument("--atoms", type=int, default=100_000)
    parser.add_argument("--n", type=int, default=8, help="slow coordinates (5 with symmetry)")
    args = parser.parse_args()
    match args.task:
        case "crossing":
            crossing(args.power, args.detuning)
        case "events":
            events(args.detuning, args.power)
        case "counts":
            counts()
        case "table":
            table_cost(args.power)
        case "spread":
            variance_split(args.power, args.detuning)
        case "float32":
            rounding(args.power, args.detuning)
        case "speed":
            for variant in ("table", "expm"):
                for dtype in (jnp.float64, jnp.float32):
                    print(json.dumps(bench(args.atoms, args.n, variant, dtype)), flush=True)


if __name__ == "__main__":
    main()
