"""Tier-1 defect model with x_F, y_F solved (Picard on the mean fields P_F, Y_F), sqrt and zero cross-F weight.

Usage: PYTHONPATH=~/m0a uv run --no-sync python solved_xy.py   (alkalichi checkout as cwd)
"""
import json, sys, time, functools
import numpy as np
import jax
import m0_excitation_transfer as T
from alkalichi import liouvillian
from alkalichi.basis import build_basis
from alkalichi.doppler import doppler_mesh
from alkalichi.susceptibility import (collision_rates, core_detuning, class_state, rabi_frequency,
                                      susceptibility, linear_susceptibility)

jax.config.update("jax_enable_x64", True)
HERE = sys.argv[1]
TOL = 1e-7
MAXIT = 60


def load(name):
    return json.load(open(f"{HERE}/{name}.json"))


class Sector:
    def __init__(self, basis):
        n = len(basis.labels)
        full = liouvillian.build_full_superoperators(basis)
        self.keep = np.arange(n * n)[liouvillian.polarisation_sector(basis, dict(full.axes))]
        self.v, self.w = liouvillian.hermitian_maps(n)

    def __call__(self, term):
        real = liouvillian.to_real(term, self.v, self.w)
        return real[np.ix_(self.keep, self.keep)]


def projectors(basis, idx):
    f = np.array([basis.labels[i].f for i in idx])
    return [np.diag((f == F).astype(float)) for F in (1, 2)]


def adjoint_weight(block_map, size, ops):
    m = np.zeros((size, size))
    for a in range(size):
        for b in range(size):
            u = np.zeros((size, size)); u[a, b] = 1.0
            m[b, a] = sum(np.trace(o @ block_map(u)) for o in ops)
    return m


def out_term(basis, maps, c, cross):
    n = len(basis.labels)
    pg = projectors(basis, maps.ground)
    if cross:
        half = sum(np.sqrt(ci) * p for ci, p in zip(c, pg))
        gain = lambda b: half @ maps.down(b) @ half
    else:
        gain = lambda b: sum(ci * p @ maps.down(b) @ p for ci, p in zip(c, pg))
    m = adjoint_weight(maps.down, maps.excited.size, [ci * p for ci, p in zip(c, pg)])
    loss = lambda b: -0.5 * (m @ b + b @ m)
    return T.block_superoperator(n, maps.excited, maps.ground, gain) + T.block_superoperator(n, maps.excited, maps.excited, loss)


def swap_term(basis, maps, d, cross):
    n = len(basis.labels)
    pg = projectors(basis, maps.ground)
    half = sum(np.sqrt(di) * p for di, p in zip(d, pg))
    dm = sum(di * p for di, p in zip(d, pg))
    if cross:
        gain = lambda b: maps.up(half @ b @ half)
    else:
        gain = lambda b: sum(di * maps.up(p @ b @ p) for di, p in zip(d, pg))
    loss = lambda b: -0.5 * (dm @ b + b @ dm)
    return T.block_superoperator(n, maps.ground, maps.excited, gain) + T.block_superoperator(n, maps.ground, maps.ground, loss)


def main():
    basis = build_basis("Rb87", (T.LINE,), "zeeman")
    sup = liouvillian.build_superoperators(basis)
    sec = Sector(basis)
    rates = collision_rates(basis, T.LINE, T.TEMPERATURE, T.WAIST)
    g = float(rates.self_broadening)
    delta = core_detuning(basis, T.DETUNING)
    mesh = doppler_mesh(T.CHECK_VELOCITIES)
    solve = {"basis": basis, "line": T.LINE, "delta": delta, "rates": rates, "mesh": mesh}
    xs, ws = mesh
    ground = np.asarray(basis.ground)
    fg = np.array([basis.labels[i].f for i in ground])

    @jax.jit
    def mean_state(s, intensity):
        rabi = rabi_frequency(intensity, basis.reduced_dipole[T.LINE])
        per = jax.vmap(lambda v: class_state(rabi, sup=s, line=T.LINE, detuning=delta - rates.doppler_width * v, rates=rates))(xs)
        return ws @ per

    chi_fn = jax.jit(lambda s, i: susceptibility(i, sup=s, **solve))
    lin = complex(linear_susceptibility(sup=sup, **solve))
    base = [complex(chi_fn(sup, i)) - lin for i in T.INTENSITY]
    print("base Re chi_NL", [f"{b.real:.4e}" for b in base], flush=True)

    for pname, cross in (("p_unit", True), ("p_all", True), ("p_all", False)):
        P = load(pname)
        T.MEMORY = P["memory"]
        maps = T.build_maps(basis)
        S = np.array(P["s"])
        elastic = g * sec(T.elastic_term(basis, maps, tuple(P["elastic"])))
        depol = g * T.GROUND_DEPOLARISATION * P["depol_ratio"] * sec(T.ground_depolarisation_term(basis, maps))
        pg = projectors(basis, maps.ground)
        n = len(basis.labels)
        fall = [sec(T.block_superoperator(n, maps.excited, maps.ground, lambda b, p=p: p @ maps.down(b) @ p)) for p in pg]
        ntot = basis.energy.size

        def readouts(x):
            P_ = np.array([x[ground[fg == F]].sum() for F in (1, 2)])
            Y_ = np.array([(fall[k] @ x)[ground[fg == F]].sum() for k, F in enumerate((1, 2))])
            return P_, Y_

        def dressed(P_, Y_):
            c, d = P_ @ S, S @ Y_
            add = (elastic * P_.sum() + g * T.TRANSFER * sec(out_term(basis, maps, c, cross))
                   + g * T.TRANSFER * sec(swap_term(basis, maps, d, cross)) + depol * Y_.sum())
            return liouvillian.SuperOperators(**{**sup.__dict__, "constant": sup.constant + add}) if False else \
                __import__("dataclasses").replace(sup, constant=sup.constant + add)

        rows = []
        for i in T.INTENSITY:
            t0 = time.time()
            x = np.asarray(mean_state(sup, i))
            P_, Y_ = readouts(x)
            for it in range(1, MAXIT + 1):
                s = dressed(P_, Y_)
                x = np.asarray(mean_state(s, i))
                P2, Y2 = readouts(x)
                change = max(np.max(np.abs(P2 - P_)), np.max(np.abs(Y2 - Y_) / np.maximum(Y2, 1e-300)) * Y2.sum())
                done = np.all(np.abs(Y2 - Y_) <= TOL * Y2) and np.all(np.abs(P2 - P_) <= TOL * Y2.sum())
                P_, Y_ = P2, Y2
                if done:
                    break
            s = dressed(P_, Y_)
            chi = complex(chi_fn(s, i)) - lin
            c, d = P_ @ S, S @ Y_
            loss, gain = c @ Y_, d @ P_
            rows.append((chi, P_, Y_, it, loss, gain, time.time() - t0))
        weak = abs(complex(chi_fn(dressed(np.array([3 / 8, 5 / 8]), np.zeros(2)), T.WEAK_INTENSITY)) - complex(chi_fn(sup, T.WEAK_INTENSITY))) / abs(complex(chi_fn(sup, T.WEAK_INTENSITY)))
        print(f"== {pname} cross={'sqrt' if cross else 'zero'}  weak {weak:.1e}", flush=True)
        for i, b, (chi, P_, Y_, it, loss, gain, dt) in zip(T.INTENSITY, base, rows):
            f = Y_.sum()
            print(f"I {i:8.1e} ratio {chi.real / b.real:.4f} Im {chi.imag / b.imag:.4f} f {f:.4e} x1 {P_[0] / P_.sum():.4f} "
                  f"y1 {Y_[0] / f:.4f} it {it} cons {(loss - gain) / gain:.1e} {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
