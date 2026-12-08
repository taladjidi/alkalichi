"""Tier 2.5: tier 2's pumping carried by test atoms, to isolate tier 2's BGK closure.

Question: is the 6 % on-axis gap between tier 2 and tier 3 (tier 2 below tier 3 in
Re chi - Re chi(0), at -2.5 GHz from F2_F3p, 5 W, 150 C, w = 2.23 mm) due to tier 2's BGK
closure (pumping acts on the v_perp-averaged populations F, F = G * [(gamma_c + S) F + s])?

Method: tier 2's local pumping (build_pumping_table: Schur generator S, readout, trace, p_th
per Doppler class) carried by Monte Carlo test atoms with tier 2's kinematics: TRANSVERSE
collisions (v_perp redrawn, v_z class kept) at exactly gamma_c = R_SE, cosine-law wall reset to
p_th, exact expm of S per free-flight segment at the segment's midpoint intensity. Tier 2.5
therefore differs from tier 2 only by the closure (pumping now acts on each atom's own
populations), and from tier 3 only by the reduced (Schur) state and the collision model.
Each atom keeps one of the 19 mesh classes; classes are decoupled (v_z kept, wall reset
class-independent), so F_j(r) does not depend on how many atoms carry class j: the bin
estimator sum_j (sum readout_j.p)/(sum trace_j.p) is tier 2's chi with the class mean taken
over atoms instead of solved; atoms are allocated n_j ~ max(w_j, w_max/20) only to cut
variance. Errors: delete-one-batch jackknife over 16 batches. Bins of 0.558 mm (3 w / 12).

Usage (scratch copy of the repo, its own venv):
    uv run --no-sync python benchmarks/bench_reference.py > hs.log            # tier 3, 1529 s
    uv run --no-sync python benchmarks/bench_reference.py --collisions transverse > tr.log  # 2627 s
    uv run --no-sync python docs/research/checks/tier25.py main 150000 120 60 1.0 hs.log tr.log
Arguments: MODE N_ATOMS BURN_IN SAMPLES [GAMMA_FACTOR [TIER3_LOG ...]]; MODE main | off
(intensity x 0, a check that the dark run returns chi(0)); burn-in and samples in 1 us steps;
GAMMA_FACTOR scales gamma_c on both tiers; each TIER3_LOG is a bench_reference.py output at the
same point (tier-3 runtimes above: the
wall times recorded in those logs, M3 Max, 1e5 atoms).

Result (M3 Max, 2026-12-03, 107 s wall, 0.58 s per step), bins 1-8 from the axis:
    t2.5 / t3 (transverse) 0.9993(19) 0.9983(19) 0.9964(25) 0.9996(31) 1.0125(77) 1.0044(127)
                           0.9845(204) 0.9964(361)
    t2.5 / t3 (hard sphere) 1.0070(27) 1.0050(21) 1.0144(28) 1.0223(47) 1.0376(94) 1.0616(147)
                           1.0528(253) 1.0370(407)
    t2 / t2.5              0.9312(13) 0.9306(11) 0.9318(11) 0.9431(13) 0.9712(23) 1.0209(35)
                           1.0770(60) 1.1482(77)
Tier 2.5 reproduces tier 3 with the same collision model within 1.6 sigma, and tier 2 is 7 %
below it on axis and 15 % above at 2 w: the gap is the closure. The hard-sphere/transverse
difference (1-2 %) is the collision model.
"""
import dataclasses, sys, time, json
from pathlib import Path
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.scipy.linalg import expm
from alkalichi.ballistic import plane_grid
from alkalichi.constants import CELL_RADIUS
from alkalichi.nonlocal_chi import chi_map, default_transport, nonlocal_medium
from alkalichi.propagation import field_intensity, gaussian_field
from alkalichi.pumping import build_pumping_table, interpolation_weights, interpolate_rows
from alkalichi.reference import _segments, _window, _sample_intensity, _padded_rows
from alkalichi.transport import (CollisionModel, default_kinetics, thermal_ensemble, advance,
                                 MEAN_RELATIVE_SPEED, TRANSVERSE_AXES as TRANSVERSE)
from alkalichi.doppler import doppler_mesh

T, WAIST, DET, POWER, PIXEL, WINDOW, STEP, LENGTH = 423.15, 2.23e-3, -2.5e9, 5.0, 100e-6, 128, 1e-6, 0.2
BINS, B = 12, 16
mode, n_atoms, burn_in, samples = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
gfac = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
tier3_logs = sys.argv[6:]  # outputs of benchmarks/bench_reference.py at the same point

t0 = time.perf_counter()
table = build_pumping_table(T, DET)
x = (np.arange(WINDOW) - WINDOW / 2) * PIXEL
grid = plane_grid(x, x, CELL_RADIUS)
intensity = field_intensity(gaussian_field(grid, POWER, WAIST)) * (0.0 if mode == "off" else 1.0)
edges = np.linspace(0.0, 3 * WAIST, BINS + 1)

# tier 2 at the same gamma_c
tr = default_transport(table)
tr = dataclasses.replace(tr, rate=tr.rate * gfac)
med2 = nonlocal_medium(grid, table, tr)
chi2, _ = chi_map(med2, intensity)
chi2 = np.asarray(chi2)
idx = np.digitize(np.hypot(x[:, None], x[None, :]), edges) - 1
tier2 = np.array([chi2[idx == b].mean() for b in range(BINS)])
chi0 = complex(med2.chi_zero)

# kinematics: TRANSVERSE at exactly gamma_c
kin = default_kinetics(T, LENGTH)
rate = table.spin_exchange_rate * gfac
kin = dataclasses.replace(kin, model=CollisionModel.TRANSVERSE,
                          cross_section=rate / (kin.density * MEAN_RELATIVE_SPEED * kin.speed))
assert abs(kin.speed - table.speed) < 1e-9 * table.speed, (kin.speed, table.speed)

# classes
_, w = doppler_mesh(table.n_velocity)
w = np.asarray(w)
alloc = np.maximum(w, w.max() / 20)
counts = np.floor(n_atoms * alloc / alloc.sum()).astype(int)
counts[np.argmax(w)] += n_atoms - counts.sum()
cls = jnp.asarray(np.repeat(np.arange(table.n_velocity), counts))
perm = np.random.default_rng(0).permutation(n_atoms)
cls = cls[perm]
batch = jnp.asarray(np.arange(n_atoms) % B)

nodes = jnp.asarray(table.intensities)
gen = jnp.asarray(table.generator)        # (nodes, v, g, g)
rd = jnp.asarray(table.readout)           # (nodes, v, g)
trc = jnp.asarray(table.trace)
pth = jnp.asarray(table.thermal)
win = _window(intensity, grid)
nv, ng = table.n_velocity, pth.size

@jax.jit
def seg_update(p, last_I, last_mid, rows, slot, seg):
    pos = seg.position.at[rows, slot].get(mode="fill", fill_value=0.0)
    vel = seg.velocity.at[rows, slot].get(mode="fill", fill_value=0.0)
    dur = seg.duration.at[rows, slot].get(mode="fill", fill_value=0.0)
    wall = seg.wall.at[rows, slot].get(mode="fill", fill_value=False)
    c = cls.at[rows].get(mode="fill", fill_value=0)
    mid = pos[:, TRANSVERSE] + 0.5 * dur[:, None] * vel[:, TRANSVERSE]
    I = _sample_intensity(win, mid)
    i, t = interpolation_weights(nodes, I)
    S = (1 - t)[:, None, None] * gen[i, c] + t[:, None, None] * gen[i + 1, c]
    q = jnp.einsum("nab,nb->na", jax.vmap(expm)(S * dur[:, None, None]),
                   p.at[rows].get(mode="fill", fill_value=0.0))
    q = jnp.where(wall[:, None], pth[None], q)
    return (p.at[rows].set(q, mode="drop"), last_I.at[rows].set(I, mode="drop"),
            last_mid.at[rows].set(mid, mode="drop"))

@jax.jit
def tally(acc, p, last_I, last_mid):
    i, t = interpolation_weights(nodes, last_I)
    R = jnp.sum(((1 - t)[:, None] * rd[i, cls] + t[:, None] * rd[i + 1, cls]) * p, -1)
    Tr = jnp.sum(((1 - t)[:, None] * trc[i, cls] + t[:, None] * trc[i + 1, cls]) * p, -1)
    b = jnp.searchsorted(jnp.asarray(edges), jnp.linalg.norm(last_mid, axis=-1), "right") - 1
    ok = b < BINS
    cell = jnp.where(ok, (batch * BINS + b) * nv + cls, 0)
    n = B * BINS * nv
    f = lambda v: jax.ops.segment_sum(jnp.where(ok, v, 0), cell, num_segments=n).reshape(B, BINS, nv)
    one = jnp.ones_like(Tr)
    return (acc[0] + f(R), acc[1] + f(Tr), acc[2] + f(one), acc[3] + f(R / Tr))

key = jax.random.key(7)
key, k0 = jax.random.split(key)
ens = thermal_ensemble(k0, n_atoms, kin)
p = jnp.tile(pth, (n_atoms, 1))
last_I = jnp.zeros(n_atoms); last_mid = ens.position[:, TRANSVERSE]
acc = (jnp.zeros((B, BINS, nv), complex), jnp.zeros((B, BINS, nv)), jnp.zeros((B, BINS, nv)),
       jnp.zeros((B, BINS, nv), complex))
all_rows = jnp.arange(n_atoms)
t1 = time.perf_counter()
for s in range(burn_in + samples):
    key, k = jax.random.split(key)
    new, ev = advance(ens, k, STEP, kin)
    seg = _segments(ens, ev, STEP)
    p, last_I, last_mid = seg_update(p, last_I, last_mid, all_rows, 0, seg)
    cnt = np.asarray(ev.count)
    for slot in range(1, int(cnt.max(initial=0)) + 1):
        rows = _padded_rows(np.flatnonzero(cnt >= slot), n_atoms)
        p, last_I, last_mid = seg_update(p, last_I, last_mid, rows, slot, seg)
    ens = new
    if s >= burn_in:
        acc = tally(acc, p, last_I, last_mid)
    if s == 1:
        jax.block_until_ready(p); t_first = time.perf_counter()
jax.block_until_ready(acc)
t_loop = time.perf_counter() - t1

R, Tr, N, RT = (np.asarray(a) for a in acc)
def chiA(R, Tr):  # sum_j (sum R)/(sum T); a class with no atom in a bin drops out (only far tails, counted below)
    with np.errstate(invalid="ignore"):
        return np.nansum(R / Tr, axis=-1)
tot = chiA(R.sum(0), Tr.sum(0))
jack = np.array([chiA(R.sum(0) - R[b], Tr.sum(0) - Tr[b]) for b in range(B)])  # delete-one-batch jackknife
dev = jack - jack.mean(0)
errA = np.sqrt((B - 1) / B * np.sum(dev.real**2, 0)) + 1j * np.sqrt((B - 1) / B * np.sum(dev.imag**2, 0))
with np.errstate(invalid="ignore"):
    totB = np.nansum(RT.sum(0) / N.sum(0), -1)      # per-atom ratio estimator
empty = int((N.sum(0)[:8] == 0).sum()), int((N[:, :8] == 0).sum())

print(json.dumps({"mode": mode, "atoms": n_atoms, "burn_in": burn_in, "samples": samples, "gamma_factor": gfac,
                  "gamma_c": rate, "u": kin.speed, "loop_s": round(t_loop, 1),
                  "steps_after_compile_s_per_step": round((time.perf_counter() - t_first) / max(burn_in + samples - 2, 1), 3),
                  "total_s": round(time.perf_counter() - t0, 1), "empty_class_cells(all,batch)": empty,
                  "chi0": [chi0.real, chi0.imag]}))
log = {}
for path in tier3_logs:
    name = Path(path).stem
    rows = [l.split() for l in open(path) if l[:1].isdigit()]
    log[name] = np.array([[float(v) for v in r] for r in rows])
d25 = tot.real - chi0.real
print("bin r_out_mm Re25 sRe25 Im25 Re2 |", " | ".join(f"t25/{name} +-" for name in log), "| t2/t25 +- | relerr25 | perAtomRatio/A")
for b in range(8):
    line = f"{b+1} {edges[b+1]*1e3:.3f} {tot[b].real:.6e} {errA[b].real:.1e} {tot[b].imag:.5e} {tier2[b].real:.6e}"
    for name in log:
        L = log[name][b]
        d3, s3 = L[2] - chi0.real, L[3]
        r = d25[b] / d3
        line += f" | {r:.4f} {abs(r)*np.hypot(errA[b].real/d25[b], s3/d3):.4f}"
    if abs(d25[b]) > 0:
        r = (tier2[b].real - chi0.real) / d25[b]
        line += f" | {r:.4f} {abs(r*errA[b].real/d25[b]):.4f} | {abs(errA[b].real/d25[b]):.4f} | {(totB[b].real-chi0.real)/d25[b]:.5f}"
    print(line)
print("off-check |chi-chi0|/|chi0| per bin:", " ".join(f"{abs(tot[b]-chi0)/abs(chi0):.1e}" for b in range(BINS)))
