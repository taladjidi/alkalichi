"""Tier-2 numerical sensitivities at the bench_reference.py point, to rule them out as the gap.

Question: can a numerical parameter of tier 2 explain its 6-7 % gap to tier 3 on axis at
-2.5 GHz from F2_F3p, 5 W, 150 C, w = 2.23 mm (128^2 window of 100 um pixels, bins of 0.558 mm)?

Method: ratio of Re chi - Re chi(0) per bin to the default solve, for a tighter GMRES tolerance,
50 um pixels, twice the Doppler classes, 128 nodes per decade, the full 8-population table; and,
as sensitivities (model parameters, not errors), gamma_c x 0.5 and x 2 and the speed x 1.1.
Also prints the eigenvalues of the dark pumping generator of the central class, and the
pixel-centre bin mean of the Gaussian intensity against the exact annulus mean.

Usage (scratch copy of the repo, its own venv):
    uv run --no-sync python docs/research/checks/tier2_variants.py

Result (M3 Max, 2026-12-03, 9.1 s): tolerance 1e-8, 37 classes (default 19), 128 nodes per
decade and the full table: 1.0000 in every bin; 50 um pixels: 0.9976-1.0024. So tier 2's
numerics are below 0.25 %. Sensitivities: gamma_c x 0.5 gives 0.982 on axis and 1.104 in bin
12; gamma_c x 2 gives 1.028 and 0.763; speed x 1.1 gives 0.985 on axis. Dark eigenvalues of
the central class: -93919 (x3), -35220, 0 s^-1, so the slowest dark mode relaxes at
3.5e4 s^-1 (29 us). Pixel-bin over exact mean intensity: within 0.6 % in bins 1-10,
0.8 % in bin 11, 9 % in bin 12.
"""
import dataclasses, math, time, json
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
from alkalichi.ballistic import plane_grid
from alkalichi.constants import CELL_RADIUS
from alkalichi.nonlocal_chi import chi_map, default_transport, nonlocal_medium
from alkalichi.slab import Transport
from alkalichi.propagation import field_intensity, gaussian_field
from alkalichi.pumping import build_pumping_table

T, W, DET, P = 423.15, 2.23e-3, -2.5e9, 5.0
edges = np.linspace(0, 3 * W, 13)

def run(table, pixel=100e-6, window=128, tol=1e-5, transport=None):
    x = (np.arange(window) - window / 2) * pixel
    grid = plane_grid(x, x, CELL_RADIUS)
    inten = field_intensity(gaussian_field(grid, P, W))
    tr = transport or default_transport(table)
    med = nonlocal_medium(grid, table, tr)
    chi, st = chi_map(med, inten, tolerance=tol)
    chi = np.asarray(chi)
    r = np.hypot(x[:, None], x[None, :])
    idx = np.digitize(r, edges) - 1
    bins = np.array([chi[idx == b].mean() for b in range(12)])
    return bins, med.chi_zero, float(np.max(np.asarray(inten))), st.residual

t0 = time.perf_counter()
# the uniform mesh of the record: v = 0 in the middle, doubled below
base_table = build_pumping_table(T, DET, n_velocity=19)
print("table s", round(time.perf_counter() - t0, 1), "n_velocity", base_table.n_velocity,
      "I_max node", base_table.intensities[-1], "u", base_table.speed, "R_SE", base_table.spin_exchange_rate)
base, chi0, ipk, res = run(base_table)
print("chi_zero", chi0, "peak I", ipk, "residual", res)
d0 = base - chi0
print("base Re", " ".join(f"{v:.5e}" for v in base.real))
print("base Im", " ".join(f"{v:.5e}" for v in base.imag))

# pumping eigenvalues at the peak node, Doppler-weighted spread
k = np.searchsorted(base_table.intensities, ipk)
for node in (k - 1, k):
    S = base_table.generator[node]
    ev = [np.sort(np.linalg.eigvals(S[j]).real) for j in range(S.shape[0])]
    mid = S.shape[0] // 2
    print("node I", base_table.intensities[node], "class0 eig", np.round(ev[mid], 1))
ev0 = np.sort(np.linalg.eigvals(base_table.generator[0][base_table.n_velocity // 2]).real)
print("dark eig class0", np.round(ev0, 1))

def report(name, bins):
    d = bins - chi0
    print(name, "ratio Re dchi / base:", " ".join(f"{v:.4f}" for v in d.real / d0.real),
          "| Im:", " ".join(f"{v:.4f}" for v in d.imag / d0.imag))

for tol in (1e-8,):
    report(f"tol {tol}", run(base_table, tol=tol)[0])
report("pixel 50um window 256", run(base_table, pixel=50e-6, window=256)[0])
tr = default_transport(base_table)
report("gamma_c x0.5", run(base_table, transport=dataclasses.replace(tr, rate=tr.rate * 0.5))[0])
report("gamma_c x2", run(base_table, transport=dataclasses.replace(tr, rate=tr.rate * 2))[0])
report("speed x1.1", run(base_table, transport=dataclasses.replace(tr, speed=tr.speed * 1.1))[0])
t0 = time.perf_counter()
tv = build_pumping_table(T, DET, n_velocity=2 * base_table.n_velocity - 1)
print("table nv s", round(time.perf_counter() - t0, 1))
b, c0v, *_ = run(tv)
print("chi_zero nv x2", c0v, "shift", c0v - chi0)
d = b - c0v
print("n_velocity x2 ratio Re:", " ".join(f"{v:.4f}" for v in d.real / d0.real))
tp = build_pumping_table(T, DET, points_per_decade=128)
report("ppd 128", run(tp)[0])
tf = build_pumping_table(T, DET, use_reflection=False)
report("full table", run(tf)[0])

# binning: pixel-centre bin mean vs exact annulus mean of the Gaussian intensity
x = (np.arange(128) - 64) * 100e-6
r = np.hypot(x[:, None], x[None, :])
I = np.exp(-2 * r**2 / W**2)
idx = np.digitize(r, edges) - 1
pix = np.array([I[idx == b].mean() for b in range(12)])
a, bb = edges[:-1], edges[1:]
exact = (W**2 / 4) * (np.exp(-2 * a**2 / W**2) - np.exp(-2 * bb**2 / W**2)) * 2 / (bb**2 - a**2) * 1.0
print("binning pixel/exact mean I:", " ".join(f"{v:.5f}" for v in pix / exact))
