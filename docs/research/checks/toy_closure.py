"""Scalar toy of tier 2's BGK closure against exact velocity-resolved kinetics.

Question: does the BGK closure F = G * [(gamma_c + S) F + s] alone give tier 2's error profile
(too weak on axis, too strong in the wing)?

Method: one pumped fraction q per atom, dq/dt = R(r) (1 - q) - gamma_g q, with a Gaussian pump
rate R = R0 exp(-2 r^2 / w^2) and gamma_g = gamma_c = R_SE; collisions redraw v_perp at gamma_c;
the wall at R_cell resets q = 0 with cosine-law re-emission. "closure" solves the BGK equation
on a 288^2 grid of 100 um pixels with Skupin's G~(q) (GMRES, tolerance 1e-10); "exact" follows
2e5 test atoms (0.1 us steps, 150 us burn-in, 150 us sampling). numpy and scipy only.

Usage (scratch copy of the repo, its own venv):
    uv run --no-sync python docs/research/checks/toy_closure.py [R0 ...]    # default 1e5 3e5 1e6 s^-1

Result (M3 Max, 2026-12-03, 67 s, 22 s per R0; GMRES info 0; MC relative error 1.3e-3 in bin 0),
closure / exact in bins 1-12 of 0.558 mm:
    R0 1e5: 0.914 0.921 0.929 0.934 0.945 0.964 1.000 1.044 1.099 1.170 1.241 1.322
    R0 3e5: 0.924 0.932 0.945 0.958 0.977 1.000 1.039 1.084 1.142 1.213 1.285 1.367
    R0 1e6: 0.956 0.955 0.960 0.977 1.008 1.043 1.089 1.142 1.206 1.280 1.356 1.442
The same profile as tier 2 / tier 2.5 (tier25.py): the closure is 4-9 % weak on axis and
too strong beyond 1.25-1.75 w (the crossing moves in as R0 grows).
"""
import math, sys, time
import numpy as np
from scipy import special
from scipy.sparse.linalg import LinearOperator, gmres

u, gc, gg, w, Rc = 284.5, 9.39e4, 9.39e4, 2.23e-3, 12.7e-3
edges = np.linspace(0, 3 * w, 13)

def closure(R0, h=100e-6):
    n = 288
    x = (np.arange(n) - n / 2) * h
    r = np.hypot(x[:, None], x[None, :])
    m = (r < Rc).astype(float)
    Rr = R0 * np.exp(-2 * r**2 / w**2) * m
    kx = 2 * np.pi * np.fft.fftfreq(n, h); ky = 2 * np.pi * np.fft.rfftfreq(n, h)
    ku = np.hypot(kx[:, None], ky[None, :]) * u
    safe = np.where(ku == 0, 1, ku)
    G = np.where(ku == 0, 1 / gc, math.sqrt(math.pi) / safe * special.erfcx(gc / safe))
    conv = lambda f: np.fft.irfft2(np.fft.rfft2(f) * G, s=(n, n))
    A = LinearOperator((n * n, n * n), matvec=lambda q: (q.reshape(n, n) - m * conv((gc - Rr - gg) * q.reshape(n, n))).ravel())
    b = (m * conv(Rr)).ravel()
    q, info = gmres(A, b, rtol=1e-10, atol=0, restart=60, maxiter=200)
    q = q.reshape(n, n)
    idx = np.digitize(r, edges) - 1
    return np.array([q[idx == k].mean() for k in range(12)]), info

def exact_mc(R0, n_atoms=200_000, dt=0.1e-6, burn=150e-6, sample=150e-6, seed=0):
    rng = np.random.default_rng(seed)
    rr = Rc * np.sqrt(rng.random(n_atoms)); th = 2 * np.pi * rng.random(n_atoms)
    p = np.stack([rr * np.cos(th), rr * np.sin(th)], 1)
    v = rng.normal(0, u / math.sqrt(2), (n_atoms, 2))
    q = np.zeros(n_atoms)
    sums = np.zeros(12); cnt = np.zeros(12)
    nb, ns = int(round(burn / dt)), int(round(sample / dt))
    pc = 1 - math.exp(-gc * dt)
    for step in range(nb + ns):
        mid = p + 0.5 * dt * v
        Rm = R0 * np.exp(-2 * np.sum(mid**2, 1) / w**2)
        lam = Rm + gg
        qeq = Rm / lam
        q = qeq + (q - qeq) * np.exp(-lam * dt)
        p = p + v * dt
        out = np.sum(p**2, 1) > Rc**2
        if out.any():
            k = out.sum()
            nrm = p[out] / np.linalg.norm(p[out], axis=1, keepdims=True)
            p[out] = nrm * Rc * (1 - 1e-9)
            vn = u * np.sqrt(rng.exponential(size=k))
            vt = rng.normal(0, u / math.sqrt(2), k)
            az = np.stack([-nrm[:, 1], nrm[:, 0]], 1)
            v[out] = -vn[:, None] * nrm + vt[:, None] * az
            q[out] = 0.0
        col = rng.random(n_atoms) < pc
        v[col] = rng.normal(0, u / math.sqrt(2), (col.sum(), 2))
        if step >= nb:
            b = np.digitize(np.linalg.norm(p, axis=1), edges) - 1
            ok = b < 12
            sums += np.bincount(b[ok], q[ok], 12); cnt += np.bincount(b[ok], minlength=12)
    return sums / cnt, cnt

for R0 in [float(a) for a in sys.argv[1:]] or [1e5, 3e5, 1e6]:
    t = time.perf_counter()
    c, info = closure(R0)
    e, cnt = exact_mc(R0)
    print(f"R0 {R0:.3g} info {info} s {time.perf_counter()-t:.0f}")
    print("  closure q", " ".join(f"{a:.4f}" for a in c))
    print("  exact   q", " ".join(f"{a:.4f}" for a in e))
    print("  ratio   ", " ".join(f"{a:.3f}" for a in c / e), " (MC rel err bin0 ~", f"{1/np.sqrt(cnt[0]):.1e} per sample)")
