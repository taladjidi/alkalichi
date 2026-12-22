"""Actual / estimated trapezoid error of quadrature_error, above and below the 1e-10 floor of its docstring.

One unit-amplitude Voigt profile, k u = 1, y = gamma_perp / (k u) = 0.0226508 (Rb87 D2 at 423 K, waist
2.23 mm, as in tests/test_doppler.py), x_r from -6 to 6 every 0.02, odd n from 9 to 2997 every 4.
Run 2026-12-22 at a velocity cutoff of 5 on an Apple M3 Max:
    uv run --no-sync python docs/research/checks/doppler_safety_floor.py
estimate in (1e-10, inf]: max actual/estimate 1.006 at n=561 x_r=4.04; max actual 2.94e+01
estimate in (1e-11, 1e-10]: max actual/estimate 1.660 at n=149 x_r=-4.96; max actual 1.00e-10
estimate in (1e-12, 1e-11]: max actual/estimate 12.210 at n=261 x_r=-5.02; max actual 1.66e-11
estimate in (1e-13, 1e-12]: max actual/estimate 126.624 at n=421 x_r=-5.02; max actual 1.30e-11
estimate <= 1e-10: max actual 1.00e-10; peak |<1/(z-x)>| 1.728
"""
import numpy as np
from scipy.special import wofz
from alkalichi.doppler import doppler_mesh, quadrature_error

Y = 0.0226508
centres = np.arange(-6.0, 6.0001, 0.02)
z = centres + 1j * Y
exact = -1j * np.sqrt(np.pi) * wofz(z)
rows = []
for n in range(9, 3000, 4):
    x, w = doppler_mesh(n)
    actual = np.abs(np.sum(w / (z[:, None] - x), axis=1) - exact)
    est = np.array([quadrature_error(n, np.array([c]), np.ones(1), Y, 1.0) for c in centres])
    rows.append(np.stack([np.full_like(est, n), centres, actual, est]))
r = np.concatenate(rows, axis=1)
n, c, a, e = r
for lo, hi in [(1e-10, np.inf), (1e-11, 1e-10), (1e-12, 1e-11), (1e-13, 1e-12)]:
    m = (e > lo) & (e <= hi)
    i = np.argmax(a[m] / e[m])
    print(f"estimate in ({lo:.0e}, {hi:.0e}]: max actual/estimate {np.max(a[m]/e[m]):.3f} at n={n[m][i]:.0f} x_r={c[m][i]:.2f}; max actual {np.max(a[m]):.2e}")
m = e <= 1e-10
print(f"estimate <= 1e-10: max actual {np.max(a[m]):.2e}; peak |<1/(z-x)>| {np.max(np.abs(exact)):.3f}")
