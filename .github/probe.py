"""Probe: ulp differences of the one-term weighted slab against node interpolation (apply, solve)."""
import sys
sys.path.insert(0, "tests")
import numpy as np
import test_transfer_weights as tw
from alkalichi import native, nonlocal_chi
from conftest import SYNTHETIC_THERMAL, SYNTHETIC_TOLERANCE, SYNTHETIC_TRACE, synthetic_case

case = synthetic_case()
nodes = np.asarray(case["nodes"])
for seed in [tw.SEED, 1, 2, 3, 4, 5, 6, 7]:
    plain = tw._synthetic_slab(case, nodes)
    weighted = tw._synthetic_slab(case, nodes[:, None], n_base=1)
    rng = np.random.default_rng(seed)
    intensity = case["intensity"]
    native.slab_prepare(plain, case["tau"], intensity)
    index, t = native.slab_interpolation(plain)
    weights = np.stack([intensity, 1 - t, t])
    native.slab_prepare(weighted, case["tau"], weights)
    shape = native.slab_shape(plain)
    apply_ulp = 0.0
    for velocity in range(shape.n_velocity):
        y = rng.standard_normal((shape.n_ground, shape.pixels))
        e, _ = native.slab_apply(plain, velocity, y)
        g, _ = native.slab_apply(weighted, velocity, y)
        apply_ulp = max(apply_ulp, tw._ulp(g, e))
    tables = (shape.n_nodes, shape.n_velocity, shape.n_ground)
    readout = rng.standard_normal(tables) + 1j * rng.standard_normal(tables)
    trace = rng.uniform(*SYNTHETIC_TRACE, tables)
    thermal = rng.uniform(*SYNTHETIC_THERMAL, shape.n_ground)
    numbers = (SYNTHETIC_TOLERANCE, nonlocal_chi.KRYLOV_DIMENSION, tw.SYNTHETIC_RESTARTS)
    e = native.slab_solve(plain, intensity, thermal, readout, trace, *numbers)
    g = native.slab_solve(weighted, weights, thermal, readout[:, None], trace[:, None], *numbers)
    e2 = native.slab_solve(plain, intensity, thermal, readout, trace, *numbers)
    g2 = native.slab_solve(weighted, weights, thermal, readout[:, None], trace[:, None], *numbers)
    twin = tw._synthetic_slab(case, nodes)
    native.slab_prepare(twin, case["tau"], intensity)
    e3 = native.slab_solve(twin, intensity, thermal, readout, trace, *numbers)
    native.slab_destroy(twin)
    print("  twin plain slab", tw._ulp(e3.chi, e.chi), "weighted rerun", tw._ulp(g2.chi, g.chi),
          "worst pixels", np.argsort(np.abs(g.chi - e.chi).ravel())[-3:], "of", g.chi.shape,
          {k: v for k, v in e._asdict().items() if np.ndim(v) == 0} if hasattr(e, "_asdict") else "",
          {k: v for k, v in g._asdict().items() if np.ndim(v) == 0} if hasattr(g, "_asdict") else "")
    rel = np.max(np.abs(g.chi - e.chi)) / np.max(np.abs(e.chi))
    print(f"seed {seed}: apply {apply_ulp:.3g} ulp, chi {tw._ulp(g.chi, e.chi):.3g} ulp (rel {rel:.2e}), "
          f"deviation {tw._ulp(g.deviation, e.deviation):.3g} ulp, plain rerun {tw._ulp(e2.chi, e.chi):.3g} ulp, tol {SYNTHETIC_TOLERANCE}")
    native.slab_destroy(plain); native.slab_destroy(weighted)
