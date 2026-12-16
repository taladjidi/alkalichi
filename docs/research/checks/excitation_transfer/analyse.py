"""Thermal average over the relative speed (Maxwell, mu = m/2, 423.15 K) of the per-velocity alpha-integrals.
Usage: python analyse.py DEFECT.npz SUDDEN.npz [json_out]"""
import sys, json, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import numpy as np, integ
from scipy.special import roots_genlaguerre
from scipy.interpolate import CubicSpline
KB, M, TEMP = 1.380649e-23, 1.443160648e-25, 423.15
MU = M / 2


def thermal(vs, y, n=48, every=1):
    """<y(v)> over the relative-speed Maxwellian: spline in log v through the samples, clamped outside."""
    x, w = roots_genlaguerre(n, 0.5); w = w * 2 / np.sqrt(np.pi)
    v = np.sqrt(2 * KB * TEMP * x / MU)
    lv = np.log(vs[::every]); yy = np.asarray(y)[::every]
    sp = CubicSpline(lv, yy, axis=0)
    vals = sp(np.clip(np.log(v), lv[0], lv[-1]))
    return np.tensordot(w, vals, axes=(0, 0))


def tables(d):
    a, nl = d["alphas"], int(d["nlarge"])
    R = integ.integ(d["T"], a, nl, axis=1)[0]   # (nv, cin, ctr)
    E = integ.integ(d["E"], a, nl, axis=1)[0]
    mc = {k: integ.integ((1 - v) if eval(k)[0] == eval(k)[1] else v, a, nl, axis=1)[0] for k, v in d["mc"].items()}
    coh = integ.integ(1 - d["coh"], a, nl, axis=1)[0]
    return R, E, mc, coh


def summary(d, every=1, n=48):
    R, E, mc, coh = tables(d)
    vs = d["vs"]
    av = (lambda y: thermal(vs, y, n=n, every=every)) if len(vs) > 1 else (lambda y: np.asarray(y)[0])
    cin, ctr = [tuple(x) for x in d["cin"]], [tuple(x) for x in d["ctr"]]
    Rt = av(R)
    out = {"total": float(Rt.sum())}
    # input weights of F_B: 16*(2F_B+1)/128 ; tables are already /128 -> conditional rates divide by weight
    wB = {1: 16 * 3 / 128, 2: 16 * 5 / 128}
    for fb in (1, 2):
        for fa in (1, 2):
            out[f"k[{fb}->{fa}]"] = float(sum(Rt[i, j] for i, x in enumerate(cin) for j, y in enumerate(ctr) if x[1] == fb and y[0] == fa) / wB[fb])
    out["Fcons"] = float(sum(Rt[i, j] for i, x in enumerate(cin) for j, y in enumerate(ctr) if x[1] == y[0]))
    out["Fchange"] = out["total"] - out["Fcons"]
    out["Fpp_given_Fp_same"] = float(sum(Rt[i, j] for i, x in enumerate(cin) for j, y in enumerate(ctr) if x[0] == y[1]))
    Et = av(E)
    # elastic (no swap) change of the partner's ground F, and of the excited atom's F'
    out["el_FB_change"] = float(sum(Et[i, j] for i, x in enumerate(cin) for j, y in enumerate(cin) if x[1] != y[1]))
    out["el_FBsame_Fpchange"] = float(sum(Et[i, j] for i, x in enumerate(cin) for j, y in enumerate(cin) if x[1] == y[1] and x[0] != y[0]))
    m = {k: float(av(v)) for k, v in mc.items()}
    def g(k):
        return m[str(k)]
    tr = g(("eA", "eB", 0))
    out.update({
        "transfer_mc": tr,
        "coh_HWHM": float(av(coh)),
        "destr_k": [g(("eA", "eA", k)) for k in (1, 2, 3)],
        "elastic_k": [g(("eA", "eA", k)) - g(("eA", "eA", 0)) for k in (1, 2, 3)],
        "memory_down": g(("eA", "gA", 1)) / g(("eA", "gA", 0)),
        "memory_up": g(("gB", "eB", 1)) / g(("gB", "eB", 0)),
        "carried_k": [g(("eA", "eB", k)) for k in (1, 2, 3)],
        "ground_depol": g(("gB", "gB", 1)) - g(("gB", "gB", 0)),
    })
    return out, (R, vs, cin, ctr)


if __name__ == "__main__":
    dd = integ.load(sys.argv[1]); ds = integ.load(sys.argv[2])
    o, (R, vs, cin, ctr) = summary(dd); s, _ = summary(ds)
    o2, _ = summary(dd, every=2)
    print("per-velocity total transfer (N gamma lbar^3):", " ".join(f"{v:.0f}:{r:.4f}" for v, r in zip(vs, R.sum((1, 2)))))
    print(f"{'quantity':22s} {'sudden':>10s} {'defect':>10s} {'ratio':>8s} {'v-interp(5pt)':>14s}")
    for k in o:
        a, b, c = s[k], o[k], o2[k]
        if isinstance(a, list):
            for i, (x, y, z) in enumerate(zip(a, b, c)):
                print(f"{k + str(i + 1):22s} {x:10.4f} {y:10.4f} {y / x:8.4f} {z / x:14.4f}")
        else:
            print(f"{k:22s} {a:10.4f} {b:10.4f} {b / a if a else float('nan'):8.4f} {c / a if a else float('nan'):14.4f}")
    if len(sys.argv) > 3:
        json.dump({"defect": o, "sudden": s}, open(sys.argv[3], "w"), indent=1)
