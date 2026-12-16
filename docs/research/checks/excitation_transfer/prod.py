"""Production sweep: class tables and multipole channels over (v, alpha). Usage:
  python prod.py TAG SCALE_G SCALE_E VLIST(comma, m/s) NSMALL NLARGE AMAX X DU DUA WORKERS [AMIN]
Writes TAG.npz and progress log_TAG.txt (done/total, ETA) next to this file."""
import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, time, pathlib
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import numpy as np
import multiprocessing as mp

G = {}


def init(sg, se):
    import hfcore as hc, obs
    s = hc.build(sg, se)
    G.update(hc=hc, obs=obs, s=s, C=obs.classes(s), M=obs.multipole_setup(s))


def work(task):
    iv, v, ia, al, X, du, dua = task
    hc, obs = G["hc"], G["obs"]
    tau = np.sqrt(hc.C_CODE / (al * v)) / v
    S, ns = hc.full_S(G["s"], al, tau, X=X, du=du, du_alpha=dua)
    err = np.abs(np.swapaxes(S.conj(), 1, 2) @ S - np.eye(256)).max(axis=(1, 2))
    T, E, coh = obs.class_probs(S, G["C"])
    mc = obs.multipole_channels(S, G["M"])
    return iv, ia, T, E, coh, mc, err, ns


def main():
    tag = sys.argv[1]; sg, se = float(sys.argv[2]), float(sys.argv[3])
    vs = np.array([float(x) for x in sys.argv[4].split(",")])
    nsmall, nlarge, amax, X, du, dua, nw = int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7]), float(sys.argv[8]), float(sys.argv[9]), float(sys.argv[10]), int(sys.argv[11])
    amin = float(sys.argv[12]) if len(sys.argv) > 12 else 1e-3
    alphas = np.concatenate([np.geomspace(amin, 1, nsmall, endpoint=False), np.linspace(1, amax, nlarge)])
    chunk = 6
    tasks = []
    for iv, v in enumerate(vs):
        for st in range(0, len(alphas), chunk):
            ia = np.arange(st, min(st + chunk, len(alphas)))
            tasks.append((iv, v, ia, alphas[ia], X, du, dua))
    tasks.sort(key=lambda t: -t[3].max())  # longest first
    nv, na = len(vs), len(alphas)
    T = np.zeros((nv, na, 8, 8)); E = np.zeros((nv, na, 8, 8)); coh = np.zeros((nv, na), complex)
    err = np.zeros((nv, na)); MC = {}
    log = HERE / f"log_{tag}.txt"; t0 = time.time()
    with mp.get_context("spawn").Pool(nw, initializer=init, initargs=(sg, se)) as pool:
        for k, (iv, ia, t, e, c, mc, er, ns) in enumerate(pool.imap_unordered(work, tasks), 1):
            T[iv, ia] = t; E[iv, ia] = e; coh[iv, ia] = c; err[iv, ia] = er
            for key, val in mc.items():
                MC.setdefault(key, np.zeros((nv, na), complex))[iv, ia] = val
            el = time.time() - t0
            log.write_text(f"{tag}: {k}/{len(tasks)} chunks done, elapsed {el:.0f} s, ETA {el / k * (len(tasks) - k):.0f} s\n")
    init(sg, se)
    C = G["C"]
    np.savez(HERE / f"{tag}.npz", vs=vs, alphas=alphas, T=T, E=E, coh=coh, err=err, amax=amax, nlarge=nlarge,
             cin=np.array(C["cin"]), ctr=np.array(C["ctr"]), mc_keys=np.array([str(k) for k in MC]),
             mc=np.array([MC[k] for k in MC]), settings=np.array([sg, se, X, du, dua, amin]))
    print(f"{tag}: done in {time.time() - t0:.0f} s; max unitarity error {err.max():.1e}")


if __name__ == "__main__":
    main()
