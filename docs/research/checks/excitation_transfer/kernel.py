"""F-resolved, rotation-invariant collision kernel of Rb87 5P3/2 + 5S1/2 resonant collisions, isotropic partner.

The partner B sits in one hyperfine level P (ground F_B = 1, 2 or excited F'_B = 0..3) with the isotropic state
s_P = P_P / (2F + 1). For each P the kernel K_P acts linearly on the state rho of atom A, within A's ground and
excited manifolds (A's optical coherences are left to Gamma_self):
    P ground, rho excited: K_P rho = Tr_B[S11 (rho x s_P) S11^+] + Tr_B[S21 (rho x s_P) S21^+] - rho
    P excited, rho ground: the same S with the partner in the excited slot (sector 1 = |e g>, sector 2 = |g e>).
The collisions are isotropic, so K_P is averaged over rotations: projected onto the multipoles T^k_q(F1, F2) of A,
    c^k[out pair, in pair] = 1 / (2k + 1) sum_q <<T^k_q(out)| K_P |T^k_q(in)>>,
(T^k_q)_(m1 m2) = (-1)^(F2 - m2) <F1 m1 F2 -m2 | k q>, the convention of resint.tensors and of alkalichi.
The S matrices are hfcore's (straight lines, C3/R^3, both atoms' hyperfine Hamiltonians); the alpha integral is
integ.py's and the thermal average analyse.py's (kernel_analyse.py).

Usage (same sweep arguments as prod.py):
  python kernel.py TAG SCALE_G SCALE_E VLIST NSMALL NLARGE AMAX X DU DUA WORKERS [AMIN] [--log PATH] [--check]
Writes TAG.npz next to this file; progress (done/total, rate, ETA) in PATH (default ~/kernel_TAG.log). --check also
stores obs.multipole_channels per trajectory (kernel_analyse.py compares them with the reconstructed kernel).
"""

import os

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import multiprocessing as mp  # noqa: E402  (after the thread limits above)

import numpy as np  # noqa: E402  (BLAS reads the thread limits at import)

LEVELS = (
    ("g", 1),
    ("g", 2),
    ("e", 0),
    ("e", 1),
    ("e", 2),
    ("e", 3),
)  # partner levels and A's levels
MANIFOLD_SIZE = {"g": 8, "e": 16}
RANKS = 7  # k = 0..6 (F' = 3 x F' = 3)
PAIRS = tuple(
    (a, b)
    for man in ("g", "e")
    for a, la in enumerate(LEVELS)
    for b, lb in enumerate(LEVELS)
    if la[0] == man and lb[0] == man
)  # 4 ground pairs, then 16 excited pairs


def rank_range(pair):
    fa, fb = LEVELS[pair[0]][1], LEVELS[pair[1]][1]
    return range(abs(fa - fb), fa + fb + 1)


def entries():
    """Allowed (partner, rank, out pair, in pair) of the kernel, in storage order."""
    out = []
    for p, (pman, _) in enumerate(LEVELS):
        source = (
            "e" if pman == "g" else "g"
        )  # a ground partner acts on an excited A and vice versa
        for k in range(RANKS):
            for o, po in enumerate(PAIRS):
                for i, pi in enumerate(PAIRS):
                    if (
                        LEVELS[pi[0]][0] == source
                        and k in rank_range(po)
                        and k in rank_range(pi)
                    ):
                        out.append((p, k, o, i))
    return np.array(out)


def manifold_tensors(labels, man):
    """Multipole basis of one manifold: W (n_mult, n^2) rows vec(T^k_q(F1, F2)) (real), and rows[(k, pair)] -> q rows."""
    from hfcore import cg

    n = len(labels)
    W, rows = [], {}
    for pair in PAIRS:
        if LEVELS[pair[0]][0] != man:
            continue
        f1, f2 = LEVELS[pair[0]][1], LEVELS[pair[1]][1]
        for k in rank_range(pair):
            idx = []
            for q in range(-k, k + 1):
                T = np.zeros((n, n))
                for i, (fi, mi) in enumerate(labels):
                    for j, (fj, mj) in enumerate(labels):
                        if fi == f1 and fj == f2 and abs(mi - mj - q) < 1e-9:
                            T[i, j] = (-1) ** round(f2 - mj) * cg(f1, mi, f2, -mj, k, q)
                idx.append(len(W))
                W.append(T.reshape(-1))
            rows[(k, PAIRS.index(pair))] = np.array(idx)
    W = np.array(W)
    assert W.shape == (n * n, n * n) and np.allclose(W @ W.T, np.eye(n * n), atol=1e-12)
    return W, rows


G = {}


def init(sg, se, check):
    import hfcore as hc
    import obs

    s = hc.build(sg, se)
    labels = {"g": s["Lg"], "e": s["Le"]}
    tens = {m: manifold_tensors(labels[m], m) for m in ("g", "e")}
    sel = {
        p: np.array([f == lev[1] for f, _ in labels[lev[0]]])
        for p, lev in enumerate(LEVELS)
    }
    G.update(
        hc=hc,
        obs=obs,
        s=s,
        C=obs.classes(s),
        tens=tens,
        sel=sel,
        ent=entries(),
        check=check,
        M=obs.multipole_setup(s) if check else None,
    )


def blocks(S, p):
    """Superoperator blocks {(out manifold, in manifold): M (n, n_out^2, n_in^2)} of partner level p, before the -1."""
    n = S.shape[0]
    S11 = S[:, :128, :128].reshape(
        n, 16, 8, 16, 8
    )  # (A e, B g) <- (A e, B g); A = engine slot 1
    S21 = S[:, 128:, :128].reshape(n, 8, 16, 16, 8)  # (A g, B e) <- (A e, B g)
    man, f = LEVELS[p]
    m = G["sel"][p]
    w = 1.0 / (2 * f + 1)
    if man == "g":  # partner ground in slot 2, our atom excited in slot 1
        a, b = S11[..., m], S21[..., m]
        ee = np.einsum("nickb,njclb->nijkl", a, a.conj()) * w
        ge = np.einsum("nadkb,nAdlb->naAkl", b, b.conj()) * w
        return {("e", "e"): ee.reshape(n, 256, 256), ("g", "e"): ge.reshape(n, 64, 256)}
    a, b = (
        S11[:, :, :, m],
        S21[:, :, :, m],
    )  # partner excited in slot 1, our atom ground in slot 2
    gg = np.einsum("nickb,niCkB->ncCbB", a, a.conj()) * w
    eg = np.einsum("nadkb,naDkB->ndDbB", b, b.conj()) * w
    return {("g", "g"): gg.reshape(n, 64, 64), ("e", "g"): eg.reshape(n, 256, 64)}


def reduced(S):
    """Kernel entries (n, len(entries())) per trajectory, the identity subtracted (integrands of integ)."""
    n = S.shape[0]
    ent = G["ent"]
    out = np.zeros((n, len(ent)), complex)
    for p in range(len(LEVELS)):
        for (mo, mi), M in blocks(S, p).items():
            Wo, ro = G["tens"][mo]
            Wi, ri = G["tens"][mi]
            C = Wo @ M @ Wi.T  # T real: <<T_out| M |T_in>>
            for e, (pp, k, o, i) in enumerate(ent):
                if (
                    pp == p
                    and (k, o) in ro
                    and (k, i) in ri
                    and LEVELS[PAIRS[o][0]][0] == mo
                    and LEVELS[PAIRS[i][0]][0] == mi
                ):
                    out[:, e] = C[:, ro[(k, o)], ri[(k, i)]].mean(axis=-1) - (
                        1.0 if o == i else 0.0
                    )
    return out


def work(task):
    iv, v, ia, al, X, du, dua = task
    hc, obs = G["hc"], G["obs"]
    tau = np.sqrt(hc.C_CODE / (al * v)) / v
    S, _ = hc.full_S(G["s"], al, tau, X=X, du=du, du_alpha=dua)
    err = np.abs(np.swapaxes(S.conj(), 1, 2) @ S - np.eye(256)).max(axis=(1, 2))
    _, _, coh = obs.class_probs(S, G["C"])
    mc = obs.multipole_channels(S, G["M"]) if G["check"] else {}
    return iv, ia, reduced(S), coh, mc, err


def cost(alphas, X, du, dua):
    """Magnus steps of a chunk (hfcore.smatrix_block): the ETA weight."""
    h = min(du, dua / max(alphas.max(), 1e-9))
    return np.ceil(2 * np.arcsinh(X) / h)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    check = "--check" in sys.argv
    tag = args[0]
    sg, se = float(args[1]), float(args[2])
    log = (
        pathlib.Path(sys.argv[sys.argv.index("--log") + 1]).expanduser()
        if "--log" in sys.argv
        else pathlib.Path.home() / f"kernel_{tag}.log"
    )
    if "--log" in sys.argv:
        args.remove(sys.argv[sys.argv.index("--log") + 1])
    vs = np.array([float(x) for x in args[3].split(",")])
    nsmall, nlarge, amax, X, du, dua, nw = (
        int(args[4]),
        int(args[5]),
        float(args[6]),
        float(args[7]),
        float(args[8]),
        float(args[9]),
        int(args[10]),
    )
    amin = float(args[11]) if len(args) > 11 else 1e-3
    alphas = np.concatenate(
        [np.geomspace(amin, 1, nsmall, endpoint=False), np.linspace(1, amax, nlarge)]
    )
    chunk = 6
    tasks = []
    for iv, v in enumerate(vs):
        for st in range(0, len(alphas), chunk):
            ia = np.arange(st, min(st + chunk, len(alphas)))
            tasks.append((iv, v, ia, alphas[ia], X, du, dua))
    tasks.sort(key=lambda t: -t[3].max())  # longest first
    weights = np.array([cost(t[3], X, du, dua) * len(t[2]) for t in tasks])
    nv, na, ne = len(vs), len(alphas), len(entries())
    K = np.zeros((nv, na, ne), complex)
    coh = np.zeros((nv, na), complex)
    err = np.zeros((nv, na))
    MC = {}
    t0 = time.time()
    done_w = 0.0
    done_t = 0
    log.write_text(
        f"{tag}: start {time.strftime('%Y-%m-%d %H:%M:%S')}, {len(tasks)} chunks, {nv * na} trajectories, {nw} workers\n"
    )
    with mp.get_context("spawn").Pool(
        nw, initializer=init, initargs=(sg, se, check)
    ) as pool:
        for k, (iv, ia, red, c, mc, er) in enumerate(
            pool.imap_unordered(work, tasks), 1
        ):
            K[iv, ia] = red
            coh[iv, ia] = c
            err[iv, ia] = er
            for key, val in mc.items():
                MC.setdefault(key, np.zeros((nv, na), complex))[iv, ia] = val
            done_t += len(ia)
            done_w += cost(alphas[ia], X, du, dua) * len(ia)
            el = time.time() - t0
            eta = el / done_w * (weights.sum() - done_w)
            with log.open("a") as fh:
                fh.write(
                    f"{tag}: {k}/{len(tasks)} chunks, {done_t}/{nv * na} trajectories, elapsed {el:.0f} s, "
                    f"rate {done_t / el:.2f} traj/s, ETA {eta:.0f} s (step-weighted)\n"
                )
    np.savez(
        HERE / f"{tag}.npz",
        vs=vs,
        alphas=alphas,
        K=K,
        coh=coh,
        err=err,
        amax=amax,
        nlarge=nlarge,
        entries=entries(),
        mc_keys=np.array([str(k) for k in MC]),
        mc=np.array([MC[k] for k in MC]) if MC else np.zeros((0, nv, na)),
        settings=np.array([sg, se, X, du, dua, amin]),
    )
    msg = f"{tag}: done in {time.time() - t0:.0f} s; max unitarity error {err.max():.1e}; wrote {HERE / (tag + '.npz')}"
    with log.open("a") as fh:
        fh.write(msg + "\n")
    print(msg)


if __name__ == "__main__":
    main()
