"""Alpha-integration exactly as calc/resint.py (trapezoid in y/alpha^2, below-grid y0/alpha0, tail mean/amax); rates in
units N gamma lbar^3 (x 0.75 pi)."""
import numpy as np
UNIT = 0.75 * np.pi


def integ(y, alphas, nlarge, axis=-1):
    y = np.moveaxis(np.asarray(y).real, axis, -1)
    body = np.trapezoid(y / alphas ** 2, alphas, axis=-1) + y[..., 0] / alphas[0]
    ntail = max(nlarge // 4, 20)
    tail = np.mean(y[..., -ntail:], axis=-1) / alphas[-1]
    return UNIT * (body + tail), UNIT * tail


def load(path):
    d = dict(np.load(path))
    d["mc"] = {k: v for k, v in zip(d["mc_keys"], d["mc"])}
    return d


def resint_like(d, iv=0):
    """Same keys as resint's output for velocity index iv."""
    a, nl = d["alphas"], int(d["nlarge"])
    out = {"coh_HWHM": integ(1 - d["coh"][iv], a, nl)[0], "transfer": integ(d["T"][iv].sum((1, 2)), a, nl)[0]}
    for k, v in d["mc"].items():
        src, dst = eval(k)[:2]
        out[k] = integ((1 - v[iv]) if src == dst else v[iv], a, nl)[0]
    return out
