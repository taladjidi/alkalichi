"""Alpha integral, thermal average, checks and temperature fit of kernel.py sweeps; writes the kernel alkalichi ships.

Usage:
  python kernel_analyse.py check SWEEP.npz [--json full.json --section defect|sudden]
  python kernel_analyse.py fit OUT.npz SWEEP.npz [SWEEP.npz ...]
  python kernel_analyse.py sudden OUT.npz SWEEP.npz
  python kernel_analyse.py thermal OUT.npz SWEEP.npz [SWEEP.npz ...]

check: unitarity; per-trajectory equality with obs.multipole_channels (sweeps run with --check); trace conservation of
the thermal kernel; the full.json observables re-derived from it (analyse.py's average: Gauss-Laguerre 48 on the sweep's
speeds), in N gamma lbar^3.
fit: merges the sweeps' speeds, averages the kernel over the relative-speed Maxwellian at FIT_TEMPERATURES (trapezoid in
log v on QUADRATURE_POINTS, the log-v spline clamped outside the speeds) and fits K(T) = c0 + x c1 + x^2 c2,
x = ln(T / REFERENCE_TEMPERATURE), per entry; prints the fit and quadrature errors.
sudden: one speed (the sudden kernel is speed independent): c0 = K, c1 = c2 = 0.
thermal: the unfitted Maxwell average (as fit) at THERMAL_CHECK_TEMPERATURES, for tests/test_transfer.py: levels, pairs,
entries as OUT.npz, temperatures (3,) K, thermal (3, 1656) complex.
OUT.npz (alkalichi.liouvillian.load_transfer_kernel): levels (6, 2) (0 ground / 1 excited, F), pairs (20, 2) into
levels, entries (1656, 4) (partner level, rank, out pair, in pair), coefficients (3, 1656) complex in N gamma lbar^3
(rate per unit partner fraction: n_c gamma lbar^3 c), reference_temperature, temperature_range, fit_error, settings.
"""

import json
import pathlib
import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import roots_genlaguerre

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import hfcore
import integ
import kernel
from analyse import KB, MU, TEMP

REFERENCE_TEMPERATURE = 423.15  # K; analyse.py TEMP, the temperature of full.json
TEMPERATURE_RANGE = (300.0, 500.0)  # K; owner: valid from 60 degC (333 K), with margin
FIT_TEMPERATURES = np.linspace(
    *TEMPERATURE_RANGE, 21
)  # K; fit nodes (21 measured enough: degree 2 error 1.2e-4)
THERMAL_CHECK_TEMPERATURES = (
    300.0,
    333.15,
    500.0,
)  # K; the fit range ends and 60 degC (owner's lowest cell temperature), unfitted reference of tests/test_transfer.py
FIT_DEGREE = 2  # quadratic in ln(T / T_ref): max error 1.2e-4 of max |c| per partner (degree 3: 5e-6)
QUADRATURE_SPAN = (
    1.0,
    6000.0,
)  # m/s; log-v trapezoid span; Maxwell weight outside < 1e-8 at 300-500 K
QUADRATURE_POINTS = 40001  # trapezoid nodes in log v; against Gauss-Laguerre 200: 1e-4 to 3e-4 of max |c|
GAUSS_LAGUERRE_NODES = 48  # analyse.thermal's rule, for the full.json comparison
OFFSET = {"g": 0, "e": 8}  # single-atom order: ground 8 states, then excited 16
STATES = 24
F_OF_STATE = (
    [1] * 3 + [2] * 5 + [0] + [1] * 3 + [2] * 5 + [3] * 7
)  # hfcore Lg then Le order


def embedded_tensors():
    """T^k_q(pair) on the 24 single-atom states, {(k, pair index): (2k+1, 24, 24)}, and the hfcore system."""
    system = hfcore.build(1.0, 1.0)
    labels = {"g": system["Lg"], "e": system["Le"]}
    out = {}
    for man in ("g", "e"):
        matrix, rows = kernel.manifold_tensors(labels[man], man)
        n, o = len(labels[man]), OFFSET[man]
        for key, idx in rows.items():
            tensors = np.zeros((len(idx), STATES, STATES))
            tensors[:, o : o + n, o : o + n] = matrix[idx].reshape(len(idx), n, n)
            out[key] = tensors
    return out, system


def electron_ops(system):
    """Electron multipoles times 1_I on the 24 states, {(manifold, k): (2k+1, 24, 24)} (obs.multipole_channels' basis)."""
    out = {}
    for man, spin, coupling in (
        ("g", hfcore.R(1, 2), system["Ug"]),
        ("e", hfcore.R(3, 2), system["Ue"]),
    ):
        electron = hfcore.RI["tensors"](spin)
        o, n = OFFSET[man], coupling.shape[0]
        for k in range(int(2 * spin) + 1):
            tensors = np.zeros((2 * k + 1, STATES, STATES), complex)
            for q in range(-k, k + 1):
                tensors[q + k, o : o + n, o : o + n] = (
                    coupling @ np.kron(electron[(k, q)], np.eye(4)) @ coupling.T
                )
            out[(man, k)] = tensors
    return out


def superoperator(dense, tensors):
    """Single-atom superoperator (576, 576), row-major vec, of a dense kernel (7, 20, 20)."""
    out = np.zeros((STATES**2, STATES**2), complex)
    for k in range(kernel.RANKS):
        for o, i in zip(*np.nonzero(dense[k]), strict=True):
            t_out = tensors[(k, o)].reshape(2 * k + 1, -1)
            t_in = tensors[(k, i)].reshape(2 * k + 1, -1)
            out += dense[k, o, i] * t_out.T @ t_in
    return out


def dense_of(values):
    """Dense kernel (6, 7, 20, 20) of entry values (1656,)."""
    out = np.zeros(
        (len(kernel.LEVELS), kernel.RANKS, len(kernel.PAIRS), len(kernel.PAIRS)),
        complex,
    )
    for value, (p, k, o, i) in zip(values, kernel.entries(), strict=True):
        out[p, k, o, i] = value
    return out


def partner_mix(dense, man):
    """Kernel of a partner spread over manifold man with weights (2F+1)/n, (7, 20, 20)."""
    weights = [
        (2 * f + 1) / kernel.MANIFOLD_SIZE[man] if m == man else 0.0
        for m, f in kernel.LEVELS
    ]
    return np.tensordot(np.array(weights), dense, axes=1)


def identity_dense(man):
    """The identity on manifold man in kernel form, (7, 20, 20)."""
    out = np.zeros((kernel.RANKS, len(kernel.PAIRS), len(kernel.PAIRS)))
    for o, pair in enumerate(kernel.PAIRS):
        if kernel.LEVELS[pair[0]][0] == man:
            for k in kernel.rank_range(pair):
                out[k, o, o] = 1.0
    return out


def channel(matrix, ops, src, dst, k):
    """sum_q <<T_dst| M |T_src / 4>> / (2k+1): obs.multipole_channels' value for a single-atom superoperator."""
    t_in, t_out = ops[(src, k)], ops[(dst, k)]
    total = sum(
        np.vdot(t_out[q].reshape(-1), matrix @ (t_in[q].reshape(-1) / 4))
        for q in range(2 * k + 1)
    )
    return total / (2 * k + 1)


CHANNELS = (
    [("eA", "eA", k, "g", "e", "e") for k in range(4)]
    + [("eA", "gA", k, "g", "e", "g") for k in range(2)]
    + [("gB", "gB", k, "e", "g", "g") for k in range(2)]
    + [("gB", "eB", k, "e", "g", "e") for k in range(2)]
)  # (obs source, obs target, rank, partner manifold, source manifold, target manifold)


def channels_of(dense, tensors, ops, with_identity):
    """obs.multipole_channels' values of a dense kernel (6, 7, 20, 20), {(src, dst, k): value}."""
    other = {"g": "e", "e": "g"}
    maps = {}
    for man in ("g", "e"):
        mixed = partner_mix(dense, man) + (
            identity_dense(other[man]) if with_identity else 0.0
        )
        maps[man] = superoperator(mixed, tensors)
    return {
        (s, d, k): channel(maps[man], ops, a, b, k) for s, d, k, man, a, b in CHANNELS
    }


def check_channels(sweep, tensors, ops, count=6):
    """Max |kernel channel - obs.multipole_channels| over count random trajectories of a --check sweep."""
    keys = [str(k) for k in sweep["mc_keys"]]
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(count):
        iv, ia = rng.integers(sweep["K"].shape[0]), rng.integers(sweep["K"].shape[1])
        values = channels_of(
            dense_of(sweep["K"][iv, ia]), tensors, ops, with_identity=True
        )
        for key, value in values.items():
            worst = max(worst, abs(value - sweep["mc"][keys.index(str(key))][iv, ia]))
    return worst


def integrated(sweep):
    """Alpha integrals per speed: kernel (nv, 1656) complex (Re, Im integrated apart: integ takes .real) and coh HWHM (nv,)."""
    alphas, nlarge = sweep["alphas"], int(sweep["nlarge"])
    values = integ.integ(sweep["K"].real, alphas, nlarge, axis=1)[0]
    values = values + 1j * integ.integ(sweep["K"].imag, alphas, nlarge, axis=1)[0]
    return values, integ.integ(1 - sweep["coh"], alphas, nlarge, axis=1)[0]


def gauss_laguerre(speeds, values, temperature=TEMP):
    """analyse.thermal at temperature: Gauss-Laguerre GAUSS_LAGUERRE_NODES, log-v spline clamped."""
    x, w = roots_genlaguerre(GAUSS_LAGUERRE_NODES, 0.5)
    log_v = np.log(np.sqrt(2 * KB * temperature * x / MU))
    log_s = np.log(speeds)
    spline = CubicSpline(log_s, values, axis=0)
    return np.tensordot(
        w * 2 / np.sqrt(np.pi), spline(np.clip(log_v, log_s[0], log_s[-1])), axes=(0, 0)
    )


def maxwell(speeds, values, temperature, clamp=True):
    """<values> over the relative-speed Maxwellian (mu = m/2), trapezoid in log v, log-v spline (clamped or extrapolated)."""
    log_v = np.linspace(*np.log(QUADRATURE_SPAN), QUADRATURE_POINTS)
    v = np.exp(log_v)
    s2 = KB * temperature / MU
    density = (
        np.sqrt(2 / np.pi) * v**3 / s2**1.5 * np.exp(-(v**2) / (2 * s2))
    )  # pdf(v) dv/dlog v
    log_s = np.log(speeds)
    spline = CubicSpline(log_s, values, axis=0, extrapolate=not clamp)
    samples = spline(np.clip(log_v, log_s[0], log_s[-1]) if clamp else log_v)
    return np.trapezoid(density[:, None] * samples, log_v, axis=0)


def relative(a, b, mask=None):
    """Max over partner levels of max |a - b| on the entries in mask (all by default) over the partner's max |b|."""
    part = kernel.entries()[:, 0]
    keep = np.ones(part.size, bool) if mask is None else mask
    return max(
        np.abs(a - b)[..., (part == p) & keep].max() / np.abs(b[..., part == p]).max()
        for p in range(len(kernel.LEVELS))
    )


def observables(dense, tensors, ops):
    """full.json quantities of a thermal kernel (6, 7, 20, 20) in N gamma lbar^3."""
    projector = {
        level: np.diag(
            [
                1.0 * ((i >= 8) == (level[0] == "e") and f == level[1])
                for i, f in enumerate(F_OF_STATE)
            ]
        )
        for level in kernel.LEVELS
    }
    out: dict[str, float | list[float]] = {}
    rates_k: dict[str, float] = {}
    excited = np.sum([projector[("e", f)] for f in range(4)], axis=0) / 16
    for fb in (1, 2):
        matrix = superoperator(dense[kernel.LEVELS.index(("g", fb))], tensors)
        state = (matrix @ excited.reshape(-1)).reshape(STATES, STATES)
        for fa in (1, 2):
            rates_k[f"k[{fb}->{fa}]"] = float(
                np.trace(projector[("g", fa)] @ state).real
            )
    out.update(rates_k)
    out["total"] = sum(
        rates_k[f"k[{fb}->{fa}]"] * (2 * fb + 1) / 8 for fb in (1, 2) for fa in (1, 2)
    )
    matrix = superoperator(partner_mix(dense, "e"), tensors)
    out["el_FB_change"] = sum(
        float(
            np.trace(
                projector[("g", fo)]
                @ (matrix @ (projector[("g", fi)] / 8).reshape(-1)).reshape(
                    STATES, STATES
                )
            ).real
        )
        for fi, fo in ((1, 2), (2, 1))
    )
    rates = {
        key: value.real
        for key, value in channels_of(dense, tensors, ops, with_identity=False).items()
    }
    rates = {
        key: -value if key[0][0] == key[1][0] else value for key, value in rates.items()
    }  # analyse.py signs
    out["elastic_k"] = [
        rates[("eA", "eA", k)] - rates[("eA", "eA", 0)] for k in (1, 2, 3)
    ]
    out["memory_down"] = rates[("eA", "gA", 1)] / rates[("eA", "gA", 0)]
    out["ground_depol"] = rates[("gB", "gB", 1)] - rates[("gB", "gB", 0)]
    return out


def trace_leak(dense):
    """Max |d Tr / dt| per unit input population over partners and input levels (rank 0), over max |c|."""
    worst = 0.0
    for p in range(len(kernel.LEVELS)):
        for i, pair_in in enumerate(kernel.PAIRS):
            if pair_in[0] == pair_in[1]:
                total = sum(
                    np.sqrt(2 * kernel.LEVELS[pair_out[0]][1] + 1) * dense[p, 0, o, i]
                    for o, pair_out in enumerate(kernel.PAIRS)
                    if pair_out[0] == pair_out[1]
                )
                worst = max(
                    worst, abs(total) / np.sqrt(2 * kernel.LEVELS[pair_in[0]][1] + 1)
                )
    return worst / np.abs(dense).max()


def check(path, reference):
    """Print the checks of one sweep against reference (a full.json section, or None)."""
    sweep = dict(np.load(path))
    tensors, system = embedded_tensors()
    ops = electron_ops(system)
    print(
        f"trajectories {sweep['K'].shape[0] * sweep['K'].shape[1]}, max unitarity error {sweep['err'].max():.1e}"
    )
    if len(sweep["mc_keys"]):
        print(
            f"per-trajectory |kernel - obs.multipole_channels| max {check_channels(sweep, tensors, ops):.2e}"
        )
    values, coh = integrated(sweep)
    if len(sweep["vs"]) > 1:
        values, coh = (
            gauss_laguerre(sweep["vs"], values),
            float(gauss_laguerre(sweep["vs"], coh)),
        )
    else:
        values, coh = values[0], float(coh[0])
    dense = dense_of(values)
    print(f"coh_HWHM {coh:.6f}; trace leak {trace_leak(dense):.1e} of max |c|")
    print(f"{'quantity':16s} {'kernel':>10s} {'full.json':>10s}")
    for key, value in {**observables(dense, tensors, ops), "coh_HWHM": coh}.items():
        for j, x in enumerate(value if isinstance(value, list) else [value]):
            ref = reference.get(key) if reference else None
            r = (
                (ref[j] if isinstance(ref, list) else ref)
                if ref is not None
                else float("nan")
            )
            print(
                f"{key + (str(j + 1) if isinstance(value, list) else ''):16s} {x:10.5f} {r:10.5f}"
            )


def write(out, coefficients, fit_error, settings):
    """Write the kernel file alkalichi reads (module docstring)."""
    np.savez_compressed(
        out,
        levels=np.array([(0 if m == "g" else 1, f) for m, f in kernel.LEVELS]),
        pairs=np.array(kernel.PAIRS),
        entries=kernel.entries(),
        coefficients=coefficients,
        reference_temperature=REFERENCE_TEMPERATURE,
        temperature_range=np.array(TEMPERATURE_RANGE),
        fit_error=fit_error,
        settings=settings,
    )
    print(f"wrote {out}")


def fit(out, paths):
    """Merge the sweeps, fit the thermal kernel in ln T, print the errors and write out."""
    sweeps = [dict(np.load(p)) for p in paths]
    speeds = np.concatenate([s["vs"] for s in sweeps])
    values = np.concatenate([integrated(s)[0] for s in sweeps])
    order = np.argsort(speeds)
    speeds, values = speeds[order], values[order]
    thermal = np.array([maxwell(speeds, values, t) for t in FIT_TEMPERATURES])
    x = np.log(FIT_TEMPERATURES / REFERENCE_TEMPERATURE)
    vander = np.vander(x, FIT_DEGREE + 1, increasing=True)
    coefficients = np.linalg.lstsq(vander, thermal, rcond=None)[0]
    fit_error = relative(vander @ coefficients, thermal)
    print(f"speeds {speeds.tolist()}")
    print(
        f"fit error (degree {FIT_DEGREE}, {len(x)} temperatures) {fit_error:.2e} of max |c| per partner"
    )
    gc = np.isin(kernel.entries()[:, 2:], (1, 2)).any(
        axis=1
    )  # ground F = 1 / F = 2 coherence in or out
    for t in (TEMPERATURE_RANGE[0], REFERENCE_TEMPERATURE, TEMPERATURE_RANGE[1]):
        base, extrapolated = (
            maxwell(speeds, values, t),
            maxwell(speeds, values, t, clamp=False),
        )
        print(
            f"T {t:6.2f} K: clamp vs extrapolation {relative(extrapolated, base, ~gc):.1e}"
            f" (ground cross-F entries {relative(extrapolated, base, gc):.1e})"
        )
    reference = gauss_laguerre(sweeps[0]["vs"], integrated(sweeps[0])[0])
    print(
        f"T_ref against analyse.thermal of the first sweep (full.json): {relative(coefficients[0], reference, ~gc):.1e} off ground cross-F, {relative(coefficients[0], reference, gc):.1e} on them"
    )
    settings = np.concatenate([speeds, sweeps[0]["settings"]])
    write(out, coefficients, fit_error, settings)


def sudden(out, path):
    """Write the single-speed (speed-independent) sudden kernel as c0, with c1 = c2 = 0."""
    sweep = dict(np.load(path))
    values = integrated(sweep)[0][0]
    coefficients = np.zeros((FIT_DEGREE + 1, values.size), complex)
    coefficients[0] = values
    write(out, coefficients, 0.0, np.concatenate([sweep["vs"], sweep["settings"]]))


def thermal(out, paths):
    """Write the unfitted Maxwell average at THERMAL_CHECK_TEMPERATURES, merged as fit does."""
    sweeps = [dict(np.load(p)) for p in paths]
    speeds = np.concatenate([s["vs"] for s in sweeps])
    values = np.concatenate([integrated(s)[0] for s in sweeps])
    order = np.argsort(speeds)
    speeds, values = speeds[order], values[order]
    np.savez_compressed(
        out,
        levels=np.array([(0 if m == "g" else 1, f) for m, f in kernel.LEVELS]),
        pairs=np.array(kernel.PAIRS),
        entries=kernel.entries(),
        temperatures=np.array(THERMAL_CHECK_TEMPERATURES),
        thermal=np.array(
            [maxwell(speeds, values, t) for t in THERMAL_CHECK_TEMPERATURES]
        ),
    )
    print(f"wrote {out}")


def main():
    match sys.argv[1:]:
        case ["check", path, "--json", reference, "--section", section]:
            check(path, json.loads(pathlib.Path(reference).read_text())[section])
        case ["check", path]:
            check(path, None)
        case ["fit", out, *paths]:
            fit(out, paths)
        case ["sudden", out, path]:
            sudden(out, path)
        case ["thermal", out, *paths]:
            thermal(out, paths)
        case _:
            raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
