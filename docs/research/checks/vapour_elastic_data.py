"""The elastic (Poisson atom) chi noise against the measured S(k) of Steinhauer et al.

One-off record (noise_2026-12-13, follow-up of vapour_elastic_noise.py). Paper:
https://arxiv.org/abs/2102.08279 (main text p. 2-4, supplement p. 10-12 of
https://arxiv.org/pdf/2102.08279). Data: the owner's S_k repository, data_m/ (read-only).

- Measured curves: data_m/04112020_Test<i>.mat, SkCorrected, from fluctImaging9.m. They are
  the "Exp" arrays of data_m/S_k_withabs_<Lfocus>mm.mat, the paper's figure files, which also
  hold the paper's theory SkWithAbsInitPop (N_b = 1.3, MTF applied). Identity asserted below.
- Prediction: the phase-only elastic source of vapour_elastic_noise.py (kappa = 1.27), through
  the page's moment equations, then motion in the 100 ns pulse, the ROI's fluence weighting,
  the measured MTF exp(-R^2 k^2 / 4) (supp. p. 12), and the analysis normalisation.
- The analysis estimator (5-image mean, x 5/4, per-image total normalisation, / N0,
  (S - 1) / Q + 1) is checked by Monte Carlo against the closed form for a classical term,
  with 1 and 4 pulses per frame.

Run: uv run --no-sync python docs/research/checks/vapour_elastic_data.py [path/to/S_k/data_m]
"""

import sys
from pathlib import Path

import numpy as np
from scipy.constants import c, hbar
from scipy.io import loadmat
from scipy.special import erf

import vapour_elastic_noise as elastic

DATA = Path("/Users/tangui/Documents/LKB/S_k/data_m")  # default, the owner's S_k repository
# Lfocus (mm) -> 04112020_Test<i>; SkCorrected equals S_k_withabs_<Lfocus>mm.mat "Exp" (asserted).
TESTS = {0: 3, 5: 5, 10: 7, 15: 9, 20: 6, 25: 11, 30: 14, 35: 16, 40: 12, 45: 15, 50: 13}
OTHER_TESTS = (1, 2, 8, 10, 17, 18, *range(19, 24), *range(25, 37))  # same day, configuration unknown
FOCUS_OFFSET = 1e-3  # m; tau = (Lfocus + 1 mm) / c gives the paper's 20, 53, 87, 153 ps at 5, 15, 25, 45 mm
RESOLUTION = 10e-6  # m, R of the MTF exp(-R^2 k^2 / 4) on S - 1, supp. p. 12
PIXEL = 6.5e-6  # m, fluctImaging9.m:17-18, Mag = 1 (stored in the Test files)
ROI_PIXELS = 901  # Test files: 901 kx bins and k[0] = dk, so padding = 1 (fluctImaging9.m:224)
CONVERSION = 3e4 / 2**16  # electrons per DN, fluctImaging9.m:20
QE = 0.485  # supp. p. 11
P_EXIT = 20e-3  # W, at the cell's exit, supp. p. 10
LONG = 500 * elastic.HELD  # s, the long weak pulse, 500 times longer and weaker (main p. 4, supp. p. 11)
FRAME = 7 / 200  # s between images: 200 images in 7 s, main p. 3
SUBSET = 5  # images in each mean, supp. p. 11
K_FIT = (0.02e6, 0.25e6)  # 1/m, fitted band: below 0.02 the data hold drifts, above 0.25 S - 1 < 0.5
K_SHOW = np.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]) * 1e6  # 1/m
K_REF = 0.1e6  # 1/m, the shape test's reference
SHOW_FOCUS = (0, 5, 15, 25, 45)  # mm, the paper's Fig. 2 times
MC_IMAGES = 200  # images per Monte Carlo ensemble, as in the experiment
MC_SIDE = 64  # pixels
MC_MEAN = 1000.0  # photons per pixel per pulse
MC_CONTRAST = 2e-3  # variance of the classical relative intensity per pixel; S - 1 = MC_MEAN * MC_CONTRAST
MC_SEED = 7


def load_measured(data):
    """Return k, the measured S and the paper's theory per Lfocus (mm), and the mean ROI counts (DN)."""
    measured, theory, counts = {}, {}, {}
    for focus, test in TESTS.items():
        run = loadmat(data / f"04112020_Test{test}.mat", variable_names=["SkCorrected", "k", "Mj", "Lfocus"])
        paper = loadmat(data / f"S_k_withabs_{focus}mm.mat")
        assert np.isclose(run["Lfocus"][0, 0], focus * 1e-3), (test, run["Lfocus"])
        assert np.array_equal(run["SkCorrected"].ravel(), paper["Exp"].ravel()), (test, focus)
        assert np.allclose(run["k"].ravel(), paper["k"].ravel(), rtol=1e-12)
        measured[focus] = run["SkCorrected"].ravel()
        theory[focus] = paper["SkWithAbsInitPop"].ravel()
        counts[focus] = run["Mj"].mean()
        k = run["k"].ravel()
    return k, measured, theory, counts


def mtf(k):
    """Return the measured response on S - 1, exp(-R^2 k^2 / 4) (supp. p. 12)."""
    return np.exp(-(RESOLUTION * k) ** 2 / 4)


def expected_electrons():
    """Return the photoelectrons one 100 ns pulse puts in the ROI: Q P_exit t_p / (hbar c k0) erf^2."""
    roi = ROI_PIXELS * PIXEL
    inside = erf(roi / (np.sqrt(2) * elastic.WAIST)) ** 2
    return QE * P_EXIT * elastic.PULSE / (hbar * c * elastic.K0) * inside


def elastic_steps(k, taus, held=elastic.HELD, dn_in=elastic.DN_IN):
    """Return Delta S at each correction step: raw (frozen, axis), x motion, x ROI weighting, x MTF."""
    rate = elastic.polarisability_spread() * elastic.K0**2 * abs(elastic.CHI) ** 2 * elastic.PHI0 / (4 * elastic.DENSITY)
    factor = np.array([elastic.motion(q, held) for q in k])
    base = elastic.spectra(k, lambda z: 0.0, taus, dn_in)
    frozen = elastic.spectra(k, lambda z: rate * np.exp(-elastic.ALPHA * z), taus, dn_in) - base
    moving = elastic.spectra(k, lambda z: factor * rate * np.exp(-elastic.ALPHA * z), taus, dn_in) - base
    weighted = elastic.window_weight(ROI_PIXELS * PIXEL) * moving
    return base, {"raw": frozen, "x motion": moving, "x ROI": weighted, "x MTF": mtf(k) * weighted}


def isotropic_shape(k, taus):
    """Return Delta S for an incoherent population source (both quadratures), 1 photon per mode at the exit."""
    unit = 1 / (elastic.L_CELL * elastic.TRANSMISSION)  # source(z) = unit exp(-alpha z) leaves 1 per mode
    base = elastic.spectra(k, lambda z: 0.0, taus)
    return elastic.spectra(k, lambda z: unit * np.exp(-elastic.ALPHA * z), taus, phase_only=False) - base


def fit_amplitude(excess, shape):
    """Return the least-squares amplitude a of excess = a shape and the rms residual."""
    amplitude = np.sum(excess * shape) / np.sum(shape**2)
    return amplitude, np.sqrt(np.mean((excess - amplitude * shape) ** 2))


def estimator(frames, quantum_efficiency):
    """Return S(k) - 1 of fluctImaging9.m's estimator for frames (images, ny, nx) of photoelectrons."""
    total = frames.sum(axis=(1, 2))
    normalised = frames * (total.mean() / total)[:, None, None]
    groups = normalised.reshape(-1, SUBSET, *frames.shape[1:])
    fluctuation = groups - groups.mean(axis=1, keepdims=True)
    power = np.mean(np.abs(np.fft.fft2(fluctuation.reshape(frames.shape))) ** 2, axis=0) / total.mean()
    power *= SUBSET / (SUBSET - 1)
    return (power - 1) / quantum_efficiency


def classical_frames(rng, pulses):
    """Return detected frames, each the sum of pulses independent classical speckles with Poisson light, QE thinned."""
    shape = (MC_IMAGES, pulses, MC_SIDE, MC_SIDE)
    intensity = MC_MEAN * (1 + np.sqrt(MC_CONTRAST) * rng.standard_normal(shape))
    return rng.binomial(rng.poisson(intensity), QE).sum(axis=1).astype(float)


def check_estimator():
    """Print the estimator's S - 1 for 1 and 4 pulses a frame against the closed form MC_MEAN MC_CONTRAST."""
    rng = np.random.default_rng(MC_SEED)
    expected = MC_MEAN * MC_CONTRAST
    for pulses in (1, 4):
        spectrum = estimator(classical_frames(rng, pulses), QE)
        spectrum[0, 0] = np.nan  # k = 0 is removed by the per-image normalisation
        mean = np.nanmean(spectrum)
        error = np.nanstd(spectrum) / np.sqrt(np.isfinite(spectrum).sum())
        print(f"  {pulses} pulse(s) a frame: S - 1 = {mean:.3f} +- {error:.3f}, closed form {expected:.3f}")
        assert abs(mean - expected) < 5 * error + 0.01 * expected, (pulses, mean)


def nearest(k, targets):
    """Return the indices of k nearest to each target."""
    return np.array([np.argmin(np.abs(k - q)) for q in targets])


def print_table(k, measured, theory, steps, foci):
    """Print measured S - 1, the paper's theory S - 1 and the elastic Delta S at each step, per Lfocus and k."""
    idx = nearest(k, K_SHOW)
    print("Lfocus mm | k 1/um | S-1 measured | S-1 paper theory | dS raw | x motion | x ROI | x MTF")
    for i, focus in enumerate(foci):
        for j in idx:
            row = [steps[name][i, j] for name in steps]
            print(f"{focus:9d} | {k[j] * 1e-6:6.3f} | {measured[focus][j] - 1:12.2f} | {theory[focus][j] - 1:16.2f} | "
                  + " | ".join(f"{v:.2f}" for v in row))


def print_shape(k, rows):
    """Print (S - 1)(k) / (S - 1)(K_REF), averaged over the curves, for each model."""
    idx = nearest(k, K_SHOW[K_SHOW >= K_REF])
    ref = nearest(k, [K_REF])[0]
    print("shape: (S-1)(k)/(S-1)(0.1/um), mean over Lfocus, k = " + ", ".join(f"{k[j] * 1e-6:.2f}" for j in idx))
    for name, values in rows.items():
        ratio = np.mean(values[:, idx] / values[:, ref : ref + 1], axis=0)
        print(f"  {name:28s} " + ", ".join(f"{r:.2f}" for r in ratio))


def print_other_runs(data):
    """Print the mean ROI counts and S - 1 at 0.15/um of the same day's runs with an unknown configuration."""
    print("other 04112020 runs (configuration not in the repository): Test, Lfocus mm, mean counts DN, S-1 at 0.15/um")
    for test in OTHER_TESTS:
        run = loadmat(data / f"04112020_Test{test}.mat", variable_names=["SkCorrected", "k", "Mj", "Lfocus"])
        j = nearest(run["k"].ravel(), [0.15e6])[0]
        print(f"  {test:3d} {run['Lfocus'][0, 0] * 1e3:5.1f} {run['Mj'].mean():9.3g} {run['SkCorrected'].ravel()[j] - 1:6.2f}")


def main():
    """Compare the elastic prediction with the measured S(k), step by step, and fit its shape."""
    data = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA
    k_all, measured, theory, counts = load_measured(data)
    keep = k_all <= K_SHOW[-1] + 0.01e6
    k = k_all[keep]
    measured = {f: s[keep] for f, s in measured.items()}
    theory = {f: s[keep] for f, s in theory.items()}
    foci = list(TESTS)
    taus = (np.array(foci) * 1e-3 + FOCUS_OFFSET) / c
    print("tau ps per Lfocus mm: " + ", ".join(f"{f}: {t * 1e12:.0f}" for f, t in zip(foci, taus, strict=True)))

    print("estimator check (fluctImaging9.m, classical term):")
    check_estimator()

    electrons = np.mean(list(counts.values())) * CONVERSION
    print(f"ROI {ROI_PIXELS * PIXEL * 1e3:.3f} mm; counts {electrons:.3g} e- measured, {expected_electrons():.3g} e-"
          f" from one 100 ns pulse; ratio {electrons / expected_electrons():.2f}")
    print(f"ROI weighting <Phi^2>/<Phi> {elastic.window_weight(ROI_PIXELS * PIXEL):.3f}; atoms move"
          f" u x {FRAME * 1e3:.0f} ms = {elastic.U1 * FRAME:.1f} m between images, so each image holds new atoms")

    base, steps = elastic_steps(k, taus)
    show = [foci.index(f) for f in SHOW_FOCUS]
    print_table(k, measured, theory, {n: v[show] for n, v in steps.items()}, SHOW_FOCUS)

    data_excess = np.array([measured[f] - 1 for f in foci])
    paper_excess = np.array([theory[f] - 1 for f in foci])
    spontaneous = mtf(k) * (base - 1)
    band = (k >= K_FIT[0]) & (k <= K_FIT[1])
    target = (data_excess - spontaneous)[:, band]
    elastic_shape = steps["x MTF"][:, band]
    isotropic = mtf(k) * isotropic_shape(k, taus)
    print(f"fit over k in [{K_FIT[0] * 1e-6:.2f}, {K_FIT[1] * 1e-6:.2f}]/um, all {len(foci)} curves:")
    print(f"  paper theory (N_b = 1.3, no free parameter): rms {np.sqrt(np.mean((data_excess - paper_excess)[:, band] ** 2)):.3f}")
    print(f"  elastic as predicted (a = 1): rms {np.sqrt(np.mean((target - elastic_shape) ** 2)):.3f}")
    a, rms = fit_amplitude(target, elastic_shape)
    print(f"  elastic shape, amplitude fitted: a = {a:.3f}, rms {rms:.3f}")
    b, rms = fit_amplitude(target, isotropic[:, band])
    print(f"  incoherent population at the exit, fitted: {b:.2f} photons a mode, rms {rms:.3f}")
    floor = (data_excess + mtf(k)) / steps["x MTF"]  # S_meas - 1 >= MTF (dS - 1) needs this >= 1
    middle = (k >= 0.05e6) & (k <= K_FIT[1])
    worst = np.unravel_index(np.argmin(np.where(middle, floor, np.inf)), floor.shape)
    print(f"  lower bound S - 1 >= MTF (dS - 1): (S-1 + MTF) / (MTF dS) over [0.05, 0.25]/um ranges"
          f" {floor[:, middle].min():.3f} to {floor[:, middle].max():.3f} (the model needs >= 1);"
          f" tightest at Lfocus {foci[worst[0]]} mm, k {k[worst[1]] * 1e-6:.3f}/um")

    print_shape(k, {"measured": data_excess, "paper theory": paper_excess, "elastic (x MTF)": steps["x MTF"],
                    "incoherent population x MTF": isotropic})

    _, weak = elastic_steps(k, taus[foci.index(25):foci.index(25) + 1], held=LONG, dn_in=elastic.DN_IN / 500)
    idx = nearest(k, [0.02e6, 0.05e6, 0.1e6])
    print("long weak pulse (500 x longer, 500 x weaker, tau 87 ps): elastic dS x MTF at k 0.02, 0.05, 0.10/um: "
          + ", ".join(f"{weak['x MTF'][0, j]:.3f}" for j in idx))
    print_other_runs(data)


if __name__ == "__main__":
    main()
