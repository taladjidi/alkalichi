"""Optical-coherence width per partner: ground partner (sector |e_A g_B>) vs excited partner (|g_A e_B>).

hfcore's straight-line impact S matrix (Rb87 5S + 5P3/2, C3 exchange, hyperfine of both atoms) at the mean
relative speed of 423.15 K. A ground partner damps rho_eg of atom A by N_g Re<1 - S11> (A's upper level
perturbed); an excited partner by N_e Re<1 - S22*> (A's lower level perturbed; 5P + 5P has no resonant
coupling in this model). Exchange symmetry makes the two equal, so Gamma_self scales with N_g + N_e.
Run from this directory: python coh_symmetry.py (about 1.5 s on the Mac CPU).
"""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import hfcore as hc  # noqa: E402
import obs  # noqa: E402

TEMPERATURE = 423.15  # K, kernel T_REF
ALPHAS = np.array([0.05, 0.3, 1.0, 3.0])  # alpha = C/(rho^2 v), weak to strong collisions
SYMMETRY_TOL = 1e-12  # absolute, round-off of a unitary 256 x 256 S

system = hc.build()
classes = obs.classes(system)
speed = np.sqrt(8 * hc.KB * TEMPERATURE / (np.pi * hc.MASS / 2))
taus = np.sqrt(hc.C_CODE / (ALPHAS * speed)) / speed
S, _ = hc.full_S(system, ALPHAS, taus)
s1, s2 = classes["s1"], classes["s2"]
ground = 1 - np.einsum("nii->n", S[:, s1[:, None], s1[None, :]]) / 128
excited = 1 - np.einsum("nii->n", S[:, s2[:, None], s2[None, :]]) / 128
for alpha, g, e in zip(ALPHAS, ground, excited, strict=True):
    print(f"alpha {alpha:5.2f}  ground 1-<S11> {g:.6f}  excited 1-<S22> {e:.6f}  |diff| {abs(g - e):.1e}")
assert np.abs(ground - excited).max() < SYMMETRY_TOL
print("exchange symmetry holds")
