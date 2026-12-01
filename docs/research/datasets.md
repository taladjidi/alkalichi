# Public hot-Rb datasets for validating χ (2026-12-01)

Survey of Zenodo, the Durham archive (prefix 10.15128), figshare and Dryad. Publisher supplements were not covered, except MDPI.

No public file matches the target regime directly. Two kinds of data are missing:
- zero-field weak-probe spectra at 100–170 °C;
- low-intensity n2 measured against detuning, temperature or waist.

Validation therefore relies first on analytic limits: far detuning and low intensity (owner decision, 2026-12-01). The data below are secondary regression checks.

| Dataset | Measured, conditions | Use |
|---|---|---|
| [Briscoe, 10.15128/r1j67313811](https://doi.org/10.15128/r1j67313811) ([arXiv:2212.08562](https://arxiv.org/abs/2212.08562)) | D2 weak-probe transmission over ±22 GHz; 131, 140 and 149 °C; 2 mm cell; B ≈ 0.55–0.67 T, Voigt geometry; CSV with ElecSus fits | Best density match. Needs B ≠ 0 and the full m basis. |
| [10.15128/r2x920fw90c](https://doi.org/10.15128/r2x920fw90c) ([JPB 2024](https://doi.org/10.1088/1361-6455/ad5e24)) | D2 transmission plus rotation, giving Re χ by Kramers–Kronig; 87 °C; 2 mm cell; enriched ⁸⁷Rb; 0.6 T | The only public dispersion data found. |
| [scope2elecsus, 10.15128/r2m326m176m](https://doi.org/10.15128/r2m326m176m) | B = 0 weak-probe D2 spectra, natural Rb, 20, 40 and 73 °C | Clean B = 0 check of absolute absorption at low density. |
| [ElecSusTestData, 10.15128/r13484zg893](https://doi.org/10.15128/r13484zg893) | Faraday and Voigt validation spectra | Regression check (magnetic). |
| [Häupl 2025, 10.5281/zenodo.13910109](https://doi.org/10.5281/zenodo.13910109) ([NJP 27 033003](https://doi.org/10.1088/1367-2630/adb77c)) | D2 transmission vs power, 0.3 µW–5.6 mW; beam diameters 0.5, 1 and 2 mm; 99.3 % ⁸⁷Rb; 5.8e11–1.7e12 cm⁻³; 0.6 T | The only intensity-resolved transit/saturation dataset. Density is about 100× below the regime. |
| [CoOMBE examples @80a56e7](https://github.com/durham-qlm/CoOMBE/tree/80a56e7abb4058bf08a8187b8e0f7bcaaea19cdc/examples) | Synthetic: χ for D1, full OBE vs rate equations for pumping | Model-to-model check. |

Group fluid-of-light raw images are on Zenodo, for example [14648180](https://doi.org/10.5281/zenodo.14648180) (165 °C, −2 GHz, 20–908 mW). They contain no n2 table. The thesis archive [12698001](https://doi.org/10.5281/zenodo.12698001) holds LaTeX sources and figures only, no data files. The [Kardum MDPI supplement](https://www.mdpi.com/article/10.3390/photonics13070672/s1) has not been opened.

Figure only (no data): Siddons 2008, Weller 2011 (self-broadening up to 170 °C), Keaveney 2012, Aladjidi arXiv:2202.05764, and Kardum 2026 (its n2 values come from the model). The Zentile line-broadening dataset [10.15128/kk91fk598](https://doi.org/10.15128/kk91fk598) has a dead link.
