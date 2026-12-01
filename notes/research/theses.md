# Group PhD theses: experimental grounding (2026-12-01)

Three LKB hot-vapour theses from 2021 on, all with public full text on HAL:

- **[B]** M. Baker-Rasooli, *Vortex and soliton dynamics in quantum fluids of light*, Sorbonne 2025, [tel-05554507](https://theses.hal.science/tel-05554507/document).
- **[P]** C. Piekarski, *Two-component fluid of light in a hot atomic vapor*, Sorbonne 2025, [tel-05497041](https://theses.hal.science/tel-05497041/document).
- **[A]** M. Abuzarli, *Out of equilibrium dynamics in a paraxial fluid of light*, Sorbonne 2022, [tel-03967174](https://theses.hal.science/tel-03967174/document).

Page numbers are the printed ones. To get the PDF page, add 17 for [B], 13 for [P] and 7 for [A]. Lepleux, Duboeuf and Gabteni are still in progress, with no text available yet.

Not yet read: [P] chapters 5–6 and [A] chapters 4–5.

## Validation targets
The data we can use are measured density and phase maps, such as the swimmer-defect data (owner, 2026-12-01). The table below gives literature values to check orders of magnitude.

| Quantity | Value | Conditions | Source |
|---|---|---|---|
| n2, I_s (saturable fit) | −1.6e-8 m²/W, 3.3 W/cm², Δn_max 1.5e-4 | D2 −2 GHz, 0–127 W/cm², ~20 cm natural Rb (w0, T not stated) | [B] p. 35, Fig. 2.7 |
| Waist exponents | n2 ∝ w0^1.03±0.08, I_s ∝ w0^−1.10±0.15 | w0 0.05–4 mm | [B] p. 22, Fig. 1.8 |
| n2(w0), I_s(w0) | two decades each; 3-level n2 ~2× low, I_s matches | 10 mm ⁸⁷Rb, 150 ± 5 °C, −2.2 GHz from F=2→F′=1, T ≈ 60 % | [A] pp. 59–60, Fig. 3.7 |
| Peak φ_NL | ~145 / 100 / 40 rad (read off plot, ±10 %) | D2 −2 / −3.5 / −6 GHz, 3.2 W, w0 = 2.6 mm, 160 °C, cell not stated (5 cm ⁸⁷Rb likely) | [P] pp. 74–75, Fig. 3.18 |
| ⟨φ±⟩ | ~72 rad | D2 −3 GHz, 2 W, w0 = 2.6 mm, 165 °C, 5 cm ⁸⁷Rb | [P] p. 78, Fig. 3.22 |
| Response time | 0.8 → 0.55 µs | −6 → −5 GHz, 10 cm ⁸⁷Rb, 140 °C, w0 = 660 µm, 400 mW | [A] pp. 61–62, Fig. 3.8 |
| D1 I_sat | 17 ± 3 W/cm² | D1 −2.2 GHz, 165 °C, 5 cm ⁸⁷Rb | [P] p. 93 |

## What matters for alkalichi
- **Density formula.** The three theses use the older Nesmeyanov form: N(150 °C) = 8.4e13 cm⁻³ ([A] p. 43). Steck 2.3.4 eq. 1 gives 1.009e20 m⁻³ ([Steck Rb87 2.3.4](https://steck.us/alkalidata/rubidium87numbers.pdf), §2.1, ±5 % over 298–550 K). The gap is 16 % in N and 8.7 vs 10.4 MHz in Γ_self. Each comparison with group data must state which formula it uses. The transmission-fitted T absorbs most of the gap, so the formula and the fit must match the experiment's.
- **Detuning references differ.** The theses use ⁸⁵Rb F=3 ([B] Fig. 1.6), ⁸⁷Rb F=2→F′=1 ([A] p. 36), ⁸⁷Rb F=2→F′=2 ([P] pp. 95, 107), and "87Rb D2 line" ([B] chapters 4–6). Offsets between them reach about 1.4 GHz. This backs the explicit reference argument; every target carries its own reference.
- **Regime.** The data are deeply saturated, with peak φ ∝ ~1/Δ ([P] Fig. 3.18). Kerr-limit 1/Δ³ checks will not match them.
- **Measured accuracy.** Interferometric Δn is good to about 10 %, limited by the choice of edge or threshold ([P] p. 75). The ~1 rad convection figure in [A] p. 58 is outdated (owner, 2026-12-01). It came from an older interferometer with about 10× less spatial and 10× worse temporal resolution. Current setups integrate fast enough to freeze convection or average it out.
- **Known model failures**, which are the targets for the ablations:
  - The 3-level transit model gives n2 about 2× too low. [A] attributes this to cross-talk between transitions (p. 50), and hyperfine OBE should cover it.
  - The transit size correction was not implemented ([A] p. 45).
  - The polarisation self-rotation (PSR) maximum sits at 115–140 °C, and the signal is strongly reduced above 150 °C. [P] attributes this to collisions (pp. 71–74).
  - A defect looks impenetrable in the data while the model predicts |δn/Δn| ≪ 1 ([B] p. 103). Unexplained.
  - Energy pooling (blue fluorescence above 130 °C) and collisional Zeeman transfer near 1e14 cm⁻³ are flagged but not modelled ([A] pp. 45–46, [P] p. 47).
- **Fitting without defocusing** gives "very poor results" ([P] pp. 49–50). This matches the owner's rule that diffraction is mandatory.
- **Scales.** Ballistic nonlocal length ~7.6–7.8 µm ([B] eqs. 1.55–1.56, [P] p. 43). Doppler is negligible for |Δ| > 2σ_D ≈ 0.7 GHz ([A] p. 29).
- **Open data checks:**
  - [B] Fig. 2.2 fits T ≈ 104 °C and ⁸⁷Rb/⁸⁵Rb ≈ 0.06, which is not natural abundance.
  - Most quantitative D2 data come from 5 cm or 10 mm ⁸⁷Rb cells, not the 20 cm cell.
