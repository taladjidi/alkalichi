# Physics survey: transit, optical pumping, defect potentials (2026-12-01)

Research-agent report, kept close to verbatim. Tags: Verified (read in the source),
Inferred (derived, not in a source), Unverified (from memory).

## Answer
- **Transit rate:** Sagle et al. Γt = √(8kBT/πm)/D_FWHM [1, eqs. 8, 20–23] →
  **Γt ≈ 0.958 u/w** (u = √(2kBT/m), w = 1/e² intensity radius). Our code paths
  disagree: the 2022 paper/thesis use 1.128 u/w, `bloch_time.py:560` uses 0.564 u/w,
  Bordé/Pappas give u/w.
- **Model level:** per-velocity-class rate equations with optical pumping between
  the two ground hyperfine levels (hyperfine excited lines, no Zeeman), transit
  relaxation Γt plus influx (open Λ). It predicts Isat ∝ Γt ∝ 1/w and n2 ∝ w,
  which is measured [3, 7].
- **Defect beam:** prior work uses either a fixed local map V ∝ I_defect [10] or a
  Lorentzian-like transit "convolution" [8]. The ballistic Green function of
  Skupin et al. [11] gives a consistent nonlocal kernel; not yet applied to
  ground-state pumping in fluids of light.

## 1. Transit-time relaxation
| Source | Formula | × u/w |
|---|---|---|
| Sagle, Namiotka, Huennekens 1996 [1] eqs. (8), (22), (23), §4.2: v̄ = √(πkT/2m), d̄ = πD/4, D = FWHM; fitted (1.13 ± 0.20) v_rms/D | Γt = v̄/d̄ | **0.958** (±18 %) |
| de Tomasi (in [1] eq. 26), outflux through circle | 1.13 v_rms/D | 0.958 |
| Pappas/Bordé/Thomas & Quivers (in [1] §4.2; [2]) | 1.18 v_rms/D_FWHM | 1.00 |
| Häupl 2025 [4] eq. 8; Kardum 2026 [5] §II, SI | Sagle, D = FWHM | 0.958 |
| Fontaine thesis [6] eqs. 1.38–1.40; Aladjidi 2022 [3] eq. A3; review [7] §III; thesis chap3/atoms.tex:556 | 2u/(√π w0) | 1.128 |
| `bloch_time.py:560` | u/(√π w) | 0.564 |

Rb87, w = 1 mm, 150 °C: Γt/2π = 43.4 kHz (Sagle), 51.1 (paper), 25.6 (bloch_time.py), 45.3 (Bordé).

- Origin of 2/√π (Verified): Fontaine eq. 1.38 integrates over a circle of
  *diameter* w0 while calling w0 the 1/e² width (radius). `bloch_time.py` uses
  diameter 2w. FWHM = 1.177 w sits between; [1] reports its fit with D = FWHM
  matches data, and FW1/e²M degrades the fit by 17 %.
- Caveat (Verified, [1] Fig. 6): transit decay is strongly non-exponential. The
  2022 Monte Carlo [3] averaged trajectories instead of using Γt; the rate model
  overestimated Δn and gave waist exponent 0.67 ± 0.03 vs MC 0.77 and experiment
  0.84 ± 0.09 ([3] §III.c, Fig. 5c).

## 2. Pumping and saturation models
- **Two-level, closed manifolds** (NLSE draft spec_A §2.2): exact vs Voigt at weak
  field, but no Γt, so no Isat(w); spec_A reports fitted Isat ~100× below it.
- **Open Λ with transit** ([6] §1.3; [7] eqs. 74–76; thesis atoms.tex:363 for
  4-level D1+D2): loss Γt from all levels and coherences, influx G_i Γt,
  G_i = g_i/(g1+g2). Closed form [6] eqs. 1.49–1.53:
  χ ∝ G2 (i − Δ/γ)/(1 + Δ²/γ² + E²/Es²), Es² = [2b(1+a)/(1+b)]·(ħγ/μ)²,
  a = Γ/2γ, b = Γt/γ, γ = Γ/2 + Γt.
  Checked numerically by Lindblad steady state (Γt = 1e-3 Γ, Δ = 0, −5Γ):
  χ(Is)/χ(0) = 0.50000, Es²/Es,2lvl² = 0.003996 ≈ 4Γt/Γ
  ([checks/open_lambda_steady_state.py](checks/open_lambda_steady_state.py)).
  Inferred general limit: Is,pump ≈ Isat,2lvl · 2Γt/(b_dark Γ) · (1 + 4Δ²/Γ²),
  b_dark = branching to the uncoupled level → Is ∝ 1/w, n2 ∝ w.
  Measured n2 ∝ w^1.03±0.08, Isat ∝ w^−1.10±0.15 (Rb87 D2, −2.2 GHz, 150 °C,
  10 mm cell) [3] Fig. 6; thesis atoms.tex:763–791. For w = 1 mm,
  Γ/(4Γt) ≈ 30 plausibly explains the ~100× gap (Inferred).
- **Hyperfine 6-level OBE, no Zeeman** (Kardum [5] eqs. 2–3): Γt on all
  coherences, influx G_i Γt, spin exchange as Γ12/Γ21 (~2 kHz at 120 °C).
  "Very good quantitative agreement" with phase vs detuning and power (D2,
  119 °C, 1.7 mm 1/e²). Code: https://github.com/damiraumiler/Rb_D2_nonlinear_refractive_index
- **Full hyperfine + Zeeman Lindblad** (Häupl [4] eqs. 1–10, HIP-ElecSus):
  validated over >5 decades of intensity and 3 beam diameters (D2, 0.6 T).
  Renormalises transit on coherences by 1/(2g_n) (eq. 9), unlike [5]–[7].
- **Weak-probe caution** (Sherlock & Hughes [12], abstract only): for multilevel
  atoms the weak-probe limit is set by pumping during transit, not two-level Isat.

Which level matches measurement: open Λ / hyperfine rate models reproduce waist
scaling [3, 7]; only trajectory MC matched Δn magnitude within ~10 % [3]; the
6-level model matches phase vs detuning at one waist [5]; no study shows Zeeman
structure is needed for linear polarisation at zero field.

## 3. Collisions, buffer gas, walls
- Self-broadening (Verified, Weller 2011 [13] eq. 1, Table I): Γself = βN,
  D1 β/2π = 0.69(4)e-7 Hz cm³ measured (0.73e-7 theory); impact limit valid below
  the Weisskopf detuning ~2π×4 GHz.
- Spin exchange relaxes hyperfine populations: ~2 kHz at 120 °C in [5].
  Own estimate (Inferred, σ_SE ≈ 1.9e-14 cm² Unverified): R_SE ≈ 1.7e4 s⁻¹ at
  120 °C, 8.7e4 s⁻¹ at 150 °C (N = 1.0e20 m⁻³, Steck eq. 1); comparable to Γt
  for w ≳ 1 mm at 150 °C → include ground relaxation γ_g = R_SE + γ_wall.
- Wall memory β (fraction re-entering pumped; Verified [5] SI eq. 1, [6] eqs.
  1.36–1.37): both use β = 0. It controls nonlocality (§4).
- Buffer gas: diffusive transit, returning atoms give non-Lorentzian lines [14];
  velocity-changing collisions spread pumping over the Doppler profile [15].
  Γdiff ≈ D(2.405/r)², broadening ~10–20 MHz/Torr (Unverified). Cells are pure
  Rb: later option.

## 4. Optically written potentials and nonlocality
- Pumping-written waveguides in Rb: Truscott [16], Andersen [17].
- Fluid-of-light defects: D1 defect beam pumps the ground levels, D2 fluid sees
  δn. Review [7] §III; thesis chap4/superfluidity.tex:86–135 (w_d ≈ 200 µm,
  Δd ≈ −500 MHz on D1).
- Coupled local model: Baker-Rasooli PRL 2026 [10] eqs. 1–2,
  V = g_XPM|E_i|², i∂zE_i = g_XPM|E|²E_i; no nonlocality. Fixed-map alternative:
  fitted Lorentzian δn(r) [8].
- Defect broadening (thesis chap4:622–683): measured δn is Lorentzian, explained
  by Gaussian ⊗ v·t transport with e^{−γt}, γ = Γt. Flag (Inferred): outside the
  beam, pumped atoms do not relax by transit; γ should be γ_g (spin exchange +
  walls + repumping by the fluid). With γ_g ~ 1e4–1e5 s⁻¹ the transport length
  ṽ/γ_g ~ 3–30 mm sets the wings.
- Ballistic kernel (Skupin, Saffman, Królikowski [11] eqs. 7, 10–12):
  G(r) = (1/(π ṽ r)) ∫₀^∞ dξ exp(−γ r/(ṽ ξ) − ξ²), ∫G d²r = 1/γ (checked
  numerically: 1.0000000002/γ), Fourier form (√π/(γkℓ)) e^{1/(kℓ)²} erfc(1/(kℓ)),
  ℓ = ṽ/γ. 1/r core near the origin → heavy wings. Used in [11] for the excited
  state (ℓ ≈ 7.5 µm); applying it to ground-state pumping with γ = γ_g is our
  adaptation (Inferred).
- Azam et al. [9] needed σ ≈ 70 µm at 160 °C (vs ~7.5 µm excited-state transport)
  and point to optical pumping with long memory.

## Recommendation
1. Per isotope, per velocity class: hyperfine-resolved rate equations (both
   ground F, all F′, Steck line strengths), excited-state branching to both
   ground F, loss Γt from all levels, influx G_F(Γt + γ_g), Γt = 0.958 u/w
   (Sagle, D = FWHM) as default but user-settable, γ⊥ = (Γ + Γself)/2 + Γt.
2. Two fields in one model: a second pump rate R_d(I_d, Δ_d, line) in the same
   equations gives χ_f(I_f, I_d) and χ_d(I_f, I_d). Transit set by the larger
   beam (Inferred; thesis EIT model uses max of beam rates, atoms.tex:921).
3. Nonlocal option: local χ on pumped populations ⊗ G(γ_g) [11]. A fixed map is
   the special case with fluid back-action off.

Closed-form checks:
- Γt, γ_g → 0, no pumping → closed-manifold χ → Voigt at I → 0 (spec_A C4).
- One line, closed, ku = 0: χ ∝ (i − δ)/(1 + δ² + I/Is) (spec_A C3).
- Open Λ, ku = 0: Fontaine eq. 1.53; Is/Isat,2lvl → 2Γt/(b_dark Γ)(1 + 4Δ²/Γ²);
  n2·Is independent of w.
- Kernel: ∫G = 1/γ; local limit ℓ → 0.

## Open questions
- High confidence: Sagle and comparison, open-Λ closed form, measured exponents.
- Medium: whether a rate model reaches the Δn magnitude; [3]'s "analytical"
  model was the far-detuned approximation (A4); no study compares a full
  hyperfine rate model to MC.
- Unverified: σ_SE, buffer-gas numbers, Thomas & Quivers full text, Sherlock &
  Hughes full text.

## Sources
1. Sagle, Namiotka, Huennekens, J. Phys. B 29, 2629 (1996) — https://doi.org/10.1088/0953-4075/29/12/023 ; https://www.lehigh.edu/~jph7/website/Publications/SagleSaturation.pdf
2. Thomas & Quivers, PRA 22, 2115 (1980) — https://doi.org/10.1103/PhysRevA.22.2115
3. Aladjidi et al., arXiv:2202.05764 v2 — https://arxiv.org/abs/2202.05764
4. Häupl et al., New J. Phys. 27, 033003 (2025) — https://doi.org/10.1088/1367-2630/adb77c ; https://arxiv.org/abs/2410.19916
5. Kardum, Premec, Šantić, Aumiler, arXiv:2606.24676 — https://arxiv.org/abs/2606.24676
6. Fontaine, PhD thesis — https://arxiv.org/abs/2011.12126
7. Glorieux et al., "Paraxial fluids of light", Adv. At. Mol. Opt. Phys. 74 (2025) — https://doi.org/10.1016/bs.aamop.2025.04.002 ; https://arxiv.org/abs/2504.06262
8. Local: Th-se-Tangui chap3/atoms.tex:363–791, 905–935; chap4/superfluidity.tex:86–135, 622–683; Transit `bloch_time.py:560`, `bloch_time_guillaume.py:44`
9. Azam et al., PRA 104, 013515 (2021) — https://doi.org/10.1103/PhysRevA.104.013515 ; https://arxiv.org/abs/2103.06637
10. Baker-Rasooli et al., PRL 136, 223401 — https://doi.org/10.1103/ndj1-1j89 ; https://arxiv.org/abs/2512.09028
11. Skupin, Saffman, Królikowski, PRL 98, 263902 (2007) — https://doi.org/10.1103/PhysRevLett.98.263902 ; https://arxiv.org/abs/physics/0612200
12. Sherlock & Hughes, Am. J. Phys. 77, 111 (2009) — https://doi.org/10.1119/1.3013197
13. Weller et al., J. Phys. B 44, 195006 (2011) — https://doi.org/10.1088/0953-4075/44/19/195006 ; https://arxiv.org/abs/1107.3092
14. Xiao et al. — https://arxiv.org/abs/quant-ph/0507188
15. Ghosh et al., PRA 80, 023817 (2009) — https://doi.org/10.1103/PhysRevA.80.023817
16. Truscott et al., PRL 82, 1438 (1999) — https://doi.org/10.1103/PhysRevLett.82.1438
17. Andersen et al., PRA 63, 023820 (2001) — https://doi.org/10.1103/PhysRevA.63.023820
18. Happer, Rev. Mod. Phys. 44, 169 (1972) — https://doi.org/10.1103/RevModPhys.44.169
19. Stace & Luiten, PRA 81, 033848 (2010) — https://doi.org/10.1103/PhysRevA.81.033848
