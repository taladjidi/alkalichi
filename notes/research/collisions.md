# Collision, spin-exchange, trapping and wall inputs (2026-12-01)

Researcher check for ⁸⁷Rb, 150 °C, N = 8.5e19 m⁻³ (Nesmeyanov; Steck 2.3.4 gives 1.009e20,
which scales every rate below by 1.19, e.g. R_SE = 9.4e4 s⁻¹ for σ = 2.05e-14 cm²), v_rel = √(16kT/πm) = 454 m/s.
Tags: Verified (read in source), Inferred, Unknown.

| Item | Value / formula | Source | Tag |
|---|---|---|---|
| SE master equation | dρ/dt = R_SE[φ(1 + 4⟨S⟩·S) − ρ], φ = ρ/4 + S·ρ·S | [arXiv:2407.16419](https://arxiv.org/abs/2407.16419) eqs. (1), (5), citing Appelt et al. PRA 58, 1412 (1998); [arXiv:2204.08748](https://arxiv.org/abs/2204.08748) eq. (1) | Verified (form); eq. number in Happer 1972 / Appelt 1998 Unknown (paywall). Not in Walker & Happer 1997 |
| SE, hyperfine basis, low polarisation | F=1/F=2 population imbalance relaxes at 1.00 × R_SE (φ = 1/8 when ⟨S⟩ = 0, uniform within F); 0.72 R_SE at P ≈ 30 %. Hyperfine *coherence* relaxes at (6I+1)/(8I+4) = 5/8 R_SE | [Gharavipour et al. NJP 19, 063027 (2017)](https://libra.unine.ch/bitstreams/3c284b85-f081-4534-8c76-425b79f5e2cb/download) eqs. (3)–(4); numerical check of the master equation | Inferred, consistent with Verified eq. (3) |
| σ_SE | (2.05 ± 0.2)e-14 cm² (⁸⁷Rb); 1.6–1.9e-14 elsewhere → R_SE = 6.2–7.9e4 s⁻¹ | [Shuker et al. arXiv:0807.3110](https://arxiv.org/abs/0807.3110) §III.A; [Walker & Happer 1997](https://pages.physics.wisc.edu/~tgwalker/038.rmp.pdf) p. 632 | Verified |
| Velocity-changing σ | No thermal Rb–Rb measurement. Self-broadening collisions are not velocity-changing (deflection ~3e-4 rad at the Weisskopf radius 34 nm, Δv ~ 0.1 m/s). Total σ_tot ≈ 2.4e-13 cm², an upper bound dominated by small-angle diffraction | [Weller 2011](https://arxiv.org/abs/1107.3092) Table I; [Stewart et al. arXiv:2208.12805](https://arxiv.org/abs/2208.12805) eq. (1) | Unknown; estimates Inferred |
| Fine-structure mixing 5P3/2 → 5P1/2 | σ = (3.0 ± 0.9)e-15 cm² → 1.2e4 s⁻¹ | [CJQE 22(6), 863 (2005)](https://researching.cn/articles/OJ948059a64e3ae50d), abstract only | Provisional |
| Radiation trapping | Holstein escape factor, infinite cylinder: Doppler g = 1.60/{k₀R[π ln(k₀R)]^½}; impact g = 1.115(π k_p R)^−½. Here g ≈ 1.7–2.1e-3 (Lorentz wings dominate): a photon scatters ~500 times before escaping. Incoherent-repump model: Matsko eqs. (1)–(4), fitted only for N ≲ 1e12 cm⁻³ | [Huennekens & Gallagher PRA 28, 238 (1983)](https://www.lehigh.edu/~jph7/website/Publications/RadiationDiffusion.pdf) eqs. (6)–(9); [Matsko quant-ph/0101147](https://arxiv.org/abs/quant-ph/0101147) | Verified formulas; our g Inferred, order of magnitude |
| Uncoated glass wall | Full depolarisation (Walker & Happer p. 633) vs ε ≈ 0.5 for Na Zeeman orientation on Pyrex; no Rb hyperfine value on glass. Sweep survival 0–0.5 | [Walker & Happer 1997](https://pages.physics.wisc.edu/~tgwalker/038.rmp.pdf); [Grafström & Suter 1996](https://qnap.e3.physik.tu-dortmund.de/suter/eprints/OEMR_surface.pdf); [Horsley arXiv:1306.1387](https://arxiv.org/abs/1306.1387) | Verified, sources disagree |

Consequences for the model: tier 1 uses γ_g = Γt + R_SE on hyperfine populations and
5/8 R_SE on ground hyperfine coherences; radiation trapping is not negligible a priori
(escape factor ~1e-3 at this density), so it stays a swept term; wall survival is swept
0–0.5.
