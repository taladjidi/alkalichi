# Approximations of each tier

The approximations made by each tier of {doc}`../explanation/tiers`, where they are made in
the code, and their size at the working point (−2.5 GHz from F = 2 → F′ = 3, 5 W,
$w$ = 2.23 mm, 150 °C, 20 cm cell) where it has been measured or estimated. "Estimate"
marks a size that was reasoned, not measured. Ratios are of
$\operatorname{Re}\chi - \operatorname{Re}\chi(0)$ in radial bins of 0.558 mm, with 1σ
errors on the last digit; they were measured once and are not recomputed when the docs are
built.

## Shared by all tiers

| Approximation | In the code | Size |
|---|---|---|
| No magnetic field, linear light: with one beam or parallel beams the quantisation axis lies along the field, so the light is $\pi$ and only the $\Delta m = 0$ sector of the density matrix is kept; crossed beams keep the half-turn sector | {func}`~alkalichi.liouvillian.quantisation_axes`, {func}`~alkalichi.liouvillian.delta_m_sector`, {func}`~alkalichi.liouvillian.half_turn_sector`, {func}`~alkalichi.liouvillian.build_superoperators`, {func}`~alkalichi.table.production_basis` | Exact at $B = 0$. In an unshielded cell the ⁸⁷Rb F = 2 Larmor period in 50 µT ($g_F = 1/2$) is 2.9 µs, shorter than the transit time $w/u$ = 7.8 µs, so the field can wash out the Zeeman alignment (not modelled) |
| Spin exchange linear: Happer's form with the vapour's mean electron spin $\langle\mathbf S\rangle = 0$ | {func}`~alkalichi.liouvillian.spin_exchange_complex`, {func}`~alkalichi.rates.spin_exchange_rate` | Exact within Happer's mean-field form for linear light at $B = 0$, one beam or two parallel or crossed beams, where $\langle\mathbf S\rangle$ stays 0 (`tests/test_two_beam.py`) |
| D1 excited levels dropped: with one D2 beam they are reached only through fine-structure-mixing collisions | {func}`~alkalichi.table.production_basis` | Not measured and not estimated: we found no checked Rb–Rb cross-section for the 5P₃/₂ → 5P₁/₂ mixing that would populate them |
| With D1 and D2 beams, collisions dephase the coherence between a D1 and a D2 excited level at $(\Gamma_{\rm self,D1} + \Gamma_{\rm self,D2})/2$, each excited level dephased independently, as on the optical coherences | `_dephasing_mask` in {mod}`alkalichi.liouvillian` | Not measured: no data on this coherence. At the swimmer reference case (D2 −8 GHz at 5 W, D1 +2 GHz at 90 mW, 150 °C) dropping it moves the D1 $\mathrm{Re}\,\chi$ by 1.1 % ($\mathrm{Im}\,\chi$ 0.09 %) and the D2 $\mathrm{Im}\,\chi$ by 1.1 % ($\mathrm{Re}\,\chi$ 0.04 %) |
| Self-broadening as a dephasing rate (impact limit) | {func}`~alkalichi.rates.self_broadening_rate` | 63 % of the weak-field absorption at −2.5 GHz, which is inside the impact regime by a factor of about 1.4 only ({doc}`../explanation/dense-vapour`) |
| No radiation trapping by default: fluorescence leaves the vapour | `Rates.trapping`, 0 by default ({doc}`../how-to/physics-terms`) | Not measured. In the model, near the entrance window at 5 W, the trapped light is absorbed on the axis at 100 transit rates or more, while the toggle moves $\chi$ by 10 % at 0.05 to 2 transit rates; how far this extends in $r$ and $z$ is not settled ({doc}`../explanation/radiation-trapping`) |
| No local field (Lorentz–Lorenz), no cooperative or collisional shift | not modelled | $\chi/3 = 7.5\times10^{-4}$ relative; shifts of a few MHz ({doc}`../explanation/dense-vapour`) |
| Scalar paraxial propagation, Strang split step with $\chi$ frozen over each slab (tier 3's z-march; tiers 1 and 2 hand $\chi$ to NLSE) | {func}`~alkalichi.propagation.propagate_slab` | Global error $O(\Delta z^2)$; see the z-march row of tier 3 |

## Tier 3

Tier 3 is `alkalichi.reference` with the test-atom kinematics of `alkalichi.transport`.

| Approximation | In the code | Size |
|---|---|---|
| Spin-exchange cross-section $\sigma_\mathrm{SE}$ = 2.05e-18 m² ([Shuker et al., arXiv:0807.3110, sec. IV.A](https://arxiv.org/abs/0807.3110)): spin exchange resets the ground state towards thermal at $R_\mathrm{SE} = N\sigma_\mathrm{SE}\langle v_\mathrm{rel}\rangle$ and changes no velocity | {data}`~alkalichi.constants.SPIN_EXCHANGE_CROSS_SECTION`, {func}`~alkalichi.rates.spin_exchange_rate` | Measured value; its error is not propagated |
| Velocity-changing cross-section $\sigma_\mathrm{vc}$: a collision at $N\sigma_\mathrm{vc}\langle v_\mathrm{rel}\rangle$ redraws the velocity and keeps the internal state (populations and alignment). It adds no optical dephasing: about $10^6$ s⁻¹ at 2.5e-17 m², already inside the measured self-broadening (Weller) | {data}`~alkalichi.constants.VELOCITY_CHANGING_CROSS_SECTION`, {func}`~alkalichi.transport.default_kinetics` | Not known: no thermal Rb–Rb measurement. Default $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$ (mean free path 3.4 mm, ballistic); [Skupin et al., PRL 98, 263902 (2007), p. 2](https://arxiv.org/pdf/physics/0612200v1#page=2) use 2.5e-17 m² (0.28 mm, near-diffusive). On tier 2 at the working point that larger value strengthens the axis by 10.8 % ($\Delta n$ −4.25e-4 → −4.70e-4); halving or doubling $\gamma_c$ changes the axis by −2 % and +3 % and the wing at $3w$ by +10 % and −24 % ([`tier2_variants.py`](https://github.com/taladjidi/alkalichi/blob/490cc882a907ace4bc650958c1104efceb3658c9/docs/research/checks/tier2_variants.py)). With two beams it sets the defect's halo ({doc}`../explanation/nonlocal`, two beams) |
| Hard-sphere collisions, isotropic in the centre of mass | {class}`~alkalichi.transport.CollisionModel`, {func}`~alkalichi.transport.collide` | Tier-2-like collisions ($v_\perp$ redrawn, $v_z$ kept) against hard spheres: 1.008(3) on axis, 1.023(5) at $w$, 1.06 at $1.5w$; a fresh thermal velocity agrees with them within 1σ; no collisions at all: 0.982–0.990 inside the waist |
| Wall resets the atom to the thermal state (no wall memory), cosine-law re-emission | {func}`~alkalichi.trajectory.reset`, {func}`~alkalichi.transport.wall_emission` | Exact for a wall that depolarises fully, as tier 2 assumes ({doc}`../explanation/nonlocal`, Wall) |
| Periodic in $z$ over the slab: no window collisions | {func}`~alkalichi.transport.fly` | Not measured; atoms within about one mean free path (3 mm) of a window are about 3 % of a 20 cm cell (estimate) |
| Field held constant on each straight segment between events (at most one transport step, $h$ = 1 µs), at the intensity of the segment's midpoint (exponential midpoint rule) | {func}`~alkalichi.trajectory.advance`, {func}`~alkalichi.reference.replay_step` | Halving $h$ moves 11 of 12 bins by less than 1σ, the second bin by 1.4 % (4.5σ, one seed) |
| Finite burn-in from a thermal start, 40 µs | {class}`~alkalichi.reference.Sampling` | 120 µs against 40 µs: 1.003(4), 0.998(4), 0.999(5), 1.011(9) in the first four bins. The slowest dark mode relaxes at 3.5e4 s⁻¹, so 40 µs is marginal in the far wing |
| Intensity interpolated bilinearly between the window's pixels (`INTERPOLATION_ORDER`) | {func}`~alkalichi.reference.replay_step` | Not measured; 100 µm pixels against $w$ = 2.23 mm |
| Zero intensity outside the window (`DARK`) | {func}`~alkalichi.reference.replay_step` | At the edge of the 128 × 100 µm window the Gaussian beam has 7e-8 of its peak intensity |
| Event record of 4 slots per atom and step (`EVENT_CAPACITY`) | {func}`~alkalichi.transport.advance` | None: a step with more events is replayed with a wider record, so no event is lost; 1.1e-5 of atom-steps have 4 or more events at 150 °C, 1 µs steps |
| Collision partners drawn from an unpumped thermal background; a collision changes the test atom's velocity only | {func}`~alkalichi.transport.collision_partners`, {func}`~alkalichi.transport.collide` | Not measured. The partner's internal state enters only through spin exchange (shared row above) |
| Monte Carlo noise | {func}`~alkalichi.reference.relax_slab` | On-axis error 2.0e-6 on $\chi$ with 2e6 sampled atom-steps, 8e-3 rad of phase per 1 mm slab |
| z-march: the field at the slab middle is predicted with the previous slab's $\chi$ (lagged midpoint, one relaxation per slab) | {func}`~alkalichi.reference.march` | On the tier-1 plane wave, phase error after 20 cm with 1 mm slabs: −1.2e-2 rad of −148 rad |

## Tier 2

| Approximation | In the code | Size |
|---|---|---|
| BGK closure: pumping acts on the $v_\perp$-averaged populations | {func}`~alkalichi.nonlocal_chi.nonlocal_medium`, {func}`~alkalichi.ballistic.kernel_multiplier` | Against tier 2.5 (same collisions, no closure): 7 % weak on axis, 15 % strong at $2w$ ({doc}`tier2-accuracy`, closure error) |
| $\gamma_c = R_\mathrm{SE}\,\sigma_\mathrm{vc}/\sigma_\mathrm{SE}$; collisions redraw $v_\perp$ and keep $v_z$, so each Doppler class is transported on its own: the limit of slow axial velocity changes. `Transport(axial_redistribution=True)` takes the fast limit, a collision redraws $v_z$ too and couples the classes (method "jax") | {func}`~alkalichi.nonlocal_chi.default_transport`, {class}`~alkalichi.nonlocal_chi.Transport` | $\sigma_\mathrm{vc}$ as in tier 3 above. Redrawing $v_z$ moves $\chi$ at the working point by 1.5e-3 of max$\lvert\chi - \chi(0)\rvert$ at the default $\sigma_\mathrm{vc}$ and 3.5e-3 at 2.5e-17 m² (axis $\Delta n$: 3.5e-4 and 2.2e-3 relative); the 1/e radius of the defect's ground-population halo by −1 % and −15 % ({doc}`../explanation/nonlocal`, two beams) |
| Two beams: the slow block holds the ground Zeeman coherences within each F of the half-turn sector as well as the populations (18 coordinates), all transported alike | {func}`~alkalichi.pumping.ground_block_indices`, {func}`~alkalichi.nonlocal_chi.chi_maps` | Exact at $B = 0$: each beam alone gives the one-beam map within 1.5e-14 (`tests/test_two_beam_table.py`) |
| Two beams: each beam drives its own line only | {func}`~alkalichi.pumping.two_beam_pumping` | Estimate: the light shift a beam would add through the other line is $\Delta_\mathrm{own}/2\Delta_\mathrm{other}$ = 5.6e-4 of its own (Grimm et al. two-line formula, 8 GHz and 2 GHz against the 7.1 THz fine-structure splitting) |
| Two beams: $S$, readouts and trace bilinear in $(\log I_f, \log I_d)$ on {data}`~alkalichi.pumping.TWO_BEAM_POINTS_PER_DECADE` nodes per decade | {func}`~alkalichi.pumping.build_two_beam_table`, {func}`~alkalichi.pumping.interpolate_grid` | At 8 per decade, 1.7e-3 (D2) and 2.6e-3 (D1) of max$\lvert\chi - \chi(0)\rvert$ at the worst cell centre, falling as $h^2$ (7.5e-4 and 1.1e-3 at 12 per decade); tier-1 $\chi$ at 150 °C, −8 GHz and +2 GHz |
| Fast variables (optical coherences, excited populations) slaved to the ground populations (Schur complement) | {func}`~alkalichi.pumping.build_pumping_table` | Tier 2.5, which keeps the reduced state, agrees with tier 3 with the same collisions within 1.6σ out to $2w$ ({doc}`tier2-accuracy`, closure error). With the two-beam defect the slaved state lags an atom that crosses the beam: over one crossing of a 90 mW, 80 µm defect (+2 GHz, peak $\Omega/2\pi$ = 3.15 GHz) on its axis, the slaved model pumps 13 % more population into F = 1 than the full Liouvillian at $v_\perp = u$ (F = 1 population 0.612 against 0.585, thermal 0.375) and 6 % more at $u/4$; at $u/16$ the slow coordinates agree within 1.5e-3 ([`two_beam_slaving.py`](https://github.com/taladjidi/alkalichi/blob/2750216e9c85e358a50986e765c69abe7dcdcbb2/docs/research/checks/two_beam_slaving.py)) |
| Pumping tabulated in $I$, Doppler mesh, grid, GMRES tolerance | {func}`~alkalichi.pumping.build_pumping_table`, {func}`~alkalichi.nonlocal_chi.chi_map` | Twice the classes, 128 nodes per decade, tolerance 1e-8, all 8 populations: below 1e-4; 50 µm pixels: 0.24 % ({doc}`tier2-accuracy`) |
| Field frozen over a slab | {func}`~alkalichi.nonlocal_chi.chi_map` | Set by the propagation step ({doc}`../explanation/tiers`) |

## Tier 1

| Approximation | In the code | Size |
|---|---|---|
| Local response: transport replaced by the transit rate $\Gamma_t$ of the waist | {func}`~alkalichi.rates.transit_rate` | Tier 2 is 4.5–6 % stronger on axis at −2 GHz, 0.5–5 W ({doc}`../explanation/nonlocal`) |
| Doppler mesh | {func}`~alkalichi.table.build_chi_table` | 201 classes against the default mesh: 7e-4 to 8e-3 on $\Delta n$ for $w_0$ = 0.1–4 mm ({doc}`../explanation/nonlocal`) |
