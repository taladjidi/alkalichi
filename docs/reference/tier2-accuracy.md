# Tier-2 accuracy and cost

Measured errors and run times of tier 2 ({doc}`../explanation/nonlocal`,
{doc}`../how-to/nonlocal-slab`). Errors on $\delta\chi$ are fractions of
$\max|\delta\chi|$. These values were measured once; they are not recomputed when the
docs are built.

## Limits tested

The test suite checks tier 2 against these limits.

| Limit | Test | Agreement |
|---|---|---|
| No transport ($u = 0$), $\Gamma_\mathrm{loc} = \Gamma_t$ | tier-1 `susceptibility` pixel by pixel | 1e-10 |
| Uniform beam with transport, no wall | tier-1 `susceptibility` | 1e-10 |
| Dark cell | tier-1 `linear_susceptibility` | 1e-12 |
| Schur reduction, uniform | tier-1 $\chi(I)$, $\chi(0)$ | 1e-12 |
| Weak Gaussian beam, hyperfine basis, $\gamma_c = R_\mathrm{SE}$ | $\delta = m\,G\circledast[I S_1 p_\mathrm{th}]$, real-space quadrature of Skupin eq. 10 | 1e-5 |
| $\int G\,\mathrm{d}^2r$, Hankel transform of $G$ | $1/\gamma_c$, erfcx form | 1e-6, 1e-8 |
| Radial convolution of a Gaussian beam by a Gaussian $\tilde G(q)$, 2048 nodes | closed-form Gaussian | 1e-12 (measured 8.9e-14) |
| Radial convolution, hierarchical form against the dense QDHT, 2048 nodes | $\max\lvert\Delta(G\circledast f)\rvert / \max\lvert G\circledast f\rvert$ | 1e-10 (measured 3.4e-12) |
| Ground population, $\Gamma_\mathrm{loc} = 0$ | $\sum_g \delta = 0$ over every sublevel (`np.einsum("sg,vg...->vs...", table.orbit, deviation)`); $\delta = 0$ outside the cell | 1e-11 |
| Table reduced to 5 populations ($m \to -m$) against all 8, 5 W, GMRES tolerance 1e-10: plane 32² window (native and JAX), radial 256 nodes | $\chi$; every sublevel's $\delta$ | 1e-9 (measured 5.1e-11); 1e-8 of $\max\lvert\delta\rvert$ (measured 2.5e-9) |
| Off-centre window, $x \in [-2, 9.8]$ mm | the same $\chi$ as a centred window on the same lattice | 1e-9 (measured 4e-16) |
| Plane 64² window vs radial grid, 2.23 mm beam, 0.5 and 5 W, default table | $\max\lvert\Delta\,\delta\chi\rvert / \max\lvert\delta\chi\rvert$ | 3e-4 (measured 1.6e-4, 2.2e-4) |

## Time per slab

Measured on an Apple M3 Max, JAX 0.12.1 on CPU in float64, at 150 °C and −2 GHz with 23
Doppler classes of 8 ground populations (before the table kept 5 of them).

| Window | Box | First slab (incl. compile) | Next slab (1 % less power, warm start) |
|---|---|---|---|
| 64² | 150² | 2.4 s | 0.53 s |
| 128² | 300² | 8.3 s | 2.4 s |

## GMRES iterations

Matrix-vector products for GMRES to reach a relative residual of $10^{-6}$, in the same
setting.

| Preconditioner | Products |
|---|---|
| none | 58–105 |
| $(1 - \tau S)^{-1}$ (default) | 26–41; 33 at $w_0$ = 0.1 mm |
| $(1 - S/\gamma_c)^{-1}$ | 120 at $w_0$ = 0.1 mm |

## Solver tolerance

Error on $\delta\chi$ of one cold solve at 5 W with $w$ = 2.23 mm, against the solve at
tolerance 1e-10 (2026-12-03, default pumping table). "Radial" is 512 nodes to 25 mm (JAX
solve), "plane" a 128² window of 100 µm pixels (native solve).

| GMRES tolerance | −2 GHz, radial | −2 GHz, plane | −2.5 GHz, radial | −2.5 GHz, plane |
|---|---|---|---|---|
| 1e-4 | 3.7e-5 | 5.4e-5 | 1.7e-5 | 3.7e-5 |
| 1e-5 (default) | 3.9e-6 | 3.7e-6 | 2.7e-6 | 2.9e-6 |
| 1e-6 | 1.2e-6 | 1.1e-6 | 8.2e-7 | 6.2e-7 |
| 1e-8 | 6.2e-9 | 5.3e-9 | 3.4e-9 | 9.5e-9 |

The default was 1e-6 until 2026-12-03; the time it costs is in
{doc}`../how-to/performance`.

## Box size

Time of an rfft2 + irfft2 of 184 fields.

| Box | Time |
|---|---|
| 298² (298 = 2 × 149) | 54 ms |
| 300² (5-smooth) | 12 ms |

## Radial grid radius

Error on $\delta\chi$ inside the cell at 5 W with 15 µm node spacing, against a 60 mm
grid (rows below $3\ell$ against 40 mm, whose own error is ≤ 3.4e-5);
{func}`~alkalichi.nonlocal_chi.nonlocal_medium` requires $R_\mathrm{max} \ge R + 4\ell$
(24.8 mm at 150 °C).

| $R_\mathrm{max} - R$ | $w$ = 2.23 mm | $w$ = 8 mm |
|---|---|---|
| 0.43ℓ (1.3 mm) | 8.9e-4 | 1.1e-2 |
| 1.1ℓ (3.3 mm) | 3.1e-4 | 3.2e-3 |
| 3ℓ | 2.3e-5 | 2.7e-4 |
| 4ℓ (required) | 6.8e-6 | 1.3e-4 |
| 5ℓ | 2.6e-6 | 8.7e-5 |

## Box margin

Error on $\delta\chi$ of the plane grid against the radial grid, for a 64² window of
12 mm, 5 W and the default table.

| Box margin | Box (64² window) | Error on $\delta\chi$ |
|---|---|---|
| 0.1 (default) | 150² | 2.2e-4 |
| 0.25 | 180² | 6.0e-5 |
| 0.5 | 216² | 1.6e-5 |
| 1.0 | 288² | 8.8e-6 |
