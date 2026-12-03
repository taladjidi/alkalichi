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

The run times of a slab solve change with the code and the machine, so they are kept in
one place, [benchmarks/README.md](https://github.com/taladjidi/alkalichi/blob/main/benchmarks/README.md): sections
[Tier-2 slab](https://github.com/taladjidi/alkalichi/blob/main/benchmarks/README.md#tier-2-slab-bench_slabpy),
[Tier-2 slab stages](https://github.com/taladjidi/alkalichi/blob/main/benchmarks/README.md#tier-2-slab-stages-bench_slab_stagespy),
[Tier-2 march, initial guess](https://github.com/taladjidi/alkalichi/blob/main/benchmarks/README.md#tier-2-march-initial-guess) and
[CUDA slab solve](https://github.com/taladjidi/alkalichi/blob/main/benchmarks/README.md#cuda-slab-solve).

## GMRES iterations

Operator calls (matrix-vector products) per velocity class of one cold slab, each class with
its own GMRES (restart 30), counting the initial and the final true residual, measured with
`benchmarks/bench_slab_gmres.py` on the Apple M3 Max (JAX, float64) at 150 °C, −2.5 GHz, 19
Doppler classes of 5 ground populations: $w$ = 2.23 mm at 0.5–5 W on a 12 mm window (64² and
128² give the same counts with a preconditioner), and $w_0$ = 0.1 mm at 0.56 W on 2048 radial nodes.

| Preconditioner | $10^{-5}$ (default), $w$ = 2.23 mm | $10^{-6}$, $w$ = 2.23 mm | $10^{-5}$ / $10^{-6}$, $w_0$ = 0.1 mm |
|---|---|---|---|
| none | 11–427, not converged (true residual 4.5 × 10⁻⁴ to 1.4 × 10⁻³) | 12–443, not converged (3.2 × 10⁻⁵ to 1.2 × 10⁻⁴) | 10–162 / 12–168, not converged |
| $(1 - \tau S)^{-1}$, τ the dwell time (default) | 9–16 | 10–19 | 10–20 / 11–23 |
| $(1 - S/\gamma_c)^{-1}$ | 9–17 | 10–22 | 16–101 / 19–87 |

Over the 19 classes the default takes 182–206 calls at $10^{-5}$ and 204–237 at $10^{-6}$.
Without a preconditioner GMRES stops on its own residual estimate while the true residual is
6 to 140 times the tolerance.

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

These are cold solves. A warm march stops each slab just under the tolerance from a close
start: on NLSE's 200-slab march at 1e-5 the largest error over the slabs is 1.3e-5 to 1.5e-5
of the contrast at 1 W, −2 GHz and 1.4e-5 to 2.1e-5 at 5 W, −2.5 GHz (128² and 256²,
`benchmarks/profiles/2026-12-03-march-growth.md`).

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

## Closure error

The errors above are those of the numerical solve. The BGK closure of the model
({doc}`../explanation/nonlocal`) has its own error, measured once against "tier 2.5", test
atoms that carry tier 2's pumping with tier 2's collision model and differ from tier 2 only
by the closure. At −2.5 GHz from F = 2 → F′ = 3, 5 W, $w$ = 2.23 mm, 150 °C, one slab
from a thermal start, ratios of $\operatorname{Re}\chi - \operatorname{Re}\chi(0)$ in bins
of 0.558 mm (1σ on the last digits). Tier 3 ran with its default hard-sphere collisions
and with tier 2's collisions ($v_\perp$ redrawn, $v_z$ kept), each with 1e5 atoms, 40 µs
burn-in and 20 µs of samples; tier 2.5 used tier 2's collisions (1.5e5 atoms, 120 µs burn-in,
60 µs of samples, 107 s on an M3 Max,
[`tier25.py`](https://github.com/taladjidi/alkalichi/blob/490cc882a907ace4bc650958c1104efceb3658c9/docs/research/checks/tier25.py)).

| Bin outer radius | 0.56 mm | 1.12 mm | 1.67 mm | 2.23 mm ($w$) | 2.79 mm | 3.35 mm | 3.90 mm | 4.46 mm ($2w$) |
|---|---|---|---|---|---|---|---|---|
| tier 2 / tier 3, hard spheres | 0.938(2) | 0.935(2) | 0.945(2) | 0.964(4) | 1.008(9) | 1.084(15) | 1.134(27) | 1.191(46) |
| tier 2.5 / tier 3, tier 2's collisions | 0.9993(19) | 0.9983(19) | 0.9964(25) | 0.9996(31) | 1.0125(77) | 1.0044(127) | 0.9845(204) | 0.9964(361) |
| tier 2 / tier 2.5 | 0.9312(13) | 0.9306(11) | 0.9318(11) | 0.9431(13) | 0.9712(23) | 1.0209(35) | 1.0770(60) | 1.1482(77) |

It is much larger than the numerical errors above, and it is the whole difference
between tiers 2 and 3 at this point ({doc}`../explanation/nonlocal`, closure error).
