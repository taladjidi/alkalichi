# Tier-2 accuracy and cost

Measured errors and run times of tier 2 ({doc}`../explanation/nonlocal`,
{doc}`../how-to/nonlocal-slab`). Errors on $\delta\chi$ are fractions of
$\max|\delta\chi|$. These values were measured once; they are not recomputed when the
docs are built. Unless a section or row says otherwise they take
$\sigma_\mathrm{vc}$ = 2.5e-17 m² ($\ell$ = 0.248 mm at 150 °C), the default from
2026-12-04 to 2026-12-16, and were not repeated at the current default, 1.0e-18 m²
($\ell$ = 6.21 mm); the default until 2026-12-04 was $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$
($\ell$ = 3.03 mm).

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
| Plane 64² window vs radial grid, 2.23 mm beam, 0.5 and 5 W, default table | $\max\lvert\Delta\,\delta\chi\rvert / \max\lvert\delta\chi\rvert$ | 3e-4 (measured 3.4e-5, 2.5e-5 at the default $\sigma_\mathrm{vc}$, 1.0e-18 m²; 3.3e-5, 2.3e-5 with $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$; 3.3e-5, 2.7e-5 at 2.5e-17 m²; 2026-12-16) |

## GMRES iterations

Operator calls (matrix-vector products) per velocity class of one cold slab, each class with
its own GMRES (restart 30), counting the initial and the final true residual, measured with
`benchmarks/bench_slab_gmres.py` on the Apple M3 Max (JAX, float64) at 150 °C, −2.5 GHz, 19
Doppler classes (the default until 2026-12-22) of 5 ground populations: $w$ = 2.23 mm at 0.5 and 5 W on a 64² window of
12 mm, and $w_0$ = 0.1 mm at 0.56 W on 2048 radial nodes (2026-12-04).

| Preconditioner | $10^{-5}$ (default), $w$ = 2.23 mm | $10^{-6}$, $w$ = 2.23 mm | $10^{-5}$ / $10^{-6}$, $w_0$ = 0.1 mm |
|---|---|---|---|
| none | not measured: the stop is relative to $\tau\lvert m(S - S_0)p_\mathrm{th}\rvert$, 0 at τ = 0 | | |
| $(1 - \tau S)^{-1}$, τ the dwell time (default) | 17–27 | 23–31 | 18–27 / 23–33 |
| $(1 - S/\gamma_c)^{-1}$ | 17–27 | 23–31 | 18–24 / 24–30 |

Over the 19 classes the default takes 455–483 calls at $10^{-5}$ and 550–569 at $10^{-6}$
(not re-measured at $2\times10^{-6}$: 19–31 calls a class).
With $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$ (2026-12-03) it took 9–16 calls a class
(182–206 in all) at $10^{-5}$, 10–19 at $10^{-6}$ and 10–20 / 11–23 on the radial grid; the
two preconditioners then differed on the thin beam (16–101 / 19–87 calls for
$(1 - S/\gamma_c)^{-1}$), and without one GMRES stopped on its own residual estimate while
the true residual was 6 to 140 times the tolerance.

(tier2-solver-tolerance)=
## Solver tolerance

Error on $\delta\chi$ of one cold solve at 5 W with $w$ = 2.23 mm, against the solve at
tolerance 1e-10 (2026-12-04, default pumping table). "Radial" is 512 nodes to 25 mm (JAX
solve), "plane" a 128² window of 100 µm pixels (native solve).

| GMRES tolerance | −2 GHz, radial | −2 GHz, plane | −2.5 GHz, radial | −2.5 GHz, plane | −2.5 GHz, radial, $w$ = 0.1 mm |
|---|---|---|---|---|---|
| 1e-4 | 1.3e-4 | 7.2e-5 | 1.1e-4 | 5.0e-5 | 6.3e-5 |
| 1e-5 (default) | 2.0e-5 | 4.7e-6 | 1.0e-5 | 4.1e-6 | 6.6e-6 |
| 2e-6 (measured, rejected) | 3.2e-6 | 1.2e-6 | 2.8e-6 | 7.0e-7 | 7.6e-7 |
| 1e-6 | 2.1e-6 | 5.8e-7 | 1.3e-6 | 3.2e-7 | 4.6e-7 |
| 1e-8 | 1.5e-8 | 6.3e-9 | 1.3e-8 | 3.6e-9 | 3.9e-9 |

All rows, with 1e-7, the calls and the times, are one logged run in
[benchmarks/profiles/2026-12-04-sigma-vc.md](https://github.com/taladjidi/alkalichi/blob/c292381b6b0501ed5c5b0b261a1598d98f2c083f/benchmarks/profiles/2026-12-04-sigma-vc.md)
(section a). The last column is a 2048-node radial grid to 25 mm. A class takes 16–28
operator calls at 1e-5, 19–31 at 2e-6 and 21–32 at 1e-6, over the five cases.

With $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$ (2026-12-03) the default gave 3.9e-6, 3.7e-6,
2.7e-6 and 2.9e-6: the larger $\gamma_c$ leaves up to 5 times more error per unit of
residual on the radial grid, 1.3 times on the plane.

These are cold solves. A warm march stops each slab just under the tolerance from a close
start: on NLSE's 200-slab march at 1e-5 the largest error over the slabs is 1.3e-5 to 1.5e-5
of the contrast at 1 W, −2 GHz and 1.4e-5 to 2.1e-5 at 5 W, −2.5 GHz (128² and 256²,
`benchmarks/profiles/2026-12-03-march-growth.md`, with $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$).

The default is 1e-5. It was 1e-6 until 2026-12-03; the time each costs is in
{doc}`../how-to/performance`. The GPU methods accept a class on its float32 residual when it
plus `DEVICE_MARGIN` = 2e-6 is under the tolerance (12fe427, measured at 10 ground states:
`benchmarks/profiles/2026-12-05-chi-maps.md`, "Device margin at g = 10"). With `"cuda"` that
acceptance is off below 3e-6 (the margin plus `STOP_FLOOR` = 1e-6, under which its float32
GMRES cannot aim; `native/cuda/solve.cu`), with `"metal"` at or below 2e-6
(`native/metal/solve.cpp`, `alkalichi/metal.py`); every class then has a float64 residual. With both a correction $\lvert r\rvert e$ solved in float32
from a float64 residual $r$ is accepted by the same margin relative to $\lvert r\rvert \max(1, \lvert e\rvert)$, 2.7 times
the largest $\lvert r_{64} - r_{32}\rvert / (\lvert r\rvert \max(1, \lvert e\rvert))$, 7.3e-7 over 15344 accepted corrections
of trapped 128² and 512² slabs (M3 Max, 2026-12-28), and 3.4 times it, 5.8e-7 over 3750 of
512² slabs, with `"cuda"` (RTX 3050; `native/cpu/gmres_control.h` `correction_bound`). Without $\lvert e\rvert$ a class that amplifies its residual, $\lvert e\rvert$ up to 3000 in
a synthetic two-axis case, was accepted 100 times above its bound. 2e-6 was measured and rejected on 2026-12-04, with the margin then 1e-6: the float32 GMRES aimed at its floor, where $\lvert r_{32} - r_{64}\rvert$ reaches 2–4e-6 and `DEVICE_MARGIN`,
measured at 1e-5 only, did not hold: device-accepted classes had float64 residuals of
2.2–5.0e-6 on CUDA (RTX 3050) and up to 3.0e-6 on Metal. At 1e-6 every class has a
float64 residual and a warm 256² CUDA march slab costs 2.7× at the median (0.22–0.26 s against
0.08–0.095 s at 1e-5, 0.10–0.12 s at 2e-6; sections b and c of the profile above).

## Box size

Time of an rfft2 + irfft2 of 184 fields.

| Box | Time |
|---|---|
| 298² (298 = 2 × 149) | 54 ms |
| 300² (5-smooth) | 12 ms |

## Radial grid radius

A radial grid only has to reach beyond the wall, $R_\mathrm{max} > R$
({func}`~alkalichi.ballistic.check_radial_grid`). Flights shorter than
$T = (R_\mathrm{max} - R)/(5u)$ go through the quasi-discrete Hankel transform, which treats
the field as zero beyond the grid; the longer ones are integrated over the wavenumber in free
space, so no flight sees the grid's edge. Error on $\delta\chi$ at 5 W and −2.5 GHz,
1024 nodes to 16 mm (15.6 µm spacing) against 8192 nodes to 128 mm, on $r < R$ − 1 mm,
$\sigma_\mathrm{vc}$ = 1.0e-18 m² (commit 11e0cb4):

| | $w$ = 2.23 mm | $w$ = 8 mm |
|---|---|---|
| 150 °C ($\ell$ = 6.21 mm) | 3.7e-6 | 1.1e-5 |
| 60 °C ($\ell$ = 1.86 m) | 2.6e-6 | 1.6e-5 |

Until 2026-12-16 the transform carried every flight, so the grid had to reach a few
transport lengths beyond the wall: on the same 16 mm grid the errors were 8.3e-4 and 6.9e-3
at 150 °C, 5.0e-2 and 1.7e-1 at 60 °C. The comparison stops 1 mm inside the wall because
within a few nodes of it the difference is set by interpolating the steep wall layer between
two node sets (up to 3.4e-3 at $\sigma_\mathrm{vc}$ = 2.5e-17 m², at every grid radius).

## Plane box

In a cell the plane grid's box has the period $4R + R/8$ (`BOX_MARGIN` = 1.0625) and the
kernel is cut smoothly between the distances $2R$ and $2R + R/8$, so no periodic image
couples two points of the cell and the box size is not an accuracy setting. $G$ applied to a
Gaussian of waist 2 mm matches the free-flight closed form to 1.4e-15 of its peak at pixels
of 0.1 to 0.4 mm, for $\ell$ from 0.25 mm to 1.9 m (4.5e-10 at 0.8 mm pixels; the test
`test_plane_cell_convolution_is_free_flight_at_any_transport_length`). $\delta\chi$ moves by
at most 2.9e-8 when the margin grows from 1.0625 to 2 (window of ±13 mm, pixels of 0.1 to
0.84 mm, 60 and 150 °C, $w$ = 2.23 and 8 mm, $\sigma_\mathrm{vc}$ = 1.0e-18 m²). Until
2026-12-16 the box had a margin of 0.1 and the plain periodic multiplier: at that
$\sigma_\mathrm{vc}$ its $\delta\chi$ was off by 1.3e-3 and 1.1e-2 at 150 °C ($\ell$ = 6.2 mm)
and by more than 1 at 60 °C ($\ell$ = 1.9 m). The larger box costs 1.6 to 3.1 times the solve
time (Metal, M3 Max, 12.8 mm window: 0.03 → 0.05 s at 128², 0.08 → 0.17 s at 256²,
0.36 → 1.12 s at 512²).

Without a wall (`cell_radius = math.inf`) the window itself is the periodic box: an atom that
leaves on one side enters on the other, an error once $\ell$ is not small against the window.
The equation there does not fix the total population of a velocity class (any multiple solves
it), so every solve measures it, brings it back to 1 when it is off by more than 0.1, and raises
when it is below 0.1; $\chi$, a ratio to that total, does not change by it.

## Photon nodes of the trapped closure

The photon side of the trapped closure ({doc}`../explanation/radiation-trapping`, tier 2)
holds the excitation flat on `photon_nodes` annuli. Where the beam makes it vary, a flat
annulus errs to first order in its width (the Doppler flights have a Cauchy-like tail), so
the nodes are graded toward the axis: $r_k = R \sinh(a u_k) / \sinh a$, $u_k = (k + 1/2)/K$,
$a$ = 2.5 (`TRAPPING_NODE_STRETCH`), spaced $0.41\,R/K$ on the axis, below $R/K$ out to
$0.36\,R$ (4.6 mm in the 12.7 mm cell) and $2.5\,R/K$ at the wall. Until 2026-12-17 they
were the radial grid's nodes (Bessel zeros, nearly uniform). $\ln R_F(0)$ of the closed
first slab, working point (record table, −2.5 GHz, 5 W, $w$ = 2.23 mm, 150 °C, 256 radial
nodes, $\sigma_\mathrm{vc}$ = 1.0e-18 m²), cold start, M3 Max, native unless noted:

| Photon nodes | $\ln R_{F=1}(0)$ | $\ln R_{F=2}(0)$ | Time |
|---|---|---|---|
| uniform 32 | 16.922 | 18.904 | 7.0 s |
| uniform 64 | 16.921 | 19.082 | 26.3 s |
| uniform 96 | 16.929 | 19.137 | 75 s |
| uniform 128 | 16.921 | 19.160 | 178 s |
| uniform 192 | 16.929 | 19.176 | 720 s |
| uniform 256 | 16.930 | 19.184 | 2,088 s |
| graded 32 | 16.932 | 19.085 | 1.3 s |
| graded 64 (default) | 16.921 | 19.157 | 1.2 s (0.8 s Metal) |
| graded 128 | 16.930 | 19.183 | 3.0 s |

The graded rows were measured on 2026-12-22; the uniform ones on 2026-12-17, with the former
velocity mesh and a closure that took 137 evaluations at 64 nodes. The graded values
extrapolate to about 19.195 for $F$ = 2: 64 graded nodes do what 128 uniform ones did, at
the cost of 64. At $\sigma_\mathrm{vc}$ = 2.5e-17 m² graded 128 nodes give 16.894 / 19.173.
The error reaching $\chi$ of one cold slab, $|\delta\chi|/|\chi|$ against graded 128 nodes:

| Photon nodes | 0 mm | 2 mm | 4 mm | 6 mm | 11.5 mm |
|---|---|---|---|---|---|
| uniform 64 | 2.2e-2 | 4.4e-2 | 1.6e-2 | 4.4e-3 | 8.4e-4 |
| graded 64 | 8.5e-3 | 2.3e-2 | 7.6e-3 | 2.1e-3 | 4.3e-4 |
| uniform 128 | 1.2e-2 | 1.0e-2 | 5.6e-3 | 9.8e-4 | 6.5e-4 |

("uniform" here is $a$ = 0.01.)

**On a plane grid** the rates are closed on a radial grid of 1024 nodes for the mean of each
beam over the circles about the axis ({doc}`../explanation/radiation-trapping`). Largest error of χ
over its largest change by the light, two beams at 150 °C (fluid 5 W, $w$ = 2.23 mm, D2 at
−3.6423 GHz; defect 0.14 W, $w$ = 0.3 mm, D1 at +2.5036 GHz), 512² over the cell, 64 photon
nodes, native, 2026-12-29:

| Compared | D2 | D1 |
|---|---|---|
| both beams centred, against a radial slab with 256 photon nodes | 9.8e-3 | 1.2e-2 |
| 1024 radial nodes against 2048 | 1.3e-4 | 1.4e-3 |
| 512 radial nodes against 2048 | 3.0e-4 | 3.4e-3 |
| window ±10.5 mm against the whole cell, 25 µm pixels (without trapping) | 3.8e-6 (1.1e-6) | 6.7e-6 (6.7e-6) |
| window ±8.1 mm against the whole cell, 25 µm pixels (without trapping) | 4.7e-4 (1.1e-4) | 7.9e-4 (5.5e-4) |

The photon nodes set the first line: with one beam at −2.5 GHz a radial slab has the same 1.1e-2 at 64
nodes as the plane. A beam that is not round keeps its structure in the slab solve and loses it in
the rates alone.

The grading trades accuracy at the wall for accuracy in the beam. Error of $\ln R_{F=2}(r)$
at 64 nodes against 256 uniform ones (150 °C; $F$ = 1 the same beyond 4 mm):

| Photon nodes | 0 mm | 2 mm | 4 mm | 11.5 mm | 12.3 mm |
|---|---|---|---|---|---|
| uniform 64 | −0.101 | −0.101 | +0.070 | −0.013 | −0.140 |
| graded 64 | −0.026 | −0.061 | +0.029 | −0.069 | −0.208 |

The wing error does not reach $\chi$ (table above; there both components shift together,
−0.070 / −0.069 at 11.5 mm). It falls with the vapour's opacity: at 100 °C, against 128 uniform nodes,
the uniform 64 nodes are within 0.025 everywhere and the graded ones within 0.005 on the
axis, −0.077 at 11.5 mm and −0.115 at 12.3 mm; at 60 °C both are within 0.016. The grading
assumes the beam within about $R/3$ of the axis, where the nodes are denser than uniform;
a beam that fills the cell should take more nodes.

The plane closure needs a pixel in every photon annulus, and the graded first annulus ends
at 82 µm at 64 nodes. With $n^2$ pixels spanning the cell diameter, even $n$ from 92 to 244
and most odd $n$ up to 155 (and 175) are now refused (the uniform nodes refused $n \le 90$);
the other odd $n$ from 157 pass, some (157, 199) with one pixel in an annulus; 246 to 256
hold at least four, 512 twelve and 768 sixteen.

## Closure error

The errors above are those of the numerical solve. The BGK closure of the model
({doc}`../explanation/nonlocal`) has its own error, measured once against "tier 2.5", test
atoms that carry tier 2's pumping with tier 2's collision model and differ from tier 2 only
by the closure. With $\sigma_\mathrm{vc} = \sigma_\mathrm{SE}$ (the default until
2026-12-04; not repeated at 2.5e-17 m² or at the current default), at −2.5 GHz from F = 2 → F′ = 3, 5 W,
$w$ = 2.23 mm, 150 °C, one slab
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
