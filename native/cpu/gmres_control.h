#ifndef ALKALICHI_CPU_GMRES_CONTROL_H
#define ALKALICHI_CPU_GMRES_CONTROL_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#include "hessenberg.h"

// The host control of one velocity class's right-preconditioned restarted GMRES on a device that
// holds the vectors (native/metal/solve.cpp, native/cuda/solve.cu): the restarts, the Arnoldi cycle
// and its Givens rotations (hessenberg.h), the stopping rule and the coefficients of every sweep,
// in float64. The basis is kept unnormalised, V_i = scale_i U_i, so no sweep rescales a vector: the
// operator takes scale_k, the sweeps take scale_i in their coefficients. native/cpu/slab_solve.cpp
// keeps its own control: its basis is orthonormal (a scale sweep per Arnoldi step) and its
// reference comes from its first residual pass, so it would round differently through this one. The
// device side is the template argument Ops, with these members:
//   double start(bool warm): b, then the cold start (y = 0, delta = M y = 0, U_0 = b) or the warm
//     one (y from the caller's delta0, U_0 = A M y - b, delta = M y); returns r_norm = |U_0|.
//     start(false) also follows a start(true) whose residual gmres_class drops.
//   void zero_delta(): delta = 0 (a class without drive).
//   GmresStep step(int64_t k, double* scale, double* h): w = A M (scale_k U_k) into U_(k+1),
//     h_i = scale_i (U_i . w) for i <= k, then U_(k+1) -= sum_i h_i scale_i U_i; returns |w| before
//     and after. It may round scale[0..k] to the device's precision (in place) before it uses them,
//     or, for k = 0, replace scale_0 by sign / r_norm as the device computed it.
//   std::optional<double> finish(int64_t count, const double* correct, const double* formed):
//     y -= sum_(i < count) correct_i U_i; if `formed` is not null, also r = -sum_(i <= count)
//     formed_i U_i into the device's formed residual and delta = M y, returning |r|; else nullopt.
//     A device may return nullopt with `formed` too (native/metal/solve.cpp, whose pipelined
//     basis does not keep the relation a formed residual rests on): the operator then forms the
//     true residual.
//   double residual(): U_0 = A M y - b, delta = M y; returns |U_0|.
// Counters (operator calls, round trips) are the device side's.

// Least relative residual a float32 GMRES is asked for (none in float64): below it the float32
// operator stagnates on its rounding (1.6e-7 at 256^2 on Metal, a cold 128^2 float32 solve reaches
// 1e-6 in 1.2x the float64 calls, benchmarks/profiles/2026-12-03-mixed-precision.md; reached on
// every box of tests/test_slab_cuda.py CONVOLUTION_BOXES, RTX 3050); a smaller tolerance is met by
// the corrections of a float64 solution (correction_bound).
constexpr double GMRES_FLOAT_FLOOR = 1e-6; // relative residual
// The device margin, a bound on |r32 - r64| (r32 a mixed class's last float32 residual, r64 its
// float64 true residual, both relative to tau |m (S - S0) p_th|): the float32 GMRES aims at
// tolerance - this, and a class with r32 + this <= tolerance is accepted unchecked, reporting
// r32 + this. Measured, not rigorous: 1.32 times the largest r64 - r32 (RTX 3050) and 1.22 times
// it on Metal (benchmarks/profiles/2026-12-05-chi-maps.md).
constexpr double DEVICE_MARGIN = 2e-6; // relative residual

// The bound residual + DEVICE_MARGIN of a class the float32 GMRES left at `residual` (relative to
// `reference`), when it is at most the tolerance (tested on the sum itself: what is reported is
// what was tested); none unless `accepts`, for a drive that is 0 in float32 (a residual relative
// to nothing), a residual of exactly 0 (an underflow rather than a solve) or a NaN: the float64
// residual decides.
inline std::optional<double> device_bound(double residual, double reference, bool accepts,
                                          double tolerance) {
    if (!accepts || reference == 0.0 || residual == 0.0) {
        return std::nullopt;
    } else {
        const double bound = residual + DEVICE_MARGIN;
        return bound <= tolerance ? std::optional<double>(bound) : std::nullopt;
    }
}

// The residual (relative to `reference`) of a float64 solution corrected by |r| M e, |r| = r_norm,
// where the float32 GMRES of A M e = r / |r| ended on `residual` and |M e| = size: at most
// (residual + DEVICE_MARGIN max(1, size)) |r| / reference, with no float64 application, when that
// is at most the tolerance; none unless `accepts`, or for a NaN: the float64 residual decides. The
// float32 rounding is relative to |r| and to |r| |M e| (A is 1 plus a transport of order 1), not to
// the class's drive: a class that amplifies its residual has |M e| up to 3000 (the two-axes case of
// tests/test_slab_device.py, r64 100 times the bound without size). Measured, not rigorous:
// DEVICE_MARGIN is 2.7 times the largest |r64 - r32| / (|r| max(1, |M e|)), 7.3e-7 over 15344
// accepted corrections of 128^2 and 512^2 slabs with radiation trapping (M3 Max, 2026-12-28). size
// comes first in std::max, which then keeps a NaN: the float64 residual decides.
inline std::optional<double> correction_bound(double residual, double size, double r_norm,
                                              double reference, bool accepts, double tolerance) {
    const double bound = (residual + DEVICE_MARGIN * std::max(size, 1.0)) * r_norm / reference;
    return accepts && bound <= tolerance ? std::optional<double>(bound) : std::nullopt;
}

// Float32 corrections of one AK_MIXED class, each after a float64 residual misses the tolerance:
// the float32 GMRES stops within about its rounding of the tolerance, so one correction is the
// rule and three leave room for a slow one. Also bounds the correction passes of the radial solves
// (metal/radial.cpp, cuda/radial.cu).
constexpr int32_t MAX_CORRECTIONS = 3;
// Residual a correction is solved to, over the tolerance. A correction that stops just under the
// tolerance leaves noise that costs a trapped closure evaluations: 4.20 a slab near resonance at 1,
// 2.57 at 0.1, 3.34 with a second float64 residual a class (means of five 100-slab marches at
// 128^2, tolerance 3e-7, M3 Max, 2026-12-28).
constexpr double CORRECTION_AIM = 0.1;

// The factor s a class's float32 device problem is divided by: the device solves A x = b / s from
// the start delta0 / s and delta = s x, so its vectors are O(1) whatever the slab's absolute drive.
// Unscaled, the float32 sums of squares underflow (FLT_MIN 1.2e-38) once the drive is ~1e-18 of the
// owner regime's, as on the absorbed slabs of a dark march: on Metal the 32^2 plane test medium
// took 641 operator calls at 1e-18 against 161 at 1e-15, and at 1e-21 a start residual of 0 was
// accepted with delta = 0. s is the power of two at or below the class's reference
// tau |m (S - S0) p_th|, so that the scaling is exact (a class that did not underflow solves
// bitwise as unscaled), or 1 for a reference that is 0 or not finite (a class without drive keeps
// delta = 0; a NaN reference stays NaN).
inline double device_scale(double reference) {
    return reference > 0.0 && std::isfinite(reference) ? std::ldexp(1.0, std::ilogb(reference))
                                                       : 1.0;
}

// What GmresOps::step reports: |w| before and after its Gram-Schmidt update.
struct GmresStep {
    double before, after;
};

// How a class ended: |b - A M y| / reference (0 for reference 0) by the operator or formed from
// the last cycle's basis, and whether it was formed.
struct GmresResult {
    double residual;
    bool formed;
};

// One Arnoldi cycle from V_0 = sign U_0 / r_norm.
template <class Ops>
Cycle gmres_cycle(Ops& ops, Hessenberg& hs, std::vector<double>& scale, int32_t restart,
                  double r_norm, double sign, double atol) {
    const int64_t ld = restart + 1;
    std::fill(hs.beta.begin(), hs.beta.end(), 0.0);
    hs.beta[0] = r_norm;
    scale[0] = sign / r_norm;
    std::vector<double> h(static_cast<std::size_t>(ld) + 1);
    Cycle cycle{0, false};
    for (int64_t k = 0; k < restart; ++k) {
        const GmresStep norms = ops.step(k, scale.data(), h.data());
        const bool breakdown = !(norms.after > BREAKDOWN * norms.before);
        if (!breakdown) {
            scale[static_cast<std::size_t>(k + 1)] = 1.0 / norms.after;
            h[static_cast<std::size_t>(k + 1)] = norms.after;
        } else {
            h[static_cast<std::size_t>(k + 1)] = 0.0; // jax _safe_normalize: no new direction
        }
        triangularise(hs, k, h.data());
        std::copy(h.begin(), h.begin() + k + 1, hs.r.begin() + k * ld);
        cycle = {k + 1, breakdown};
        if (breakdown || !(std::abs(hs.beta[static_cast<std::size_t>(k + 1)]) > atol)) {
            break;
        }
    }
    return cycle;
}

// y += V z (z = R^-1 g); when the cycle's estimate meets atol, also the formed residual
// r = sum_i a_i V_i (residual_coefficients) and its norm.
template <class Ops>
std::optional<double> gmres_update(Ops& ops, const Hessenberg& hs, const std::vector<double>& scale,
                                   const Cycle& cycle, int32_t restart, double atol) {
    const auto count = static_cast<std::size_t>(cycle.used);
    std::vector<double> z(count), correct(count), formed(count + 1);
    back_substitute(hs, cycle.used, restart, z.data());
    for (std::size_t i = 0; i < count; ++i) { // y -= c_i U_i: c_i = -z_i scale_i
        correct[i] = -z[i] * scale[i];
    }
    if (!estimate_met(hs, cycle, atol)) {
        return ops.finish(cycle.used, correct.data(), nullptr);
    } else {
        residual_coefficients(hs, cycle.used, formed.data());
    }
    for (std::size_t i = 0; i <= count; ++i) { // r = -sum c_i U_i: c_i = -a_i scale_i
        formed[i] *= -scale[i];
    }
    return ops.finish(cycle.used, correct.data(), formed.data());
}

// GMRES for one class to |b - A M y| <= tolerance reference, at most max_restarts cycles of
// `restart` steps: a cycle whose formed residual meets the tolerance ends the class with no
// operator call, else the operator recomputes the true residual. The reference is the caller's:
// tau |m (S - S0) p_th| for a class (native/cpu/slab_solve.cpp), |b| for a correction solve; 0 (no
// drive) gives delta = 0. A warm start whose residual exceeds the reference is dropped for y = 0.
template <class Ops>
GmresResult gmres_class(Ops& ops, double tolerance, double reference, int32_t restart,
                        int32_t max_restarts, bool warm) {
    if (reference == 0.0) {
        ops.zero_delta();
        return {0.0, false};
    }
    const double atol = tolerance * reference;
    double r_norm = ops.start(warm), sign = warm ? -1.0 : 1.0;
    if (warm && r_norm > reference) { // GMRES stagnates from a start that far off
        r_norm = ops.start(false);
        sign = 1.0;
    }
    bool formed = false;
    Hessenberg hs(restart);
    std::vector<double> scale(static_cast<std::size_t>(restart) + 1);
    for (int32_t outer = 0; outer < max_restarts && r_norm > atol; ++outer) {
        const Cycle cycle = gmres_cycle(ops, hs, scale, restart, r_norm, sign, atol);
        const std::optional<double> norm = gmres_update(ops, hs, scale, cycle, restart, atol);
        if (norm.has_value() && *norm <= atol) {
            formed = true;
            r_norm = *norm;
        } else {
            r_norm = ops.residual(); // the true residual, the next cycle's r0
            sign = -1.0;
        }
    }
    return {r_norm / reference, formed};
}

#endif // ALKALICHI_CPU_GMRES_CONTROL_H
