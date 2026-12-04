// Tier-2 plane slab solve on the GPU (ak_slab_solve of alkalichi/cuda.h): per velocity class,
// right-preconditioned restarted GMRES with the semantics of the CPU solver
// (native/cpu/slab_solve.cpp, jax.scipy.sparse.linalg.gmres): the vectors and their sweeps on the
// device, the Hessenberg on the host (native/cpu/hessenberg.h). The basis is kept unnormalised,
// V_i = scale_i U_i: the operator takes scale_i, the dots and the updates take it in their
// coefficients, so no sweep rescales a vector. As on the CPU, a cycle whose estimate meets the
// tolerance forms its residual from its basis; if that meets it too, the class ends with
// delta = M y and no operator call, else the operator recomputes the true residual. Every true
// residual b - A M y is one convolution of the drive plus the pump of M y (true_residual): b is
// never formed, and the stopping reference tau |m (S - S0) p_th| comes from the drive it forms.
//
// AK_F32 and AK_MIXED run the GMRES in float32 (vectors, operator, transforms; dots summed in
// float32 per thread, float64 beyond; Givens rotations on the host in float64), then delta = M y in
// float64; their drive interpolates D_k = (S_k - S0) p_th formed in float64 (drive_table), so that
// S ~ S0 (a weak beam) does not cancel in float32. AK_MIXED accepts a class on the device when its
// float32 GMRES's last residual (formed from the basis, or by the float32 operator) plus
// DEVICE_MARGIN meets the tolerance, its GMRES aiming DEVICE_MARGIN below it; any other class
// (every class with ak_cuda_options.certify or under a tolerance that would aim it below
// STOP_FLOOR, a drive that is 0 in float32; the GMRES then aiming at the tolerance) is certified:
// one float64 true residual of delta, and while it misses the tolerance (at most MAX_CORRECTIONS
// times) a cold float32 GMRES of A M y_c = r to the same absolute tolerance (no lower than
// STOP_FLOOR of r), delta += M y_c. A class still above it fails the solve (AK_E_CONVERGE).
#include <algorithm>
#include <cmath>
#include <mutex>
#include <optional>
#include <type_traits>
#include <vector>

#include "alkalichi/cuda.h"
#include "checks.h"
#include "export.h"
#include "hessenberg.h"
#include "slab.h"
#include "sweeps.h"

namespace {

// Basis vectors aside: y and M y; the float32 solve adds the corrections' right-hand side.
template <class T> constexpr int64_t EXTRA_VECTORS = std::is_same_v<T, float> ? 3 : 2;
// Float32 corrections of one AK_MIXED class, each after a float64 residual misses the tolerance:
// the float32 GMRES stops within about its rounding of the tolerance, so one correction is the
// rule and three leave room for a slow one.
constexpr int MAX_CORRECTIONS = 3;
// Least relative residual a float32 GMRES is asked for (none in float64): below it the float32
// operator stagnates on its rounding (value borrowed from native/metal/solve.cpp INNER_FLOOR, not
// measured with cuFFT); AK_MIXED reaches a
// smaller tolerance through its corrections.
template <class T> constexpr double STOP_FLOOR = std::is_same_v<T, float> ? 1e-6 : 0.0;
// The device margin, a bound on |r32 - r64|, r32 the float32 GMRES's last residual of an AK_MIXED
// class (formed from its basis or by the float32 operator) and r64 the float64 true residual of
// the delta it returns, both relative to tau |m (S - S0) p_th|: a class with r32 + DEVICE_MARGIN
// <= tolerance is accepted without the float64 residual and reports r32 + DEVICE_MARGIN.
// Measured, not rigorous, with the drive formed from float64 differences (drive_table), on
// RTX 3050, cuFFT 12.3, g = 5, 19 classes, tolerance 1e-5, the GMRES aiming 1e-6 below it:
// max |r32 - r64| = 1.96e-7 (times 5.1) over 11250 classes of Gaussian, LG01 vortex and speckled
// beams of 1e-4 to 5 W, 32^2 to 512^2 over a 12.8 mm window, cold and a 6-slab chi_map march;
// 3.1e-7 for uniform beams of 1e-5 to 1 times the first table node (the tests' 23 classes, 32^2
// and 128^2). Fainter, r64 carries the float64 drive's own cancellation (2.7e-5 of the drive
// at 1e-6), not the device's error.
// Same value as native/metal/solve.cpp DEVICE_MARGIN, measured apart (another FFT, another
// summation order).
constexpr double DEVICE_MARGIN = 1e-6;
// report->stage_ms: the AK_SLAB_STAGES operator passes, then sweeps, setup and readout (backend.h).
constexpr int STAGE_SWEEPS = AK_SLAB_STAGES;
static_assert(STAGE_SETUP == STAGE_SWEEPS + 1, "stage_ms layout of ak_slab_report");
constexpr int STAGE_READOUT = STAGE_SETUP + 1;
constexpr int STAGE_END = STAGE_READOUT + 1; // closes the last stage; never accumulated
static_assert(STAGE_END == AK_SLAB_SOLVE_STAGES, "stage_ms layout of ak_slab_report");

std::mutex g_options_lock;
ak_cuda_options g_options{0}; // ak_cuda_configure; device acceptance on

ak_cuda_options options() {
    std::lock_guard<std::mutex> lock(g_options_lock);
    return g_options;
}

// One class's GMRES in T: the slab, the stream, the vectors, the scales of the basis and the
// counters.
template <class T> struct Krylov {
    const CudaSlab& s;
    cudaStream_t stream;
    StageClock& clock;
    Sweeps& sweeps;
    int64_t v;
    int64_t n;
    int32_t restart;
    T* basis;         // [restart + 1][n] U_i
    const T* thermal; // [g] on the device; null: no drive (a correction) or the table's
    const T* table;   // [n_nodes][g] D_k of class v (drive_table); null: thermal's drive
    const T* rhs;     // [n] a correction's right-hand side, or null
    T* y;
    T* stored; // M y of the operator calls; the formed residual
    T* x;      // M y of a true residual: delta for double, stored for float
    double* delta;
    std::vector<double> scale; // [restart + 1] V_i = scale_i U_i
    double* stage_ms;          // report->stage_ms
    int64_t calls = 0;
    int64_t moved = 0;   // vectors of n reals read or written by the sweeps
    bool formed = false; // the class ended on its formed residual
};

template <class T> T* column(const Krylov<T>& kr, int64_t i) { return kr.basis + i * kr.n; }

// out = A M (scale y); stores M y in `stored`.
template <class T> void apply(Krylov<T>& kr, const T* y, double scale, T* stored, T* out) {
    apply_operator<T>(kr.s, kr.stream, kr.clock, kr.v, y, scale, stored, out);
    ++kr.calls;
}

// h_i = V_i . w for i < count; returns |w|.
template <class T> double gram_dots(Krylov<T>& kr, int64_t count, const T* w, double* h) {
    kr.clock.mark(STAGE_SWEEPS);
    dots(kr.sweeps, kr.stream, kr.basis, count, kr.n, w, h);
    for (int64_t i = 0; i < count; ++i) {
        h[i] *= kr.scale[static_cast<std::size_t>(i)];
    }
    kr.moved += dots_moved(count);
    return std::sqrt(h[count]);
}

// w -= sum_i h_i V_i (i < count); returns |w|.
template <class T> double gram_update(Krylov<T>& kr, int64_t count, const double* h, T* w) {
    std::vector<double> c(static_cast<std::size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        c[static_cast<std::size_t>(i)] = h[i] * kr.scale[static_cast<std::size_t>(i)];
    }
    kr.clock.mark(STAGE_SWEEPS);
    kr.moved += update_moved(count);
    const double norm = update(kr.sweeps, kr.stream, kr.basis, count, kr.n, c.data(), w);
    kr.clock.add_to(kr.stage_ms); // the stream is idle: recycle the events of this iteration
    return norm;
}

// y += sum_i z_i V_i (i < count).
template <class T> void correct(Krylov<T>& kr, int64_t count, const double* z) {
    std::vector<double> c(static_cast<std::size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        c[static_cast<std::size_t>(i)] = -z[i] * kr.scale[static_cast<std::size_t>(i)];
    }
    kr.clock.mark(STAGE_SWEEPS);
    update(kr.sweeps, kr.stream, kr.basis, count, kr.n, c.data(), kr.y);
    kr.moved += update_moved(count);
}

// U_0 = r = b - A M y and x = M y (y null: r = b, timed as setup and not counted as a call).
template <class T> Residual residual(Krylov<T>& kr, const T* y) {
    kr.calls += y != nullptr ? 1 : 0;
    const ResidualTerms<T, T> terms{kr.thermal, kr.table, kr.rhs, false, y != nullptr};
    return true_residual<T, T>(kr.s, kr.stream, kr.clock, kr.sweeps, kr.v, terms, y, kr.x,
                               column(kr, 0));
}

// One Arnoldi cycle from V_0 = U_0 / r_norm: the basis and the small problem. Returns how it
// ended; update_solution then moves y.
template <class T> Cycle arnoldi_cycle(Krylov<T>& kr, Hessenberg& hs, double r_norm, double atol) {
    const int64_t ld = kr.restart + 1;
    std::fill(hs.beta.begin(), hs.beta.end(), 0.0);
    hs.beta[0] = r_norm;
    kr.scale[0] = 1.0 / r_norm;
    std::vector<double> h(static_cast<std::size_t>(ld) + 1);
    Cycle cycle{0, false};
    for (int64_t k = 0; k < kr.restart; ++k) {
        T* w = column(kr, k + 1);
        apply(kr, column(kr, k), kr.scale[static_cast<std::size_t>(k)], kr.stored, w);
        const double before = gram_dots(kr, k + 1, w, h.data());
        const double after = gram_update(kr, k + 1, h.data(), w);
        const bool breakdown = !(after > BREAKDOWN * before);
        if (!breakdown) {
            kr.scale[static_cast<std::size_t>(k + 1)] = 1.0 / after;
            h[static_cast<std::size_t>(k + 1)] = after;
        } else {
            h[static_cast<std::size_t>(k + 1)] = 0.0; // jax _safe_normalize: no new direction
        }
        triangularise(hs, k, h.data());
        std::copy(h.begin(), h.begin() + k + 1, hs.r.begin() + k * ld);
        cycle = {k + 1, breakdown};
        if (breakdown || !(std::abs(hs.beta[static_cast<std::size_t>(k + 1)]) > atol)) {
            break;
        } else {
            // keep extending the basis
        }
    }
    return cycle;
}

// y += V z, z = R^-1 g of the cycle. When its estimate meets atol, also forms the residual
// r = sum_i a_i V_i (residual_coefficients) in `stored` and returns |r|; else nothing.
template <class T>
std::optional<double> update_solution(Krylov<T>& kr, const Hessenberg& hs, const Cycle& cycle,
                                      double atol) {
    std::vector<double> z(static_cast<std::size_t>(cycle.used));
    back_substitute(hs, cycle.used, kr.restart, z.data());
    correct(kr, cycle.used, z.data());
    if (!estimate_met(hs, cycle, atol)) {
        return std::nullopt;
    } else {
        // form the residual below
    }
    const int64_t count = cycle.used + 1;
    std::vector<double> c(static_cast<std::size_t>(count));
    residual_coefficients(hs, cycle.used, c.data());
    for (int64_t i = 0; i < count; ++i) { // stored -= c_i U_i from 0: c_i = -a_i scale_i
        c[static_cast<std::size_t>(i)] *= -kr.scale[static_cast<std::size_t>(i)];
    }
    const std::size_t bytes = static_cast<std::size_t>(kr.n) * sizeof(T);
    check(cudaMemsetAsync(kr.stored, 0, bytes, kr.stream));
    kr.moved += 1 + update_moved(count);
    return update(kr.sweeps, kr.stream, kr.basis, count, kr.n, c.data(), kr.stored);
}

// The restarted GMRES from y and its residual r_norm (in U_0) to the absolute tolerance atol;
// returns the last residual norm, formed (kr.formed) or by the operator. For double, delta = M y
// on return; for float, x = M y of the last true residual only.
template <class T>
double gmres(Krylov<T>& kr, const ak_slab_problem& problem, double r_norm, double atol) {
    Hessenberg hs(kr.restart);
    for (int32_t outer = 0; outer < problem.max_restarts && r_norm > atol; ++outer) {
        const Cycle cycle = arnoldi_cycle(kr, hs, r_norm, atol);
        const std::optional<double> formed = update_solution(kr, hs, cycle, atol);
        if (formed.has_value() && *formed <= atol) {
            if constexpr (std::is_same_v<T, double>) {
                apply_preconditioner<double>(kr.s, kr.stream, kr.v, kr.y, kr.delta, false);
                kr.moved += 2;
            } else {
                // delta = M y in float64 after the GMRES (solve_class)
            }
            kr.formed = true;
            r_norm = *formed;
        } else {
            r_norm = residual(kr, kr.y).norm; // the true residual, the next cycle's r0
        }
    }
    return r_norm;
}

// r = b - A delta in float64 (one convolution, timed as setup, not an operator call), written
// in float32 as the next correction's right-hand side.
Residual certify(Krylov<float>& kr, const double* thermal, float* rhs) {
    const ResidualTerms<double, float> terms{thermal, nullptr, nullptr, true, false};
    return true_residual<double, float>(kr.s, kr.stream, kr.clock, kr.sweeps, kr.v, terms, kr.delta,
                                        nullptr, rhs);
}

// The outcome of one class: its residual relative to tau |m (S - S0) p_th| (0 for a zero drive),
// whether it meets the tolerance (always, but for an AK_MIXED class still above it after its
// corrections), and whether its residual was formed in float64 (an AK_MIXED class not accepted on
// the device).
struct ClassResult {
    double residual;
    bool met;
    bool checked;
};

// The device margin of a solve with device acceptance (`device`): DEVICE_MARGIN; none without it,
// or when the GMRES would have to aim below STOP_FLOOR: the float64 residual decides.
std::optional<double> device_margin(bool device, double tolerance) {
    if (device && tolerance - DEVICE_MARGIN >= STOP_FLOOR<float>) {
        return DEVICE_MARGIN;
    } else {
        return std::nullopt;
    }
}

// The bound r_norm / reference + margin of a class the float32 GMRES left at r_norm, when it is
// at most the tolerance (tested on the sum itself: what is reported is what was tested); none
// without a margin, for a drive that is 0 in float32 (a residual relative to nothing) or for a
// NaN: the float64 residual decides.
std::optional<double> device_bound(double r_norm, double reference, std::optional<double> margin,
                                   double tolerance) {
    if (!margin.has_value() || reference == 0.0) {
        return std::nullopt;
    } else {
        const double bound = r_norm / reference + *margin;
        return bound <= tolerance ? std::optional<double>(bound) : std::nullopt;
    }
}

// The float64 residual of an AK_MIXED class's delta and its float32 corrections (at most
// MAX_CORRECTIONS), as solve_class leaves it: delta = M y.
ClassResult certified_class(Krylov<float>& kr, const ak_slab_problem& problem, double tau,
                            const double* wide_thermal, float* rhs) {
    const std::size_t bytes = static_cast<std::size_t>(kr.n) * sizeof(float);
    const Residual verdict = certify(kr, wide_thermal, rhs);
    double wide_norm = verdict.norm;
    const double wide_reference = tau * verdict.drive;
    if (wide_reference == 0.0) { // no drive in float64 either: delta = 0 is the solution
        return {0.0, true, true};
    } else {
        // judged against the float64 reference below
    }
    const double wide_atol = problem.tolerance * wide_reference;
    for (int pass = 0; pass < MAX_CORRECTIONS && wide_norm > wide_atol; ++pass) {
        Krylov<float> fix = kr; // a cold GMRES of A M y_c = r, no drive, r0 = r
        fix.thermal = nullptr;
        fix.table = nullptr;
        fix.rhs = rhs;
        fix.formed = false;
        check(cudaMemsetAsync(fix.y, 0, bytes, fix.stream));
        check(cudaMemcpyAsync(column(fix, 0), rhs, bytes, cudaMemcpyDeviceToDevice, fix.stream));
        gmres(fix, problem, wide_norm, std::max(wide_atol, STOP_FLOOR<float> * wide_norm));
        apply_preconditioner<float>(fix.s, fix.stream, fix.v, fix.y, fix.delta, true);
        kr.calls = fix.calls;
        kr.moved = fix.moved;
        kr.formed = fix.formed;
        wide_norm = certify(kr, wide_thermal, rhs).norm;
    }
    return {wide_norm / wide_reference, !(wide_norm > wide_atol), true};
}

// GMRES for one class, as the CPU's: b - A M y from the operator, or formed from the last cycle's
// basis when that met the tolerance. For float, delta = M y in float64; then with `wide_thermal`
// (AK_MIXED) the class is accepted on the device (with a `margin`, device_margin, the GMRES
// aiming that margin below the tolerance) or certified in float64 (certified_class); a drive that
// is 0 in float32 is judged, and solved, from its float64 residual.
template <class T>
ClassResult solve_class(Krylov<T>& kr, const ak_slab_problem& problem, const double* initial,
                        double tau, const double* wide_thermal, T* rhs,
                        std::optional<double> margin) {
    const std::size_t bytes = static_cast<std::size_t>(kr.n) * sizeof(T);
    if (initial != nullptr) {
        kr.clock.mark(STAGE_SETUP);
        warm_start<T>(kr.s, kr.stream, kr.v, tau, initial, kr.y);
    } else {
        check(cudaMemsetAsync(kr.y, 0, bytes, kr.stream));
        check(cudaMemsetAsync(kr.x, 0, bytes, kr.stream)); // x = M 0
    }
    const Residual first = residual(kr, initial != nullptr ? kr.y : nullptr);
    const double reference = tau * first.drive; // the deviation the drive builds in tau
    const std::size_t wide_bytes = static_cast<std::size_t>(kr.n) * sizeof(double);
    if (reference == 0.0) {
        check(cudaMemsetAsync(kr.delta, 0, wide_bytes, kr.stream));
        if (wide_thermal == nullptr) {
            return {0.0, true, false};
        } else {
            // AK_MIXED: delta = 0 goes to the float64 residual below
        }
    }
    const double aim = problem.tolerance - margin.value_or(0.0);
    const double atol = std::max(aim, STOP_FLOOR<T>) * reference;
    const double r_norm = reference == 0.0 ? 0.0 : gmres(kr, problem, first.norm, atol);
    if constexpr (std::is_same_v<T, double>) {
        return {r_norm / reference, true, false};
    } else {
        if (reference != 0.0) {
            apply_preconditioner<float>(kr.s, kr.stream, kr.v, kr.y, kr.delta, false);
        } else {
            // delta = 0 already
        }
        if (wide_thermal == nullptr) { // AK_F32: the float32 GMRES's own residual
            return {r_norm / reference, true, false};
        } else {
            // AK_MIXED below
        }
        const std::optional<double> bound =
            device_bound(r_norm, reference, margin, problem.tolerance);
        if (bound.has_value()) {
            return {*bound, true, false};
        } else {
            return certified_class(kr, problem, tau, wide_thermal, rhs);
        }
    }
}

// D_k = (S_k - S0) p_th of every class v and node k ([V][n_nodes][g]), formed in float64 (as
// slab_pixel.h drive at t = 0) and narrowed: the float32 drive interpolates these, so its rounding
// is relative to D, not to S0 p_th, which cancels where S ~ S0 (a weak beam).
std::vector<float> drive_table(const CudaSlab& s, const double* thermal) {
    const int64_t g = s.n_ground, gg = g * g;
    std::vector<float> table(static_cast<std::size_t>(s.n_velocity * s.n_nodes * g));
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        const double* outside = s.outside.data() + v * gg; // column-major: S0[c][h] at h g + c
        for (int64_t k = 0; k < s.n_nodes; ++k) {
            const double* a = s.generator.data() + (v * s.n_nodes + k) * gg;
            for (int64_t c = 0; c < g; ++c) {
                double d = 0.0;
                for (int64_t h = 0; h < g; ++h) {
                    d += (a[h * g + c] - outside[h * g + c]) * thermal[h];
                }
                table[static_cast<std::size_t>((v * s.n_nodes + k) * g + c)] =
                    static_cast<float>(d);
            }
        }
    }
    return table;
}

// The problem's host arrays the kernels read, on the device; the float32 drive as its table.
struct ProblemTables {
    Device<double> intensity, thermal, readout, trace;
    Device<float> drive; // [V][n_nodes][g] drive_table
    ProblemTables(const CudaSlab& s, const ak_slab_problem& p, cudaStream_t stream)
        : intensity(device_copy(p.intensity, s.window_x * s.window_y, stream)),
          thermal(device_copy(p.thermal, s.n_ground, stream)),
          readout(device_copy(p.readout, PARTS * s.n_nodes * s.n_velocity * s.n_ground, stream)),
          trace(device_copy(p.trace, s.n_nodes * s.n_velocity * s.n_ground, stream)),
          drive(device_copy(drive_table(s, p.thermal).data(), s.n_velocity * s.n_nodes * s.n_ground,
                            stream)) {}
};

// The device thermal populations of the drive in T: float64's; none in float32 (its table).
template <class T> const T* thermal_of(const ProblemTables& tables) {
    if constexpr (std::is_same_v<T, float>) {
        return nullptr;
    } else {
        return tables.thermal.get();
    }
}

// Class v's rows of the float32 drive table in T; none in float64 (its thermal populations).
template <class T> const T* table_of(const CudaSlab& s, const ProblemTables& tables, int64_t v) {
    if constexpr (std::is_same_v<T, float>) {
        return tables.drive.get() + v * s.n_nodes * s.n_ground;
    } else {
        return nullptr;
    }
}

// chi of the deviation into chi, host or device memory.
void read_chi(const CudaSlab& s, cudaStream_t stream, const ProblemTables& tables,
              const double* deviation, double* chi) {
    const int64_t count = PARTS * s.window_x * s.window_y;
    Device<double> device_chi = device<double>(count);
    chi_readout(s, stream, {tables.thermal.get(), tables.readout.get(), tables.trace.get()},
                deviation, device_chi.get());
    check(
        cudaMemcpyAsync(chi, device_chi.get(), count * sizeof(double), cudaMemcpyDefault, stream));
    check(cudaStreamSynchronize(stream));
}

// Every class in T; returns whether every class meets the tolerance (always, but for AK_MIXED).
template <class T>
bool solve_classes(CudaSlab& s, const ak_context& ctx, const ak_slab_problem& p,
                   const ProblemTables& tables, StageClock& clock, const double* initial,
                   double* deviation, ak_slab_report& report) {
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    const int64_t n = s.n_ground * s.pixels;
    const int64_t restart = p.restart; // int64 before the arithmetic below
    Device<T> vectors = device<T>((restart + 1 + EXTRA_VECTORS<T>)*n);
    Sweeps sweeps(restart, blocks(s.box_x * s.box_y));
    T* basis = vectors.get();
    T* y = basis + (restart + 1) * n;
    T* stored = y + n;
    T* rhs = std::is_same_v<T, float> ? stored + n : nullptr;
    const double* wide_thermal = ctx.precision == AK_MIXED ? tables.thermal.get() : nullptr;
    const std::optional<double> margin =
        device_margin(wide_thermal != nullptr && options().certify == 0, p.tolerance);
    bool met = true;
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        double* delta = deviation + v * n;
        T* x = nullptr;
        if constexpr (std::is_same_v<T, double>) {
            x = delta;
        } else {
            x = stored;
        }
        Krylov<T> kr{s,
                     stream,
                     clock,
                     sweeps,
                     v,
                     n,
                     p.restart,
                     basis,
                     thermal_of<T>(tables),
                     table_of<T>(s, tables, v),
                     nullptr,
                     y,
                     stored,
                     x,
                     delta,
                     std::vector<double>(static_cast<std::size_t>(restart) + 1),
                     report.stage_ms};
        const ClassResult result =
            solve_class(kr, p, initial != nullptr ? initial + v * n : nullptr, report.tau,
                        wide_thermal, rhs, margin);
        report.residual = worst(report.residual, result.residual);
        met = met && result.met;
        report.checked_classes += result.checked ? 1 : 0;
        report.operator_calls += kr.calls;
        report.formed_classes += kr.formed ? 1 : 0;
        report.sweep_bytes += kr.moved * n * static_cast<int64_t>(sizeof(T));
    }
    return met;
}

// Every class, then chi; the slab's lock is held.
ak_status solve(CudaSlab& s, const ak_context& ctx, const ak_slab_problem& p, const double* initial,
                double* deviation, double* chi, ak_slab_report& report) {
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    StageClock clock(stream);
    clock.mark(STAGE_SETUP);
    const ProblemTables tables(s, p, stream);
    report.tau = dwell_time(s, stream, tables.intensity.get());
    prepare(s, ctx, report.tau, tables.intensity.get());
    const bool met =
        ctx.precision == AK_F64
            ? solve_classes<double>(s, ctx, p, tables, clock, initial, deviation, report)
            : solve_classes<float>(s, ctx, p, tables, clock, initial, deviation, report);
    clock.mark(STAGE_READOUT);
    read_chi(s, stream, tables, deviation, chi);
    clock.mark(STAGE_END);
    clock.add_to(report.stage_ms);
    return met ? AK_OK : AK_E_CONVERGE;
}

} // namespace

extern "C" AK_EXPORT ak_status ak_cuda_configure(const ak_cuda_options* options) {
    if (options == nullptr) {
        return AK_E_ARG;
    } else if (options->certify != 0 && options->certify != 1) {
        return AK_E_SHAPE;
    } else {
        std::lock_guard<std::mutex> lock(g_options_lock);
        g_options = *options;
        return AK_OK;
    }
}

extern "C" AK_EXPORT ak_status ak_slab_solve(ak_slab slab, const ak_context* ctx,
                                             const ak_slab_problem* problem, const double* initial,
                                             double* deviation, double* chi,
                                             ak_slab_report* report) {
    try {
        const std::shared_ptr<CudaSlab> found = find_slab(slab);
        if (found == nullptr) {
            return AK_E_PLAN;
        }
        const ak_status context = check_device_context(ctx, true);
        if (context != AK_OK) {
            return context;
        }
        const ak_status checked = check_problem(problem, initial, deviation, chi, report);
        if (checked != AK_OK) {
            return checked;
        }
        *report = ak_slab_report{};
        std::lock_guard<std::mutex> hold(found->busy);
        return solve(*found, *ctx, *problem, initial, deviation, chi, *report);
    } catch (const Failure& failure) {
        return failure.status;
    } catch (...) { // std::bad_alloc, or a pool thread that cannot start
        return AK_E_MEMORY;
    }
}
