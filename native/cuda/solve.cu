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
// float64. AK_MIXED then certifies each class: one float64 true residual of delta, and while it
// misses the tolerance (at most MAX_CORRECTIONS times) a cold float32 GMRES of A M y_c = r to the
// same absolute tolerance (no lower than STOP_FLOOR of r), delta += M y_c. A class still above it
// fails the solve (AK_E_CONVERGE).
#include <algorithm>
#include <cmath>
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
// report->stage_ms: the AK_SLAB_STAGES operator passes, then sweeps, setup and readout (backend.h).
constexpr int STAGE_SWEEPS = AK_SLAB_STAGES;
static_assert(STAGE_SETUP == STAGE_SWEEPS + 1, "stage_ms layout of ak_slab_report");
constexpr int STAGE_READOUT = STAGE_SETUP + 1;
constexpr int STAGE_END = STAGE_READOUT + 1; // closes the last stage; never accumulated
static_assert(STAGE_END == AK_SLAB_SOLVE_STAGES, "stage_ms layout of ak_slab_report");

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
    const T* thermal; // [g] on the device; null: no drive (a correction)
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
    const ResidualTerms<T, T> terms{kr.thermal, kr.rhs, false, y != nullptr};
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
    const ResidualTerms<double, float> terms{thermal, nullptr, true, false};
    return true_residual<double, float>(kr.s, kr.stream, kr.clock, kr.sweeps, kr.v, terms, kr.delta,
                                        nullptr, rhs);
}

// The outcome of one class: its residual relative to tau |m (S - S0) p_th| (0 for a zero drive),
// and whether AK_MIXED certified it.
struct ClassResult {
    double residual;
    bool certified;
};

// GMRES for one class, as the CPU's: b - A M y from the operator, or formed from the last cycle's
// basis when that met the tolerance. For float, delta = M y in float64, then with `wide_thermal`
// (AK_MIXED) the float64 residual and its corrections; a drive that rounds to 0 in float32 is
// then judged, and solved, from its float64 residual.
template <class T>
ClassResult solve_class(Krylov<T>& kr, const ak_slab_problem& problem, const double* initial,
                        double tau, const double* wide_thermal, T* rhs) {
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
            return {0.0, true};
        } else {
            // AK_MIXED: delta = 0 goes to the float64 residual below
        }
    }
    const double atol = std::max(problem.tolerance, STOP_FLOOR<T>) * reference;
    const double r_norm = reference == 0.0 ? 0.0 : gmres(kr, problem, first.norm, atol);
    if constexpr (std::is_same_v<T, double>) {
        return {r_norm / reference, true};
    } else {
        if (reference != 0.0) {
            apply_preconditioner<float>(kr.s, kr.stream, kr.v, kr.y, kr.delta, false);
        } else {
            // delta = 0 already
        }
        if (wide_thermal == nullptr) { // AK_F32: the float32 GMRES's own residual
            return {r_norm / reference, true};
        } else {
            // certify below
        }
        const Residual verdict = certify(kr, wide_thermal, rhs);
        double wide_norm = verdict.norm;
        const double wide_reference = tau * verdict.drive;
        if (wide_reference == 0.0) { // no drive in float64 either: delta = 0 is the solution
            return {0.0, true};
        } else {
            // judged against the float64 reference below
        }
        const double wide_atol = problem.tolerance * wide_reference;
        for (int pass = 0; pass < MAX_CORRECTIONS && wide_norm > wide_atol; ++pass) {
            Krylov<float> fix = kr; // a cold GMRES of A M y_c = r, no drive, r0 = r
            fix.thermal = nullptr;
            fix.rhs = rhs;
            fix.formed = false;
            check(cudaMemsetAsync(fix.y, 0, bytes, fix.stream));
            check(
                cudaMemcpyAsync(column(fix, 0), rhs, bytes, cudaMemcpyDeviceToDevice, fix.stream));
            gmres(fix, problem, wide_norm, std::max(wide_atol, STOP_FLOOR<float> * wide_norm));
            apply_preconditioner<float>(fix.s, fix.stream, fix.v, fix.y, fix.delta, true);
            kr.calls = fix.calls;
            kr.moved = fix.moved;
            kr.formed = fix.formed;
            wide_norm = certify(kr, wide_thermal, rhs).norm;
        }
        return {wide_norm / wide_reference, !(wide_norm > wide_atol)};
    }
}

// The problem's host arrays the kernels read, on the device; thermal in both precisions.
struct ProblemTables {
    Device<double> intensity, thermal, readout, trace;
    Device<float> narrow_thermal;
    ProblemTables(const CudaSlab& s, const ak_slab_problem& p, cudaStream_t stream)
        : intensity(device_copy(p.intensity, s.window_x * s.window_y, stream)),
          thermal(device_copy(p.thermal, s.n_ground, stream)),
          readout(device_copy(p.readout, PARTS * s.n_nodes * s.n_velocity * s.n_ground, stream)),
          trace(device_copy(p.trace, s.n_nodes * s.n_velocity * s.n_ground, stream)),
          narrow_thermal(device_copy(std::vector<float>(p.thermal, p.thermal + s.n_ground).data(),
                                     s.n_ground, stream)) {}
};

// The device thermal populations in T.
template <class T> const T* thermal_of(const ProblemTables& tables) {
    if constexpr (std::is_same_v<T, float>) {
        return tables.narrow_thermal.get();
    } else {
        return tables.thermal.get();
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

// Every class in T; returns whether every class is certified (always, but for AK_MIXED).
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
    bool certified = true;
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
                     nullptr,
                     y,
                     stored,
                     x,
                     delta,
                     std::vector<double>(static_cast<std::size_t>(restart) + 1),
                     report.stage_ms};
        const ClassResult result = solve_class(
            kr, p, initial != nullptr ? initial + v * n : nullptr, report.tau, wide_thermal, rhs);
        report.residual = worst(report.residual, result.residual);
        certified = certified && result.certified;
        report.operator_calls += kr.calls;
        report.formed_classes += kr.formed ? 1 : 0;
        report.sweep_bytes += kr.moved * n * static_cast<int64_t>(sizeof(T));
    }
    return certified;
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
    const bool certified =
        ctx.precision == AK_F64
            ? solve_classes<double>(s, ctx, p, tables, clock, initial, deviation, report)
            : solve_classes<float>(s, ctx, p, tables, clock, initial, deviation, report);
    clock.mark(STAGE_READOUT);
    read_chi(s, stream, tables, deviation, chi);
    clock.mark(STAGE_END);
    clock.add_to(report.stage_ms);
    return certified ? AK_OK : AK_E_CONVERGE;
}

} // namespace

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
