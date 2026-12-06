// Tier-2 plane slab solve on the GPU (ak_slab_solve of alkalichi/cuda.h): per velocity class,
// right-preconditioned restarted GMRES with the semantics of the CPU solver
// (native/cpu/slab_solve.cpp, jax.scipy.sparse.linalg.gmres): the vectors and their sweeps on the
// device, the control on the host (native/cpu/gmres_control.h gmres_class, as the Metal solve). The
// basis is kept unnormalised, V_i = scale_i U_i: the operator takes scale_i, the dots and the
// updates take it in their coefficients, so no sweep rescales a vector. As on the CPU, a cycle
// whose estimate meets the tolerance forms its residual from its basis; if that meets it too, the
// class ends with delta = M y and no operator call, else the operator recomputes the true residual.
// Every true residual b - A M y is one convolution of the drive plus the pump of M y
// (true_residual): b is never formed, and the stopping reference tau |m (S - S0) p_th| comes from
// the drive it forms. With two intensity axes every table is read bilinearly per pixel and tau is
// the dwell time of the drive strength (prepare_solve), as on the CPU.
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
#include "gmres_control.h"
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
// measured with cuFFT); AK_MIXED reaches a smaller tolerance through its corrections.
template <class T> constexpr double STOP_FLOOR = std::is_same_v<T, float> ? 1e-6 : 0.0;
// The device margin, a bound on |r32 - r64|, r32 the float32 GMRES's last residual of an AK_MIXED
// class (formed from its basis or by the float32 operator) and r64 the float64 true residual of
// the delta it returns, both relative to tau |m (S - S0) p_th|: a class with r32 + DEVICE_MARGIN
// <= tolerance is accepted without the float64 residual and reports r32 + DEVICE_MARGIN.
// Measured, not rigorous, with the drive formed from float64 differences (drive_table), on
// RTX 3050, cuFFT 12.3, tolerance 1e-5: 1e-6 was set at g = 5 ground states (max |r32 - r64|
// 1.96e-7 over 11250 classes); at g = 10, 19 classes, one- and two-beam, 64^2 and 256^2, beam
// powers x1 to x1e-5, cold + 4 march slabs (2280 classes), max (r64 - r32) is 1.51e-6, above
// 1e-6 (5 classes accepted with r64 up to 1.0175e-5), and with 2e-6 it is 1.51e-6, 1.32 times
// under it, no accepted class above the tolerance (max r64 9.21e-6); the gap is 1.2e-7 to 4e-7
// at the owner's powers and 1.2e-6 to 1.64e-6 from x1e-2 down (benchmarks/profiles/
// 2026-12-05-chi-maps.md, "Device margin at g = 10").
// Same value as native/metal/solve.cpp DEVICE_MARGIN, measured apart (another FFT, another
// summation order).
constexpr double DEVICE_MARGIN = 2e-6;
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

// One class's GMRES in T: the slab, the stream, the vectors and the counters; the device side of
// gmres_class (native/cpu/gmres_control.h, as native/metal/solve.cpp DeviceClass). U_0 holds the
// residual its caller formed (true_residual_of, or a correction's right-hand side) and r0 its
// norm, which start returns. A formed residual also gives delta = M y for double; float widens y
// after the GMRES (solve_class).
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
    double* stage_ms; // report->stage_ms
    double r0 = 0.0;  // |U_0| as the caller formed it
    int64_t calls = 0;
    int64_t moved = 0;   // vectors of n reals read or written by the sweeps
    bool formed = false; // the class ended on its formed residual

    T* column(int64_t i) const { return basis + i * n; }

    // U_0 = A M from - b (gmres_control.h's sign) and x = M from; from null: U_0 = b, timed as
    // setup and not counted as a call.
    Residual true_residual_of(const T* from) {
        const bool call = from != nullptr;
        calls += call ? 1 : 0;
        const ResidualTerms<T, T> terms{thermal, table, rhs, false, call, call};
        return true_residual<T, T>(s, stream, clock, sweeps, v, terms, from, x, column(0));
    }

    double start(bool) const { return r0; }

    void zero_delta() {
        check(cudaMemsetAsync(delta, 0, static_cast<std::size_t>(n) * sizeof(double), stream));
    }

    GmresStep step(int64_t k, double* scale, double* h) {
        const int64_t count = k + 1;
        T* w = column(count);
        apply_operator<T>(s, stream, clock, v, column(k), scale[k], stored, w);
        ++calls;
        clock.mark(STAGE_SWEEPS);
        dots(sweeps, stream, basis, count, n, w, h);
        moved += dots_moved(count);
        std::vector<double> c(static_cast<std::size_t>(count));
        for (int64_t i = 0; i < count; ++i) {
            h[i] *= scale[i];
            c[static_cast<std::size_t>(i)] = h[i] * scale[i];
        }
        const double before = std::sqrt(h[count]);
        clock.mark(STAGE_SWEEPS);
        moved += update_moved(count);
        const double after = update(sweeps, stream, basis, count, n, c.data(), w);
        clock.add_to(stage_ms); // the stream is idle: recycle the events of this iteration
        return {before, after};
    }

    // `form`: the formed residual's coefficients, or null.
    std::optional<double> finish(int64_t count, const double* correct, const double* form) {
        clock.mark(STAGE_SWEEPS);
        update(sweeps, stream, basis, count, n, correct, y);
        moved += update_moved(count);
        if (form == nullptr) {
            return std::nullopt;
        }
        check(cudaMemsetAsync(stored, 0, static_cast<std::size_t>(n) * sizeof(T), stream));
        moved += 1 + update_moved(count + 1);
        const double norm = update(sweeps, stream, basis, count + 1, n, form, stored);
        if constexpr (std::is_same_v<T, double>) {
            apply_preconditioner<double>(s, stream, v, y, delta, false);
            moved += 2;
        }
        return norm;
    }

    double residual() { return true_residual_of(y).norm; }
};

// r = b - A delta in float64 (one convolution, timed as setup, not an operator call), written
// in float32 as the next correction's right-hand side.
Residual certify(Krylov<float>& kr, const double* thermal, float* rhs) {
    const ResidualTerms<double, float> terms{thermal, nullptr, nullptr, true, false, false};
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

// The bound residual + margin of a class the float32 GMRES left at `residual` (relative to
// `reference`), when it is at most the tolerance (tested on the sum itself: what is reported is
// what was tested); none without a margin, for a drive that is 0 in float32 (a residual relative
// to nothing) or for a NaN: the float64 residual decides.
std::optional<double> device_bound(double residual, double reference, std::optional<double> margin,
                                   double tolerance) {
    if (!margin.has_value() || reference == 0.0) {
        return std::nullopt;
    } else {
        const double bound = residual + *margin;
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
    }
    const double wide_atol = problem.tolerance * wide_reference;
    for (int pass = 0; pass < MAX_CORRECTIONS && wide_norm > wide_atol; ++pass) {
        Krylov<float> fix = kr; // a cold GMRES of A M y_c = r, no drive, U_0 = r
        fix.thermal = nullptr;
        fix.table = nullptr;
        fix.rhs = rhs;
        fix.r0 = wide_norm;
        check(cudaMemsetAsync(fix.y, 0, bytes, fix.stream));
        check(cudaMemcpyAsync(fix.column(0), rhs, bytes, cudaMemcpyDeviceToDevice, fix.stream));
        const GmresResult fixed = // reference 1: an absolute tolerance
            gmres_class(fix, std::max(wide_atol, STOP_FLOOR<float> * wide_norm), 1.0, fix.restart,
                        problem.max_restarts, false);
        apply_preconditioner<float>(fix.s, fix.stream, fix.v, fix.y, fix.delta, true);
        kr.calls = fix.calls;
        kr.moved = fix.moved;
        kr.formed = fixed.formed;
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
    const Residual first = kr.true_residual_of(initial != nullptr ? kr.y : nullptr);
    kr.r0 = first.norm;
    const double reference = tau * first.drive; // the deviation the drive builds in tau
    const double aim = problem.tolerance - margin.value_or(0.0);
    const GmresResult result = gmres_class(kr, std::max(aim, STOP_FLOOR<T>), reference, kr.restart,
                                           problem.max_restarts, initial != nullptr);
    kr.formed = result.formed;
    if constexpr (std::is_same_v<T, double>) {
        return {result.residual, true, false};
    } else {
        if (reference != 0.0) {
            apply_preconditioner<float>(kr.s, kr.stream, kr.v, kr.y, kr.delta, false);
        }
        if (wide_thermal == nullptr) { // AK_F32: the float32 GMRES's own residual
            return {result.residual, true, false};
        }
        const std::optional<double> bound =
            device_bound(result.residual, reference, margin, problem.tolerance);
        if (bound.has_value()) {
            return {*bound, true, false};
        } else {
            return certified_class(kr, problem, tau, wide_thermal, rhs);
        }
    }
}

// The float32 drive table of the problem's thermal populations (drive_table).
std::vector<float> drive_table_of(const CudaSlab& s, const double* thermal) {
    std::vector<float> table(
        static_cast<std::size_t>(s.n_velocity * s.n_nodes * s.n_defect * s.n_ground));
    drive_table(s, thermal, table.data());
    return table;
}

// Entries of one trace table, [n_nodes][n_defect][V][g] (a readout table has twice as many reals).
int64_t table_size(const CudaSlab& s) { return s.n_nodes * s.n_defect * s.n_velocity * s.n_ground; }

// The problem's host arrays the kernels read, on the device; the float32 drive as its table.
struct ProblemTables {
    Device<double> intensity, thermal, readout, trace; // readout: n_readouts tables
    Device<float> drive;                               // [V][n_nodes][n_defect][g] drive_table
    ProblemTables(const CudaSlab& s, const ak_slab_problem& p, cudaStream_t stream)
        : intensity(
              device_copy(p.intensity, (s.n_defect > 1 ? 2 : 1) * s.window_x * s.window_y, stream)),
          thermal(device_copy(p.thermal, s.n_ground, stream)),
          readout(device_copy(p.readout, AK_COMPLEX_PARTS * p.n_readouts * table_size(s), stream)),
          trace(device_copy(p.trace, table_size(s), stream)),
          drive(device_copy(drive_table_of(s, p.thermal).data(), table_size(s), stream)) {}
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
        return tables.drive.get() + v * s.n_nodes * s.n_defect * s.n_ground;
    } else {
        return nullptr;
    }
}

// chi [n_readouts][Wx][Wy] of the deviation into chi, host or device memory: one readout per table
// (as native/cpu/slab_solve.cpp solve).
void read_chi(const CudaSlab& s, cudaStream_t stream, const ProblemTables& tables,
              int64_t n_readouts, const double* deviation, double* chi) {
    const int64_t window = AK_COMPLEX_PARTS * s.window_x * s.window_y; // reals of one chi map
    const int64_t count = n_readouts * window;
    Device<double> device_chi = device<double>(count);
    for (int64_t r = 0; r < n_readouts; ++r) {
        const double* readout = tables.readout.get() + AK_COMPLEX_PARTS * r * table_size(s);
        chi_readout(s, stream, {tables.thermal.get(), readout, tables.trace.get()}, deviation,
                    device_chi.get() + r * window);
    }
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

// tau, then the prepared slab: tau of the intensity, or with two axes of the drive strength, which
// needs the window's interpolation first (as native/cpu/slab_solve.cpp solve).
double prepare_solve(CudaSlab& s, const ak_context& ctx, const ProblemTables& tables) {
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    if (s.n_defect > 1) {
        lookup_nodes(s, stream, tables.intensity.get());
        const Device<double> strength = device<double>(s.window_x * s.window_y);
        drive_strength(s, stream, tables.thermal.get(), strength.get());
        const double tau = dwell_time(s, stream, strength.get());
        finish_prepare(s, ctx, tau);
        return tau;
    } else {
        const double tau = dwell_time(s, stream, tables.intensity.get());
        prepare(s, ctx, tau, tables.intensity.get());
        return tau;
    }
}

// Every class, then chi; the slab's lock is held.
ak_status solve(CudaSlab& s, const ak_context& ctx, const ak_slab_problem& p, const double* initial,
                double* deviation, double* chi, ak_slab_report& report) {
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    StageClock clock(stream);
    clock.mark(STAGE_SETUP);
    const ProblemTables tables(s, p, stream);
    report.tau = prepare_solve(s, ctx, tables);
    const bool met =
        ctx.precision == AK_F64
            ? solve_classes<double>(s, ctx, p, tables, clock, initial, deviation, report)
            : solve_classes<float>(s, ctx, p, tables, clock, initial, deviation, report);
    clock.mark(STAGE_READOUT);
    read_chi(s, stream, tables, p.n_readouts, deviation, chi);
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
        const ak_status checked = check_problem(problem, initial, deviation, chi, report, true);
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
