// Tier-2 slab solve on the GPU (ak_slab_solve of alkalichi/cuda.h): per velocity class,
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
// float64. Every drive interpolates D_k = (S_k - S0) p_th formed in float64 (drive_table, narrowed
// for float32), so that S ~ S0 (a weak beam) does not cancel. AK_MIXED accepts a class on the
// device when its float32 GMRES's last residual (formed from the basis, or by the float32 operator)
// plus DEVICE_MARGIN meets the tolerance, its GMRES aiming DEVICE_MARGIN below it; any other class
// (a drive that is 0 in float32 included) gets one float64 true residual r of delta, and while it
// misses the tolerance (at most MAX_CORRECTIONS times) a cold float32 GMRES of A M e = r / |r|,
// delta += |r| M e, accepted on the device by correction_bound or else judged by the float64
// residual of the corrected delta. Where the device accepts (no ak_cuda_options.certify) and the
// tolerance would aim the GMRES below STOP_FLOOR there is no float32 drive solve: the class's
// start, formed in float64 (0 for a cold class), gets the float64 residual and at most
// 1 + MAX_CORRECTIONS corrections. A class still above the tolerance fails
// the solve (AK_E_CONVERGE). Each class's float32 problem is divided by its drive_scale
// (narrow_classes): drive, warm start and a correction's r over it, delta = drive_scale M y, so
// that no float32 square underflows.
//
// A plane slab starts each class from those solved before it (class_starts.h).
//
// A radial slab (a HODLR convolution) runs every class at once on the device (radial.h): float32
// GMRES, float64 under AK_F64, every class checked in float64 and corrected, no margin.
#include <algorithm>
#include <cmath>
#include <functional>
#include <mutex>
#include <optional>
#include <type_traits>
#include <vector>

#include "alkalichi/cuda.h"
#include "checks.h"
#include "export.h"
#include "gmres_control.h"
#include "pool.h"
#include "radial.h"
#include "slab.h"
#include "sweeps.h"

namespace {

// Basis vectors aside: y and M y; the float32 solve adds the corrections' right-hand side.
template <class T> constexpr int64_t EXTRA_VECTORS = std::is_same_v<T, float> ? 3 : 2;
// Least relative residual the GMRES is asked for: GMRES_FLOAT_FLOOR in float32, none in float64;
// AK_MIXED reaches a smaller tolerance through its corrections.
template <class T> constexpr double STOP_FLOOR = std::is_same_v<T, float> ? GMRES_FLOAT_FLOOR : 0.0;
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
// norm, which start returns; start(false) after a warm one forms the cold start. A formed residual
// also gives delta = M y for double; float widens y after the GMRES (solve_class).
template <class T> struct Krylov {
    const CudaSlab& s;
    cudaStream_t stream;
    StageClock& clock;
    Sweeps& sweeps;
    int64_t v;
    int64_t n;
    int32_t restart;
    T* basis; // [restart + 1][n] U_i
    const T*
        table; // [n_nodes][n_defect][g] D_k of class v (drive_table); null: no drive (a correction)
    const T* rhs; // [n] a correction's right-hand side, or null
    T* y;
    T* stored; // M y of the operator calls; the formed residual
    T* x;      // M y of a true residual: delta for double, stored for float
    double* delta;
    double* stage_ms;  // report->stage_ms
    double r0 = 0.0;   // |U_0| as the caller formed it
    bool warm = false; // U_0 is a warm start's residual
    int64_t calls = 0;
    int64_t moved = 0;   // vectors of n reals read or written by the sweeps
    bool formed = false; // the class ended on its formed residual

    T* column(int64_t i) const { return basis + i * n; }

    // U_0 = A M from - b (gmres_control.h's sign) and x = M from; from null: U_0 = b, timed as
    // setup and not counted as a call.
    Residual true_residual_of(const T* from) {
        const bool call = from != nullptr;
        calls += call ? 1 : 0;
        const ResidualTerms<T, T> terms{table, rhs, false, call, call};
        return true_residual<T, T>(s, stream, clock, sweeps, v, terms, from, x, column(0));
    }

    // y = 0 and U_0 = b, x = M 0.
    Residual cold_residual() {
        const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(T);
        check(cudaMemsetAsync(y, 0, bytes, stream));
        check(cudaMemsetAsync(x, 0, bytes, stream));
        return true_residual_of(nullptr);
    }

    double start(bool from_warm) {
        if (warm && !from_warm) { // gmres_class drops the warm start
            r0 = cold_residual().norm;
            warm = false;
        }
        return r0;
    }

    void zero_delta() {
        check(cudaMemsetAsync(delta, 0, static_cast<std::size_t>(n) * sizeof(double), stream));
    }

    GmresStep step(int64_t k, double* scale, double* h) {
        const int64_t count = k + 1;
        T* w = column(count);
        std::vector<double> squares(static_cast<std::size_t>(count));
        std::transform(scale, scale + count, squares.begin(), [](double a) { return a * a; });
        apply_operator<T>(s, stream, clock, v, column(k), scale[k], stored, w);
        ++calls;
        clock.mark(STAGE_SWEEPS);
        const double after = orthogonalise(sweeps, stream, basis, count, n, squares.data(), w, h);
        moved += dots_moved(count) + update_moved(count);
        std::transform(h, h + count, scale, h, std::multiplies<>());
        clock.add_to(stage_ms); // the stream is idle: recycle the events of this iteration
        return {std::sqrt(h[count]), after};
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
            apply_preconditioner<double>(s, stream, sweeps, v, y, 1.0, delta, false);
            moved += 2;
        }
        return norm;
    }

    double residual() { return true_residual_of(y).norm; }
};

// The factor class v's drive table in T (table_of) is divided by: drive_scale for float32, 1
// for float64.
template <class T> double table_unit(const CudaSlab& s, int64_t v) {
    if constexpr (std::is_same_v<T, float>) {
        return s.drive_scale[static_cast<std::size_t>(v)];
    } else {
        return 1.0;
    }
}

// r = b - A delta in float64 (one convolution, timed as setup, not an operator call), written
// in float32 over `unit` as the next correction's right-hand side.
Residual certify(Krylov<float>& kr, const double* wide_table, double unit, float* rhs) {
    const ResidualTerms<double, float> terms{wide_table, nullptr, true, false, false, unit};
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

// One float32 correction of an AK_MIXED class's delta from its float64 residual r (|r| = r_norm,
// r over the class's table_unit in rhs): a cold GMRES of A M e = r / |r|, delta += |r| M e. The
// bound on the corrected delta's residual when the device accepts it (correction_bound).
std::optional<double> correct_class(Krylov<float>& kr, const ak_slab_problem& problem,
                                    double r_norm, double reference, const float* rhs,
                                    bool accepts) {
    const std::size_t bytes = static_cast<std::size_t>(kr.n) * sizeof(float);
    const double unit = table_unit<float>(kr.s, kr.v);
    Krylov<float> fix = kr; // A M y_c = r / unit, no drive, U_0 = r / unit
    fix.table = nullptr;
    fix.rhs = rhs;
    fix.r0 = r_norm / unit;
    fix.warm = false;
    check(cudaMemsetAsync(fix.y, 0, bytes, fix.stream));
    check(cudaMemcpyAsync(fix.column(0), rhs, bytes, cudaMemcpyDeviceToDevice, fix.stream));
    const double aim =
        CORRECTION_AIM * problem.tolerance * reference / r_norm - (accepts ? DEVICE_MARGIN : 0.0);
    const GmresResult fixed = gmres_class(fix, std::max(aim, STOP_FLOOR<float>), fix.r0,
                                          fix.restart, problem.max_restarts, false);
    const double size = apply_preconditioner<float>(fix.s, fix.stream, fix.sweeps, fix.v, fix.y,
                                                    unit, fix.delta, true) /
                        r_norm; // |M e|
    kr.calls = fix.calls;
    kr.moved = fix.moved;
    kr.formed = fixed.formed;
    return correction_bound(fixed.residual, size, r_norm, reference, accepts, problem.tolerance);
}

// An AK_MIXED class from the float64 delta in kr.delta: its float64 residual r, then at most
// `passes` float32 corrections (correct_class), each accepted on the device (with `accepts`) or
// judged by the float64 residual of the corrected delta. With `warm`, a start worse than none (|r|
// above the reference) is dropped for delta = 0; a NaN one is kept, and reported.
ClassResult corrected_class(Krylov<float>& kr, const ak_slab_problem& problem, double tau,
                            const double* wide_table, float* rhs, bool accepts, int32_t passes,
                            bool warm) {
    const double unit = table_unit<float>(kr.s, kr.v);
    Residual verdict = certify(kr, wide_table, unit, rhs);
    const double reference = tau * verdict.drive;
    if (reference == 0.0) { // no drive in float64 either: delta = 0 is the solution
        kr.zero_delta();
        return {0.0, true, true};
    }
    if (warm && verdict.norm > reference) { // a start worse than none
        kr.zero_delta();
        verdict = certify(kr, wide_table, unit, rhs);
    }
    for (int32_t pass = 0; pass < passes && verdict.norm > problem.tolerance * reference; ++pass) {
        const std::optional<double> bound =
            correct_class(kr, problem, verdict.norm, reference, rhs, accepts);
        if (bound.has_value()) {
            return {*bound, true, true};
        }
        verdict = certify(kr, wide_table, unit, rhs);
    }
    // a NaN counts as met: the reported residual is NaN, which the caller raises
    return {verdict.norm / reference, !(verdict.norm > problem.tolerance * reference), true};
}

// GMRES for one class, as the CPU's: b - A M y from the operator, or formed from the last cycle's
// basis when that met the tolerance. For float, delta = M y in float64; then with `wide_table`
// (AK_MIXED) the class is accepted on the device (with a `margin`, device_margin, the GMRES
// aiming that margin below the tolerance) or corrected from its float64 residual
// (corrected_class), which also judges, and solves, a drive that is 0 in float32.
template <class T>
ClassResult solve_class(Krylov<T>& kr, const ak_slab_problem& problem, const T* initial, double tau,
                        const double* wide_table, T* rhs, std::optional<double> margin) {
    if (initial != nullptr) {
        kr.clock.mark(STAGE_SETUP);
        warm_start<T>(kr.s, kr.stream, kr.v, tau, initial, table_unit<T>(kr.s, kr.v), kr.y);
    }
    const Residual first = initial != nullptr ? kr.true_residual_of(kr.y) : kr.cold_residual();
    kr.r0 = first.norm;
    kr.warm = initial != nullptr;
    const double reference = tau * first.drive; // the deviation the drive builds in tau
    const double aim = problem.tolerance - margin.value_or(0.0);
    const GmresResult result = gmres_class(kr, std::max(aim, STOP_FLOOR<T>), reference, kr.restart,
                                           problem.max_restarts, initial != nullptr);
    kr.formed = result.formed;
    if constexpr (std::is_same_v<T, double>) {
        return {result.residual, true, false};
    } else {
        if (reference != 0.0) {
            apply_preconditioner<float>(kr.s, kr.stream, kr.sweeps, kr.v, kr.y,
                                        table_unit<float>(kr.s, kr.v), kr.delta, false);
        }
        if (wide_table == nullptr) { // AK_F32: the float32 GMRES's own residual
            return {result.residual, true, false};
        }
        const std::optional<double> bound =
            device_bound(result.residual, reference, margin.has_value(), problem.tolerance);
        if (bound.has_value()) {
            return {*bound, true, false};
        } else {
            return corrected_class(kr, problem, tau, wide_table, rhs, margin.has_value(),
                                   MAX_CORRECTIONS, true);
        }
    }
}

// Entries of one trace table, [n_nodes][n_defect][V][n_table] (a readout table has twice as many
// reals).
int64_t table_size(const CudaSlab& s) { return s.n_nodes * s.n_defect * s.n_velocity * s.n_table; }

// Whether src is device or managed memory.
bool on_gpu(const double* src) {
    cudaPointerAttributes attributes{};
    check(cudaPointerGetAttributes(&attributes, src));
    return attributes.type == cudaMemoryTypeDevice || attributes.type == cudaMemoryTypeManaged;
}

// The nodes the readout reads: the window's (s.window), and with AK_DEFECT_WEIGHTS every term of
// its nodes, the slope terms too (window_nodes lists the base terms alone).
std::vector<int64_t> readout_nodes(const CudaSlab& s) {
    if (s.weights) {
        std::vector<int64_t> nodes;
        for (const int64_t k : s.window) {
            if (k % s.n_defect == 0) {
                for (int64_t term = 0; term < s.n_defect; ++term) {
                    nodes.push_back(k + term);
                }
            }
        }
        return nodes;
    } else {
        return s.window;
    }
}

// The table [n_nodes n_defect][block] at src as the readout reads it: src itself on the GPU, else
// its rows at `nodes` (readout_nodes) in `copy`, a device table of the whole shape (allocated on
// first use).
const double* window_table(const CudaSlab& s, cudaStream_t stream, const double* src, int64_t block,
                           const std::vector<int64_t>& nodes, int32_t threads,
                           Device<double>& copy) {
    if (on_gpu(src)) {
        return src;
    } else {
        if (copy == nullptr) {
            copy = device<double>(s.n_nodes * s.n_defect * block);
        }
        scatter_rows(s, packed_rows(s, src, 1, block, nodes, threads), block, nodes, copy.get(),
                     nullptr, stream);
        return copy.get();
    }
}

// The problem's arrays the solve reads, on the device (read_chi takes readout and trace).
struct ProblemTables {
    Device<double> intensity, thermal;
    ProblemTables(const CudaSlab& s, const ak_slab_problem& p, cudaStream_t stream)
        : intensity(device_copy(p.intensity, intensity_axes(s) * s.window_x * s.window_y, stream)),
          thermal(device_copy(p.thermal, s.n_table, stream)) {}
};

// `table` on the device in float64 as s.wide_drive, and room for its float32 rows (narrow_classes).
void store_drives(CudaSlab& s, const std::vector<double>& table, cudaStream_t stream) {
    s.wide_drive = device_copy(table.data(), std::ssize(table), stream);
    s.drive = device<float>(std::ssize(table));
}

// The slab's drive_table at p_th thermal (host), formed and stored again only when p_th differs
// from the last solve's (as native/cpu/slab_tables.cpp slab_drives); a reduced slab's own drive.
void upload_drives(CudaSlab& s, const double* thermal, cudaStream_t stream) {
    if (s.reduced.n_levels > 0) {
        if (s.wide_drive == nullptr) {
            store_drives(s, s.reduced.drive, stream);
        }
    } else if (!std::equal(s.drives_thermal.begin(), s.drives_thermal.end(), thermal) ||
               s.drives_thermal.empty()) {
        s.drives_thermal.clear();
        store_drives(s, drive_table(s, thermal), stream);
        s.drives_thermal.assign(thermal, thermal + s.n_ground);
    }
}

// Class v's rows of the drive table in T: float64's, or narrowed to float32 over table_unit
// (narrow_classes).
template <class T> const T* table_of(const CudaSlab& s, int64_t v) {
    const int64_t rows = v * s.n_nodes * s.n_defect * s.n_ground;
    if constexpr (std::is_same_v<T, float>) {
        return s.drive.get() + rows;
    } else {
        return s.wide_drive.get() + rows;
    }
}

// chi [n_readouts][Wx][Wy] of a slab of listed nodes on the device, READOUTS_PER_PASS readouts a
// pass over the pixels (as native/cpu/slab_solve.cpp read_chi).
void read_listed(const CudaSlab& s, cudaStream_t stream, const ak_slab_problem& p,
                 const double* thermal, const double* trace, const double* deviation,
                 int32_t threads, double* chi) {
    const int64_t table = AK_COMPLEX_PARTS * table_size(s);
    std::vector<double> copy;
    ak_slab_problem host = p;
    if (on_gpu(p.readout)) {
        copy.resize(static_cast<std::size_t>(p.n_readouts * table));
        check(cudaMemcpy(copy.data(), p.readout, copy.size() * sizeof(double), cudaMemcpyDefault));
        host.readout = copy.data();
    }
    const std::vector<double> together = side_by_side(s, host, threads);
    const Device<double> readouts = device_copy(together.data(), std::ssize(together), stream);
    for (int64_t r = 0; r < p.n_readouts; r += READOUTS_PER_PASS) {
        listed_chi_readout(s, stream, {thermal, readouts.get() + r * table, trace},
                           std::min<int64_t>(READOUTS_PER_PASS, p.n_readouts - r), deviation,
                           chi + r * AK_COMPLEX_PARTS * s.window_x * s.window_y);
    }
    check(cudaStreamSynchronize(stream)); // before the tables go
}

// chi [n_readouts][Wx][Wy] of the deviation into chi, host or device memory: one readout per table
// (as native/cpu/slab_solve.cpp solve).
void read_chi(const CudaSlab& s, const ak_context& ctx, const ak_slab_problem& p,
              const double* thermal, const double* deviation, double* chi) {
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    const int32_t threads = std::clamp<int32_t>(ctx.n_threads, 1, Pool::max_threads());
    const int64_t window = AK_COMPLEX_PARTS * s.window_x * s.window_y; // reals of one chi map
    const int64_t count = p.n_readouts * window;
    const int64_t block = s.n_velocity * s.n_table; // trace entries of one node
    Device<double> device_chi = device<double>(count);
    Device<double> readout_copy, trace_copy;
    const std::vector<int64_t> nodes = readout_nodes(s);
    const double* trace = window_table(s, stream, p.trace, block, nodes, threads, trace_copy);
    if (s.listed) {
        read_listed(s, stream, p, thermal, trace, deviation, threads, device_chi.get());
    } else {
        for (int64_t r = 0; r < p.n_readouts; ++r) {
            const double* readout =
                window_table(s, stream, p.readout + AK_COMPLEX_PARTS * r * table_size(s),
                             AK_COMPLEX_PARTS * block, nodes, threads, readout_copy);
            chi_readout(s, stream, {thermal, readout, trace}, deviation,
                        device_chi.get() + r * window);
        }
    }
    check(
        cudaMemcpyAsync(chi, device_chi.get(), count * sizeof(double), cudaMemcpyDefault, stream));
    check(cudaStreamSynchronize(stream));
}

// Every class's float32 drive rows for this solve: s.drive_scale[v] = device_scale
// (gmres_control.h) of its reference tau |d| in float64, the rows of s.wide_drive over it in
// s.drive (as native/metal/solve.cpp narrow_drive), so that no float32 square of its GMRES
// underflows.
void narrow_classes(CudaSlab& s, cudaStream_t stream, Sweeps& sw, double tau) {
    s.drive_scale = drive_norms(s, stream, sw);
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        double& scale = s.drive_scale[static_cast<std::size_t>(v)];
        scale = device_scale(tau * scale);
        narrow_drive(s, stream, v, scale);
    }
}

// Every class in T, each started from those solved before it (class_starts.h); returns whether
// every class meets the tolerance (always, but for AK_MIXED). Where the device accepts and the
// tolerance is out of the margin's reach, an AK_MIXED solve forms each class's start in float64 in
// its delta and corrects that (corrected_class), with no float32 drive solve.
template <class T>
bool solve_classes(CudaSlab& s, const ak_context& ctx, const ak_slab_problem& p, StageClock& clock,
                   const double* initial, double* deviation, ak_slab_report& report) {
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    const int64_t n = s.n_ground * s.pixels;
    const int64_t restart = p.restart; // int64 before the arithmetic below
    Device<T> vectors = device<T>((restart + 1 + EXTRA_VECTORS<T>)*n);
    Sweeps sweeps(restart, s.n_velocity, blocks(s.pixels));
    T* basis = vectors.get();
    T* y = basis + (restart + 1) * n;
    T* stored = y + n;
    T* rhs = std::is_same_v<T, float> ? stored + n : nullptr;
    const bool mixed = ctx.precision == AK_MIXED;
    const bool accepts = mixed && options().certify == 0;
    const std::optional<double> margin = device_margin(accepts, p.tolerance);
    const bool corrected = accepts && !margin.has_value();
    bool met = true;
    Device<T> start = device<T>(n);
    const int32_t top = start_cap(four_nodes(s));
    Device<float> differences = device<float>(top * n);
    check(cudaMemsetAsync(differences.get(), 0, top * n * sizeof(float), stream));
    const ClassStarts<T> starts{start.get(), differences.get(), n, top};
    int32_t order = 0;
    if constexpr (std::is_same_v<T, float>) {
        narrow_classes(s, stream, sweeps, report.tau);
    }
    for (int64_t v = 0; v < s.n_velocity; ++v) {
        double* delta = deviation + v * n;
        clock.mark(STAGE_SETUP);
        invert_pixels(s, stream, report.tau, v, 1);
        form_start(stream, starts, initial != nullptr ? initial + v * n : nullptr, order);
        const bool zero = initial == nullptr && order == 0; // a cold class: no start to check
        T* x = nullptr;
        if constexpr (std::is_same_v<T, double>) {
            x = delta;
        } else {
            x = stored;
        }
        Krylov<T> kr{s,         stream, clock,
                     sweeps,    v,      n,
                     p.restart, basis,  table_of<T>(s, v),
                     nullptr,   y,      stored,
                     x,         delta,  report.stage_ms};
        ClassResult result{};
        if (!corrected) {
            result = solve_class(kr, p, zero ? nullptr : starts.start, report.tau,
                                 mixed ? table_of<double>(s, v) : nullptr, rhs, margin);
        } else if constexpr (std::is_same_v<T, float>) { // AK_MIXED: T is float
            const ClassStarts<double> wide{delta, differences.get(), n, top};
            form_start<double>(stream, wide, initial != nullptr ? initial + v * n : nullptr, order);
            result = corrected_class(kr, p, report.tau, table_of<double>(s, v), rhs, true,
                                     1 + MAX_CORRECTIONS, !zero);
        }
        report.residual = worst(report.residual, result.residual);
        met = met && result.met;
        report.checked_classes += result.checked ? 1 : 0;
        report.operator_calls += kr.calls;
        report.formed_classes += kr.formed ? 1 : 0;
        report.sweep_bytes += kr.moved * n * static_cast<int64_t>(sizeof(T));
        if (v + 1 < s.n_velocity) {
            clock.mark(STAGE_SETUP);
            double sums[START_SUMS];
            advance_start(sweeps, stream, starts, delta, order, sums);
            order = next_order(sums, v + 1, top, initial == nullptr);
        }
    }
    return met;
}

// tau of the intensity [Wx][Wy] (device): the HODLR product on the host for a radial slab, else
// the box's transforms.
double slab_dwell_time(const CudaSlab& s, const ak_context& ctx, const double* intensity) {
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    if (s.radial != nullptr) {
        const int32_t threads = std::clamp<int32_t>(ctx.n_threads, 1, Pool::max_threads());
        return radial_dwell_time(s, stream, intensity, threads);
    } else {
        return dwell_time(s, stream, intensity);
    }
}

// tau, then the prepared slab: tau of the intensity, or with four nodes a pixel of the drive
// strength, which needs the window's interpolation first (as native/cpu/slab_solve.cpp solve).
double prepare_solve(CudaSlab& s, const ak_context& ctx, const ProblemTables& tables) {
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    if (four_nodes(s)) {
        lookup_nodes(s, stream, tables.intensity.get());
        const Device<double> strength = device<double>(s.window_x * s.window_y);
        drive_strength(s, stream, s.wide_drive.get(), strength.get());
        const double tau = slab_dwell_time(s, ctx, strength.get());
        finish_prepare(s, ctx, tau);
        return tau;
    } else {
        const double tau = slab_dwell_time(s, ctx, tables.intensity.get());
        prepare(s, ctx, tau, tables.intensity.get());
        return tau;
    }
}

// Every class of a radial slab (radial.h) in float32, or float64 for AK_F64; returns whether every
// class meets the tolerance in float64.
bool solve_radial(CudaSlab& s, const ak_context& ctx, const ak_slab_problem& p, StageClock& clock,
                  const double* initial, double* deviation, ak_slab_report& report) {
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    const double* table = s.wide_drive.get();
    const RadialResult r =
        ctx.precision == AK_F64
            ? radial_solve<double>(s, stream, clock, p, table, report.tau, initial, deviation)
            : radial_solve<float>(s, stream, clock, p, table, report.tau, initial, deviation);
    report.residual = r.residual;
    report.operator_calls = r.calls;
    report.checked_classes = r.checks;
    return r.residual <= p.tolerance;
}

// Frees the slab's pixel inverses on scope exit, a throw included.
struct PixelInversesScope {
    CudaSlab& s;
    explicit PixelInversesScope(CudaSlab& slab) : s(slab) {}
    PixelInversesScope(const PixelInversesScope&) = delete;
    PixelInversesScope& operator=(const PixelInversesScope&) = delete;
    ~PixelInversesScope() { s.pixel_inverses = {}; }
};

// Every class of the prepared slab; returns whether every class meets the tolerance. The pixel
// inverses end here: the readout has no M.
bool solve_deviation(CudaSlab& s, const ak_context& ctx, const ak_slab_problem& p,
                     StageClock& clock, const double* initial, double* deviation,
                     ak_slab_report& report) {
    const PixelInversesScope scope(s);
    if (s.radial != nullptr) {
        return solve_radial(s, ctx, p, clock, initial, deviation, report);
    } else if (ctx.precision == AK_F64) {
        return solve_classes<double>(s, ctx, p, clock, initial, deviation, report);
    } else {
        return solve_classes<float>(s, ctx, p, clock, initial, deviation, report);
    }
}

// Every class, then chi; the slab's lock is held.
ak_status solve(CudaSlab& s, const ak_context& ctx, const ak_slab_problem& p, const double* initial,
                double* deviation, double* chi, ak_slab_report& report) {
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    StageClock clock(stream);
    clock.mark(STAGE_SETUP);
    const ProblemTables tables(s, p, stream);
    upload_drives(s, p.thermal, stream);
    report.tau = prepare_solve(s, ctx, tables);
    const bool met = solve_deviation(s, ctx, p, clock, initial, deviation, report);
    clock.mark(STAGE_READOUT);
    read_chi(s, ctx, p, tables.thermal.get(), deviation, chi);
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
